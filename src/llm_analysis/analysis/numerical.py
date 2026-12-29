"""Per-prefix numerical agreement and sensitivity to actual layout transitions."""

import math
from fractions import Fraction

from ..base.numerical import distribution
from ..files import IntegrityError, digest
from ..metrics import metrics
from .groups import Groups, Sample
from .model import Json
from .probes import Probe, Series, control_key

KL = "common_tokens_and_one_other_bin"
DIRECT = metrics("numerical")
LAYOUT = [name for name in DIRECT if name != "first_choice_mismatch_rate"]


def divergence(left: dict[int, float], right: dict[int, float]) -> float | None:
    """KL on one common coarsening of two distributions. Never impute absent logits."""
    common = sorted(left.keys() & right.keys())
    if not common:
        return None
    logs = [(left[k], right[k]) for k in common]
    masses = [(math.exp(a), math.exp(b)) for a, b in logs]
    p_tail = 1 - math.fsum(a for a, _ in masses)
    q_tail = 1 - math.fsum(b for _, b in masses)
    if p_tail < -1e-10 or q_tail < -1e-10 or (p_tail > 0 and q_tail <= 0):
        return None

    def part(p: float, q: float, d: float) -> float:
        # p log(p/q) + q - p. The two linear corrections sum to zero.
        if abs(d) < 1.0:
            return p * (math.expm1(d) - d)
        return q - p - p * d

    if p_tail > 0 and q_tail > 0:
        tail = part(p_tail, q_tail, math.log(q_tail) - math.log(p_tail))
    else:
        tail = max(0.0, q_tail)
    value = math.fsum(
        [tail, *(part(p, q, b - a) for (p, q), (a, b) in zip(masses, logs, strict=True))]
    )
    return max(0.0, value) if math.isfinite(value) else None


def margin(point: Json) -> float | None:
    top = point["top"]
    if len(top) < 2:
        return None
    return subtract(top[0]["logprob"], top[1]["logprob"])


def subtract(right: float | None, left: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(Fraction(str(right)) - Fraction(str(left)))


def delta(left: Json, right: Json, token: int | None = None) -> Json:
    p = {s["id"]: s["logprob"] for s in left["top"]}
    q = {s["id"]: s["logprob"] for s in right["top"]}
    if token is None:
        token = left["first"]
    return {
        "token": token,
        "logprob_change": subtract(q.get(token), p.get(token)),
        "margin_change": subtract(margin(right), margin(left)),
        "estimated_kl": divergence(p, q),
        "first_choice_mismatch": left["first"] != right["first"],
        "baseline_first": left["first"],
        "candidate_first": right["first"],
        "baseline_margin": margin(left),
        "candidate_margin": margin(right),
        "baseline_residual": left["residual"],
        "candidate_residual": right["residual"],
        "baseline_only": sorted(p.keys() - q.keys()),
        "candidate_only": sorted(q.keys() - p.keys()),
        "shared_tokens": len(p.keys() & q.keys()),
        "baseline_k": len(p),
        "candidate_k": len(q),
    }


def values(d: Json, original: Json | None = None) -> dict[str, float | None]:
    def measure(name: str) -> float | None:
        value = d[name] if original is None else subtract(d[name], original[name])
        return abs(value) if value is not None else None

    result: dict[str, float | None] = {
        "mean_estimated_kl": measure("estimated_kl"),
        "max_abs_logprob_change": measure("logprob_change"),
        "max_abs_margin_change": measure("margin_change"),
    }
    if original is None:
        result["first_choice_mismatch_rate"] = float(d["first_choice_mismatch"])
    return result


def readings(
    measures: dict[str, float | None],
    repeats: dict[str, dict[str, float | None]],
    *,
    layout: bool = False,
) -> dict[str, Sample]:
    out = {}
    for name, value in measures.items():
        if value is None:
            reason = {
                "mean_estimated_kl": "insufficient_shared_probability_mass",
                "max_abs_logprob_change": "reference_token_not_returned",
                "max_abs_margin_change": "runner_up_not_returned",
            }[name]
            out[name] = Sample.gap(reason)
            continue
        calibration = {
            key: result for key, pair in repeats.items() if (result := pair.get(name)) is not None
        }
        method = KL if name == "mean_estimated_kl" else "ranked_token_ids"
        if layout:
            method = "change_in_isolated_to_batched_" + method
        out[name] = Sample(value=value, calibration=calibration, method=method)
    return out


def key(row: Json) -> str:
    return digest(
        {k: v for k, v in row.items() if k not in {"batch_id", "first", "top", "residual"}}
    )


def samples(probe: Probe) -> dict[str, Json]:
    if not probe.ok:
        return {}
    result = {}
    for row in probe.details["distributions"]:
        identity = key(row)
        k = probe.case.probability_depth
        if not k or len(row["top"]) != k or identity in result:
            raise IntegrityError("Repeated prefix or invalid probability depth")
        verified = distribution(row["top"], k)
        if (
            row["first"] != verified["first"]
            or row["top"] != verified["top"]
            or not math.isclose(verified["residual"], row["residual"], abs_tol=1e-12)
        ):
            raise IntegrityError("Inconsistent ranked token probabilities")
        result[identity] = row
    if not result:
        raise IntegrityError("No numerical observations in a confirmed case")
    return result


def calibration_issue(left: Probe, control: Probe | None, used: set[str]) -> str | None:
    if not control:
        return "missing_matching_calibration"
    if not control.ok:
        return control.reason
    if control.attempt in used:
        return "calibration_reuses_observation"
    if (
        left.attempt_fingerprints != control.attempt_fingerprints
        or left.fingerprints != control.fingerprints
        or len(left.fingerprints) > 1
    ):
        return "calibration_fingerprint_changed"
    return left.incompatible(control)


def isolated(series: Series, probe: Probe, row: Json) -> tuple[Probe, Json] | None:
    return series.controls.get(control_key(probe, row))


def position(probe: Probe, row: Json) -> Json:
    return {
        **probe.scope,
        "position": row["prefix_tokens"],
        "step": row["step"],
        "slot": row["slot"],
        "cache_state": row.get("cache_state"),
        "active_slots": [m["slot"] for m in row.get("members", [])],
    }


def positions(probe: Probe, row: Json) -> list[tuple[Json, list[str]]]:
    point = position(probe, row)
    items = [(point, DIRECT)]
    if probe.case.parallelism > 1:
        items.append(({**point, "scenario": "layout_sensitivity"}, LAYOUT))
    return items


def compare(
    groups: Groups,
    reference: Series,
    other: Series,
    left: Probe,
    right: Probe,
    calibration: list[tuple[Series, Probe]],
) -> None:
    expected = samples(left)
    target = samples(right)
    actual = {series.record.id: (series, p, samples(p)) for series, p in calibration}
    evidence = [left.evidence, right.evidence]
    for identity, row in expected.items():
        coordinates = position(left, row)
        profile = {
            "prefix_sha256": row["prefix_sha256"],
            "stream": row["stream"],
            "document": row["document"],
            "members": row.get("members", []),
            "baseline_batch_id": row.get("batch_id"),
            "forced_token": row.get("forced_token"),
            "request_sha256": left.inputs,
        }
        for key_id, (_, repeat, rows) in actual.items():
            if identity not in rows:
                for coords, _ in positions(left, row):
                    groups.exclude(
                        coords,
                        LAYOUT,
                        "prefix_or_batch_changed",
                        [left.evidence, repeat.evidence],
                        side="calibration",
                        missing="not_comparable",
                        detail={**profile, "calibration_id": key_id},
                    )
        candidate = target.get(identity)
        if not candidate:
            for condition, metrics_at_point in positions(left, row):
                groups.gap(
                    condition,
                    metrics_at_point,
                    "prefix_or_batch_changed",
                    evidence,
                    incompatible=True,
                    side="both",
                    detail=profile,
                )
            continue
        pairs = {
            k: distribution[identity]
            for k, (_, _, distribution) in actual.items()
            if identity in distribution
        }
        profile["candidate_batch_id"] = candidate.get("batch_id")
        profile["calibration"] = {k: actual[k][1].evidence for k in pairs}
        comparison = delta(row, candidate)
        repeats = {k: values(delta(row, d)) for k, d in pairs.items()}
        groups.add(
            coordinates, readings(values(comparison), repeats), evidence, {**profile, **comparison}
        )
        if left.case.parallelism < 2:
            continue
        # The same physical stream is measured alone with the exact prefix,
        # cache state and forced next token. A peer can leave between steps.
        isolated_a = isolated(reference, left, row)
        isolated_b = isolated(other, right, candidate)
        coords = {**coordinates, "scenario": "layout_sensitivity"}
        if not isolated_a or not isolated_b:
            groups.gap(coords, LAYOUT, "missing_isolated_control", evidence, detail=profile)
            continue
        first, solo = isolated_a
        second, new_solo = isolated_b
        sources = [*evidence, first.evidence, second.evidence]
        if any(
            solo_probe.fingerprints != batch.fingerprints
            or len(batch.fingerprints) > 1
            or solo_probe.attempt != batch.attempt
            for solo_probe, batch in ((first, left), (second, right))
        ):
            groups.gap(
                coords,
                LAYOUT,
                "layout_control_identity_changed",
                sources,
                incompatible=True,
                detail=profile,
            )
            continue
        if issue := first.incompatible(second):
            groups.gap(coords, LAYOUT, issue, sources, incompatible=True, detail=profile)
            continue
        anchor = solo["first"]
        old = delta(solo, row, anchor)
        new = delta(new_solo, candidate, anchor)
        control_repeats = {}
        control_files = {}
        used = {first.attempt, second.attempt, left.attempt, right.attempt}
        for k, point in pairs.items():
            series, probe, _ = actual[k]
            control = isolated(series, probe, point)
            issue = calibration_issue(first, control[0] if control else None, used)
            if control and (
                control[0].fingerprints != probe.fingerprints or control[0].attempt != probe.attempt
            ):
                issue = issue or "layout_control_identity_changed"
            if issue or control is None:
                groups.exclude(
                    coords,
                    LAYOUT,
                    issue or "missing_isolated_control",
                    [first.evidence, probe.evidence] + ([control[0].evidence] if control else []),
                    side="calibration",
                    missing="not_comparable" if control else "not_measured",
                    detail={"calibration_id": k},
                )
                continue
            used.add(control[0].attempt)
            control_repeats[k] = values(delta(control[1], point, anchor), old)
            control_files[k] = control[0].evidence
        groups.add(
            coords,
            readings(values(new, old), control_repeats, layout=True),
            sources,
            {
                **profile,
                "calibration_controls": control_files,
                "baseline_sensitivity": old,
                "candidate_sensitivity": new,
            },
        )
    for identity, item in target.items():
        if identity not in expected:
            groups.exclude(
                right.scope,
                DIRECT,
                "candidate_only_prefix",
                evidence,
                side="candidate",
                detail={"prefix_sha256": item["prefix_sha256"]},
            )
