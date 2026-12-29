"""Import only attributable native grades, including valid zeros and partial credit."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..files import IntegrityError, Invalid, file_digest, loads
from ..files import read_evidence as read_json
from ..protocols import Result
from ..roster import in_scale
from . import loca
from .attribution import SingleTurn
from .episodes import Episodes
from .evalscope import MODEL
from .evidence import matching, present
from .models import Manifest, Unit
from .science import Science


@dataclass
class Verdict:
    result: Result
    items: list[dict[str, Any]] = field(default_factory=list)
    aggregation: dict[str, Any] = field(default_factory=dict)


def unknown(reason: str, *, review: bool = False) -> Verdict:
    return Verdict(
        Result(
            grade_validity="under_review" if review else "ungraded",
            category="unknown",
            reason=reason,
        )
    )


def score(value: Any) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise Invalid("No numeric grade")
    return float(value)


def harbor(
    folder: Path, m: Manifest, unit: Unit, *, expected_checksum: str | None = None
) -> Verdict:
    spec = m.recipe.harbor
    assert spec
    root = folder / "jobs" / "run"
    candidates = sorted(matching(root, "*/result.json"))
    if not candidates:
        return unknown("missing_trial")
    if len(candidates) != 1:
        return unknown("ambiguous_native_trials", review=True)
    file = candidates[0]
    trial = read_json(file)
    config = trial["config"]
    expected_path = str(Path("data") / (unit.path or "."))
    if (
        trial["task_name"] != unit.task.id
        or trial["trial_name"] != file.parent.name
        or config["task"]["path"] != expected_path
        or config["agent"]["name"] != spec.agent
        or (expected_checksum and expected_checksum != trial["task_checksum"])
    ):
        return unknown("trial_identity_mismatch", review=True)
    failure = (trial.get("exception_info") or {}).get("exception_type")
    verifier = trial.get("verifier_result") or {}
    rewards = verifier.get("rewards") or {}
    grade = rewards.get(spec.metric)
    if not trial.get("finished_at") or trial.get("reward_valid") is not True or grade is None:
        if not trial.get("agent_execution") and failure in (
            "EnvironmentStartTimeoutError",
            "EnvironmentBuildTimeoutError",
        ):
            return Verdict(
                Result(
                    grade_validity="ungraded",
                    category="infrastructure_failure",
                    reason="pre_agent_environment_timeout",
                    retryable=m.recipe.definition.retries_allowed,
                )
            )
        if failure in ("AgentTimeoutError", "AgentMaxTurnsExceededError"):
            return Verdict(
                Result(
                    grade_validity="ungraded",
                    category="published_limit",
                    reason="agent_timeout"
                    if failure == "AgentTimeoutError"
                    else "agent_turn_limit",
                )
            )
        return unknown("unverified_native_grade", review=grade is not None)
    job = read_json(root / "result.json") if present(root / "result.json") else {}
    if job and job.get("n_total_trials") != 1:
        return unknown("ambiguous_native_job", review=True)
    if failure and failure not in {"AgentTimeoutError", "AgentMaxTurnsExceededError"}:
        return unknown("disputed_trial", review=True)
    value = score(grade)
    if not in_scale(spec.reward_scale, value):
        return unknown("reward_scale_mismatch", review=True)
    text = file.parent / "verifier" / "reward.txt"
    structured = text.with_suffix(".json")
    if (spec.metric == "reward" and present(text) and float(text.read_text().strip()) != value) or (
        present(structured) and score(read_json(structured).get(spec.metric)) != value
    ):
        return unknown("conflicting_verifier_evidence", review=True)
    result = Result(
        grade_validity="valid",
        score=value,
        category="published_limit" if failure else None,
        reason="native_agent_limit" if failure else None,
    )
    metrics = m.configuration["resolved"].get("metrics") or []
    return Verdict(
        result,
        [
            {
                "id": unit.task.id,
                "metric": spec.metric,
                "score": value,
                "failure": failure,
                "trial": trial["trial_name"],
                "evidence": file_digest(file),
            }
        ],
        {
            "source": "harbor",
            "metric": spec.metric,
            "native_metrics": metrics,
            "summary": job.get("stats", {}).get("evals", {}) if job.get("finished_at") else None,
            "mode": "native" if metrics else "mean",
        },
    )


def jsonlines(path: Path, *, partial: bool = False) -> dict[str, dict]:
    rows = {}
    with path.open("rb") as stream:
        for line in stream:
            try:
                value = loads(line)
            except Invalid:
                if partial and not line.endswith(b"\n"):
                    break
                raise
            if not isinstance(value, dict) or type(value.get("index")) is not int:
                raise Invalid("Invalid native sample index")
            key = str(value["index"])
            if key in rows:
                raise Invalid("Duplicate native sample")
            rows[key] = value
    return rows


def item_metric(dataset: str, primary: str, values: dict) -> str:
    """A native aggregate may use a different label from its per-sample source."""
    if dataset == "scicode_verified" and primary == "main_problem_pass_rate":
        return "main_problem"
    if dataset == "measure_bench" and primary == "accuracy" and "acc" in values:
        if "accuracy" in values and values["accuracy"] != values["acc"]:
            raise Invalid("Conflicting MeasureBench accuracy values")
        return "acc"
    return primary


def binary(value: Any) -> float:
    actual = score(value)
    if actual not in (0, 1):
        raise Invalid("Expected a binary verdict")
    return actual


def item_score(dataset: str, metric: str, values: dict, metadata: dict) -> float:
    field_name = item_metric(dataset, metric, values)
    if field_name not in values:
        raise Invalid("Missing primary metric")
    actual = score(values[field_name])
    if dataset in {"gpqa", "gpqa_diamond", "kina", "mmmu_pro", "measure_bench"}:
        binary(actual)
    if dataset == "measure_bench":
        numeric = binary(values["number_acc"])
        units = loads(metadata["evaluator_kwargs"]).get("units") or []
        # A multi-interval target may match an interval with no unit requirement.
        if not any(units) and "unit_acc" in values:
            raise Invalid("Unexpected grade for a unit-free target")
        required = bool(units) and all(units)
        unit = binary(values["unit_acc"]) if required or "unit_acc" in values else 1.0
        if metric != "accuracy" or numeric * unit != actual:
            raise Invalid("Inconsistent instrument verdict")
    return actual


def attributor(
    name: str, folder: Path, unit: Unit, *, partial: bool = False
) -> SingleTurn | Science | Episodes:
    if name == "scicode_verified":
        return Science(folder, unit, partial=partial)
    if name == loca.NAME:
        return Episodes(folder, unit, partial=partial)
    return SingleTurn(folder, unit, partial=partial)


def checked_sample(
    unit: Unit,
    attribution: SingleTurn | Science | Episodes,
    dataset: str,
    metric: str,
    subset: str,
    index: int,
    row: dict,
    prediction: dict,
) -> dict:
    key = unit.samples[subset][index]
    sample = row.get("sample_score") or {}
    native = sample.get("score") or {}
    if (
        str(sample.get("sample_id")) != key
        or native.get("status") != "success"
        or (native.get("metadata") or {}).get("execution_incomplete")
        or prediction.get("model") != MODEL
        or not prediction.get("model_output")
        or prediction["model_output"].get("error")
        or row.get("messages") != prediction.get("messages")
    ):
        raise Invalid("Unverified sample")
    fingerprint = unit.native["identities"][subset][index]
    values = native["value"]
    grade_value = item_score(dataset, metric, values, sample.get("sample_metadata") or {})
    call = attribution.verify(subset, index, fingerprint, row, prediction)
    return {
        "id": f"{subset}/{key}",
        "subset": subset,
        "index": key,
        "request": call,
        "metric": metric,
        "fingerprint": fingerprint,
        "score": grade_value,
        "metrics": values,
        "prediction": native.get("extracted_prediction"),
    }


def secondary_metrics(dataset: str, metrics: list[dict], items: list[dict]) -> None:
    if dataset != "measure_bench":
        return
    by_name = {m["identity"]["name"]: m for m in metrics}
    if len(metrics) != len(by_name) or set(by_name) - {"accuracy", "number_acc", "unit_acc"}:
        raise Invalid("Unexpected MeasureBench metrics")
    for name in ("number_acc", "unit_acc"):
        values = [i["metrics"][name] for i in items if name in i["metrics"]]
        if not values and name not in by_name:
            continue
        entry = by_name[name]
        if not values or entry["identity"] != {
            "name": name,
            "aggregation": "mean",
            "dimensions": {},
        }:
            raise Invalid("Unexpected secondary aggregation")
        average = math.fsum(values) / len(values)
        if (
            entry["num"] != len(values)
            or (entry.get("num_correct") is not None and entry["num_correct"] != sum(values))
            or not any(
                math.isclose(score(entry["score"]), n, abs_tol=1e-10)
                for n in (average, round(average, 4))
            )
        ):
            raise Invalid("Conflicting MeasureBench summary")


def partial(
    folder: Path, m: Manifest, unit: Unit, reason: str = "missing_official_report"
) -> Verdict:
    """An incomplete run can still contain verified individual grades."""
    spec = m.recipe.evalscope
    assert spec
    missing = unknown(reason, review=reason != "missing_official_report")
    names = unit.native["definition"].get("metric_list") or []
    primary = unit.native["definition"].get("primary_metric")
    if isinstance(primary, dict):
        primary = primary.get("name")
    if len(names) == 1 and isinstance(names[0], str):
        metric = names[0]
    elif isinstance(primary, str) and primary in names:
        metric = primary
    else:
        return missing
    root = folder / "results"
    allowed = {f"{spec.dataset}_{name}.jsonl" for name in unit.samples}
    if any(
        path.parent.name != MODEL or path.name not in allowed
        for kind in ("reviews", "predictions")
        for path in matching(root / kind, "*/*.jsonl")
    ):
        return unknown("unexpected_official_selection", review=True)
    if not any(matching(root / "reviews", "*/*.jsonl")):
        return missing
    attribution = attributor(spec.dataset, folder, unit, partial=True)
    items = []
    for subset, ids in unit.samples.items():
        name = f"{spec.dataset}_{subset}.jsonl"
        reviews = root / "reviews" / MODEL / name
        predicted = root / "predictions" / MODEL / name
        if not present(reviews) or not present(predicted):
            continue
        review = jsonlines(reviews, partial=True)
        predictions = jsonlines(predicted, partial=True)
        if set(review).difference(ids) or set(predictions).difference(ids):
            return unknown("unexpected_sample_ids", review=True)
        for i, key in enumerate(ids):
            if key not in review or key not in predictions:
                continue
            try:
                entry = checked_sample(
                    unit,
                    attribution,
                    spec.dataset,
                    metric,
                    subset,
                    i,
                    review[key],
                    predictions[key],
                )
            except (
                Invalid,
                KeyError,
                TypeError,
                ValueError,
                IndexError,
                AttributeError,
                OverflowError,
            ):
                continue
            items.append({**entry, "grade_validity": "valid"})
    if not items:
        return missing
    return Verdict(
        unknown(reason, review=True).result,
        items,
        {
            "source": "evalscope",
            "metric": metric,
            "mode": "missing",
            "verified_items": True,
            "denominator": sum(map(len, unit.samples.values())),
        },
    )


def evalscope(folder: Path, m: Manifest, unit: Unit) -> Verdict:
    spec = m.recipe.evalscope
    assert spec
    root = folder / "results"
    reports = list(matching(root / "reports", "*/*.json"))
    if not reports:
        return partial(folder, m, unit)
    if len(reports) != 1:
        return unknown("ambiguous_official_report", review=True)
    report = read_json(reports[0])
    if report.get("dataset_name") != spec.dataset or report.get("model_name") != MODEL:
        return unknown("wrong_official_report", review=True)
    identity = report.get("primary_metric_identity")
    if not isinstance(identity, dict) or report.get("primary_metric_unavailable_reason"):
        return partial(folder, m, unit, "missing_official_metric")
    definition = unit.native["definition"]
    primary = definition.get("primary_metric")
    approved = definition.get("metric_list") or []
    if (
        identity.get("name") not in approved
        or identity.get("aggregation")
        != (
            "identity"
            if spec.dataset == "scicode_verified"
            else definition.get("aggregation", "mean")
        )
        or (isinstance(primary, str) and primary != identity["name"])
        or (
            isinstance(primary, dict)
            and any(
                value is not None and value != identity.get(key) for key, value in primary.items()
            )
        )
    ):
        return unknown("unexpected_official_metric", review=True)
    metrics = [metric for metric in report["metrics"] if metric["identity"] == identity]
    if not metrics:
        return partial(folder, m, unit, "missing_official_metric")
    if len(metrics) != 1:
        return unknown("ambiguous_official_metric", review=True)
    metric = metrics[0]
    expected = sum(map(len, unit.samples.values()))
    status = report.get("execution_summary") or {}
    subsets = status.get("subsets")
    complete_subsets = {
        name: {"requested": len(ids), "succeeded": len(ids), "errored": 0}
        for name, ids in unit.samples.items()
    }
    if (
        (subsets is not None and subsets != complete_subsets)
        or not expected
        or status.get("requested") != expected
        or status.get("succeeded") != expected
        or status.get("errored") != 0
        or status.get("incomplete") is not False
        or report["num"] != expected
        or metric["num"] != expected
    ):
        return partial(folder, m, unit, "incomplete_official_coverage")
    files = {f"{spec.dataset}_{subset}.jsonl": subset for subset in unit.samples}
    paths = {
        kind: {f.name: f for f in matching(root / kind / MODEL, "*.jsonl")}
        for kind in ("reviews", "predictions")
    }
    if any(set(group) != set(files) for group in paths.values()):
        return partial(folder, m, unit, "unexpected_official_selection")
    attribution = attributor(spec.dataset, folder, unit, partial=False)
    items = []
    for name, subset in files.items():
        review = jsonlines(paths["reviews"][name])
        predictions = jsonlines(paths["predictions"][name])
        expected_ids = unit.samples[subset]
        if set(review) != set(expected_ids) or set(predictions) != set(expected_ids):
            return partial(folder, m, unit, "unexpected_sample_ids")
        for i, key in enumerate(expected_ids):
            try:
                items.append(
                    checked_sample(
                        unit,
                        attribution,
                        spec.dataset,
                        identity["name"],
                        subset,
                        i,
                        review[key],
                        predictions[key],
                    )
                )
            except Invalid:
                return partial(folder, m, unit, "unverified_sample")
    secondary_metrics(spec.dataset, report["metrics"], items)
    auxiliary = {}
    if isinstance(attribution, (Science, Episodes)):
        auxiliary = attribution.summary(report["metrics"], items)
    reported = score(metric["score"])
    if identity["aggregation"] == "mean":
        # Verify the declared arithmetic mean, allowing the provider's 4-place
        # report normalization. Always retain its reported value.
        values = [item["score"] for item in items]
        average = math.fsum(values) / expected
        if not (
            math.isclose(reported, average, abs_tol=1e-10)
            or math.isclose(reported, round(average, 4), abs_tol=1e-10)
        ):
            return unknown("conflicting_official_aggregate", review=True)
        if (
            all(x in (0, 1) for x in values)
            and metric.get("num_correct") is not None
            and metric["num_correct"] != sum(values)
        ):
            return unknown("conflicting_official_counts", review=True)
    return Verdict(
        Result(grade_validity="valid", score=reported),
        items,
        {
            "source": "evalscope",
            "metric": identity,
            "mode": "native",
            "denominator": expected,
            "report": file_digest(reports[0]),
            **auxiliary,
        },
    )


def exclude_deadlines(verdict: Verdict, failed: set[int]) -> Verdict:
    """A conflicting request invalidates the aggregate and every item it supported."""
    missing = unknown("request_deadline_mismatch", review=True)
    independent = verdict.aggregation.get("source") == "evalscope"
    items = []
    for item in verdict.items:
        link = item.get("request")
        calls = link if isinstance(link, list) else [link]
        if independent and calls and all(type(n) is int and n not in failed for n in calls):
            items.append({**item, "grade_validity": "valid"})
        else:
            # Keep the association with the wire record. A different failure
            # elsewhere in this attempt must not be attributed to this item.
            items.append(
                {**item, "grade_validity": "under_review", "review_reason": missing.result.reason}
            )
    return Verdict(
        missing.result,
        items,
        {**verdict.aggregation, "mode": "missing", "verified_items": independent},
    )


def grade(folder: Path, m: Manifest, unit: Unit, checksum: str | None = None) -> Verdict:
    try:
        if m.recipe.harbor:
            return harbor(folder, m, unit, expected_checksum=checksum)
        try:
            return evalscope(folder, m, unit)
        except (
            Invalid,
            IntegrityError,
            KeyError,
            IndexError,
            AttributeError,
            TypeError,
            ValueError,
            OverflowError,
        ):
            # A writer may have been interrupted between review and report publication.
            # Re-read with independent attribution. Ambiguous identities still fail closed.
            return partial(folder, m, unit, "malformed_verdict")
    except (
        Invalid,
        IntegrityError,
        FileNotFoundError,
        NotADirectoryError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        ValueError,
        OverflowError,
    ):
        return unknown("malformed_verdict", review=True)
