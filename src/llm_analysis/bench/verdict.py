"""Import only attributable native grades, including valid zeros and partial credit."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..files import IntegrityError, Invalid, file_digest, loads, read_json
from ..protocols import Result
from .attribution import SingleTurn
from .evalscope import MODEL
from .models import Manifest, Unit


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
    candidates = sorted(root.glob("*/result.json"))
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
        if failure == "AgentTimeoutError":
            return Verdict(
                Result(
                    grade_validity="ungraded", category="published_limit", reason="agent_timeout"
                )
            )
        return unknown("unverified_native_grade", review=grade is not None)
    job = read_json(root / "result.json") if (root / "result.json").is_file() else {}
    if job and job.get("n_total_trials") != 1:
        return unknown("ambiguous_native_job", review=True)
    if failure and failure not in {"AgentTimeoutError", "AgentMaxTurnsExceededError"}:
        return unknown("disputed_trial", review=True)
    value = score(grade)
    text = file.parent / "verifier" / "reward.txt"
    structured = text.with_suffix(".json")
    if (spec.metric == "reward" and text.exists() and float(text.read_text().strip()) != value) or (
        structured.exists() and score(read_json(structured).get(spec.metric)) != value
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


def jsonlines(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open("rb") as stream:
        for line in stream:
            value = loads(line)
            if not isinstance(value, dict) or type(value.get("index")) is not int:
                raise Invalid("Invalid native sample index")
            key = str(value["index"])
            if key in rows:
                raise Invalid("Duplicate native sample")
            rows[key] = value
    return rows


def partial(folder: Path, m: Manifest, unit: Unit) -> Verdict:
    """Keep independently validated reviews when the aggregate report was never published."""
    spec = m.recipe.evalscope
    assert spec
    missing = unknown("missing_official_report")
    names = unit.native["definition"].get("metric_list") or []
    if len(names) != 1 or not isinstance(names[0], str):
        return missing
    metric = names[0]
    root = folder / "results"
    if not any((root / "reviews").glob("*/*.jsonl")):
        return missing
    attribution = SingleTurn(folder, unit, partial=True)
    items = []
    for subset, ids in unit.samples.items():
        name = f"{spec.dataset}_{subset}.jsonl"
        reviews = root / "reviews" / MODEL / name
        if not reviews.is_file():
            continue
        review = jsonlines(reviews)
        predictions = jsonlines(root / "predictions" / MODEL / name)
        if set(review).difference(ids) or set(predictions).difference(ids):
            return unknown("unexpected_sample_ids", review=True)
        for i, key in enumerate(ids):
            if key not in review:
                continue
            row = review[key]
            prediction = predictions[key]
            sample = row["sample_score"]
            native = sample["score"]
            if native.get("status") != "success":
                continue
            if (
                str(sample["sample_id"]) != key
                or prediction["model"] != MODEL
                or prediction["messages"] != row["messages"]
                or prediction["model_output"].get("error")
            ):
                return unknown("unverified_sample", review=True)
            fingerprint = unit.native["identities"][subset][i]
            call = attribution.verify(subset, i, fingerprint, row, prediction)
            items.append(
                {
                    "id": f"{subset}/{key}",
                    "subset": subset,
                    "index": key,
                    "metric": metric,
                    "request": call,
                    "fingerprint": fingerprint,
                    "score": score(native["value"][metric]),
                    "metrics": native["value"],
                    "prediction": native.get("extracted_prediction"),
                    "grade_validity": "valid",
                }
            )
    if not items:
        return missing
    return Verdict(
        unknown("missing_official_report", review=True).result,
        items,
        {
            "source": "evalscope",
            "metric": metric,
            "mode": "missing",
            "denominator": sum(map(len, unit.samples.values())),
        },
    )


def evalscope(folder: Path, m: Manifest, unit: Unit) -> Verdict:
    spec = m.recipe.evalscope
    assert spec
    root = folder / "results"
    reports = list((root / "reports").glob("*/*.json"))
    if not reports:
        return partial(folder, m, unit)
    if len(reports) != 1:
        return unknown("ambiguous_official_report", review=True)
    report = read_json(reports[0])
    if report["dataset_name"] != spec.dataset or report["model_name"] != MODEL:
        return unknown("wrong_official_report", review=True)
    identity = report.get("primary_metric_identity")
    if not isinstance(identity, dict) or report.get("primary_metric_unavailable_reason"):
        return unknown("missing_official_metric")
    definition = unit.native["definition"]
    primary = definition.get("primary_metric")
    approved = definition.get("metric_list") or []
    if (
        identity.get("name") not in approved
        or identity.get("aggregation") != definition.get("aggregation", "mean")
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
    if len(metrics) != 1:
        return unknown("ambiguous_official_metric", review=True)
    metric = metrics[0]
    expected = sum(map(len, unit.samples.values()))
    status = report.get("execution_summary") or {}
    if (
        not expected
        or status.get("requested") != expected
        or status.get("succeeded") != expected
        or status.get("errored") != 0
        or status.get("incomplete") is not False
        or report["num"] != expected
        or metric["num"] != expected
    ):
        return unknown("incomplete_official_coverage", review=True)
    files = {f"{spec.dataset}_{subset}.jsonl": subset for subset in unit.samples}
    paths = {
        kind: {f.name: f for f in (root / kind / MODEL).glob("*.jsonl")}
        for kind in ("reviews", "predictions")
    }
    if any(set(group) != set(files) for group in paths.values()):
        return unknown("unexpected_official_selection", review=True)
    attribution = SingleTurn(folder, unit)
    items = []
    for name, subset in files.items():
        review = jsonlines(paths["reviews"][name])
        predictions = jsonlines(paths["predictions"][name])
        expected_ids = unit.samples[subset]
        if set(review) != set(expected_ids) or set(predictions) != set(expected_ids):
            return unknown("unexpected_sample_ids", review=True)
        for i, key in enumerate(expected_ids):
            row = review[key]
            prediction = predictions[key]
            sample = row.get("sample_score") or {}
            native = sample.get("score") or {}
            if (
                str(sample.get("sample_id")) != key
                or native.get("status") != "success"
                or prediction.get("model") != MODEL
                or not prediction.get("model_output")
                or prediction["model_output"].get("error")
                or row.get("messages") != prediction.get("messages")
            ):
                return unknown("unverified_sample", review=True)
            try:
                call = attribution.verify(
                    subset, i, unit.native["identities"][subset][i], row, prediction
                )
            except Invalid:
                return unknown("sample_attribution_mismatch", review=True)
            values = native["value"]
            field_name = identity["name"]
            if field_name not in values:
                return unknown("missing_sample_metric", review=True)
            items.append(
                {
                    "id": f"{subset}/{key}",
                    "subset": subset,
                    "index": key,
                    "request": call,
                    "metric": field_name,
                    "fingerprint": unit.native["identities"][subset][i],
                    "score": score(values[field_name]),
                    "metrics": values,
                    "prediction": native.get("extracted_prediction"),
                }
            )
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
        },
    )


def grade(folder: Path, m: Manifest, unit: Unit, checksum: str | None = None) -> Verdict:
    try:
        if m.recipe.harbor:
            return harbor(folder, m, unit, expected_checksum=checksum)
        return evalscope(folder, m, unit)
    except (
        Invalid,
        IntegrityError,
        OSError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        ValueError,
        OverflowError,
    ):
        return unknown("malformed_verdict", review=True)
