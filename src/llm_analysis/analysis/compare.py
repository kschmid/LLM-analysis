"""Read, join and seal an offline comparison with optional independent references."""

from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final, Literal

from ..config import Deployment
from ..files import Invalid
from ..protocols import BenchmarkAnalysis
from . import base, pairs
from .model import Body, Comparison, ComparisonPoint, Difference, Json, Record
from .probes import Series
from .records import Reader

METHOD: Final = "base-observations-v1"
CAPABILITIES = (
    "operating_points",
    "declared_points",
    "output_ceiling",
    "operator_limits",
    "supports_effort",
    "interface",
)


def fields(old: Json, new: Json, prefix: str = "") -> Iterator[tuple[str, Any, Any]]:
    for k in sorted(old.keys() | new.keys()):
        left, right = old.get(k), new.get(k)
        if k in old and k in new and left == right:
            continue
        name = prefix + k
        if isinstance(left, dict) and isinstance(right, dict):
            yield from fields(left, right, name + ".")
        else:
            yield name, left, right


def dimensions(values: list[str], records: list[Record]) -> list[str]:
    dimensions = set()
    for entry in values:
        key = entry.removeprefix("system.")
        if key.split(".")[0] in Deployment.model_fields:
            key = "deployment." + key
        if key not in {"deployment", "model", *CAPABILITIES} and not any(
            key == "deployment." + k for k in Deployment.model_fields
        ):
            parts = key.split(".")
            if parts[0] not in ("deployment", "interface") or not any(
                contains(record.system, parts) for record in records
            ):
                raise Invalid("Unknown comparison dimension")
        dimensions.add(key)
    return sorted(dimensions)


def contains(obj: Any, parts: list[str]) -> bool:
    for key in parts:
        if not isinstance(obj, dict) or key not in obj:
            return False
        obj = obj[key]
    return True


def differences(reference: Record, other: Record, varied: list[str]) -> list[Difference]:
    out = []
    for field, a, b in fields(reference.system, other.system):
        kind: Literal["intentional", "capability", "confounder"] = "confounder"
        if any(field == name or field.startswith(name + ".") for name in varied):
            kind = "intentional"
        elif field.split(".")[0] in CAPABILITIES:
            kind = "capability"
        out.append(
            Difference(
                reference_id=reference.id,
                compared_id=other.id,
                field=field,
                baseline=a,
                candidate=b,
                kind=kind,
            )
        )
    for field, a, b in fields(reference.definitions, other.definitions):
        out.append(
            Difference(
                reference_id=reference.id,
                compared_id=other.id,
                field="definitions." + field,
                baseline=a,
                candidate=b,
                kind="provenance"
                if field == "core"
                else "confounder"
                if field == "fingerprints"
                else "definition",
            )
        )
    return out


def coverage(points: list[ComparisonPoint]) -> Json:
    required: Counter[str] = Counter()
    matched: Counter[str] = Counter()
    for point in points:
        for name, value in point.metrics.items():
            required[name] += value.required
            matched[name] += value.matched
    return {
        name: {"matched": matched[name], "required": required[name]} for name in sorted(required)
    }


def compare(
    reader: Reader,
    baseline: Path,
    candidate: Path,
    *,
    calibration: list[Path] | None = None,
    performance_reference: Path | None = None,
    vary: list[str] | None = None,
    benchmark_settings: BenchmarkAnalysis | None = None,
) -> Comparison:
    reader.include(
        [
            baseline,
            candidate,
            *(calibration or []),
            *([performance_reference] if performance_reference else []),
        ]
    )
    original = reader.measurement(baseline)
    updated = reader.measurement(candidate)
    speed = reader.measurement(performance_reference) if performance_reference else original
    controls = [reader.measurement(path) for path in (calibration or [])]
    if updated.id in {original.id, speed.id}:
        raise Invalid("Choose a candidate distinct from its references")
    if len({m.id for m in [original, updated, *controls]}) != len(controls) + 2:
        raise Invalid("A calibration must identify a separate measurement")
    if any(m.run.spec.system != original.run.spec.system for m in controls):
        raise Invalid("Calibration requires the baseline system declaration")
    measurements = [original, updated, speed, *controls]
    if len({m.run.spec.ordered for m in measurements}) != 1:
        raise Invalid("Choose two base archives or two benchmark archives")
    if not original.run.spec.ordered:
        if performance_reference:
            raise Invalid("A separate performance reference requires base measurements")
        reports, matched, summary = pairs.compare(original, updated, controls, benchmark_settings)
        records = {record.id: record for record in reports}
        varied = dimensions(vary or [], reports)
        diff = differences(records[original.id], records[updated.id], varied)
        for measurement in controls:
            diff.extend(differences(records[original.id], records[measurement.id], []))
        points = matched.results()
        reader.recheck()
        return Comparison.seal(
            Body(
                method="benchmark-items-v1",
                baseline_id=original.id,
                candidate_id=updated.id,
                performance_reference_id=original.id,
                calibration_ids=[m.id for m in controls],
                varied=varied,
                differences=diff,
                records=records,
                points=points,
                exclusions=matched.exclusions,
                summary={"coverage": coverage(points), **summary},
            )
        )
    if benchmark_settings is not None:
        raise Invalid("Benchmark reporting settings require established benchmark archives")
    series = {
        m.id: Series.load(m)
        for m in {m.id: m for m in [original, updated, speed, *controls]}.values()
    }
    records = {k: s.record for k, s in series.items()}
    varied = dimensions(vary or [], list(records.values()))
    diff = differences(records[original.id], records[updated.id], varied)
    if speed.id != original.id:
        diff.extend(differences(records[speed.id], records[updated.id], varied))
    for measurement in controls:
        diff.extend(differences(records[original.id], records[measurement.id], []))
    quality, qa = base.compare(
        series[original.id], series[updated.id], [series[m.id] for m in controls], timed=False
    )
    timing, perf = base.compare(series[speed.id], series[updated.id], [], timed=True)
    points = quality.results() + timing.results()
    reader.recheck()
    body = Body(
        method=METHOD,
        baseline_id=original.id,
        candidate_id=updated.id,
        performance_reference_id=speed.id,
        calibration_ids=[m.id for m in controls],
        varied=varied,
        differences=diff,
        records=records,
        points=points,
        exclusions=quality.exclusions + timing.exclusions,
        summary={"coverage": coverage(points), "quality": qa, "performance": perf},
    )
    return Comparison.seal(body)
