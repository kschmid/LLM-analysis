"""Coverage, decisions and paired differences without changing the saved verdict."""

from collections import Counter

from ..analysis.evaluate import Evaluation, Finding
from ..analysis.model import Comparison, ComparisonPoint, Exclusion, Json
from ..metrics import METRICS
from .shell import (
    Entry,
    Page,
    compact,
    coverage,
    esc,
    facts,
    headline,
    human,
    note,
    number,
    paired_bars,
    pill,
    raw,
    ribbon,
    stats,
    table,
    text,
)


def workload(point: str, fields: Json) -> str:
    if not fields:
        return compact(point, 45)
    parts = []
    for key, label in (
        ("scenario", ""),
        ("scope", ""),
        ("context", "context "),
        ("input_tokens", "input "),
        ("parallelism", "streams "),
        ("position", "position "),
        ("slot", "slot "),
        ("step", "step "),
        ("cache", ""),
    ):
        if fields.get(key) is not None:
            parts.append(label + human(text(fields[key])))
    return " · ".join(parts) or compact(point, 45)


def metric(name: str) -> str:
    if name == "cost_per_solved":
        return "estimated cost per solved item"
    return (
        human(name)
        .replace("tokens per second", "tokens/s")
        .replace("estimated kl", "estimated KL")
        .replace(" ttft ", " TTFT ")
        .replace("per gpu", "per GPU")
    )


def sources(page: Page, pair: Comparison) -> None:
    entries = []
    for key, record in sorted(pair.records.items()):
        role = (
            "Baseline"
            if key == pair.baseline_id
            else "Candidate"
            if key == pair.candidate_id
            else "Performance reference"
            if key == pair.performance_reference_id
            else "Calibration"
        )
        labels = {"inherited": "Capacity inherited", "direct_check": "Direct capacity check"}
        reviews = record.definitions.get("capacity_reviews")
        modes = (
            {
                labels[r["outcome"]]
                for r in reviews
                if isinstance(r, dict)
                and isinstance(r.get("outcome"), str)
                and r["outcome"] in labels
            }
            if isinstance(reviews, list)
            else set()
        )
        if isinstance(reviews, list) and any(
            isinstance(r, dict) and r.get("source_status") == "unavailable" for r in reviews
        ):
            modes.add("Original evidence unavailable")
        if isinstance(reviews, list) and any(
            isinstance(r, dict) and r.get("reassessment") == "inconclusive" for r in reviews
        ):
            modes.add("Repeat evidence now inconclusive")
        caption = " · ".join([compact(key), *sorted(modes)])
        deployment = record.system.get("deployment") or {}
        engine = " ".join(
            str(deployment[k])
            for k in ("engine", "engine_version")
            if deployment.get(k) is not None
        )
        entries.append(
            Entry(
                [
                    headline(role, caption),
                    esc(text(record.system.get("model"))),
                    headline(engine or "Unavailable", text(deployment.get("quantization"))),
                    esc(text(record.observed_at)),
                ],
                facts(
                    {
                        "Run": key,
                        "Manifest SHA-256": record.manifest_sha256,
                        "Plan finished": record.plan_finished_at,
                    }
                )
                + raw("System declaration", record.system)
                + raw("Reuse sources", record.dependencies)
                + raw("Recorded capabilities", record.capabilities),
                role,
            )
        )
    page.add(
        "Runs",
        table(
            ["Role", "Model", "Engine and quantization", "Last observation"],
            entries,
            filter_label="Role",
        ),
    )
    if pair.differences:
        changes = [
            Entry(
                [
                    headline(d.field),
                    esc(compact(text(d.baseline), 66)),
                    esc(compact(text(d.candidate), 66)),
                    pill(d.kind),
                ],
                facts({"Reference": d.reference_id, "Compared run": d.compared_id})
                + raw("Values", {"reference": d.baseline, "compared": d.candidate}),
                d.kind,
            )
            for d in pair.differences
        ]
        page.add(
            "Differences",
            note(
                "Review changed definitions and confounding factors before attributing a difference to the intended change."
            )
            + table(["Field", "Reference", "Compared", "Kind"], changes, filter_label="Kind"),
        )


def exclusions(page: Page, gaps: list[Exclusion]) -> None:
    if not gaps:
        return
    entries = [
        Entry(
            [
                headline(human(x.reason), compact(x.point, 52)),
                esc(human(x.state)),
                esc(x.side),
                esc(", ".join(metric(k) for k in x.metrics) or "All affected"),
            ],
            facts({"Point": x.point, "Reference": x.reference_id})
            + page.trace(x.evidence)
            + raw("Reason and scope", x.detail),
            x.state,
            x.reason,
        )
        for x in gaps
    ]
    page.add(
        "Exclusions",
        note(
            "Gaps are separate from measured failures. Candidate-only observations never replace missing reference work."
        )
        + table(["Reason", "State", "Side", "Metrics"], entries, filter_label="State"),
    )


def question_changes(page: Page, pair: Comparison) -> None:
    if pair.method != "benchmark-items-v1":
        return
    entries = []
    for name, b in sorted(pair.summary.get("benchmarks", {}).items()):
        entries.append(
            Entry(
                [
                    headline(name, str(b["matched_items"]) + " items with at least one pair"),
                    esc(str(b["reference_score_changes"]) + " / " + str(b["reference_pairs"])),
                    esc(str(b["gains"])),
                    esc(str(b["losses"])),
                    esc(str(b["ties"])),
                ],
                facts(
                    {
                        "Baseline items": b["baseline_items"],
                        "Candidate items": b["candidate_items"],
                        "Reference disagreement": number(
                            b.get("reference_disagreement"), "fraction"
                        ),
                        "Candidate disagreement": number(
                            b.get("candidate_disagreement"), "fraction"
                        ),
                        "Candidate pairs": b["candidate_pairs"],
                    }
                )
                + raw("Coverage and warnings", b),
                name,
            )
        )
    if entries:
        page.add(
            "Benchmark changes",
            note(
                "The reference column counts changed scores across pairs of reference runs. Gains, losses and ties compare candidate scores with reference scores on the same questions. An item with a pair can still lack a complete set of repeats. Matched-question accuracy requires complete coverage of the counted questions."
            )
            + table(
                ["Benchmark", "Reference changes", "Gains", "Losses", "Ties"],
                entries,
                filter_label="Benchmark",
            )
            + raw("Source report totals and coverage", pair.summary.get("reports"))
            + raw("Analysis settings and estimate sources", pair.summary.get("settings")),
        )
    changed = []
    for point in pair.points:
        for sample in point.samples:
            detail = sample.get("details", {})
            spread = detail.get("variation")
            if not spread:
                continue
            category = (
                "Mixed"
                if spread["gains"] and spread["losses"]
                else "Gains"
                if spread["gains"]
                else "Losses"
                if spread["losses"]
                else "Ties"
                if spread["ties"]
                else "Unpaired"
            )
            changed.append(
                Entry(
                    [
                        headline(text(detail.get("item")), text(detail.get("task"))),
                        esc(text(point.conditions.get("scenario"))),
                        esc(str(spread["gains"])),
                        esc(str(spread["losses"])),
                        esc(str(spread["ties"])),
                    ],
                    facts(
                        {
                            "Point": point.point,
                            "Reference changes": spread.get("reference_score_changes"),
                            "Reference pairs": spread.get("reference_pairs"),
                        }
                    )
                    + page.trace(sample.get("evidence", []))
                    + raw("Outcomes by run and request", detail),
                    category,
                )
            )
    if changed:
        page.add(
            "Question pairs",
            table(
                ["Question", "Benchmark", "Gains", "Losses", "Ties"], changed, filter_label="Change"
            ),
        )


def samples(page: Page, pair: Comparison) -> None:
    if pair.method != "base-observations-v1":
        return
    entries = []
    for p in pair.points:
        if not p.samples:
            continue
        paths: list[str] = []
        for sample in p.samples:
            paths.extend(sample.get("evidence", []))
            detail = sample.get("details", {})
            for name in ("calibration", "calibration_controls"):
                links = detail.get(name)
                if isinstance(links, dict):
                    paths.extend(x for x in links.values() if isinstance(x, str))
        family = text(p.conditions.get("family"))
        entries.append(
            Entry(
                [
                    headline(workload(p.point, p.conditions), compact(p.point, 50)),
                    esc(human(family)),
                    esc(str(len(p.samples))),
                    esc(str(len(set(paths)))),
                ],
                facts({"Point": p.point, "Reference": p.reference_id})
                + page.trace(paths)
                + raw("Workload", p.conditions)
                + raw("Individual observations and controls", p.samples),
                family,
            )
        )
    if entries:
        page.add(
            "Samples",
            note(
                "Expand a workload to inspect the observations behind its metrics. Numerical traces include the prefix hash, tokens present on only one side, residual probability mass and any calibration controls."
            )
            + table(["Workload", "Family", "Samples", "Sources"], entries, filter_label="Family"),
        )


def display_unit(name: str, point: ComparisonPoint | None) -> str:
    unit = METRICS[name].unit
    if name == "cost_per_solved" and point:
        currencies = {
            sample.get("details", {}).get(side, {}).get("operations", {}).get("currency")
            for sample in point.samples
            for side in ("baseline", "candidate")
        }
        if len(currencies) == 1 and None not in currencies:
            return f"{next(iter(currencies))}/solution"
    return unit


def criterion(f: Finding, point: ComparisonPoint | None, page: Page, *, describe: bool) -> Entry:
    label = metric(f.metric)
    metadata = METRICS[f.metric]
    context = point.conditions if point else {}
    observed_unit = display_unit(f.metric, point)
    decision_unit = observed_unit if f.unit == "currency/solution" else f.unit
    measured = number(f.value, decision_unit, change=not metadata.direct)
    unit = "Difference" if metadata.direct else "Loss"
    if f.unit == "relative":
        unit = "Relative loss"
    if not metadata.direct and f.value is None:
        unit = "Reference → candidate"
        if f.matched:
            measured = (
                number(f.baseline, observed_unit) + " → " + number(f.candidate, observed_unit)
            )
    body = facts(
        {
            "Point": f.point,
            "Reference": f.reference_id,
            "Reason": human(f.reason),
            "Warning above": number(f.warn_above, decision_unit, change=not metadata.direct)
            if f.warn_above is not None
            else "None",
            "Reference value": number(f.baseline, observed_unit),
            "Candidate value": number(f.candidate, observed_unit),
            "Calibration runs": f.calibration_ids or "None",
        }
    )
    body += page.trace(f.evidence) + raw("Exact finding", f.model_dump(exclude={"evidence"}))
    if point:
        body += raw("Workload", point.conditions)
        if f.metric in point.metrics:
            body += raw("Matched values and calibration", point.metrics[f.metric].model_dump())
    return Entry(
        [
            headline(label, workload(f.point, context)),
            pill(f.status),
            headline(measured, unit),
            headline(
                "No threshold"
                if describe
                else number(f.limit, decision_unit, change=not metadata.direct),
                "Warning above " + number(f.warn_above, decision_unit, change=not metadata.direct)
                if f.warn_above is not None
                else None,
            ),
            coverage(f.matched, f.required),
        ],
        body,
        f.status,
        f.metric + " " + f.reason,
    )


def judgement(saved: Evaluation, original: Comparison | None) -> Page:
    statuses: Counter[str] = Counter(r.status for r in saved.results)
    ordered = ("failure", "inconclusive", "warning", "pass", "improved", "descriptive")
    outcomes = [(name, statuses[name]) for name in ordered]
    page = Page(
        "Policy evaluation",
        human(saved.policy.id).capitalize() + " policy",
        f"{saved.baseline_id} → {saved.candidate_id}",
        saved.evaluation_id,
        status=saved.status,
    )
    page.summary = stats(
        [
            ("Exit code", saved.exit_code),
            ("Findings", len(saved.results)),
            ("Policy version", saved.policy.version),
            ("Exclusions", len(saved.exclusions)),
        ]
    ) + ribbon(outcomes)
    points = {p.point: p for p in original.points} if original else {}
    rows = [
        criterion(f, points.get(f.point), page, describe=saved.policy.mode == "describe")
        for f in sorted(saved.results, key=lambda x: ordered.index(x.status))
    ]
    description = (
        "The signed loss follows the metric direction. Negative loss means improvement. Absolute changes in fractions are shown in percentage points (pp). "
        "The saved decision uses exact values. Expand a row to inspect its thresholds and evidence."
    )
    if saved.policy.mode == "describe":
        description = "Descriptive metrics have no acceptance threshold. Expand a row to inspect coverage and recorded values."
    page.add(
        "Findings",
        note(description) + table(["Metric", "Decision", "Value", "Limit", "Matched"], rows),
    )
    if original:
        question_changes(page, original)
        samples(page, original)
        sources(page, original)
    exclusions(page, saved.exclusions)
    page.add(
        "Policy",
        facts(
            {
                "Policy": saved.policy.id,
                "Policy SHA-256": saved.policy_sha256,
                "Comparison ID": saved.comparison_id,
            }
        )
        + raw("Resolved settings", saved.policy.model_dump()),
    )
    return page


def coverage_label(p: ComparisonPoint, name: str) -> tuple[str, str]:
    value = p.metrics[name]
    if not value.missing:
        return "complete", ""
    gap = value.required - value.matched
    reasons = Counter(
        reading.get("missing")
        for sample in p.samples
        if (reading := sample.get("values", {}).get(name)) is not None
    )
    matched = reasons.pop(None, 0)
    if (
        matched != value.matched
        or sum(reasons.values()) != gap
        or set(reasons) - {"not_comparable", "not_measured"}
    ):
        # A summary code can be the highest-priority reason in a mixed set.
        reason = (
            "unmatched"
            if gap > 1 and value.missing == "not_comparable" and value.method != "mixed_estimators"
            else value.missing
        )
        reasons = Counter({reason: gap})
    if not value.matched and len(reasons) == 1:
        return str(next(iter(reasons))), ""
    details = " · ".join(
        f"{count:,} {esc(human(str(key)))}" for key, count in sorted(reasons.items())
    )
    return "partial" if value.matched else "unmatched", f"<small>{details}</small>"


def comparison(pair: Comparison) -> Page:
    established = pair.method == "benchmark-items-v1"
    title = "Benchmark comparison" if established else "Base measurement comparison"
    page = Page(
        "Comparison", title, f"{pair.baseline_id} → {pair.candidate_id}", pair.comparison_id
    )
    measures = sum(len(p.metrics) for p in pair.points)
    page.summary = stats(
        [
            ("Measurement points", len(pair.points)),
            ("Metric results", measures),
            ("Changed fields", len(pair.differences)),
            ("Exclusions", len(pair.exclusions)),
        ]
    )
    question_changes(page, pair)
    entries = []
    for p in pair.points:
        for name, value in sorted(p.metrics.items()):
            definition = METRICS[name]
            unit = display_unit(name, p)
            direct = definition.direct
            category, gap = coverage_label(p, name)
            bars = paired_bars(value.baseline, value.candidate) if not direct else ("", "")
            result = number(value.value if direct else value.candidate, unit)
            body = facts(
                {
                    "Point": p.point,
                    "Reference": p.reference_id,
                    "Metric": name,
                    "Units": unit,
                    "Estimator": value.method,
                    "Reference variation": number(value.calibration, unit),
                }
            )
            body += (
                page.trace(p.evidence)
                + raw("Workload", p.conditions)
                + raw("Exact measurement", value.model_dump())
            )
            entries.append(
                Entry(
                    [
                        headline(metric(name), workload(p.point, p.conditions)),
                        esc("Direct metric" if direct else number(value.baseline, unit)) + bars[0],
                        headline(result, "Difference" if direct else None) + bars[1],
                        coverage(value.matched, value.required),
                        pill(category) + gap,
                    ],
                    body,
                    category,
                    name,
                )
            )
    description = (
        "Bars share a zero and scale within each row. A direct metric records one difference between runs. "
        "Only a separate policy evaluation determines acceptance."
    )
    if established:
        description += (
            " Matched-question accuracy and a complete benchmark score have different denominators."
        )
    page.add(
        "Measurements",
        note(description)
        + table(
            ["Metric", "Reference", "Candidate or difference", "Matched", "Coverage"],
            entries,
            filter_label="Coverage",
            empty="No matched points. Inspect the exclusions.",
        ),
    )
    samples(page, pair)
    exclusions(page, pair.exclusions)
    sources(page, pair)
    page.add(
        "Protocol",
        facts(
            {
                "Baseline": pair.baseline_id,
                "Candidate": pair.candidate_id,
                "Performance reference": pair.performance_reference_id,
                "Calibration runs": pair.calibration_ids or "None",
                "Intended changes": pair.varied or "None",
            }
        )
        + raw("Coverage by metric", pair.summary.get("coverage")),
    )
    return page
