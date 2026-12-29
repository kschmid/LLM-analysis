"""Separate full-run scores from the descriptive view of cross-run selections."""

from typing import get_args

from ..analysis.outcomes import Counts
from ..analysis.report import BenchmarkReport, Section
from ..analysis.selection import Group, QueryReport, Row
from ..item_evidence import Status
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
    pill,
    raw,
    ribbon,
    stats,
    table,
    text,
)


def outcome_counts(totals: Counts) -> list[tuple[str, int]]:
    return [(key, getattr(totals, key)) for key in get_args(Status)]


def score(totals: Counts) -> str:
    return number(totals.score, "fraction" if totals.source == "fallback" else "")


def totals_panel(totals: Counts) -> str:
    counts = outcome_counts(totals)
    data = facts(
        {
            "Coverage": totals.coverage,
            "Score source": totals.source,
            "Aggregation": human(totals.aggregation),
            "Score": score(totals),
            "Graded": totals.denominator,
            "Requested": totals.requested,
            **{human(key): value for key, value in counts},
        }
    )
    if totals.reason:
        data += note("Scoring condition · " + human(totals.reason))
    for label, info in (
        ("Counted failures", totals.counted_failure_reasons),
        ("Excluded errors", totals.excluded_error_reasons),
        ("Other reasons", totals.other_reasons),
        ("Unknown units", totals.unknown_units),
        ("Missing tasks", totals.missing_tasks),
        ("Secondary metrics", totals.secondary),
        ("Exact totals and usage", totals.model_dump()),
    ):
        data += raw(label, info)
    return data


def section_summary(block: Section) -> str:
    totals = block.totals
    roster = block.roster
    options = block.jobs[0].conditions if block.jobs else {}
    output = stats(
        [
            ("Score", score(totals)),
            ("Graded items", totals.denominator),
            ("Requested items", totals.requested),
            ("Coverage", totals.coverage.capitalize()),
        ]
    )
    if totals.source == "fallback":
        output += note(
            f"Binary fallback · {totals.correct:,} correct out of {totals.denominator:,} counted outcomes."
        )
    elif totals.source == "native":
        output += note(
            "Native score · "
            + human(totals.aggregation)
            + ". Retains the provider's scoring scale."
        )
    if totals.reason:
        output += note("Scoring condition · " + human(totals.reason))
    if totals.unknown_units:
        output += note("The size of some jobs is unknown. Counts include only identified items.")
    output += ribbon(outcome_counts(totals))
    output += facts(
        {
            "Provider": roster.provider,
            "Benchmark revision": options.get("revision"),
            "Harness": options.get("harness"),
            "Harness version": options.get("harness_version"),
            "Scorer": options.get("scorer"),
            "Primary metric": roster.primary,
            "Protocol": options.get("protocol"),
        }
    )
    output += (
        '<details class="record"><summary>Outcome counts, reasons and exact totals</summary>'
        + totals_panel(totals)
        + "</details>"
    )
    rows = []
    for rep, tally in sorted(block.repetitions.items(), key=lambda x: int(x[0])):
        rows.append(
            Entry(
                [
                    headline("Repeat " + rep, tally.source),
                    headline(score(tally)),
                    coverage(tally.denominator, tally.requested),
                    esc(str(tally.counted_failure)),
                    esc(str(tally.excluded_error)),
                    pill(tally.coverage),
                ],
                totals_panel(tally),
                tally.coverage,
            )
        )
    stats_by_run = block.repetition_statistics
    interval = stats_by_run.confidence_interval
    output += "<h3>Repetitions</h3>"
    output += facts(
        {
            "Comparable repeats": stats_by_run.n,
            "Arithmetic mean": number(stats_by_run.mean),
            "Sample SD": number(stats_by_run.sample_standard_deviation),
            f"{number(stats_by_run.confidence_level, 'fraction')} interval": " to ".join(
                number(value) for value in interval
            )
            if interval
            else None,
            "Method": human(stats_by_run.interval_method),
        }
    )
    output += note(
        "Descriptive statistics use the raw score scale. Each included repetition has equal weight."
    )
    output += "".join(note(human(w)) for w in stats_by_run.warnings)
    output += raw("Included repetitions and uncertainty", stats_by_run.model_dump())
    output += table(
        ["Repetition", "Score", "Graded", "Counted failures", "Errors", "Coverage"],
        rows,
        filter_label="Coverage",
    )
    operations = totals.operations
    final = operations.get("final_attempts", {})
    output += "<h3>Resource use</h3>"
    output += note(
        "Totals refer to the final attempt of each job, including reused work. Summed durations can overlap in real time."
    )
    output += facts(
        {
            "Attempts": operations.get("attempts"),
            "Earlier attempts": operations.get("earlier_attempts"),
            "Reused jobs": operations.get("reused_jobs"),
            "Timeout items": operations.get("timeout_items"),
            "Elapsed time": number(final.get("elapsed_seconds"), "s"),
            "Inference time": number(final.get("llm_seconds"), "s"),
            "Input tokens": final.get("input_tokens"),
            "Output tokens": final.get("output_tokens"),
            "Cached tokens": final.get("cached_tokens"),
            "Tool calls": final.get("tool_calls"),
            "Estimated cost per solved item": number(
                operations.get("cost_per_solved"), operations.get("currency") or ""
            ),
            "Missing cost reason": human(operations["cost_unavailable"])
            if operations.get("cost_unavailable")
            else "None",
        }
    )
    output += raw("Termination, costs and earlier attempts", operations)
    return output


def benchmarks(saved: BenchmarkReport) -> Page:
    obs = saved.measurement
    deployment = obs.system.get("deployment") or {}
    title = text(obs.system.get("model")) + " benchmarks"
    page = Page("Benchmark report", title, obs.id, saved.report_id)
    page.summary = stats(
        [
            ("Benchmarks", len(saved.benchmarks)),
            ("Engine", text(deployment.get("engine"))),
            ("Version", text(deployment.get("engine_version"))),
            ("Quantization", text(deployment.get("quantization"))),
        ]
    )
    items = []
    attempts = []
    pending = []
    for name, block in sorted(saved.benchmarks.items()):
        page.add(name, section_summary(block))
        for job in block.jobs:
            if not job.attempts:
                pending.append(
                    Entry(
                        [
                            headline(job.task, name),
                            esc(str(job.repetition)),
                            pill(job.state),
                            esc(human(job.missing) if job.missing else "—"),
                            esc("Unknown" if job.unknown_size else str(len(job.items))),
                        ],
                        facts(
                            {
                                "Job": job.job_id,
                                "Requested identity": job.requested_identity,
                                "Reused": job.reused,
                            }
                        )
                        + raw("Planned generation and resource conditions", job.conditions),
                        job.state,
                    )
                )
            for a in job.attempts:
                detail = facts(
                    {
                        "Job": job.job_id,
                        "Source": a.source,
                        "Attempt": a.id,
                        "Started": a.started_at,
                        "Finished": a.finished_at,
                        "Reason": a.reason,
                        "Reused": job.reused,
                    }
                ) + page.trace([a.evidence])
                detail += raw("Generation and resource conditions", job.conditions) + raw(
                    "Attempt, request windows and limits", a.model_dump()
                )
                attempts.append(
                    Entry(
                        [
                            headline(job.task, f"{name} · repeat {job.repetition}"),
                            esc(human(a.validity)),
                            esc(number(a.elapsed_seconds, "s")),
                            esc(text(a.input_tokens)),
                            esc(text(a.output_tokens)),
                            esc(text(a.tool_calls)),
                        ],
                        detail,
                        a.validity,
                    )
                )
            for item in job.items:
                original_attempt = next((x for x in job.attempts if x.id == item.attempt_id), None)
                detail = facts(
                    {
                        "Benchmark": name,
                        "Task": job.task,
                        "Item": item.id,
                        "Job": job.job_id,
                        "Repetition": job.repetition,
                        "Attempt": item.attempt_id,
                        "Origin": original_attempt.source if original_attempt else None,
                        "Reused": job.reused,
                        "Reason": item.reason,
                        "Selection": human(item.selection),
                        "Metric": item.metric,
                        "Conflicting retries": item.disagreement,
                    }
                )
                detail += page.trace([item.evidence, *[g.evidence for g in item.other_grades]])
                detail += raw("Item grade and effective conditions", item.model_dump())
                items.append(
                    Entry(
                        [
                            headline(item.id, job.task),
                            esc(name),
                            esc(str(job.repetition)),
                            pill(item.status),
                            esc(number(item.score)),
                            esc(human(item.reason) if item.reason else "—"),
                        ],
                        detail,
                        item.status,
                    )
                )
    page.add(
        "Item outcomes",
        note("Expand a row to find the original attempt and recorded scoring decision.")
        + table(
            ["Item", "Benchmark", "Repeat", "Outcome", "Credit", "Reason"],
            items,
            empty="No known item inventory.",
        ),
    )
    if pending:
        page.add(
            "Jobs without recorded attempts",
            note(
                "These are planned settings. There is no attempt evidence here to confirm which settings were used."
            )
            + table(["Task", "Repeat", "State", "Reason", "Items"], pending, filter_label="State"),
        )
    page.add(
        "Attempts",
        table(
            ["Task", "Validity", "Elapsed", "Input tokens", "Output tokens", "Tools"],
            attempts,
            filter_label="Validity",
            empty="No recorded attempts.",
        ),
    )
    page.add(
        "Run",
        facts(
            {
                "Measurement": obs.id,
                "Last observation": obs.observed_at,
                "Plan finished": obs.plan_finished_at,
                "Manifest SHA-256": obs.manifest_sha256,
                "Plan status": obs.status,
            }
        )
        + raw("System declaration", obs.system)
        + raw("Reuse sources", obs.dependencies)
        + raw("Analysis settings", saved.settings.model_dump()),
    )
    return page


def group_details(group: Group) -> str:
    detail = facts(
        {
            "Runs": group.runs,
            "Rows": group.rows,
            "Reuse references": group.reuse_rows,
            "Distinct usable observations": group.distinct_observations,
            "Duplicate observations": group.duplicate_observations,
            "Historical rows": group.historical_rows,
        }
    ) + ribbon(list(sorted(group.by_status.items())))
    if group.mixed:
        detail += note("Mixed fields · " + ", ".join(sorted(group.mixed)))
    detail += raw("Values and missing fields", group.model_dump())
    return detail


def group_body(saved: QueryReport) -> str:
    rows = []
    for group in saved.groups:
        label = (
            " · ".join(f"{key} = {text(value)}" for key, value in group.by.items()) or "All results"
        )
        versions = group.mixed.get("engine_version")
        subtitle = ""
        if versions:
            subtitle = f"{versions.distinct} recorded versions · {versions.unavailable} unavailable"
        rows.append(
            Entry(
                [
                    headline(label, subtitle),
                    esc(str(group.rows)),
                    esc(str(group.distinct_observations)),
                    esc(str(group.duplicate_observations)),
                    esc(str(group.historical_rows)),
                    esc(str(len(group.mixed))),
                ],
                group_details(group),
                "Mixed" if group.mixed else "Uniform or unknown",
            )
        )
    return note(
        "A row represents a requested case, item, unresolved job or historical record. The same observation may occur in multiple groups. No scores are pooled across runs."
    ) + table(
        ["Group", "Rows", "Distinct", "Duplicates", "Historical", "Mixed fields"],
        rows,
        filter_label="Diversity",
    )


def throughput(page: Page, rows: list[Row]) -> None:
    points = {}
    for r in rows:
        key = r.observation_id
        rate = r.measurements.get("aggregate_tokens_per_second")
        if (
            key
            and key not in points
            and r.unit == "base_case"
            and r.dimensions.get("family") == "performance"
            and isinstance(rate, (int, float))
            and not isinstance(rate, bool)
            and rate >= 0
        ):
            points[key] = (r, float(rate))
    if not points:
        return
    top = max(v for _, v in points.values())
    entries = []
    for row, value in points.values():
        d = row.dimensions
        width = (value / top) * 1000 if top else 0
        chart = f'<svg aria-hidden="true" class="rate" viewBox="0 0 1000 1" preserveAspectRatio="none"><rect x="0" y="0" width="{width:.6g}" height="1"/></svg>'
        label = " · ".join(text(d.get(k)) for k in ("scenario", "cache"))
        version = " · ".join(text(d.get(k)) for k in ("model", "engine", "engine_version"))
        entries.append(
            Entry(
                [
                    headline(label, version),
                    esc(text(d.get("input_tokens"))),
                    esc(text(d.get("parallelism"))),
                    headline(number(value, "tokens/s")) + chart,
                ],
                page.trace([row.evidence])
                + facts(
                    {
                        "Run": row.run_id,
                        "Source": row.source_id,
                        "Observed at": row.observed_at,
                        "Output reservation": d.get("reserved_output"),
                        "Decode source": d.get("decode_source"),
                    }
                )
                + raw("Timings", row.measurements),
                str(d.get("scenario")),
            )
        )
    page.add(
        "Aggregate throughput",
        note(
            "One bar per distinct usable performance case. The scale starts at zero and ends at the largest observed rate. Workloads and cache conditions can differ. Use a paired comparison to measure a regression."
        )
        + table(
            ["Workload and system", "Input tokens", "Streams", "Throughput"],
            entries,
            filter_label="Workload",
        ),
    )


def row_entry(page: Page, row: Row) -> Entry:
    d = row.dimensions
    title = d.get("item") or d.get("scenario") or d.get("step") or d.get("task") or row.unit
    subtitle = d.get("benchmark") or d.get("stage") or row.unit
    model = " · ".join(text(d.get(k)) for k in ("model", "engine", "engine_version"))
    unit = human(row.unit)
    if row.reused:
        unit += " · reused"
    reading = "—"
    for field, label, units in (
        ("score", "Credit", ""),
        ("legacy_score", "Historical score", ""),
        ("aggregate_tokens_per_second", "Throughput", "tokens/s"),
        ("retrieval_accuracy", "Retrieval", "fraction"),
        ("wall_seconds", "Elapsed", "s"),
        ("decode_tps", "Historical decode", "tokens/s"),
    ):
        v = row.measurements.get(field)
        if isinstance(v, (float, int)):
            reading = headline(number(v, units), label)
            break
    body = facts(
        {
            "Run": row.run_id,
            "Original source": row.source_id,
            "Observation": row.observation_id,
            "Observed at": row.observed_at,
            "Reason": human(row.reason) if row.reason else "—",
            "Reused": row.reused,
        }
    )
    body += (
        page.trace([row.evidence])
        + raw("Measurements", row.measurements)
        + raw("Recorded dimensions", row.dimensions)
    )
    return Entry(
        [headline(str(title), str(subtitle)), esc(model), esc(unit), pill(row.status), reading],
        body,
        row.status,
    )


def selection(saved: QueryReport) -> Page:
    overall = saved.overall
    page = Page(
        "Archive query",
        "Selected observations",
        f"{len(saved.inputs):,} input records · {len(saved.groups):,} result groups",
        saved.query_id,
    )
    if overall:
        page.summary = stats(
            [
                ("Selected rows", overall.rows),
                ("Distinct observations", overall.distinct_observations),
                ("Duplicate observations", overall.duplicate_observations),
                ("Historical rows", overall.historical_rows),
            ]
        )
        page.summary += ribbon(list(sorted(overall.by_status.items())))
        if overall.historical_rows:
            page.summary += note(
                "Historical metadata is unverified. It contributes no grades or distinct observations."
            )
        if overall.mixed:
            page.summary += note(
                "This selection includes different or missing values. Inspect the group details before drawing conclusions."
            )
    else:
        page.summary = note(
            "No rows matched this selection. The input inventory and filters are recorded below."
        )
    page.add(
        "Groups",
        group_body(saved)
        + raw("Overall diversity and status counts", overall.model_dump() if overall else None),
    )
    if saved.complete_sections:
        entries = []
        for section in saved.complete_sections:
            total = section.totals
            entries.append(
                Entry(
                    [
                        headline(section.benchmark, compact(section.run_id)),
                        esc(total.source),
                        esc(score(total)),
                        coverage(total.denominator, total.requested),
                    ],
                    facts({"Run": section.run_id, "Report": section.report_id})
                    + totals_panel(total),
                    total.source,
                )
            )
        page.add(
            "Complete sections",
            note(
                "These scores belong to individual reports whose complete scoring sections are present in this selection. A reused run may refer to the same observations."
            )
            + table(
                ["Benchmark and run", "Source", "Score", "Graded"], entries, filter_label="Source"
            ),
        )
    throughput(page, saved.rows)
    page.add(
        "Observations",
        table(
            ["Case or item", "Model and engine", "Unit", "Status", "Reading"],
            [row_entry(page, r) for r in saved.rows],
            empty="No observations.",
        ),
    )
    inputs = []
    for run_id, item in sorted(saved.inputs.items()):
        inputs.append(
            Entry(
                [headline(compact(run_id, 40)), esc(item.kind), coverage(item.matched, item.rows)],
                facts({"Run or import": run_id, "Source SHA-256": item.checksum})
                + raw("Source and dependencies", item.model_dump()),
                item.kind,
            )
        )
    page.add(
        "Selection",
        facts(
            {
                "Filters": saved.where or "None",
                "Required missing fields": saved.missing or "None",
                "Group by": saved.group_by or "All observations",
            }
        )
        + table(["Input", "Kind", "Selected"], inputs, filter_label="Kind", empty="Empty store."),
    )
    return page
