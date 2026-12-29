"""Versioned reporting without re-execution or implicit fallback scoring."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from ..config import Name, Versioned
from ..files import digest, load_config
from ..protocols import SHA, BenchmarkAnalysis, Prices
from .aggregate import summarize
from .model import Json, Record
from .outcomes import Counts, TrialSet
from .records import Measurement, Reader
from .statistics import Statistics
from .trials import collect


def settings(path: Path | None = None) -> BenchmarkAnalysis:
    if path:
        return load_config(path, BenchmarkAnalysis)
    return BenchmarkAnalysis.model_validate(
        {
            "aggregation": {
                "precedence": "official",
                "binary_fallback": "successes_over_counted_outcomes",
            },
            "report": {
                "outcome_counts": ["correct", "incorrect", "counted_failure", "excluded_error"],
                "show_exclusion_reasons": True,
                "show_repetition_scores": True,
                "repetition_statistics": [
                    "mean",
                    "sample_standard_deviation",
                    "confidence_interval",
                ],
                "confidence_level": 0.95,
                "interval_method": "student_t_over_independent_repetitions",
            },
        }
    )


class Section(TrialSet):
    totals: Counts
    repetitions: dict[str, Counts]
    repetition_statistics: Statistics


class ReportBody(Versioned):
    method: Literal["benchmark-report-v1"] = "benchmark-report-v1"
    measurement: Record
    settings: BenchmarkAnalysis
    benchmarks: dict[Name, Section] = Field(min_length=1)


class BenchmarkReport(ReportBody):
    report_id: SHA

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.report_id != digest(self.model_dump(exclude={"report_id"})):
            raise ValueError("Report checksum mismatch")
        if any(
            section.benchmark != key or any(job.benchmark != key for job in section.jobs)
            for key, section in self.benchmarks.items()
        ):
            raise ValueError("Inconsistent benchmark identity")
        return self


def display(result: BenchmarkReport) -> dict[str, Json]:
    """Apply display choices only to the short presentation of the sealed report."""
    options = result.settings.report

    def compact(totals: Counts) -> Json:
        chosen = {
            "source",
            "score",
            "requested",
            "denominator",
            "coverage",
            "pending",
            "cancelled",
            "under_review",
            "partial_credit",
            "native_grade",
            *options.outcome_counts,
        }
        if options.show_exclusion_reasons:
            chosen.update(
                (
                    "reason",
                    "counted_failure_reasons",
                    "excluded_error_reasons",
                    "other_reasons",
                    "unknown_units",
                    "missing_tasks",
                )
            )
        return totals.model_dump(include=chosen)

    summaries = {}
    for name, b in result.benchmarks.items():
        data = compact(b.totals)
        if options.show_repetition_scores:
            data["repetitions"] = {k: compact(v) for k, v in b.repetitions.items()}
        if options.repetition_statistics:
            data["repetition_statistics"] = b.repetition_statistics.model_dump(
                exclude=set() if options.show_exclusion_reasons else {"excluded", "unavailable"}
            )
        summaries[name] = data
    return summaries


def prices(cfg: BenchmarkAnalysis, info: Record) -> Prices | None:
    return cfg.prices.get(info.id) or cfg.prices.get(info.system.get("model", ""))


def assemble(record: Measurement, cfg: BenchmarkAnalysis) -> BenchmarkReport:
    cfg = BenchmarkAnalysis.model_validate(cfg.model_dump())
    info = record.record()
    sections = {}
    for name, trials in collect(record).items():
        totals, repetitions, stats = summarize(trials, cfg.report, prices(cfg, info))
        sections[name] = Section(
            benchmark=name,
            roster=trials.roster,
            jobs=trials.jobs,
            totals=totals,
            repetitions=repetitions,
            repetition_statistics=stats,
        )
    info.definitions["prepared"] = {
        name: section.roster.model_dump(exclude={"tasks", "units"})
        for name, section in sections.items()
    }
    body = ReportBody(measurement=info, settings=cfg, benchmarks=sections)
    data = body.model_dump()
    return BenchmarkReport(**data, report_id=digest(data))


def report(reader: Reader, path: Path, cfg: BenchmarkAnalysis | None = None) -> BenchmarkReport:
    result = assemble(reader.measurement(path), cfg or settings())
    reader.recheck()
    return result
