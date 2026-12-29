"""Read the predecessor's CSV views without changing or promoting their evidence."""

import csv
import hashlib
import io
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from ..config import Count, Positive, Scalar, Schema, Text, Versioned
from ..files import IntegrityError, Invalid, digest, file_digest, load_config, loads
from ..protocols import SHA

Format = Literal["benchy-steps", "benchy-requests", "benchy-tasks"]
FORMATS = {
    "benchy-steps": {"run_id", "stage", "step", "status"},
    "benchy-requests": {"run_id", "stage", "step", "request"},
    "benchy-tasks": {"benchmark", "repeat", "item", "score"},
}
# Use the known column contracts. No raw answers, endpoint registries or freeform logs.
FIELDS = {
    "benchy-steps": [
        "time",
        "run_id",
        "model",
        "quant",
        "engine",
        "stage",
        "step",
        "status",
        "prompt_tokens",
        "parallel",
        "active_together",
        "gen_tokens",
        "ttft_s",
        "prefill_tps",
        "decode_tps",
        "decode_tps_total",
        "wall_s",
        "asked",
        "correct",
        "cached_tokens",
        "harness",
        "errors",
        "timeouts",
        "short_answers",
        "decode_tps_all_writing",
        "ttft_median_s",
        "effort",
    ],
    "benchy-requests": [
        "time",
        "run_id",
        "stage",
        "step",
        "request",
        "parallel",
        "seed",
        "target_tokens",
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
        "http_status",
        "finish_reason",
        "correct_at_percent",
        "ttft_s",
        "wall_s",
        "decode_tps",
        "server_prefill_tps",
        "server_decode_tps",
        "asked",
        "correct",
        "effort",
        "max_tokens",
    ],
    "benchy-tasks": [
        "collected",
        "model",
        "quant",
        "engine",
        "variant",
        "benchmark",
        "task_version",
        "harness",
        "effort",
        "sampling",
        "max_tokens",
        "parallel",
        "overlap",
        "repeat",
        "trial",
        "item",
        "item_index",
        "correct",
        "score",
        "stop_reason",
        "input_tokens",
        "cached_tokens",
        "output_tokens",
        "latency_s",
        "ttft_s",
        "problem",
        "explicit_controls",
        "output_policy",
        "context_tokens",
        "limit_source",
    ],
}
FLOAT_FIELDS = set(
    [
        "ttft_s",
        "prefill_tps",
        "decode_tps",
        "decode_tps_total",
        "wall_s",
        "decode_tps_all_writing",
        "ttft_median_s",
        "server_prefill_tps",
        "server_decode_tps",
        "score",
        "latency_s",
    ]
)
INTEGER_FIELDS = set(
    [
        "prompt_tokens",
        "parallel",
        "active_together",
        "gen_tokens",
        "asked",
        "correct",
        "cached_tokens",
        "errors",
        "timeouts",
        "short_answers",
        "request",
        "seed",
        "target_tokens",
        "completion_tokens",
        "http_status",
        "max_tokens",
        "overlap",
        "repeat",
        "input_tokens",
        "output_tokens",
        "explicit_controls",
        "context_tokens",
    ]
)
ALIAS = {
    "time": "observed_at",
    "collected": "collected_at",
    "quant": "quantization",
    "task_version": "revision",
    "repeat": "repetition",
    "prompt_tokens": "input_tokens",
    "gen_tokens": "legacy_gen_tokens",
    "completion_tokens": "output_tokens",
    "parallel": "parallelism",
    "seed": "prompt_seed",
    "run_id": "legacy_run_sha256",
    "max_tokens": "legacy_max_tokens",
    "correct": "legacy_correct",
    "score": "legacy_score",
    "sampling": "sampling_sha256",
    "limit_source": "limit_source_sha256",
    "context_tokens": "context",
}
EXCLUDED = {
    "machine",
    "server",
    "endpoint_id",
    "answer",
    "expected",
    "flags",
    "base_url",
    "models_reply",
    "result",
    "raw_file",
    "other_runs",
    "error",
}
UNRECORDED = {
    "engine_version",
    "model_revision",
    "protocol_sha256",
    "verified_item_identity",
    "image_digests",
    "grade_validity",
    "measurement_identity",
    "generation_enforcement",
    "effective_sampling",
    "hardware",
    "harness_version",
    "model",
    "engine",
    "quantization",
    "measured_context",
    "effective_effort",
    "harness",
    "deployment",
    "effective_output_limit",
    "original_requests",
    "roster",
    "observed_at",
    "effective_concurrency",
    "scorer",
    "verified_grade",
    "series_coverage",
}


SAMPLING = {
    "temperature",
    "top_p",
    "min_p",
    "top_k",
    "frequency_penalty",
    "presence_penalty",
    "seed",
}


def available(kind: Format) -> set[str]:
    keys = {ALIAS.get(k, k) for k in FIELDS[kind]} | UNRECORDED
    if kind == "benchy-tasks":
        keys.update("sampling." + p + k for p in ("", "extra_body.") for k in SAMPLING)
    return keys


class HistoricalRow(Schema):
    record: Positive
    values: dict[Text, Scalar]
    unavailable: list[Text]
    redacted: list[Text]


class LegacyBody(Versioned):
    method: Literal["benchy-csv-v1"] = "benchy-csv-v1"
    format: Format
    source_sha256: SHA
    source_bytes: Count
    omitted_columns: list[Text]
    unrecognized_columns: Count
    rows: list[HistoricalRow] = Field(min_length=1)
    eligibility: Literal["historical_only"] = "historical_only"


class Legacy(LegacyBody):
    legacy_id: SHA

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.legacy_id != digest(self.model_dump(exclude={"legacy_id"})):
            raise ValueError("Historical import checksum mismatch")
        if any(row.record != i for i, row in enumerate(self.rows, 1)):
            raise ValueError("Wrong historical record numbering")
        keys = available(self.format)
        for row in self.rows:
            if (
                not row.values
                or not set(row.values) <= keys
                or row.unavailable != sorted(keys - set(row.values))
                or not set(row.redacted) <= set(FIELDS[self.format])
                or any(
                    name in row.values
                    and name not in {ALIAS.get(k, k) for k in FIELDS[self.format]}
                    for name in UNRECORDED
                )
            ):
                raise ValueError("Inconsistent historical fields")
        if not set(self.omitted_columns) <= EXCLUDED:
            raise ValueError("Unknown omitted fields")
        return self


def cell(field: str, text: str) -> Scalar:
    """Parse only the documented numeric columns. Keep explicit zero distinct from blank."""
    if field == "correct_at_percent" and not re.fullmatch(
        r"(?:[0-9]{1,2}|100)(?:\|(?:[0-9]{1,2}|100))*", text
    ):
        raise Invalid("Invalid historical retrieval positions")
    if field in INTEGER_FIELDS:
        if not re.fullmatch(r"[+-]?[0-9]{1,22}", text):
            raise Invalid(f"Invalid historical integer in {field}")
        n = int(text)
        if (n < 0 and field != "seed") or (n == 0 and field in ("repeat", "parallel")):
            raise Invalid(f"Invalid historical count in {field}")
        return n
    if field in FLOAT_FIELDS:
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text):
            raise Invalid(f"Invalid historical number in {field}")
        try:
            number = float(text)
        except (ValueError, OverflowError):
            raise Invalid(f"Invalid historical number in {field}") from None
        if not math.isfinite(number):
            raise Invalid(f"Nonfinite historical value in {field}")
        return number
    return text


def project(kind: Format, row: dict[str, str], index: int) -> HistoricalRow:
    values: dict[str, Scalar] = {}
    omitted = []
    for field in FIELDS[kind]:
        raw = (row.get(field) or "").strip()
        name = ALIAS.get(field, field)
        if not raw:
            continue
        if (
            field
            in {
                "problem",
                "stop_reason",
                "finish_reason",
                "trial",
                "status",
                "effort",
                "output_policy",
            }
            and not (field == "problem" and raw == "not scored")
            and not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", raw)
        ):
            omitted.append(field)
            continue
        if field in {"run_id", "limit_source"}:
            # The older run ID embeds an endpoint configuration name.
            values[name] = digest(raw)
            continue
        if field == "sampling":
            obj = loads(raw)
            if not isinstance(obj, dict):
                raise Invalid("Historical sampling must be a JSON object")
            values["sampling_sha256"] = digest(obj)
            for prefix, section in (("", obj), ("extra_body.", obj.get("extra_body"))):
                if isinstance(section, dict):
                    for key in sorted(SAMPLING & section.keys()):
                        if type(section[key]) in (int, float):
                            values["sampling." + prefix + key] = section[key]
            continue
        if (
            len(raw) > 1024
            or any(ord(char) < 32 for char in raw)
            or re.search(
                r"://|(?:api[_ -]?key|password|token|secret|authorization)(?:\s*[:=]|\s+\S+)"
                r"|\bbearer\s+\S+|(?:^|\W)(?:sk|ghp|gho|github_pat)[-_][\w-]{8,}"
                r"|\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b",
                raw,
                re.I,
            )
        ):
            omitted.append(field)
            continue
        values[name] = cell(field, raw)
    if not values:
        raise Invalid("Historical row lacks usable fields")
    return HistoricalRow(
        record=index,
        values=values,
        unavailable=sorted(available(kind) - set(values)),
        redacted=sorted(omitted),
    )


@contextmanager
def _csv_limits() -> Iterator[None]:
    # The excluded result column can contain long historical free text.
    previous = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous, 64 * 1024 * 1024))
        yield
    finally:
        csv.field_size_limit(previous)


def read_legacy(path: Path, kind: Format) -> Legacy:
    if path.is_symlink() or not path.is_file():
        raise Invalid("Choose a regular historical CSV file")
    raw = path.read_bytes()
    with _csv_limits():
        header, projected = _records(raw, kind)
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != file_digest(path):
        raise IntegrityError("Historical file changed during import")
    current = LegacyBody(
        format=kind,
        source_sha256=checksum,
        source_bytes=len(raw),
        omitted_columns=sorted(EXCLUDED & set(header)),
        unrecognized_columns=len(set(header) - EXCLUDED - set(FIELDS[kind])),
        rows=projected,
    )
    data = current.model_dump()
    return Legacy(**data, legacy_id=digest(data))


def _records(raw: bytes, kind: Format) -> tuple[list[str], list[HistoricalRow]]:
    try:
        table = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(table, None)
        if (
            not header
            or any(k.strip() != k or not k or "\x00" in k for k in header)
            or len(set(header)) != len(header)
        ):
            raise Invalid("Expected distinct historical column names")
        supported = {field for field in FORMATS if FORMATS[field] <= set(header)}
        if supported != {kind}:
            raise Invalid("Missing, ambiguous or incorrect historical format")
        projected: list[HistoricalRow] = []
        for row in table:
            if not row:
                continue
            if len(row) != len(header):
                raise Invalid("Wrong number of historical CSV columns")
            fields = dict(zip(header, row, strict=True))
            if not any(value.strip() for value in fields.values()):
                raise Invalid("Empty historical record")
            projected.append(project(kind, fields, len(projected) + 1))
        if not projected:
            raise Invalid("No historical records")
    except (csv.Error, UnicodeError, OverflowError) as exc:
        raise Invalid("Unreadable historical CSV") from exc
    return header, projected


def load_legacy(path: Path) -> Legacy:
    if path.is_symlink() or not path.is_file() or path.suffix != ".json":
        raise Invalid("Choose a regular historical import JSON file")
    return load_config(path, Legacy)


def verify_legacy(record: Path, original: Path) -> Legacy:
    saved = load_legacy(record)
    if read_legacy(original, saved.format).legacy_id != saved.legacy_id:
        raise IntegrityError("Historical CSV or recorded interpretation differs")
    return saved
