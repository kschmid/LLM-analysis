"""Read base observations by protocol and exact request identity, independent of endpoint access."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

from ..base.capacity import Finding
from ..base.checks import Case, client_overlap, residency
from ..base.consistency import CapacityChecks, values
from ..base.evidence import input_identity, observations
from ..base.numerical import MissingDistribution, alternatives, decode_samples
from ..base.settings import BASE, VERSION, Retrieval
from ..config import CAPACITY_CONFLICTS, SERVER_CONFLICTS, Point
from ..files import IntegrityError, Invalid, digest, read_json
from ..transport import Reply, number
from .model import Json, Record
from .records import Measurement, Selection


@dataclass(frozen=True)
class Probe:
    case: Case
    finding: Finding
    details: Json
    inputs: str
    evidence: str
    attempt: str
    repetition: int
    generation: Json
    tokenizer: tuple[str | None, str | None, str | None]
    frozen: bool
    protocol: str
    fingerprints: tuple[str, ...]
    controls: tuple[Json, ...]
    decode_sources: tuple[str | None, ...]
    attempt_fingerprints: tuple[str, ...] = ()
    renderer: tuple[str, bool] | None = None
    server_issue: str | None = None
    capacity_issue: str | None = None
    capacity: Finding | None = None
    retrieved: bool = False

    @property
    def unstable(self) -> bool:
        return bool(self.server_issue or self.capacity_issue)

    @property
    def scope(self) -> Json:
        fields = self.case.key()
        for key in ("schema_version", "document", "repetition", "warmup"):
            fields.pop(key, None)
        return {k: v for k, v in fields.items() if v is not None}

    @property
    def coarse(self) -> str:
        c = self.case
        return digest(
            [
                self.repetition,
                c.repetition,
                self.scope["family"],
                c.scenario,
                c.parallelism,
                c.context,
                c.layout,
                c.input_tokens,
                c.cache,
                c.document,
            ]
        )

    @property
    def stamp(self) -> str:
        return digest([self.coarse, self.inputs, self.case.key(), self.generation])

    @property
    def ok(self) -> bool:
        return (self.finding.verdict == "confirmed" or self.retrieved) and not self.unstable

    @property
    def verified(self) -> bool:
        return bool(self.ok and self.capacity and self.capacity.verdict == "confirmed")

    @property
    def reason(self) -> str:
        if self.server_issue:
            return self.server_issue
        if self.capacity_issue == "non_monotonic":
            return "non_monotonic_capacity"
        return self.capacity_issue or self.finding.reason

    def incompatible(self, other: "Probe") -> str | None:
        if self.attempt == other.attempt:
            return "same_observation"
        if self.protocol != VERSION or self.protocol != other.protocol:
            return "measurement_protocol_changed"
        if self.case.key() != other.case.key():
            return "workload_settings_changed"
        if self.generation != other.generation:
            return "generation_settings_changed"
        if self.case.input_tokens is not None or self.case.family == "numerical":
            if self.tokenizer != other.tokenizer:
                return "tokenizer_mismatch"
            kind, key, _ = self.tokenizer
            if kind not in ("bytes", "tokenizers") or (kind == "tokenizers" and not key):
                return "unknown_tokenizer_mapping"
        if self.case.family == "numerical" and self.case.scenario == "prefill":
            if self.renderer != other.renderer:
                return "rendered_prefix_mismatch"
            if self.renderer is None or not self.renderer[1]:
                return "rendered_prefix_unverified"
        if self.inputs != other.inputs:
            return "different_input_or_sampling"
        if self.case.records != other.case.records:
            return "retrieval_definition_changed"
        return None


def replies(path: Path, count: int) -> tuple[tuple[str, ...], tuple[str | None, ...], bool]:
    fingerprints = set()
    rejected = False
    sources = []
    for i in range(count):
        raw = read_json(path / f"response-{i}.json")
        rejected |= raw.get("error") == "capacity_failure"
        fingerprints.update(values(raw.get("fingerprint"), raw.get("raw", [])))
        source = None
        if raw.get("decode_tokens_per_second") is not None:
            reported = any(
                number((item.get("timings") or {}).get("predicted_per_second")) is not None
                for item in raw["raw"]
            )
            source = "server" if reported else "client_stream"
        sources.append(source)
    return tuple(sorted(fingerprints)), tuple(sources), rejected


def argument_forms(raw: Json, calls: list[Json]) -> list[str]:
    """The serving client accepts JSON argument objects in addition to strings.
    Only strings preserve the exact serialization, including with older clients.
    """
    forms = ["absent"] * len(calls)
    for packet in raw["raw"]:
        for choice in packet.get("choices") or []:
            message = choice.get("message") or choice.get("delta") or {}
            for i, call in enumerate(message.get("tool_calls") or []):
                slot = call.get("index", i)
                args = call["function"].get("arguments")
                if args is None:
                    continue
                if type(slot) is not int or not 0 <= slot < len(calls):
                    raise IntegrityError("Unexpected tool call index")
                kind = (
                    "string"
                    if isinstance(args, str)
                    else "object"
                    if isinstance(args, dict)
                    else "unknown"
                )
                forms[slot] = kind if forms[slot] in {"absent", kind} else "unknown"
    return forms


def renderer_identity(system: Json, raw: Json) -> tuple[str, bool]:
    """Bind the chat renderer and any supplied evidence about the formatted IDs."""
    fields = ["relay_revision", "tokenizer", "tokenizer_revision"]
    chat = system.get("interface", {}).get("input_mode") == "chat"
    if chat:
        fields.extend(("template", "template_revision"))
    serving = (system.get("deployment") or {}).get("serving_settings", {})
    known = any(
        type(value) is int or (isinstance(value, str) and value.strip())
        for value in (serving.get("template"), serving.get("template_revision"))
    )
    stamps = [
        trace["prefix_sha256"]
        for packet in raw["raw"]
        if isinstance(trace := packet.get("llm_analysis"), dict) and "prefix_sha256" in trace
    ]
    stamp = stamps[0] if stamps else None
    valid = not stamps or (
        isinstance(stamp, str)
        and len(stamp) == 64
        and all(c in "0123456789abcdef" for c in stamp)
        and all(v == stamp for v in stamps)
    )
    key = digest([{k: serving[k] for k in fields if k in serving}, stamp])
    return key, valid and (not chat or known or bool(stamps))


def read_probe(
    row: Json, case_path: Path, item: Selection, index: Json, system: Json, checks: CapacityChecks
) -> Probe:
    if row["schema_version"] != 1:
        raise Invalid("Unsupported measurement case schema")
    case = Case.model_validate(row["case"])
    finding = Finding.model_validate(row["finding"])
    if finding.evidence != case_path.name or row["case"] != read_json(case_path / "case.json"):
        raise IntegrityError("Measurement case does not match the journal")
    count = row["requests"]
    if count != (1 if case.scenario == "decode" else case.parallelism) and (
        count != 0 or finding.verdict not in ("unsupported", "inconclusive")
    ):
        raise IntegrityError("Incorrect number of observations in case")
    requests = [read_json(case_path / f"request-{i}.json") for i in range(count)]
    if input_identity(requests) != row["input_sha256"]:
        raise IntegrityError("Base request identity differs")
    for body in requests:
        if body.get("model") != system.get("model"):
            raise IntegrityError("Routing model differs from saved system")
    deterministic = bool(requests) and all(
        body.get("temperature") == 0 or type(body.get("seed")) is int for body in requests
    )
    try:
        fingerprints, sources, rejected = replies(case_path, count)
    except Invalid:
        fingerprints, sources, rejected = (), (None,) * count, False
        finding = Finding(
            verdict="inconclusive",
            reason="unverified_server_fingerprint",
            evidence=finding.evidence,
        )
    if (
        case.family == "performance"
        and finding.verdict == "confirmed"
        and not client_overlap(case.parallelism, row["details"])
    ):
        finding = Finding(
            verdict="inconclusive",
            reason="concurrent_client_load_unverified",
            evidence=finding.evidence,
        )
    renderer = None
    if case.scenario == "prefill" and finding.verdict == "confirmed":
        raw = read_json(case_path / "response-0.json")
        renderer = renderer_identity(system, raw)
        try:
            alternatives(raw["raw"], index.get("tokenizer"))
        except MissingDistribution as exc:
            finding = Finding(verdict="inconclusive", reason=str(exc), evidence=finding.evidence)
    if case.scenario == "decode" and finding.verdict == "confirmed":
        raw = read_json(case_path / "response-0.json")
        confirmed = decode_samples(requests[0], Reply(raw=raw["raw"]), None)
        if confirmed != row["details"]["distributions"]:
            raise IntegrityError("Archived batch membership or token observation differs")
    if case.family in ("functional", "load") and finding.verdict == "confirmed":
        raw = read_json(case_path / "response-0.json")
        answer = row["details"]["answer"]
        if any(answer[k] != raw[k] for k in ("text", "tool_calls", "finish")):
            raise IntegrityError("Stored answer differs from recorded response")
        row["details"]["argument_forms"] = argument_forms(raw, answer["tool_calls"])
    capacity = None
    retrieved = False
    if (
        case.family in ("capacity", "retrieval")
        and count
        and (finding.verdict == "confirmed" or finding.reason == "output_reservation_unverified")
    ):
        replies_at_point = [
            Reply(**read_json(case_path / f"response-{i}.json")) for i in range(count)
        ]
        group = row["details"]["group"]
        capacity = residency(
            case.model_copy(update={"family": "capacity"}), replies_at_point, group
        )
        available = residency(
            case.model_copy(update={"family": "retrieval"}), replies_at_point, group
        )
        if available.verdict != "confirmed" or any(r.error for r in replies_at_point):
            if finding.verdict == "confirmed":
                raise IntegrityError("Retrieval evidence does not establish the reported request")
        else:
            retrieved = bool(case.records)
    checks.observe(
        case,
        finding,
        explicit_rejection=rejected,
        verified=capacity is not None and capacity.verdict == "confirmed",
    )
    assert item.receipt
    return Probe(
        case=case,
        capacity=capacity,
        retrieved=retrieved,
        finding=finding,
        details=row["details"],
        inputs=row["input_sha256"],
        evidence=f"{item.evidence}/{case_path.name}/observation.json",
        attempt=item.receipt.active.id,
        repetition=item.job.repetition,
        generation=item.job.generation.model_dump(),
        tokenizer=(
            index.get("tokenizer"),
            index.get("tokenizer_sha256"),
            system.get("interface", {}).get("input_mode"),
        ),
        renderer=renderer,
        frozen=deterministic,
        protocol=index.get("protocol_version", "unknown"),
        fingerprints=fingerprints,
        controls=tuple(
            {
                **{
                    k: body[k]
                    for k in (
                        "seed",
                        "temperature",
                        "top_p",
                        "reasoning_effort",
                        "max_tokens",
                        "max_completion_tokens",
                        "top_k",
                    )
                    if k in body
                },
                **(
                    {"continuation_lengths": [len(s["continuation"]) for s in body["streams"]]}
                    if "streams" in body
                    else {}
                ),
            }
            for body in requests
        ),
        decode_sources=sources,
    )


def reviewed_capacity(
    item: Selection, profile: Json, system: Json, index: Json, probes: list[Probe], rows: list[Json]
) -> Json:
    """Check that the marker describes the frozen plan without manufacturing any probes."""
    from ..base.repeats import RepeatChecks

    decision = item.job.capacity_review
    marker = index.get("capacity_review")
    points = index.get("inherited_points")
    if not decision:
        if marker is not None or points:
            raise IntegrityError("Unexpected capacity inheritance")
        return {}
    if decision.target_sha256 != digest([system, profile, item.job.generation.model_dump()]):
        raise IntegrityError("Review target does not match the saved request")
    if (
        not isinstance(marker, dict)
        or not isinstance(points, list)
        or any(marker.get(k) != v for k, v in decision.summary().items())
        or marker.get("outcome") not in {"inherited", "direct_check"}
        or bool(points) != (marker["outcome"] == "inherited")
    ):
        raise IntegrityError("Capacity decision differs from the resolved plan")
    if points:
        if (
            not decision.proof
            or points != system["operating_points"]
            or index["verified_points"]
            or index["uncertainties"]
            or marker.get("recheck_reason")
            or any(p.case.family == "capacity" for p in probes)
        ):
            raise IntegrityError("Inconsistent inherited capacity record")
        checks = RepeatChecks()
        revised: set[str] = set()
        for p, row in zip(probes, rows, strict=True):
            # Validate an old decision using the findings the reviewer actually had.
            # The comparison still uses today's evidence checks on every probe.
            original = Finding.model_validate(row["finding"])
            if original != p.finding and not index.get("request_evidence_checked"):
                revised.add(p.finding.reason)
                checks.observe(p.case, original, p.details)
            else:
                checks.observe(p.case, p.finding, p.details)
            if (
                p.case.family == "retrieval"
                and {"parallelism": p.case.parallelism, "context": p.case.context} in points
                and not p.verified
            ):
                raise IntegrityError("Unverified reservation in the repeated retrieval")
        all_points = [Point.model_validate(s) for s in points]
        expected = Retrieval.model_validate(profile["retrieval"]).selected(all_points)
        if (
            len({f for p in probes for f in p.fingerprints}) > 1
            or not expected
            or expected[0].context != all_points[0].context
            or checks.complete(expected)
        ):
            raise IntegrityError("Insufficient repeat checks for inherited capacity")
        if revised:
            marker = {**marker, "reassessment": "inconclusive", "reasons": sorted(revised)}
    return {
        "capacity_review": marker,
        "inherited_points": points,
        **({"source_manifest_sha256": decision.proof.manifest_sha256} if decision.proof else {}),
    }


@dataclass
class Series:
    record: Record
    probes: list[Probe] = field(default_factory=list)
    skipped: list[tuple[Probe, str]] = field(default_factory=list)
    missing: list[tuple[Selection, str]] = field(default_factory=list)
    controls: dict[str, tuple[Probe, Json]] = field(default_factory=dict)
    by_stamp: dict[str, list[Probe]] = field(default_factory=lambda: defaultdict(list))
    by_key: dict[str, list[Probe]] = field(default_factory=lambda: defaultdict(list))

    @classmethod
    def load(cls, source: Measurement) -> "Series":
        if not source.run.spec.ordered or set(source.run.spec.protocols) != {BASE}:
            raise Invalid("Expected an archive of base measurements")
        series = cls(record=source.record())
        profiles = {}
        observed: set[str] = set()
        for selected in source.jobs:
            path = selected.path
            receipt = selected.receipt
            if not path or not receipt or not (path / "index.json").exists():
                series.missing.append((selected, selected.missing))
                continue
            if receipt.result.grade_validity not in ("not_applicable", "under_review"):
                series.missing.append((selected, selected.missing))
                continue
            system = read_json(path / "system.json")
            if system != series.record.system:
                raise IntegrityError("Archived measurement uses a different system")
            index = read_json(path / "index.json")
            if index.get("schema_version") != 1:
                raise Invalid("Unsupported measurement journal version")
            profile = read_json(path / "measurement.json")
            corpus = digest(read_json(path / "corpus.json"))
            if (
                source.run.spec.corpus_digest and corpus != source.run.spec.corpus_digest
            ) or digest(
                {
                    "settings": profile,
                    "corpus": corpus,
                    "replay": index.get("replay_index_sha256"),
                }
            ) != selected.job.task_checksum:
                raise IntegrityError("Measurement inputs differ from the resolved job")
            profiles[digest(profile)] = profile
            series.record.capabilities[selected.evidence] = {
                k: index.get(k)
                for k in (
                    "observed_at",
                    "verified_points",
                    "prior_points",
                    "prior_capacity",
                    "uncertainties",
                    "unavailable",
                    "protocol_version",
                    "tokenizer",
                    "tokenizer_sha256",
                )
            }
            rows = observations(path)
            series.record.observations[selected.evidence]["case_times"] = {
                row["finding"]["evidence"]: row["finished_at"] for row in rows
            }
            if not rows:
                series.missing.append((selected, "empty_journal"))
                continue
            checks = CapacityChecks()
            probes = [
                read_probe(row, path / f"case-{i:06d}", selected, index, system, checks)
                for i, row in enumerate(rows)
            ]
            server_issue = None
            stamps = tuple(sorted({f for p in probes for f in p.fingerprints}))
            if stamps:
                probes = [replace(p, attempt_fingerprints=stamps) for p in probes]
            if len(stamps) > 1:
                server_issue = "server_fingerprint_changed"
            elif any(p.finding.reason == "unverified_server_fingerprint" for p in probes):
                server_issue = "unverified_server_fingerprint"
            recorded = set(index["uncertainties"])
            server_issue = server_issue or next(
                (s for s in SERVER_CONFLICTS if s in recorded), None
            )
            capacity_issue = checks.problem or next(
                (s for s in CAPACITY_CONFLICTS if s in recorded), None
            )
            if server_issue or capacity_issue:
                capabilities = series.record.capabilities[selected.evidence]
                capabilities["verified_points"] = []
                capabilities["uncertainties"] = sorted(
                    set(capabilities.get("uncertainties") or [])
                    | {v for v in (server_issue, capacity_issue) if v}
                )
                probes = [
                    replace(
                        p,
                        server_issue=server_issue,
                        capacity_issue=capacity_issue
                        if p.case.family in {"capacity", "retrieval", "numerical", "performance"}
                        else None,
                    )
                    for p in probes
                ]
            review = reviewed_capacity(selected, profile, system, index, probes, rows)
            if review:
                marker = review["capacity_review"]
                if marker.get("source"):
                    marker["source_status"] = (
                        "verified" if marker["source"] in source.dependencies else "unavailable"
                    )
                series.record.capabilities[selected.evidence].update(review)
                series.record.definitions.setdefault("capacity_reviews", []).append(
                    review["capacity_review"]
                )
            recovered = set()
            keep = []
            for probe in reversed(probes):
                if probe.case.warmup:
                    series.skipped.append((probe, "warmup"))
                elif probe.finding.verdict == "transient" and probe.stamp in recovered:
                    series.skipped.append((probe, "recovered_transient"))
                else:
                    if probe.ok:
                        recovered.add(probe.stamp)
                    keep.append(probe)
            for probe in reversed(keep):
                observed.update(probe.fingerprints)
                series.probes.append(probe)
                series.by_stamp[probe.stamp].append(probe)
                series.by_key[probe.coarse].append(probe)
                if probe.ok and probe.case.scenario == "decode" and probe.case.parallelism == 1:
                    for sample in probe.details["distributions"]:
                        key = control_key(probe, sample)
                        if key in series.controls:
                            raise IntegrityError("Ambiguous isolated decode control")
                        series.controls[key] = (probe, sample)
        series.record.definitions["measurement_profiles"] = list(profiles.values())
        series.record.definitions["fingerprints"] = sorted(observed)
        return series


def control_key(probe: Probe, sample: Json) -> str:
    return digest(
        [
            probe.repetition,
            probe.generation,
            probe.tokenizer,
            probe.case.probability_depth,
            sample["prefix_sha256"],
            sample["prefix_tokens"],
            sample["stream"],
            sample["document"],
            sample["step"],
            sample["slot"],
            sample["cache_state"],
            sample["forced_token"],
        ]
    )


class Match:
    """Each candidate case can support only one repetition per reference."""

    def __init__(self, right: Series, reference: Series):
        self.right = right
        self.used: set[str] = set()
        # A nearby mismatch must never consume the only exact input needed later.
        self.reserved = {
            candidate.evidence: expected.evidence
            for key, candidates in right.by_stamp.items()
            for candidate, expected in zip(
                candidates, reference.by_stamp.get(key, []), strict=False
            )
        }

    def take(self, probe: Probe) -> Probe | None:
        for index, key in [(self.right.by_stamp, probe.stamp), (self.right.by_key, probe.coarse)]:
            for candidate in index.get(key, ()):
                if (
                    candidate.evidence not in self.used
                    and self.reserved.get(candidate.evidence, probe.evidence) == probe.evidence
                ):
                    self.used.add(candidate.evidence)
                    return candidate
        return None
