"""Record exact requests before transmission, then preserve outcomes and diagnostics."""

import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..config import Point
from ..files import atomic_bytes, canonical, digest, joined, now, read_json, write_json
from ..transport import Connection, Json, Reply, route
from .capacity import Finding
from .checks import Case, assess, residency
from .consistency import CapacityChecks, Fingerprints
from .corpus import Codec
from .repeats import RepeatChecks
from .settings import supported


def input_identity(bodies: list[Json]) -> str:
    """Routing model name is a declaration. Match the rest of the wire workload exactly."""
    return digest(
        [digest({k: v for k, v in request.items() if k != "model"}) for request in bodies]
    )


def _write_inputs(folder: Path, case: Case, bodies: list[Json]) -> tuple[str, list[bytes]]:
    write_json(folder / "case.json", case.model_dump(), replace=False)
    packets = []
    for i, body in enumerate(bodies):
        payload = canonical(body)
        atomic_bytes(folder / f"request-{i}.json", payload, replace=False)
        packets.append(payload)
    return input_identity(bodies), packets


async def _prepare(folder: Path, case: Case, bodies: list[Json]) -> tuple[str, list[bytes]]:
    return await joined(_write_inputs, folder, case, bodies)


class Journal:
    def __init__(self, path: Path, connection: Connection, codec: Codec):
        self.path = path
        self.client = connection
        self.codec = codec
        self.cases: list[Json] = []
        self.points = connection.profile.points()
        self.repeat: RepeatChecks | None = None
        self.servers = Fingerprints()
        self.capacity = CapacityChecks()
        self.accounting_conflict = False

    def _save(self, case: Case, finding: Finding, details: Json, key: str, count: int) -> Finding:
        folder = f"case-{len(self.cases):06d}"
        finding.evidence = folder
        if self.repeat:
            self.repeat.observe(case, finding, details)
        observation = {
            "schema_version": 1,
            "case": case.model_dump(),
            "input_sha256": key,
            "requests": count,
            "finding": finding.model_dump(),
            "details": details,
            "finished_at": now(),
        }
        write_json(self.path / folder / "observation.json", observation, replace=False)
        self.cases.append(
            {
                "path": folder,
                "sha256": digest(observation),
                "family": case.family,
                "verdict": finding.verdict,
                "reason": finding.reason,
            }
        )
        return finding

    async def missing(self, case: Case, reason: str) -> Finding:
        return await joined(self._missing, case, reason)

    def _missing(self, case: Case, reason: str) -> Finding:
        folder = self.path / f"case-{len(self.cases):06d}"
        write_json(folder / "case.json", case.model_dump(), replace=False)
        return self._save(case, Finding(verdict="unsupported", reason=reason), {}, digest([]), 0)

    def fixed_allowed(self) -> bool:
        """A missing tokenizer or trace cannot establish a capacity rejection."""
        return (
            not self.capacity.rejected and not self.servers.problem and not self.accounting_conflict
        )

    def request_limit(self, case: Case) -> int:
        if case.family == "functional" and not self.points and self.fixed_allowed():
            # The same bounded request is permitted in a standalone functional plan.
            # Do not publish or inherit the declared point as measured capacity.
            return supported(self.client.profile.points(), case.parallelism)
        return supported(self.points, case.parallelism)

    def validate(self, case: Case, bodies: list[Json]) -> str | None:
        endpoint = self.client.profile
        options = self.client.options
        if self.accounting_conflict:
            return "prior_formatted_length_conflict"
        maximum = self.request_limit(case)
        if not maximum or case.context > maximum:
            return "outside_target_profile"
        if endpoint.output_ceiling and case.reserved_output > endpoint.output_ceiling:
            return "endpoint_output_ceiling"
        if case.reserved_output >= maximum:
            return "no_input_budget"
        if (
            case.input_tokens
            and case.input_tokens + case.framing_tokens + case.reserved_output > maximum
        ):
            return "request_exceeds_context"
        if case.layout and max(case.layout) >= max(x.parallelism for x in self.points):
            return "physical_slot_unavailable"
        if case.scenario == "decode" and not options.decode_trace:
            return "unverified_decode_path"
        if case.family == "numerical" and not options.probabilities:
            return "probabilities_unavailable"
        if case.family == "functional" and not (
            (options.send_seed and "seed" in bodies[0])
            or (options.send_temperature and bodies[0].get("temperature") == 0)
        ):
            return "deterministic_sampling_unavailable"
        for body in bodies:
            if (
                ("temperature" in body and not options.send_temperature)
                or ("seed" in body and not options.send_seed)
                or (body.get("stream") and not options.stream)
            ):
                return "unsupported_sampling_or_streaming"
            if "slot_id" in body and not options.slot_control:
                return "slot_control_unavailable"
            if "reasoning_effort" in body and not endpoint.supports_effort:
                return "reasoning_control_unavailable"
            if "streams" in body:
                for s in body["streams"]:
                    if len(s["prefix"]) + len(s["continuation"]) + case.framing_tokens > maximum:
                        return "decode_exceeds_budget"
            if "streams" not in body and body.get(options.output_field) != case.reserved_output:
                return "output_control_mismatch"
        return None

    async def execute(self, case: Case, bodies: list[Json]) -> Finding:
        issue = await joined(self.validate, case, bodies)
        if issue:
            return await self.missing(case, issue)
        maximum = self.request_limit(case)
        estimates: list[int] = []
        source = "input_plus_framing"
        if case.scenario != "decode":
            if self.client.options.count_route:
                source = "endpoint_renderer"
                for body in bodies:
                    count = await self.client.count(body)
                    if count is None:
                        return await self.missing(case, "renderer_unavailable")
                    if (
                        case.input_tokens is not None
                        and count != case.input_tokens + case.framing_tokens
                    ):
                        return await self.missing(case, "renderer_length_mismatch")
                    estimates.append(count)
            elif case.input_tokens is not None:
                estimates = [case.input_tokens + case.framing_tokens] * len(bodies)
            else:
                bounds = self.client.options.fixed_input_bounds
                bound = bounds.get(case.scenario)
                if bound:
                    source = "declared_upper_bound"
                    estimates = [bound] * len(bodies)
                elif self.client.profile.operator_limits:
                    return await self.missing(case, "missing_formatted_input_bound")
                else:
                    # For a hosted service without a counter, screen out requests
                    # with too little room even for the plain text at a byte per
                    # token. This estimate never proves a capacity or operator cap.
                    for body in bodies:
                        content = body["messages"][0]["content"]
                        if isinstance(content, list):
                            content = "".join(part.get("text", "") for part in content)
                        if len(content.encode()) + case.reserved_output > maximum:
                            return await self.missing(case, "missing_formatted_input_bound")
                    source = "unavailable"
            if any(n + case.reserved_output > maximum for n in estimates):
                return await self.missing(case, "formatted_request_exceeds_context")
        folder = self.path / f"case-{len(self.cases):06d}"
        key, packets = await _prepare(folder, case, bodies)
        trace = case.family in ("capacity", "retrieval")
        group, answers, wall = await self.client.batch(
            packets, [route(b) for b in bodies], trace=trace
        )
        return await joined(
            self._capture,
            case,
            bodies,
            folder,
            key,
            packets,
            group,
            answers,
            wall,
            estimates,
            source,
            maximum,
        )

    def _capture(
        self,
        case: Case,
        bodies: list[Json],
        folder: Path,
        key: str,
        packets: list[bytes],
        group: str,
        answers: list[Reply],
        wall: float,
        estimates: list[int],
        source: str,
        maximum: int,
    ) -> Finding:
        for answer in answers:
            self.servers.add(answer.fingerprint, answer.raw)
        if self.repeat:
            if self.servers.problem:
                self.repeat.doubt = self.servers.problem
            elif (
                case.family == "retrieval"
                and any(
                    p.context == case.context and p.parallelism == case.parallelism
                    for p in self.points
                )
                and not any(a.error for a in answers)
            ):
                capacity = residency(case.model_copy(update={"family": "capacity"}), answers, group)
                if capacity.verdict != "confirmed":
                    self.repeat.doubt = capacity.reason
        for i, reply in enumerate(answers):
            write_json(folder / f"response-{i}.json", asdict(reply), replace=False)
        finding, details = assess(case, bodies, answers, wall, group, self.codec)
        details["input_accounting"] = {
            "source": source,
            "values": estimates,
            "reported": [a.prompt_tokens for a in answers],
            "supported_context": maximum,
        }
        if any(
            a.prompt_tokens is not None
            and (
                a.prompt_tokens + case.reserved_output > maximum
                or (source == "declared_upper_bound" and a.prompt_tokens > estimates[i])
                or (source == "endpoint_renderer" and a.prompt_tokens != estimates[i])
            )
            for i, a in enumerate(answers)
        ):
            self.accounting_conflict = True
            finding = Finding(verdict="inconclusive", reason="actual_formatted_length_conflict")
        self.capacity.observe(
            case,
            finding,
            explicit_rejection=any(a.error == "capacity_failure" for a in answers),
            verified=case.family == "capacity"
            or (
                case.family == "retrieval"
                and finding.verdict == "confirmed"
                and residency(
                    case.model_copy(update={"family": "capacity"}), answers, group
                ).verdict
                == "confirmed"
            ),
        )
        if case.family == "performance":
            deployment = self.client.profile.deployment
            gpu_count = deployment.serving_settings.get("gpu_count") if deployment else None
            details["gpu_count"] = gpu_count
            if (
                type(gpu_count) is int
                and gpu_count > 0
                and "aggregate_tokens_per_second" in details
            ):
                details["tokens_per_second_per_gpu"] = (
                    details["aggregate_tokens_per_second"] / gpu_count
                )
        details.update(
            group=group,
            wall_seconds=wall,
            request_sha256=[hashlib.sha256(p).hexdigest() for p in packets],
        )
        return self._save(case, finding, details, key, len(bodies))

    def finish(self, points: list[Point], **extra: Any) -> Json:
        data = {
            "schema_version": 1,
            "observed_at": now(),
            "cases": self.cases,
            "verified_points": [p.model_dump() for p in points],
            **extra,
        }
        write_json(self.path / "index.json", data, replace=False)
        return data


def observations(path: Path) -> list[Json]:
    """Read a completed attempt or the completed cases of an interrupted attempt."""
    index = path / "index.json"
    if not index.exists():
        return [read_json(p) for p in sorted(path.glob("case-*/observation.json"))]
    items = []
    for i, entry in enumerate(read_json(index)["cases"]):
        if entry["path"] != f"case-{i:06d}":
            raise ValueError("Invalid case sequence")
        item = read_json(path / entry["path"] / "observation.json")
        if digest(item) != entry["sha256"]:
            raise ValueError("Changed case observation")
        items.append(item)
    return items
