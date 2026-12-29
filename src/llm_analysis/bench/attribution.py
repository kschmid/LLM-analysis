"""Bind each single-turn native review to its frozen task and a unique response."""

from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from ..files import IntegrityError, Invalid, digest
from ..files import read_evidence as read_json
from ..generation import Consumption, RequestWindow
from ..planning import Job
from ..state import Active
from ..transport import Reply
from .evidence import matching
from .models import LIMIT_FIELDS, Unit
from .termination import record_fault


def message(text: Any) -> str:
    if isinstance(text, str):
        return text
    if isinstance(text, list) and all(
        isinstance(item, dict) and item.get("type") in ("text", "reasoning") for item in text
    ):
        return "\n".join(str(item["text"]) for item in text if item["type"] == "text")
    raise Invalid("Unrecognized message content")


def wire_key(row: dict, *, episode: bool = False) -> str:
    if (
        row.get("status") != 200
        or row.get("faults")
        or row.get("termination") is None
        or record_fault(row, episode=episode)
        or not row.get("window")
        or row["window"].get("formatted_tokens") != row["input_tokens"]
        or row["output_tokens"] > row["window"]["allowance"]
    ):
        raise Invalid("No attributable completion")
    tokens = []
    for packet in row["response"]:
        for choice in packet.get("choices", []):
            body = choice.get("message") or choice.get("delta") or {}
            text = body.get("refusal") or body.get("content")
            if text is not None:
                tokens.append(message(text))
    return digest([digest(row["parameters"]["messages"]), "".join(tokens)])


class SingleTurn:
    def __init__(self, root: Path, unit: Unit, *, partial: bool = False):
        self.samples = read_json(root / "launch.json")["binding"]["samples"]
        self.wire: dict[str, deque[int]] = defaultdict(deque)
        files = sorted(matching(root / "requests", "*.json"))
        if (not partial and len(files) != sum(map(len, unit.samples.values()))) or set(
            self.samples
        ) != set(unit.samples):
            raise Invalid("Incomplete sample coverage")
        for i, file in enumerate(files, 1):
            record = read_json(file)
            if record["call"] != i:
                raise Invalid("Ambiguous call sequence")
            if partial and (
                record.get("faults") or record.get("status") != 200 or record_fault(record)
            ):
                continue
            self.wire[wire_key(record)].append(i)

    def verify(self, subset: str, index: int, identity: str, row: dict, prediction: dict) -> int:
        frozen = self.samples[subset][index]
        messages = [{k: v for k, v in m.items() if k != "id"} for m in row["messages"][:-1]]
        response = row["messages"][-1]
        choices = prediction["model_output"]["choices"]
        key = digest([frozen["request"], message(response["content"])])
        if (
            frozen["id"] != str(row["index"])
            or frozen["identity"] != identity
            or frozen["review"] != digest([messages, row["target"]])
            or (
                "metadata" in frozen
                and (
                    digest(prediction.get("metadata") or {}) != frozen["metadata"]
                    or digest(row["sample_score"].get("sample_metadata") or {})
                    != frozen["metadata"]
                )
            )
            or (
                "metadata" in frozen
                and row["sample_score"]["score"].get("prediction") != message(response["content"])
            )
            or response["role"] != "assistant"
            or len(choices) != 1
            or choices[0]["message"] != response
            or not self.wire[key]
        ):
            raise Invalid("Sample, model response or target changed")
        return self.wire[key].popleft()


def verified_deadline(row: dict, job: Job, launch: dict, expected: dict | None) -> bool:
    """Compare the wire clock to the accepted job and frozen declaration."""
    seconds = row.get("timeout_seconds")
    scope = job.sources.get("request_timeout_scope")
    reported = row.get("timeout_policy")
    assigned = job.timeouts.get("request")
    if not scope:
        # Older journals can contain a clock with no declared origin. They
        # describe client-side settings, never a new end-to-end deadline.
        return (
            reported is None
            and launch.get("request_timeout_scope") is None
            and row.get("timeout_scope") is None
            and (seconds is None or (type(seconds) in (float, int) and seconds == assigned))
        )
    policy = expected or {"kind": job.sources["request_timeout"]}
    return (
        type(seconds) in (float, int)
        and seconds == assigned
        and reported == policy
        and reported.get("kind") == job.sources["request_timeout"]
        and row.get("timeout_scope") == scope
        and launch.get("request_timeout_scope") == scope
    )


def verify_requests(
    native: Path,
    active: Active,
    job: Job,
    launch: dict,
    *,
    episode: bool = False,
    termination_faults: set[str] | None = None,
    timeout_policy: dict | None = None,
    deadline_mismatches: set[int] | None = None,
) -> bool:
    """Check successful wire records against the authorized model and effective budgets."""
    consumed = Consumption()
    try:
        if digest(launch["claim"]) != digest(active.claim.model_dump()):
            return False
        system = launch["system"]
        interface = system.get("interface") or {}
        output_field = interface.get("output_field", "max_tokens")
        effort = job.generation.reasoning_effort
        if bool(effort) != system["supports_effort"]:
            return False
        for path in sorted(matching(native / "requests", "*.json")):
            row = read_json(path)
            if row.get("faults"):
                # Only account() sets count_source. A rejected completion may
                # spend its budget, while a torn packet never reached that step.
                tokens = row.get("output_tokens")
                if row.get("count_source") and type(tokens) is int and tokens >= 0:
                    consumed = consumed.add(tokens)
                continue
            if not verified_deadline(row, job, launch, timeout_policy):
                if deadline_mismatches is None:
                    return False
                deadline_mismatches.add(row["call"])
            params = row["parameters"]
            window = RequestWindow.model_validate(row["window"])
            if (
                window.context != active.claim.context
                or window.parallelism != active.claim.reserved_parallelism
                or window.endpoint_ceiling != system["output_ceiling"]
                or window.published_limits != job.generation.published_token_limits
                or window.consumed != consumed
                or window.reasoning_effort != effort
                or params["model"] != system["model"]
                or params.get("reasoning_effort") != effort
                or row.get("effective_effort") != effort
                or row.get("reasoning_effort") != effort
                or any(
                    getattr(job.generation, key) is not None
                    and getattr(job.generation, key) != params.get(key)
                    for key in ("temperature", "seed", "top_p")
                )
            ):
                return False
            limits = {
                k: v for k, v in params.items() if k.lower().replace("-", "_") in LIMIT_FIELDS
            }
            if window.allowance == 0:
                if (
                    limits
                    or row["termination"] not in ("published_limit", "context")
                    or row.get("response")
                ):
                    return False
                continue
            if interface.get("count_route"):
                if (
                    limits != {output_field: window.allowance}
                    or row.get("count_source") != interface["count_route"]
                ):
                    return False
            elif (
                limits
                or not system.get("omitted_output")
                or window.published_limits
                or row.get("count_source") != "response_usage"
            ):
                return False
            response = Reply()
            for packet in row["response"]:
                response.add(packet, 0, streaming=bool(params.get("stream")))
            if (
                response.error
                or not response.finish
                or row["status"] != 200
                or response.finish != row["termination"]
                or response.prompt_tokens != row["input_tokens"]
                or response.prompt_tokens != window.formatted_tokens
                or response.generated_tokens is None
                or response.generated_tokens != row["output_tokens"]
                or response.generated_tokens > window.allowance
            ):
                return False
            if fault := record_fault(row, episode=episode):
                if termination_faults is None:
                    return False
                # Preserve legitimate siblings of a failed call in an older journal.
                # Complete grades are barred by the same fault as in live execution.
                termination_faults.add(fault)
            consumed = consumed.add(response.generated_tokens)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, Invalid, IntegrityError):
        return False
    return True
