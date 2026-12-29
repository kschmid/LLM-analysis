"""Private request protocol between one scheduler and its trusted workers."""

from typing import Literal, Self

from pydantic import Field, model_validator

from ..config import Count, Name, Positive, Quantity, Schema, Text, Versioned
from ..execution import Outcome, Work
from ..files import Invalid, digest
from ..monitoring import UNITS, instant
from ..planning import Job
from ..protocols import SHA, Result
from ..resources import Binding, Observation
from ..state import Active, ExecutionTime

BLOCK = 512 * 1024
MAX_LINE = 8 * 1024 * 1024


class Ticket(Schema):
    attempt: Name
    plan: Name
    job: Name
    binding: Binding
    fingerprint: SHA


def ticket(active: Active) -> Ticket:
    claim = active.claim
    if not claim.remote:
        raise Invalid("No remote binding")
    return Ticket(
        attempt=active.id,
        plan=claim.plan,
        job=claim.job,
        binding=claim.remote,
        fingerprint=digest(active.model_dump(exclude={"stop"})),
    )


class Dispatch(Versioned):
    active: Active
    job: Job
    attempt_number: Positive
    endpoint: Name
    system_sha256: SHA
    protocol_sha256: SHA
    ordered: bool

    @classmethod
    def from_work(cls, work: Work, ordered: bool) -> Self:
        return cls(
            active=work.active.model_copy(deep=True),
            job=work.job,
            endpoint=work.profile.id,
            system_sha256=digest(work.profile.identity()),
            attempt_number=work.attempt_number,
            protocol_sha256=digest(work.protocol.model_dump()),
            ordered=ordered,
        )


class Report(Versioned):
    ticket: Ticket
    result: Result
    observations: list[Observation]
    files: dict[str, SHA]
    sizes: dict[str, Count]
    interval: ExecutionTime | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.files.keys() != self.sizes.keys():
            raise ValueError("File and size indexes differ")
        for key in self.files:
            parts = key.split("/")
            if any(part in ("", ".", "..") for part in parts) or "\\" in key or "\x00" in key:
                raise ValueError("Unsafe evidence path")
            if any("/".join(parts[:end]) in self.files for end in range(1, len(parts))):
                raise ValueError("File conflicts with a directory")
        return self

    def outcome(self) -> Outcome:
        return Outcome(self.result, self.observations, self.files, self.interval)


def seal(key: Ticket, outcome: Outcome) -> str:
    return digest(
        [
            key.model_dump(),
            outcome.result.model_dump(),
            [o.model_dump() for o in outcome.observations],
            outcome.files,
            outcome.interval.model_dump() if outcome.interval else None,
        ]
    )


class Request(Versioned):
    action: Literal["sample", "dispatch", "observe", "interrupt", "read", "ack"]
    ticket: Ticket | None = None
    registration: Binding | None = Field(default=None, exclude_if=lambda value: value is None)
    launch: Dispatch | None = None
    stop: Literal["pause", "cancel"] | None = None
    section: Literal["index", "evidence"] = "index"
    offset: Count = 0
    checksum: SHA | None = None

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.registration and self.action != "sample":
            raise ValueError("Registration is only allowed on a sample")
        if (self.ticket is None) != (self.action == "sample"):
            raise ValueError("Required ticket missing or unexpected")
        if (self.launch is not None) != (self.action == "dispatch"):
            raise ValueError("Expected launch only on dispatch")
        if self.launch and (ticket(self.launch.active) != self.ticket or self.launch.active.stop):
            raise ValueError("Launch does not match the ticket")
        if (self.stop is not None) != (self.action == "interrupt"):
            raise ValueError("Unexpected or missing stop action")
        if (self.checksum is not None) != (self.action in ("read", "ack")):
            raise ValueError("Expected a checksum for transfer")
        return self


class Completion(Schema):
    ticket: Ticket
    checksum: SHA
    size: Positive
    seal: SHA


class Client(Schema):
    source: Literal["client"]
    scope: Literal["attempt"]
    sampled_at: Text
    window_seconds: Quantity | None
    units: dict[str, str]
    active_requests: Count
    completed_requests: Count
    output_tokens_per_second: Quantity | None
    context_utilization_fraction: None
    unavailable: dict[Name, Name]


class Progress(Schema):
    phase: Name
    last_activity_at: Text
    last_activity_source: Name
    request_timeout_seconds: Quantity | None
    client: Client

    @model_validator(mode="after")
    def consistent(self) -> Self:
        instant(self.last_activity_at)
        instant(self.client.sampled_at)
        if self.client.units != UNITS or self.client.unavailable.keys() - UNITS.keys():
            raise ValueError("Unexpected client measurement")
        return self


class State(Schema):
    ticket: Ticket
    state: Literal["running", "ready", "absent", "acknowledged", "review", "waiting"]
    activity: Progress | None = None
    completion: Completion | None = None
    reason: Name | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.state == "ready") != (self.completion is not None):
            raise ValueError("Expected completion for a ready attempt only")
        if self.completion and self.completion.ticket != self.ticket:
            raise ValueError("Completion belongs to a different attempt")
        if self.activity and self.state != "running":
            raise ValueError("Unexpected worker telemetry")
        return self


class Marker(Schema):
    ticket: Ticket
    seal: SHA | None = None
