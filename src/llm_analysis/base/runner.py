"""Run one standard measurement job or an exact replay through the shared scheduler."""

from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from ..config import Interface, Point
from ..execution import Outcome, Work
from ..files import IntegrityError, Invalid, digest, file_digest, read_json, write_json
from ..planning import Job
from ..protocols import Result
from ..state import Active, evidence_files
from .corpus import Codec, Corpus, generate, preserve
from .evidence import Journal
from .replay import replay, source_attempt
from .session import Session
from .settings import BASE, VERSION
from .transport import Connection

if TYPE_CHECKING:
    from ..installation import Workspace


def commit_outcome(work: Work, result: Result) -> Outcome:
    files = evidence_files(work.native)
    record = {
        "attempt_id": work.active.id,
        "job_id": work.job.id,
        "identity": work.job.identity,
        "result": result.model_dump(),
        "index": file_digest(work.native / "index.json"),
        "files": files,
    }
    write_json(work.native / "outcome.json", {**record, "_sha256": digest(record)}, replace=False)
    return Outcome(
        result, files={**files, "outcome.json": file_digest(work.native / "outcome.json")}
    )


def recover_outcome(active: Active, job: Job, native: Path) -> Outcome | None:
    path = native / "outcome.json"
    if not path.exists():
        return None
    data = read_json(path)
    checksum = data.pop("_sha256", None)
    files = evidence_files(native)
    files.pop("outcome.json")
    if (
        checksum != digest(data)
        or data["attempt_id"] != active.id
        or data["job_id"] != job.id
        or data["identity"] != job.identity
        or data["index"] != file_digest(native / "index.json")
        or files != data.get("files")
    ):
        raise IntegrityError("Recovered outcome differs from the original job")
    return Outcome(
        Result.model_validate(data["result"]), files={**files, "outcome.json": file_digest(path)}
    )


class BaseRunner:
    def __init__(
        self,
        workspace: "Workspace",
        root: Path,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.workspace = workspace
        self.store = root / workspace.storage.datasets.store / "corpora"
        self.transport = transport

    async def __call__(self, work: Work) -> Outcome:
        cfg = self.workspace.measurements
        if (
            not cfg
            or work.protocol.harness != BASE
            or work.protocol.harness_version != VERSION
            or work.job.task != cfg.id
        ):
            raise Invalid("No matching measurement profile")
        codec = Codec(work.profile.interface or Interface())
        origin = self.workspace.replay
        source = source_attempt(Path(origin.archive), origin.attempt_id) if origin else None
        origin_sha = file_digest(source / "index.json") if source else None
        corpus = (
            Corpus.model_validate(read_json(source / "corpus.json")) if source else generate(cfg)
        )
        key = digest(
            {
                "settings": cfg.model_dump(),
                "corpus": digest(corpus.model_dump()),
                "replay": origin_sha,
            }
        )
        if key != work.job.task_checksum:
            raise Invalid("Measurement definition changed after submission")
        preserve(corpus, self.store)
        write_json(work.native / "corpus.json", corpus.model_dump(), replace=False)
        write_json(work.native / "system.json", work.profile.identity(), replace=False)
        write_json(work.native / "measurement.json", cfg.model_dump(), replace=False)
        client = Connection(work.profile, cfg.request_timeout_seconds, transport=self.transport)
        journal = Journal(work.native, client, codec)
        verified: list[Point] = []
        uncertainties: list[str] = []
        try:
            if source:
                verified, uncertainties = await replay(
                    journal, source, work.job.generation.reasoning_effort
                )
            else:
                session = Session(journal, cfg, corpus, work.job.generation)
                await session.run()
                if session.search:
                    verified = session.search.confirmed
                    uncertainties = session.search.uncertainties
        finally:
            await client.close()
        if source:
            uncertainties.extend(
                [
                    f"{c['reason']}/{c['path']}"
                    for c in journal.cases
                    if c["verdict"] in ("transient", "inconclusive", "unsupported")
                ]
            )
        index = journal.finish(
            [] if "non_monotonic" in uncertainties else verified,
            uncertainties=uncertainties,
            replay_index_sha256=origin_sha,
            protocol_version=VERSION,
            prior_capacity=work.profile.capacity_evidence.model_dump()
            if work.profile.capacity_evidence
            else None,
            prior_points=[p.model_dump() for p in work.profile.points()]
            if work.profile.prior_verified()
            else [],
            tokenizer=client.options.tokenizer,
            tokenizer_sha256=client.options.tokenizer_sha256,
            unavailable=["energy", "gpu_memory", "server_hardware_counters"],
        )
        cases = index["cases"]
        counts = {
            kind: sum(c["verdict"] == kind for c in cases)
            for kind in [
                "confirmed",
                "inconclusive",
                "unsupported",
                "transient",
                "capacity_failure",
            ]
        }
        partial = bool(
            uncertainties
            or counts["inconclusive"]
            or counts["unsupported"]
            or not cases
            or any(
                c["verdict"] in ("capacity_failure", "transient") and c["family"] != "capacity"
                for c in cases
            )
            or (counts["capacity_failure"] and not verified)
        )
        # A recovered transient is visible in the discovery log. Never score a missing trace.
        if counts["transient"] and not counts["confirmed"]:
            result = Result(
                grade_validity="ungraded",
                category="endpoint_unavailable",
                reason="no_response",
                measurements=counts,
            )
        elif partial:
            result = Result(
                grade_validity="under_review",
                category="unknown",
                reason="incomplete_evidence",
                measurements=counts,
            )
        else:
            result = Result(grade_validity="not_applicable", measurements=counts)
        return commit_outcome(work, result)
