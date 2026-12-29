"""Run one standard measurement job or an exact replay through the shared scheduler."""

from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from ..config import Interface, Point
from ..execution import Outcome, Work
from ..files import IntegrityError, Invalid, digest, file_digest, joined, read_json, write_json
from ..outcomes import commit_outcome
from ..protocols import Result
from ..transport import Connection
from .corpus import Codec, Corpus, generate, preserve
from .evidence import Journal
from .replay import replay, source_attempt
from .review import validate_decision
from .session import Session
from .settings import BASE, VERSION, MeasurementProfile

if TYPE_CHECKING:
    from ..installation import Workspace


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

    def _prepare(
        self, work: Work
    ) -> tuple[MeasurementProfile, Codec, Path | None, str | None, Corpus]:
        cfg = self.workspace.measurements
        if (
            not cfg
            or work.protocol.harness != BASE
            or work.protocol.harness_version != VERSION
            or work.job.task != cfg.id
        ):
            raise Invalid("No matching measurement profile")
        try:
            codec = Codec(work.profile.interface or Interface())
        except (IntegrityError, OSError):
            raise Invalid("The tokenizer is unavailable or changed since admission") from None
        decision = work.job.capacity_review
        if decision:
            if self.workspace.replay:
                raise Invalid("Cannot apply a capacity review to a replay")
            validate_decision(decision, work.profile, cfg, work.job.generation)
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
        return cfg, codec, source, origin_sha, corpus

    async def __call__(self, work: Work) -> Outcome:
        work.activity.mark("preparation")
        cfg, codec, source, origin_sha, corpus = await joined(self._prepare, work)
        decision = work.job.capacity_review
        client = Connection(
            work.profile,
            cfg.request_timeout_seconds,
            transport=self.transport,
            activity=work.activity,
        )
        work.activity.mark("measurement")
        journal = Journal(work.native, client, codec)
        verified: list[Point] = []
        uncertainties: list[str] = []
        review_fields: dict = {}
        try:
            if source:
                verified, uncertainties = await replay(
                    journal, source, work.job.generation.reasoning_effort
                )
            else:
                session = Session(journal, cfg, corpus, work.job.generation)
                await session.run(conditional=bool(decision and decision.proof))
                if decision:
                    inherited = bool(decision.proof and not session.search)
                    review_fields = {
                        "capacity_review": {
                            **decision.summary(),
                            "outcome": "inherited" if inherited else "direct_check",
                            "recheck_reason": session.recheck,
                        },
                        "inherited_points": [p.model_dump() for p in session.points]
                        if inherited
                        else [],
                    }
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
        for issue in (journal.capacity.problem, journal.servers.problem):
            if issue:
                if issue not in uncertainties:
                    uncertainties.append(issue)
                verified = []
        work.activity.mark("collection")
        return await joined(
            self._finish,
            work,
            journal,
            verified,
            uncertainties,
            origin_sha,
            review_fields,
            settling=True,
        )

    def _finish(
        self,
        work: Work,
        journal: Journal,
        verified: list[Point],
        uncertainties: list[str],
        origin_sha: str | None,
        review_fields: dict,
    ) -> Outcome:
        client = journal.client
        index = journal.finish(
            [] if "non_monotonic" in uncertainties else verified,
            uncertainties=uncertainties,
            replay_index_sha256=origin_sha,
            protocol_version=VERSION,
            attempt_consistency_checked=True,
            request_evidence_checked=True,
            **review_fields,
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
        metrics: dict[str, str | int | float | bool] = dict(counts)
        if review_fields:
            metrics["capacity_source"] = review_fields["capacity_review"]["outcome"]
            if reason := review_fields["capacity_review"]["recheck_reason"]:
                metrics["capacity_recheck_reason"] = reason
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
                measurements=metrics,
            )
        elif partial:
            result = Result(
                grade_validity="under_review",
                category="unknown",
                reason="incomplete_evidence",
                measurements=metrics,
            )
        else:
            result = Result(grade_validity="not_applicable", measurements=metrics)
        return commit_outcome(work, result)
