"""Replay archived inputs verbatim and export a new, non-overwriting endpoint profile."""

from pathlib import Path

from ..config import INVALID_CAPACITY, CapacityEvidence, EndpointProfile, Point
from ..files import Invalid, digest, joined, load_config, read_config, read_json, write_json
from ..state import LivePlan, checked
from ..storage import verify
from .checks import Case
from .consistency import archived_problem
from .evidence import Journal, input_identity, observations
from .settings import supported


def source_attempt(folder: Path, attempt_id: str) -> Path:
    verify(folder)
    live = checked(folder / "status.json", LivePlan)
    for job_id, progress in live.jobs.items():
        if not any(a.id == attempt_id for a in progress.attempts):
            continue
        path = folder / "native" / job_id / attempt_id
        if not (path / "index.json").is_file() or not (path / "measurement.json").is_file():
            raise Invalid("Expected an indexed base measurement attempt")
        return path
    raise Invalid("Unknown source attempt")


async def replay(log: Journal, path: Path, effort: str | None) -> tuple[list[Point], list[str]]:
    original = await joined(read_json, path / "system.json")

    def requests(number: int, count: int, checksum: str) -> list[dict]:
        bodies = []
        for j in range(count):
            body = read_json(path / f"case-{number:06d}" / f"request-{j}.json")
            body["model"] = log.client.profile.endpoint.model
            bodies.append(body)
        if input_identity(bodies) != checksum:
            raise Invalid("Replay request identity mismatch")
        return bodies

    current = log.client.profile.identity()
    old = original.get("interface", {})
    new = current.get("interface", {})
    confirmed: list[Point] = []
    failures: list[Point] = []
    uncertainties: list[str] = []
    before = await joined(observations, path)
    has_capacity = any(row["case"]["family"] == "capacity" for row in before)
    prior_valid = log.client.profile.prior_verified()
    schedule = list(enumerate(before))
    if has_capacity:
        # A late recheck can follow the very retrieval which prompted it. Keep
        # the original request IDs when replaying the prerequisites first.
        first_use = next(
            (i for i, row in schedule if row["case"]["family"] not in ("capacity", "load")),
            len(schedule),
        )
        schedule.sort(
            key=lambda pair: pair[0] >= first_use and pair[1]["case"]["family"] != "capacity"
        )
    for i, record in schedule:
        case = Case.model_validate(record["case"])
        count = record["requests"]
        if (
            not has_capacity
            and not prior_valid
            and case.family in ("numerical", "retrieval", "performance")
        ):
            await log.missing(case, "no_verified_operating_point")
            continue
        if not count:
            await log.missing(case, "source_had_no_matching_input")
            continue
        if (
            has_capacity
            and case.family not in ("capacity", "load")
            and not (case.family == "functional" and not confirmed and log.fixed_allowed())
            and (
                "non_monotonic" in uncertainties
                or not supported(confirmed, case.parallelism)
                or case.context > supported(confirmed, case.parallelism)
            )
        ):
            await log.missing(case, "outside_reconfirmed_points")
            continue
        if case.input_tokens is not None and any(
            old.get(k) != new.get(k)
            for k in ("tokenizer", "tokenizer_sha256", "framing_tokens", "input_mode")
        ):
            await log.missing(case, "different_input_encoding")
            continue
        bodies = await joined(requests, i, count, record["input_sha256"])
        if any(
            "streams" not in b
            and (
                ("seed" in b) != log.client.options.send_seed
                or ("temperature" in b) != log.client.options.send_temperature
            )
            for b in bodies
        ):
            await log.missing(case, "sampling_controls_changed")
            continue
        if any(b.get("reasoning_effort") != effort for b in bodies):
            await log.missing(case, "reasoning_effort_changed")
            continue
        if any(log.client.profile.supports_effort != ("reasoning_effort" in b) for b in bodies):
            await log.missing(case, "effort_support_changed")
            continue
        if case.family not in ("load", "capacity") and has_capacity:
            log.points = confirmed
        result = await log.execute(case, bodies)
        if case.family == "capacity" and result.verdict == "confirmed":
            confirmed.append(Point(parallelism=case.parallelism, context=case.context))
        if case.family == "capacity" and result.verdict == "capacity_failure":
            failures.append(Point(parallelism=case.parallelism, context=case.context))
        if not uncertainties and any(
            good.parallelism >= bad.parallelism and good.context >= bad.context
            for good in confirmed
            for bad in failures
        ):
            uncertainties.append("non_monotonic")
    return confirmed, uncertainties


def update_profile(
    folder: Path, attempt_id: str, original: Path, output: Path, *, root: Path | None = None
) -> None:
    from ..managed import output_path

    output = output_path(output, root, suffix=None)
    if output.exists() or output.is_symlink():
        raise Invalid("Choose a new profile filename")
    origin = source_attempt(folder, attempt_id)
    identity = read_json(origin / "system.json")
    profile = load_config(original, EndpointProfile)
    if profile.identity() != identity:
        raise Invalid("Endpoint declaration differs from the measured system")
    data = read_json(origin / "index.json")
    points = [Point.model_validate(p) for p in data["verified_points"]]
    if (
        not points
        or INVALID_CAPACITY.intersection(data["uncertainties"])
        or data.get("inherited_points")
        or archived_problem(origin)
    ):
        raise Invalid("No consistent new capacity observations")
    best = {
        p.parallelism: supported(
            [v for v in points if v.parallelism == p.parallelism], p.parallelism
        )
        for p in points
    }
    # A coarse search may observe a strictly better point at higher
    # parallelism. Keep the nondominated envelope without inventing a test.
    best = {p: c for p, c in best.items() if not any(k > p and v > c for k, v in best.items())}
    # Reference the private file for additional settings, without copying secrets.
    updated = read_config(original)
    for key in ("endpoint", "monitoring"):
        if updated.get(key):
            updated[key].pop("api_key", None)
    if profile.interface and profile.interface.tokenizer_file:
        import os

        updated["interface"]["tokenizer_file"] = os.path.relpath(
            original.parent / profile.interface.tokenizer_file, output.parent
        )
    updated["operating_points"] = [
        {"parallelism": p, "context": c} for p, c in sorted(best.items())
    ]
    revised = EndpointProfile.model_validate(updated)
    updated["capacity_evidence"] = CapacityEvidence(
        run_id=read_json(folder / "manifest.json")["run_id"],
        attempt_id=attempt_id,
        observed_at=data["observed_at"],
        deployment_sha256=digest(revised.identity()),
        uncertainties=data["uncertainties"],
    ).model_dump()
    EndpointProfile.model_validate(updated)
    write_json(output, updated, replace=False)
