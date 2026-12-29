"""Materialize a fresh disposable working tree. Bind a single native invocation."""

import copy
from pathlib import Path
from typing import Any

from ..execution import Work
from ..files import IntegrityError, Invalid, digest, write_json
from . import compose, enclave, host, images, loca, mirror, snapshots
from .models import Locked, Unit, checked_path
from .qualification import Qualification, check_software, native_limits
from .relay import compatible, requires_model


def command(
    work: Work, locked: Locked, unit: Unit, venv: Path, scratch: Path
) -> tuple[list[str], dict]:
    m = locked.manifest
    binding: dict[str, Any] = {}
    args = host.python(venv)
    if m.recipe.harbor:
        path = Path("data") / (unit.path or ".")
        binding = compose.prepared_copy(scratch / path, unit, m)
        binding.update(host.probe(venv, scratch, "binding", str(path)))
        if binding.get("task") != work.job.task or not binding.get("checksum"):
            raise Invalid("The application did not recognize the bound task")
        config = copy.deepcopy(m.configuration["requested"])
        config["tasks"] = [{"path": str(path)}]
        if requires_model(m):
            # Terminus uses model metadata to decide when to summarize. The relay
            # calculates the actual output window separately on every request.
            context = work.active.claim.context
            output = min(context, work.profile.output_ceiling or context)
            config["agents"][0]["kwargs"]["model_info"] = {
                "max_input_tokens": context,
                "max_output_tokens": output,
            }
        args += [str(venv / "bin/harbor"), "run", "--config", "job.json"]
    else:
        if m.recipe.evalscope and m.recipe.evalscope.dataset == loca.NAME:
            claim = work.active.claim
            if (
                not claim.exclusive
                or claim.context < loca.CONTEXT
                or claim.reserved_parallelism != 1
                or claim.streams != 1
            ):
                raise Invalid("LOCA requires an exclusive 262144-token stream")
            loca.materialize(scratch, unit.native["selection"])
        config = unit.native["requested"]
        args += [str(Path(__file__).with_name("probe.py")), "execute", "job.json"]
    write_json(scratch / "job.json", config, replace=False)
    if m.recipe.evalscope:
        actual = host.probe(venv, scratch, "attest", "job.json")
        proofs = actual["proofs"]
        if m.recipe.evalscope.dataset == loca.NAME:
            loca.attest(actual, unit, m)
        else:
            enclave.attest(scratch, actual, unit, m)
        if set(proofs) != set(unit.samples) or any(
            [row["id"] for row in rows] != unit.samples[subset]
            or [row["identity"] for row in rows] != unit.native["identities"][subset]
            for subset, rows in proofs.items()
        ):
            raise Invalid("Native examples changed before execution")
        binding = {"samples": proofs}
    return args, {"binding": binding, "config": config}


def prepare(
    runtime: Qualification, work: Work, locked: Locked, venv: Path, scratch: Path
) -> list[str]:
    job = work.job
    m = locked.manifest
    unit = m.units[job.task]
    if (
        digest(m.model_dump()) != locked.sha256
        or job.benchmark != m.recipe.definition.benchmark
        or job.task_checksum != digest([locked.sha256, unit.task.checksum])
        or work.protocol.network["initialization"]["sha256"] != locked.sha256
        or work.protocol.harness != m.recipe.definition.provider
        or not runtime.datasets.available(m.dataset)
    ):
        raise IntegrityError("Work no longer matches the verified installation")
    compatible(work.profile, job.generation, m, task=job.task)
    native_limits(locked, job.task, job.requirements)
    check_software(locked, venv, scratch)
    for key in set(unit.images.values()):
        if not images.verify_image(m.images[key]):
            raise Invalid("A required image changed after admission")
    prefix = checked_path(unit.path) if unit.path and unit.path != "." else None
    snapshots.unpack(
        runtime.datasets.location(m.dataset), scratch / "data", prefix=prefix, max_bytes=m.bytes
    )
    if m.recipe.verifier_repository:
        mirror.materialize(runtime.datasets.location(m.dataset), scratch, m, unit)
    args, evidence = command(work, locked, unit, venv, scratch)
    write_json(
        work.native / "launch.json",
        {
            "identity": job.identity,
            "task": job.task,
            "attempt": work.active.id,
            "lock": locked.sha256,
            "system": work.profile.identity(),
            "worker": work.worker.model_dump(),
            "claim": work.active.claim.model_dump(),
            "request_timeout_scope": job.sources.get("request_timeout_scope"),
            "network": unit.network,
            **evidence,
        },
        replace=False,
    )
    return args
