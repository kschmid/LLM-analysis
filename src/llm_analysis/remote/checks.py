"""Execution requirements are checked on the machine that will run the job."""

import platform
import subprocess
import time
from functools import lru_cache
from pathlib import Path

from ..base.settings import BASE
from ..config import EndpointProfile, Worker
from ..files import IntegrityError, Invalid, digest, file_digest
from ..installation import Workspace
from ..planning import Job, Resolved
from ..provenance import runtime
from ..resources import AgentInfo, Sample, architecture
from ..transport import authorization


def cpu_description() -> tuple[str, set[str]]:
    if platform.system() == "Linux":
        blocks = Path("/proc/cpuinfo").read_text().split("\n\n")
        rows = [
            {
                line.split(":", 1)[0].strip().lower(): line.split(":", 1)[1].strip()
                for line in block.splitlines()
                if ":" in line
            }
            for block in blocks
        ]
        vendors = set()
        feature_sets = []
        for row in rows:
            if "processor" not in row:
                continue
            vendors.add(row.get("vendor_id", row.get("cpu implementer", "")))
            feature_sets.append(set(row.get("flags", row.get("features", "")).casefold().split()))
        return (
            next(iter(vendors)) if len(vendors) == 1 else "",
            set.intersection(*feature_sets) if feature_sets else set(),
        )
    if platform.system() == "Darwin":

        def sysctl(name: str) -> str:
            return subprocess.run(
                ["/usr/sbin/sysctl", "-n", name], timeout=5, capture_output=True, text=True
            ).stdout.strip()

        brand = sysctl("machdep.cpu.brand_string")
        vendor = sysctl("machdep.cpu.vendor") or ("Apple" if brand.startswith("Apple ") else "")
        flags = set(
            (sysctl("machdep.cpu.features") + " " + sysctl("machdep.cpu.leaf7_features"))
            .casefold()
            .split()
        )
        return vendor, flags
    return "", set()


def verify_host(worker: Worker) -> None:
    if worker.os.lower() != platform.system().lower() or architecture(worker.arch) != architecture(
        platform.machine()
    ):
        raise Invalid("Local worker declaration does not match the host")
    if worker.cpu_vendor or worker.instructions:
        vendor, features = cpu_description()
        if worker.cpu_vendor and vendor.casefold() != worker.cpu_vendor.casefold():
            raise Invalid("Unconfirmed worker CPU vendor")
        if not {i.casefold() for i in worker.instructions} <= features:
            raise Invalid("Unconfirmed worker CPU instruction set")


@lru_cache(maxsize=32)
def _load_tokenizer(filename: str, checksum: str) -> None:
    from ..base.corpus import Codec
    from ..config import Interface

    # Cache only successful validation and never retain the model or credentials.
    Codec(Interface(tokenizer="tokenizers", tokenizer_file=filename, tokenizer_sha256=checksum))


@lru_cache(maxsize=32)
def _sample_digest(path: Path, identity: tuple[int, ...]) -> str:
    """Avoid rereading a large vocabulary on every one-second monitoring tick."""
    return file_digest(path)


def client_error(
    profile: EndpointProfile, *, tokenizer: bool = True, sample: bool = False
) -> str | None:
    try:
        authorization(profile)
    except Invalid:
        return "missing_endpoint_credentials"
    interface = profile.interface
    if tokenizer and interface and interface.tokenizer_file:
        from ..base.corpus import TokenizerUnavailable

        try:
            path = Path(interface.tokenizer_file)
            if sample:
                s = path.stat()
                # Filesystem timestamps may have tick precision. Never cache two
                # same-size writes from the same clock tick as one stable file.
                checksum = (
                    file_digest(path)
                    if time.time_ns() - s.st_ctime_ns < 2_000_000_000
                    else _sample_digest(
                        path, (s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns)
                    )
                )
            else:
                checksum = file_digest(path)
            if checksum != interface.tokenizer_sha256:
                return "tokenizer_checksum_mismatch"
            _load_tokenizer(interface.tokenizer_file, checksum)
        except TokenizerUnavailable:
            return "missing_tokenizers_package"
        except IntegrityError:
            return "tokenizer_checksum_mismatch"
        except Invalid:
            return "invalid_tokenizer"
        except OSError:
            return "missing_tokenizer_file"
    return None


def suite_key(workspace: Workspace, benchmark: str) -> str:
    if benchmark in workspace.prepared:
        return workspace.prepared[benchmark][0].sha256
    return digest(
        [
            workspace.definitions[benchmark].model_dump(),
            workspace.network(benchmark),
            workspace.suites[benchmark].model_dump(),
        ]
    )


def unavailable(workspace: Workspace) -> dict[str, str]:
    failures = {}
    if not workspace.fixtures:
        for name, profile in workspace.endpoints.items():
            error = client_error(profile, tokenizer=BASE in workspace.definitions, sample=True)
            if error:
                failures[name] = error
    return failures


def describe(workspace: Workspace, worker: Worker, instance: str, owner: str | None) -> AgentInfo:
    return AgentInfo(
        instance=instance,
        worker=worker,
        runtime=runtime(),
        owner=owner,
        resource_policy=digest(workspace.resources.model_dump()),
        endpoints={k: digest(v.identity()) for k, v in workspace.endpoints.items()},
        suites={k: suite_key(workspace, k) for k in workspace.definitions},
        fixture=workspace.fixtures is not None,
        unavailable=unavailable(workspace),
    )


def difference(
    workspace: Workspace, worker: Worker, sample: Sample, spec: Resolved, job: Job
) -> str | None:
    info = sample.agent
    if sample.connection_error:
        return sample.connection_error
    if not info:
        return "worker_unreachable"
    if worker != info.worker:
        return "worker_identity"
    if (info.runtime.core, info.runtime.source_sha256) != (runtime().core, runtime().source_sha256):
        return "worker_release"
    if info.resource_policy != digest(workspace.resources.model_dump()):
        return "worker_policy"
    if info.fixture != (workspace.fixtures is not None):
        return "worker_mode"
    if info.endpoints.get(spec.endpoint_id) != digest(spec.system):
        return "endpoint_identity"
    if info.suites.get(job.benchmark) != suite_key(workspace, job.benchmark):
        return "benchmark_identity"
    error = info.unavailable.get(spec.endpoint_id)
    if error and (
        job.benchmark == BASE
        or (error == "missing_endpoint_credentials" and job.benchmark in workspace.prepared)
    ):
        if job.benchmark in workspace.prepared:
            from ..bench.relay import requires_model

            if not requires_model(workspace.prepared[job.benchmark][0].manifest):
                return None
        return error
    return None
