"""Execution requirements are checked on the machine that will run the job."""

import platform
import subprocess
from functools import lru_cache
from pathlib import Path

from .config import EndpointProfile, Worker
from .files import IntegrityError, Invalid, file_digest
from .resources import architecture
from .transport import authorization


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
    from .base.corpus import Codec
    from .config import Interface

    # Cache only successful validation and never retain the model or credentials.
    Codec(Interface(tokenizer="tokenizers", tokenizer_file=filename, tokenizer_sha256=checksum))


def client_error(profile: EndpointProfile, *, tokenizer: bool = True) -> str | None:
    try:
        authorization(profile)
    except Invalid:
        return "missing_endpoint_credentials"
    interface = profile.interface
    if tokenizer and interface and interface.tokenizer_file:
        from .base.corpus import TokenizerUnavailable

        try:
            checksum = file_digest(Path(interface.tokenizer_file))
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
