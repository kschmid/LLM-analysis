"""Launcher and software identity of an independently installed application."""

import os
import platform
import shutil
import stat
import subprocess
import sys
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..files import Invalid, digest, file_digest, loads
from .models import Packages, Platform, Recipe

_METADATA = """
import importlib.metadata as md, json, platform, sys, sysconfig
from pathlib import Path
assert sys.prefix != sys.base_prefix
sites=list(dict.fromkeys(str(Path(sysconfig.get_path(k)).resolve()) for k in ("purelib","platlib")))
stdlib=Path(sysconfig.get_path("stdlib")).resolve()
zipname="python"+str(sys.version_info.major)+str(sys.version_info.minor)+".zip"
allowed={stdlib, stdlib/"lib-dynload", stdlib.parent/zipname, *map(Path,sites)}
if any(Path(entry).resolve() not in allowed for entry in sys.path):
    raise ValueError("outside import path")
versions={}
for package in md.distributions():
    name=package.name.lower().replace("_","-")
    direct=package.read_text("direct_url.json")
    if name in versions or (direct and json.loads(direct).get("dir_info",{}).get("editable")):
        raise ValueError("editable or duplicate package")
    versions[name]=package.version
print(json.dumps(dict(python=platform.python_version(),sites=sites,versions=versions,prefix=sys.prefix)))
"""


def native_arch(target: Platform) -> str:
    return {"linux/amd64": "x86_64", "linux/arm64": "aarch64"}[target]


def check_host(target: Platform) -> None:
    if platform.system() != "Linux" or native_arch(target) != platform.machine():
        raise Invalid(f"Initialize and execute on a native {target} worker")
    for tool in ("unshare", "ip"):
        if not shutil.which(tool):
            raise Invalid(f"Missing network namespace utility {tool}")


def environment(venv: Path, cwd: Path) -> dict[str, str]:
    # The task receives only a local credential. Its real API key stays at the relay.
    return {
        "HOME": str(cwd),
        "PATH": str(venv / "bin") + ":/usr/local/bin:/usr/bin:/bin",
        "TMPDIR": str(cwd),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "VIRTUAL_ENV": str(venv),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "MODELSCOPE_OFFLINE": "1",
        "DO_NOT_TRACK": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENAI_API_KEY": "local-only",
        "NO_PROXY": "localhost,127.0.0.1",
    }


def command(
    argv: Sequence[str], cwd: Path, *, env: dict[str, str] | None = None, timeout: int = 90
) -> str:
    operation = Path(argv[0]).name
    try:
        proc = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise Invalid(f"{operation} timed out during initialization") from None
    if proc.returncode:
        # Never echo credential-bearing logs. Include the exception type or a brief tool error.
        lines = proc.stderr.decode(errors="replace").strip().splitlines()
        kind = lines[-1].split(":")[0] if lines else ""
        label = kind if kind.isidentifier() and len(kind) < 65 else f"exit {proc.returncode}"
        raise Invalid(
            f"{operation} failed ({label}). Check the external environment, source and options."
        )
    return proc.stdout.decode("utf-8").strip()


@lru_cache(maxsize=200000)
def _hash(path: Path, identity: tuple[int, ...]) -> str:
    return file_digest(path)


def _inventory(base: Path) -> str:
    inventory = []
    for parent, folders, files in os.walk(base, onerror=_raise):
        if "__pycache__" in folders:
            folders.remove("__pycache__")
        if any((Path(parent) / p).is_symlink() for p in folders):
            raise Invalid("Materialize linked package directories before initialization")
        for name in files:
            if name.endswith((".pyc", ".pyo")):
                continue
            path = Path(parent) / name
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise Invalid("Non-regular Python package file")
            identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            inventory.append((path.relative_to(base).as_posix(), _hash(path, identity)))
    return digest(sorted(inventory))


def _raise(error: OSError) -> None:
    raise error


def isolated(venv: Path) -> None:
    if venv.resolve() == Path(sys.prefix).resolve() or (
        venv.exists() and venv.samefile(sys.prefix)
    ):
        raise Invalid("Use an application environment separate from LLM Analysis")


def environment_key(venv: Path) -> tuple[int, int] | Path:
    """Compare venv directories, since their Python executables can share an inode."""
    try:
        info = venv.stat()
    except FileNotFoundError:
        return venv.resolve()
    return info.st_dev, info.st_ino


def _mode(path: Path) -> int:
    # Follow the venv interpreter symlink, but never hide resource errors.
    try:
        return path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return 0


def python(venv: Path) -> list[str]:
    isolated(venv)
    path = venv / "bin" / "python"
    if not stat.S_ISREG(_mode(venv / "pyvenv.cfg")) or not stat.S_ISREG(_mode(path)):
        raise Invalid("Install the external application into its own Python virtual environment")
    text = (venv / "pyvenv.cfg").read_text().lower()
    if "include-system-site-packages=false" not in "".join(text.split()):
        raise Invalid("The application must use isolated site-packages")
    return [str(path), "-I", "-B"]


def packages(venv: Path, recipe: Recipe, cwd: Path) -> Packages:
    check_host(recipe.platform)
    interpreter = python(venv)
    env = environment(venv, cwd)
    data = loads(command(["unshare", "-Urn", "--", *interpreter, "-c", _METADATA], cwd, env=env))
    if not Path(data.pop("prefix")).samefile(venv):
        raise Invalid("The application interpreter uses a different virtual environment")
    sites = [Path(site).resolve() for site in data.pop("sites")]
    if not sites or any(
        not site.is_relative_to(venv.resolve()) or not stat.S_ISDIR(_mode(site)) for site in sites
    ):
        raise Invalid("Use an isolated site-packages directory")
    provider = recipe.definition.provider
    versions = data["versions"]
    if provider not in versions or (
        recipe.required_version and versions[provider] != recipe.required_version
    ):
        raise Invalid(f"Missing or incompatible {provider} application")
    if provider == "evalscope" and not {"openai", "httpx"}.issubset(versions):
        raise Invalid("Install EvalScope's OpenAI API dependencies")
    if (
        provider == "evalscope"
        and recipe.uses_docker
        and not {"docker", "ms-enclave"}.issubset(versions)
    ):
        raise Invalid("Install EvalScope's Docker sandbox extra")
    cli = venv / "bin" / provider
    if not stat.S_ISREG(_mode(cli)):
        raise Invalid(f"Missing {provider} CLI")
    return Packages(
        **data,
        interpreter=file_digest(Path(interpreter[0])),
        files=digest([*(_inventory(site) for site in sites), file_digest(cli)]),
    )


def external(
    venv: Path, cwd: Path, args: list[str], *, online: bool = False, timeout: int = 300
) -> str:
    env = environment(venv, cwd)
    cmd = [*python(venv), *args]
    if not online:
        cmd = ["unshare", "-Urn", "--", *cmd]
    return command(cmd, cwd, env=env, timeout=timeout)


def probe(venv: Path, cwd: Path, action: str, *args: str) -> dict[str, Any]:
    script = Path(__file__).with_name("probe.py")
    output = external(venv, cwd, [str(script), action, *args], timeout=1800)
    data = loads(output.splitlines()[-1] if output else "")
    if not isinstance(data, dict):
        raise Invalid("Unexpected application compatibility response")
    return data
