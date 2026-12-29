"""Create original, deterministic inputs for the offline Harbor verifier example."""

import argparse
import base64
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo


def build(directory: Path, name: str, code: str, requires: str = "", version: str = "1.0") -> Path:
    distribution = name.replace("-", "_")
    tag = f"{distribution}-{version}"
    package = directory / (tag + "-py3-none-any.whl")
    info = tag + ".dist-info/"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    if requires:
        metadata += f"Requires-Dist: {requires}\n"
    files = {
        distribution + "/__init__.py": code,
        info + "WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        info + "METADATA": metadata + "\n",
    }
    rows = []
    with ZipFile(package, "x") as wheel:
        for path, content in files.items():
            raw = content.encode()
            sha = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
            rows.append(f"{path},sha256={sha},{len(raw)}\n")
            wheel.writestr(ZipInfo(path), raw)
        wheel.writestr(ZipInfo(info + "RECORD"), "".join(rows) + info + "RECORD,,\n")
    return package


def create(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    directory = folder / "wheels"
    directory.mkdir()
    build(directory, "local-factor", "VALUE = 7\n")
    build(
        directory,
        "local-score",
        "from local_factor import VALUE\n\n\ndef score(n):\n    return int(n == 6 * VALUE)\n",
        "local-factor==1.0",
    )
    for wheel in sorted(directory.iterdir()):
        print(f"    {wheel.name}: {hashlib.sha256(wheel.read_bytes()).hexdigest()}")
    task = folder / "mirror-smoke"
    for path in ["environment", "solution", "tests"]:
        (task / path).mkdir(parents=True)
    (task / "instruction.md").write_text("Compute six times seven.\n")
    (task / "environment/Dockerfile").write_text("FROM python:3.12-slim\n")
    (task / "task.toml").write_text(
        """schema_version = "1.4"
[agent]
timeout_sec = 120
[environment]
docker_image = "python:3.12-slim"
memory_mb = 256
cpus = 1
network_mode = "public"
[verifier]
timeout_sec = 60
environment_mode = "separate"
[verifier.environment]
memory_mb = 256
cpus = 1
network_mode = "no-network"
"""
    )
    # This task tests isolation and dependency capture, independent of model ability.
    (task / "solution/solve.sh").write_text(
        "#!/bin/sh\nset -eu\ntest ! -e /llm-analysis-wheels\necho 42\n"
    )
    (task / "tests/test.sh").write_text(
        """#!/bin/sh
set -eu
python -c 'import importlib.util as u; assert u.find_spec("local_score") is None'
test ! -e "$PIP_REPORT"
python -m pip install --no-input local-score
cat "$PIP_REPORT" > "$LLM_ANALYSIS_PIP_RECEIPT"
mkdir -p /logs/verifier
python -c 'import local_score; print(local_score.score(42))' >/logs/verifier/reward.txt
"""
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    create(parser.parse_args().directory)
