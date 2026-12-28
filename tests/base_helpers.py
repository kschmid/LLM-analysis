import asyncio
from pathlib import Path

import httpx
from conftest import EXAMPLES
from synthetic_endpoint import SyntheticEndpoint

from llm_analysis.application import application
from llm_analysis.base.evidence import observations
from llm_analysis.base.runner import BaseRunner
from llm_analysis.config import Plan
from llm_analysis.execution import simulated_usage
from llm_analysis.files import load_config, read_config, write_json
from llm_analysis.installation import load_workspace


def configuration(
    tmp_path: Path, *, categories=None, model="demo", settings=None, endpoint=None, replay=None
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    spec = read_config(EXAMPLES / "base-profile.yaml")
    spec.update(
        classes=["prose", "code"],
        numerical={"top_k": 5, "offsets": [0], "concurrent_lengths": [1500]},
        performance={"lengths": [1500], "outputs": 40},
    )
    if categories:
        spec["categories"] = categories
    spec.update(settings or {})
    ep = read_config(EXAMPLES / "base-endpoint.yaml")
    ep["endpoint"]["model"] = model
    ep["endpoint"]["api_key"] = "temporary-secret-value"
    ep["operating_points"] = [
        {"parallelism": 1, "context": 3072},
        {"parallelism": 4, "context": 2048},
    ]
    ep.update(endpoint or {})
    write_json(tmp_path / "profile.json", spec)
    write_json(tmp_path / "endpoint.json", ep)
    installation = {
        "endpoints": ["endpoint.json"],
        "inventory": str(EXAMPLES / "base-worker.yaml"),
        "measurements": "profile.json",
        "reasoning_effort": "medium",
    }
    if replay:
        installation["replay"] = {"archive": str(replay[0]), "attempt_id": replay[1]}
    config = tmp_path / "installation.json"
    write_json(config, installation)
    return config


def run_base(tmp_path: Path, server=None, *, wire=False, **options):
    config = configuration(tmp_path, **options)
    workspace = load_workspace(config)
    plan = load_config(EXAMPLES / "base-plan.yaml", Plan)
    service = application(workspace, tmp_path)
    runner = (
        service.runner
        if wire
        else BaseRunner(
            workspace, tmp_path, transport=httpx.MockTransport(server or SyntheticEndpoint())
        )
    )
    service.engine.usage = simulated_usage
    with service.engine.ownership() as engine:
        pid = engine.submit(plan, "sample", rerun=True)
        work = engine.issue()
        assert work.active.claim.exclusive
        output = asyncio.run(runner(work))
        engine.finish(work.active, output)
        engine.archive.verify(pid)
        folder = engine.archive.folder(pid)
        path = folder / "native" / work.job.id / work.active.id
        return folder, path, observations(path), output.result
