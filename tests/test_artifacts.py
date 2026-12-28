from pathlib import Path

import pytest
from conftest import EP, EXAMPLES, PASS

from llm_analysis.files import IntegrityError, file_digest, load_config
from llm_analysis.protocols import Artifacts
from llm_analysis.resources import Sample, zero
from llm_analysis.status import status


def inputs(engine, tmp_path: Path):
    refs = load_config(EXAMPLES / "artifact-references.json", Artifacts)
    source = tmp_path / "source"
    source.write_bytes(b"synthetic immutable dataset")
    refs.datasets[0].sha256 = file_digest(source)
    engine.workspace.suites["example-text"].artifacts = refs
    return source, refs.datasets[0], refs.images[0]


def test_shared_snapshot_and_image_recheck(engine, single, tmp_path):
    source, dataset, image = inputs(engine, tmp_path)
    assert "missing_or_corrupt_dataset" in str(engine.prepare(single, EP).problems)
    path = engine.datasets.put(source, dataset)
    assert engine.datasets.put(source, dataset) == path
    assert path.read_bytes() == source.read_bytes()
    assert "missing_image" in str(engine.prepare(single, EP).problems)
    local = {image.platform: [image.reference]}
    engine.usage = lambda _: Sample(used=zero(), images=local)
    assert not engine.prepare(single, EP).problems
    with engine.ownership():
        pid = engine.submit(single, EP)
        local.clear()
        assert not engine.issue()
        assert "missing_image" in status(engine, pid)["items"][0]["blocker"]
        local[image.platform] = [image.reference]
        job = engine.issue()
        assert job.worker.id == "worker-b"
        assert job.active.claim.worker_profile == job.worker
        engine.finish(job.active, PASS)
        second = engine.submit(single, EP, rerun=True)
        engine.finish(engine.issue().active, PASS)
        for run in [pid, second]:
            manifest = engine.archive.verify(run)
            assert manifest.artifacts["example-text"]["datasets"][0]["sha256"] == dataset.sha256
            assert dataset.sha256 not in manifest.files.values()
            assert manifest.artifacts["example-text"]["images"][0]["reference"] == image.reference
        assert [p for p in engine.datasets.path.rglob("*") if p.is_file()] == [path]
        # Analysis and reuse still work when replay would need reinitialization.
        path.unlink()
        local.clear()
        assert len(engine.prepare(single, EP).reuse) == 1
        assert engine.prepare(single, EP, rerun=True).problems


def test_dataset_cannot_replace_damaged_snapshot(engine, tmp_path):
    source, dataset, _ = inputs(engine, tmp_path)
    path = engine.datasets.put(source, dataset)
    assert engine.datasets.available(dataset)
    path.write_bytes(b"corrupt")
    assert not engine.datasets.available(dataset)
    with pytest.raises(IntegrityError):
        engine.datasets.put(source, dataset)
    assert path.read_bytes() == b"corrupt"
    path.unlink()
    source.write_bytes(b"bad")
    with pytest.raises(IntegrityError):
        engine.datasets.put(source, dataset)
    assert not path.exists()


def test_preview_describes_transient_pressure(engine, single):
    engine.usage = lambda _: Sample(used=zero(), pressure=True)
    plan = engine.prepare(single, EP)
    assert not plan.problems
    assert len(plan.jobs[0]["eligible_workers"]) == 2
    assert plan.jobs[0]["available_workers"] == []
    assert all("pressure" in detail for detail in plan.jobs[0]["temporary_blockers"])
