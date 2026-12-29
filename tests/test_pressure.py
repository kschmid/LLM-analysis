"""Admission reads the worker's own Linux PSI. Optional gaps remain explicit."""

from pathlib import Path

import pytest
from conftest import EP, PASS
from pydantic import ValidationError

from llm_analysis import execution
from llm_analysis.config import PressurePolicy, Resources
from llm_analysis.pressure import measure, read, required_missing
from llm_analysis.resources import zero
from llm_analysis.status import status


def psi(root: Path, cpu=0, memory=0, io=0):
    root.mkdir(exist_ok=True)
    for name, value in (("cpu", cpu), ("memory", memory), ("io", io)):
        data = "".join(
            f"{k} avg10={value if (k == 'some') == (name == 'cpu') else 99.0} avg60=2.3 avg300=3.0 total=42\n"
            for k in ("some", "full")
        )
        (root / name).write_text(data)


@pytest.mark.parametrize("bad", ["nan", "-1", "101", "inf", "1 avg10=90", "1 total=2", "1 bogus"])
def test_malformed_pressure_cannot_be_zero(tmp_path, bad):
    path = tmp_path / "cpu"
    path.write_text(f"some avg10={bad} total=3\n")
    assert read(path, "some") is None


@pytest.mark.parametrize("name", ["cpu_some", "memory_full", "io_full"])
def test_optional_or_required_pressure_data(tmp_path, name):
    psi(tmp_path)
    policy = PressurePolicy(require_metrics=True)
    idle = measure(policy, tmp_path)
    assert getattr(idle, name).avg10_percent == 0
    assert not idle.unavailable and not idle.exceeded
    path = tmp_path / name.split("_")[0]
    path.unlink()
    strict = measure(policy, tmp_path)
    assert getattr(strict, name) is None and strict.unavailable == [name]
    assert required_missing(strict)
    assert not required_missing(measure(PressurePolicy(), tmp_path))
    muted = policy.model_copy(update={name + "_percent": None})
    assert not required_missing(measure(muted, tmp_path))


def test_pressure_thresholds_do_not_change_old_policy_documents(workspace):
    previous = workspace.resources.model_dump()
    assert "pressure" not in previous
    parsed = Resources.model_validate({**previous, "pressure": {"io_full_percent": 5}})
    assert parsed.model_dump()["pressure"]["io_full_percent"] == 5
    for bad in [0, -1, 101, True, "5", float("inf")]:
        with pytest.raises(ValidationError):
            PressurePolicy(io_full_percent=bad)


def test_required_missing_is_stale_but_not_overload(workspace, tmp_path, monkeypatch):
    monkeypatch.setattr(execution, "measure", lambda policy: measure(policy, tmp_path))
    monkeypatch.setattr(execution.psutil, "cpu_percent", lambda **kwargs: 0)
    usage = execution.local_usage(tmp_path, pressure=PressurePolicy(require_metrics=True))
    sample = usage(next(iter(workspace.workers.values())))
    assert sample.stale and not sample.pressure
    assert set(sample.pressure_report.unavailable) == {"cpu_some", "memory_full", "io_full"}


@pytest.mark.parametrize(
    "cpu,mem,disk,blocker",
    [(90.0, 0, 0, "cpu_some"), (0, 10.01, 0, "memory_full"), (0, 0, 20, "io_full")],
)
def test_pressure_withholds_new_work_then_admits_without_losing_grade(
    engine, single, tmp_path, monkeypatch, cpu, mem, disk, blocker
):
    where = tmp_path / "psi"
    psi(where)
    monkeypatch.setattr(execution, "measure", lambda policy: measure(policy, where))
    monkeypatch.setattr(execution.psutil, "cpu_percent", lambda **kwargs: 0)
    usage = execution.local_usage(tmp_path)

    def probe(worker):
        return usage(worker).model_copy(update={"used": zero()})

    engine.usage = probe
    with engine.ownership():
        first = engine.submit(single, EP)
        work = engine.issue()
        assert work.active.claim.pressure_before.cpu_some.avg10_percent == 0
        psi(where, cpu, mem, disk)
        second = engine.submit(single, "demo-basic")
        assert engine.issue() is None
        info = status(engine)
        assert all(w["pressure"] for w in info["workers"])
        assert all(w["pressure_report"]["exceeded"] == [blocker] for w in info["workers"])
        assert engine.finish(work.active, PASS)
        assert engine.archive.verify(first).status == "completed"
        assert not engine.issue()
        psi(where)
        work = engine.issue()
        assert work.active.claim.plan == second
        assert engine.finish(work.active, PASS)
        assert engine.archive.verify(second).status == "completed"
