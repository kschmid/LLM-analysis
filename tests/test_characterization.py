import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_analysis.base.capacity import Finding, discover
from llm_analysis.base.corpus import Codec, InsufficientSpace, generate, preserve, retrieval
from llm_analysis.base.settings import (
    MeasurementProfile,
    Retrieval,
    Search,
    boundaries,
    grid,
    positions,
)
from llm_analysis.config import Interface, Point
from llm_analysis.files import IntegrityError, file_digest


def point(p, c):
    return Point(parallelism=p, context=c)


def run_search(points, decision, **kwargs):
    log = []

    async def probe(p, reason, retry):
        return Finding(verdict=decision(p.parallelism, p.context, retry), reason=reason)

    result = asyncio.run(
        discover(points, Search(**kwargs), probe, save=lambda state: log.append(state.model_dump()))
    )
    assert log[-1] == result.model_dump()
    return result


def test_million_boundaries_no_hidden_sweep():
    expected = [point(1, 1 << 20), point(32, 1 << 20)]
    metrics = run_search(expected, lambda *_: "confirmed")
    assert len(metrics.decisions) == 2 and metrics.maxima == expected
    assert "performance" not in MeasurementProfile().categories


@pytest.mark.parametrize("cutoff", [1, 375, 16384, 26599, 32768, 60117, 99878])
def test_unexpected_size_cutoff_including_failed_start(cutoff):
    metrics = run_search(
        [point(1, 100111)],
        lambda _, c, _r: "confirmed" if c <= cutoff else "capacity_failure",
        resolution=1,
    )
    assert metrics.maxima == [point(1, cutoff)]
    sequence = [s.point.context for s in metrics.decisions]
    assert sequence[:2] == [100111, 32768]
    assert len(sequence) == len(set(sequence))
    if cutoff < 32768:
        assert sequence[2] == 16384


def test_irregular_stream_cutoff():
    metrics = run_search(
        [point(1, 100000), point(27, 100000)],
        lambda p, _c, _r: "confirmed" if p <= 19 else "capacity_failure",
    )
    assert point(19, 100000) in metrics.maxima
    assert {2, 4, 8, 16, 19, 20} <= {p.point.parallelism for p in metrics.decisions}
    assert max(p.point.parallelism for p in metrics.decisions) == 27


def test_transients_never_create_cutoff():
    eventually = run_search(
        [point(1, 4096)], lambda _p, _c, retry: "confirmed" if retry else "transient"
    )
    assert eventually.maxima == [point(1, 4096)] and len(eventually.decisions) == 2
    failed = run_search([point(4, 65536)], lambda *_: "transient")
    assert not failed.maxima and len(failed.decisions) == 2 and failed.uncertainties
    bounded = run_search([point(1, 65536)], lambda *_: "capacity_failure", max_probes=2)
    assert len(bounded.decisions) == 2 and "probe_budget_exhausted" in bounded.uncertainties


def test_contradictions_do_not_issue_verified_profile():
    metrics = run_search(
        [point(1, 10000), point(7, 10000)],
        lambda p, *_: "confirmed" if p > 1 else "capacity_failure",
    )
    assert not metrics.maxima and "non_monotonic" in metrics.uncertainties


def test_operator_bounds():
    assert boundaries(
        [point(1, 1 << 20), point(32, 1 << 20)], [point(1, 1 << 19), point(8, 65536)]
    ) == [point(1, 1 << 19), point(8, 65536)]


def test_grids_and_exact_positions():
    assert len(grid(1 << 20)) == 10
    assert len(positions(1 << 20)) == 29
    assert grid(5000) == [2048, 4096, 5000]
    assert positions(500) == [499, 500]
    assert positions(1) == [1]
    assert grid(0) == []
    assert grid(12, 1) == [1, 2, 4, 8, 12]
    assert positions(3, 2, (0, 1, 1)) == [2, 3]
    assert Retrieval().fractions == [0.1, 0.3, 0.5, 0.7, 0.9]
    codec = Codec(Interface(tokenizer="bytes"))
    doc = generate(MeasurementProfile()).documents[0]
    count = 0
    for length in grid(1 << 20):
        data, expected = retrieval(codec, doc, Retrieval(), 19, 0, length)
        assert len(data) == length
        for record in expected:
            assert record["position"] == int(record["fraction"] * length)
            assert record["expected"] in codec.decode(data[record["position"] : record["end"]])
            count += 1
    assert count == 50
    with pytest.raises(InsufficientSpace):
        retrieval(codec, doc, Retrieval(), 19, 0, 512)


def test_frozen_sources_and_generation(tmp_path):
    profile = MeasurementProfile(additional_documents=7)
    a = generate(profile)
    b = generate(profile)
    assert a == b and len(a.documents) == 13 and a.terms == "CC0-1.0"
    assert len({d.kind for d in a.documents}) == 6
    other = generate(MeasurementProfile(additional_documents=7, seed=12))
    assert a.documents[:6] == other.documents[:6] and a.documents[6:] != other.documents[6:]
    path = preserve(a, tmp_path)
    assert preserve(b, tmp_path) == path and preserve(other, tmp_path) != path
    path.write_text("{}")
    with pytest.raises(IntegrityError):
        preserve(b, tmp_path)


def test_local_tokenizer_offline(tmp_path: Path):
    t = pytest.importorskip("tokenizers")
    tokenizer = t.Tokenizer(t.models.WordLevel({"red": 42, "[UNK]": 0}, unk_token="[UNK]"))
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    options = Interface(
        tokenizer="tokenizers", tokenizer_file=str(path), tokenizer_sha256=file_digest(path)
    )
    codec = Codec(options)
    assert codec.encode("red") == [42]
    path.write_text("changed")
    with pytest.raises(IntegrityError):
        Codec(options)


@pytest.mark.parametrize(
    "settings",
    [
        {"categories": ["numerical", "capacity"]},
        {"categories": ["capacity", "capacity"]},
        {"numerical": {"layouts": [[0, 0]]}},
        {"retrieval": {"records": 2, "positions": [0.5]}},
        {"retrieval": {"positions": [0, 0.2, 0.3, 0.4, 0.5]}},
        {"reserved_output": 0},
        {"minimum_length": True},
    ],
)
def test_bad_profiles(settings):
    with pytest.raises(ValidationError):
        MeasurementProfile.model_validate(settings)
