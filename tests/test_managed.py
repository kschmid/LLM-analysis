"""Protect archive and state boundaries for every user-selected output path."""

import sys

import pytest
from base_helpers import run_base
from conftest import EXAMPLES
from pydantic import ValidationError

from llm_analysis.analysis.commands import save
from llm_analysis.base.corpus import preserve, source
from llm_analysis.base.replay import update_profile
from llm_analysis.cli import main
from llm_analysis.config import Storage
from llm_analysis.files import Invalid, digest
from llm_analysis.managed import output_path
from llm_analysis.render import publish
from llm_analysis.storage import bind_storage, verify


@pytest.mark.parametrize(
    "name",
    [
        "archive",
        "state",
        ".llm-worker",
        ".trials",
        "artifacts/datasets",
        ".llm-analysis-locks",
        "results.csv",
    ],
)
def test_alternate_directory_capitalization(tmp_path, name):
    normal = tmp_path / name
    normal.mkdir(parents=True)
    alias = tmp_path / name.upper() / "extra"
    if alias.parent.exists():
        assert alias.parent.samefile(normal)
    with pytest.raises(Invalid):
        publish(EXAMPLES / "comparison.json", alias / "view.html", tmp_path)
    with pytest.raises(Invalid):
        save(alias / "saved.json", tmp_path, {})
    assert not alias.exists()


@pytest.mark.parametrize(
    "name", ["vault/ARCHIVES", "Vault/SchEdULer", "vault/données", "vault/doNNE\u0301ES"]
)
def test_other_registered_root_and_normalization(tmp_path, name):
    root = tmp_path / "real"
    storage = Storage(
        archive="Vault/archives",
        scheduler_state="Vault/scheduler",
        datasets={"store": "Vault/données"},
    )
    bind_storage(root, storage)
    label = root / name / "folder"
    with pytest.raises(Invalid):
        save(label / "test.json", tmp_path / "another-root", {})
    with pytest.raises(Invalid):
        output_path(tmp_path / "ok.json", label, Storage())
    assert not label.exists()
    save(root / "Vault/Analysis" / "test.json", tmp_path / "other", {})


@pytest.mark.parametrize(
    "invalid",
    [
        {"scheduler_state": "ARCHIVE/somewhere"},
        {"scheduler_state": ".LLM-WORKER"},
        {"archive": ".LLM-Analysis-LOCKS"},
        {"archive": "RÉSUMÉ", "derived": "re\u0301sume\u0301/data"},
    ],
)
def test_storage_layout_aliases_cannot_overlap(invalid):
    with pytest.raises(ValidationError):
        Storage.model_validate(invalid)


def test_portable_archives_reject_export_even_outside_installation(tmp_path, monkeypatch, capsys):
    archive, attempt, _, _ = run_base(tmp_path / "test", categories=["capacity"])
    manifest = verify(archive)
    with pytest.raises(Invalid):
        update_profile(
            archive, attempt.name, tmp_path / "test/endpoint.json", archive / "derived.json"
        )
    with pytest.raises(Invalid):
        preserve(source(), archive / "documents", export_root=tmp_path / "analysis")
    for args in (
        ["corpus", str(EXAMPLES / "base-profile.yaml"), "--store", str(archive / "corpus")],
        [
            "update-profile",
            str(archive),
            "--attempt",
            attempt.name,
            "--profile",
            str(tmp_path / "test/endpoint.json"),
            "--output",
            str(archive / "output.yaml"),
        ],
    ):
        monkeypatch.setattr(
            sys, "argv", ["llm-analysis", "--root", str(tmp_path / "unrelated"), *args]
        )
        assert main() == 2 and "outside" in capsys.readouterr().err
    assert verify(archive) == manifest


def test_new_files_under_existing_link_are_resolved_before_export(tmp_path):
    root = tmp_path / "root"
    (root / "archive").mkdir(parents=True)
    destination = tmp_path / "exports"
    destination.mkdir()
    contents = source()
    key = digest(contents.model_dump())
    (destination / key[:2]).symlink_to(root / "archive")
    with pytest.raises(Invalid):
        preserve(contents, destination, export_root=root)
    assert not list((root / "archive").iterdir())


def test_folder_with_similar_name_is_allowed(tmp_path):
    folder = tmp_path / "archive-notes"
    export = preserve(source(), folder, export_root=tmp_path)
    assert export.is_file() and export == preserve(source(), folder, export_root=tmp_path)
