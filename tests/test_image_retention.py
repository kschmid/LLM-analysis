"""Synthetic local Docker inventories. No tests touch an installed Docker daemon."""

import hashlib
import io
import json
import tarfile

import pytest
from test_initialization import prepared  # noqa:F401
from test_retention import remove

from llm_analysis.bench import images as runtime
from llm_analysis.bench.models import Image, Locked
from llm_analysis.bench.prepare import remember
from llm_analysis.files import IntegrityError, load_config
from llm_analysis.retention import images
from llm_analysis.retention.manage import manage
from llm_analysis.retention.model import Query

CONFIG = b'{"architecture":"amd64","os":"linux"}'
KEY = "sha256:" + hashlib.sha256(CONFIG).hexdigest()
TAG = runtime.cache_alias(KEY)
OTHER = "sha256:" + "1" * 64


def image_tar(path, config=CONFIG, tags=None, layers=None, extra=None):
    info = [{"Config": "config.json", "RepoTags": tags, "Layers": layers or ["layer.tar"]}]
    with tarfile.open(path, "w") as archive:
        for name, value in [
            ("manifest.json", json.dumps(info).encode()),
            ("config.json", config),
            ("layer.tar", b"data"),
            *(extra or []),
        ]:
            item = tarfile.TarInfo(name)
            item.size = len(value)
            archive.addfile(item, io.BytesIO(value))


class FakeDocker:
    def __init__(self, root):
        self.root = root
        self.present = True
        self.tags = {TAG: KEY}
        self.calls = []
        self.containers = []
        self.exports = 0

    def inspect(self, name):
        if not self.present or (name != KEY and name not in self.tags):
            return None
        return {
            "Id": self.tags.get(name, KEY),
            "Os": "linux",
            "Architecture": "amd64",
            "RepoTags": list(self.tags),
            "Size": 4700,
        }

    def docker(self, argv, **kwargs):
        self.calls.append(argv)
        if argv == ["container", "ls", "--all", "--quiet", "--filter", "ancestor=" + KEY]:
            return "\n".join(self.containers)
        if argv == ["image", "rm", "--no-prune", TAG]:
            assert self.tags.pop(TAG) == KEY
            self.present = bool(self.tags)
            return ""
        if argv == ["info", "--format", "{{.DockerRootDir}}"]:
            return str(self.root)
        if argv[:3] == ["image", "load", "--input"]:
            assert not self.present
            self.present = True
            return ""
        if argv == ["tag", KEY, TAG]:
            assert self.present and TAG not in self.tags
            self.tags[TAG] = KEY
            return ""
        raise AssertionError(argv)

    def save(self, key, path, percent):
        self.exports += 1
        assert self.present and key == KEY and percent == 10
        image_tar(path)


def with_image(lock, alias=TAG):
    manifest = lock.manifest.model_copy(deep=True)
    manifest.images["source"] = Image(id=KEY, alias=alias, platform="linux/amd64", size=4700)
    manifest.units["all"].images["grader"] = "source"
    return Locked.seal(manifest)


@pytest.fixture
def docker(request, monkeypatch):
    initialize, output, root = request.getfixturevalue("prepared")
    initialize()
    fake = FakeDocker(root)
    locked = with_image(load_config(output, Locked))
    remember(root, locked)
    monkeypatch.setattr(runtime, "inspect", fake.inspect)
    monkeypatch.setattr(runtime, "docker", fake.docker)
    monkeypatch.setattr(images, "save_tar", fake.save)
    monkeypatch.setattr(images, "margin", lambda *a: 1 << 40)
    return fake, locked


def preserve(apply=True):
    return Query(operation="preserve", kind="image", key=KEY, apply=apply)


def restore():
    return Query(operation="restore", kind="image", key=KEY, apply=True)


def test_one_export_per_image_separate_from_runtime(docker):
    fake, locked = docker
    inventory = manage(fake.root, Query())
    (item,) = inventory["images"]
    assert item["available"] and item["managed_aliases"] == [TAG]
    assert item["references"]["locks"] == [locked.sha256]
    assert not inventory["image_exports"] and not fake.calls and not fake.exports
    preview = manage(fake.root, preserve(False))
    assert preview["additional_bytes_estimate"] > 4700 and not fake.exports
    result = manage(fake.root, preserve())
    assert result["applied"] and result["saved"] and result["available_by_id"]
    assert manage(fake.root, preserve())["export"] == result["export"] and fake.exports == 1
    assert manage(fake.root, Query())["usage_bytes"]["image_exports"] == result["export"]["bytes"]
    report = manage(fake.root, remove("image", KEY))
    assert report["applied"] and not report["available_by_id"]
    assert manage(fake.root, restore())["available_by_id"]
    assert fake.tags == {TAG: KEY}
    assert manage(fake.root, remove("export", KEY))["applied"]
    assert fake.present and not manage(fake.root, Query())["image_exports"]


@pytest.mark.parametrize(
    "kind", ["existing_container", "retagged", "other_tags", "unrelated", "unavailable"]
)
def test_scoped_removal(docker, kind, monkeypatch):
    fake, _ = docker
    if kind == "existing_container":
        fake.containers = ["demo"]
        assert manage(fake.root, remove("image", KEY))["blockers"] == ["container_reference"]
    elif kind == "retagged":
        fake.tags[TAG] = OTHER
        assert "alias_changed" in manage(fake.root, remove("image", KEY))["blockers"]
    elif kind == "unrelated":
        assert "no_managed_alias" in manage(fake.root, remove("image", OTHER))["blockers"]
    elif kind == "unavailable":
        monkeypatch.setattr(
            runtime, "inspect", lambda *_: (_ for _ in ()).throw(FileNotFoundError())
        )
        view = manage(fake.root, Query())["images"][0]
        assert view["available"] is None and view["unverified"]
    else:
        fake.tags["unrelated:hello"] = KEY
        report = manage(fake.root, remove("image", KEY))
        assert report["applied"] and report["available_by_id"]
        assert report["recoverable_bytes_upper_bound"] == 0 and fake.tags == {
            "unrelated:hello": KEY
        }
        return
    assert not any(argv[0] == "image" for argv in fake.calls)


def test_insufficient_headroom_does_not_create_or_restore(docker, monkeypatch):
    fake, _ = docker
    monkeypatch.setattr(images, "margin", lambda *a: 0)
    assert manage(fake.root, preserve())["blockers"] == ["insufficient_export_space"]
    assert not fake.exports and not (fake.root / ".llm-analysis-images").exists()
    monkeypatch.setattr(images, "margin", lambda *a: 1 << 40)
    manage(fake.root, preserve())
    manage(fake.root, remove("image", KEY))
    monkeypatch.setattr(images, "margin", lambda *a: 0)
    assert manage(fake.root, restore())["blockers"] == ["insufficient_runtime_space"]
    assert not fake.present


def test_reject_modified_export_even_when_deleting(docker):
    fake, _ = docker
    manage(fake.root, preserve())
    data = fake.root / ".llm-analysis-images" / KEY[7:] / "image.tar"
    data.write_bytes(b"bad")
    for query in [remove("export", KEY), restore(), remove("image", KEY), Query()]:
        with pytest.raises(IntegrityError):
            manage(fake.root, query)
    assert data.exists() and fake.present


@pytest.mark.parametrize(
    "patch",
    [
        dict(config=b"other"),
        dict(tags=["someone:else"]),
        dict(layers=["missing"]),
        dict(extra=[("../other", b"")]),
        dict(extra=[("config.json", b"again")]),
    ],
)
def test_export_requires_one_untagged_image(tmp_path, patch):
    path = tmp_path / "image.tar"
    image_tar(path, **patch)
    with pytest.raises(IntegrityError):
        images.verify_tar(path, KEY)


def test_registry_reference_protects_the_same_docker_id(docker):
    from llm_analysis.config import Storage
    from llm_analysis.retention.inventory import Inventory
    from llm_analysis.retention.model import References

    fake, locked = docker
    ref = "upstream/dataset@sha256:" + "f" * 64
    fake.tags[ref] = KEY

    def catalog():
        source = Inventory(fake.root, Storage())
        source.refs.images[ref] = References(active=["plan-example"])
        source.manifests()
        return source

    data = catalog().overview()
    assert data["usage_bytes"]["images_before_layer_sharing"] == 4700
    (item,) = data["images"]
    assert item["registry_references"] == [ref] and item["references"]["active"] == ["plan-example"]
    report = images.operate(catalog(), remove("image", KEY), 10)
    assert report["blockers"] == ["active_or_paused_plan"] and fake.present
    assert report["references"]["locks"] == [locked.sha256]


def test_preserve_and_restore_provider_owned_image_only_by_id(docker):
    from llm_analysis.config import Storage
    from llm_analysis.retention.inventory import Inventory

    fake, lock = docker
    source = Inventory(fake.root, Storage())
    provider = "native-sandbox:release"
    original = with_image(lock, alias=provider)
    # This catalog represents a provider lock without any internal aliases.
    source.versions[original.sha256] = original
    source.installed.add(original.sha256)
    source.images[KEY] = {provider: original.manifest.images["source"]}
    fake.tags = {provider: KEY}
    assert images.operate(source, preserve(), 10)["saved"]
    assert "no_managed_alias" in images.operate(source, remove("image", KEY), 10)["blockers"]
    fake.tags.clear()
    fake.present = False
    result = images.operate(source, restore(), 10)
    assert result["applied"] and result["available_by_id"] and result["restored_by_id_only"]
    assert result["unmanaged_aliases"] == [provider]
    assert not fake.tags


def test_copied_remote_lock_supplies_references_without_authority(docker, workspace):
    fake, locked = docker
    (fake.root / ".llm-analysis-locks" / (locked.sha256 + ".json")).unlink()
    workspace.prepared["suite"] = (locked, None)
    report = manage(fake.root, remove("image", KEY), workspace)
    assert "no_managed_alias" in report["blockers"]
    assert report["references"]["locks"] == [locked.sha256] and fake.tags == {TAG: KEY}
    remember(fake.root, locked)
    assert manage(fake.root, remove("image", KEY), workspace)["applied"]


def test_export_retains_registry_identity_even_after_external_image_loss(docker):
    from llm_analysis.config import Storage
    from llm_analysis.retention.inventory import Inventory
    from llm_analysis.retention.model import References

    fake, _ = docker
    digest_ref = "example/dataset@sha256:" + "f" * 64
    fake.tags[digest_ref] = KEY

    def catalog(ref):
        source = Inventory(fake.root, Storage())
        source.refs.images[ref] = References(active=["plan-example"])
        source.manifests()
        return source

    saved = images.operate(catalog(digest_ref), preserve(), 10)
    assert saved["export"]["registry_references"] == [digest_ref]
    fake.present = False
    for target, reason in [
        (digest_ref, "active_or_paused_plan"),
        ("alias/" + digest_ref, "unresolved_active_digest"),
    ]:
        result = images.operate(catalog(target), remove("export", KEY), 10)
        assert reason in result["blockers"] and not result["applied"]
    assert images.inspect_export(fake.root / ".llm-analysis-images" / KEY[7:], KEY)
