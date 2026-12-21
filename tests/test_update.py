import gzip
import io
import json
import lzma
import sys
import tarfile
import zipfile
from hashlib import sha256
from types import SimpleNamespace

import pytest

from fzi_aura import update
from fzi_aura.errors import FZIAURADownloadError


def digest(b):
    return sha256(b).hexdigest()


def archive(files):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        for name, value in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(value)
            tar.addfile(member, io.BytesIO(value))
    return stream.getvalue()


@pytest.fixture
def sample(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    target = "scenes/example/labels/boxes.jsonl"
    extra = "scenes/example/labels/new.csv"
    before = {target: b"old", "scenes/example/keep": b"unchanged"}
    after = {**before, target: b"updated", extra: b"added"}
    chunk = "chunks/v1.0/train/base_keyframes/a.tar"
    changes = {
        k: dict(
            new=k not in before,
            old_sha256=digest(before[k]) if k in before else None,
            new_sha256=digest(after[k]),
        )
        for k in (target, extra)
    }
    record = dict(
        old=digest(archive(before)), sha256=digest(archive(after)), changes=changes
    )
    bundle = tmp_path / "update.zip"
    with zipfile.ZipFile(bundle, "w") as z:
        z.writestr(
            "manifest.json", json.dumps(dict(chunks={chunk: record}, metadata={}))
        )
        for k in changes:
            z.writestr(k, after[k])
    monkeypatch.setattr(update, "LEGACY_OFFLINE_SHA256", digest(bundle.read_bytes()))
    return root, bundle, chunk, before, after


@pytest.mark.parametrize(
    "suffix,encode,decode",
    [
        ("", bytes, bytes),
        (".gz", gzip.compress, gzip.decompress),
        (".xz", lzma.compress, lzma.decompress),
        (".tgz", gzip.compress, gzip.decompress),
    ],
)
def test_archive(sample, suffix, encode, decode):
    root, bundle, chunk, before, after = sample
    path = root / (chunk[:-4] + suffix if suffix == ".tgz" else chunk + suffix)
    path.parent.mkdir(parents=True)
    path.write_bytes(encode(archive(before)))
    assert update.update(root, bundle, dry_run=True)["archives"] == 1
    assert decode(path.read_bytes()) == archive(before)
    assert update.update(root, bundle)["archives"] == 1
    assert decode(path.read_bytes()) == archive(after)
    assert not any(update.update(root, bundle).values())
    assert not (root / "scenes").exists()


def test_extracted(sample):
    root, bundle, chunk, before, after = sample
    for name, value in before.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(value)
    assert update.update(root, bundle)["files"] == 2
    assert {k: (root / k).read_bytes() for k in after} == after
    assert not any(update.update(root, bundle).values())


def test_preflight(sample):
    root, bundle, chunk, before, after = sample
    tar = root / chunk
    tar.parent.mkdir(parents=True)
    tar.write_bytes(archive(before))
    path = root / next(iter(before))
    path.parent.mkdir(parents=True)
    path.write_bytes(b"edited")
    with pytest.raises(FZIAURADownloadError, match="modified locally"):
        update.update(root, bundle)
    assert tar.read_bytes() == archive(before)
    path.unlink()
    with pytest.raises(FZIAURADownloadError, match="missing"):
        update.update(root, bundle)
    path.symlink_to(bundle)
    with pytest.raises(FZIAURADownloadError, match="symlink"):
        update.update(root, bundle)
    bundle.write_bytes(b"corrupt")
    with pytest.raises(FZIAURADownloadError, match="checksum"):
        update.update(root, bundle)


def mock_hub(monkeypatch, releases):
    """Expose ZIP headers separately from the full downloads, as on the Hub."""
    fetched = []
    info = SimpleNamespace(
        sha="commit",
        siblings=[
            SimpleNamespace(
                rfilename=k, lfs=SimpleNamespace(sha256=digest(p.read_bytes()))
            )
            for k, p in releases.items()
        ],
    )

    def open_remote(path, mode, **kwargs):
        prefix = f"datasets/{update.DEFAULT_REPO_ID}@commit/"
        assert path.startswith(prefix)
        return releases[path[len(prefix) :]].open(mode)

    def download(*, repo_id, repo_type, filename, revision):
        assert (repo_id, repo_type, revision) == (
            update.DEFAULT_REPO_ID,
            "dataset",
            "commit",
        )
        fetched.append(filename)
        return releases[filename]

    hub = SimpleNamespace(
        HfApi=lambda: SimpleNamespace(dataset_info=lambda *a, **kw: info),
        HfFileSystem=lambda: SimpleNamespace(open=open_remote),
        hf_hub_download=download,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return fetched


@pytest.fixture
def chain(sample, tmp_path, monkeypatch):
    root, first, chunk, before, middle = sample
    final = {
        **middle,
        "scenes/example/labels/boxes.jsonl": b"corrected",
        "scenes/example/labels/other/new.json": b"new label",
    }
    second = tmp_path / "second.zip"
    changes = {
        k: dict(
            new=k not in middle,
            old_sha256=digest(middle[k]) if k in middle else None,
            new_sha256=digest(v),
        )
        for k, v in final.items()
        if middle.get(k) != v
    }
    record = dict(
        old=digest(archive(middle)), sha256=digest(archive(final)), changes=changes
    )
    with zipfile.ZipFile(second, "w") as z:
        z.writestr(
            "manifest.json", json.dumps(dict(chunks={chunk: record}, metadata={}))
        )
        for k in changes:
            z.writestr(k, final[k])
    earlier = "updates/1.0.9/base-update.zip"
    later = "updates/1.0.10/base-update.zip"
    fetched = mock_hub(
        monkeypatch,
        {later: second, earlier: first, "updates/staging/base-update.zip": first},
    )
    return root, chunk, before, middle, final, [earlier, later], fetched, second


@pytest.mark.parametrize("start", [0, 1, 2])
def test_discovery_and_skipped_releases(chain, start):
    root, chunk, before, middle, final, names, fetched, _ = chain
    initial = [before, middle, final][start]
    path = root / chunk
    path.parent.mkdir(parents=True)
    path.write_bytes(archive(initial))
    for k, v in initial.items():
        p = root / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(v)
    stats = update.update(root, dry_run=True)
    assert not fetched
    assert path.read_bytes() == archive(initial)
    assert update.update(root) == stats
    assert fetched == names[start:]
    assert path.read_bytes() == archive(final)
    assert all((root / k).read_bytes() == v for k, v in final.items())
    fetched.clear()
    assert not any(update.update(root).values())
    assert not fetched


def test_resume_mixed_releases(chain):
    root, chunk, before, middle, final, names, fetched, _ = chain
    path = root / chunk
    path.parent.mkdir(parents=True)
    path.write_bytes(archive(middle))
    for k, v in middle.items():
        p = root / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(before.get(k, v))
    update.update(root)
    assert fetched == names[1:]
    assert path.read_bytes() == archive(final)
    assert all((root / k).read_bytes() == v for k, v in final.items())


def test_later_conflict_before_writes(chain):
    root, chunk, before, _, final, _, fetched, _ = chain
    path = root / chunk
    path.parent.mkdir(parents=True)
    path.write_bytes(archive(before))
    for k, v in before.items():
        p = root / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(v)
    extra = root / list(final)[-1]
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_bytes(b"edited")
    with pytest.raises(FZIAURADownloadError, match="modified locally"):
        update.update(root)
    assert path.read_bytes() == archive(before)
    assert not fetched


def test_later_bundle_corrupt_before_writes(chain):
    root, chunk, before, _, _, _, _, second = chain
    path = root / chunk
    path.parent.mkdir(parents=True)
    path.write_bytes(archive(before))
    second.write_bytes(second.read_bytes() + b"corruption")
    with pytest.raises(FZIAURADownloadError, match="checksum"):
        update.update(root)
    assert path.read_bytes() == archive(before)


def test_later_offline_update(chain):
    root, chunk, _, middle, final, _, fetched, second = chain
    path = root / chunk
    path.parent.mkdir(parents=True)
    path.write_bytes(archive(middle))
    update.update(root, second, sha256=digest(second.read_bytes()))
    assert not fetched
    assert path.read_bytes() == archive(final)


def test_selected_scene_and_metadata_across_releases(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()

    def doc(index):
        return dict(
            label_types=["a"] if index == 0 else ["a", "b"],
            scenes=[
                dict(scene_id="one", counts=index),
                dict(scene_id="two", counts=index),
            ],
        )

    name = "metadata/v1.0/dataset.json"
    files = {}
    for i in (1, 2):
        p = tmp_path / f"{i}.zip"
        files[f"updates/2.0.{i}/base-update.zip"] = p
        old = json.dumps(doc(i - 1)).encode()
        new = json.dumps(doc(i)).encode()
        manifest = dict(
            chunks={},
            metadata={name: dict(old_sha256=digest(old), new_sha256=digest(new))},
        )
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("manifest.json", json.dumps(manifest))
            z.writestr("original.json", old)
            z.writestr(name, new)
    fetched = mock_hub(monkeypatch, files)

    def subset(index):
        d = doc(index)
        d["scenes"] = d["scenes"][1:]
        return d

    dataset = root / "dataset.json"
    dataset.write_text(json.dumps(subset(0)))
    (root / name).parent.mkdir(parents=True)
    (root / name).write_text(json.dumps(doc(0)))
    assert update.update(root) == {"archives": 0, "files": 1, "dataset_index": 1}
    assert json.loads(dataset.read_bytes()) == subset(2)
    assert json.loads((root / name).read_bytes()) == doc(2)
    fetched.clear()
    assert not any(update.update(root).values())
    assert not fetched


def test_disconnected_releases(chain):
    root, chunk, before, _, _, _, fetched, _ = chain
    path = root / chunk
    path.parent.mkdir(parents=True)
    path.write_bytes(archive(before))
    patches = update._discover_patches()
    patches[1].plan["chunks"][chunk]["old"] = "0" * 64
    with pytest.raises(FZIAURADownloadError, match="incomplete update chain"):
        update._apply_patches(root, patches)
    assert not fetched
    assert path.read_bytes() == archive(before)


def test_unaffected_partial_dataset_reports_up_to_date(sample):
    root, bundle, _, _, _ = sample
    unaffected = root / "scenes" / "other_scene" / "meta.json"
    unaffected.parent.mkdir(parents=True)
    unaffected.write_text("{}")
    assert update.update(root, bundle) == {
        "archives": 0,
        "files": 0,
        "dataset_index": 0,
    }


def test_empty_directory_rejected(sample):
    root, bundle, _, _, _ = sample
    with pytest.raises(FZIAURADownloadError, match="no FZI-AURA dataset found"):
        update.update(root, bundle)


def test_cli_summary_and_errors(sample, capsys):
    root, bundle, _, before, _ = sample
    for name, value in before.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(value)

    update.main([str(root), "--bundle", str(bundle), "--dry-run"])
    out = capsys.readouterr().out
    assert "Dry run: would update 2 files." in out

    update.main([str(root), "--bundle", str(bundle)])
    out = capsys.readouterr().out
    assert "Updated 2 files." in out

    update.main([str(root), "--bundle", str(bundle)])
    out = capsys.readouterr().out
    assert "Already up to date." in out

    with pytest.raises(SystemExit) as exc:
        update.main([str(root / "does-not-exist"), "--bundle", str(bundle)])
    assert "error: dataset directory not found:" in str(exc.value)


def test_cli_help_is_user_facing():
    help_text = update.build_parser().format_help()
    assert "Keep old ZIPs" not in help_text
    assert "PAX" not in help_text
    assert "archive views" not in help_text
