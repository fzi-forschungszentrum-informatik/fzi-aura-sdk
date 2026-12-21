"""Update an existing local FZI-AURA dataset download in place."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import lzma
import os
import re
import stat
import tarfile
import tempfile
import zipfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterator, NamedTuple, Optional

from .download import (
    DEFAULT_REPO_ID,
    _safe_extraction_destination,
    _safe_member_path,
    _sha256_file,
    _sha256_stream,
)
from .errors import FZIAURADownloadError

# Default SHA-256 for the 1.0.2 offline update bundle when --sha256 is omitted.
# Online updates verify against the pinned Hugging Face LFS digest instead.
LEGACY_OFFLINE_SHA256 = (
    "7792e5169cdac0267597dcb5de1fc5bff584d91fd2a8b334a9658bf38bdea8e5"
)

_UPDATE_BUNDLE_RE = re.compile(r"updates/([0-9]+\.[0-9]+\.[0-9]+)/base-update\.zip")


def _log(message: str, *, enabled: bool) -> None:
    if enabled:
        print(message, flush=True)


def _import_huggingface_hub() -> Any:
    try:
        import huggingface_hub
    except ImportError as exc:
        raise FZIAURADownloadError(
            'install download support with: pip install "fzi-aura[download]"'
        ) from exc
    return huggingface_hub


def _resolve_dataset_path(root: Path, relative: str) -> Path:
    return _safe_extraction_destination(root, _safe_member_path(relative))


def _open_tar_stream(path: Path, suffix: Optional[str] = None) -> BinaryIO:
    ext = path.suffix if suffix is None else suffix
    if ext in (".gz", ".tgz"):
        return gzip.open(path, "rb")
    if ext == ".xz":
        return lzma.open(path, "rb")
    return path.open("rb")


def _tar_sha256(path: Path, suffix: Optional[str] = None) -> str:
    with _open_tar_stream(path, suffix=suffix) as stream:
        return _sha256_stream(stream).hex()


@contextmanager
def _atomic_replace(path: Path) -> Iterator[Path]:
    """Write to a temporary sibling file and replace ``path`` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode) & 0o777 if path.exists() else 0o644
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".aura-", delete=False
    ) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.chmod(mode)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _rebuild_archive(
    path: Path, record: dict[str, Any], bundle: zipfile.ZipFile
) -> None:
    changes = record["changes"]
    with _atomic_replace(path) as temp:
        options: dict[str, Any] = {}
        mode = "w|"
        if path.suffix in (".tgz", ".gz"):
            mode = "w:gz"
            options["compresslevel"] = 2
        elif path.suffix == ".xz":
            mode = "w:xz"
            options["preset"] = 1

        with tarfile.open(path, "r|*") as src, tarfile.open(
            temp, mode, format=tarfile.PAX_FORMAT, **options
        ) as dst:
            for member in src:
                if member.name in changes:
                    payload = bundle.read(member.name)
                    member.size = len(payload)
                    dst.addfile(member, io.BytesIO(payload))
                else:
                    dst.addfile(member, src.extractfile(member))
            for name in sorted(n for n, change in changes.items() if change["new"]):
                payload = bundle.read(name)
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                member.mode = 0o644
                dst.addfile(member, io.BytesIO(payload))

        # Verify the uncompressed TAR bytes so local recompression still matches.
        if _tar_sha256(temp, suffix=path.suffix) != record["sha256"]:
            raise FZIAURADownloadError(f"rebuilt archive failed verification: {path}")


@dataclass
class _Patch:
    name: str
    digest: str
    plan: dict[str, Any]
    local: Optional[Path] = None
    revision: Optional[str] = None

    def open_verified(
        self, stack: ExitStack, *, progress: bool = False
    ) -> zipfile.ZipFile:
        if self.local is None:
            hub = _import_huggingface_hub()
            _log(f"Downloading {self.name}...", enabled=progress)
            self.local = Path(
                hub.hf_hub_download(
                    repo_id=DEFAULT_REPO_ID,
                    repo_type="dataset",
                    filename=self.name,
                    revision=self.revision,
                )
            )
        if _sha256_file(self.local) != self.digest:
            raise FZIAURADownloadError(f"update bundle checksum mismatch: {self.name}")
        bundle = stack.enter_context(zipfile.ZipFile(self.local))
        if _read_plan(bundle) != self.plan:
            raise FZIAURADownloadError(
                f"update bundle manifest changed during download: {self.name}"
            )
        return bundle


def _read_plan(bundle: zipfile.ZipFile) -> dict[str, Any]:
    try:
        manifest = json.loads(bundle.read("manifest.json"))
    except (KeyError, json.JSONDecodeError) as exc:
        raise FZIAURADownloadError(
            "invalid or missing manifest.json in update bundle"
        ) from exc

    if manifest.get("format_version", 1) != 1:
        raise FZIAURADownloadError(
            'unsupported update format; upgrade the SDK with: pip install -U "fzi-aura[download]"'
        )
    try:
        plan: dict[str, Any] = {
            "chunks": manifest["chunks"],
            "metadata": manifest["metadata"],
        }
    except KeyError as exc:
        raise FZIAURADownloadError(
            f"invalid update manifest: missing {exc.args[0]!r}"
        ) from exc

    dataset_entries = [n for n in plan["metadata"] if n.endswith("/dataset.json")]
    if dataset_entries:
        if len(dataset_entries) != 1:
            raise FZIAURADownloadError("update bundle has ambiguous dataset metadata")
        try:
            old_doc = json.loads(bundle.read("original.json"))
            new_doc = json.loads(bundle.read(dataset_entries[0]))
            before = {s["scene_id"]: s for s in old_doc["scenes"]}
            after = {s["scene_id"]: s for s in new_doc["scenes"]}
        except (KeyError, json.JSONDecodeError) as exc:
            raise FZIAURADownloadError(
                "invalid dataset metadata in update bundle"
            ) from exc

        if old_doc.get("label_types") != new_doc.get("label_types"):
            plan["label_types"] = (old_doc.get("label_types"), new_doc["label_types"])
        if before.keys() != after.keys():
            raise FZIAURADownloadError(
                'this update changes scene membership; upgrade the SDK with: pip install -U "fzi-aura[download]"'
            )
        plan["scenes"] = {
            scene_id: (before[scene_id], after[scene_id]) for scene_id in before
        }
    return plan


def _discover_patches(*, progress: bool = False) -> list[_Patch]:
    """Discover published update bundles and read their manifests via range reads."""
    hub = _import_huggingface_hub()
    _log("Checking for published updates...", enabled=progress)
    info = hub.HfApi().dataset_info(DEFAULT_REPO_ID, files_metadata=True)
    fs = hub.HfFileSystem()

    releases: dict[tuple[int, ...], Any] = {}
    for item in info.siblings:
        match = _UPDATE_BUNDLE_RE.fullmatch(item.rfilename)
        if not match:
            continue
        version = tuple(int(part) for part in match.group(1).split("."))
        if version in releases or not item.lfs or not item.lfs.sha256:
            raise FZIAURADownloadError(
                f"update bundle is missing a checksum on Hugging Face: {item.rfilename}"
            )
        releases[version] = item

    if not releases:
        raise FZIAURADownloadError(
            "no published updates found in the dataset repository"
        )

    patches: list[_Patch] = []
    for version in sorted(releases):
        item = releases[version]
        remote_path = f"datasets/{DEFAULT_REPO_ID}@{info.sha}/{item.rfilename}"
        with fs.open(remote_path, "rb", block_size=1024**2) as stream, zipfile.ZipFile(
            stream
        ) as bundle:
            plan = _read_plan(bundle)
        patches.append(_Patch(item.rfilename, item.lfs.sha256, plan, revision=info.sha))
    return patches


class _Change(NamedTuple):
    patch_index: int
    old: Any
    new: Any


def _remaining_changes(
    name: str | Path, current: Any, history: list[_Change]
) -> list[_Change]:
    """Return the remaining patch steps needed for ``current`` to reach the latest state."""
    for earlier, later in zip(history, history[1:]):
        if earlier.new != later.old:
            raise FZIAURADownloadError(f"incomplete update chain for {name}")
    if current == history[-1].new:
        return []
    for pos in reversed(range(len(history))):
        if current == history[pos].old:
            return history[pos:]
    if current is None:
        raise FZIAURADownloadError(f"expected file is missing: {name}")
    raise FZIAURADownloadError(
        f"file was modified locally or comes from an unsupported release: {name}"
    )


def _has_dataset_content(root: Path) -> bool:
    if (root / "dataset.json").is_file() or (root / "available_data.json").is_file():
        return True
    for dirname in ("scenes", "chunks", "metadata"):
        directory = root / dirname
        if directory.is_dir() and any(directory.iterdir()):
            return True
    return False


def _apply_patches(
    root: str | Path,
    patches: list[_Patch],
    *,
    dry_run: bool = False,
    progress: bool = False,
) -> dict[str, int]:
    root_path = Path(root)
    if not root_path.exists():
        raise FZIAURADownloadError(f"dataset directory not found: {root_path}")
    if not root_path.is_dir():
        raise FZIAURADownloadError(f"not a directory: {root_path}")
    root_path = root_path.resolve(strict=True)

    chunks: dict[str, list[_Change]] = defaultdict(list)
    files: dict[str, list[_Change]] = defaultdict(list)
    scenes: dict[str, list[_Change]] = defaultdict(list)
    label_types: list[_Change] = []

    for patch_idx, patch in enumerate(patches):
        if "label_types" in patch.plan:
            label_types.append(_Change(patch_idx, *patch.plan["label_types"]))
        for archive_name, record in patch.plan["chunks"].items():
            if not archive_name.startswith("chunks/") or not archive_name.endswith(
                ".tar"
            ):
                raise FZIAURADownloadError(f"unexpected archive path: {archive_name}")
            chunks[archive_name].append(
                _Change(patch_idx, record["old"], record["sha256"])
            )
            for member_name, change in record["changes"].items():
                if not member_name.startswith("scenes/"):
                    raise FZIAURADownloadError(f"unexpected scene path: {member_name}")
                files[member_name].append(
                    _Change(patch_idx, change["old_sha256"], change["new_sha256"])
                )
        for meta_name, change in patch.plan["metadata"].items():
            if not meta_name.startswith("metadata/"):
                raise FZIAURADownloadError(f"unexpected metadata path: {meta_name}")
            files[meta_name].append(
                _Change(patch_idx, change["old_sha256"], change["new_sha256"])
            )
        for scene_id, (old_entry, new_entry) in patch.plan.get("scenes", {}).items():
            scenes[scene_id].append(_Change(patch_idx, old_entry, new_entry))

    found = False
    existing_archives: list[tuple[Path, str, list[_Change]]] = []
    for archive_name, history in chunks.items():
        variants = (
            archive_name,
            archive_name + ".gz",
            archive_name + ".xz",
            archive_name[:-4] + ".tgz",
        )
        for variant in variants:
            path = _resolve_dataset_path(root_path, variant)
            if path.exists():
                existing_archives.append((path, archive_name, history))

    archives_to_update: list[tuple[Path, int, dict[str, Any]]] = []
    files_to_write: list[tuple[Path, str, int, str]] = []
    needed_patches: set[int] = set()

    for idx, (path, archive_name, history) in enumerate(existing_archives, start=1):
        found = True
        _log(
            f"Checking archive {idx}/{len(existing_archives)}: {path.relative_to(root_path)}",
            enabled=progress,
        )
        for patch_idx, _, _ in _remaining_changes(path, _tar_sha256(path), history):
            archives_to_update.append(
                (path, patch_idx, patches[patch_idx].plan["chunks"][archive_name])
            )
            needed_patches.add(patch_idx)

    # Extracted files are full replacements, so only the final release payload is needed.
    if progress and not existing_archives:
        _log("Checking local files...", enabled=True)
    for rel_name, history in files.items():
        if rel_name.startswith("scenes/"):
            scene_dir = _resolve_dataset_path(
                root_path, "/".join(rel_name.split("/")[:2])
            )
            if not scene_dir.is_dir():
                continue
            found = True
        path = _resolve_dataset_path(root_path, rel_name)
        if (
            rel_name.startswith("metadata/")
            and not path.exists()
            and history[0].old is not None
        ):
            continue
        current = _sha256_file(path) if path.exists() else None
        if _remaining_changes(path, current, history):
            patch_idx, _, digest = history[-1]
            files_to_write.append((path, rel_name, patch_idx, digest))
            needed_patches.add(patch_idx)

    dataset_path = _resolve_dataset_path(root_path, "dataset.json")
    dataset_payload: Optional[bytes] = None
    if dataset_path.exists() and scenes:
        doc = json.loads(dataset_path.read_bytes())
        changed = False
        if label_types and _remaining_changes(
            "label_types", doc.get("label_types"), label_types
        ):
            doc["label_types"] = label_types[-1].new
            needed_patches.add(label_types[-1].patch_index)
            changed = True
        for pos, entry in enumerate(doc["scenes"]):
            scene_id = entry["scene_id"]
            if scene_id not in scenes:
                raise FZIAURADownloadError(
                    f"unknown scene in {dataset_path}: {scene_id}"
                )
            found = True
            if _remaining_changes(scene_id, entry, scenes[scene_id]):
                patch_idx, _, new_entry = scenes[scene_id][-1]
                doc["scenes"][pos] = new_entry
                needed_patches.add(patch_idx)
                changed = True
        if changed:
            dataset_payload = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode(
                "utf-8"
            )

    if not found and not _has_dataset_content(root_path):
        raise FZIAURADownloadError(
            f"no FZI-AURA dataset found in {root_path} "
            "(expected a directory containing scenes/ or chunks/)"
        )

    counts = {
        "archives": len({path for path, _, _ in archives_to_update}),
        "files": len(files_to_write),
        "dataset_index": int(dataset_payload is not None),
    }
    if dry_run or not any(counts.values()):
        return counts

    with ExitStack() as stack:
        bundles = {
            patch_idx: patches[patch_idx].open_verified(stack, progress=progress)
            for patch_idx in sorted(needed_patches)
        }
        for idx, (path, patch_idx, record) in enumerate(archives_to_update, start=1):
            _log(
                f"Updating archive {idx}/{len(archives_to_update)}: {path.relative_to(root_path)}",
                enabled=progress,
            )
            _rebuild_archive(path, record, bundles[patch_idx])

        if files_to_write:
            _log(
                f"Writing {len(files_to_write):,} updated "
                f"{'file' if len(files_to_write) == 1 else 'files'}...",
                enabled=progress,
            )
        for path, rel_name, patch_idx, digest in files_to_write:
            with _atomic_replace(path) as temp:
                temp.write_bytes(bundles[patch_idx].read(rel_name))
                if _sha256_file(temp) != digest:
                    raise FZIAURADownloadError(
                        f"downloaded file failed checksum verification: {rel_name}"
                    )

        if dataset_payload is not None:
            with _atomic_replace(dataset_path) as temp:
                temp.write_bytes(dataset_payload)

    return counts


def update(
    root: str | Path,
    bundle_path: str | Path | None = None,
    *,
    dry_run: bool = False,
    sha256: Optional[str] = None,
    progress: bool = False,
) -> dict[str, int]:
    """Apply published dataset updates, or apply a single verified local bundle."""
    if bundle_path is None:
        if sha256:
            raise ValueError("--sha256 requires --bundle")
        patches = _discover_patches(progress=progress)
    else:
        local_bundle = Path(bundle_path)
        if not local_bundle.is_file():
            raise FZIAURADownloadError(f"update bundle not found: {local_bundle}")
        expected_digest = sha256 or LEGACY_OFFLINE_SHA256
        if _sha256_file(local_bundle) != expected_digest:
            hint = (
                " (pass --sha256 for releases other than 1.0.2)"
                if sha256 is None
                else ""
            )
            raise FZIAURADownloadError(
                f"update bundle checksum mismatch: {local_bundle}{hint}"
            )
        with zipfile.ZipFile(local_bundle) as bundle:
            patches = [
                _Patch(
                    str(local_bundle),
                    expected_digest,
                    _read_plan(bundle),
                    local=local_bundle,
                )
            ]
    return _apply_patches(root, patches, dry_run=dry_run, progress=progress)


def _format_summary(counts: dict[str, int], *, dry_run: bool) -> str:
    archives = counts["archives"]
    files = counts["files"] + counts["dataset_index"]
    if not archives and not files:
        return "Already up to date."
    parts: list[str] = []
    if archives:
        parts.append(f"{archives:,} {'archive' if archives == 1 else 'archives'}")
    if files:
        parts.append(f"{files:,} {'file' if files == 1 else 'files'}")
    summary = " and ".join(parts)
    if dry_run:
        return f"Dry run: would update {summary}."
    return f"Updated {summary}."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Update a local FZI-AURA dataset download to the latest release."
    )
    parser.add_argument(
        "root",
        type=Path,
        help="Dataset directory containing scenes/ or chunks/ (unmount first if mounted).",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Apply a local update ZIP instead of downloading from Hugging Face.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check what would be updated without modifying any files.",
    )
    parser.add_argument(
        "--sha256",
        default=None,
        help="Expected SHA-256 checksum for a local --bundle ZIP.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.sha256 and args.bundle is None:
        parser.error("--sha256 requires --bundle")
    try:
        counts = update(
            args.root,
            args.bundle,
            dry_run=args.dry_run,
            sha256=args.sha256,
            progress=True,
        )
    except (
        FZIAURADownloadError,
        OSError,
        ValueError,
        tarfile.TarError,
        zipfile.BadZipFile,
        lzma.LZMAError,
        EOFError,
    ) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(_format_summary(counts, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
