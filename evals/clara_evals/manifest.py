"""Snapshot manifest: one record per file (where it came from, when, its hash, its licence) plus the snapshot
commitment shared with receipts (Merkle root, tree size, snapshot_id)."""

import json
from pathlib import Path, PurePosixPath

from . import merkle
from .canonical import sha256_file
from .sources import LICENCE_FIELDS, OPEN_LICENCES, SOURCES

VERSION = 1
GENERATOR = "evals/sources/fetch.py"
FILE_FIELDS = ("path", "source", "kind", "url", "retrieved_at", "sha256", "bytes", "media_type") + LICENCE_FIELDS
TOP_FIELDS = ("manifest_version", "generator", "snapshot_dir", "scope", "sources", "merkle", "files")


def make(scope: dict, files: list[dict], snapshot_dir: str, documents: dict[str, bytes]) -> dict:
    files = sorted(files, key=lambda f: f["path"])
    if set(documents) != {f["path"] for f in files}:
        raise ValueError("documents and file records name different paths")
    return {
        "manifest_version": VERSION,
        "generator": GENERATOR,
        "snapshot_dir": snapshot_dir,
        "scope": scope,
        "sources": {scope["source"]: SOURCES[scope["source"]]},
        "merkle": merkle.commitment(documents),
        "files": files,
    }


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def snapshot_dir(manifest: dict, manifest_path) -> Path:
    return (Path(manifest_path).parent / manifest["snapshot_dir"]).resolve()


def verify(manifest: dict, manifest_path, check_files: bool = True) -> list[str]:
    """Every problem found, empty when the manifest and the snapshot on disk agree."""
    errs = [f"manifest: missing {k}" for k in TOP_FIELDS if k not in manifest]
    if errs:
        return errs
    sources = manifest["sources"]
    for sid, src in sources.items():
        for k in LICENCE_FIELDS:
            if not src.get(k):
                errs.append(f"source {sid}: missing {k}")
        if src.get("licence_id") not in OPEN_LICENCES:
            errs.append(f"source {sid}: licence_id {src.get('licence_id')!r} is not in the open allowlist")
    base = snapshot_dir(manifest, manifest_path)
    seen = set()
    for i, f in enumerate(manifest["files"]):
        tag = f"file[{i}] {f.get('path', '?')}"
        missing = [k for k in FILE_FIELDS if f.get(k) in (None, "")]
        if missing:
            errs.append(f"{tag}: missing {', '.join(missing)}")
            continue
        p = PurePosixPath(f["path"])
        if p.is_absolute() or ".." in p.parts:
            errs.append(f"{tag}: path escapes the snapshot")
            continue
        if f["path"] in seen:
            errs.append(f"{tag}: duplicate path")
        seen.add(f["path"])
        src = sources.get(f["source"])
        if src is None:
            errs.append(f"{tag}: unknown source {f['source']!r}")
        else:
            for k in LICENCE_FIELDS:
                if f[k] != src[k]:
                    errs.append(f"{tag}: {k} differs from source record")
        if f["licence_id"] not in OPEN_LICENCES:
            errs.append(f"{tag}: licence_id {f['licence_id']!r} is not in the open allowlist")
        if not f["url"].startswith("https://"):
            errs.append(f"{tag}: url is not https")
        if check_files:
            fp = base / f["path"]
            if not fp.is_file():
                errs.append(f"{tag}: not in snapshot {base}")
            elif fp.stat().st_size != f["bytes"]:
                errs.append(f"{tag}: size {fp.stat().st_size} != manifest {f['bytes']}")
            elif sha256_file(fp) != f["sha256"]:
                errs.append(f"{tag}: sha256 mismatch")
    if check_files and not errs:
        documents = {f["path"]: (base / f["path"]).read_bytes() for f in manifest["files"]}
        errs += verify_commitment(manifest["merkle"], documents)
    return errs


def verify_commitment(recorded: dict, documents: dict[str, bytes]) -> list[str]:
    try:
        want = merkle.commitment(documents)
    except ValueError as e:
        return [f"merkle: {e}"]
    return [f"merkle: {k} {recorded.get(k)!r} != recomputed {want.get(k)!r}"
            for k in sorted(set(want) | set(recorded)) if recorded.get(k) != want.get(k)]
