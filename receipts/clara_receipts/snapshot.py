"""Content-addressed source snapshots.

A snapshot is a set of documents keyed by relative POSIX path. Each document is cut
into chunks; each chunk becomes one Merkle leaf.

- ``.txt`` and ``.md``: text, canonicalised (``text.canonical_str``), one chunk per
  paragraph; chunk ``k`` has id ``<path>#p<k:06d>`` and bytes UTF-8 of the paragraph.
- ``.json``: parsed strictly (``jcs.loads``); one chunk per top-level record. An array
  gives ``<path>#r<k:06d>`` for element ``k``; an object gives ``<path>#k:<name>`` per
  member; a scalar gives ``<path>#v``. Chunk bytes are the JCS form of the record value.

Paths may not contain ``#``, NUL or control characters and must be NFC, so the first
``#`` of a chunk id separates the path. Leaf data is
``UTF8(chunk_id) || 0x00 || SHA256(chunk bytes)``; leaves are ordered by the UTF-8 bytes
of their chunk ids. ``chars`` is the chunk length in code points, the unit of citation spans.

The manifest is JCS. ``snapshot_id`` is SHA-256 of the JCS form of the manifest without
``snapshot_id``; it also binds each document's raw bytes.
"""

from __future__ import annotations

import hashlib
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from clara_receipts import jcs, text
from clara_receipts.merkle import MerkleTree, leaf_hash

SCHEMA_VERSION = "clara.receipts.snapshot/0"
TEXT_SUFFIXES = (".txt", ".md")
JSON_SUFFIXES = (".json",)
MAX_CHUNKS_PER_DOC = 1_000_000


class SnapshotError(ValueError):
    pass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    data: bytes

    @property
    def sha256(self) -> bytes:
        return hashlib.sha256(self.data).digest()

    @property
    def leaf_data(self) -> bytes:
        return self.chunk_id.encode("utf-8") + b"\x00" + self.sha256

    @property
    def leaf_hash(self) -> bytes:
        return leaf_hash(self.leaf_data)

    @property
    def chars(self) -> int:
        return len(self.data.decode("utf-8"))


def check_path(path: str) -> None:
    if not path or path.startswith("/") or "\\" in path:
        raise SnapshotError(f"{path!r}: not a relative POSIX path")
    if any(c == "#" or ord(c) < 0x20 or ord(c) == 0x7F for c in path):
        raise SnapshotError(f"{path!r}: '#' and control characters are not allowed")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise SnapshotError(f"{path!r}: empty, '.' or '..' component")
    if unicodedata.normalize("NFC", path) != path:
        raise SnapshotError(f"{path!r}: not NFC")


def kind_of(path: str) -> str:
    if path.endswith(TEXT_SUFFIXES):
        return "text"
    if path.endswith(JSON_SUFFIXES):
        return "json"
    raise SnapshotError(f"{path!r}: unsupported document type (text: {TEXT_SUFFIXES}, json: {JSON_SUFFIXES})")


def chunk_document(path: str, raw: bytes) -> list[Chunk]:
    check_path(path)
    kind = kind_of(path)
    if kind == "text":
        chunks = [Chunk(f"{path}#p{k:06d}", p.encode("utf-8")) for k, p in enumerate(text.paragraphs(text.canonical_str(raw)))]
    else:
        doc = jcs.loads(raw)
        if isinstance(doc, list):
            chunks = [Chunk(f"{path}#r{k:06d}", jcs.dumps(v)) for k, v in enumerate(doc)]
        elif isinstance(doc, dict):
            for name in doc:
                if "\x00" in name:
                    raise SnapshotError(f"{path!r}: NUL in member name")
            chunks = [Chunk(f"{path}#k:{name}", jcs.dumps(v)) for name, v in doc.items()]
        else:
            chunks = [Chunk(f"{path}#v", jcs.dumps(doc))]
    if len(chunks) > MAX_CHUNKS_PER_DOC:
        raise SnapshotError(f"{path!r}: more than {MAX_CHUNKS_PER_DOC} chunks")
    return chunks


def build_manifest(documents: dict[str, bytes]) -> dict:
    docs = []
    chunks: list[Chunk] = []
    for path in sorted(documents, key=lambda p: p.encode("utf-8")):
        raw = documents[path]
        cs = chunk_document(path, raw)
        docs.append({"path": path, "kind": kind_of(path), "sha256": hashlib.sha256(raw).hexdigest(), "chunks": len(cs)})
        chunks.extend(cs)
    chunks.sort(key=lambda c: c.chunk_id.encode("utf-8"))
    tree = MerkleTree([c.leaf_hash for c in chunks])
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "documents": docs,
        "leaves": [
            {"chunk_id": c.chunk_id, "chunk_sha256": c.sha256.hex(), "leaf_hash": c.leaf_hash.hex(), "chars": c.chars}
            for c in chunks
        ],
        "root": tree.root.hex(),
        "tree_size": tree.size,
    }
    manifest["snapshot_id"] = jcs.sha256(manifest)
    return manifest


def read_directory(root: str | os.PathLike) -> dict[str, bytes]:
    root = Path(root)
    out: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.is_symlink() or not p.is_file():
                raise SnapshotError(f"{p}: symlinks and special files are not snapshotted")
            out[p.relative_to(root).as_posix()] = p.read_bytes()
    return out


def snapshot_directory(root: str | os.PathLike) -> dict:
    return build_manifest(read_directory(root))


class Snapshot:
    """A manifest with its tree rebuilt, for proving citations."""

    def __init__(self, manifest: dict):
        self.manifest = manifest
        leaves = manifest["leaves"]
        self.tree = MerkleTree([bytes.fromhex(leaf["leaf_hash"]) for leaf in leaves])
        if self.tree.root.hex() != manifest["root"] or self.tree.size != manifest["tree_size"]:
            raise SnapshotError("manifest root or tree_size does not match its leaves")
        ids = [leaf["chunk_id"].encode("utf-8") for leaf in leaves]
        if ids != sorted(set(ids)):
            raise SnapshotError("manifest leaves are not in strictly increasing chunk id order")
        for leaf in leaves:
            data = leaf["chunk_id"].encode("utf-8") + b"\x00" + bytes.fromhex(leaf["chunk_sha256"])
            if leaf_hash(data).hex() != leaf["leaf_hash"]:
                raise SnapshotError(f"leaf {leaf['chunk_id']!r}: leaf_hash does not match chunk id and digest")
        body = {k: v for k, v in manifest.items() if k != "snapshot_id"}
        if jcs.sha256(body) != manifest["snapshot_id"]:
            raise SnapshotError("manifest snapshot_id does not match its content")
        self.index = {leaf["chunk_id"]: i for i, leaf in enumerate(leaves)}

    def leaf(self, chunk_id: str) -> tuple[int, dict]:
        try:
            i = self.index[chunk_id]
        except KeyError:
            raise SnapshotError(f"chunk {chunk_id!r} is not in the snapshot") from None
        return i, self.manifest["leaves"][i]

    def proof(self, chunk_id: str) -> tuple[int, list[bytes]]:
        i, _ = self.leaf(chunk_id)
        return i, self.tree.inclusion_proof(i)
