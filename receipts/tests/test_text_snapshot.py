"""Text canonicalisation, chunking and snapshot manifests."""

from __future__ import annotations

import hashlib
import os

import pytest
from helpers import DOCUMENTS, validator
from hypothesis import given
from hypothesis import strategies as st

from clara_receipts import jcs, text
from clara_receipts.snapshot import Snapshot, SnapshotError, build_manifest, chunk_document, snapshot_directory
from clara_receipts_verify import text as vtext


def test_text_canonical_form():
    raw = "\ufeffA\u030a line\r\nnext\rlast".encode()
    assert text.canonical_bytes(raw) == "\u00c5 line\nnext\nlast".encode()
    assert vtext.canonical(raw) == text.canonical_bytes(raw)
    # Only one leading BOM is dropped; an inner one is content.
    assert text.canonical_bytes("\ufeff\ufeffx".encode()) == "\ufeffx".encode()
    with pytest.raises(UnicodeDecodeError):
        text.canonical_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        vtext.canonical(b"\xed\xa0\x80")


@given(st.text())
def test_text_producer_and_verifier_agree(s):
    raw = s.encode("utf-8", "surrogatepass")
    try:
        want = text.canonical_bytes(raw)
    except (UnicodeDecodeError, ValueError):
        with pytest.raises(UnicodeDecodeError):
            vtext.canonical(raw)
        return
    assert vtext.canonical(raw) == want
    assert text.canonical_bytes(want) == want


def test_paragraphs():
    assert text.paragraphs("a\nb\n\n \t\nc\n\n") == ["a\nb", "c"]
    assert text.paragraphs("") == []
    # Only spaces and tabs make a line blank; NBSP is content.
    assert text.paragraphs(" x \n\u00a0\n") == [" x \n\u00a0"]


def test_chunk_ids_and_bytes():
    ps = chunk_document("notes/budget.md", DOCUMENTS["notes/budget.md"])
    assert [c.chunk_id for c in ps] == [f"notes/budget.md#p{k:06d}" for k in range(4)]
    assert ps[2].data == "Café rural recibe 20 unidades.".encode()
    rows = chunk_document("data/programs.json", DOCUMENTS["data/programs.json"])
    assert [c.chunk_id for c in rows] == ["data/programs.json#r000000", "data/programs.json#r000001", "data/programs.json#r000002"]
    assert rows[1].data == b'{"cost":"5","id":"b"}'
    members = chunk_document("data/meta.json", DOCUMENTS["data/meta.json"])
    assert {c.chunk_id: c.data for c in members}["data/meta.json#k:ratio"] == b"0.25"
    assert chunk_document("x.json", b' "s" ')[0].chunk_id == "x.json#v"
    c = ps[2]
    assert c.leaf_data == c.chunk_id.encode() + b"\x00" + hashlib.sha256(c.data).digest()


@pytest.mark.parametrize("path", ["/abs.txt", "a#b.txt", "a/../b.txt", "a//b.txt", "a\\b.txt", "A\u030a.txt", "x.csv", "nul\x00.txt"])
def test_bad_paths_rejected(path):
    with pytest.raises(SnapshotError):
        chunk_document(path, b"x")


def test_duplicate_json_keys_rejected():
    with pytest.raises(ValueError):
        chunk_document("d.json", b'{"a":1,"a":2}')


def test_manifest_shape_and_order():
    m = build_manifest(DOCUMENTS)
    assert not list(validator("snapshot-v0").iter_errors(m))
    ids = [leaf["chunk_id"].encode() for leaf in m["leaves"]]
    assert ids == sorted(ids)
    assert m["tree_size"] == len(m["leaves"]) == sum(d["chunks"] for d in m["documents"])
    assert [d["path"] for d in m["documents"]] == sorted(DOCUMENTS)
    body = {k: v for k, v in m.items() if k != "snapshot_id"}
    assert m["snapshot_id"] == hashlib.sha256(jcs.dumps(body)).hexdigest()
    # Raw bytes are bound through snapshot_id even when chunks do not change.
    crlf = dict(DOCUMENTS, **{"readme.txt": DOCUMENTS["readme.txt"].replace(b"\n", b"\r\n")})
    m2 = build_manifest(crlf)
    assert m2["root"] == m["root"] and m2["snapshot_id"] != m["snapshot_id"]


def test_snapshot_directory_matches_in_memory(tmp_path):
    for path, data in DOCUMENTS.items():
        p = tmp_path / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    assert snapshot_directory(tmp_path) == build_manifest(DOCUMENTS)
    os.symlink(tmp_path / "readme.txt", tmp_path / "link.txt")
    with pytest.raises(SnapshotError):
        snapshot_directory(tmp_path)


def test_snapshot_rejects_inconsistent_manifest():
    m = build_manifest(DOCUMENTS)
    Snapshot(m)
    for field, value in (("root", "00" * 32), ("tree_size", m["tree_size"] + 1), ("snapshot_id", "00" * 32)):
        with pytest.raises(SnapshotError):
            Snapshot({**m, field: value})
    leaves = list(m["leaves"])
    leaves[0] = {**leaves[0], "chunk_sha256": "00" * 32}
    with pytest.raises(SnapshotError):
        Snapshot({**m, "leaves": leaves})
    with pytest.raises(SnapshotError):
        Snapshot(m).leaf("missing#p000000")
