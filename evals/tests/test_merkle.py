"""The snapshot tree is the receipts tree, and every gold citation is provable against it."""

import json
from pathlib import Path

import pytest
from clara_receipts import jcs
from clara_receipts.receipt import Cite, citation
from clara_receipts.snapshot import snapshot_directory
from clara_receipts_verify.merkle import verify_inclusion

from clara_evals import manifest as mf
from clara_evals import merkle
from clara_evals.check import main as check_main
from clara_evals.series import parse_cell_id

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = FIXTURES / "manifest.json"
ITEMS = FIXTURES / "items.jsonl"

# clara_receipts.snapshot.snapshot_directory over tests/fixtures/snapshot (receipts at a3a8305 on main).
RECEIPTS_FIXTURE = {
    "root": "3308924ff37b6e81d4fcc7b07db98f0b07047b7bd82e73f8e0dda7965b91bdef",
    "tree_size": 28,
    "snapshot_id": "6ed5118f00b4526acb311a78f734da410835c3e543f8dec03cecefeecb413179",
}


def fixture_documents():
    m = mf.load(MANIFEST)
    base = mf.snapshot_dir(m, MANIFEST)
    return {f["path"]: (base / f["path"]).read_bytes() for f in m["files"]}


def gold_citations(items):
    return [c for it in items for c in it["gold_citations"]]


def test_merkle_manifest_records_receipts_commitment():
    m = mf.load(MANIFEST)
    rm = snapshot_directory(mf.snapshot_dir(m, MANIFEST))
    assert m["merkle"] == {"scheme": rm["schema_version"], "root": rm["root"], "tree_size": rm["tree_size"],
                           "snapshot_id": rm["snapshot_id"]}
    assert {k: m["merkle"][k] for k in RECEIPTS_FIXTURE} == RECEIPTS_FIXTURE


def test_merkle_each_wdi_file_is_two_chunks():
    rm = merkle.receipts_manifest(fixture_documents())
    assert all(d["chunks"] == 2 for d in rm["documents"])
    assert rm["tree_size"] == 2 * len(rm["documents"])


def test_merkle_every_gold_citation_has_inclusion_proof(snap, items):
    root = bytes.fromhex(snap.root())
    cites = gold_citations(items)
    assert cites
    for c in cites:
        index, leaf = snap.tree.leaf(c["chunk"])
        _, path = snap.tree.proof(c["chunk"])
        assert verify_inclusion(bytes.fromhex(leaf["leaf_hash"]), index, snap.tree.tree.size, path, root)
        assert not verify_inclusion(bytes.fromhex(leaf["leaf_hash"]), index, snap.tree.tree.size, path, b"\0" * 32)
        # Raw-tree proofs do not verify against the masked root once any cell is held out.
        assert snap.masked_root is not None


def test_merkle_span_selects_the_cited_record(snap, items):
    # Spans are over the masked documents the bench was built against.
    for c in gold_citations(items):
        path, _, _ = c["chunk"].partition("#")
        text = jcs.dumps(jcs.loads(snap.documents[path])[merkle.RECORDS_INDEX]).decode("utf-8")
        start, end = c["span"]
        rec = json.loads(text[start:end])
        series, iso3, year = parse_cell_id(c["cell"])
        assert (rec["indicator"]["id"], rec["countryiso3code"], int(rec["date"])) == (series, iso3, year)
        assert rec["value"] is not None


def test_merkle_receipt_accepts_gold_citations(snap, items):
    for c in gold_citations(items):
        cited = citation(snap.tree, Cite(c["chunk"], tuple(c["span"])))
        assert cited["chunk_id"] == c["chunk"]
        assert cited["span"] == {"start": c["span"][0], "end": c["span"][1]}


def test_merkle_commitment_binds_paths_records_and_raw_bytes():
    docs = fixture_documents()
    base = merkle.commitment(docs)
    first = sorted(docs)[0]
    renamed = {(p + ".json" if p == first else p): b for p, b in docs.items()}
    edited = dict(docs, **{first: docs[first].replace(b'"page":1', b'"page":2', 1)})
    assert edited[first] != docs[first]
    for variant in (renamed, edited, {p: b for p, b in docs.items() if p != first}):
        c = merkle.commitment(variant)
        assert c["root"] != base["root"] and c["snapshot_id"] != base["snapshot_id"]
    reformatted = merkle.commitment(dict(docs, **{first: json.dumps(json.loads(docs[first]), indent=1).encode()}))
    assert reformatted["root"] == base["root"]
    assert reformatted["snapshot_id"] != base["snapshot_id"]


def test_merkle_check_rejects_wrong_root(fixture_copy, capsys):
    p = fixture_copy / "manifest.json"
    m = json.loads(p.read_text())
    m["merkle"]["root"] = "00" * 32
    p.write_text(json.dumps(m))
    assert check_main(["--bench", str(fixture_copy / "items.jsonl")]) == 1
    assert "merkle: root" in capsys.readouterr().err


@pytest.mark.parametrize("field,value,msg", [
    ("chunk", "wb-wdi/data/SP.DYN.LE00.IN.json#r000000", "chunk"),
    ("span", [0, 10], "span"),
])
def test_merkle_check_rejects_wrong_citation(fixture_copy, capsys, field, value, msg):
    bench = fixture_copy / "items.jsonl"
    rows = [json.loads(line) for line in bench.read_text().splitlines()]
    target = next(it for it in rows if it["gold_citations"])
    target["gold_citations"][0][field] = value
    bench.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert check_main(["--bench", str(bench)]) == 1
    assert f"{target['id']}: {target['gold_citations'][0]['cell']} {msg}" in capsys.readouterr().err


def test_merkle_check_passes_on_fixture(capsys):
    assert check_main(["--bench", str(ITEMS)]) == 0
    assert mf.load(MANIFEST)["merkle"]["root"] in capsys.readouterr().out
