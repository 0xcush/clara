import json
from pathlib import Path

import pytest

from clara_evals import manifest as mf
from clara_evals.canonical import read_jsonl, write_jsonl
from clara_evals.check import check_items, main as check_main
from clara_evals.snapshot import Snapshot

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = FIXTURES / "manifest.json"
ITEMS = FIXTURES / "items.jsonl"


def test_fixture_passes(snap, items):
    assert mf.verify(mf.load(MANIFEST), MANIFEST) == []
    assert check_items(items, snap) == []


def test_manifest_file_records_are_complete():
    m = mf.load(MANIFEST)
    for f in m["files"]:
        for k in mf.FILE_FIELDS:
            assert f[k] not in (None, ""), (f["path"], k)
        assert f["url"].startswith("https://api.worldbank.org/v2/")
        assert f["licence_stated_at"].startswith("https://datacatalog.worldbank.org/")


def _first(items, kind):
    return next(i for i, it in enumerate(items) if it["type"] == kind)


@pytest.mark.parametrize("mutate,needle", [
    (lambda it: it.update(licence="proprietary"), "open allowlist"),
    (lambda it: it.update(source_urls=[]), "no source_urls"),
    (lambda it: it.update(source_urls=["https://example.org/x"]), "not in manifest"),
    (lambda it: it.pop("licence"), "missing licence"),
    (lambda it: it["gold_citations"].append({"cell": "wb:wdi:NY.GDP.PCAP.CD:ARG:1900", "file_sha256": "0"}),
     "no value in snapshot"),
    (lambda it: it["gold_citations"][0].update(file_sha256="f" * 64), "file_sha256"),
    (lambda it: it["gold_citations"][0].update(cell="not-a-cell"), "not a wb:wdi cell id"),
])
def test_item_defects_fail(snap, items, mutate, needle):
    items = json.loads(json.dumps(items))
    mutate(items[_first(items, "lookup")])
    errs = check_items(items, snap)
    assert errs and any(needle in e for e in errs), errs


def test_unanswerable_must_point_at_missing_cell(snap, items):
    items = json.loads(json.dumps(items))
    lookup = items[_first(items, "lookup")]
    u = items[_first(items, "unanswerable")]
    u["params"]["cells"] = lookup["params"]["cells"]
    assert any("has a value" in e for e in check_items(items, snap))


def test_cited_null_cell_fails(snap, items):
    items = json.loads(json.dumps(items))
    u = items[_first(items, "unanswerable")]
    lk = items[_first(items, "lookup")]
    lk["gold_citations"] = [{"cell": u["params"]["cells"][0], "file_sha256": "x"}]
    assert any("no value in snapshot" in e for e in check_items(items, snap))


def test_duplicate_id_fails(snap, items):
    assert any("duplicate id" in e for e in check_items(items + items[:1], snap))


def test_modified_snapshot_file_fails(fixture_copy, capsys):
    f = next((fixture_copy / "snapshot").rglob("NY.GDP.PCAP.CD.json"))
    f.write_bytes(f.read_bytes().replace(b"Argentina", b"Argentine"))
    assert check_main(["--bench", str(fixture_copy / "items.jsonl")]) == 1
    assert "mismatch" in capsys.readouterr().err


def test_missing_licence_page_fails(fixture_copy, capsys):
    p = fixture_copy / "manifest.json"
    m = json.loads(p.read_text())
    m["files"][0]["licence_stated_at"] = ""
    p.write_text(json.dumps(m))
    assert check_main(["--bench", str(fixture_copy / "items.jsonl")]) == 1
    assert "missing licence_stated_at" in capsys.readouterr().err


def test_bad_bench_fails_via_cli(fixture_copy, capsys):
    path = fixture_copy / "items.jsonl"
    rows = read_jsonl(path)
    rows[0]["source_urls"] = []
    write_jsonl(path, rows)
    assert check_main(["--bench", str(path)]) == 1
    assert "FAIL" in capsys.readouterr().err


def test_snapshot_refuses_tampered_files(fixture_copy):
    f = next((fixture_copy / "snapshot").rglob("SI.POV.GINI.json"))
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(Exception, match="size"):
        Snapshot(fixture_copy / "manifest.json")
