"""V-Dem: the RData reader, the derived document, the held-out view, and what --sources wb / wb,vdem builds hold."""

import gzip
import json
import struct
from pathlib import Path

from clara_receipts import jcs
from clara_train import gates, rdata, vdem
from clara_train.build import SPLITS
from clara_train.cells import parse_cell
from clara_train.data import GovSnapshot
from clara_train.numerals import citations, fmt

MANIFEST = Path(__file__).parent / "fixtures" / "manifest.json"
VDEM_MANIFEST = Path(__file__).parent / "fixtures" / "vdem" / "manifest.json"


def read_split(out, name):
    return [json.loads(line) for line in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]

NA_REAL = struct.pack(">Q", 0x7FF00000000007A2)


def _int(n):
    return struct.pack(">i", n)


def _charsxp(s):
    if s is None:
        return _int(9) + _int(-1)
    b = s.encode()
    return _int(9 | (1 << 15)) + _int(len(b)) + b


def _sym(name):
    return _int(1) + _charsxp(name)


def _strsxp(values):
    return _int(16) + _int(len(values)) + b"".join(_charsxp(v) for v in values)


def _realsxp(values):
    return _int(14) + _int(len(values)) + b"".join(NA_REAL if v is None else struct.pack(">d", v) for v in values)


def write_rdata(path, name, columns: dict):
    """A data frame as R's save() writes it (XDR, version 3, gzip), enough of the format for the reader."""
    n = len(next(iter(columns.values())))
    cols = b"".join(_strsxp(v) if isinstance(v[0], str) else _realsxp(v) for v in columns.values())
    attrs = (_int(2 | (1 << 10)) + _sym("names") + _strsxp(list(columns))
             + _int(2 | (1 << 10)) + _sym("row.names") + _int(13) + _int(2) + _int(-(2 ** 31)) + _int(-n)
             + _int(254))
    frame = _int(19 | (1 << 8) | (1 << 9)) + _int(len(columns)) + cols + attrs
    body = (b"RDX3\nX\n" + _int(3) + _int(0x40202) + _int(0x30500) + _int(5) + b"UTF-8"
            + _int(2 | (1 << 10)) + _sym(name) + frame + _int(254))
    path.write_bytes(gzip.compress(body, mtime=0))


def test_rdata_reader_reads_named_columns_and_na(tmp_path):
    p = tmp_path / "x.RData"
    write_rdata(p, "vdem", {"country_text_id": ["ARG", "CHL", "ARG"], "year": [2019.0, 2019.0, 2020.0],
                            "v2x_rule": [0.5, None, 0.75], "skip_me": [1.0, 2.0, 3.0]})
    name, names, rows = rdata.column_names(p)
    assert (name, names, rows) == ("vdem", ["country_text_id", "year", "v2x_rule", "skip_me"], 3)
    got = rdata.read_columns(p, ["v2x_rule", "country_text_id"])
    assert got == {"v2x_rule": [0.5, None, 0.75], "country_text_id": ["ARG", "CHL", "ARG"]}


def test_extract_is_deterministic_and_keeps_intervals(tmp_path):
    cols = {"country_text_id": ["ARG", "CHL", "ESP"], "year": [2019.0, 2019.0, 2019.0]}
    for v in vdem.SERIES_ORDER:
        cols[v] = [0.5, None, 0.9]
        cols[v + "_codelow"] = [0.45, None, 0.8]
        cols[v + "_codehigh"] = [0.55, None, 0.95]
    p = tmp_path / "v.RData"
    write_rdata(p, "vdem", cols)
    a = vdem.extract(p, ["ARG", "CHL", "BHS"], (2018, 2020))
    assert a == vdem.extract(p, ["ARG", "CHL", "BHS"], (2018, 2020))
    meta, recs = jcs.loads(a)
    assert len(recs) == 2 * len(vdem.SERIES_ORDER)
    arg = next(r for r in recs if r["country"] == "ARG" and r["variable"] == "v2x_rule")
    assert arg == {"country": "ARG", "year": 2019, "variable": "v2x_rule", "value": "0.5", "codelow": "0.45",
                   "codehigh": "0.55"}
    assert all(r["value"] is None for r in recs if r["country"] == "CHL")
    assert meta["derived_from"]["sha256"] == vdem.ARCHIVE_SHA256


def test_vdem_manifest_records_the_licence_and_citation():
    for path in (VDEM_MANIFEST, MANIFEST.parent.parent.parent / "sources" / "vdem_manifest.json"):
        m = json.loads(path.read_text(encoding="utf-8"))
        src = m["sources"]["vdem"]
        assert src["licence_id"] == "CC-BY-SA-4.0" and "ShareAlike" in src["licence_statement"]
        assert "10.23696/vdemds26" in src["citation"] and src["doi"] == "10.23696/vdemds26"
        assert set(m["series_licences"]) == set(vdem.SERIES_ORDER)
        assert all(r["licence_type"] == "CC BY-SA 4.0" for r in m["series_licences"].values())
        assert m["files"][0]["sha256"] == vdem.ARCHIVE_SHA256
    shipped = json.loads((MANIFEST.parent.parent.parent / "sources" / "vdem_manifest.json").read_text())
    assert shipped["not_covered"] == ["ATG", "BHS", "BLZ", "DMA", "GRD", "KNA", "LCA", "VCT"]


def test_held_out_vdem_cells_lose_value_record_and_interval(snap):
    assert snap.vdem.mask
    cid = snap.vdem.mask[0]
    assert snap.cell(cid) is None and snap.interval(cid) is None and cid not in snap.vdem.spans
    keep = next(c for c, v in snap.vdem.cells.items() if v is not None)
    assert snap.cite(keep)["leaf_hash"] == snap.vdem.leaf
    assert snap.vdem_root != snap.vdem_raw_root
    unmasked = vdem.VdemSnapshot(VDEM_MANIFEST, 7, mask_rate=0)
    assert unmasked.root == unmasked.raw_root and unmasked.cells[cid] is not None


def _cells(it):
    return gates.item_cells(it)


def test_wb_build_has_no_vdem_cell_series_or_share_alike_licence(built_wb):
    out, res = built_wb
    assert res["sources"] == ["wb"] and res["vdem_view_root"] is None
    tools = (out / "tools.json").read_text(encoding="utf-8")
    assert "v2x_" not in tools and "CC-BY-SA" not in tools
    n = 0
    for name in SPLITS:
        for line in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            assert "vdem:" not in line and "CC-BY-SA" not in line and "CC BY-SA" not in line and "v2x_" not in line
            n += 1
        prov = json.loads((out / f"{name}.jsonl.provenance.json").read_text(encoding="utf-8"))
        assert prov["file_licence"] == "CC-BY-4.0" and prov["share_alike"] is None
    assert n == sum(s["items"] for s in res["summary"].values())


def test_vdem_build_labels_every_vdem_item(built, snap):
    out, _ = built
    seen = 0
    for name in SPLITS:
        for it in read_split(out, name):
            touches = any(c.startswith("vdem:") for c in _cells(it)) or any(
                (c["arguments"].get("series") or "").startswith("v2x_") for c in gates.tool_calls(it))
            assert ("vdem" in it["sources"]) == touches, it["id"]
            if touches:
                seen += 1
                assert "CC-BY-SA-4.0" in it["item_licences"] and it["licence"] == "CC-BY-SA-4.0", it["id"]
            else:
                assert "CC-BY-SA-4.0" not in it["item_licences"] and it["licence"] == "CC-BY-4.0", it["id"]
            if any(s == "wb" for s in it["sources"]):
                assert "CC-BY-4.0" in it["item_licences"]
            assert it["licences"] == ["CC-BY-4.0", "CC-BY-SA-4.0"], it["id"]
    assert seen > 30


def test_every_stated_vdem_value_comes_with_its_interval(built, snap):
    out, _ = built
    checked = 0
    for it in read_split(out, "train"):
        ans = it["messages"][-1]["content"]
        for line in ans.split("\n"):
            ids = [c for c in citations(line) if c.startswith("vdem:")]
            for cid in ids:
                lo, hi = snap.interval(cid)
                if fmt(snap.cell(cid), 3) not in line:
                    continue  # a derived figure (a change, a gap) cited to the cell, not its value
                assert f"{fmt(lo, 3)} " in line and f"{fmt(hi, 3)})" in line, (it["id"], line)
                checked += 1
    assert checked > 50


def test_a_vdem_cell_is_refused_under_wb_only_licences(built, snap_wb, guard):
    out, _ = built
    it = next(x for x in read_split(out, "train") if x["subtype"] == "lookup" and x["sources"] == ["vdem"])
    assert [r for r, _ in gates.check(it, guard, snap_wb.licences)] == ["licence"]
    assert parse_cell(next(c for c in _cells(it) if c.startswith("vdem:")))[0].startswith("v2x_")


def test_snapshot_without_vdem_serves_no_vdem_series(snap_wb):
    assert snap_wb.vdem is None and not any(s.startswith("v2x_") for s in snap_wb.series)
    assert snap_wb.sources == ("wb",)
    full = GovSnapshot(MANIFEST, 7, vdem_manifest=VDEM_MANIFEST)
    assert full.sources == ("wb", "vdem") and full.root == snap_wb.root
