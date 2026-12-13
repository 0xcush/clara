import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from clara_evals.build import TYPES, BuildError, build, growth_pct, prepare_snapshot, round_half_away
from clara_evals.canonical import dumps
from clara_evals.series import SERIES, cell_id, change_unit
from clara_evals.templates import LANGS, TEMPLATES, render, rounding_phrase

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = FIXTURES / "manifest.json"


def raw_cells():
    """Cell values read straight from the snapshot files, independent of snapshot.py."""
    out = {}
    for p in (FIXTURES / "snapshot" / "wb-wdi" / "data").glob("*.json"):
        for rec in json.loads(p.read_text(), parse_float=Decimal, parse_int=Decimal)[1]:
            out[cell_id(rec["indicator"]["id"], rec["countryiso3code"], int(rec["date"]))] = rec["value"]
    return out


def as_jsonl(items):
    return "".join(dumps(it) + "\n" for it in items).encode()


def test_committed_fixture_bench_is_reproducible(snap):
    assert as_jsonl(build(snap, per_cell=2)) == (FIXTURES / "items.jsonl").read_bytes()


def test_same_snapshot_same_bytes_and_seed_matters(snap):
    # Each seed holds out its own lookup slots, so each gets its own view.
    v7, v8 = (prepare_snapshot(MANIFEST, s, per_cell=2, per_fact=2)[1] for s in (7, 8))
    a = as_jsonl(build(v7, per_cell=2, seed=7))
    assert a == as_jsonl(build(v7, per_cell=2, seed=7))
    assert a != as_jsonl(build(v8, per_cell=2, seed=8))


def test_balanced_over_types_and_languages(items):
    counts = Counter((it["type"], it["lang"]) for it in items)
    assert set(counts) == {(t, l) for t in TYPES for l in LANGS}
    assert len(set(counts.values())) == 1
    assert len({it["id"] for it in items}) == len(items)


def test_not_enough_candidates_is_an_error(snap):
    with pytest.raises(BuildError):
        build(snap, per_cell=100)


def test_gold_recomputed_from_snapshot_cells(items, snap):
    for it in items:
        p, g = it["params"], it["gold"]
        vals = [snap.cells[c] for c in p["cells"]]
        if it["type"] == "unanswerable":
            assert g == "abstain" and vals == [None] and it["gold_citations"] == []
            assert it["stratum"] in ("natural", "masked")
            continue
        assert all(v is not None for v in vals)
        assert [c["cell"] for c in it["gold_citations"]] == p["cells"]
        conv = SERIES[p["series"]]
        if it["type"] == "lookup":
            assert Decimal(g["unrounded"]) == vals[0]
            assert g["unit"] == conv.unit and g["decimals"] == conv.decimals
        elif it["type"] == "change":
            v1, v2 = vals
            expect = (v2 - v1) / v1 * 100 if conv.change == "growth" else v2 - v1
            assert abs(Decimal(g["unrounded"]) - expect) < Decimal("1e-20")
            assert g["unit"] == change_unit(conv) and g["op"] == conv.change
        elif it["type"] == "comparison":
            assert g["value"] == p["countries"][vals.index(max(vals))]
        elif it["type"] == "ranking":
            assert [snap.cells[cell_id(p["series"], c, p["years"][0])] for c in g["value"]] == sorted(vals, reverse=True)
        if g.get("kind") == "number":
            assert Decimal(g["value"]) == round_half_away(Decimal(g["unrounded"]), g["decimals"])


def test_questions_are_templates_filled_from_snapshot(snap, items):
    """Rule 2: every question is exactly a hand-written template applied to snapshot names and params."""
    for it in items:
        p, lang = it["params"], it["lang"]
        names = [snap.country[lang][c] for c in p["countries"]]
        slots = {"ind": snap.indicator[lang][p["series"]]}
        kind = it["type"]
        if kind in ("lookup", "unanswerable"):
            slots.update(c=names[0], y=p["years"][0], rnd=rounding_phrase(lang, SERIES[p["series"]].decimals))
        elif kind == "comparison":
            slots.update(c1=names[0], c2=names[1], y=p["years"][0])
        elif kind == "ranking":
            slots.update(c1=names[0], c2=names[1], c3=names[2], y=p["years"][0])
        else:
            kind = f"change.{p['op']}"
            slots.update(c=names[0], y1=p["years"][0], y2=p["years"][1],
                         rnd=rounding_phrase(lang, it["gold"]["decimals"]))
        assert it["question"] == render(kind, lang, **slots)
        assert "{" not in it["question"] and "}" not in it["question"]


def test_every_template_has_every_language():
    for kind, by_lang in TEMPLATES.items():
        assert set(by_lang) == set(LANGS), kind


def test_unanswerable_phrasing_matches_lookup():
    assert TEMPLATES["unanswerable"] is TEMPLATES["lookup"]


def test_rounding_and_growth_rules():
    assert round_half_away(Decimal("2.5"), 0) == Decimal("3")
    assert round_half_away(Decimal("-2.5"), 0) == Decimal("-3")
    assert round_half_away(Decimal("0.125"), 2) == Decimal("0.13")
    assert growth_pct(Decimal("200"), Decimal("250")) == Decimal("25")
    assert rounding_phrase("en", 1) == "rounded to 1 decimal place"
    assert rounding_phrase("pt", 2) == "arredondado para 2 casas decimais"
