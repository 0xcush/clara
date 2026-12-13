import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from clara_train import gates
from clara_train import templates as T
from clara_train.build import HELD_OUT, LANGS, MIX, SPLITS, build, counts, stratify
from clara_train.budget import SECTORS
from clara_train.cells import parse_cell
from clara_train.data import GovSnapshot

MANIFEST = Path(__file__).parent / "fixtures" / "manifest.json"
VDEM_MANIFEST = Path(__file__).parent / "fixtures" / "vdem" / "manifest.json"
FIXTURE_YEARS = (2014, 2021)


def _rows(out, name):
    return [json.loads(line) for line in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="session")
def by_split(built):
    out, _ = built
    return {name: _rows(out, name) for name in SPLITS}


@pytest.fixture(scope="session")
def held(built):
    return built[1]["held_out_splits"]


def _countries_years(it):
    """Scope countries and snapshot years an item names, reads or asks about, from its cells and params."""
    p = it["params"]
    cs, ys = set(), set()
    for cid in gates.item_cells(it):
        _, c, y = parse_cell(cid)
        cs.add(c)
        ys.add(y)
    cs.update([p["country"]] if "country" in p else [])
    cs.update(p.get("countries") or [])
    ys.update([p["year"]] if "year" in p else [])
    ys.update(p.get("years") or [])
    ys.update([p["context"][1]] if "context" in p else [])
    return cs, {y for y in ys if FIXTURE_YEARS[0] <= y <= FIXTURE_YEARS[1]}


def _alt(words) -> str:
    return "(?:" + "|".join(re.escape(w) for w in sorted(set(words), key=lambda w: (-len(w), w))) + ")"


def _slots() -> dict[str, str]:
    """Slot patterns: closed vocabularies where the slot has one, so a short template ("{topic}", "{c}") only
    matches its own questions."""
    snap = GovSnapshot(MANIFEST, 7, vdem_manifest=VDEM_MANIFEST)
    names = [snap.country_name(c, lang) for c in snap.countries for lang in LANGS]
    names += [n for v in T.OUT_OF_SCOPE_COUNTRIES.values() for n in v]
    topics = [w for v in T.SHORT_TOPIC.values() for ws in v.values() for w in ws]
    topics += [w for v in T.UNTRACKED_TOPICS.values() for w in v] + [w for v in T.OUT_OF_SCOPE_TOPICS.values() for w in v]
    terms = [w for v in T.AMBIGUOUS_TOPICS.values() for w in v]
    from clara_train.series import ARTICLES, SERIES
    arts = [a for g in ARTICLES.values() for t in g.values() for a in t]
    return {"c": _alt(names), "y": r"\d{4}", "y1": r"\d{4}", "y2": r"\d{4}", "topic": _alt(topics), "term": _alt(terms),
            "label": _alt([lab for s in SERIES.values() for lab in s.label.values()]),
            "theme": _alt([w for _, ws in T.THEMES.values() for w in ws.values()]),
            "sector": _alt([w for v in SECTORS.values() for w in v.values()]),
            "order": _alt([w for v in T.ORDER_WORD.values() for w in v.values()]),
            "art": _alt(arts), "Art": _alt(arts), "de_art": _alt(arts)}


SLOTS = None


def _pattern(template: str) -> re.Pattern:
    global SLOTS
    if SLOTS is None:
        SLOTS = _slots()
    out, pos = [], 0
    for m in re.finditer(r"\{([^}]*)\}", template):
        out.append(re.escape(template[pos:m.start()]))
        out.append(SLOTS.get(m.group(1), ".+?"))
        pos = m.end()
    out.append(re.escape(template[pos:]))
    return re.compile("".join(out) + r"\Z", re.S)


def _ask(it) -> str:
    """The line of the question that carries the phrasing (budget questions put it last)."""
    return next(m["content"] for m in it["messages"] if m["role"] == "user").split("\n")[-1]


def _matches(it, table, k) -> bool:
    return bool(_pattern(T.PHRASINGS[table][it["lang"]][k]).match(_ask(it)))


def test_held_out_choices_are_recorded_and_sized(held, snap):
    assert len(held["countries"]) == 1 and set(held["countries"]) <= set(snap.countries)
    assert held["years"] == [2020, 2021]
    assert set(held["phrasings"]) == set(T.PHRASINGS)
    for table, ks in held["phrasings"].items():
        assert len(ks) == 2, table
        assert all(len(T.PHRASINGS[table][lang]) > 2 for lang in LANGS), table


def test_every_held_out_split_is_non_empty(by_split):
    for name in HELD_OUT:
        assert by_split[name], name
        assert {it["split"] for it in by_split[name]} == {name}


def test_splits_are_disjoint(by_split):
    seen_ids, seen_params = set(), set()
    for name in SPLITS:
        ids = {it["id"] for it in by_split[name]}
        params = {it["params_sha256"] for it in by_split[name]}
        assert not ids & seen_ids and not params & seen_params, name
        seen_ids |= ids
        seen_params |= params


def test_train_and_dev_never_see_a_held_out_country_year_or_phrasing(by_split, held):
    hc, hy = set(held["countries"]), set(held["years"])
    checked = 0
    for name in ("train", "dev"):
        for it in by_split[name]:
            cs, ys = _countries_years(it)
            assert not cs & hc, (it["id"], cs & hc)
            assert not ys & hy, (it["id"], ys & hy)
            table = T.SUBTYPE_PHRASING[it["subtype"]]
            for k in held["phrasings"][table]:
                assert not _matches(it, table, k), (it["id"], table, k, _ask(it))
            assert _matches(it, table, it["params"]["variant"]), it["id"]
            checked += 1
    assert checked == 300


def test_no_held_out_phrasing_text_in_any_train_question(by_split, held):
    asks: dict[tuple, set] = {}
    for it in by_split["train"]:
        asks.setdefault((T.SUBTYPE_PHRASING[it["subtype"]], it["lang"]), set()).add(_ask(it))
    checked = 0
    for table, ks in held["phrasings"].items():
        for k in ks:
            for lang in LANGS:
                pat = _pattern(T.PHRASINGS[table][lang][k])
                got = asks.get((table, lang), set())
                assert not any(pat.match(a) for a in got), (table, k, lang)
                checked += len(got)
    assert checked > 200


def test_each_held_out_split_differs_from_train_on_its_own_axis_only(by_split, held):
    hc, hy = set(held["countries"]), set(held["years"])
    for it in by_split["test-country"]:
        cs, ys = _countries_years(it)
        assert cs & hc and not ys & hy, it["id"]
        assert it["params"]["variant"] not in held["phrasings"][T.SUBTYPE_PHRASING[it["subtype"]]]
    for it in by_split["test-year"]:
        cs, ys = _countries_years(it)
        assert ys & hy and not cs & hc, it["id"]
        assert it["params"]["variant"] not in held["phrasings"][T.SUBTYPE_PHRASING[it["subtype"]]]
    for it in by_split["test-template"]:
        cs, ys = _countries_years(it)
        table = T.SUBTYPE_PHRASING[it["subtype"]]
        assert not cs & hc and not ys & hy, it["id"]
        assert it["params"]["variant"] in held["phrasings"][table] and _matches(it, table, it["params"]["variant"])


def test_after_snapshot_reads_no_cell_and_offers_the_last_year(by_split):
    rows = [it for name in SPLITS for it in by_split[name] if it["subtype"] == "after_snapshot"]
    assert rows
    for it in rows:
        assert len(it["plan"]) == 1 and it["plan"][0]["arguments"]["year"] > FIXTURE_YEARS[1]
        assert str(FIXTURE_YEARS[1]) in it["messages"][-1]["content"].split("\n")[-1]


def _synthetic(total: int) -> list[dict]:
    rows = []
    for family, subtype, n in counts(total):
        for i in range(n):
            h = f"{subtype}-{i:06d}"
            rows.append({"id": h, "family": family, "subtype": subtype, "lang": LANGS[i % 3], "params_sha256": h})
    random.Random(0).shuffle(rows)
    return rows


def _shares(rows):
    c = Counter((it["family"], it["lang"]) for it in rows)
    return {k: v / len(rows) for k, v in c.items()}


def test_max_items_5000_keeps_family_language_shares_within_a_point():
    full = _synthetic(20000)
    cut = stratify(full, 5000, 20261107)
    assert len(cut) == 5000
    a, b = _shares(full), _shares(cut)
    assert set(a) == set(b) == {(m[0], lang) for m in MIX for lang in LANGS}
    assert max(abs(a[k] - b[k]) for k in a) <= 0.01
    sub_a = Counter(it["subtype"] for it in full)
    sub_b = Counter(it["subtype"] for it in cut)
    assert all(abs(sub_a[s] / 20000 - sub_b[s] / 5000) <= 0.001 for s in sub_a)
    assert [it["id"] for it in cut] == [it["id"] for it in full if it["id"] in {x["id"] for x in cut}]
    assert {it["id"] for it in stratify(full, 2000, 20261107)} <= {it["id"] for it in cut}


def test_max_items_on_a_build_is_a_stratified_subset(built, guard, tmp_path):
    out, _ = built
    full = _rows(out, "train")
    res = build(MANIFEST, tmp_path, seed=7, n_train=270, n_dev=30, guard=guard, max_items=135,
                vdem_manifest=VDEM_MANIFEST)
    cut = _rows(tmp_path, "train")
    assert len(cut) == 135 and res["summary"]["train"]["items"] == 135
    assert {it["id"] for it in cut} <= {it["id"] for it in full}
    a = Counter((it["family"], it["subtype"], it["lang"]) for it in full)
    b = Counter((it["family"], it["subtype"], it["lang"]) for it in cut)
    assert all(abs(b[k] - a[k] * 135 / len(full)) < 1 for k in a)
    for name in ("dev",) + HELD_OUT:
        assert (out / f"{name}.jsonl").read_bytes() == (tmp_path / f"{name}.jsonl").read_bytes(), name


def test_two_builds_write_identical_held_out_splits_and_datasheet(built, guard, tmp_path):
    out, _ = built
    other = tmp_path / "b"
    sheets = []
    for d in (tmp_path / "a", other):
        ds = tmp_path / f"{d.name}.md"
        ds.write_text("# x\n<!-- generated: build.py --datasheet; do not edit by hand -->\n<!-- end generated -->\n",
                      encoding="utf-8")
        build(MANIFEST, d, seed=7, n_train=270, n_dev=30, guard=guard, datasheet=ds, vdem_manifest=VDEM_MANIFEST)
        sheets.append(ds.read_bytes())
    assert sheets[0] == sheets[1]
    for name in SPLITS:
        for suffix in (".jsonl", ".rendered.jsonl"):
            assert (out / f"{name}{suffix}").read_bytes() == (other / f"{name}{suffix}").read_bytes(), name
