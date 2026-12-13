"""The eval declares `fiscal_scenarios` in the form the items were built with, and records it only when it is units.

Three fixture builds on one seed, made the way the real ones were: a lists/core build (gov-sft-v2's shape), reformed
to flows (v3), reformed again to the unit-named fiscal form (v4, training/FISCAL.md).
"""

import json

import pytest
from clara_train import reform as R
from clara_train.build import HELD_OUT, build
from clara_train.render import render_item
from clara_train.tools import FISCAL_UNIT_KEYS, VERTICALS, schemas

from agent import report
from agent.backends import Scripted
from agent.env import Env, fiscal_form_for
from agent.formats import JsonTools
from agent.items import load
from agent.loop import opening
from agent.run import main, run_condition
from agent.systems import script


@pytest.fixture(scope="module")
def v2_out(tmp_path_factory, gov_paths):
    out = tmp_path_factory.mktemp("fiscal-v2")
    g = gov_paths
    build(g["manifest"], out, seed=g["seed"], n_train=16, n_dev=4, n_held=130, vdem_manifest=g["vdem"],
          verticals=VERTICALS)
    return out


@pytest.fixture(scope="module")
def v3_out(v2_out, tmp_path_factory):
    out = tmp_path_factory.mktemp("fiscal-v3") / "v3"
    R.reform(v2_out, out, "flows")
    return out


@pytest.fixture(scope="module")
def v4_out(v3_out, tmp_path_factory):
    out = tmp_path_factory.mktemp("fiscal-v4") / "v4"
    R.reform(v3_out, out, fiscal_form="units")
    return out


def _items(out) -> list[dict]:
    return [it for name in HELD_OUT for it in load(out / f"{name}.jsonl")[1]]


def _env(g, fiscal=None, appraisal="flows", verticals=VERTICALS) -> Env:
    kw = {} if fiscal is None else {"fiscal_form": fiscal}
    return Env.training(g["manifest"], g["seed"], g["vdem"], verticals=verticals, appraisal_form=appraisal, **kw)


def _fiscal_calls(it) -> list[dict]:
    return [c for c in it.get("plan") or () if c["name"] == "fiscal_scenarios"]


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _tools(env) -> bytes:
    return (json.dumps(env.schemas, sort_keys=True, ensure_ascii=False, indent=1) + "\n").encode()


def _pick(items, families=("appraisal", "fiscal")):
    """One answerable item with a fiscal call and one of each other family asked for."""
    out = [next(it for it in items if it["family"] == "fiscal" and _fiscal_calls(it))]
    out += [next(it for it in items if it["family"] == f) for f in families if f != "fiscal"]
    return out


def _mixed(v3_out, v4_out) -> list[dict]:
    """A units fiscal item and a core one. The reform keeps ids, so the core copy gets its own."""
    u = _pick(_items(v4_out), ())[0]
    c = _pick(_items(v3_out), ())[0]
    return [u, dict(c, id=c["id"] + "-core")]


def test_the_items_give_the_form_they_were_built_with(v2_out, v3_out, v4_out, gov_items):
    v2, v3, v4 = _items(v2_out), _items(v3_out), _items(v4_out)
    doc = _fiscal_calls(_pick(v4, ())[0])[0]["arguments"]["document"]
    assert set(doc["years"][0]) - {"year"} == set(FISCAL_UNIT_KEYS["years"])
    assert fiscal_form_for(v2) == fiscal_form_for(v3) == "core"
    assert fiscal_form_for(v4) == "units"
    # gov-sft-v1 items and a vertical build's non-fiscal rows: no fiscal call, the declaration there always was.
    assert fiscal_form_for([it for s in gov_items.values() for it in s]) == "core"
    assert fiscal_form_for([it for it in v4 if not _fiscal_calls(it)]) == "core"
    assert fiscal_form_for([]) == "core"
    # An explicit form wins over the items (a v3 adapter on v4 items); an unknown one is refused.
    assert fiscal_form_for(v4, "core") == "core" and fiscal_form_for(v3, "units") == "units"
    with pytest.raises(ValueError, match="fiscal form"):
        fiscal_form_for(v4, "pct")


def test_items_of_both_forms_are_refused(v3_out, v4_out):
    mixed = _mixed(v3_out, v4_out)
    with pytest.raises(ValueError, match="mix fiscal forms") as e:
        fiscal_form_for(mixed)
    assert f"units ({mixed[0]['id']})" in str(e.value) and f"core ({mixed[1]['id']})" in str(e.value)
    # One call whose shocks are in the core form beside unit-named years is just as mixed.
    one = json.loads(json.dumps(mixed[0]))
    call = _fiscal_calls(one)[0]
    call["arguments"]["document"]["shocks"] = {"growth": "-0.015", "interest": "0.02", "primary_balance": "-1"}
    with pytest.raises(ValueError, match="mix fiscal forms"):
        fiscal_form_for([one])


def test_core_declares_what_every_eval_declared_before(gov_paths, v2_out, v3_out):
    """No fiscal argument and an explicit core give the same bytes as schemas() called without a fiscal form, and
    the v2 and v3 builds' tools.json."""
    for appraisal in ("lists", "flows"):
        for verticals in ((), ("fiscal",), VERTICALS):
            before = _env(gov_paths, None, appraisal, verticals)
            core = _env(gov_paths, "core", appraisal, verticals)
            snap = before.snap
            legacy = schemas(snap.countries, snap.series, before.verticals, appraisal)
            assert json.dumps(core.schemas, sort_keys=True) == json.dumps(legacy, sort_keys=True)
            assert json.dumps(before.schemas, sort_keys=True) == json.dumps(legacy, sort_keys=True)
            assert core.system == before.system
            assert before.fiscal_form == core.fiscal_form == "core"
            assert "fiscal_form" not in core.declaration()
    assert _tools(_env(gov_paths, appraisal="lists")) == (v2_out / "tools.json").read_bytes()
    assert _tools(_env(gov_paths)) == (v3_out / "tools.json").read_bytes()


def test_units_declares_what_the_units_build_trained_on(gov_paths, v3_out, v4_out):
    """A units Env's tool list is schemas(..., fiscal_form="units") and the v4 build's tools.json, byte for byte,
    and its rendered system turn is the v4 build's rendered row; a core Env shows the model the other one."""
    units = _env(gov_paths, "units")
    snap = units.snap
    assert units.schemas == schemas(snap.countries, snap.series, VERTICALS, "flows", fiscal_form="units")
    assert _tools(units) == (v4_out / "tools.json").read_bytes()
    assert _tools(units) != (v3_out / "tools.json").read_bytes()
    decl = next(t for t in units.schemas if t["name"] == "fiscal_scenarios")
    year = decl["parameters"]["properties"]["document"]["properties"]["years"]["items"]
    assert {"growth_pct", "primary_balance_pct_gdp", "growth", "primary_balance"} <= set(year["properties"])
    assert "_pct_gdp is percent of GDP" in decl["description"]
    fmt = JsonTools(units.schemas)
    seen = 0
    for name in HELD_OUT:
        rendered = {json.loads(ln)["id"]: json.loads(ln)
                    for ln in (v4_out / f"{name}.rendered.jsonl").read_text(encoding="utf-8").splitlines()}
        for it in load(v4_out / f"{name}.jsonl")[1]:
            if not _fiscal_calls(it):
                continue
            prompt = fmt.prompt(opening(it), False)[0]["content"]
            assert prompt == rendered[it["id"]]["messages"][0]["content"]
            assert prompt == render_item(it, units.schemas)["messages"][0]["content"]
            assert prompt != JsonTools(_env(gov_paths).schemas).prompt(opening(it), False)[0]["content"]
            seen += 1
    assert seen
    with pytest.raises(ValueError, match="fiscal form"):
        _env(gov_paths, "pct")


def _meta(env, items):
    fmt = JsonTools(env.schemas)
    meta, rows = run_condition("oracle", items, env, Scripted(script("oracle", items, fmt, env)), fmt, seed=0)
    assert all(r["accuracy"] == 1 for r in rows), [(r["id"], r["outcome"]) for r in rows]
    return meta


def test_meta_records_the_form_only_for_a_units_fiscal_declaration(gov_paths, v2_out, v3_out, v4_out):
    m = _meta(_env(gov_paths, "units"), _pick(_items(v4_out)))
    assert m["fiscal_form"] == "units" and m["appraisal_form"] == "flows"
    assert m["verticals"] == ["appraisal", "fiscal"]
    # Core, by default or by name, gives the meta line a v3 or v2 eval wrote, byte for byte.
    for appraisal, out in (("flows", v3_out), ("lists", v2_out)):
        items = _pick(_items(out))
        default = _meta(_env(gov_paths, None, appraisal), items)
        named = _meta(_env(gov_paths, "core", appraisal), items)
        assert json.dumps(named, ensure_ascii=False) == json.dumps(default, ensure_ascii=False)
        assert "fiscal_form" not in named
        assert list(named)[list(named).index("verticals") + 1] == ("appraisal_form" if appraisal == "flows"
                                                                     else "snapshot")
    # Units without fiscal among the verticals declares nothing in that form, so records nothing.
    appraisal = [it for it in _items(v4_out) if it["family"] == "appraisal"][:2]
    m = _meta(_env(gov_paths, "units", verticals=("appraisal",)), appraisal)
    assert "fiscal_form" not in m and m["verticals"] == ["appraisal"]


def test_the_harness_declares_units_for_units_items(gov_paths, v3_out, v4_out, tmp_path, capsys):
    g = gov_paths
    base = ["--manifest", str(g["manifest"]), "--vdem-manifest", str(g["vdem"]), "--snapshot-seed", str(g["seed"]),
            "--backend", "scripted", "--script", "oracle", "--out", str(tmp_path)]
    v4 = _write(tmp_path / "v4-items.jsonl", _pick(_items(v4_out)))
    v3 = _write(tmp_path / "v3-items.jsonl", _pick(_items(v3_out)))

    assert main(["--items", str(v4), "--condition", "v4"] + base) == 0
    meta, rows = report.read(tmp_path / "v4.jsonl")
    assert meta["fiscal_form"] == "units" and all(r["accuracy"] == 1 for r in rows)

    assert main(["--items", str(v3), "--condition", "v3"] + base) == 0
    meta, rows = report.read(tmp_path / "v3.jsonl")
    assert "fiscal_form" not in meta and meta["appraisal_form"] == "flows" and all(r["accuracy"] == 1 for r in rows)

    # The override: v4 items under the core declaration, as a v3 adapter would be shown them.
    assert main(["--items", str(v4), "--condition", "v4-core", "--fiscal-form", "core"] + base) == 0
    meta, _ = report.read(tmp_path / "v4-core.jsonl")
    assert "fiscal_form" not in meta

    mixed = _write(tmp_path / "mixed-items.jsonl", _mixed(v3_out, v4_out))
    capsys.readouterr()
    assert main(["--items", str(mixed), "--condition", "mixed"] + base) == 2
    assert "mix fiscal forms" in capsys.readouterr().err and not (tmp_path / "mixed.jsonl").exists()

    with pytest.raises(SystemExit):
        main(["--items", str(v4), "--condition", "bench", "--fiscal-form", "units", "--bench-manifest",
              str(g["manifest"]), "--backend", "scripted", "--out", str(tmp_path)])
    assert "--fiscal-form needs --manifest" in capsys.readouterr().err
