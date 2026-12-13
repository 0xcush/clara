"""The eval declares `appraise_projects` in the form the items were built with, and records it only when it is flows.

Two fixture builds on one seed, one per form: the lists build is gov-sft-v2's shape, the flows build gov-sft-v3's.
"""

import json

import pytest
from clara_train.build import HELD_OUT, build, system_prompt
from clara_train.render import render_item
from clara_train.tools import VERTICALS, schemas

from agent import report
from agent.backends import Scripted
from agent.env import Env, appraisal_form_for
from agent.formats import JsonTools
from agent.items import load
from agent.loop import opening
from agent.run import main, run_condition
from agent.systems import script


def _build(tmp_path_factory, gov_paths, form):
    out = tmp_path_factory.mktemp(f"appraisal-{form}")
    g = gov_paths
    build(g["manifest"], out, seed=g["seed"], n_train=16, n_dev=4, n_held=130, vdem_manifest=g["vdem"],
          verticals=VERTICALS, appraisal_form=form)
    return out


@pytest.fixture(scope="module")
def lists_out(tmp_path_factory, gov_paths):
    return _build(tmp_path_factory, gov_paths, "lists")


@pytest.fixture(scope="module")
def flows_out(tmp_path_factory, gov_paths):
    return _build(tmp_path_factory, gov_paths, "flows")


def _items(out) -> list[dict]:
    return [it for name in HELD_OUT for it in load(out / f"{name}.jsonl")[1]]


def _env(g, form=None, verticals=VERTICALS) -> Env:
    kw = {} if form is None else {"appraisal_form": form}
    return Env.training(g["manifest"], g["seed"], g["vdem"], verticals=verticals, **kw)


def _appraisal_calls(it) -> list[dict]:
    return [c for c in it.get("plan") or () if c["name"] == "appraise_projects"]


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _mixed(lists_out, flows_out) -> list[dict]:
    """A flows appraisal item and a lists one. A build's ids hash the params, which the form leaves alone, so the
    lists copy gets its own id."""
    f = _pick(_items(flows_out), ("appraisal",))[0]
    ls = _pick(_items(lists_out), ("appraisal",))[0]
    return [f, dict(ls, id=ls["id"] + "-lists")]


def _pick(items, families=("appraisal", "fiscal")):
    """One answerable item with an appraisal call and one of each other family asked for."""
    out = [next(it for it in items if it["family"] == "appraisal" and _appraisal_calls(it))]
    out += [next(it for it in items if it["family"] == f) for f in families if f != "appraisal"]
    return out


def test_the_items_give_the_form_they_were_built_with(lists_out, flows_out, gov_items):
    lists, flows = _items(lists_out), _items(flows_out)
    assert any(_appraisal_calls(it) for it in flows)
    assert appraisal_form_for(lists) == "lists"
    assert appraisal_form_for(flows) == "flows"
    # gov-sft-v1 items and a vertical build's non-appraisal rows: no appraisal call, the declaration there always was.
    assert appraisal_form_for([it for s in gov_items.values() for it in s]) == "lists"
    assert appraisal_form_for([it for it in flows if not _appraisal_calls(it)]) == "lists"
    assert appraisal_form_for([]) == "lists"
    # An explicit form wins over the items (a lists adapter on flows items); an unknown one is refused.
    assert appraisal_form_for(flows, "lists") == "lists" and appraisal_form_for(lists, "flows") == "flows"
    with pytest.raises(ValueError, match="appraisal form"):
        appraisal_form_for(flows, "rows")


def test_items_of_both_forms_are_refused(lists_out, flows_out):
    mixed = _mixed(lists_out, flows_out)
    with pytest.raises(ValueError, match="mix appraisal forms") as e:
        appraisal_form_for(mixed)
    assert f"flows ({mixed[0]['id']})" in str(e.value) and f"lists ({mixed[1]['id']})" in str(e.value)
    # One call whose projects use both forms is just as mixed.
    one = json.loads(json.dumps(mixed[0]))
    call = _appraisal_calls(one)[0]
    call["arguments"]["document"]["projects"].append(
        {"id": "extra", "benefits": ["0", "1"], "costs": ["1", "0"]})
    with pytest.raises(ValueError, match="mix appraisal forms"):
        appraisal_form_for([one])


def test_lists_declares_what_every_eval_declared_before(gov_paths, lists_out):
    """No argument and an explicit lists give the same bytes as schemas() and system_prompt() called the way env.py
    called them before the form existed, and the lists build's tools.json."""
    for verticals in ((), ("appraisal",), VERTICALS):
        before = _env(gov_paths, verticals=verticals)
        lists = _env(gov_paths, "lists", verticals)
        snap = before.snap
        legacy = schemas(snap.countries, snap.series, before.verticals)
        assert json.dumps(lists.schemas, sort_keys=True) == json.dumps(legacy, sort_keys=True)
        assert json.dumps(before.schemas, sort_keys=True) == json.dumps(legacy, sort_keys=True)
        assert lists.system == before.system == system_prompt(snap.countries, snap.series, snap.years, snap.sources,
                                                               before.verticals)
        assert before.appraisal_form == lists.appraisal_form == "lists" and lists.declaration() == {}
    tools = (json.dumps(_env(gov_paths).schemas, sort_keys=True, ensure_ascii=False, indent=1) + "\n").encode()
    assert tools == (lists_out / "tools.json").read_bytes()


def test_flows_declares_what_the_flows_build_trained_on(gov_paths, flows_out, lists_out):
    """A flows Env's tool list is the flows build's tools.json, byte for byte, and its rendered system turn is the
    flows build's rendered row; a lists Env would show the model the other declaration."""
    flows = _env(gov_paths, "flows")
    tools = (json.dumps(flows.schemas, sort_keys=True, ensure_ascii=False, indent=1) + "\n").encode()
    assert tools == (flows_out / "tools.json").read_bytes()
    assert tools != (lists_out / "tools.json").read_bytes()
    decl = next(t for t in flows.schemas if t["name"] == "appraise_projects")
    project = decl["parameters"]["properties"]["document"]["properties"]["projects"]["items"]
    assert {"capital", "annual", "benefits", "costs"} <= set(project["properties"])
    assert "capital[i]" in decl["description"]
    fmt = JsonTools(flows.schemas)
    seen = 0
    for name in HELD_OUT:
        rendered = {json.loads(ln)["id"]: json.loads(ln)
                    for ln in (flows_out / f"{name}.rendered.jsonl").read_text(encoding="utf-8").splitlines()}
        for it in load(flows_out / f"{name}.jsonl")[1]:
            if not _appraisal_calls(it):
                continue
            prompt = fmt.prompt(opening(it), False)[0]["content"]
            assert prompt == rendered[it["id"]]["messages"][0]["content"]
            assert prompt == render_item(it, flows.schemas)["messages"][0]["content"]
            assert prompt != JsonTools(_env(gov_paths).schemas).prompt(opening(it), False)[0]["content"]
            seen += 1
    assert seen
    with pytest.raises(ValueError, match="appraisal form"):
        _env(gov_paths, "rows")


def test_meta_records_the_form_only_for_a_flows_appraisal_declaration(gov_paths, lists_out, flows_out):
    def meta_of(env, items):
        fmt = JsonTools(env.schemas)
        meta, rows = run_condition("oracle", items, env, Scripted(script("oracle", items, fmt, env)), fmt, seed=0)
        assert all(r["accuracy"] == 1 for r in rows), [(r["id"], r["outcome"]) for r in rows]
        return meta

    flows_items, lists_items = _pick(_items(flows_out)), _pick(_items(lists_out))
    m = meta_of(_env(gov_paths, "flows"), flows_items)
    assert m["appraisal_form"] == "flows" and m["verticals"] == ["appraisal", "fiscal"]
    # Lists, declared by default or by name, adds no key: a v2 meta line keeps its keys and their order.
    for env in (_env(gov_paths), _env(gov_paths, "lists")):
        m = meta_of(env, lists_items)
        assert "appraisal_form" not in m
        assert list(m)[list(m).index("verticals") + 1] == "snapshot"
    # Flows without appraisal among the verticals declares nothing in that form, so records nothing.
    fiscal = [it for it in _items(flows_out) if it["family"] == "fiscal"][:2]
    m = meta_of(_env(gov_paths, "flows", ("fiscal",)), fiscal)
    assert "appraisal_form" not in m and m["verticals"] == ["fiscal"]


def test_the_harness_declares_flows_for_flows_items(gov_paths, lists_out, flows_out, tmp_path, capsys):
    g = gov_paths
    base = ["--manifest", str(g["manifest"]), "--vdem-manifest", str(g["vdem"]), "--snapshot-seed", str(g["seed"]),
            "--backend", "scripted", "--script", "oracle", "--out", str(tmp_path)]
    flows = _write(tmp_path / "flows.jsonl", _pick(_items(flows_out)))
    lists = _write(tmp_path / "lists.jsonl", _pick(_items(lists_out)))

    assert main(["--items", str(flows), "--condition", "v3"] + base) == 0
    meta, rows = report.read(tmp_path / "v3.jsonl")
    assert meta["appraisal_form"] == "flows" and all(r["accuracy"] == 1 for r in rows)

    assert main(["--items", str(lists), "--condition", "v2"] + base) == 0
    meta, rows = report.read(tmp_path / "v2.jsonl")
    assert "appraisal_form" not in meta and all(r["accuracy"] == 1 for r in rows)

    # The override: flows items under the lists declaration, as a v2 adapter would be shown them.
    assert main(["--items", str(flows), "--condition", "v3-lists", "--appraisal-form", "lists"] + base) == 0
    meta, _ = report.read(tmp_path / "v3-lists.jsonl")
    assert "appraisal_form" not in meta

    mixed = _write(tmp_path / "mixed-items.jsonl", _mixed(lists_out, flows_out))
    capsys.readouterr()
    assert main(["--items", str(mixed), "--condition", "mixed"] + base) == 2
    assert "mix appraisal forms" in capsys.readouterr().err and not (tmp_path / "mixed.jsonl").exists()
