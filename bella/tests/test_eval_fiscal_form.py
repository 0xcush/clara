"""eval_job declares `fiscal_scenarios` in the form the evaluated items were built with, and records it.

A gov-sft-v4 item set (units) is shown the unit-named declaration its training rows carried; a v3 (flows, core), v2
(lists, core) and v1 set (no vertical) are shown exactly what they were before, and their record and transcript meta
keep their bytes. Modules outside bella/ are imported inside the tests, so collecting this file in a cut imports
nothing from them.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import bella_testlib as lib
import eval_job

BELLA = lib.BELLA
CONFIG = BELLA / "jobs" / "eval-gemma-4-e4b-gov.toml"


def checkout_only() -> None:
    if lib.shipped(BELLA) or not (BELLA.parent / "training" / "tests" / "fixtures").is_dir():
        pytest.skip("needs a checkout: the items are built from training/tests/fixtures")


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    """(harness, dry config, items per build, snapshot paths, templates): training's fixture build with both
    verticals (v2's shape), reformed to flows (v3) and then to the unit-named fiscal form (v4), as the real builds
    were made. n_held = 40 puts fiscal items in every held-out split."""
    checkout_only()
    cfg = eval_job.load_config(CONFIG, dry=True)
    h = eval_job.import_harness(*eval_job.harness_root(True))
    from clara_train import reform as R
    from clara_train.build import build
    from clara_train.tools import VERTICALS

    fx = BELLA.parent / "training" / "tests" / "fixtures"
    snap = (fx / "manifest.json", 7, fx / "vdem" / "manifest.json")
    root = tmp_path_factory.mktemp("fiscal")
    dirs = {"v2": root / "v2", "v3": root / "v3", "v4": root / "v4"}
    build(snap[0], dirs["v2"], seed=snap[1], n_train=10, n_dev=4, n_held=40, vdem_manifest=snap[2],
          verticals=VERTICALS)
    R.reform(dirs["v2"], dirs["v3"], "flows")
    R.reform(dirs["v3"], dirs["v4"], fiscal_form="units")
    items = {k: [it for s in cfg["items"]["split"] for it in h.items.load(d / f"{s}.jsonl")[1]]
             for k, d in dirs.items()}
    tools = {k: (d / "tools.json").read_bytes() for k, d in dirs.items()}
    return SimpleNamespace(h=h, cfg=cfg, items=items, tools=tools, snap=snap,
                           templates=eval_job.dry_templates(cfg, fx))


def calls(it) -> list[dict]:
    return [c for c in it.get("plan") or () if c["name"] == "fiscal_scenarios"]


def picked(items: list[dict]) -> list[dict]:
    """A fiscal item with a core call, an appraisal item and one of no vertical family."""
    return [next(it for it in items if it["family"] == "fiscal" and calls(it)),
            next(it for it in items if it["family"] == "appraisal"),
            next(it for it in items if it["family"] not in ("appraisal", "fiscal"))]


def tools_json(env) -> bytes:
    return (json.dumps(env.schemas, sort_keys=True, ensure_ascii=False, indent=1) + "\n").encode()


def first_prompts(b: SimpleNamespace, items: list[dict]):
    """(env, transcript meta, first-turn prompt per item id), as eval_job runs a tools condition with the dry config's
    format, on a scripted backend that keeps what the model is shown."""
    from agent.backends import Scripted

    ev = b.cfg["eval"]
    env = eval_job.eval_env(b.h, *b.snap, items)
    fmt = b.h.run.make_format(ev["format"], env, b.templates, ev["template_key"], ev["enums"])
    backend = Scripted(lambda item, turn: "")
    meta, _ = b.h.run.run_condition("tools-base", items, env, backend, fmt, seed=ev["seed"], max_turns=ev["max_turns"])
    return env, meta, {k: p[0] for k, p in backend.prompts.items()}


UNITS_NOTE = "_pct_gdp is percent of GDP"


def test_units_items_are_shown_the_units_declaration_and_it_is_recorded(builds):
    from clara_train.tools import VERTICALS, schemas

    b = builds
    items = picked(b.items["v4"])
    assert "growth_pct" in calls(items[0])[0]["arguments"]["document"]["years"][0]
    env, meta, prompts = first_prompts(b, items)
    assert env.fiscal_form == "units" and env.appraisal_form == "flows" and tools_json(env) == b.tools["v4"]
    snap = env.snap
    assert env.schemas == schemas(snap.countries, snap.series, VERTICALS, "flows", fiscal_form="units")
    assert meta["fiscal_form"] == "units" and meta["verticals"] == ["appraisal", "fiscal"]
    assert eval_job.declared(env) == {"verticals": ["appraisal", "fiscal"], "appraisal_form": "flows",
                                      "fiscal_form": "units"}
    # The units description reaches the model's first turn; a core environment would not have shown it.
    assert all(UNITS_NOTE in p for p in prompts.values())


@pytest.mark.parametrize("build, appraisal, declared", [
    ("v3", "flows", b'{"verticals": ["appraisal", "fiscal"], "appraisal_form": "flows"}'),
    ("v2", "lists", b'{"verticals": ["appraisal", "fiscal"]}'),
])
def test_v3_and_v2_items_are_shown_what_they_were_before(builds, build, appraisal, declared):
    """The environment, its declaration bytes and the transcript meta bytes are those of the environment eval_job
    built before the fiscal form existed (Env.training with the appraisal form only)."""
    b = builds
    items = picked(b.items[build])
    env, meta, prompts = first_prompts(b, items)
    assert env.fiscal_form == "core" and env.appraisal_form == appraisal and tools_json(env) == b.tools[build]
    plain = b.h.Env.training(*b.snap, verticals=("appraisal", "fiscal"), appraisal_form=appraisal)
    assert tools_json(env) == tools_json(plain) and env.system == plain.system
    assert json.dumps(eval_job.declared(env)).encode() == declared
    assert "fiscal_form" not in meta and not any(UNITS_NOTE in p for p in prompts.values())

    from agent.backends import Scripted
    ev = b.cfg["eval"]
    fmt = b.h.run.make_format(ev["format"], plain, b.templates, ev["template_key"], ev["enums"])
    before, _ = b.h.run.run_condition("tools-base", items, plain, Scripted(lambda item, turn: ""), fmt,
                                      seed=ev["seed"], max_turns=ev["max_turns"])
    assert json.dumps(meta, ensure_ascii=False) == json.dumps(before, ensure_ascii=False)


def test_v1_items_and_rows_without_a_fiscal_call_declare_core(builds, tmp_path):
    b = builds
    v1 = [it for f in eval_job.dry_items(b.cfg, b.h, tmp_path)[0].values() for it in b.h.items.load(f)[1]]
    env, meta, _ = first_prompts(b, v1)
    assert env.fiscal_form == "core" and "fiscal_form" not in meta
    assert eval_job.declared(env) == {"verticals": []}
    # A v4 build's rows of no fiscal call carry nothing to read the form from: core, as before.
    rest = [it for it in b.items["v4"] if not calls(it)][:6]
    env, meta, _ = first_prompts(b, rest)
    assert env.fiscal_form == "core" and "fiscal_form" not in meta


def test_an_item_set_of_both_forms_is_refused_before_any_prompt(builds):
    b = builds
    units = picked(b.items["v4"])[0]
    core = picked(b.items["v3"])[0]
    with pytest.raises(eval_job.ConfigError, match="items mix fiscal forms"):
        eval_job.eval_env(b.h, *b.snap, [units, dict(core, id=core["id"] + "-core")])
