"""eval_job declares `appraise_projects` in the form the evaluated items were built with, and records it.

A gov-sft-v3 item set (flows) is shown the flows declaration its training rows carried; a gov-sft-v2 set (lists) and a
v1 set (no appraisal) are shown exactly what they were before, and their record and transcript meta keep their keys.
Modules outside bella/ are imported inside the tests, so collecting this file in a cut imports nothing from them.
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
    """(harness, dry config, items per form, snapshot paths, templates): training's fixture build with both
    verticals, once per appraisal form on one seed. n_held = 40 puts appraisal items in every held-out split."""
    checkout_only()
    cfg = eval_job.load_config(CONFIG, dry=True)
    h = eval_job.import_harness(*eval_job.harness_root(True))
    from clara_train.build import build
    from clara_train.tools import VERTICALS

    fx = BELLA.parent / "training" / "tests" / "fixtures"
    snap = (fx / "manifest.json", 7, fx / "vdem" / "manifest.json")
    items, tools = {}, {}
    for form in ("lists", "flows"):
        out = tmp_path_factory.mktemp(f"appraisal-{form}")
        build(snap[0], out, seed=snap[1], n_train=10, n_dev=4, n_held=40, vdem_manifest=snap[2], verticals=VERTICALS,
              appraisal_form=form)
        items[form] = [it for s in cfg["items"]["split"] for it in h.items.load(out / f"{s}.jsonl")[1]]
        tools[form] = (out / "tools.json").read_bytes()
    return SimpleNamespace(h=h, cfg=cfg, items=items, tools=tools, snap=snap,
                           templates=eval_job.dry_templates(cfg, fx))


def calls(it) -> list[dict]:
    return [c for c in it.get("plan") or () if c["name"] == "appraise_projects"]


def picked(items: list[dict]) -> list[dict]:
    """An appraisal item with a core call, a fiscal item and one of no vertical family."""
    return [next(it for it in items if it["family"] == "appraisal" and calls(it)),
            next(it for it in items if it["family"] == "fiscal"),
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


def test_flows_items_are_shown_the_flows_declaration_and_it_is_recorded(builds):
    b = builds
    items = picked(b.items["flows"])
    assert "capital" in calls(items[0])[0]["arguments"]["document"]["projects"][0]
    env, meta, prompts = first_prompts(b, items)
    assert env.appraisal_form == "flows" and tools_json(env) == b.tools["flows"]
    assert meta["appraisal_form"] == "flows" and meta["verticals"] == ["appraisal", "fiscal"]
    assert eval_job.declared(env) == {"verticals": ["appraisal", "fiscal"], "appraisal_form": "flows"}
    # The flows description reaches the model's first turn; a lists environment would not have shown it.
    assert all("capital[i]" in p for p in prompts.values())


def test_lists_and_v1_items_are_shown_what_they_were_before_and_record_no_form(builds, tmp_path):
    b = builds
    plain = b.h.Env.training(*b.snap, verticals=("appraisal", "fiscal"))
    env, meta, prompts = first_prompts(b, picked(b.items["lists"]))
    assert env.appraisal_form == "lists" and tools_json(env) == b.tools["lists"]
    assert env.schemas == plain.schemas and env.system == plain.system
    assert "appraisal_form" not in meta and not any("capital[i]" in p for p in prompts.values())
    assert eval_job.declared(env) == {"verticals": ["appraisal", "fiscal"]}

    v1 = [it for f in eval_job.dry_items(b.cfg, b.h, tmp_path)[0].values() for it in b.h.items.load(f)[1]]
    env, meta, _ = first_prompts(b, v1)
    assert env.appraisal_form == "lists" and "appraisal_form" not in meta
    assert eval_job.declared(env) == {"verticals": []}
    # A flows build's rows of no appraisal call carry nothing to read the form from: lists, as before.
    rest = [it for it in b.items["flows"] if not calls(it)][:6]
    env, meta, _ = first_prompts(b, rest)
    assert env.appraisal_form == "lists" and "appraisal_form" not in meta


def test_an_item_set_of_both_forms_is_refused_before_any_prompt(builds):
    b = builds
    flows = picked(b.items["flows"])[0]
    lists = picked(b.items["lists"])[0]
    with pytest.raises(eval_job.ConfigError, match="items mix appraisal forms"):
        eval_job.eval_env(b.h, *b.snap, [flows, dict(lists, id=lists["id"] + "-lists")])
