"""Composite trajectories: chains of three to six calls, cited, and absent unless --verticals is on."""

import ast
import json
import random
from fractions import Fraction
from pathlib import Path

import pytest

from clara_train import compose_items as CO
from clara_train import gates
from clara_train.build import (
    SPLITS, Builder, HeldOut, build, domain, mix_for, question_tables,
)
from clara_train.leak import template_fragments
from clara_train.render import gold_completion, render_item
from clara_train.reward import COMPONENTS, Executor, score
from clara_train import templates as T
from clara_train.tools import VERTICALS, schemas

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST, VDEM_MANIFEST = FIXTURES / "manifest.json", FIXTURES / "vdem" / "manifest.json"
SEED, N_TRAIN, N_DEV, N_HELD = 7, 270, 30, 100
_ES = "¿áéíóúñÁÉÍÓÚÑ"


def _before() -> dict:
    """The pin in test_verticals.BEFORE, read from that file so the two tests cannot drift."""
    src = Path(__file__).with_name("test_verticals.py").read_text(encoding="utf-8")
    start = src.index("BEFORE = ") + len("BEFORE = ")
    end = src.index("\n}\n", start) + 2
    return ast.literal_eval(src[start:end])


def _calls(it):
    return [c for m in it["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []]


def _results(it):
    return [m for m in it["messages"] if m["role"] == "tool"]


def _user(it):
    return next(m["content"] for m in it["messages"] if m["role"] == "user")


@pytest.fixture(scope="module")
def built_c(tmp_path_factory, guard):
    out = tmp_path_factory.mktemp("build-composite")
    res = build(MANIFEST, out, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, n_held=N_HELD, guard=guard,
                vdem_manifest=VDEM_MANIFEST, verticals=VERTICALS)
    return out, res


@pytest.fixture(scope="module")
def splits_c(built_c):
    out, _ = built_c
    return {name: [json.loads(line) for line in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
            for name in SPLITS}


@pytest.fixture(scope="module")
def citems(splits_c):
    return [it for name in SPLITS for it in splits_c[name] if it["family"] == "composite"]


def test_mix_is_unchanged_without_verticals_and_keeps_the_floors():
    from clara_train.build import ABSTAIN_REASON, CLARIFY, MIX
    assert mix_for(()) is MIX
    both = mix_for(VERTICALS)
    assert sum(m[2] for m in both) == 1
    assert sum(m[2] for m in both if m[3] == "short") >= Fraction(35, 100)
    assert sum(m[2] for m in both if m[1] in ABSTAIN_REASON or m[1] in CLARIFY) >= Fraction(25, 100)
    assert {m[1] for m in both if m[0] == "composite"} == set(CO.SUBTYPES)
    fiscal = {m[1] for m in mix_for(("fiscal",)) if m[0] == "composite"}
    appraisal = {m[1] for m in mix_for(("appraisal",)) if m[0] == "composite"}
    assert "appraisal_at_country_rate" not in fiscal and "fiscal_from_data" in fiscal
    assert "fiscal_from_data" not in appraisal and "appraisal_at_country_rate" in appraisal
    assert {"compare_then_compute", "missing_step"} <= fiscal and {"compare_then_compute", "missing_step"} <= appraisal
    assert question_tables(()) == T.phrasing_tables(())


def test_hand_written_sentences_are_not_bench_fragments():
    frags = template_fragments()
    for text in CO.literal_texts():
        hits = [f for f in frags if f in text]
        assert not hits, (text, hits)


def test_without_verticals_the_fixture_build_is_byte_identical(built):
    _, res = built
    assert res["files"] == _before()
    assert "verticals" not in res and "mix" not in res


def test_every_split_has_composite_chains(splits_c, citems):
    assert citems
    for name, rows in splits_c.items():
        got = [it for it in rows if it["family"] == "composite"]
        assert got, name
        for it in got:
            assert 3 <= len(_calls(it)) <= 6, (it["id"], [c["name"] for c in _calls(it)])
    assert {it["subtype"] for it in citems} == set(CO.SUBTYPES)


def test_gold_trajectories_replay_and_score_one(snap, guard, citems):
    ex = Executor(snap, schemas(snap.countries, snap.series, VERTICALS))
    shapes = set()
    for it in citems:
        calls, results = _calls(it), _results(it)
        assert len(calls) == len(results), it["id"]
        for call, msg in zip(calls, results):
            again = ex.run(call["name"], call["arguments"])
            assert json.dumps(again, sort_keys=True) == json.dumps(json.loads(msg["content"]), sort_keys=True), it["id"]
        s = score(it, gold_completion(it), ex)
        assert s["components"] == dict.fromkeys(COMPONENTS, 1.0), (it["id"], s)
        assert s["total"] == 1.0, (it["id"], s)
        assert not gates.item_cells(it) & guard.cells, it["id"]
        texts = [m["content"] for m in it["messages"] if m["role"] in ("user", "assistant") and m["content"]]
        assert not any(guard.template_hits(t) for t in texts), it["id"]
        names = [c["name"] for c in calls]
        if it["subtype"] == "fiscal_from_data":
            assert names[-1] == "fiscal_scenarios" and "compute" in names
        elif it["subtype"] == "appraisal_at_country_rate":
            assert names[-1] == "appraise_projects" and names.count("get_indicator") >= 3
        elif it["subtype"] == "compare_then_compute":
            assert names == ["get_indicator", "get_indicator", "compute"]
        else:
            assert it["expect"] == "abstain" and it["abstain_reason"] == "missing"
            assert it["messages"][-1]["content"].startswith("[abstain: missing]")
            assert any(json.loads(m["content"]).get("status") == "missing" for m in results)
            assert names.count("get_indicator") == 4 and names[-1] == "compute"
        shapes.add(it["subtype"])
    assert shapes == set(CO.SUBTYPES)


def test_spanish_rows_render(citems, snap):
    es = [it for it in citems if it["lang"] == "es"]
    assert es
    sch = schemas(snap.countries, snap.series, VERTICALS)
    for it in es:
        rendered = render_item(it, sch)
        assert next(m["content"] for m in rendered["messages"] if m["role"] == "user") == _user(it)
        assert rendered["messages"][-1]["content"] == it["messages"][-1]["content"]
    assert any(ch in _user(it) + it["messages"][-1]["content"] for it in es for ch in _ES)


def test_a_portuguese_compare_passes_the_gates(snap, guard):
    b = Builder(snap, guard, SEED, VERTICALS)
    held = HeldOut.choose(snap, SEED, tables=question_tables(VERTICALS))
    b.set_domain(domain("train", snap, held))
    rng = random.Random(0)
    it = None
    for _ in range(80):
        it = b.make("compare_then_compute", rng, "pt")
        if it is not None:
            break
    assert it is not None and it["lang"] == "pt"
    assert "folga" in _user(it) or "fronteira" in _user(it)
    sch = schemas(snap.countries, snap.series, VERTICALS)
    rendered = render_item(it, sch)
    assert rendered["messages"][-1]["content"] == it["messages"][-1]["content"]
