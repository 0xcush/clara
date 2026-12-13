"""The policy vertical: `simulate_policy`, the synthetic household items, and a build that asks for them."""

import ast
import json
import random
from pathlib import Path

import pytest

from clara_core.microsim import verify_microsim
from clara_train import gemma4 as g4
from clara_train import policy_items as PO
from clara_train import tools as tl
from clara_train.build import SPLITS, build, mix_for, parse_verticals
from clara_train.leak import template_fragments
from clara_train.numerals import check_answer
from clara_train.render import gold_completion
from clara_train.reward import COMPONENTS, Executor, score
from clara_train.tools import VERTICALS, ToolError, schemas, validate

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST, VDEM_MANIFEST = FIXTURES / "manifest.json", FIXTURES / "vdem" / "manifest.json"
SEED, N_TRAIN, N_DEV, N_HELD = 7, 270, 30, 100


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


def _question(it):
    return next(m["content"] for m in it["messages"] if m["role"] == "user")


@pytest.fixture(scope="module")
def built_p(tmp_path_factory, guard):
    out = tmp_path_factory.mktemp("build-policy")
    res = build(MANIFEST, out, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, n_held=N_HELD, guard=guard,
                vdem_manifest=VDEM_MANIFEST, verticals=("policy",))
    return out, res


@pytest.fixture(scope="module")
def splits_p(built_p):
    out, _ = built_p
    return {name: [json.loads(line) for line in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
            for name in SPLITS}


@pytest.fixture(scope="module")
def pitems(splits_p):
    rows = [it for name in SPLITS for it in splits_p[name] if it["family"] == "policy"]
    assert rows
    return rows


@pytest.fixture(scope="module")
def ex_p(snap):
    return Executor(snap, schemas(snap.countries, snap.series, ("policy",)))


def test_the_tool_is_declared_only_when_asked(snap):
    base = schemas(snap.countries, snap.series)
    assert "simulate_policy" not in {t["name"] for t in base}
    # The appraisal and fiscal pair stays the list schemas(VERTICALS) already promised.
    full = schemas(snap.countries, snap.series, VERTICALS)
    assert [t["name"] for t in full][len(base):] == ["appraise_projects", "fiscal_scenarios"]
    asked = schemas(snap.countries, snap.series, ("policy",))
    assert [t["name"] for t in asked][len(base):] == ["simulate_policy"]
    both = schemas(snap.countries, snap.series, ("fiscal", "policy"))
    assert [t["name"] for t in both][len(base):] == ["fiscal_scenarios", "simulate_policy"]
    assert parse_verticals("policy") == ("policy",)
    assert parse_verticals("policy, appraisal") == ("appraisal", "policy")
    assert parse_verticals("fiscal, appraisal") == ("appraisal", "fiscal") and parse_verticals("") == ()
    with pytest.raises(ValueError):
        schemas(snap.countries, snap.series, ("macro",))
    sch = asked
    doc = PO.document(4, "falling", "0", "0.1", "0.19", "2", "6", "5")
    validate(sch, "simulate_policy", {"document": doc})
    assert doc["population_unit"] == "household"
    bad = {k: v for k, v in doc.items() if k != "poverty_line"}
    with pytest.raises(ToolError):
        validate(sch, "simulate_policy", {"document": bad})
    text = g4.tool_list(sch, "scope", "schema")
    assert any(d["function"]["name"] == "simulate_policy" for d in text)
    rendered = __import__("clara_train.render", fromlist=["tools_text"]).tools_text(sch)
    assert "schema_version: clara.core.microsim/0" in rendered


def test_an_unverified_result_returns_no_figures(monkeypatch):
    doc = PO.document(4, "falling", "0", "0.1", "0.19", "2", "6", "5")
    assert tl.simulate_policy(None, doc)["verified"]
    monkeypatch.setattr(tl, "verify_microsim", lambda d, r: {"verified": False, "reason": "mismatch: difference",
                                                             "input_sha256": "x"})
    r = tl.simulate_policy(None, doc)
    assert r["status"] == "unverified" and not r["verified"]
    assert "deciles" not in r and "gini_change" not in r and "cite" not in r


def test_household_documents_clean_on_seeded_draws():
    """One household per decile only when the analysis unit is the household, which is what these items are."""
    rng = random.Random(SEED)
    n, clean = 200, 0
    for _ in range(n):
        draw = PO._draw(rng, True)
        doc = PO.document(draw["step"], draw["share_key"], draw["tax"], draw["base_vat"], draw["reform_vat"],
                          draw["base_amt"], draw["reform_amt"], draw["line"])
        assert doc["population_unit"] == "household"
        if PO._clean(tl.simulate_policy(None, doc)):
            clean += 1
    assert clean >= int(0.9 * n)


def test_hand_written_sentences_are_not_bench_fragments():
    frags = template_fragments()
    for text in PO.literal_texts():
        hits = [f for f in frags if f in text]
        assert not hits, (text, hits)


def test_mix_keeps_one_and_the_default_is_unchanged():
    from clara_train.build import MIX
    assert mix_for(()) is MIX
    got = mix_for(("policy",))
    assert sum(m[2] for m in got) == 1
    assert {m[1] for m in got if m[0] == "policy"} == set(PO.SUBTYPES)


def test_policy_items_are_in_the_train_domain_and_every_held_out_split(splits_p):
    """Dev keeps the 30 smallest parameter hashes of the train domain. `population_unit` is part of
    that hash, and at this fixture size a family of about a dozen items is not guaranteed a seat there."""
    for name, rows in splits_p.items():
        if name == "dev":
            continue
        fam = [it for it in rows if it["family"] == "policy"]
        assert fam, name
    domain = [it for name in ("train", "dev") for it in splits_p[name] if it["family"] == "policy"]
    assert {it["subtype"] for it in domain} == set(PO.SUBTYPES)
    subs = {it["subtype"] for name in SPLITS for it in splits_p[name] if it["family"] == "policy"}
    assert subs == set(PO.SUBTYPES)


def test_clarify_and_abstain_carry_the_right_expect(pitems):
    kinds = {(it["subtype"], it["expect"], it["abstain_reason"], it["clarify"]) for it in pitems}
    assert ("policy_clarify", "clarify", None, "poverty_line") in kinds
    assert ("policy_normative", "abstain", "normative", None) in kinds
    for it in pitems:
        names = [c["name"] for c in _calls(it)]
        if it["expect"] == "clarify":
            assert names == [] and it["messages"][-1]["content"].startswith("[clarify: poverty_line]")
            assert "poverty_line" in it["messages"][0]["content"]
        elif it["expect"] == "abstain":
            assert names == ["simulate_policy"]
            assert it["messages"][-1]["content"].startswith("[abstain: normative]")
        else:
            assert names == ["simulate_policy"]
            assert it["messages"][-1]["content"].startswith("[answer]")
        doc = it["params"].get("document")
        if doc is not None:
            assert doc["population_unit"] == "household"
            q = _question(it).lower()
            assert "synthetic" in q or "sintética" in q
            assert ("distribution figures are per household" in q or "cifras de distribución son por hogar" in q
                    or "cifras de distribuição são por domicílio" in q)


def test_gold_replays_and_scores_one(snap, guard, pitems):
    ex = Executor(snap, schemas(snap.countries, snap.series, ("policy",)))
    seen = set()
    for it in pitems:
        calls, results = _calls(it), _results(it)
        for call, msg in zip(calls, results):
            again = ex.run(call["name"], call["arguments"])
            assert json.dumps(again, sort_keys=True) == json.dumps(json.loads(msg["content"]), sort_keys=True), it["id"]
            if call["name"] == "simulate_policy":
                doc = call["arguments"]["document"]
                raw = tl.core_microsim(doc)
                assert verify_microsim(doc, raw)["verified"], it["id"]
                assert tl.summarise_policy(doc, raw) == again and again["verified"]
                assert again["cite"] == [{"id": f"core:{raw['output_sha256']}", "output_sha256": raw["output_sha256"]}]
                seen.add(call["name"])
        s = score(it, gold_completion(it), ex)
        assert s["components"] == dict.fromkeys(COMPONENTS, 1.0), (it["id"], s)
        assert s["total"] == 1.0, (it["id"], s)
        answer, q = it["messages"][-1]["content"], _question(it)
        a = check_answer(answer, q, [json.loads(m["content"]) for m in results])
        assert not (a["ungrounded"] or a["uncited"] or a["unknown_ids"] or a["ambiguous_ids"]), (it["id"], a)
        texts = [m["content"] for m in it["messages"] if m["role"] in ("user", "assistant") and m["content"]]
        assert not any(guard.template_hits(t) for t in texts), it["id"]
        if calls:
            assert any(c.startswith("core:") for c in __import__("clara_train.numerals", fromlist=["citations"]).citations(answer))
    assert seen == {"simulate_policy"}


def test_without_the_flag_the_build_is_byte_identical(built):
    _, res = built
    assert res["files"] == _before()
    assert "verticals" not in res and "mix" not in res
