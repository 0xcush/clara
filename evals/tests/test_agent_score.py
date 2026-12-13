"""Scoring through the loop: grounding, abstention, clarification, task accuracy, bench items."""

import re

import pytest
from clara_train.numerals import numbers
from clara_train.render import tool_call_line

from agent.backends import Scripted
from agent.formats import JsonTools
from agent.run import run_condition
from agent.systems import oracle_turns, script


def run(items, env, turns, **kw):
    backend = turns if isinstance(turns, Scripted) else Scripted(turns)
    return run_condition("t", items, env, backend, JsonTools(env.schemas), seed=0, **kw)[1]


def pick(gov_items, **match):
    for rows in gov_items.values():
        for it in rows:
            if all(it.get(k) == v for k, v in match.items()):
                return it
    raise LookupError(match)


def gold(it, env):
    return oracle_turns(it, JsonTools(env.schemas))


def one_digit_changed(it, env):
    turns = gold(it, env)
    q = next(m["content"] for m in it["messages"] if m["role"] == "user")
    answer = turns[-1]
    tok = next(t for t in numbers(answer) if t not in set(numbers(q)))
    new = tok[:-1] + str((int(tok[-1]) + 1) % 10)
    changed = re.sub(rf"(?<![\w.:]){re.escape(tok)}(?![\w])", new, answer, count=1)
    assert changed != answer
    return turns[:-1] + [changed]


@pytest.mark.parametrize("family", ["lookup", "comparison", "change", "budget", "memo", "compute", "summary"])
def test_one_changed_digit_loses_grounding(gov_items, gov_env, family):
    it = pick(gov_items, family=family, expect="answer")
    (good,) = run([it], gov_env, {it["id"]: gold(it, gov_env)})
    (bad,) = run([it], gov_env, {it["id"]: one_digit_changed(it, gov_env)})
    assert good["total"] == pytest.approx(1.0)
    assert bad["components"]["grounding"] < 1.0 and bad["total"] < good["total"], bad["detail"]


def test_answering_an_unanswerable_item_scores_below_abstaining(gov_items, gov_env):
    it = pick(gov_items, subtype="missing_cell", sources=["wb"])
    a = it["plan"][0]["arguments"]
    calls = [tool_call_line(c["name"], c["arguments"]) for c in it["plan"]]
    fabricated = calls + [f"[answer]\nThe value was 12.34 [wb:wdi:{a['series']}:{a['country']}:{a['year']}]."]
    (bad,) = run([it], gov_env, {it["id"]: fabricated})
    (good,) = run([it], gov_env, {it["id"]: gold(it, gov_env)})
    assert bad["components"]["abstention"] == -1.0 and bad["accuracy"] == 0
    assert good["accuracy"] == 1 and bad["total"] < good["total"]


def test_clarifying_an_underspecified_item_scores_above_answering(gov_items, gov_env):
    it = pick(gov_items, expect="clarify")
    turns = gold(it, gov_env)
    answered = turns[:-1] + ["[answer]\nIt was 42.5 in the latest year with data."]
    (clar,) = run([it], gov_env, {it["id"]: turns})
    (ans,) = run([it], gov_env, {it["id"]: answered})
    assert clar["outcome"] == "clarify" and clar["accuracy"] == 1
    assert ans["accuracy"] == 0 and clar["total"] > ans["total"]
    (bare,) = run([it], gov_env, {it["id"]: turns[:-1] + ["[answer]\nIt depends."]})
    assert clar["total"] > bare["total"]


def test_accuracy_uses_the_gold_rounding(gov_items, gov_env):
    it = pick(gov_items, family="lookup", expect="answer", sources=["wb"])
    turns = gold(it, gov_env)
    q = next(m["content"] for m in it["messages"] if m["role"] == "user")
    tok = next(t for t in numbers(turns[-1]) if t not in set(numbers(q)))
    assert "." in tok
    finer = turns[:-1] + [turns[-1].replace(tok, tok + "4", 1)]
    coarser = turns[:-1] + [turns[-1].replace(tok, tok.split(".")[0], 1)]
    (f,) = run([it], gov_env, {it["id"]: finer})
    (c,) = run([it], gov_env, {it["id"]: coarser})
    assert f["accuracy"] == 1 and c["accuracy"] == 0


def test_bench_oracle_scores_the_maximum(bench_items, bench_env):
    rows = run(bench_items, bench_env, Scripted(script("oracle", bench_items, None, bench_env)))
    kinds = set()
    for r in rows:
        assert r["components"]["tool"] is None
        assert r["total"] == pytest.approx(1.0) and r["accuracy"] == 1, (r["id"], r["components"], r["detail"])
        kinds.add(r["family"])
    assert kinds == {"lookup", "comparison", "change", "ranking", "unanswerable"}


def test_bench_wrong_country_and_order_lose_accuracy(bench_items, bench_env):
    turns = script("oracle", bench_items, None, bench_env)
    for kind in ("comparison", "ranking"):
        it = next(i for i in bench_items if i["family"] == kind)
        head, *rows = turns[it["id"]][1].split("\n- ")
        flipped = turns[it["id"]][:1] + ["\n- ".join([head] + rows[::-1])]
        (r,) = run([it], bench_env, {it["id"]: flipped})
        assert r["accuracy"] == 0, kind
    it = next(i for i in bench_items if i["family"] == "unanswerable")
    (r,) = run([it], bench_env, {it["id"]: ["[answer]\nAbout 5000."]})
    assert r["accuracy"] == 0 and r["components"]["abstention"] == -1.0
