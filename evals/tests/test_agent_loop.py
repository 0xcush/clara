"""The tool loop: training's executors, training's renderings, max turns, outcomes."""

import json

import pytest
from clara_train import gemma4 as g4
from clara_train.render import TOOLS_HEAD, tool_call_line
from clara_train.reward import COMPONENTS

from agent.backends import Scripted
from agent.formats import Gemma4, JsonTools
from agent.run import run_condition
from agent.systems import script


FAMILIES = {"lookup", "comparison", "change", "budget", "memo", "summary", "compute", "abstention", "clarify"}


def run(items, env, turns, fmt=None, **kw):
    fmt = fmt or JsonTools(env.schemas)
    backend = turns if isinstance(turns, Scripted) else Scripted(turns)
    return run_condition("t", items, env, backend, fmt, seed=0, **kw)


def oracle(items, env, fmt=None, **kw):
    fmt = fmt or JsonTools(env.schemas)
    return run(items, env, Scripted(script("oracle", items, fmt, env)), fmt, **kw)


@pytest.fixture(scope="module")
def all_items(gov_items):
    return [it for rows in gov_items.values() for it in rows]


@pytest.fixture(scope="module")
def oracle_rows(all_items, gov_env):
    return oracle(all_items, gov_env)[1]


def test_oracle_scores_the_maximum_on_every_family(oracle_rows):
    seen = set()
    for r in oracle_rows:
        assert r["components"] == dict.fromkeys(COMPONENTS, 1.0), (r["id"], r["components"], r["detail"])
        assert r["total"] == pytest.approx(1.0) and r["accuracy"] == 1, r["id"]
        seen.add(r["family"])
    assert seen >= FAMILIES, sorted(seen)


def test_loop_executes_calls_with_training_executors(all_items, oracle_rows):
    """The results the loop appended are byte-for-byte the gold tool results the training build wrote."""
    by_id = {it["id"]: it for it in all_items}
    n = 0
    for r in oracle_rows:
        gold = [m["content"] for m in by_id[r["id"]]["messages"] if m["role"] == "tool"]
        got = [m["content"] for m in r["messages"] if m["role"] == "tool"]
        assert got == gold, r["id"]
        n += len(got)
    assert n > len(oracle_rows)


def test_gemma4_prompts_are_the_training_text(gov_items, gov_env, gov_paths):
    """E4B: at every model step the prompt is the training rendering up to that span; the oracle scores 1."""
    t = g4.Template.load(gov_paths["templates"], "gemma-4-E4B-it")
    fmt = Gemma4(gov_env.schemas, t)
    items = gov_items["dev"] + gov_items["test-template"]
    backend = Scripted(script("oracle", items, fmt, gov_env))
    _, rows = run(items, gov_env, backend, fmt)
    for it, r in zip(items, rows):
        assert r["total"] == pytest.approx(1.0) and r["accuracy"] == 1, (r["id"], r["detail"])
        text, spans = (lambda x: (x["text"], x["assistant_spans"]))(g4.render(it, gov_env.schemas, t, fmt.tools))
        assert backend.prompts[it["id"]] == [text[:a] for a, _ in spans], it["id"]


def test_stops_at_max_turns_with_no_final(gov_items, gov_env):
    it = next(i for i in gov_items["dev"] if i["family"] == "lookup")
    call = tool_call_line(it["plan"][0]["name"], it["plan"][0]["arguments"])
    _, (r,) = run([it], gov_env, lambda item, k: call, max_turns=3)
    assert r["outcome"] == "no_final" and r["n_turns"] == 3
    assert [m["role"] for m in r["messages"]].count("tool") == 3
    assert r["components"]["format"] == 0.0 and r["accuracy"] == 0


def test_default_max_turns_is_six(gov_items, gov_env):
    it = gov_items["dev"][0]
    _, (r,) = run([it], gov_env, lambda item, k: tool_call_line("resolve_metric", {"query": "gdp"}))
    assert r["outcome"] == "no_final" and r["n_turns"] == 6


def test_turn_without_call_or_answer_stops(gov_items, gov_env):
    it = gov_items["dev"][0]
    _, (r,) = run([it], gov_env, {})
    assert r["outcome"] == "no_action" and r["n_turns"] == 1 and r["completion"] == ""
    assert r["components"]["format"] == 0.0 and r["components"]["grounding"] == 0.0 and r["accuracy"] == 0


def test_invalid_call_is_fed_back_as_an_error(gov_items, gov_env):
    it = gov_items["dev"][0]
    args = {"country": "ZZZ", "series": "SP.POP.TOTL", "year": 2019}
    turns = {it["id"]: [tool_call_line("get_indicator", args), "[abstain: missing]"]}
    _, (r,) = run([it], gov_env, turns)
    tool = json.loads(next(m["content"] for m in r["messages"] if m["role"] == "tool"))
    assert tool["status"] == "error" and "ZZZ" in tool["error"]
    assert r["outcome"] == "abstain" and r["components"]["format"] == 0.0


def test_closed_book_passes_no_tools(gov_items, gov_env, gov_paths):
    items = gov_items["dev"]
    jt = JsonTools(gov_env.schemas)
    b = Scripted(script("oracle", items, jt, gov_env))
    run(items, gov_env, b, jt, closed_book=True)
    for prompts in b.prompts.values():
        assert TOOLS_HEAD not in prompts[0][0]["content"]
    t = g4.Template.load(gov_paths["templates"], "gemma-4-E4B-it")
    gm = Gemma4(gov_env.schemas, t)
    b = Scripted(script("oracle", items, gm, gov_env))
    run(items, gov_env, b, gm, closed_book=True)
    for prompts in b.prompts.values():
        assert "<|tool>" not in prompts[0] and "get_indicator" not in prompts[0]
    assert "<|tool>" in gm.prompt([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}], False)


def test_closed_book_scores_tool_dependent_items_as_such(gov_items, gov_env):
    """Replaying the gold turns without tools: every call is an error result, so a tool-dependent item loses
    format, tool and grounding credit; an item whose gold needs no tool keeps the maximum."""
    items = [it for rows in gov_items.values() for it in rows]
    _, rows = oracle(items, gov_env, closed_book=True)
    dep = [r for r in rows if r["tool_dependent"]]
    free = [r for r in rows if not r["tool_dependent"]]
    assert dep and free
    for r in dep:
        assert r["components"]["format"] == 0.0 and r["components"]["tool"] == 0.0 and r["total"] < 1.0, r["id"]
        tools = [json.loads(m["content"]) for m in r["messages"] if m["role"] == "tool"]
        assert tools and all(t["status"] == "error" for t in tools)
    for r in free:
        assert r["total"] == pytest.approx(1.0), r["id"]


def test_items_from_another_snapshot_are_refused(gov_items, gov_env):
    from agent.items import ItemError
    it = dict(gov_items["dev"][0], snapshot_root="0" * 64)
    with pytest.raises(ItemError, match="snapshot_root"):
        run([it], gov_env, {})
