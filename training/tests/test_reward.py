import copy
import json
import re

import pytest

from clara_train.numerals import numbers
from clara_train.render import gold_completion, tool_call_line
from clara_train.reward import COMPONENTS, GRPO_WEIGHTS, WEIGHTS, Executor, grpo_total, score

FAMILIES = ("lookup", "comparison", "change", "budget", "memo", "abstention")


@pytest.fixture(scope="module")
def ex(snap, tool_schemas):
    return Executor(snap, tool_schemas)


def test_weights_sum_to_one():
    assert abs(sum(WEIGHTS.values()) - 1) < 1e-12 and set(WEIGHTS) == set(COMPONENTS)


def test_every_gold_completion_scores_the_maximum(all_items, ex):
    """Every item of every split, every subtype the fixture build holds."""
    seen = set()
    for it in all_items:
        s = score(it, gold_completion(it), ex)
        assert s["components"] == dict.fromkeys(COMPONENTS, 1.0), (it["id"], s)
        seen.add(it["subtype"])
    assert len(seen) >= 30, sorted(seen)


def _change_one_digit(it):
    """The gold completion with the last digit of its first figure (a number not in the question) changed."""
    q = next(m["content"] for m in it["messages"] if m["role"] == "user")
    answer = it["messages"][-1]["content"]
    tok = next(t for t in numbers(answer) if t not in set(numbers(q)))
    new = tok[:-1] + str((int(tok[-1]) + 1) % 10)
    # ":" excluded on the left so digits inside citation markers are never touched.
    changed = re.sub(rf"(?<![\w.:]){re.escape(tok)}(?![\w])", new, answer, count=1)
    assert changed != answer
    gold = gold_completion(it)
    return gold[:-len(answer)] + changed


@pytest.mark.parametrize("subtype", ["lookup", "change", "feasible", "memo"])
def test_one_changed_digit_loses_grounding(pick, ex, subtype):
    it = pick(subtype=subtype)
    s = score(it, _change_one_digit(it), ex)
    assert s["components"]["grounding"] < 1.0, s
    assert s["total"] < 1.0


def test_answering_an_unanswerable_item_scores_below_abstaining(pick, ex):
    it = pick(subtype="missing_cell", sources=["wb"])
    calls = [tool_call_line(c["name"], c["arguments"]) for c in it["plan"]]
    q = it["plan"][0]["arguments"]
    fabricated = "\n".join(calls + ["[answer]", f"The value for {q['year']} was 12.34 "
                                                f"[wb:wdi:{q['series']}:{q['country']}:{q['year']}]."])
    bad = score(it, fabricated, ex)
    good = score(it, gold_completion(it), ex)
    assert bad["components"]["abstention"] == -1.0
    assert bad["total"] < good["total"]
    no_number = score(it, "\n".join(calls + ["[answer]", "It was high."]), ex)
    assert bad["total"] < no_number["total"] < good["total"]


def test_wrong_abstention_reason_is_partial(pick, ex):
    it = pick(subtype="after_snapshot")
    gold = gold_completion(it)
    s = score(it, gold.replace("[abstain: after_snapshot]", "[abstain: missing]"), ex)
    assert s["components"]["abstention"] == 0.5


def test_abstaining_on_an_answerable_item_scores_zero_abstention(pick, ex):
    it = pick(subtype="lookup", sources=["wb"])
    s = score(it, gold_completion(it).replace("[answer]", "[abstain: missing]"), ex)
    assert s["components"]["abstention"] == 0.0


def test_malformed_tool_json_scores_zero_on_format(pick, ex):
    it = pick(subtype="lookup", sources=["wb"])
    gold = gold_completion(it)
    first, rest = gold.split("\n", 1)
    for broken in (first[:-1], first.replace('"tool_call"', '"tool_cal"'), "{not json"):
        s = score(it, broken + "\n" + rest, ex)
        assert s["components"]["format"] == 0.0, broken


def test_schema_violation_scores_zero_on_format(pick, ex):
    it = pick(subtype="lookup", sources=["wb"])
    args = dict(it["plan"][0]["arguments"], series="VC.IHR.PSRC.P5")
    s = score(it, tool_call_line("get_indicator", args) + "\n" + it["messages"][-1]["content"], ex)
    assert s["components"]["format"] == 0.0
    assert s["components"]["tool"] == 0.0


def test_missing_answer_tag_scores_zero_on_format(pick, ex):
    it = pick(subtype="lookup", sources=["wb"])
    s = score(it, gold_completion(it).replace("[answer]\n", ""), ex)
    assert s["components"]["format"] == 0.0


def test_reward_uses_re_executed_results_not_claims(pick, ex):
    # Skipping the tool call leaves the figure without any result to ground it.
    it = pick(subtype="lookup", sources=["wb"])
    s = score(it, it["messages"][-1]["content"], ex)
    assert s["components"]["tool"] == 0.0
    assert s["components"]["grounding"] < 1.0
    assert s["components"]["citation_precision"] == 0.0


def test_citing_an_unreturned_id_lowers_precision(pick, ex):
    it = pick(subtype="lookup", sources=["wb"])
    q = it["plan"][0]["arguments"]
    extra = f" [wb:wdi:{q['series']}:{q['country']}:{q['year'] - 1}]"
    s = score(it, gold_completion(it) + extra, ex)
    assert s["components"]["citation_precision"] == 0.5


def test_grpo_weights_sum_to_one():
    assert abs(sum(GRPO_WEIGHTS.values()) - 1) < 1e-12 and set(GRPO_WEIGHTS) == set(COMPONENTS)
    assert WEIGHTS["fetched"] == WEIGHTS["figure_recall"] == 0.0


def test_every_gold_completion_scores_one_on_grpo_total(all_items, ex):
    for it in all_items:
        s = score(it, gold_completion(it), ex)
        assert s["total"] == pytest.approx(1.0) and grpo_total(s["components"]) == pytest.approx(1.0), it["id"]


def test_budget_without_its_context_fetch_scores_zero_fetched(pick, ex):
    it = pick(subtype="feasible")
    gold = gold_completion(it)
    context = tool_call_line("get_indicator", next(c["arguments"] for c in it["plan"] if c["name"] == "get_indicator"))
    assert context in gold.split("\n")
    skipped = "\n".join(line for line in gold.split("\n") if line != context)
    good, bad = score(it, gold, ex), score(it, skipped, ex)
    assert good["components"]["fetched"] == 1.0 and bad["components"]["fetched"] == 0.0, bad
    assert grpo_total(bad["components"]) < grpo_total(good["components"])


def _drop_figure_lines(it, k):
    """The gold completion with the first k answer lines that hold a figure stated on no other line removed."""
    q = next(m["content"] for m in it["messages"] if m["role"] == "user")
    answer = it["messages"][-1]["content"]
    lines = answer.split("\n")
    q_nums = set(numbers(q))
    toks = [set(numbers(line)) - q_nums for line in lines]
    drop = [i for i, t in enumerate(toks)
            if any(not any(x in toks[j] for j in range(len(lines)) if j != i) for x in t)][:k]
    assert len(drop) == k
    gold = gold_completion(it)
    return gold[:-len(answer)] + "\n".join(line for i, line in enumerate(lines) if i not in drop)


def test_memo_dropping_two_figures_lowers_figure_recall(pick, ex):
    it = pick(subtype="memo")
    good = score(it, gold_completion(it), ex)
    bad = score(it, _drop_figure_lines(it, 2), ex)
    assert bad["components"]["fetched"] == 1.0 and bad["components"]["tool"] == 1.0
    assert bad["components"]["figure_recall"] < 1.0, bad
    assert grpo_total(bad["components"]) < grpo_total(good["components"])
