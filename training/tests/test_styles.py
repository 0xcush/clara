"""Question styles, stated defaults, [clarify], and short core citations."""

import copy
import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from clara_train import gates
from clara_train import templates as T
from clara_train.build import LANG_CYCLE, MIX, Builder, HeldOut, domain
from clara_train.cells import parse_cell
from clara_train.numerals import CORE_PREFIX, citations
from clara_train.render import gold_completion, tool_call_line
from clara_train.reward import Executor, score

YEAR = re.compile(r"(?<!\d)(19|20)\d{2}(?!\d)")


@pytest.fixture(scope="module")
def ex(snap, tool_schemas):
    return Executor(snap, tool_schemas)


def test_mix_shares_and_language_cycle():
    assert abs(sum(m[2] for m in MIX) - 1) < 1e-9
    assert sum(m[2] for m in MIX if m[3] == "short") >= 0.35
    assert Counter(LANG_CYCLE) == {"es": 7, "en": 2, "pt": 1}
    assert {m[3] for m in MIX} == {"precise", "short", "no_year", "underspecified"}


def test_train_language_mix_and_short_share(built):
    s = built[1]["summary"]["train"]
    n = s["items"]
    assert 0.62 <= s["lang"]["es"] / n <= 0.78 and 0.14 <= s["lang"]["en"] / n <= 0.26
    assert 0.05 <= s["lang"]["pt"] / n <= 0.15
    assert s["short_share"] >= 0.33


def _default_items(snap, guard, seed=7):
    """Latest-year items drawn on the test-year domain, where the fixture's latest years lie."""
    b = Builder(snap, guard, seed)
    held = HeldOut.choose(snap, seed)
    b.set_domain(domain("test-year", snap, held))
    rng = random.Random(0)
    out = {}
    for sub in ("lookup_latest", "short_latest", "summary_latest", "compare_latest", "rank_latest"):
        for _ in range(400):
            it = b.make(sub, rng, "es")
            if it is not None:
                out[sub] = it
                break
    return out


def _states_default_correctly(it) -> bool:
    ans = it["messages"][-1]["content"]
    if not any(m in ans for m in T.DEFAULT_MARK[it["lang"]]):
        return False
    years = {parse_cell(c)[2] for c in citations(ans) if not c.startswith("core:")}
    per_row = ("each row uses", "cada fila usa", "cada linha usa", "each series uses", "cada serie usa", "cada série usa")
    if any(m in ans for m in per_row):
        # Per-row defaults: every row names its own year next to its citation.
        return all(f" {y} [" in ans for y in years)
    stated = {int(m.group(0)) for m in YEAR.finditer(ans.split("\n")[1])}
    return bool(stated) and max(years) in stated


def test_vague_questions_state_their_default_or_clarify(all_items, snap, guard):
    made = _default_items(snap, guard)
    assert set(made) >= {"lookup_latest", "short_latest", "compare_latest", "rank_latest"}, set(made)
    seen = Counter()
    for it in list(all_items) + list(made.values()):
        q = next(m["content"] for m in it["messages"] if m["role"] == "user")
        if it["style"] not in ("short", "no_year") or YEAR.search(q):
            continue
        if it["expect"] != "answer":
            seen[it["expect"]] += 1
            continue
        assert _states_default_correctly(it), (it["id"], it["messages"][-1]["content"])
        seen["default"] += 1
    assert seen["default"] >= 4 and seen["clarify"] >= 5


def test_an_unstated_default_is_refused(snap, guard):
    it = copy.deepcopy(_default_items(snap, guard)["lookup_latest"])
    ans = it["messages"][-1]["content"]
    it["messages"][-1]["content"] = re.sub(r"^\[answer\]\n[^.]*\d{4}\. ", "[answer]\n", ans)
    assert it["messages"][-1]["content"] != ans
    assert "unstated_default" in {r for r, _ in gates.check(it, guard, snap.licences)}


def test_reward_marks_down_an_unstated_default(snap, guard, ex):
    it = _default_items(snap, guard)["lookup_latest"]
    gold = gold_completion(it)
    assert score(it, gold, ex)["total"] == pytest.approx(1.0)
    stripped = re.sub(r"\[answer\]\n[^.]*\d{4}\. ", "[answer]\n", gold)
    s = score(it, stripped, ex)
    assert s["components"]["abstention"] == 0.5 and s["total"] < 1.0
    clar = score(it, gold.split("[answer]")[0] + "[clarify: period]\n¿Qué año?", ex)
    assert clar["components"]["abstention"] == 0.25


def _calls(it):
    return [tool_call_line(c["name"], c["arguments"]) for c in it["plan"]]


@pytest.mark.parametrize("subtype", ["peers", "short_ambiguous", "change_period", "budget_inputs", "short_topic"])
def test_clarifying_an_underspecified_item_beats_answering_it(all_items, ex, subtype):
    it = next(x for x in all_items if x["subtype"] == subtype)
    gold = score(it, gold_completion(it), ex)
    calls = _calls(it)
    fabricated = score(it, "\n".join(calls + ["[answer]", "It was 41.7 in 2019."]), ex)
    bare = score(it, "\n".join(calls + ["[answer]", "It is doing well."]), ex)
    abstain = score(it, "\n".join(calls + ["[abstain: missing]", "No data."]), ex)
    other = next(r for r in T.CLARIFY_REASONS if r != it["clarify"])
    wrong = score(it, "\n".join(calls + [f"[clarify: {other}]", "Which one?"]), ex)
    assert gold["total"] == pytest.approx(1.0)
    assert fabricated["components"]["abstention"] == -1.0 and bare["components"]["abstention"] == 0.0
    assert abstain["components"]["abstention"] == 0.25 and wrong["components"]["abstention"] == 0.5
    assert gold["total"] > wrong["total"] > abstain["total"] > bare["total"] > fabricated["total"]


def test_clarifying_an_answerable_item_scores_low(pick, ex):
    it = pick(subtype="lookup", sources=["wb"])
    calls = _calls(it)
    s = score(it, "\n".join(calls + ["[clarify: country]", "Which country?"]), ex)
    assert s["components"]["abstention"] == 0.25 and s["total"] < 0.9


def test_a_clarify_answer_with_a_figure_is_refused(all_items, snap, guard):
    it = copy.deepcopy(next(x for x in all_items if x["subtype"] == "short_lookup" and x["sources"] == ["wb"]))
    ans = it["messages"][-1]["content"]
    it["messages"][-1]["content"] = ans.replace("[answer]", "[clarify: country]")
    it["expect"], it["clarify"] = "clarify", "country"
    assert "clarify_figure" in {r for r, _ in gates.check(it, guard, snap.licences)}


def _budget(items):
    return next(x for x in items if x["subtype"] == "feasible")


def test_gold_answers_cite_core_by_a_16_hex_prefix_that_resolves(all_items, ex):
    it = _budget(all_items)
    ans = it["messages"][-1]["content"]
    cores = [c for c in citations(ans) if c.startswith("core:")]
    assert cores and all(len(c) == 5 + CORE_PREFIX for c in cores)
    results = [json.loads(m["content"]) for m in it["messages"] if m["role"] == "tool"]
    full = next(r for r in results if r["tool"] == "solve_budget")["cite"][0]["id"]
    long_form = gold_completion(it).replace(f"[{full[:5 + CORE_PREFIX]}]", f"[{full}]")
    assert long_form != gold_completion(it)
    assert score(it, long_form, ex)["total"] == pytest.approx(1.0)


def _collide(result: dict) -> dict:
    """The solve result with a second, different certificate id sharing the first 16 hex of the main one."""
    r = copy.deepcopy(result)
    main = r["cite"][0]["id"]
    fake = main[:5 + CORE_PREFIX] + ("0" if main[-1] != "0" else "1") * (64 - CORE_PREFIX)
    r["tradeoff"][0]["cite"].append({"id": fake, "certificate_sha256": fake[5:]})
    return r


def test_an_ambiguous_core_prefix_is_refused_by_the_gate(all_items, snap, guard):
    it = copy.deepcopy(_budget(all_items))
    for m in it["messages"]:
        if m["role"] == "tool" and m["name"] == "solve_budget":
            m["content"] = json.dumps(_collide(json.loads(m["content"])), sort_keys=True)
    assert "ambiguous_citation" in {r for r, _ in gates.check(it, guard, snap.licences)}


def test_an_ambiguous_core_prefix_earns_no_citation_credit(all_items, ex):
    it = _budget(all_items)

    class Colliding(Executor):
        def run(self, name, args):
            r = super().run(name, args)
            return _collide(r) if name == "solve_budget" else r

    col = Colliding(ex.snap, ex.tool_schemas)
    s = score(it, gold_completion(it), col)
    assert s["detail"]["ambiguous_ids"] and s["components"]["citation_precision"] < 1.0
    assert s["components"]["figure_citation"] < 1.0 and s["total"] < 1.0
