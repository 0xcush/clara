"""Core-figure scores beside strict accuracy, and the transcript rescorer. Synthetic items only."""

import json

import pytest

from agent.rescore import main as rescore_main
from agent.scoring import accuracy, core_accuracy, figure_recall, gold_figures, score

CORE = "core:0123456789abcdef"
WB = "wb:wdi:GC.XPN.TOTL.GD.ZS:ECU:2020"
QUESTION = "Which allocation maximises the total benefit score, and what is the fiscal context?"

CONTEXT = f"Central government expense in Ecuador was 21.50% of GDP [{WB}]."
OBJECTIVE = (
    f"The allocation that maximises the total benefit score reaches 87.50 points [{CORE}]. "
    "The solution is optimal and its certificate verifies."
)
ALLOC = f"- clinics: 3 units, 10.00 USD million [{CORE}]"
SHADOW = f"- total budget of 40 USD million: shadow price 1.25 benefit points per USD million [{CORE}]"


def _gold(*lines: str) -> str:
    return "[answer]\n" + "\n".join(lines)


GOLD = _gold(CONTEXT, OBJECTIVE, ALLOC, SHADOW)
MISSING_CONTEXT = _gold(OBJECTIVE, ALLOC, SHADOW)
MISSING_CORE = _gold(
    CONTEXT, OBJECTIVE, ALLOC,
    f"- total budget of 40 USD million: shadow price 9.99 benefit points per USD million [{CORE}]",
)


def train_item(iid, gold, expect="answer", question=QUESTION, **kw):
    item = {
        "id": iid, "source": "train", "split": "dev", "family": "budget", "style": "precise", "lang": "en",
        "expect": expect, "answerable": expect == "answer",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": question},
            {"role": "assistant", "content": gold},
        ],
    }
    item.update(kw)
    return item


class _NoCalls:
    def begin_trajectory(self):
        # reward.score calls this before run. This double never executes a call.
        return None

    def run(self, name, args):
        raise AssertionError(name)


def test_missing_only_the_context_figure_keeps_core_accuracy():
    it = train_item("budget", GOLD)
    assert gold_figures(it) == ["21.50", "87.50", "3", "10.00", "40", "1.25"]
    assert accuracy(it, MISSING_CONTEXT) == 0
    assert core_accuracy(it, MISSING_CONTEXT) == 1
    assert figure_recall(it, MISSING_CONTEXT) == pytest.approx(5 / 6)
    # Same rounding rule as accuracy: 87.5 states the gold figure 87.50.
    assert core_accuracy(it, MISSING_CONTEXT.replace("87.50", "87.5", 1)) == 1
    abstained = "[abstain: missing]\nThe cell is not in the snapshot."
    assert figure_recall(it, abstained) == 0.0
    assert core_accuracy(it, abstained) == 0
    s = score(it, MISSING_CONTEXT, _NoCalls())
    assert s["accuracy"] == 0 and s["core_accuracy"] == 1
    assert s["figure_recall"] == pytest.approx(5 / 6)
    keys = list(s)
    i = keys.index("accuracy")
    assert keys[i:i + 3] == ["accuracy", "figure_recall", "core_accuracy"]


def test_missing_a_core_figure_scores_core_zero():
    it = train_item("budget", GOLD)
    assert accuracy(it, MISSING_CORE) == 0
    assert core_accuracy(it, MISSING_CORE) == 0
    assert figure_recall(it, MISSING_CORE) == pytest.approx(5 / 6)


def test_one_line_gold_splits_context_and_core_sentences():
    # One line: the [wb:] sentence and the [core:] sentence must not collapse into a mixed citation.
    one = (
        f"[answer] Central government expense was 21.50% of GDP [{WB}]. "
        f"The allocation reaches 87.50 points [{CORE}]."
    )
    it = train_item("one-line", one)
    ans = f"[answer]\nThe allocation reaches 87.50 points [{CORE}]."
    assert accuracy(it, ans) == 0
    assert core_accuracy(it, ans) == 1
    assert figure_recall(it, ans) == pytest.approx(0.5)


def test_a_line_citing_core_and_wb_is_context():
    mixed = _gold(
        f"Expense was 21.50% of GDP [{WB}] and the score is 87.50 [{CORE}].",
        f"Shadow price 1.25 [{CORE}].",
    )
    it = train_item("mixed", mixed)
    ans = f"[answer]\nShadow price 1.25 [{CORE}]."
    assert accuracy(it, ans) == 0
    assert core_accuracy(it, ans) == 1
    assert figure_recall(it, ans) == pytest.approx(1 / 3)


def test_vdem_and_uncited_lines_are_context():
    vdem = "vdem:v16:v2x_polyarchy:ECU:2020"
    gold = _gold(f"The index was 0.81 [{vdem}].", f"About 4.00 is uncited.", f"The allocation reaches 87.50 [{CORE}].")
    it = train_item("vdem", gold)
    ans = f"[answer]\nThe allocation reaches 87.50 [{CORE}]."
    assert accuracy(it, ans) == 0
    assert core_accuracy(it, ans) == 1
    assert figure_recall(it, ans) == pytest.approx(1 / 3)


def test_no_gold_figures_recalls_one():
    it = train_item("empty", "[answer]\nThe certificate verifies.", question="Does the certificate verify?")
    ans = "[answer]\nThe certificate verifies."
    assert gold_figures(it) == []
    assert figure_recall(it, ans) == 1.0
    assert core_accuracy(it, ans) == accuracy(it, ans) == 1


def test_abstention_tracks_strict_accuracy():
    gold = f"[abstain: missing]\nNo value [{WB}]. The allocation would have been 10.00 [{CORE}]."
    it = train_item("abs", gold, expect="abstain", abstain_reason="missing", family="abstention")
    assert accuracy(it, gold) == 1
    assert figure_recall(it, gold) == 1.0
    assert core_accuracy(it, gold) == 1
    wrong = "[answer]\n10.00"
    assert accuracy(it, wrong) == figure_recall(it, wrong) == core_accuracy(it, wrong) == 0


def test_bench_number_tracks_strict_accuracy():
    it = {
        "id": "bn", "source": "bench", "expect": "answer", "answerable": True,
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "What was the value?"}],
        "gold": {"kind": "number", "unrounded": "12.34", "decimals": 1, "rel_tol": "0.001"},
    }
    good, bad = "[answer]\n12.3", "[answer]\n99"
    assert accuracy(it, good) == 1
    assert figure_recall(it, good) == 1.0 and core_accuracy(it, good) == 1
    assert figure_recall(it, bad) == 0.0 and core_accuracy(it, bad) == 0


def _row(iid, condition, split, family, raw, node, prior="[answer]\n0"):
    return {
        "kind": "transcript", "id": iid, "condition": condition, "split": split, "family": family,
        "turns": [{"raw": prior}, {"raw": raw}], "accuracy": node,
    }


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_rescore_scores_completion_and_ignores_the_turn_token(tmp_path, capsys):
    # The node scored the completion. Raw is that string plus `<turn|>`, which stops the abstain tag matching.
    completion = "[abstain: after_snapshot]"
    raw = completion + "<turn|>"
    abstain = train_item("abs", completion, expect="abstain", abstain_reason="after_snapshot",
                         family="abstention")
    # A second row whose raw, even with the token removed, is not the completion the node scored.
    budget = train_item("full", GOLD, split="test", family="budget")
    for it in (abstain, budget):
        del it["source"]
    _write_jsonl(tmp_path / "items.jsonl", [abstain, budget])
    abstain_row = {
        "kind": "transcript", "id": "abs", "condition": "e4b", "split": "dev", "family": "abstention",
        "turns": [{"raw": raw}], "completion": completion, "accuracy": 1,
    }
    assert raw.endswith("<turn|>") and "<turn|>" not in abstain_row["completion"]
    budget_row = {
        "kind": "transcript", "id": "full", "condition": "e4b", "split": "test", "family": "budget",
        "turns": [{"raw": "[answer]\n0<turn|>"}], "completion": GOLD, "accuracy": 1,
    }
    _write_jsonl(tmp_path / "transcript-e4b.jsonl", [abstain_row, budget_row])
    out = tmp_path / "rescore.json"
    assert rescore_main(["--items", str(tmp_path / "items.jsonl"), "--transcripts", str(tmp_path),
                         "--json", str(out)]) == 0
    assert "accuracy_disagreements 0" in capsys.readouterr().out
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["disagreements"] == []
    rows = {r["id"]: r for r in summary["conditions"][0]["rows"]}
    assert rows["abs"]["accuracy"] == 1 and rows["full"]["accuracy"] == 1


def test_rescore_two_conditions_reports_a_disagreement(tmp_path, capsys):
    # Items carry no `source`: the rescorer stamps training files the way the build writes them.
    budget = train_item("b-context", GOLD, split="dev", family="budget")
    memo = train_item("m-full", GOLD, split="test", family="memo")
    missed = train_item("b-core", GOLD, split="dev", family="budget")
    disagreed = train_item("m-disagree", GOLD, split="test", family="memo")
    for it in (budget, memo, missed, disagreed):
        del it["source"]
    _write_jsonl(tmp_path / "items-a.jsonl", [budget, memo])
    _write_jsonl(tmp_path / "items-b.jsonl", [missed, disagreed])
    # 21.50 sits only in the tool-call line, so scoring the raw text whole would mark the context figure present.
    raw_context = '{"tool_call": {"name": "get_indicator", "arguments": {"value": 21.50}}}\n' + MISSING_CONTEXT
    _write_jsonl(tmp_path / "transcript-e4b.jsonl", [
        {"kind": "meta", "condition": "e4b"},
        _row("b-context", "e4b", "dev", "budget", raw_context, 0),
        _row("m-full", "e4b", "test", "memo", GOLD, 1),
    ])
    _write_jsonl(tmp_path / "transcript-12b.jsonl", [
        _row("b-core", "12b", "dev", "budget", MISSING_CORE, 0),
        _row("m-disagree", "12b", "test", "memo", GOLD, 0),
    ])
    _write_jsonl(tmp_path / "notes.jsonl", [
        _row("not-an-item", "leak", "dev", "budget", GOLD, 1),
    ])
    out = tmp_path / "rescore.json"
    argv = ["--items", str(tmp_path / "items-a.jsonl"), str(tmp_path / "items-b.jsonl"),
            "--transcripts", str(tmp_path), "--json", str(out)]
    assert rescore_main(argv) == 0
    text = capsys.readouterr().out
    assert rescore_main(argv) == 0
    assert capsys.readouterr().out == text
    assert "leak" not in text and "not-an-item" not in text
    assert "accuracy_disagreements 1" in text
    assert "12b m-disagree" in text
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["n_boot"] == 2000 and summary["seed"] == 0
    by = {c["condition"]: c for c in summary["conditions"]}
    assert set(by) == {"12b", "e4b"}
    e4b, b12 = by["e4b"], by["12b"]
    assert e4b["n"] == 2 and b12["n"] == 2
    assert e4b["accuracy"]["mean"] == pytest.approx(0.5)
    assert e4b["core_accuracy"]["mean"] == pytest.approx(1.0)
    assert e4b["core_accuracy"]["ci95"] == pytest.approx([1.0, 1.0])
    assert e4b["figure_recall"]["mean"] == pytest.approx((5 / 6 + 1) / 2)
    assert e4b["by_split"]["dev"]["core_accuracy"] == pytest.approx(1.0)
    assert e4b["by_split"]["dev"]["accuracy"] == pytest.approx(0.0)
    assert e4b["by_family"]["memo"]["accuracy"] == pytest.approx(1.0)
    assert b12["by_split"]["test"]["accuracy"] == pytest.approx(1.0)
    assert b12["by_family"]["budget"]["core_accuracy"] == pytest.approx(0.0)
    rows = {r["id"]: r for c in summary["conditions"] for r in c["rows"]}
    assert rows["b-context"]["accuracy"] == 0 and rows["b-context"]["core_accuracy"] == 1
    assert rows["b-context"]["figure_recall"] == pytest.approx(5 / 6)
    assert rows["m-disagree"]["accuracy"] == 1 and rows["m-disagree"]["node_accuracy"] == 0
    assert summary["disagreements"] == [
        {"condition": "12b", "id": "m-disagree", "node": 0, "recomputed": 1}]
    for c in summary["conditions"]:
        for m in ("accuracy", "core_accuracy", "figure_recall"):
            lo, hi = c[m]["ci95"]
            assert lo <= c[m]["mean"] <= hi
