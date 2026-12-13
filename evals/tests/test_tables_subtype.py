"""Operator-side subtype breakdown. Synthetic items only."""

import json

from tables.subtype import main
from tests.test_tables_compare import CORRECT, QUESTION, WRONG, meta, train_item, transcript, write_jsonl


def row(iid, condition, completion, **kw):
    """A transcript row carrying the question, as the harness writes it."""
    return {**transcript(iid, condition, completion, **kw), "messages": [
        {"role": "system", "content": "system"}, {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": completion}]}


def run(tmp, argv_extra=()):
    out, js = tmp / "S.md", tmp / "S.json"
    items = tmp / "items.jsonl"
    rc = main(["--run", "E4B", str(tmp), str(items), *argv_extra, "--out", str(out), "--json", str(js)])
    return rc, out.read_text(encoding="utf-8"), json.loads(js.read_text(encoding="utf-8"))


def build(tmp_path):
    items = [
        train_item("a", CORRECT, subtype="feasible"),
        train_item("b", CORRECT, subtype="feasible"),
        train_item("c", CORRECT, subtype="infeasible"),
        train_item("d", CORRECT),
        train_item("e", CORRECT, subtype=None, family="other"),
    ]
    write_jsonl(tmp_path / "items.jsonl", items)
    write_jsonl(tmp_path / "transcript-adapter.jsonl", [
        meta("adapter", "x" * 64),
        row("a", "adapter", CORRECT),
        row("b", "adapter", WRONG),
        row("c", "adapter", CORRECT),
        row("d", "adapter", WRONG),
        row("e", "adapter", CORRECT, family="other"),
        row("ghost", "adapter", CORRECT),
    ])
    write_jsonl(tmp_path / "transcript-base.jsonl", [
        meta("base", "x" * 64),
        row("a", "base", WRONG),
        row("c", "base", WRONG),
    ])


def cells(report, condition):
    block = next(b for b in report["tables"] if b["condition"] == condition)
    return block, {(r["family"], r["subtype"]): r for r in block["rows"]}


def test_subtypes_abstain_unmatched_null_and_conditions(tmp_path):
    build(tmp_path)
    rc, text, report = run(tmp_path)
    assert rc == 0
    block, rows = cells(report, "adapter")
    assert block["unmatched"] == 1 and block["unmatched_ids"] == ["ghost"]
    feasible = rows[("budget", "feasible")]
    assert feasible["n"] == 2 and feasible["strict"] == 1 and feasible["strict_mean"] == 0.5
    assert feasible["outcomes"]["abstain"] == 1 and feasible["outcomes"]["answer"] == 1
    assert feasible["answered_wrong"] == 1
    infeasible = rows[("budget", "infeasible")]
    assert infeasible["n"] == 1 and infeasible["outcomes"]["abstain"] == 1
    assert infeasible["core"] == 1 and infeasible["answered_wrong"] == 0
    assert rows[("budget", "-")]["n"] == 1
    assert rows[("other", "-")]["n"] == 1
    assert block["total"]["n"] == 5
    base, brows = cells(report, "base")
    assert base["unmatched"] == 0 and brows[("budget", "feasible")]["n"] == 1
    assert brows[("budget", "infeasible")]["answered_wrong"] == 1
    assert "## E4B / adapter" in text and "## E4B / base" in text
    assert "unmatched rows: 1" in text and "mismatched rows: 0" in text
    assert block["mismatched"] == 0 and block["mismatched_ids"] == []
    for line in text.splitlines():
        if line.startswith("| Family"):
            assert line.count("|") - 1 <= 6  # two label columns plus at most 4 numeric ones


def test_filters(tmp_path):
    build(tmp_path)
    rc, _, report = run(tmp_path, ["--condition", "base", "--family", "budget"])
    assert rc == 0
    assert [b["condition"] for b in report["tables"]] == ["base"]
    assert {r["family"] for r in report["tables"][0]["rows"]} == {"budget"}


def test_changed_question_is_mismatched_not_scored(tmp_path):
    write_jsonl(tmp_path / "items.jsonl", [
        train_item("a", CORRECT), train_item("b", CORRECT, question="another question?")])
    write_jsonl(tmp_path / "transcript-adapter.jsonl", [
        meta("adapter", "x" * 64), row("a", "adapter", CORRECT), row("b", "adapter", CORRECT)])
    rc, text, report = run(tmp_path)
    assert rc == 0
    block, rows = cells(report, "adapter")
    assert block["mismatched"] == 1 and block["mismatched_ids"] == ["b"]
    assert block["total"]["n"] == 1 and sum(r["n"] for r in rows.values()) == 1
    assert "mismatched rows: 1" in text


def test_bad_outcome_is_an_error(tmp_path):
    write_jsonl(tmp_path / "items.jsonl", [train_item("a", CORRECT)])
    write_jsonl(tmp_path / "transcript-x.jsonl", [
        meta("x", "x" * 64), row("a", "x", CORRECT, outcome="bogus")])
    out, js = tmp_path / "S.md", tmp_path / "S.json"
    assert main(["--run", "R", str(tmp_path), str(tmp_path / "items.jsonl"),
                 "--out", str(out), "--json", str(js)]) == 1
