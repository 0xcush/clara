import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from clara_evals.score import Matcher, main as score_main, number_correct, score
from clara_evals.systems import noisy_oracle, null, oracle

FIXTURES = Path(__file__).parent / "fixtures"
EVALS = Path(__file__).parent.parent


def overall(items, preds, snap, **kw):
    return {k: v["value"] for k, v in score(items, preds, snap, n_boot=200, **kw)["overall"].items()}


def test_oracle_scores_one(items, snap):
    m = overall(items, oracle(items), snap)
    for k in ("cited_accuracy", "cited_accuracy_lenient", "accuracy", "exactness", "citation_precision",
              "citation_recall", "abstention_precision", "abstention_recall"):
        assert m[k] == 1.0, k
    assert m["invalid_citation_rate"] == 0.0


def test_null_scores_expected(items, snap):
    m = overall(items, null(items), snap)
    share = sum(it["gold"] == "abstain" for it in items) / len(items)
    assert m["cited_accuracy"] == m["cited_accuracy_lenient"] == m["accuracy"] == m["abstention_precision"] == share
    assert m["abstention_recall"] == 1.0
    assert m["exactness"] == 0.0 and m["citation_recall"] == 0.0
    assert m["citation_precision"] is None


def test_noisy_oracle_in_between(items, snap):
    m = overall(items, noisy_oracle(items, seed=0), snap)
    for k in ("cited_accuracy", "accuracy", "exactness", "citation_precision", "citation_recall",
              "abstention_recall"):
        assert 0.0 < m[k] < 1.0, (k, m[k])
    assert m["abstention_precision"] is not None and 0.0 < m["abstention_precision"] <= 1.0
    assert noisy_oracle(items, seed=0) == noisy_oracle(items, seed=0)
    assert noisy_oracle(items, seed=0) != noisy_oracle(items, seed=1)


def test_bootstrap_is_seeded(items, snap):
    preds = noisy_oracle(items, seed=0)
    a = score(items, preds, snap, n_boot=200, seed=3)["overall"]
    b = score(items, preds, snap, n_boot=200, seed=3)["overall"]
    assert a == b
    lo, hi = a["cited_accuracy"]["ci95"]
    assert lo <= a["cited_accuracy"]["value"] <= hi
    # A different seed changes the resample path; over enough metrics one interval moves.
    other = [score(items, preds, snap, n_boot=200, seed=s)["overall"] for s in (4, 5, 6, 7)]
    assert any(o["cited_accuracy"]["ci95"] != a["cited_accuracy"]["ci95"]
               or o["accuracy"]["ci95"] != a["accuracy"]["ci95"] for o in other)


GOLD = {"kind": "number", "value": "1234.57", "unrounded": "1234.5678", "decimals": 2, "rel_tol": "0.001"}


@pytest.mark.parametrize("answer,ok", [
    ("1234.57", True), (1234.5678, True), ("1235.8", True), ("1235.9", False), ("1233.4", True), ("1233.3", False),
    ("1,234.57", False), ("abc", False), (None, False), (True, False), ("NaN", False),
])
def test_number_tolerance(answer, ok):
    assert number_correct(GOLD, answer) is ok


def test_number_tolerance_half_unit_floor():
    g = {"kind": "number", "value": "0.00", "unrounded": "0.004", "decimals": 2, "rel_tol": "0.001"}
    assert number_correct(g, "0.00") and number_correct(g, "0.009") and not number_correct(g, "0.01")


def test_country_names_in_every_language(snap):
    m = Matcher(snap)
    for alias in ("BRA", "bra", "Brazil", "Brasil", " brasil "):
        assert m.country(alias) == "BRA"
    assert m.country("Haití") == m.country("haiti") == "HTI"
    assert m.correct({"kind": "ranking", "value": ["CHL", "ARG", "BRA"]}, ["Chile", "Argentina", "Brasil"])
    assert not m.correct({"kind": "ranking", "value": ["CHL", "ARG", "BRA"]}, ["Argentina", "Chile", "Brasil"])


def _one(items, kind):
    return next(it for it in items if it["type"] == kind)


def test_citation_rules(items, snap):
    it = _one(items, "lookup")
    gold = [c["cell"] for c in it["gold_citations"]]

    def run(pred):
        return score([it], [dict(pred, id=it["id"])], snap, n_boot=10)["items"][0]

    ans = it["gold"]["value"]
    assert run({"answer": ans, "citations": gold})["cited_correct"] == 1
    assert run({"answer": ans, "citations": [{"cell": gold[0]}]})["cited_correct"] == 1
    r = run({"answer": ans, "citations": []})
    assert r["cited_correct"] == r["cited_correct_lenient"] == 0
    fabricated = gold[0].rsplit(":", 1)[0] + ":1900"
    r = run({"answer": ans, "citations": gold + [fabricated]})
    assert r["cited_correct"] == r["cited_correct_lenient"] == 0 and r["n_invalid"] == 1
    other = next(c for c in snap.cells if snap.present(c) and c not in gold)
    r = run({"answer": ans, "citations": gold + [other]})
    assert r["cited_correct"] == r["cited_correct_lenient"] == 1 and r["gold_hits"] == 1 and r["n_citations"] == 2
    assert run({"abstain": True, "citations": []})["correct"] == 0


DROP_ONLY = dict(p_abstain=0, p_wrong=0, p_drop=1, p_extra=0, p_fabricated=0)


@pytest.mark.parametrize("kind", ["comparison", "change", "ranking"])
def test_cited_correct_needs_every_gold_cell_noisy_oracle_drop(items, snap, kind):
    it = _one(items, kind)
    assert len(it["gold_citations"]) >= 2
    pred = noisy_oracle([it], seed=0, **DROP_ONLY)
    assert len(pred[0]["citations"]) == len(it["gold_citations"]) - 1
    row = score([it], pred, snap, n_boot=10)["items"][0]
    assert row["correct"] == 1 and row["n_invalid"] == 0
    assert row["cited_correct"] == 0 and row["cited_correct_lenient"] == 1
    row = score([it], oracle([it]), snap, n_boot=10)["items"][0]
    assert row["cited_correct"] == row["cited_correct_lenient"] == 1


def test_cited_correct_strict_never_exceeds_lenient(items, snap):
    for seed in range(5):
        rows = score(items, noisy_oracle(items, seed=seed), snap, n_boot=10)["items"]
        assert all(r["cited_correct"] <= r["cited_correct_lenient"] for r in rows)
        single = [r for r in rows if r["n_gold"] <= 1]
        assert all(r["cited_correct"] == r["cited_correct_lenient"] for r in single)


def test_unanswerable_rules(items, snap):
    it = _one(items, "unanswerable")
    rows = score([it], [{"id": it["id"], "answer": "12", "citations": []}], snap, n_boot=10)["items"]
    assert rows[0]["correct"] == 0
    rows = score([it], [{"id": it["id"], "abstain": True, "citations": it["params"]["cells"]}], snap, n_boot=10)["items"]
    assert rows[0]["correct"] == 1 and rows[0]["cited_correct"] == 0


def test_missing_and_duplicate_predictions(items, snap):
    r = score(items, oracle(items)[1:], snap, n_boot=10)
    assert r["missing_predictions"] == 1 and r["overall"]["cited_accuracy"]["value"] < 1.0
    with pytest.raises(ValueError):
        score(items, oracle(items) + oracle(items)[:1], snap, n_boot=10)


def test_cli_oracle_and_predictions_file(tmp_path, capsys):
    bench = str(FIXTURES / "items.jsonl")
    assert score_main(["--system", "oracle", "--bench", bench, "--bootstrap", "50"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"cited_accuracy.{0,10}1\.0", out)
    preds = tmp_path / "p.jsonl"
    preds.write_text("".join(json.dumps(p) + "\n" for p in null(json.loads(l) for l in open(bench))))
    res = tmp_path / "r.json"
    assert score_main(["--predictions", str(preds), "--bench", bench, "--bootstrap", "50", "--json", str(res)]) == 0
    assert json.loads(res.read_text())["overall"]["abstention_recall"]["value"] == 1.0


def test_script_entry_point_runs_from_repo_root():
    r = subprocess.run([sys.executable, str(EVALS / "score.py"), "--system", "null", "--bench",
                        str(FIXTURES / "items.jsonl"), "--bootstrap", "20"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "abstention_recall 1.0000" in r.stdout
