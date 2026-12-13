"""VIPR 1.1 export from exact B&B, independent check, tampering, and heuristic HiGHS labels."""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import pytest
from helpers import load_fixture, require_viprchk

from clara_core import canonical
from clara_core.lp.schema import parse_budget
from clara_core.lp.solve import solve_document
from clara_core.milp import exact_bb, vipr, vipr_check
from clara_core.milp.exact_bb import Settings
from clara_core.milp.schema import HEURISTIC_LABEL, PROVEN_LABEL, export_vipr_text

F = Fraction
OFF = Settings(enabled=False)


def _knapsack_vipr():
    inp = parse_budget(load_fixture("milp_bb_knapsack"))
    p, _ = inp.lower()
    start = F(-14)
    tree = exact_bb.search(p, inp.integer, start, exact_bb.DEFAULT_NODE_CAP)
    assert exact_bb.verify_tree(p, inp.integer, tree, start, exact_bb.DEFAULT_NODE_CAP)["passed"]
    text = vipr.export_vipr(p, inp.integer, [pr.id for pr in inp.programs], tree,
                            incumbent=[F(0), F(1), F(1), F(0)])
    return text


def test_vipr_knapsack_export_checks():
    text = _knapsack_vipr()
    ours = vipr_check.check(text)
    assert ours["passed"], ours
    both = vipr_check.check_both(text)
    assert both["passed"], both
    assert both["vipr_check"] == "passed"
    assert "clara_core.milp.vipr_check" in both["checker"]
    if vipr_check.viprchk_path() is not None:
        assert "viprchk@" in both["checker"]
        assert both["upstream"]["passed"] is True


def test_vipr_solve_document_records_check():
    out = solve_document(load_fixture("milp_bb_knapsack"))
    assert out["status"] == "proven_optimal" and out["proof"] == "exact_bb"
    assert out["vipr_check"] == "passed"
    assert out["vipr_sha256"] == vipr.sha256_bytes(
        export_vipr_text(parse_budget(load_fixture("milp_bb_knapsack")), out))
    assert out["vipr_checker"] == "clara_core.milp.vipr_check"
    # Upstream agreement is required when viprchk is built, but is not sealed into the result.
    text = export_vipr_text(parse_budget(load_fixture("milp_bb_knapsack")), out)
    both = vipr_check.check_both(text)
    assert both["passed"], both
    if vipr_check.viprchk_path() is not None:
        assert both["upstream"]["passed"] is True


def test_vipr_infeasible_exports_rtp_infeas():
    doc = {"schema_version": "clara.core.lp.budget/1", "budget": "10",
           "programs": [{"id": "a", "kind": "integer", "benefit": "1", "cost": "2", "hi": "5"}],
           "groups": [{"id": "g", "programs": ["a"], "cap": "3", "floor": "3"}]}
    out = solve_document(doc)
    assert out["status"] == "infeasible_certified" and out["proof"] == "exact_bb"
    assert out["vipr_check"] == "passed"
    text = export_vipr_text(parse_budget(doc), out)
    assert "RTP infeas" in text
    assert vipr_check.check_both(text)["passed"]


def _tamper(text: str, pattern: str, repl: str) -> str:
    out, n = re.subn(pattern, repl, text, count=1)
    assert n == 1, pattern
    return out


TAMPERS = [
    ("reason keyword", r"N2 G -14 OBJ \{ lin 4 1 -12 7 -1 9 -7 11 -7 \} -1",
     "N2 G -14 OBJ { sol } -1"),
    ("lin multiplier", r"\{ lin 4 1 -12 ", "{ lin 4 1 -11 "),
    ("branching bound", r"N0U G 1 1 1 1 \{ asm \}", "N0U G 2 1 1 1 { asm }"),
    ("claimed bound", r"RTP range -14 -14", "RTP range -13 -14"),
    ("solution value", r"incumbent 2 1 1 2 1", "incumbent 2 1 2 2 1"),
]


@pytest.mark.parametrize("label, pattern, repl", TAMPERS, ids=[t[0] for t in TAMPERS])
def test_vipr_tamper_fails_with_distinct_reason(label, pattern, repl):
    text = _knapsack_vipr()
    bad = _tamper(text, pattern, repl)
    result = vipr_check.check(bad)
    assert not result["passed"], label
    assert result["reason"], label
    # Each tamper class must produce a distinguishable failure string.
    reasons = {vipr_check.check(_tamper(text, p, r))["reason"] for _, p, r in TAMPERS}
    assert len(reasons) == len(TAMPERS)


def test_vipr_agreement_exports_and_tampers():
    """viprchk is a required second judge: it accepts our exports and rejects every tamper."""
    require_viprchk()
    infeasible = {"schema_version": "clara.core.lp.budget/1", "budget": "10",
                  "programs": [{"id": "a", "kind": "integer", "benefit": "1", "cost": "2", "hi": "5"}],
                  "groups": [{"id": "g", "programs": ["a"], "cap": "3", "floor": "3"}]}
    texts = [_knapsack_vipr()]
    for doc in (load_fixture("milp_bb_knapsack"), infeasible):
        texts.append(export_vipr_text(parse_budget(doc), solve_document(doc)))
    for text in texts:
        both = vipr_check.check_both(text)
        assert both["passed"] and both["upstream"]["passed"] is True, both
        assert both["checker"].endswith("viprchk@99eec197a49b2bd9ad33c1f4c7afabe93caa6511"), both["checker"]
    for label, pattern, repl in TAMPERS:
        both = vipr_check.check_both(_tamper(texts[0], pattern, repl))
        assert both["ours"]["passed"] is False and both["upstream"]["passed"] is False, (label, both)


def test_highs_time_limit_or_gap_is_heuristic():
    doc = load_fixture("milp_gap")
    timed = solve_document(doc, time_limit=1e-9, bb=OFF)
    assert timed["solver_claims"]["label"] == HEURISTIC_LABEL
    assert "mip.time_limit" in timed["solver_claims"]["heuristic_knobs"]
    gapped = solve_document(doc, mip_rel_gap=0.5, bb=OFF)
    assert gapped["solver_claims"]["label"] == HEURISTIC_LABEL
    assert "mip.mip_rel_gap" in gapped["solver_claims"]["heuristic_knobs"]
    # Proven by our own exact B&B: the knob stays listed, and the label says the HiGHS claim was not used.
    proven = solve_document(load_fixture("milp_bb_knapsack"), time_limit=60.0)
    assert proven["status"] == "proven_optimal" and proven["proof"] == "exact_bb"
    assert proven["solver_claims"]["label"] == "solver claim unused; result proven by exact_bb"
    assert proven["solver_claims"]["label"] == PROVEN_LABEL["exact_bb"]
    assert proven["solver_claims"]["heuristic_knobs"] == ["mip.time_limit"]
    assert proven["vipr_check"] == "passed"
    gapped = solve_document(load_fixture("milp_bb_knapsack"), mip_rel_gap=0.5)
    assert gapped["proof"] == "exact_bb" and gapped["solver_claims"]["label"] == PROVEN_LABEL["exact_bb"]
    assert gapped["solver_claims"]["heuristic_knobs"] == ["mip.mip_rel_gap"]
    # Without a knob there is nothing to disclaim.
    plain = solve_document(load_fixture("milp_bb_knapsack"))
    assert plain["proof"] == "exact_bb" and plain["solver_claims"]["label"] == "unverified"


def test_vipr_cli_writes_file(tmp_path):
    src = Path(__file__).parent / "fixtures" / "milp_bb_knapsack.json"
    out_vipr = tmp_path / "out.vipr"
    import subprocess
    import sys
    proc = subprocess.run(
        [sys.executable, "-m", "clara_core.lp", "solve", "--vipr", str(out_vipr), str(src)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_vipr.is_file()
    assert vipr_check.check_both(out_vipr.read_text())["passed"]


@pytest.mark.parametrize("ci, rc, word", [("true", 1, "failed"), ("", 0, "skipped")])
def test_vipr_ci_requires_viprchk(tmp_path, ci, rc, word):
    """Without viprchk an agreement test fails under CI=true and skips, with the reason, elsewhere."""
    import os
    import subprocess
    import sys
    env = dict(os.environ, VIPRCHK=str(tmp_path / "missing"), CI=ci)
    node = "tests/test_vipr_upstream.py::test_vipr_upstream_examples_list_is_complete"
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", node],
                          cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True)
    assert proc.returncode == rc, proc.stdout
    assert f"1 {word}" in proc.stdout and "viprchk not found" in proc.stdout
