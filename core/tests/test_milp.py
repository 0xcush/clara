"""MILP: hand-worked fixtures, the incumbent and bound checks, tampering, and properties."""

from dataclasses import replace
from fractions import Fraction
from itertools import product

import pytest
from helpers import MODE_COUNTS, load_fixture, milp_instances, roundtrip, with_sweep
from hypothesis import given, settings

from clara_core import canonical
from clara_core.cli import verify_documents
from clara_core.lp.certify import residuals
from clara_core.lp.schema import parse_budget
from clara_core.lp.solve import solve_document
from clara_core.milp import exact_bb
from clara_core.milp.certify import certify_milp
from clara_core.milp.solve import solve_milp_report

F = Fraction
MILP_FIXTURES = ["milp_gap", "milp_zero_gap", "milp_infeasible", "milp_bb_knapsack", "milp_bb_group",
                 "milp_int_infeasible"]
OFF = exact_bb.Settings(enabled=False)


def _no_optimality_claim(out: dict) -> None:
    """The word appears only in the statuses proven_optimal and incumbent_not_optimal, and proven_optimal
    has a certified gap of exactly 0: by the relaxation, or by a completed exact branch-and-bound."""
    text = canonical.dumps(out).lower()
    assert text.count(b"optimal") == (text.count(b'"status":"proven_optimal"')
                                      + text.count(b'"status":"incumbent_not_optimal"'))
    records = [out] + (out["tradeoff"]["points"] if out["tradeoff"] else [])
    for r in records:
        if r["status"] == "proven_optimal":
            assert r["certified_gap"] == 0 and r["proof"] in ("relaxation", "exact_bb")
            if r["proof"] == "relaxation":
                assert r["relaxation_bound"] == r.get("incumbent_value", r.get("value"))
        else:
            assert r["certified_gap"] is None or r["certified_gap"] > 0


def test_milp_gap_hand_values():
    out = solve_document(load_fixture("milp_gap"), bb=OFF)
    assert out["status"] == "measured_gap" and out["proof"] is None
    assert out["relaxation_bound"] == F(29, 2) and out["relaxation_bound_source"] == "exact_relaxation"
    assert out["incumbent_value"] == 11 and out["x_exact"] == [0, 1, 1]
    assert out["certified_gap"] == F(7, 2)
    assert out["solver_claims"]["label"] == "unverified"
    _no_optimality_claim(out)
    # The exact B&B closes the 7/2 gap: 11 is the optimum.
    out = solve_document(load_fixture("milp_gap"))
    assert out["status"] == "proven_optimal" and out["proof"] == "exact_bb" and out["certified_gap"] == 0
    assert out["incumbent_value"] == 11 and out["relaxation_bound"] == F(29, 2)
    _no_optimality_claim(out)


def test_milp_zero_gap_hand_values():
    out = solve_document(load_fixture("milp_zero_gap"))
    assert out["status"] == "proven_optimal" and out["proof"] == "relaxation"
    assert out["certificate"]["exact_bb"]["status"] == "not_run"
    assert out["incumbent_value"] == F(21, 2) and out["relaxation_bound"] == F(21, 2)
    assert out["x_exact"] == [3, 0, F(3, 2)]
    assert out["certificate"]["incumbent"]["continuous_source"] == "fixed_lp_exact"
    assert out["certified_gap"] == 0
    assert out["sensitivity"]["label"] == "fixed_integer_lp" and out["sensitivity"]["exact"]
    # With a = 3 and c = 0 fixed, d is the marginal use of budget: benefit 1 per unit.
    assert out["sensitivity"]["shadow_prices"] == [1]
    _no_optimality_claim(out)


def test_milp_infeasible_has_farkas_certificate():
    out = solve_document(load_fixture("milp_infeasible"))
    assert out["status"] == "infeasible_certified" and out["proof"] == "relaxation" and out["certificate"]["verified"]
    assert out["certificate"]["relaxation"]["farkas"]["margin"] == 3
    assert out["incumbent_value"] is None
    _no_optimality_claim(out)


def test_milp_integer_infeasibility_needs_exact_bb():
    """2a = 3, a integer in [0, 5]: the relaxation (a = 3/2) witnesses nothing; B&B on a <= 1 | a >= 2 does."""
    doc = {"schema_version": "clara.core.lp.budget/1", "budget": "10",
           "programs": [{"id": "a", "kind": "integer", "benefit": "1", "cost": "2", "hi": "5"}],
           "groups": [{"id": "g", "programs": ["a"], "cap": "3", "floor": "3"}]}
    out = solve_document(doc, bb=OFF)
    assert out["solver_termination"] == "infeasible"
    assert out["status"] == "infeasible_unverified" and not out["certificate"]["verified"]
    _no_optimality_claim(out)
    out = solve_document(doc)
    assert out["status"] == "infeasible_certified" and out["proof"] == "exact_bb"
    assert out["certificate"]["exact_bb"]["nodes"] == 3
    _no_optimality_claim(out)


def _gap_case():
    inp = parse_budget(load_fixture("milp_gap"))
    problem, _ = inp.lower()
    return inp, problem, solve_milp_report(inp)


def test_milp_snap_is_reported():
    inp, problem, rep = _gap_case()
    x = (rep.incumbent[0] + 1e-12, rep.incumbent[1] - 1e-12, rep.incumbent[2])
    cert, _ = certify_milp(problem, inp.integer, "incumbent", x, rep.relaxation, rep.fixed, bb=OFF)
    assert cert["status"] == "measured_gap"
    assert [(s["column"], s["value"]) for s in cert["incumbent"]["snaps"]] == [(0, 0), (1, 1)]


@pytest.mark.parametrize("x, reason", [
    ((0.0, 1.0, 1.0 - 1e-6), "not within 1e-9"),
    ((1.0, 1.0, 0.0), "violates"),
    ((0.0, 1.0), "expected 3 values"),
])
def test_milp_tampered_incumbent_fails(x, reason):
    inp, problem, rep = _gap_case()
    cert, _ = certify_milp(problem, inp.integer, "incumbent", x, rep.relaxation, rep.fixed)
    assert cert["status"] == "unverified" and not cert["verified"]
    assert reason in cert["reason"]


def test_milp_tampered_bound_fails():
    inp, problem, rep = _gap_case()
    duals = tuple(v * 0.5 for v in rep.relaxation.row_duals)
    cert, _ = certify_milp(problem, inp.integer, "incumbent", rep.incumbent,
                           replace(rep.relaxation, row_duals=duals), rep.fixed)
    assert cert["status"] == "unverified" and cert["reason"].startswith("relaxation certificate failed")

    doc = load_fixture("milp_gap")
    out = solve_document(doc, bb=OFF)
    for field, value in [("relaxation_bound", "11"), ("certified_gap", "0"), ("status", "proven_optimal"),
                         ("proof", "exact_bb")]:
        bad = roundtrip(dict(out, **{field: value}))
        assert not verify_documents(doc, bad)["verified"]
    bad = roundtrip(out)
    bad["relaxation_report"]["x"][1] = "0.5"
    assert not verify_documents(doc, bad)["verified"]


@pytest.mark.parametrize("name", MILP_FIXTURES)
def test_milp_verify_roundtrip(name):
    doc = load_fixture(name)
    out = roundtrip(solve_document(doc))
    summary = verify_documents(doc, out)
    assert summary["verified"] and summary["status"] == out["status"]


def test_milp_sweep():
    doc = with_sweep(load_fixture("milp_gap"), [0, 4, 5, 8, 9, 13])
    out = solve_document(doc)
    pts = out["tradeoff"]["points"]
    # 0/1 values by hand: best subset within each budget.
    assert [(p["budget"], p["value"]) for p in pts] == [(0, 0), (4, 6), (5, 10), (8, 11), (9, 16), (13, 21)]
    assert out["tradeoff"]["breakpoints"]["label"] is None
    assert verify_documents(doc, roundtrip(out))["verified"]
    _no_optimality_claim(out)
    for p in pts:
        assert p["status"] == "proven_optimal"
        assert p["certified_gap"] == 0
        assert (p["proof"] == "exact_bb") == (p["bb_tree"] is not None)


def _brute_force_max(inp) -> Fraction | None:
    """Pure-integer instances only: enumerate the integer box."""
    problem, _ = inp.lower()
    ranges = [range(int(p.lo), int(p.hi) + 1) for p in inp.programs]
    best = None
    zeros_m, zeros_n = [F(0)] * problem.m, [F(0)] * problem.n
    for x in product(*ranges):
        xs = [F(v) for v in x]
        if residuals(problem, xs, zeros_m, zeros_n)["primal_violation"] == 0:
            val = sum(p.benefit * v for p, v in zip(inp.programs, xs))
            best = val if best is None or val > best else best
    return best


@settings(max_examples=150)
@given(milp_instances())
def test_milp_properties(doc):
    doc = roundtrip(doc)
    inp = parse_budget(doc)
    problem, _ = inp.lower()
    out = solve_document(doc)
    MODE_COUNTS[f"milp={out['status']}/{out['proof']}"] += 1
    assert out["status"] in ("proven_optimal", "measured_gap"), out["certificate"]["reason"]
    inc = out["certificate"]["incumbent"]
    assert inc["passed"] and inc["primal_violation"] == 0
    x = out["x_exact"]
    assert all(v.denominator == 1 for v, k in zip(x, inp.integer) if k)
    assert residuals(problem, x, [F(0)] * problem.m, [F(0)] * problem.n)["primal_violation"] == 0
    assert out["certified_gap"] >= 0
    assert out["relaxation_bound"] >= out["incumbent_value"]
    if out["proof"] == "exact_bb":
        assert out["certified_gap"] == 0 and out["certificate"]["exact_bb"]["best_x"] is None
    else:
        assert out["relaxation_bound"] - out["incumbent_value"] == out["certified_gap"]
    assert (out["status"] == "proven_optimal") == (out["certified_gap"] == 0)
    _no_optimality_claim(out)
    assert verify_documents(doc, roundtrip(out))["verified"]
    if all(inp.integer):
        assert out["incumbent_value"] == _brute_force_max(inp)
