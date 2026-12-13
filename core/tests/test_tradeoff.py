"""Budget sweep and exact breakpoints of V(B)."""

from fractions import Fraction

from helpers import MODE_COUNTS, budget_instances, load_fixture, num, roundtrip, with_sweep
from hypothesis import given, settings
from hypothesis import strategies as st

from clara_core.lp.solve import solve_document

F = Fraction


def test_tradeoff_hand_breakpoints():
    """Values worked in the fixture comment."""
    tr = solve_document(load_fixture("lp_ranging"))["tradeoff"]
    bp = tr["breakpoints"]
    assert bp["label"] == "exact_parametric" and bp["verified"] and bp["complete"]
    assert bp["breakpoints"] == [3, 13, 33]
    assert [(s["from"], s["to"], s["marginal_value"], s["value_from"], s["value_to"]) for s in bp["segments"]] == [
        (0, 3, 4, 0, 12), (3, 13, 3, 12, 42), (13, 33, 1, 42, 62), (33, 40, 0, 62, 62)]
    assert [(p["budget"], p["value"]) for p in tr["points"]] == [
        (0, 0), (5, 18), (10, 33), (20, 49), (30, 59), (40, 62)]
    # At B = 0 the budget dual is not unique (V is a kink there); elsewhere it is the segment's slope.
    assert [p["marginal_value"] for p in tr["points"][1:]] == [3, 3, 1, 1, 0]
    assert all(p["certificate"]["verified"] for p in tr["points"])


def test_tradeoff_infeasible_points_and_feasible_from():
    doc = dict(load_fixture("budget_groups"), schema_version="clara.core.lp.budget/1")
    doc = with_sweep(doc, [0, 4, 8, 20, 30, 60])
    tr = solve_document(doc)["tradeoff"]
    # The infra floor needs spend 8: below it the LP is infeasible (Farkas-certified), from it feasible.
    assert tr["breakpoints"]["feasible_from"] == 8
    for p in tr["points"]:
        assert p["certificate"]["verified"]
        assert p["status"] == ("infeasible" if p["budget"] < 8 else "optimal")


def _piecewise(segments, b):
    for s in segments:
        if s["from"] <= b <= s["to"]:
            return s["value_from"] + s["marginal_value"] * (b - s["from"])
    return None


@settings(max_examples=100)
@given(budget_instances(max_n=5, max_groups=2), st.lists(st.integers(0, 400), min_size=2, max_size=5, unique=True))
def test_tradeoff_properties(doc, budgets):
    doc = roundtrip(with_sweep(doc, [F(b, 2) for b in budgets]))
    out = solve_document(doc)
    tr = out["tradeoff"]
    points = [p for p in tr["points"] if p["status"] == "optimal"]
    assert all(p["certificate"]["verified"] for p in tr["points"])
    values = [p["value"] for p in points]
    assert values == sorted(values), "V(B) must be non-decreasing in B"

    bp = tr["breakpoints"]
    MODE_COUNTS[f"breakpoints={bp['label']}"] += 1
    MODE_COUNTS["segments"] += len(bp["segments"])
    if bp["label"] is None:
        return
    assert bp["complete"] and bp["verified"], bp["reason"]
    segs = bp["segments"]
    for a, b in zip(segs, segs[1:]):
        assert a["to"] == b["from"] and a["value_to"] == b["value_from"]
        assert a["marginal_value"] > b["marginal_value"], "concave: slopes strictly decrease after merging"
    for p in tr["points"]:
        expected = _piecewise(segs, p["budget"])
        if p["status"] == "optimal":
            assert expected == p["value"]
        else:
            assert expected is None and (bp["feasible_from"] is None or p["budget"] < bp["feasible_from"])
    # On each segment's interior the budget-row dual is unique and equals the slope.
    for s in segs:
        if s["from"] == s["to"]:
            continue
        mid = (s["from"] + s["to"]) / 2
        single = {k: v for k, v in doc.items() if k != "budget_sweep"}
        at = solve_document(roundtrip(dict(single, budget=num(mid))))
        cert = at["certificate"]
        assert cert["verified"] and cert["mode"] == "exact"
        assert -cert["exact"]["row_duals"][0] == s["marginal_value"]
        assert -cert["exact"]["primal_objective"] == _piecewise(segs, mid)
