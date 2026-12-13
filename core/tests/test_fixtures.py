"""Hand-worked instances; the arithmetic is in each fixture's comment."""

from fractions import Fraction

import pytest
from helpers import load_fixture

from clara_core.lp.certify import residuals
from clara_core.lp.schema import parse_budget
from clara_core.lp.solve import solve_document

HAND = {
    "budget_small": ("49", ["5", "1.4", "3"]),
    "budget_groups": ("63", ["8.5", "0", "5", "0", "2"]),
    "budget_bounds": ("29/3", ["2", "8/3", "2"]),
    "degenerate": ("30", ["10", "0"]),
    "lp_ranging": ("49", ["5", "1.4", "3"]),
}


@pytest.mark.parametrize("name", sorted(HAND))
def test_hand_optimum(name):
    objective, x = HAND[name]
    out = solve_document(load_fixture(name))
    cert = out["certificate"]
    assert out["status"] == "optimal"
    assert cert["verified"] and cert["mode"] == "exact"
    assert out["objective_exact"] == Fraction(objective)
    assert cert["exact"]["x"] == [Fraction(v) for v in x]
    assert cert["exact"]["duality_gap"] == 0


def test_infeasible_has_exact_farkas_certificate():
    out = solve_document(load_fixture("infeasible"))
    cert = out["certificate"]
    assert out["status"] == "infeasible"
    assert out["x"] is None and out["objective_exact"] is None
    assert cert["mode"] == "exact" and cert["verified"]
    assert cert["farkas"]["margin"] > 0


def test_degenerate_has_several_optimal_duals():
    """The three hand dual vectors in the fixture comment all certify the same optimum."""
    problem, labels = parse_budget(load_fixture("degenerate")).lower()
    assert labels == ("budget", "cap:g")
    x = [Fraction(10), Fraction(0)]
    # Shadow prices (p, q, s) in max form -> min-form row duals y = (-p, -q), reduced costs r = c - A^T y.
    for p, q, s in [(3, 0, 0), (2, 1, 0), (2, 0, 1)]:
        y = [Fraction(-p), Fraction(-q)]
        r = [Fraction(-3) + p + q, Fraction(-2) + p]
        assert r[0] == -s
        res = residuals(problem, x, y, r)
        assert res["primal_violation"] == 0
        assert res["dual_violation"] == 0
        assert res["stationarity_residual"] == 0
        assert res["complementarity"] == 0
        assert res["duality_gap"] == 0
        assert res["primal_objective"] == -30


def test_lp_ranging_hand_sensitivity():
    """Values worked in the fixture comment; HiGHS's ranging agrees on every compared entry."""
    sens = solve_document(load_fixture("lp_ranging"))["sensitivity"]
    assert sens["label"] == "exact"
    assert sens["shadow_prices"] == [1]
    assert sens["reduced_costs"] == [4, 0, 3]
    assert sens["benefit_ranging"] == [{"lo": 2, "hi": None}, {"lo": 0, "hi": 15}, {"lo": 1, "hi": None}]
    assert sens["rhs_ranging"] == [{"lo": 13, "hi": 33}]
    assert sens["comparison"]["agrees"] and sens["comparison"]["max_deviation"] == 0
    assert sens["comparison"]["not_compared"] == []


def test_floor_rows_are_in_floor_units():
    """budget_groups, by hand: the marginal budget unit goes to edu1 (ratio 2), so the budget price is 2. One more
    unit of health cap buys health1 (ratio 5) with a budget unit worth 2: 3. One more unit of required infra spend
    moves a budget unit from edu1 (2) to infra1 (0.5): -1.5 per unit of floor."""
    out = solve_document(load_fixture("budget_groups"))
    sens = out["sensitivity"]
    rows = dict(zip(out["rows"], sens["shadow_prices"]))
    assert rows == {"budget": 2, "cap:health": 3, "floor:infra": Fraction(-3, 2)}
    rng = dict(zip(out["rows"], sens["rhs_ranging"]))
    assert rng["floor:infra"]["lo"] <= 8 <= rng["floor:infra"]["hi"]
