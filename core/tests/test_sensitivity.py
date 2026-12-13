"""Ranging: exact recomputation agrees with HiGHS and means what it says."""

from fractions import Fraction

from helpers import MODE_COUNTS, budget_instances, load_fixture, num, roundtrip
from hypothesis import given, settings
from hypothesis import strategies as st

from clara_core.lp.schema import build_result, parse_budget
from clara_core.lp.solve import solve_document, solve_problem


def _inside(rng: dict) -> Fraction:
    lo, hi = rng["lo"], rng["hi"]
    if lo is not None and hi is not None:
        return (lo + hi) / 2
    if lo is not None:
        return lo + 1
    if hi is not None:
        return hi - 1
    return Fraction(0)


@settings(max_examples=200)
@given(budget_instances(), st.data())
def test_sensitivity_ranging_properties(doc, data):
    doc = roundtrip(doc)
    out = solve_document(doc)
    sens = out["sensitivity"]
    assert sens["label"] == "exact"
    cmp = sens["comparison"]
    assert cmp["agrees"], cmp["mismatches"]
    MODE_COUNTS["ranging_compared"] += 2 * (len(sens["benefit_ranging"]) + len(sens["rhs_ranging"])) - 2 * len(
        cmp["not_compared"])
    x = out["certificate"]["exact"]["x"]

    # Within its benefit range, the reported allocation stays optimal.
    j = data.draw(st.integers(0, len(doc["programs"]) - 1))
    b = _inside(sens["benefit_ranging"][j])
    moved = dict(doc, programs=[dict(p, benefit=num(b)) if k == j else p for k, p in enumerate(doc["programs"])])
    new = solve_document(roundtrip(moved))
    benefits = [b if k == j else Fraction(p["benefit"]) for k, p in enumerate(doc["programs"])]
    assert new["objective_exact"] == sum(c * v for c, v in zip(benefits, x))

    # Within the budget's range, the optimum moves linearly at the budget's shadow price.
    rng = sens["rhs_ranging"][0]
    budget = Fraction(doc["budget"])
    target = _inside(rng)
    if target >= 0:
        new = solve_document(roundtrip(dict(doc, budget=num(target))))
        assert new["objective_exact"] == out["objective_exact"] + sens["shadow_prices"][0] * (target - budget)


def test_sensitivity_solver_reported_above_exact_limit():
    inp = parse_budget(load_fixture("budget_groups"))
    report = solve_problem(inp.lower()[0], ranging=True)
    sens = build_result(inp, report, exact_limit=0).sensitivity
    assert sens["label"] == "solver_reported" and sens["comparison"] is None
    assert all(isinstance(v, str) for v in sens["shadow_prices"])
