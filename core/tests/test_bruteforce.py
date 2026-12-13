"""Cross-check against vertex enumeration in exact arithmetic for n <= 4."""

from fractions import Fraction
from itertools import combinations

import pytest
from helpers import budget_instances, load_fixture, roundtrip
from hypothesis import given, settings

from clara_core.lp.certify import Problem, solve_exact
from clara_core.lp.schema import parse_budget
from clara_core.lp.solve import solve_document


def brute_force_min(p: Problem) -> Fraction | None:
    """min c^T x over the vertices of a bounded polytope, or None if it is empty."""
    planes = [(list(row), b) for row, b in zip(p.rows, p.b)]
    for j in range(p.n):
        e = [Fraction(int(k == j)) for k in range(p.n)]
        planes += [(e, p.lower[j]), (e, p.upper[j])]
    best = None
    for subset in combinations(planes, p.n):
        x = solve_exact([a for a, _ in subset], [b for _, b in subset])
        if x is None:
            continue
        feasible = all(sum(a * v for a, v in zip(row, x)) <= b for row, b in zip(p.rows, p.b)) and all(
            p.lower[j] <= x[j] <= p.upper[j] for j in range(p.n)
        )
        if feasible:
            val = sum(c * v for c, v in zip(p.c, x))
            best = val if best is None or val < best else best
    return best


@settings(max_examples=100)
@given(budget_instances(max_n=4, max_groups=2))
def test_bruteforce_matches(doc):
    doc = roundtrip(doc)
    problem, _ = parse_budget(doc).lower()
    out = solve_document(doc)
    assert out["certificate"]["verified"]
    assert out["objective_exact"] == -brute_force_min(problem)


@pytest.mark.parametrize("name", ["budget_small", "budget_bounds", "degenerate", "infeasible"])
def test_bruteforce_fixtures(name):
    doc = load_fixture(name)
    problem, _ = parse_budget(doc).lower()
    best = brute_force_min(problem)
    out = solve_document(doc)
    if best is None:
        assert out["status"] == "infeasible"
    else:
        assert out["objective_exact"] == -best
