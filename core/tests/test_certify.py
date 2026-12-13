from dataclasses import replace
from fractions import Fraction

from helpers import load_fixture

from clara_core.lp.certify import Problem, Solution, certify, solve_exact
from clara_core.lp.schema import parse_budget
from clara_core.lp.solve import solve_problem


def _solved(name):
    problem, _ = parse_budget(load_fixture(name)).lower()
    return problem, solve_problem(problem).solution


def test_solve_exact_and_singular():
    F = Fraction
    assert solve_exact([[F(2), F(1)], [F(1), F(3)]], [F(3), F(5)]) == [F(4, 5), F(7, 5)]
    assert solve_exact([[F(1), F(2)], [F(2), F(4)]], [F(1), F(2)]) is None


def test_wrong_basis_fails_exact_without_fallback():
    problem, sol = _solved("budget_small")
    # b is the basic column; claiming it sits at its lower bound gives a vertex that misses the budget row.
    cb = list(sol.col_basis)
    j = cb.index("basic")
    cb[j] = "lower"
    rb = ["basic"] * problem.m
    cert = certify(problem, replace(sol, col_basis=tuple(cb), row_basis=tuple(rb)))
    assert cert["mode"] == "exact"
    assert cert["tolerance"]["passed"]
    assert not cert["exact"]["passed"] and not cert["verified"]
    assert cert["reason"].startswith("exact check failed")


def test_singular_basis_reported():
    p = Problem(
        c=(Fraction(-1), Fraction(-1)),
        a_ub=((Fraction(1), Fraction(1)), (Fraction(2), Fraction(2))),
        b_ub=(Fraction(1), Fraction(2)),
        a_eq=(),
        b_eq=(),
        lower=(Fraction(0), Fraction(0)),
        upper=(None, None),
    )
    sol = Solution(status="optimal", x=(1.0, 0.0), row_duals=(-1.0, 0.0), reduced_costs=(0.0, 0.0),
                   col_basis=("basic", "basic"), row_basis=("upper", "upper"))
    cert = certify(p, sol)
    assert cert["exact"]["reason"] == "basis matrix is singular"
    assert not cert["verified"]


def test_missing_basis_is_not_a_silent_fallback():
    problem, sol = _solved("budget_groups")
    cert = certify(problem, replace(sol, col_basis=None))
    assert cert["mode"] == "exact" and not cert["verified"]
    assert cert["exact"]["reason"] == "no basis reported"


def test_tolerance_mode_above_exact_limit():
    problem, sol = _solved("budget_groups")
    cert = certify(problem, sol, exact_limit=0)
    assert cert["mode"] == "tolerance" and cert["verified"] and cert["exact"] is None


def test_unverified_cases():
    problem, sol = _solved("infeasible")
    assert certify(problem, replace(sol, farkas_ray=None))["mode"] == "unverified"
    assert certify(problem, Solution(status="error"))["verified"] is False


def test_bad_farkas_ray_fails():
    problem, sol = _solved("infeasible")
    cert = certify(problem, replace(sol, farkas_ray=tuple(-v for v in sol.farkas_ray)))
    assert cert["mode"] == "exact" and not cert["verified"]


def test_nonfinite_report_is_unverified():
    problem, sol = _solved("budget_small")
    cert = certify(problem, replace(sol, x=(float("nan"),) + tuple(sol.x[1:])))
    assert cert["mode"] == "unverified" and not cert["verified"]


def test_large_instance_defaults_to_tolerance():
    n = 250
    doc = {
        "schema_version": "clara.core.lp.budget/0",
        "budget": "1000",
        "programs": [{"id": f"p{j}", "benefit": str(1 + (j * 37) % 23), "cost": str(1 + (j * 11) % 7), "hi": "3"}
                     for j in range(n)],
    }
    problem, _ = parse_budget(doc).lower()
    cert = certify(problem, solve_problem(problem).solution)
    assert cert["mode"] == "tolerance" and cert["verified"]
