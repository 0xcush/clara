"""Sensitivity record of an LP result, in the budget model's own terms.

Checker-side: no solver import. HiGHS's ranging arrives as reported floats and is
only compared against, never trusted, when the exact recomputation can run.

Signs are those a reader of the budget model expects (maximisation):

- ``shadow_prices[i]``: optimal benefit gained per unit of row ``i``'s limit:
  budget and caps per unit of spend allowed, floors per unit of spend required
  (so usually ``<= 0``). In the general form this is ``-y_i``, and ``+y_i`` for a
  floor row, whose right-hand side is ``-floor``.
- ``reduced_costs[j]``: ``-r_j``, the benefit lost per unit of program ``j``
  moved off its bound into the solution; zero on basic columns.
- ``benefit_ranging[j]``: interval of ``benefit_j`` over which the reported basis
  stays optimal; ``rhs_ranging[i]``: interval of the row's limit (budget, cap or
  floor amount) over which it stays optimal. ``null`` ends are infinite.

For a row whose slack is basic (limit not binding) the interval is
``[activity, +inf)`` for a budget or cap and ``(-inf, activity]`` for a floor.
HiGHS reports a different quantity for such rows, so the comparison skips them
and lists them under ``not_compared``; every benefit interval and every binding
row's interval is compared.

Labels: ``exact`` when the LP certificate passed in exact mode, so every value
comes from the exact basis and the HiGHS ranging is compared entry by entry;
``solver_reported`` otherwise (values are HiGHS's floats as reported);
``fixed_integer_lp`` for a MILP, where prices come from the LP with every
integer variable fixed at the incumbent (no ranging).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Sequence

from clara_core import canonical
from clara_core.lp.basis import BasisError, ExactBasis
from clara_core.lp.certify import DEFAULT_TOL, Problem, Solution

RANGING_KEYS = ("col_cost_dn", "col_cost_up", "row_bound_dn", "row_bound_up")


def row_signs(labels: Sequence[str]) -> tuple[int, ...]:
    return tuple(-1 if lab.startswith("floor:") else 1 for lab in labels)


def _neg(v):
    return None if v is None else -v


def _interval(lo, hi, sign: int) -> dict:
    """General-form interval to the model's: benefit is ``-cost``, a floor is ``-rhs``."""
    if sign < 0:
        lo, hi = _neg(hi), _neg(lo)
    return {"lo": lo, "hi": hi}


def _strs(obj):
    """Reported floats as their shortest round-trip decimals; negation of a double is exact."""
    if isinstance(obj, float):
        return canonical.float_str(obj)
    if isinstance(obj, list):
        return [_strs(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _strs(v) for k, v in obj.items()}
    return obj


def _prices(y, r, signs) -> tuple[list, list]:
    return [-s * v for v, s in zip(y, signs)], [-v for v in r]


def _model_ranging(cost_rng, rhs_rng, signs) -> tuple[list, list]:
    benefit = [_interval(lo, hi, -1) for lo, hi in cost_rng]
    rhs = [_interval(lo, hi, s) for (lo, hi), s in zip(rhs_rng, signs)]
    return benefit, rhs


def _compare(exact: list[dict], reported: list[dict], what: str, tol: Fraction, out: dict, skip=()) -> None:
    for k, (e, r) in enumerate(zip(exact, reported)):
        if k in skip:
            out["not_compared"].append(f"{what}[{k}]")
            continue
        for end in ("lo", "hi"):
            ev, rv = e[end], r[end]
            if ev is None or rv is None:
                if ev is not rv:
                    out["mismatches"].append(f"{what}[{k}].{end}")
                continue
            dev = abs(Fraction(rv) - ev)
            out["max_deviation"] = max(out["max_deviation"], dev)
            if dev > tol * max(Fraction(1), abs(ev)):
                out["mismatches"].append(f"{what}[{k}].{end}")


def lp_sensitivity(
    p: Problem,
    labels: Sequence[str],
    sol: Solution,
    cert: dict,
    solver_ranging: dict | None,
    *,
    tol: Fraction = DEFAULT_TOL,
) -> dict | None:
    """``solver_ranging`` holds HiGHS's ranging arrays (general form, None for infinite)."""
    if sol.status != "optimal" or sol.row_duals is None or sol.reduced_costs is None:
        return None
    signs = row_signs(labels)
    reported_b = reported_r = None
    if solver_ranging is not None:
        cdn, cup = solver_ranging["col_cost_dn"], solver_ranging["col_cost_up"]
        rdn, rup = solver_ranging["row_bound_dn"], solver_ranging["row_bound_up"]
        reported_b, reported_r = _model_ranging(
            list(zip(cdn, cup)),
            list(zip(rdn, rup)),
            signs,
        )
    record: dict = {"label": "solver_reported", "reason": None, "shadow_prices": None, "reduced_costs": None,
                    "benefit_ranging": reported_b, "rhs_ranging": reported_r, "comparison": None}
    exact_ok = cert["mode"] == "exact" and cert["verified"] and cert["exact"] is not None
    if not exact_ok:
        record["shadow_prices"], record["reduced_costs"] = _prices(list(sol.row_duals), list(sol.reduced_costs), signs)
        record["reason"] = "no exact certificate" if cert["mode"] != "tolerance" else cert["reason"]
        return _strs(record)
    ex = cert["exact"]
    record["shadow_prices"], record["reduced_costs"] = _prices(ex["row_duals"], ex["reduced_costs"], signs)
    try:
        basis = ExactBasis.from_report(p, sol.col_basis, sol.row_basis)
    except BasisError as e:
        record["reason"] = f"exact ranging unavailable: {e}"
        return _strs(record)
    benefit, rhs = _model_ranging(basis.cost_ranging(), basis.rhs_ranging(), signs)
    record.update({"label": "exact", "benefit_ranging": benefit, "rhs_ranging": rhs})
    if reported_b is not None:
        cmp: dict = {"tol": tol, "max_deviation": Fraction(0), "mismatches": [], "not_compared": []}
        basic_rows = {i for i in range(p.m) if basis.status[p.n + i] == "basic"}
        _compare(benefit, reported_b, "benefit_ranging", tol, cmp)
        _compare(rhs, reported_r, "rhs_ranging", tol, cmp, skip=basic_rows)
        cmp["agrees"] = not cmp["mismatches"]
        record["comparison"] = cmp
    return _strs(record)


def fixed_lp_sensitivity(labels: Sequence[str], sol: Solution, cert: dict) -> dict | None:
    if sol.status != "optimal" or sol.row_duals is None or sol.reduced_costs is None:
        return None
    signs = row_signs(labels)
    exact = cert["mode"] == "exact" and cert["verified"] and cert["exact"] is not None
    if exact:
        y, r = cert["exact"]["row_duals"], cert["exact"]["reduced_costs"]
    else:
        y, r = list(sol.row_duals), list(sol.reduced_costs)
    sp, rc = _prices(y, r, signs)
    return _strs({"label": "fixed_integer_lp", "exact": exact, "shadow_prices": sp, "reduced_costs": rc})
