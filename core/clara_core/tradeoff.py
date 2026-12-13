"""Trade-off table: optimal value against the total budget ``B``.

Two parts. ``points``: one independent solve per budget listed in the input,
each certified like the main result. ``breakpoints`` (LP only): the optimal
value ``V(B)`` is concave and piecewise linear; starting from an exactly
certified optimal basis it is traced with exact parametric right-hand-side
analysis on the budget row (``lp.basis.parametric_rhs``) over the range spanned
by the sweep and the input budget. Each segment carries its marginal value per
unit of budget (the budget row's shadow price on that segment) and is
re-verified exactly at both ends. Consecutive bases with the same slope are
merged, so ``breakpoints`` lists the budgets where the marginal value changes.

A MILP's optimal value is a step function of ``B`` with no basis to follow, so
only the certified sweep is reported for it.

Checker-side: no solver import. Solver reports for the sweep come from the
caller (``solve_sweep`` takes the solve function).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Callable

from clara_core import canonical
from clara_core.lp.basis import BasisError, ExactBasis, Segment, parametric_rhs

BUDGET_ROW = 0
MILP_REASON = "MILP: the value is a step function of the budget with no basis to follow; only the certified sweep is reported"


def solve_sweep(inp, solve_one: Callable[[Any], Any]) -> tuple | None:
    """One solver report per budget in ``inp.budget_sweep``, ascending."""
    if inp.budget_sweep is None:
        return None
    return tuple(solve_one(inp.with_budget(b)) for b in inp.budget_sweep)


def _exact_ok(sol, cert) -> bool:
    return sol.status == "optimal" and cert["mode"] == "exact" and cert["verified"] and cert["exact"] is not None


def lp_point(budget: Fraction, sol, cert: dict, report_json: dict) -> dict:
    value = marginal = None
    if _exact_ok(sol, cert):
        value = -cert["exact"]["primal_objective"]
        marginal = -cert["exact"]["row_duals"][BUDGET_ROW]
    return {
        "budget": budget,
        "status": sol.status,
        "value": value,
        "marginal_value": marginal,
        "certificate": {"mode": cert["mode"], "verified": cert["verified"], "reason": cert["reason"]},
        "certificate_sha256": canonical.sha256(cert),
        "report": report_json,
    }


def _empty(reason: str, lo: Fraction, hi: Fraction) -> dict:
    return {"label": None, "reason": reason, "row": "budget", "range": {"lo": lo, "hi": hi}, "anchor_budget": None,
            "feasible_from": None, "complete": False, "verified": False, "segments": [], "breakpoints": []}


def milp_breakpoints(lo: Fraction, hi: Fraction) -> dict:
    return _empty(MILP_REASON, lo, hi)


def _merge(segments: list[Segment]) -> list[dict]:
    out: list[dict] = []
    for s in segments:
        row = {"from": s.start, "to": s.end, "value_from": -s.value_start, "value_to": -s.value_end,
               "marginal_value": -s.slope, "verified": s.verified}
        if out and out[-1]["marginal_value"] == row["marginal_value"] and out[-1]["to"] == row["from"]:
            out[-1].update({"to": row["to"], "value_to": row["value_to"],
                            "verified": out[-1]["verified"] and row["verified"]})
        else:
            out.append(row)
    return out


def lp_breakpoints(anchors: list[tuple], lo: Fraction, hi: Fraction) -> dict:
    """``anchors``: ``(budget, problem, solution, certificate)``; the first exactly certified one starts the walk."""
    anchor = next((a for a in anchors if _exact_ok(a[2], a[3])), None)
    if anchor is None:
        return _empty("no exactly certified optimal basis to start from", lo, hi)
    b0, problem, sol, _ = anchor
    try:
        basis = ExactBasis.from_report(problem, sol.col_basis, sol.row_basis)
        down = parametric_rhs(basis, BUDGET_ROW, lo)
        up = parametric_rhs(basis, BUDGET_ROW, hi)
    except BasisError as e:
        return _empty(f"parametric analysis failed: {e}", lo, hi)
    segments = _merge(list(reversed(down.segments)) + list(up.segments))
    complete = down.stop in ("reached", "infeasible") and up.stop in ("reached", "infeasible")
    reason = None
    if not complete:
        reason = "pivot limit reached before the end of the range"
    elif up.stop == "infeasible":
        reason = "infeasible above the anchor budget"
    return {
        "label": "exact_parametric",
        "reason": reason,
        "row": "budget",
        "range": {"lo": lo, "hi": hi},
        "anchor_budget": b0,
        "feasible_from": down.infeasible_beyond,
        "complete": complete,
        "verified": complete and all(s["verified"] for s in segments),
        "segments": segments,
        "breakpoints": [s["to"] for s in segments[:-1]],
    }
