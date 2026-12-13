"""Independent checker for mixed-integer budget programs.

Checker-side: imports fractions, the standard library and the LP checker only
(enforced by a test). General form as in ``lp/certify.py`` plus a mask of integer
columns; everything below is in that minimisation form.

HiGHS's branch-and-bound tree is not checkable, so its dual bound is carried as
``solver_bound`` and never trusted. What is checked:

(a) Incumbent. Every integer column of the reported point must lie within
    ``SNAP_TOL = 1e-9`` of an integer; it is snapped to that integer (each snap
    is listed) and any other value fails. Integer columns are then fixed at the
    snapped values and the remaining LP (the fixed LP) is certified with the LP
    checker; when that certificate is exact its vertex supplies the continuous
    columns, otherwise the reported continuous values are used as they are. The
    resulting point must satisfy every row and bound exactly (zero violation)
    and be exactly integral. Its objective is the incumbent objective.
(b) Bound. The LP relaxation (integrality dropped) is certified with the LP
    checker; a failed relaxation certificate makes the result ``unverified``.
    In exact mode its exact optimum is the lower bound (``exact_relaxation``);
    in tolerance mode (above the exact limit) the reported relaxation duals give
    a rigorous bound by weak duality (``safe_dual``, see
    ``lp.certify.safe_dual_bound``).

``certified_gap = incumbent objective - bound``, exact. Status before (c):

- ``proven_optimal`` (``proof: relaxation``): incumbent verified and
  ``certified_gap == 0``;
- ``measured_gap``: incumbent verified and ``certified_gap > 0``;
- ``feasible``: incumbent verified, no finite certified bound (safe dual bound
  needing an infinite variable bound);
- ``infeasible_certified`` (``proof: relaxation``): the solver found no integer
  point and the relaxation has an exactly checked Farkas ray;
- ``infeasible_unverified``: the solver found no integer point but the
  relaxation is feasible (certified), so it cannot witness integer infeasibility;
- ``unverified``: anything else: a failed incumbent or relaxation check, or a
  bound above the incumbent (inconsistent report).

(c) Exact branch-and-bound (``exact_bb.py``) on ``measured_gap`` and
    ``infeasible_unverified``, within its limits. If it completes with no
    strictly better integer point, the status becomes ``proven_optimal`` or
    ``infeasible_certified`` with ``proof: exact_bb`` (``certified_gap`` 0 for
    the former). A strictly better point rejects the solver's output:
    ``incumbent_not_optimal`` with that point, or ``unverified`` when the solver
    had claimed integer infeasibility. A skipped search leaves the status as it was.
"""

from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from typing import Sequence

from clara_core.lp.certify import DEFAULT_EXACT_LIMIT, DEFAULT_TOL, Problem, Solution, certify, residuals, safe_dual_bound
from clara_core.milp import exact_bb

SNAP_TOL = Fraction(1, 10**9)
MILP_STATUSES = ("proven_optimal", "measured_gap", "feasible", "infeasible_certified", "infeasible_unverified",
                 "incumbent_not_optimal", "unverified")
PROOFS = ("relaxation", "exact_bb")
# Why the exact branch-and-bound does not run; worded without "optimal", which MILP results reserve.
_NOT_NEEDED = {
    "proven_optimal": "certified gap is already 0",
    "feasible": "no certified bound to close",
    "infeasible_certified": "the relaxation's Farkas ray already certifies infeasibility",
    "unverified": "the incumbent or relaxation check failed",
}
TERMINATIONS = ("incumbent", "infeasible", "no_incumbent")


def snap(x: Sequence[float], integer: Sequence[bool]) -> tuple[list[Fraction] | None, list[dict], str | None]:
    """Integer columns snapped to the nearest integer within SNAP_TOL; continuous ones exact as reported."""
    if len(x) != len(integer):
        return None, [], f"incumbent: expected {len(integer)} values, got {len(x)}"
    out: list[Fraction] = []
    snaps: list[dict] = []
    for j, (v, is_int) in enumerate(zip(x, integer)):
        if not math.isfinite(v):
            return None, snaps, f"column {j}: non-finite value"
        q = Fraction(v)
        if is_int:
            k = Fraction(math.floor(q + Fraction(1, 2)))
            d = abs(q - k)
            if d > SNAP_TOL:
                return None, snaps, f"column {j}: {v!r} is not within 1e-9 of an integer"
            if d:
                snaps.append({"column": j, "reported": q, "value": k})
            q = k
        out.append(q)
    return out, snaps, None


def fixed_problem(p: Problem, integer: Sequence[bool], values: Sequence[Fraction]) -> Problem:
    lower = tuple(v if is_int else lo for v, is_int, lo in zip(values, integer, p.lower))
    upper = tuple(v if is_int else up for v, is_int, up in zip(values, integer, p.upper))
    return replace(p, lower=lower, upper=upper)


def _cert_exact(cert: dict) -> bool:
    return cert["mode"] == "exact" and cert["verified"] and cert["exact"] is not None


def _check_incumbent(p, integer, x_rep, fixed_sol, tol, exact_limit) -> tuple[dict, dict | None]:
    values, snaps, reason = snap(x_rep, integer)
    record: dict = {"passed": False, "reason": reason, "snap_tol": SNAP_TOL, "snaps": snaps, "x": None,
                    "objective": None, "primal_violation": None, "continuous_source": None}
    if values is None:
        return record, None
    fixed = fixed_problem(p, integer, values)
    fixed_cert = certify(fixed, fixed_sol, tol=tol, exact_limit=exact_limit) if fixed_sol is not None else None
    x = list(values)
    if not all(integer):
        if fixed_cert is not None and _cert_exact(fixed_cert):
            x = list(fixed_cert["exact"]["x"])
            record["continuous_source"] = "fixed_lp_exact"
        else:
            record["continuous_source"] = "reported"
    res = residuals(p, x, [Fraction(0)] * p.m, [Fraction(0)] * p.n)
    record.update({"x": x, "objective": res["primal_objective"], "primal_violation": res["primal_violation"]})
    if res["primal_violation"] > 0:
        record["reason"] = "incumbent violates a row or bound in exact arithmetic"
    elif any(is_int and v.denominator != 1 for v, is_int in zip(x, integer)):
        record["reason"] = "incumbent is not integral"
    else:
        record["passed"] = True
    return record, fixed_cert


def certify_milp(
    p: Problem,
    integer: Sequence[bool],
    termination: str,
    incumbent: Sequence[float] | None,
    relaxation: Solution,
    fixed: Solution | None,
    *,
    tol: Fraction = DEFAULT_TOL,
    exact_limit: int = DEFAULT_EXACT_LIMIT,
    bb: exact_bb.Settings = exact_bb.Settings(),
    bb_tree: dict | None = None,
) -> tuple[dict, dict | None]:
    """Certificate record (residuals are Fractions in minimisation form) and the exact B&B tree, if one ran.

    A given ``bb_tree`` is checked in place of a new search.
    """
    record = _base_certificate(p, integer, termination, incumbent, relaxation, fixed, tol, exact_limit)
    status = record["status"]
    if not bb.enabled or status not in ("measured_gap", "infeasible_unverified"):
        record["exact_bb"] = exact_bb.not_run(bb, "disabled" if not bb.enabled else _NOT_NEEDED[status])
        return record, None
    # measured_gap is set only after _check_incumbent passed (zero violation, integral), so start is the
    # objective of that exactly checked point; the tree's own start_objective is never trusted.
    start = record["incumbent"]["objective"] if status == "measured_gap" else None
    bb_record, tree = exact_bb.run(p, integer, start, bb, exact_limit=exact_limit, tree=bb_tree)
    record["exact_bb"] = bb_record
    if bb_record["status"] == "rejected":
        record.update({"status": "unverified", "verified": False, "reason": bb_record["reason"],
                       "certified_gap": None})
    elif bb_record["status"] == "completed":
        better = bb_record["best_x"] is not None
        if status == "measured_gap" and not better:
            record.update({"status": "proven_optimal", "proof": "exact_bb", "certified_gap": Fraction(0)})
        elif status == "measured_gap":
            record.update({"status": "incumbent_not_optimal", "verified": False, "certified_gap": None,
                           "reason": "exact branch-and-bound found a strictly better integer point"})
        elif not better:
            record.update({"status": "infeasible_certified", "proof": "exact_bb", "verified": True, "reason": None})
        else:
            record.update({"status": "unverified", "verified": False,
                           "reason": "solver found no integer point; exact branch-and-bound found one"})
    return record, tree


def _base_certificate(p, integer, termination, incumbent, relaxation, fixed, tol, exact_limit) -> dict:
    tol = Fraction(tol)
    record: dict = {"status": "unverified", "verified": False, "proof": None, "reason": None, "incumbent": None,
                    "relaxation": None, "lower_bound": None, "lower_bound_source": None, "fixed_lp": None,
                    "certified_gap": None, "exact_bb": None}
    relax_cert = certify(p, relaxation, tol=tol, exact_limit=exact_limit)
    record["relaxation"] = relax_cert

    if termination == "infeasible":
        if relaxation.status == "infeasible" and relax_cert["verified"]:
            record.update({"status": "infeasible_certified", "verified": True, "proof": "relaxation"})
        elif relaxation.status == "optimal" and relax_cert["verified"]:
            record.update({"status": "infeasible_unverified",
                           "reason": "solver found no integer point; the relaxation is feasible and cannot witness "
                                     "integer infeasibility"})
        else:
            record["reason"] = "solver found no integer point; the relaxation certificate failed"
        return record
    if termination != "incumbent" or incumbent is None:
        record["reason"] = f"solver termination {termination!r} without an incumbent"
        return record

    inc, fixed_cert = _check_incumbent(p, integer, incumbent, fixed, tol, exact_limit)
    record["incumbent"] = inc
    record["fixed_lp"] = fixed_cert
    if not inc["passed"]:
        record["reason"] = f"incumbent check failed: {inc['reason']}"
        return record

    if not relax_cert["verified"] or relaxation.status != "optimal":
        record["reason"] = f"relaxation certificate failed: {relax_cert['reason']}"
        return record
    if _cert_exact(relax_cert):
        record["lower_bound"] = relax_cert["exact"]["primal_objective"]
        record["lower_bound_source"] = "exact_relaxation"
    else:
        bound = safe_dual_bound(p, relaxation.row_duals)
        if bound is not None:
            record["lower_bound"] = bound
            record["lower_bound_source"] = "safe_dual"
    if record["lower_bound"] is None:
        record.update({"status": "feasible", "verified": True, "reason": "no certified bound on the relaxation"})
        return record
    gap = inc["objective"] - record["lower_bound"]
    if gap < 0:
        record["reason"] = "certified bound exceeds the incumbent: inconsistent report"
        return record
    record["certified_gap"] = gap
    record.update({"status": "measured_gap", "verified": True})
    if gap == 0:
        record.update({"status": "proven_optimal", "proof": "relaxation"})
    return record
