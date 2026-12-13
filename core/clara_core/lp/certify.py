"""Independent optimality checker for linear programs.

Imports numpy, fractions and the standard library only, never the solver, so a
bug in the solve path cannot also hide in the check (enforced by a test).

General form, rows ordered inequalities first, then equalities::

    min c^T x   s.t.   A_ub x <= b_ub,   A_eq x = b_eq,   l <= x <= u

Dual convention (the one HiGHS reports): row duals ``y`` and reduced costs ``r``
with ``A^T y + r = c``. Dual feasibility: ``y_i <= 0`` on inequality rows,
``y_i`` free on equality rows, ``r_j <= 0`` when ``l_j = -inf``, ``r_j >= 0``
when ``u_j = +inf`` (so ``r_j = 0`` for a free column). With ``r+ = max(r, 0)``
and ``r- = max(-r, 0)`` the dual objective is::

    D = b^T y + sum_{l_j finite} l_j r+_j - sum_{u_j finite} u_j r-_j

and the duality gap is ``c^T x - D``.

Tolerance check. Every reported float is converted exactly with
``Fraction(float)`` and every residual below is computed in exact rational
arithmetic against the exact problem data:

- primal violation: max of ``(A_ub x - b_ub)+``, ``|A_eq x - b_eq|``,
  ``(l - x)+``, ``(x - u)+``;
- dual violation: max of the sign violations above;
- stationarity: ``max |c - A^T y - r|``;
- complementarity: max of ``|y_i (b_i - A_i x)|`` over inequality rows,
  ``|r+_j (x_j - l_j)|`` and ``|r-_j (u_j - x_j)|`` over finite bounds;
- duality gap: ``|c^T x - D|``.

Scaling: the first three must be ``<= tol * S_data`` with
``S_data = max(1, |A|_max, |b|_max, |c|_max, finite |l|, |u|)``; the last two
``<= tol * S_obj`` with ``S_obj = max(1, |c^T x|, |D|)``. Default ``tol = 1e-9``
(the exact rational ``1/10^9``).

Exact check (``n + m <= exact_limit``). The reported basis fixes every nonbasic
column at its bound and every nonbasic row at its right-hand side; the square
system for the basic columns, and its transpose for the duals, is solved by
Gaussian elimination over ``Fraction``. The exact vertex must be primal
feasible, the exact duals dual feasible, and the gap exactly zero. The reported
``x``, ``y``, ``r`` must also lie within ``tol * max(1, |exact|_max)`` of the
exact ones, so a report cannot pair a correct basis with wrong numbers. A
singular basis or an infeasible exact point fails the check; there is no
fallback to the tolerance verdict.

Infeasibility. A Farkas ray ``y`` (``y_i <= 0`` on inequality rows) proves
infeasibility when ``y^T b > max_{l <= x <= u} (A^T y)^T x``, since every
feasible ``x`` satisfies ``y^T A x >= y^T b``. Checked exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np

DEFAULT_TOL = Fraction(1, 10**9)
DEFAULT_EXACT_LIMIT = 200

BASIS_STATUSES = ("lower", "basic", "upper", "zero", "nonbasic")


@dataclass(frozen=True)
class Problem:
    c: tuple[Fraction, ...]
    a_ub: tuple[tuple[Fraction, ...], ...]
    b_ub: tuple[Fraction, ...]
    a_eq: tuple[tuple[Fraction, ...], ...]
    b_eq: tuple[Fraction, ...]
    lower: tuple[Fraction | None, ...]  # None is -inf
    upper: tuple[Fraction | None, ...]  # None is +inf

    @property
    def n(self) -> int:
        return len(self.c)

    @property
    def m_ub(self) -> int:
        return len(self.b_ub)

    @property
    def m(self) -> int:
        return len(self.b_ub) + len(self.b_eq)

    @property
    def rows(self) -> tuple[tuple[Fraction, ...], ...]:
        return self.a_ub + self.a_eq

    @property
    def b(self) -> tuple[Fraction, ...]:
        return self.b_ub + self.b_eq


@dataclass(frozen=True)
class Solution:
    """What a solver reported. Floats stay floats here; the checker converts them."""

    status: str  # optimal | infeasible | error
    x: Sequence[float] | None = None
    row_duals: Sequence[float] | None = None
    reduced_costs: Sequence[float] | None = None
    col_basis: Sequence[str] | None = None
    row_basis: Sequence[str] | None = None
    farkas_ray: Sequence[float] | None = None


def _exact_floats(values: Sequence[float], length: int, what: str) -> list[Fraction]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (length,):
        raise _Invalid(f"{what}: expected {length} values, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise _Invalid(f"{what}: non-finite value")
    return [Fraction(float(v)) for v in arr]


class _Invalid(Exception):
    pass


def _dot(row: Sequence[Fraction], x: Sequence[Fraction]) -> Fraction:
    return sum((a * v for a, v in zip(row, x) if a), Fraction(0))


def _at_y(p: Problem, y: Sequence[Fraction]) -> list[Fraction]:
    rows = p.rows
    return [sum((rows[i][j] * y[i] for i in range(p.m) if rows[i][j] and y[i]), Fraction(0)) for j in range(p.n)]


def _max(values, start: Fraction = Fraction(0)) -> Fraction:
    out = start
    for v in values:
        if v > out:
            out = v
    return out


def data_scale(p: Problem) -> Fraction:
    vals = [abs(v) for row in p.rows for v in row]
    vals += [abs(v) for v in p.b] + [abs(v) for v in p.c]
    vals += [abs(v) for v in p.lower if v is not None] + [abs(v) for v in p.upper if v is not None]
    return _max(vals, Fraction(1))


def residuals(p: Problem, x: Sequence[Fraction], y: Sequence[Fraction], r: Sequence[Fraction]) -> dict[str, Fraction]:
    """All residuals of the definitions in the module docstring, exactly."""
    rows = p.rows
    act = [_dot(rows[i], x) for i in range(p.m)]
    primal = []
    for i in range(p.m):
        d = act[i] - p.b[i]
        primal.append(d if i < p.m_ub else abs(d))
    for j in range(p.n):
        if p.lower[j] is not None:
            primal.append(p.lower[j] - x[j])
        if p.upper[j] is not None:
            primal.append(x[j] - p.upper[j])

    dual = [y[i] for i in range(p.m_ub)]
    for j in range(p.n):
        if p.lower[j] is None:
            dual.append(r[j])
        if p.upper[j] is None:
            dual.append(-r[j])

    aty = _at_y(p, y)
    stationarity = _max(abs(p.c[j] - aty[j] - r[j]) for j in range(p.n))

    rplus = [max(v, Fraction(0)) for v in r]
    rminus = [max(-v, Fraction(0)) for v in r]
    comp = [abs(y[i] * (p.b[i] - act[i])) for i in range(p.m_ub)]
    for j in range(p.n):
        if p.lower[j] is not None:
            comp.append(abs(rplus[j] * (x[j] - p.lower[j])))
        if p.upper[j] is not None:
            comp.append(abs(rminus[j] * (p.upper[j] - x[j])))

    primal_obj = _dot(p.c, x)
    dual_obj = _dot(p.b, y)
    for j in range(p.n):
        if p.lower[j] is not None:
            dual_obj += p.lower[j] * rplus[j]
        if p.upper[j] is not None:
            dual_obj -= p.upper[j] * rminus[j]

    return {
        "primal_violation": _max(primal),
        "dual_violation": _max(dual),
        "stationarity_residual": stationarity,
        "complementarity": _max(comp),
        "primal_objective": primal_obj,
        "dual_objective": dual_obj,
        "duality_gap": primal_obj - dual_obj,
    }


def _tolerance_check(p: Problem, x, y, r, tol: Fraction) -> dict:
    res = residuals(p, x, y, r)
    s_data = data_scale(p)
    s_obj = _max([abs(res["primal_objective"]), abs(res["dual_objective"])], Fraction(1))
    passed = (
        res["primal_violation"] <= tol * s_data
        and res["dual_violation"] <= tol * s_data
        and res["stationarity_residual"] <= tol * s_data
        and res["complementarity"] <= tol * s_obj
        and abs(res["duality_gap"]) <= tol * s_obj
    )
    out: dict = dict(res)
    out.update({"tol": tol, "data_scale": s_data, "objective_scale": s_obj, "passed": passed})
    return out


def solve_exact(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction] | None:
    """Gaussian elimination over Fraction; first nonzero pivot, so the result is deterministic.

    Returns None when the matrix is singular.
    """
    k = len(matrix)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(k)]
    for col in range(k):
        piv = next((i for i in range(col, k) if aug[i][col] != 0), None)
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        pr = aug[col]
        inv = 1 / pr[col]
        for i in range(k):
            if i != col and aug[i][col] != 0:
                f = aug[i][col] * inv
                row = aug[i]
                for jj in range(col, k + 1):
                    if pr[jj]:
                        row[jj] -= f * pr[jj]
    return [aug[i][k] / aug[i][i] for i in range(k)]


def _exact_check(p: Problem, sol: Solution, x_rep, y_rep, r_rep, tol: Fraction) -> dict:
    def fail(reason: str) -> dict:
        return {"passed": False, "reason": reason}

    cb, rb = sol.col_basis, sol.row_basis
    if cb is None or rb is None:
        return fail("no basis reported")
    cb, rb = list(cb), list(rb)
    if len(cb) != p.n or len(rb) != p.m:
        return fail(f"basis shape: {len(cb)} columns, {len(rb)} rows; expected {p.n}, {p.m}")
    for s in cb + rb:
        if s not in BASIS_STATUSES:
            return fail(f"unknown basis status {s!r}")
    n_basic = cb.count("basic") + rb.count("basic")
    if n_basic != p.m:
        return fail(f"{n_basic} basic variables, expected {p.m}")

    x: list[Fraction | None] = [None] * p.n
    for j, s in enumerate(cb):
        if s == "basic":
            continue
        if s == "lower" and p.lower[j] is not None:
            x[j] = p.lower[j]
        elif s == "upper" and p.upper[j] is not None:
            x[j] = p.upper[j]
        elif s == "zero" and p.lower[j] is None and p.upper[j] is None:
            x[j] = Fraction(0)
        else:
            return fail(f"column {j}: status {s!r} inconsistent with bounds")

    rows = p.rows
    tight: list[int] = []
    for i, s in enumerate(rb):
        if s == "basic":
            continue
        if (i < p.m_ub and s == "upper") or (i >= p.m_ub and s in ("lower", "upper")):
            tight.append(i)
        else:
            return fail(f"row {i}: status {s!r} inconsistent with row type")

    basic_cols = [j for j in range(p.n) if cb[j] == "basic"]
    fixed_cols = [j for j in range(p.n) if cb[j] != "basic"]
    mat = [[rows[i][j] for j in basic_cols] for i in tight]
    rhs = [p.b[i] - sum((rows[i][j] * x[j] for j in fixed_cols if rows[i][j]), Fraction(0)) for i in tight]
    xb = solve_exact(mat, rhs)
    if xb is None:
        return fail("basis matrix is singular")
    for j, v in zip(basic_cols, xb):
        x[j] = v

    mat_t = [[mat[a][b] for a in range(len(tight))] for b in range(len(basic_cols))]
    yb = solve_exact(mat_t, [p.c[j] for j in basic_cols])
    if yb is None:
        return fail("basis matrix is singular (transpose)")
    y = [Fraction(0)] * p.m
    for i, v in zip(tight, yb):
        y[i] = v
    aty = _at_y(p, y)
    r = [p.c[j] - aty[j] for j in range(p.n)]

    res = residuals(p, x, y, r)
    dev_x = _max(abs(a - b) for a, b in zip(x_rep, x))
    dev_y = _max(abs(a - b) for a, b in zip(y_rep, y))
    dev_r = _max(abs(a - b) for a, b in zip(r_rep, r))
    lim_x = tol * _max((abs(v) for v in x), Fraction(1))
    lim_y = tol * _max((abs(v) for v in y), Fraction(1))
    lim_r = tol * _max((abs(v) for v in r), Fraction(1))

    reason = None
    if res["primal_violation"] != 0:
        reason = "exact vertex is primal infeasible"
    elif res["dual_violation"] != 0:
        reason = "exact duals are dual infeasible"
    elif res["duality_gap"] != 0 or res["complementarity"] != 0:
        reason = "exact duality gap is nonzero"
    elif dev_x > lim_x or dev_y > lim_y or dev_r > lim_r:
        reason = "reported solution deviates from the exact basic solution"

    out: dict = dict(res)
    out.update(
        {
            "passed": reason is None,
            "reason": reason,
            "x": list(x),
            "row_duals": list(y),
            "reduced_costs": list(r),
            "deviation_x": dev_x,
            "deviation_row_duals": dev_y,
            "deviation_reduced_costs": dev_r,
        }
    )
    return out


def _farkas_check(p: Problem, ray: Sequence[float]) -> dict:
    return farkas_check(p, _exact_floats(ray, p.m, "farkas_ray"))


def farkas_check(p: Problem, y: Sequence[Fraction]) -> dict:
    """Exact Farkas check of a rational ray; see the module docstring."""
    if len(y) != p.m:
        return {"passed": False, "reason": f"farkas_ray: expected {p.m} values, got {len(y)}"}
    sign_violation = _max(y[i] for i in range(p.m_ub))
    z = _at_y(p, y)
    bound_term = Fraction(0)
    unbounded = None
    for j in range(p.n):
        if z[j] > 0:
            if p.upper[j] is None:
                unbounded = j
                break
            bound_term += z[j] * p.upper[j]
        elif z[j] < 0:
            if p.lower[j] is None:
                unbounded = j
                break
            bound_term += z[j] * p.lower[j]
    rhs = _dot(p.b, y)
    if unbounded is not None:
        return {"passed": False, "reason": f"column {unbounded}: A^T y nonzero on an infinite bound"}
    margin = rhs - bound_term
    reason = None
    if sign_violation != 0:
        reason = "ray has a positive multiplier on an inequality row"
    elif margin <= 0:
        reason = "ray does not separate: y^T b <= max (A^T y)^T x"
    return {
        "passed": reason is None,
        "reason": reason,
        "sign_violation": sign_violation,
        "rhs": rhs,
        "bound_term": bound_term,
        "margin": margin,
    }


def certify(
    p: Problem,
    sol: Solution,
    *,
    tol: Fraction = DEFAULT_TOL,
    exact_limit: int = DEFAULT_EXACT_LIMIT,
) -> dict:
    """Certificate record: mode (exact | tolerance | unverified), verified, and every residual.

    Residuals are ``Fraction``s; the canonical JSON writer renders them exactly.

    ``mode`` names the strongest check that ran; ``verified`` is true only if
    every check that ran passed.
    """
    tol = Fraction(tol)
    record: dict = {"mode": "unverified", "verified": False, "reason": None, "tolerance": None, "exact": None,
                    "farkas": None}
    try:
        if sol.status == "optimal":
            if sol.x is None or sol.row_duals is None or sol.reduced_costs is None:
                record["reason"] = "optimal status without primal and dual values"
                return record
            x = _exact_floats(sol.x, p.n, "x")
            y = _exact_floats(sol.row_duals, p.m, "row_duals")
            r = _exact_floats(sol.reduced_costs, p.n, "reduced_costs")
            record["tolerance"] = _tolerance_check(p, x, y, r, tol)
            ok = record["tolerance"]["passed"]
            if p.n + p.m <= exact_limit:
                record["mode"] = "exact"
                record["exact"] = _exact_check(p, sol, x, y, r, tol)
                ok = ok and record["exact"]["passed"]
            else:
                record["mode"] = "tolerance"
                record["reason"] = f"n + m = {p.n + p.m} exceeds exact_limit {exact_limit}"
            record["verified"] = ok
            if not record["tolerance"]["passed"]:
                record["reason"] = "tolerance check failed"
            elif record["exact"] is not None and not record["exact"]["passed"]:
                record["reason"] = f"exact check failed: {record['exact']['reason']}"
        elif sol.status == "infeasible":
            if sol.farkas_ray is None:
                record["reason"] = "infeasible without a Farkas ray"
                return record
            record["mode"] = "exact"
            record["farkas"] = _farkas_check(p, sol.farkas_ray)
            record["verified"] = record["farkas"]["passed"]
            if not record["verified"]:
                record["reason"] = f"farkas check failed: {record['farkas']['reason']}"
        else:
            record["reason"] = f"status {sol.status!r} carries no certificate"
    except _Invalid as e:
        record.update({"mode": "unverified", "verified": False, "reason": str(e)})
    return record


def safe_dual_bound(p: Problem, row_duals: Sequence[float]) -> Fraction | None:
    """A rigorous lower bound on ``min c^T x`` from any reported duals, in exact arithmetic.

    The duals are made sign-feasible (``y_i <= 0`` on inequality rows), ``r = c - A^T y`` is
    recomputed exactly, and weak duality gives ``c^T x >= D(y)`` for every feasible ``x``.
    None when ``D`` would need an infinite bound (``r_j > 0`` with ``l_j = -inf`` or
    ``r_j < 0`` with ``u_j = +inf``).
    """
    try:
        y = _exact_floats(row_duals, p.m, "row_duals")
    except _Invalid:
        return None
    y = [min(v, Fraction(0)) if i < p.m_ub else v for i, v in enumerate(y)]
    aty = _at_y(p, y)
    bound = _dot(p.b, y)
    for j in range(p.n):
        r = p.c[j] - aty[j]
        if r > 0:
            if p.lower[j] is None:
                return None
            bound += r * p.lower[j]
        elif r < 0:
            if p.upper[j] is None:
                return None
            bound += r * p.upper[j]
    return bound
