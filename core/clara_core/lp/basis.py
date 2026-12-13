"""Exact basis algebra: ranging and parametric right-hand-side analysis.

Checker-side: imports only fractions, the standard library and
``clara_core.lp.certify`` (enforced by a test).

The general form of ``certify.py`` is extended with one slack per row,
``s = A x``, so the variables are ``v = (x, s)`` with ``[A | -I] v = 0``, costs
``(c, 0)`` and bounds ``l <= x <= u``, ``s_i <= b_i`` on inequality rows and
``s_i = b_i`` on equality rows. A basis is ``m`` of these ``n + m`` variables.
With ``y = B^{-T} c_B`` the reduced costs are ``c_j - A_j^T y`` for columns and
``y_i`` for slacks, matching HiGHS's sign convention. A basis is optimal when
its vertex is within bounds and every nonbasic variable that is not fixed has a
reduced cost of the right sign (``>= 0`` at a lower bound, ``<= 0`` at an upper
bound, ``= 0`` if free).

Ranging (the interval over which the basis stays optimal, the other data held):

- cost of column ``j``: nonbasic at lower ``[c_j - r_j, +inf)``, at upper
  ``(-inf, c_j - r_j]``, fixed ``(-inf, +inf)``; basic at tableau row ``t``, the
  reduced costs move as ``r_k - d alpha_tk`` and the interval is the largest
  ``d`` range that keeps every sign;
- right-hand side of row ``i``: slack basic, ``[a_i, +inf)`` for an inequality
  (``a_i`` the activity); slack nonbasic, the basic variables move as
  ``v_B + d B^{-1} e_i`` and the interval is the ``d`` range within their bounds.

Parametric analysis follows one row's right-hand side through successive bases
with exact dual simplex pivots (ratio ties broken by the lowest variable index),
so the optimal value is traced as a piecewise-linear function with exact
breakpoints. Each piece is re-checked with ``certify.residuals`` at both ends.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from clara_core.lp.certify import Problem, residuals

ZERO = Fraction(0)


class BasisError(Exception):
    pass


def _inverse(mat: list[list[Fraction]]) -> list[list[Fraction]]:
    """Gauss-Jordan over Fraction, first nonzero pivot. Raises BasisError if singular."""
    k = len(mat)
    aug = [list(mat[i]) + [Fraction(int(i == j)) for j in range(k)] for i in range(k)]
    for col in range(k):
        piv = next((i for i in range(col, k) if aug[i][col] != 0), None)
        if piv is None:
            raise BasisError("basis matrix is singular")
        aug[col], aug[piv] = aug[piv], aug[col]
        pr = aug[col]
        inv = 1 / pr[col]
        for jj in range(col, 2 * k):
            pr[jj] *= inv
        for i in range(k):
            f = aug[i][col]
            if i != col and f != 0:
                row = aug[i]
                for jj in range(col, 2 * k):
                    if pr[jj]:
                        row[jj] -= f * pr[jj]
    return [row[k:] for row in aug]


@dataclass(frozen=True)
class Segment:
    """Optimal value on ``[start, end]`` of the parameter is ``value_start + slope * (t - start)``."""

    start: Fraction
    end: Fraction
    slope: Fraction  # d(min objective)/dt
    value_start: Fraction  # min objective
    value_end: Fraction
    verified: bool


@dataclass(frozen=True)
class Walk:
    segments: tuple[Segment, ...]
    stop: str  # reached | infeasible | iteration_limit
    infeasible_beyond: Fraction | None
    pivots: int


class ExactBasis:
    """A basis of the extended form, factorised exactly."""

    def __init__(self, p: Problem, status: list[str]):
        self.p = p
        n, m = p.n, p.m
        if len(status) != n + m:
            raise BasisError(f"basis shape: {len(status)} statuses, expected {n + m}")
        self.status = list(status)
        self.lo: list[Fraction | None] = list(p.lower) + [None if i < p.m_ub else p.b[i] for i in range(m)]
        self.up: list[Fraction | None] = list(p.upper) + list(p.b)
        self.basic = [k for k in range(n + m) if status[k] == "basic"]
        if len(self.basic) != m:
            raise BasisError(f"{len(self.basic)} basic variables, expected {m}")
        for k, s in enumerate(status):
            if s == "basic":
                continue
            if (s == "lower" and self.lo[k] is None) or (s == "upper" and self.up[k] is None):
                raise BasisError(f"variable {k}: status {s!r} at an infinite bound")
            if s == "zero" and (self.lo[k] is not None or self.up[k] is not None):
                raise BasisError(f"variable {k}: status 'zero' on a bounded variable")
            if s not in ("lower", "upper", "zero"):
                raise BasisError(f"variable {k}: unknown status {s!r}")
        self.pos = {k: t for t, k in enumerate(self.basic)}
        self.binv = _inverse([[self.entry(i, k) for k in self.basic] for i in range(m)])

    def rebased(self, p: Problem) -> "ExactBasis":
        """The same basis on a problem that differs only in right-hand sides; the factor is reused."""
        out = object.__new__(ExactBasis)
        out.__dict__.update(self.__dict__)
        out.p = p
        out.lo = list(p.lower) + [None if i < p.m_ub else p.b[i] for i in range(p.m)]
        out.up = list(p.upper) + list(p.b)
        return out

    @classmethod
    def from_report(cls, p: Problem, col_basis, row_basis) -> "ExactBasis":
        """HiGHS statuses: an inequality row's slack sits at its upper bound; an equality row's at ``b``."""
        if col_basis is None or row_basis is None:
            raise BasisError("no basis reported")
        if len(col_basis) != p.n or len(row_basis) != p.m:
            raise BasisError("basis shape does not match the problem")
        rows = []
        for i, s in enumerate(row_basis):
            if s == "basic":
                rows.append(s)
            elif (i < p.m_ub and s == "upper") or (i >= p.m_ub and s in ("lower", "upper")):
                rows.append("upper")
            else:
                raise BasisError(f"row {i}: status {s!r} inconsistent with row type")
        cols = []
        for j, s in enumerate(col_basis):
            # A fixed column may be reported at either bound; both are the same value.
            if s in ("lower", "upper") and p.lower[j] is not None and p.lower[j] == p.upper[j]:
                s = "lower"
            cols.append(s)
        return cls(p, cols + rows)

    def entry(self, i: int, k: int) -> Fraction:
        """``[A | -I]`` at row ``i``, extended column ``k``."""
        if k < self.p.n:
            return self.p.rows[i][k]
        return Fraction(-1) if k - self.p.n == i else ZERO

    def column(self, k: int) -> list[Fraction]:
        return [self.entry(i, k) for i in range(self.p.m)]

    def cost(self, k: int) -> Fraction:
        return self.p.c[k] if k < self.p.n else ZERO

    def fixed(self, k: int) -> bool:
        return self.lo[k] is not None and self.lo[k] == self.up[k]

    def nonbasic_value(self, k: int) -> Fraction:
        s = self.status[k]
        return self.lo[k] if s == "lower" else self.up[k] if s == "upper" else ZERO

    def values(self) -> list[Fraction]:
        n, m = self.p.n, self.p.m
        v: list[Fraction] = [ZERO] * (n + m)
        q = [ZERO] * m
        for k in range(n + m):
            if self.status[k] == "basic":
                continue
            v[k] = self.nonbasic_value(k)
            if v[k]:
                if k < n:
                    for i in range(m):
                        a = self.p.rows[i][k]
                        if a:
                            q[i] += a * v[k]
                else:
                    q[k - n] -= v[k]
        for t, k in enumerate(self.basic):
            v[k] = -sum((self.binv[t][i] * q[i] for i in range(m) if q[i]), ZERO)
        return v

    def duals(self) -> tuple[list[Fraction], list[Fraction]]:
        """Row duals ``y`` and extended reduced costs (columns then slacks)."""
        n, m = self.p.n, self.p.m
        cb = [self.cost(k) for k in self.basic]
        y = [sum((cb[t] * self.binv[t][i] for t in range(m) if cb[t]), ZERO) for i in range(m)]
        r = []
        for k in range(n):
            r.append(self.p.c[k] - sum((self.p.rows[i][k] * y[i] for i in range(m) if self.p.rows[i][k]), ZERO))
        return y, r + list(y)

    def tableau_row(self, t: int) -> list[Fraction]:
        """``(B^{-1} [A | -I])_t``."""
        n, m = self.p.n, self.p.m
        row = self.binv[t]
        out = [sum((row[i] * self.p.rows[i][k] for i in range(m) if row[i] and self.p.rows[i][k]), ZERO)
               for k in range(n)]
        return out + [-row[i] for i in range(m)]

    def binv_column(self, i: int) -> list[Fraction]:
        return [self.binv[t][i] for t in range(self.p.m)]

    def check(self) -> dict:
        """Exact residuals of this basis's vertex and duals on its own problem."""
        v = self.values()
        y, r = self.duals()
        return residuals(self.p, v[: self.p.n], y, r[: self.p.n])

    def optimal(self) -> bool:
        res = self.check()
        return res["primal_violation"] <= 0 and res["dual_violation"] <= 0 and res["duality_gap"] == 0 \
            and res["complementarity"] == 0 and self._nonbasic_signs_ok()

    def _nonbasic_signs_ok(self) -> bool:
        _, r = self.duals()
        for k, s in enumerate(self.status):
            if s == "basic" or self.fixed(k):
                continue
            if (s == "lower" and r[k] < 0) or (s == "upper" and r[k] > 0) or (s == "zero" and r[k] != 0):
                return False
        return True

    # Ranging -----------------------------------------------------------------

    def cost_ranging(self) -> list[tuple[Fraction | None, Fraction | None]]:
        """Per column, the cost interval keeping this basis optimal; None is infinite."""
        n = self.p.n
        _, r = self.duals()
        out = []
        for j in range(n):
            c = self.p.c[j]
            s = self.status[j]
            if s != "basic":
                if self.fixed(j):
                    out.append((None, None))
                elif s == "lower":
                    out.append((c - r[j], None))
                elif s == "upper":
                    out.append((None, c - r[j]))
                else:
                    out.append((c, c))
                continue
            alpha = self.tableau_row(self.pos[j])
            d_up: Fraction | None = None
            d_dn: Fraction | None = None
            for k in range(n + self.p.m):
                a = alpha[k]
                if self.status[k] == "basic" or a == 0 or self.fixed(k):
                    continue
                ratio = r[k] / a
                st = self.status[k]
                if st == "zero":
                    d_up, d_dn = ZERO, ZERO
                    break
                # at lower r_k - d a >= 0; at upper r_k - d a <= 0
                bounds_above = (st == "lower") == (a > 0)
                if bounds_above:
                    d_up = ratio if d_up is None or ratio < d_up else d_up
                else:
                    d_dn = ratio if d_dn is None or ratio > d_dn else d_dn
            out.append((None if d_dn is None else c + d_dn, None if d_up is None else c + d_up))
        return out

    def _step_limits(self, v: list[Fraction], w: list[Fraction]) -> tuple[Fraction | None, Fraction | None]:
        """Largest ``d >= 0`` and smallest ``d <= 0`` with ``v_B + d w`` within bounds."""
        d_up: Fraction | None = None
        d_dn: Fraction | None = None
        for t, k in enumerate(self.basic):
            wt = w[t]
            if wt == 0:
                continue
            hi = None if self.up[k] is None else (self.up[k] - v[k]) / wt
            lo = None if self.lo[k] is None else (self.lo[k] - v[k]) / wt
            if wt < 0:
                hi, lo = lo, hi
            if hi is not None:
                d_up = hi if d_up is None or hi < d_up else d_up
            if lo is not None:
                d_dn = lo if d_dn is None or lo > d_dn else d_dn
        return d_dn, d_up

    def rhs_ranging(self) -> list[tuple[Fraction | None, Fraction | None]]:
        """Per row, the right-hand-side interval keeping this basis optimal; None is infinite."""
        n, m = self.p.n, self.p.m
        v = self.values()
        out = []
        for i in range(m):
            k = n + i
            b = self.p.b[i]
            if self.status[k] == "basic":
                out.append((v[k], None) if i < self.p.m_ub else (v[k], v[k]))
                continue
            d_dn, d_up = self._step_limits(v, self.binv_column(i))
            out.append((None if d_dn is None else b + d_dn, None if d_up is None else b + d_up))
        return out


def _with_rhs(p: Problem, i: int, value: Fraction) -> Problem:
    if i < p.m_ub:
        return replace(p, b_ub=p.b_ub[:i] + (value,) + p.b_ub[i + 1:])
    j = i - p.m_ub
    return replace(p, b_eq=p.b_eq[:j] + (value,) + p.b_eq[j + 1:])


def _objective(basis: ExactBasis) -> Fraction:
    v = basis.values()
    return sum((basis.p.c[j] * v[j] for j in range(basis.p.n) if basis.p.c[j]), ZERO)


def parametric_rhs(basis: ExactBasis, i: int, end: Fraction, *, max_pivots: int | None = None) -> Walk:
    """Trace the optimal value as row ``i``'s right-hand side moves from its current value to ``end``.

    ``basis`` must be optimal for its problem; ``i`` an inequality row.
    """
    if i >= basis.p.m_ub:
        raise BasisError("parametric analysis is defined here for inequality rows only")
    if not basis.optimal():
        raise BasisError("starting basis is not optimal")
    n, m = basis.p.n, basis.p.m
    k_row = n + i
    t = basis.p.b[i]
    direction = 1 if end >= t else -1
    limit = max_pivots if max_pivots is not None else 20 * (n + m)
    segments: list[Segment] = []
    pivots = 0
    while True:
        v = basis.values()
        y, r = basis.duals()
        slope = y[i]
        if basis.status[k_row] == "basic":
            if direction > 0:
                step, leave = None, None
            else:
                step, leave = t - v[k_row], (basis.pos[k_row], "upper")
        else:
            w = [direction * x for x in basis.binv_column(i)]
            step, leave = None, None
            for tpos, k in enumerate(basis.basic):
                if w[tpos] == 0:
                    continue
                bound, side = (basis.up[k], "upper") if w[tpos] > 0 else (basis.lo[k], "lower")
                if bound is None:
                    continue
                s = (bound - v[k]) / w[tpos]
                if step is None or s < step or (s == step and k < basis.basic[leave[0]]):
                    step, leave = s, (tpos, side)
        target = t + direction * step if step is not None else None
        reached = target is None or (target >= end if direction > 0 else target <= end)
        seg_end = end if reached else target
        if seg_end != t:
            segments.append(_segment(basis, i, t, seg_end, slope))
        if reached:
            return Walk(tuple(segments), "reached", None, pivots)
        if pivots >= limit:
            return Walk(tuple(segments), "iteration_limit", None, pivots)
        t = target
        basis = basis.rebased(_with_rhs(basis.p, i, t))
        tpos, side = leave
        alpha = basis.tableau_row(tpos)
        _, r = basis.duals()
        enter, best = None, None
        for k in range(n + m):
            a = alpha[k]
            st = basis.status[k]
            if st == "basic" or a == 0 or basis.fixed(k):
                continue
            # The leaving variable must move back toward its bound; the entering one may only move off its own.
            if st == "zero":
                ok = True
            elif side == "lower":
                ok = (st == "lower" and a < 0) or (st == "upper" and a > 0)
            else:
                ok = (st == "lower" and a > 0) or (st == "upper" and a < 0)
            if not ok:
                continue
            ratio = abs(r[k] / a)
            if best is None or ratio < best:
                enter, best = k, ratio
        if enter is None:
            return Walk(tuple(segments), "infeasible", t, pivots)
        status = list(basis.status)
        status[basis.basic[tpos]] = side
        status[enter] = "basic"
        basis = ExactBasis(basis.p, status)
        pivots += 1


def _segment(basis: ExactBasis, i: int, start: Fraction, end: Fraction, slope: Fraction) -> Segment:
    a = basis.rebased(_with_rhs(basis.p, i, start))
    b = basis.rebased(_with_rhs(basis.p, i, end))
    lo, hi = (start, end) if start < end else (end, start)
    va, vb = _objective(a), _objective(b)
    verified = a.optimal() and b.optimal() and vb - va == slope * (end - start)
    seg = Segment(start=start, end=end, slope=slope, value_start=va, value_end=vb, verified=verified)
    if start > end:
        seg = Segment(start=lo, end=hi, slope=slope, value_start=vb, value_end=va, verified=verified)
    return seg
