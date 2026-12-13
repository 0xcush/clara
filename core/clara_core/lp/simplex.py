"""Exact bounded-variable primal simplex over ``Fraction``, for the exact branch-and-bound.

Checker-side: imports fractions, the standard library and ``clara_core.lp.certify``
(enforced by a test). It shares no code with ``lp/basis.py``, which re-checks every
basis this module returns, so a bug here cannot also hide in the check.

Extended form as in ``lp/basis.py``: variables ``v = (x, s)``, ``[A | -I] v = 0``,
``l <= x <= u``, ``s_i <= b_i`` on inequality rows and ``s_i = b_i`` on equality rows.

Start: every column at a finite bound (lower, else upper, else zero if free) and
``s = A x``. A row whose slack is then within its bounds starts with the slack
basic; any other row gets an artificial ``a_i >= 0`` (column ``sign_i e_i``) and its
slack at ``b_i``. Phase 1 minimises the sum of artificials. A positive optimum
proves infeasibility: the phase-1 row duals ``y`` satisfy ``y_i <= 0`` on
inequality rows and ``y^T b - max_{l <= x <= u} (A^T y)^T x`` equals that optimum,
the Farkas condition of ``certify.py``. Otherwise artificials left in the basis
(all at zero) are pivoted out by degenerate pivots on the lowest-index column
with a nonzero tableau entry ([A | -I] has full row rank, so one exists), and
phase 2 minimises ``c^T x``.

Bland's rule throughout: the entering variable is the lowest-index improving
one, ties in the ratio test go to the lowest variable index, and a bound flip of
the entering variable wins a tie with a leaving one. Exact arithmetic and Bland's
rule make the result deterministic and the method finite, but Bland's rule can
take exponentially many steps: ``max_pivots`` caps the iterations (pivots and
bound flips, phase 1 and 2 together) and raises ``SimplexError`` when reached.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from clara_core.lp.certify import Problem

ZERO = Fraction(0)


class SimplexError(RuntimeError):
    """The pivot cap was reached, or an artificial could not leave the basis."""


@dataclass(frozen=True)
class ExactLp:
    status: str  # solved | infeasible | unbounded
    objective: Fraction | None = None
    x: tuple[Fraction, ...] | None = None
    basis: tuple[str, ...] | None = None  # n + m statuses in the extended form of lp/basis.py
    farkas: tuple[Fraction, ...] | None = None
    pivots: int = 0


class _Tableau:
    def __init__(self, cols, cost, lo, up, status, basic, binv, values):
        self.cols = cols  # sparse columns: list of (row, value)
        self.cost = cost
        self.lo = lo
        self.up = up
        self.status = status
        self.basic = basic
        self.binv = binv
        self.v = values
        self.m = len(basic)
        self.pivots = 0
        self.iterations = 0

    def duals(self) -> list[Fraction]:
        m = self.m
        cb = [self.cost[k] for k in self.basic]
        return [sum((cb[t] * self.binv[t][i] for t in range(m) if cb[t] and self.binv[t][i]), ZERO) for i in range(m)]

    def reduced(self, k: int, y: list[Fraction]) -> Fraction:
        return self.cost[k] - sum((a * y[i] for i, a in self.cols[k] if y[i]), ZERO)

    def ftran(self, k: int) -> list[Fraction]:
        col = self.cols[k]
        return [sum((self.binv[t][i] * a for i, a in col if self.binv[t][i]), ZERO) for t in range(self.m)]

    def fixed(self, k: int) -> bool:
        return self.lo[k] is not None and self.lo[k] == self.up[k]

    def pivot(self, r: int, k: int, alpha: list[Fraction]) -> None:
        m = self.m
        piv = alpha[r]
        row_r = [v / piv for v in self.binv[r]]
        for t in range(m):
            if t != r and alpha[t]:
                f = alpha[t]
                row = self.binv[t]
                for i in range(m):
                    if row_r[i]:
                        row[i] -= f * row_r[i]
        self.binv[r] = row_r
        self.basic[r] = k
        self.status[k] = "basic"
        self.pivots += 1

    def run(self, max_pivots: int | None) -> str:
        """Primal simplex to optimality; ``optimal`` or ``unbounded``."""
        while True:
            if max_pivots is not None and self.iterations >= max_pivots:
                raise SimplexError(f"pivot cap {max_pivots} reached")
            self.iterations += 1
            y = self.duals()
            enter = None
            for k, s in enumerate(self.status):
                if s == "basic" or self.fixed(k):
                    continue
                d = self.reduced(k, y)
                if (s == "lower" and d < 0) or (s == "upper" and d > 0) or (s == "zero" and d != 0):
                    enter, direction = k, (1 if d < 0 else -1)
                    break
            if enter is None:
                return "optimal"
            k = enter
            alpha = self.ftran(k)
            # The basic variable in row t moves at rate -direction * alpha_t per unit step.
            theta = None
            if self.lo[k] is not None and self.up[k] is not None:
                theta = self.up[k] - self.lo[k]
            leave = None
            for t in range(self.m):
                rate = -direction * alpha[t]
                if rate == 0:
                    continue
                b = self.basic[t]
                if rate < 0 and self.lo[b] is not None:
                    lim = (self.v[b] - self.lo[b]) / -rate
                elif rate > 0 and self.up[b] is not None:
                    lim = (self.up[b] - self.v[b]) / rate
                else:
                    continue
                if theta is None or lim < theta or (lim == theta and leave is not None and b < self.basic[leave]):
                    theta, leave = lim, t
            if theta is None:
                return "unbounded"
            step = direction * theta
            self.v[k] += step
            for t in range(self.m):
                if alpha[t]:
                    self.v[self.basic[t]] -= step * alpha[t]
            if leave is None:
                self.status[k] = "upper" if direction > 0 else "lower"
                continue
            b = self.basic[leave]
            rate = -direction * alpha[leave]
            self.v[b] = self.lo[b] if rate < 0 else self.up[b]
            self.pivot(leave, k, alpha)
            self.status[b] = "lower" if rate < 0 else "upper"


def _start_value(lo, up) -> tuple[Fraction, str]:
    if lo is not None:
        return lo, "lower"
    if up is not None:
        return up, "upper"
    return ZERO, "zero"


def solve(p: Problem, *, max_pivots: int | None = None) -> ExactLp:
    n, m = p.n, p.m
    rows = p.rows
    cols: list[list[tuple[int, Fraction]]] = [[(i, rows[i][j]) for i in range(m) if rows[i][j]] for j in range(n)]
    cols += [[(i, Fraction(-1))] for i in range(m)]
    lo: list[Fraction | None] = list(p.lower) + [None if i < p.m_ub else p.b[i] for i in range(m)]
    up: list[Fraction | None] = list(p.upper) + list(p.b)
    if any(lo[j] is not None and up[j] is not None and lo[j] > up[j] for j in range(n)):
        raise ValueError("a column has lower bound above upper bound")

    values: list[Fraction] = []
    status: list[str] = []
    for j in range(n):
        val, st = _start_value(lo[j], up[j])
        values.append(val)
        status.append(st)
    act = [sum((rows[i][j] * values[j] for j in range(n) if rows[i][j]), ZERO) for i in range(m)]
    values += [ZERO] * m
    status += ["upper"] * m
    basic: list[int] = []
    binv: list[list[Fraction]] = [[ZERO] * m for _ in range(m)]
    artificial: list[int] = []
    for i in range(m):
        k = n + i
        inside = act[i] <= p.b[i] if i < p.m_ub else act[i] == p.b[i]
        if inside:
            values[k] = act[i]
            status[k] = "basic"
            basic.append(k)
            binv[i][i] = Fraction(-1)
        else:
            # sign * a_i = b_i - A_i x with the slack at b_i; a_i = |b_i - A_i x| > 0.
            sign = 1 if p.b[i] > act[i] else -1
            values[k] = p.b[i]
            a = len(cols)
            cols.append([(i, Fraction(sign))])
            lo.append(ZERO)
            up.append(None)
            values.append(abs(p.b[i] - act[i]))
            status.append("basic")
            basic.append(a)
            binv[i][i] = Fraction(sign)
            artificial.append(a)

    total = n + m
    cost = [ZERO] * total + [Fraction(1)] * len(artificial)
    tab = _Tableau(cols, cost, lo, up, status, basic, binv, values)
    if artificial:
        tab.run(max_pivots)
        w = sum((tab.v[a] for a in artificial), ZERO)
        if w > 0:
            return ExactLp(status="infeasible", farkas=tuple(tab.duals()), pivots=tab.pivots)
        for t in range(m):
            if tab.basic[t] < total:
                continue
            for k in range(total):
                if tab.status[k] == "basic":
                    continue
                alpha = tab.ftran(k)
                if alpha[t]:
                    a = tab.basic[t]
                    tab.pivot(t, k, alpha)
                    tab.status[a] = "lower"
                    break
            else:
                raise SimplexError("artificial cannot leave the basis: [A | -I] is rank deficient")
        del tab.cols[total:], tab.lo[total:], tab.up[total:], tab.status[total:], tab.v[total:]
    tab.cost = list(p.c) + [ZERO] * m
    if tab.run(max_pivots) == "unbounded":
        return ExactLp(status="unbounded", pivots=tab.pivots)
    x = tuple(tab.v[:n])
    basis = []
    for k, s in enumerate(tab.status):
        if s != "basic" and tab.fixed(k):
            s = "upper" if k >= n else "lower"
        basis.append(s)
    objective = sum((c * v for c, v in zip(p.c, x) if c), ZERO)
    return ExactLp(status="solved", objective=objective, x=x, basis=tuple(basis), pivots=tab.pivots)
