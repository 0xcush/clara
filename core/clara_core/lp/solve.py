"""HiGHS solve of the general-form LP, with options fixed for reproducibility."""

from __future__ import annotations

import math
from typing import Any

import highspy
import numpy as np

from clara_core import canonical
from clara_core.lp.certify import Problem, Solution
from clara_core.lp.schema import BudgetInput, Result, SolverReport, build_result, parse_budget
from clara_core.lp.sensitivity import RANGING_KEYS
from clara_core.tradeoff import solve_sweep

# Serial dual simplex, presolve off: one code path, a basis that maps one-to-one onto
# the model we pass in, and a dual ray on infeasibility. Feasibility tolerances are
# tighter than HiGHS defaults (1e-7) so reported points sit well inside the checker's 1e-9.
# threads and time_limit are added per solve (highs_options); every option handed to
# HiGHS is recorded in the output, since receipts bind the output hash.
OPTIONS: dict[str, Any] = {
    "output_flag": False,
    "parallel": "off",
    "presolve": "off",
    "solver": "simplex",
    "simplex_strategy": 1,
    "random_seed": 0,
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}

_BASIS = {
    highspy.HighsBasisStatus.kLower: "lower",
    highspy.HighsBasisStatus.kBasic: "basic",
    highspy.HighsBasisStatus.kUpper: "upper",
    highspy.HighsBasisStatus.kZero: "zero",
    highspy.HighsBasisStatus.kNonbasic: "nonbasic",
}


def option_str(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return "inf" if v == math.inf else canonical.float_str(v)
    return str(v)


def highs_options(base: dict[str, Any], *, threads: int, time_limit: float | None) -> dict[str, Any]:
    """The complete option set for one solve; ``time_limit`` None is HiGHS's default, no limit."""
    return {**base, "threads": int(threads), "time_limit": math.inf if time_limit is None else float(time_limit)}


def recorded_options(options: dict[str, Any], prefix: str) -> dict[str, str]:
    return {f"{prefix}{k}": option_str(v) for k, v in options.items()}


def new_highs(options: dict[str, Any]) -> highspy.Highs:
    h = highspy.Highs()
    for k, v in options.items():
        if h.setOptionValue(k, v) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS rejected option {k}={v!r}")
    return h


def _bound(v, inf: float) -> float:
    return inf if v is None else float(v)


def load_model(p: Problem) -> highspy.HighsLp:
    inf = highspy.kHighsInf
    rows = p.rows
    lp = highspy.HighsLp()
    lp.num_col_ = p.n
    lp.num_row_ = p.m
    lp.col_cost_ = np.array([float(v) for v in p.c], dtype=np.float64)
    lp.col_lower_ = np.array([_bound(v, -inf) for v in p.lower], dtype=np.float64)
    lp.col_upper_ = np.array([_bound(v, inf) for v in p.upper], dtype=np.float64)
    lp.row_lower_ = np.array([-inf] * p.m_ub + [float(v) for v in p.b_eq], dtype=np.float64)
    lp.row_upper_ = np.array([float(v) for v in p.b], dtype=np.float64)
    start, index, value = [0], [], []
    for j in range(p.n):
        for i in range(p.m):
            if rows[i][j] != 0:
                index.append(i)
                value.append(float(rows[i][j]))
        start.append(len(index))
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.num_col_ = p.n
    lp.a_matrix_.num_row_ = p.m
    lp.a_matrix_.start_ = np.array(start, dtype=np.int32)
    lp.a_matrix_.index_ = np.array(index, dtype=np.int32)
    lp.a_matrix_.value_ = np.array(value, dtype=np.float64)
    return lp


def _ranging(h: highspy.Highs, n: int, m: int) -> dict[str, list[float | None]] | None:
    status, rg = h.getRanging()
    if status != highspy.HighsStatus.kOk or not rg.valid:
        return None
    sizes = {"col_cost_dn": n, "col_cost_up": n, "row_bound_dn": m, "row_bound_up": m}
    out = {}
    for k in RANGING_KEYS:
        values = [float(v) for v in getattr(rg, k).value_][: sizes[k]]
        out[k] = [v if np.isfinite(v) and abs(v) < highspy.kHighsInf else None for v in values]
    return out


def solve_problem(p: Problem, *, time_limit: float | None = None, threads: int = 1,
                  ranging: bool = False) -> SolverReport:
    options = highs_options(OPTIONS, threads=threads, time_limit=time_limit)
    h = new_highs(options)
    lp = load_model(p)
    rng = None
    solution = Solution(status="error")
    model_status = "not run"
    if h.passModel(lp) == highspy.HighsStatus.kError:
        model_status = "model rejected"
    else:
        h.run()
        ms = h.getModelStatus()
        model_status = h.modelStatusToString(ms)
        if ms == highspy.HighsModelStatus.kOptimal:
            s, b = h.getSolution(), h.getBasis()
            solution = Solution(
                status="optimal",
                x=tuple(float(v) for v in s.col_value),
                row_duals=tuple(float(v) for v in s.row_dual) if s.dual_valid else None,
                reduced_costs=tuple(float(v) for v in s.col_dual) if s.dual_valid else None,
                col_basis=tuple(_BASIS[v] for v in b.col_status) if b.valid else None,
                row_basis=tuple(_BASIS[v] for v in b.row_status) if b.valid else None,
            )
            if ranging and b.valid:
                rng = _ranging(h, p.n, p.m)
        elif ms == highspy.HighsModelStatus.kInfeasible:
            ray = None
            status, exists = h.getDualRayExist()
            if status == highspy.HighsStatus.kOk and exists:
                status, has, values = h.getDualRay()
                if status == highspy.HighsStatus.kOk and has:
                    ray = tuple(float(v) for v in values)
            solution = Solution(status="infeasible", farkas_ray=ray)
    return SolverReport(name="highs", version=h.version(), options=recorded_options(options, "lp."),
                        model_status=model_status,
                        solution=solution, ranging=rng)


def solve_budget(inp: BudgetInput, *, threads: int = 1, time_limit: float | None = None, bb: Any = None,
                 **kw: Any) -> Result:
    """``bb`` (exact B&B settings) applies to MILPs only and is ignored here."""
    problem, _ = inp.lower()
    report = solve_problem(problem, time_limit=time_limit, threads=threads, ranging=True)
    sweep = solve_sweep(inp, lambda i: solve_problem(i.lower()[0], time_limit=time_limit, threads=threads))
    return build_result(inp, report, sweep, **kw)


def solve_document(doc: Any, **kw: Any) -> dict[str, Any]:
    """LP or MILP by the input's program kinds."""
    inp = parse_budget(doc)
    if inp.is_milp:
        from clara_core.milp.solve import solve_milp_budget

        return solve_milp_budget(inp, **kw).to_json()
    # LP path ignores MILP-only knobs.
    kw.pop("mip_rel_gap", None)
    kw.pop("mip_abs_gap", None)
    return solve_budget(inp, **kw).to_json()
