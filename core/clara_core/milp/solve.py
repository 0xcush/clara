"""HiGHS branch-and-cut solve of the budget MILP, plus the two LPs its certificate needs."""

from __future__ import annotations

from typing import Any

import highspy
import numpy as np

from clara_core.lp.certify import Problem
from clara_core.lp.schema import BudgetInput
from clara_core.lp.solve import OPTIONS, highs_options, load_model, new_highs, recorded_options, solve_problem
from clara_core.milp.certify import fixed_problem, snap
from clara_core.milp.schema import MilpReport, MilpResult, build_milp_result
from clara_core.tradeoff import solve_sweep

# Gaps at zero so HiGHS stops on its own bound only when it meets the incumbent, and integer
# feasibility well inside the checker's 1e-9 snap. Presolve stays at HiGHS's default ("choose"),
# set explicitly so it is recorded: the MIP basis is never used.
MIP_OPTIONS: dict[str, Any] = {
    "output_flag": False,
    "parallel": "off",
    "presolve": "choose",
    "random_seed": 0,
    "mip_rel_gap": 0.0,
    "mip_abs_gap": 0.0,
    "mip_feasibility_tolerance": 1e-10,
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


def solve_mip(p: Problem, integer: tuple[bool, ...], options: dict[str, Any]
              ) -> tuple[str, tuple[float, ...] | None, float | None, str]:
    """Termination (``incumbent | infeasible | no_incumbent``), incumbent, HiGHS dual bound, version."""
    h = new_highs(options)
    lp = load_model(p)
    lp.integrality_ = [highspy.HighsVarType.kInteger if v else highspy.HighsVarType.kContinuous for v in integer]
    if h.passModel(lp) == highspy.HighsStatus.kError:
        return "no_incumbent", None, None, h.version()
    h.run()
    ms = h.getModelStatus()
    info = h.getInfo()
    sol = h.getSolution()
    bound = float(info.mip_dual_bound)
    bound = bound if np.isfinite(bound) and abs(bound) < highspy.kHighsInf else None
    if ms == highspy.HighsModelStatus.kInfeasible:
        return "infeasible", None, None, h.version()
    if sol.value_valid and info.primal_solution_status == 2:
        return "incumbent", tuple(float(v) for v in sol.col_value), bound, h.version()
    return "no_incumbent", None, bound, h.version()


def solve_milp_report(inp: BudgetInput, *, threads: int = 1, time_limit: float | None = None,
                      mip_rel_gap: float | None = None, mip_abs_gap: float | None = None) -> MilpReport:
    problem, _ = inp.lower()
    integer = inp.integer
    base = dict(MIP_OPTIONS)
    if mip_rel_gap is not None:
        base["mip_rel_gap"] = float(mip_rel_gap)
    if mip_abs_gap is not None:
        base["mip_abs_gap"] = float(mip_abs_gap)
    mip_options = highs_options(base, threads=threads, time_limit=time_limit)
    termination, incumbent, bound, version = solve_mip(problem, integer, mip_options)
    relaxation = solve_problem(problem, threads=threads).solution
    fixed = None
    if incumbent is not None:
        values, _, reason = snap(incumbent, integer)
        if reason is None:
            fixed = solve_problem(fixed_problem(problem, integer, values), threads=threads).solution
    # The relaxation and fixed LPs run without a time limit: the certificate needs both.
    options = recorded_options(mip_options, "mip.")
    options.update(recorded_options(highs_options(OPTIONS, threads=threads, time_limit=None), "lp."))
    return MilpReport(name="highs", version=version, options=options, termination=termination,
                      incumbent=incumbent, solver_bound=bound, relaxation=relaxation, fixed=fixed)


def solve_milp_budget(inp: BudgetInput, *, threads: int = 1, time_limit: float | None = None,
                      mip_rel_gap: float | None = None, mip_abs_gap: float | None = None,
                      **kw: Any) -> MilpResult:
    """``kw`` goes to ``build_milp_result`` (``tol``, ``exact_limit``, ``bb``)."""
    report = solve_milp_report(inp, threads=threads, time_limit=time_limit,
                               mip_rel_gap=mip_rel_gap, mip_abs_gap=mip_abs_gap)
    sweep = solve_sweep(inp, lambda i: solve_milp_report(i, threads=threads, time_limit=time_limit,
                                                         mip_rel_gap=mip_rel_gap, mip_abs_gap=mip_abs_gap))
    return build_milp_result(inp, report, sweep, **kw)
