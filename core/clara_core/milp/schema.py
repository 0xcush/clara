"""MILP result record, ``core/schemas/milp_result.schema.json``.

Values in the record are in the budget model's maximisation form (benefit);
the certificate and the branch-and-bound tree keep the checker's minimisation
form. The word "optimal" appears only in the statuses ``proven_optimal`` and
``incumbent_not_optimal``: nested LP reports and tree nodes say ``solved`` and
HiGHS's own model status text is not copied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from clara_core import canonical, tradeoff
from clara_core.lp.certify import DEFAULT_EXACT_LIMIT, DEFAULT_TOL, Solution
from clara_core.lp.schema import BudgetInput, InputError, _solver_block, solution_from_json, solution_to_json
from clara_core.lp.sensitivity import fixed_lp_sensitivity
from clara_core.milp import exact_bb, vipr, vipr_check
from clara_core.milp.certify import MILP_STATUSES, PROOFS, TERMINATIONS, certify_milp

HEURISTIC_LABEL = "heuristic, not certified"
# A time limit or gap made the HiGHS solve a heuristic, but our own certificate proved the result: say which,
# so the HiGHS bound is never read as the proof.
PROVEN_LABEL = {proof: f"solver claim unused; result proven by {proof}" for proof in PROOFS}
SOLVER_CLAIM_LABELS = ("unverified", HEURISTIC_LABEL, *PROVEN_LABEL.values())

RESULT_SCHEMA_VERSION = "clara.core.milp.result/2"


@dataclass(frozen=True)
class MilpReport:
    """Everything the solver reported for one MILP instance; ``solver_bound`` in minimisation form."""

    name: str
    version: str
    options: dict[str, str]
    termination: str
    incumbent: tuple[float, ...] | None
    solver_bound: float | None
    relaxation: Solution
    fixed: Solution | None


def report_to_json(r: MilpReport) -> dict[str, Any]:
    return {
        "solver_termination": r.termination,
        "incumbent": None if r.incumbent is None else [canonical.float_str(v) for v in r.incumbent],
        "solver_bound": None if r.solver_bound is None else canonical.float_str(-r.solver_bound),
        "relaxation_report": solution_to_json(r.relaxation),
        "fixed_lp_report": None if r.fixed is None else solution_to_json(r.fixed),
    }


def _report_from_json(obj: dict, solver: dict, where: str) -> MilpReport:
    if obj.get("solver_termination") not in TERMINATIONS:
        raise InputError(f"{where}.solver_termination: unknown")
    try:
        inc = obj.get("incumbent")
        incumbent = None if inc is None else tuple(canonical.parse_float(v) for v in inc)
        sb = obj.get("solver_bound")
        bound = None if sb is None else -canonical.parse_float(sb)
    except (TypeError, ValueError) as e:
        raise InputError(f"{where}: {e}") from None
    fixed = obj.get("fixed_lp_report")
    return MilpReport(
        name=str(solver.get("name")),
        version=str(solver.get("version")),
        options={str(k): str(v) for k, v in solver["options"].items()},
        termination=obj["solver_termination"],
        incumbent=incumbent,
        solver_bound=bound,
        relaxation=solution_from_json(obj.get("relaxation_report"), f"{where}.relaxation_report"),
        fixed=None if fixed is None else solution_from_json(fixed, f"{where}.fixed_lp_report"),
    )


@dataclass(frozen=True)
class MilpResult:
    input_sha256: str
    solver: dict[str, Any]
    status: str
    proof: str | None
    programs: tuple[str, ...]
    kinds: tuple[str, ...]
    rows: tuple[str, ...]
    report: dict[str, Any]
    incumbent_value: Fraction | None
    x_exact: tuple[Fraction, ...] | None
    relaxation_bound: Fraction | None
    relaxation_bound_source: str | None
    certified_gap: Fraction | None
    solver_claims: dict[str, Any]
    sensitivity: dict[str, Any] | None
    tradeoff: dict[str, Any] | None
    certificate: dict[str, Any]
    bb_tree: dict[str, Any] | None
    vipr_sha256: str | None
    vipr_check: str
    vipr_checker: str | None
    schema_version: str = field(default=RESULT_SCHEMA_VERSION)
    sense: str = field(default="max")

    def to_json(self) -> dict[str, Any]:
        doc = {
            "schema_version": self.schema_version,
            "problem_class": "milp",
            "input_sha256": self.input_sha256,
            "solver": self.solver,
            "status": self.status,
            "proof": self.proof,
            "sense": self.sense,
            "programs": list(self.programs),
            "kinds": list(self.kinds),
            "rows": list(self.rows),
            "incumbent_value": self.incumbent_value,
            "x_exact": None if self.x_exact is None else list(self.x_exact),
            "relaxation_bound": self.relaxation_bound,
            "relaxation_bound_source": self.relaxation_bound_source,
            "certified_gap": self.certified_gap,
            "solver_claims": self.solver_claims,
            "sensitivity": self.sensitivity,
            "tradeoff": self.tradeoff,
            "certificate": self.certificate,
            "bb_tree": self.bb_tree,
            "bb_tree_sha256": None if self.bb_tree is None else canonical.sha256(self.bb_tree),
            "vipr_sha256": self.vipr_sha256,
            "vipr_check": self.vipr_check,
            "vipr_checker": self.vipr_checker,
        }
        doc.update({k: v for k, v in self.report.items() if k != "solver_bound"})
        return canonical.with_hashes(doc)


def _neg(v: Fraction | None) -> Fraction | None:
    return None if v is None else -v


def _heuristic_knobs(options: dict[str, str]) -> list[str]:
    """Recorded HiGHS knobs that make the MIP solve itself a heuristic."""
    found: list[str] = []
    tl = options.get("mip.time_limit")
    if tl is not None and tl != "inf":
        found.append("mip.time_limit")
    for key in ("mip.mip_rel_gap", "mip.mip_abs_gap"):
        raw = options.get(key)
        if raw is None:
            continue
        try:
            if canonical.parse_number(raw) != 0:
                found.append(key)
        except (TypeError, ValueError):
            found.append(key)
    return found


def _solver_claims(report: MilpReport, value: Fraction | None, status: str, proof: str | None) -> dict[str, Any]:
    solver_bound = None if report.solver_bound is None else -Fraction(report.solver_bound)
    knobs = _heuristic_knobs(report.options)
    proven = status in ("proven_optimal", "infeasible_certified") and proof is not None
    if not knobs:
        label = "unverified"
    else:
        label = PROVEN_LABEL[proof] if proven else HEURISTIC_LABEL
    return {
        "label": label,
        "bound": None if report.solver_bound is None else canonical.float_str(-report.solver_bound),
        "gap": None if solver_bound is None or value is None else solver_bound - value,
        "heuristic_knobs": knobs,
    }


def _vipr_fields(inp: BudgetInput, problem, cert: dict, tree: dict | None
                 ) -> tuple[str | None, str, str | None, str | None]:
    """``vipr_sha256``, ``vipr_check``, ``vipr_checker``, and the VIPR text (or None)."""
    bb = cert.get("exact_bb") or {}
    if tree is None or bb.get("status") != "completed" or cert.get("proof") != "exact_bb":
        why = "exact branch-and-bound did not complete a VIPR-exportable proof"
        if bb.get("status") == "off":
            why = "exact branch-and-bound disabled"
        elif bb.get("status") == "skipped":
            why = f"exact branch-and-bound skipped: {bb.get('reason')}"
        elif bb.get("status") == "not_run":
            why = f"exact branch-and-bound not run: {bb.get('reason')}"
        elif cert.get("status") == "incumbent_not_optimal":
            why = "exact branch-and-bound rejected the incumbent"
        return None, f"not run: {why}", None, None
    incumbent = None
    if cert["status"] == "proven_optimal":
        incumbent = cert["incumbent"]["x"]
    try:
        text = vipr.export_vipr(problem, inp.integer, [p.id for p in inp.programs], tree, incumbent=incumbent)
    except (ValueError, TypeError) as e:
        return None, f"failed: export: {e}", None, None
    digest = vipr.sha256_bytes(text)
    # Record only our checker in the sealed result so the output hash does not
    # depend on whether a local viprchk binary is installed. Tests still run both.
    checked = vipr_check.check(text)
    status = "passed" if checked["passed"] else f"failed: {checked['reason']}"
    return digest, status, checked.get("checker"), text


def build_milp_result(
    inp: BudgetInput,
    report: MilpReport,
    sweep: tuple[MilpReport, ...] | None = None,
    *,
    tol: Fraction = DEFAULT_TOL,
    exact_limit: int = DEFAULT_EXACT_LIMIT,
    bb: exact_bb.Settings = exact_bb.Settings(),
    trees: tuple[dict | None, ...] | None = None,
) -> MilpResult:
    """``trees``: the B&B trees to check, main result first then one per sweep point; None searches anew."""
    problem, labels = inp.lower()
    tree_in = None if trees is None else trees[0]
    cert, tree = certify_milp(problem, inp.integer, report.termination, report.incumbent, report.relaxation,
                              report.fixed, tol=tol, exact_limit=exact_limit, bb=bb, bb_tree=tree_in)
    inc = cert["incumbent"]
    verified_inc = inc is not None and inc["passed"]
    value = -inc["objective"] if verified_inc else None
    claims = _solver_claims(report, value, cert["status"], cert["proof"])
    vipr_sha, vipr_status, vipr_who, _vipr_text = _vipr_fields(inp, problem, cert, tree)
    sens = None
    if verified_inc and report.fixed is not None and cert["fixed_lp"] is not None:
        sens = fixed_lp_sensitivity(labels, report.fixed, cert["fixed_lp"])
    trade = None
    if inp.budget_sweep is not None:
        if sweep is None or len(sweep) != len(inp.budget_sweep):
            raise InputError("budget sweep: one solver report per budget is required")
        if trees is not None and len(trees) != 1 + len(sweep):
            raise InputError("budget sweep: one branch-and-bound tree entry per point is required")
        points = []
        for k, (b, rep) in enumerate(zip(inp.budget_sweep, sweep)):
            r = build_milp_result(inp.with_budget(b), rep, tol=tol, exact_limit=exact_limit, bb=bb,
                                  trees=None if trees is None else (trees[1 + k],))
            points.append({
                "budget": b,
                "status": r.status,
                "proof": r.proof,
                "value": r.incumbent_value,
                "relaxation_bound": r.relaxation_bound,
                "certified_gap": r.certified_gap,
                "certificate_sha256": canonical.sha256(r.certificate),
                "report": report_to_json(rep),
                "bb_tree": r.bb_tree,
                "vipr_sha256": r.vipr_sha256,
                "vipr_check": r.vipr_check,
                "vipr_checker": r.vipr_checker,
            })
        lo = min(inp.budget_sweep[0], inp.budget)
        hi = max(inp.budget_sweep[-1], inp.budget)
        trade = {"points": points, "breakpoints": tradeoff.milp_breakpoints(lo, hi)}
    return MilpResult(
        input_sha256=inp.sha256,
        solver={"name": report.name, "version": report.version, "options": dict(report.options)},
        status=cert["status"],
        proof=cert["proof"],
        programs=tuple(p.id for p in inp.programs),
        kinds=tuple(p.kind for p in inp.programs),
        rows=labels,
        report=report_to_json(report),
        incumbent_value=value,
        x_exact=tuple(inc["x"]) if verified_inc else None,
        relaxation_bound=_neg(cert["lower_bound"]),
        relaxation_bound_source=cert["lower_bound_source"],
        certified_gap=cert["certified_gap"],
        solver_claims=claims,
        sensitivity=sens,
        tradeoff=trade,
        certificate=cert,
        bb_tree=tree,
        vipr_sha256=vipr_sha,
        vipr_check=vipr_status,
        vipr_checker=vipr_who,
    )


def export_vipr_text(inp: BudgetInput, result: dict[str, Any]) -> str | None:
    """Rebuild the VIPR text from IN and a result's tree; ``None`` when VIPR was not produced."""
    if result.get("vipr_sha256") is None or result.get("bb_tree") is None:
        return None
    problem, _ = inp.lower()
    incumbent = None if result.get("status") != "proven_optimal" else result.get("x_exact")
    if incumbent is not None:
        incumbent = [Fraction(v) if not isinstance(v, Fraction) else v for v in incumbent]
        # Result stores benefit-form x; VIPR uses the checker's point (same x, min objective).
    return vipr.export_vipr(problem, inp.integer, list(result["programs"]), result["bb_tree"],
                            incumbent=incumbent)


def checker_inputs_from_json(out: Any) -> tuple[exact_bb.Settings, tuple[dict | None, ...]]:
    """The B&B settings and trees recorded in a result: what ``verify`` checks instead of searching."""
    cert = out.get("certificate") if isinstance(out, dict) else None
    if not isinstance(cert, dict):
        raise InputError("result.certificate: malformed")
    try:
        bb = exact_bb.Settings.from_json(cert.get("exact_bb"))
    except ValueError as e:
        raise InputError(f"result.certificate.{e}") from None
    trees = [out.get("bb_tree")]
    tr = out.get("tradeoff")
    if isinstance(tr, dict) and isinstance(tr.get("points"), list):
        trees += [pt.get("bb_tree") if isinstance(pt, dict) else None for pt in tr["points"]]
    return bb, tuple(trees)


def milp_report_from_json(out: Any) -> tuple[MilpReport, tuple[MilpReport, ...] | None]:
    if not isinstance(out, dict):
        raise InputError("result: expected an object")
    if out.get("schema_version") != RESULT_SCHEMA_VERSION:
        raise InputError(f"result.schema_version: expected {RESULT_SCHEMA_VERSION!r}")
    if out.get("status") not in MILP_STATUSES:
        raise InputError("result.status: unknown")
    solver = _solver_block(out)
    claims = out.get("solver_claims")
    if not isinstance(claims, dict):
        raise InputError("result.solver_claims: malformed")
    report = _report_from_json(dict(out, solver_bound=claims.get("bound")), solver, "result")
    sweep = None
    tr = out.get("tradeoff")
    if tr is not None:
        if not isinstance(tr, dict) or not isinstance(tr.get("points"), list):
            raise InputError("result.tradeoff: malformed")
        sweep = tuple(_report_from_json((pt.get("report") if isinstance(pt, dict) else None) or {}, solver,
                                        f"result.tradeoff.points[{k}].report")
                      for k, pt in enumerate(tr["points"]))
    return report, sweep
