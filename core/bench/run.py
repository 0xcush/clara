"""T2 certificate table, and the per-machine record T3 compares.

The instance set is the determinism suite: every ``tests/fixtures/*.json`` except
``appraisal_*``, solved with ``solve_document``. K in-process solves plus one fresh
subprocess, matching ``tests/test_determinism.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

from clara_core import canonical

CORE = Path(__file__).resolve().parents[1]
REPO = CORE.parent
FIXTURES = CORE / "tests" / "fixtures"

# Statuses that assert optimality. An unverified certificate with one of these fails the run.
OPTIMAL_STATUSES = frozenset({"optimal", "proven_optimal"})

_RESIDUAL_KEYS = (
    "primal_violation",
    "dual_violation",
    "stationarity_residual",
    "complementarity",
    "duality_gap",
)


def instance_paths() -> dict[str, Path]:
    """Same filter as ``tests/test_determinism.py``."""
    return {p.stem: p for p in sorted(FIXTURES.glob("*.json")) if not p.stem.startswith("appraisal_")}


def _plain(v: Any) -> Any:
    if isinstance(v, Fraction):
        return canonical.fraction_str(v)
    if isinstance(v, bool) or v is None or isinstance(v, (str, int, float)):
        return v
    raise TypeError(f"cannot record {type(v).__name__}")


def _check_record(cert: Any) -> dict | None:
    """Residuals of the strongest check that passed.

    The tolerance record is the solver floats taken as exact rationals, so a gap the
    exact check proved to be 0 can still print as a long dyadic. The exact record is
    the one the certificate's mode names.
    """
    if not isinstance(cert, dict):
        return None
    exact = cert.get("exact")
    if isinstance(exact, dict) and exact.get("passed") and "duality_gap" in exact:
        return exact
    tolerance = cert.get("tolerance")
    if isinstance(tolerance, dict) and "duality_gap" in tolerance:
        return tolerance
    if isinstance(exact, dict) and "duality_gap" in exact:
        return exact
    return None


def _residuals(cert: Any) -> dict[str, str] | None:
    source = _check_record(cert)
    if source is None:
        return None
    return {k: _plain(source[k]) for k in _RESIDUAL_KEYS if k in source}


def summarise(name: str, result: dict, hashes: list[str], times_ms: list[float]) -> dict:
    """One instance row. Gap and bound keys are present only when the result has them."""
    cert = result.get("certificate") or {}
    problem_class = result["problem_class"]
    distinct = sorted(set(hashes))
    row: dict[str, Any] = {
        "name": name,
        "problem_class": problem_class,
        "n": len(result.get("programs") or []),
        "m": len(result.get("rows") or []),
        "status": result.get("status"),
        "verified": bool(cert.get("verified")),
        "hashes": distinct,
        "n_hashes": len(distinct),
        "n_solves": len(hashes),
        "solve_ms_median": round(statistics.median(times_ms), 3),
    }
    if problem_class == "milp":
        row["proof"] = result.get("proof")
        row["certified_gap"] = _plain(result.get("certified_gap"))
        row["relaxation_bound"] = _plain(result.get("relaxation_bound"))
        claims = result.get("solver_claims") or {}
        if "gap" in claims:
            row["solver_gap"] = _plain(claims.get("gap"))
        if "bound" in claims:
            row["solver_bound"] = _plain(claims.get("bound"))
        if result.get("incumbent_value") is not None:
            row["incumbent_value"] = _plain(result["incumbent_value"])
        relaxation = cert.get("relaxation")
        residuals = _residuals(relaxation)
        if residuals is not None:
            row["residuals"] = residuals
        elif isinstance(relaxation, dict):
            farkas = relaxation.get("farkas")
            if isinstance(farkas, dict) and "margin" in farkas:
                row["farkas_margin"] = _plain(farkas["margin"])
        incumbent = cert.get("incumbent")
        if isinstance(incumbent, dict) and incumbent.get("primal_violation") is not None:
            row["incumbent_primal_violation"] = _plain(incumbent["primal_violation"])
    else:
        row["mode"] = cert.get("mode")
        residuals = _residuals(cert)
        if residuals is not None:
            row["residuals"] = residuals
            row["duality_gap"] = residuals["duality_gap"]
        source = _check_record(cert)
        if source is not None and "dual_objective" in source:
            row["dual_objective"] = _plain(source["dual_objective"])
        if result.get("objective_exact") is not None:
            row["objective_exact"] = _plain(result["objective_exact"])
        farkas = cert.get("farkas")
        if isinstance(farkas, dict) and "margin" in farkas:
            row["farkas_margin"] = _plain(farkas["margin"])
    return row


def problems(instances: list[dict]) -> list[str]:
    """Reasons to exit non-zero: more than one hash, or an optimality claim that did not verify."""
    found = []
    for row in instances:
        if row["n_hashes"] != 1:
            found.append(f"{row['name']}: {row['n_hashes']} distinct output hashes")
        if row["status"] in OPTIMAL_STATUSES and not row["verified"]:
            found.append(f"{row['name']}: status {row['status']} with an unverified certificate")
    return found


def summary_line(report: dict) -> str:
    rows = report["instances"]
    certified = sum(1 for row in rows if row["verified"])
    multi = sum(1 for row in rows if row["n_hashes"] != 1)
    return f"bench: {len(rows)} instances, {certified} certified, {multi} with more than one output hash"


def _cell(v: Any) -> str:
    if v is None or v == "":
        return "-"
    return str(v)


def _gap(row: dict) -> str:
    if row["problem_class"] == "milp":
        return _cell(row.get("certified_gap"))
    if "duality_gap" in row:
        return _cell(row["duality_gap"])
    return "-"


def _bound(row: dict) -> str:
    if row["problem_class"] == "milp":
        return _cell(row.get("relaxation_bound"))
    return _cell(row.get("dual_objective"))


def _verdict(row: dict) -> str:
    word = "verified" if row["verified"] else "unverified"
    how = row.get("proof") if row["problem_class"] == "milp" else row.get("mode")
    if how:
        return f"{word} ({how})"
    return word


def _residual_cell(row: dict) -> str:
    residuals = row.get("residuals")
    if isinstance(residuals, dict):
        keys = ("primal_violation", "dual_violation", "duality_gap")
        return ", ".join(_cell(residuals.get(k)) for k in keys)
    if "farkas_margin" in row:
        return f"farkas {_cell(row['farkas_margin'])}"
    return "-"


def _platform_line(block: dict) -> str:
    git = block.get("git") or "-"
    if isinstance(git, str) and len(git) > 12:
        git = git[:12]
    return (
        f"{block.get('machine', '-')}, {block.get('platform', '-')}, "
        f"Python {block.get('python', '-')}, numpy {block.get('numpy', '-')}, "
        f"highspy {block.get('highspy', '-')}, git {git}"
    )


def render_markdown(report: dict) -> str:
    """T2. Residuals are primal violation, dual violation, duality gap."""
    head = (
        "T2. LP/MILP certificates. "
        + _platform_line(report["platform"])
        + ". Gap is the duality gap (minimisation form) for an LP and certified_gap (benefit) for a MILP; "
        "bound is the dual objective or the relaxation bound. Residuals are primal, dual, duality gap "
        "of the strongest check that passed (the relaxation's, for a MILP); an infeasible LP shows its Farkas margin. "
        f"solve ms is the median of {report['runs']} in-process solves."
    )
    cols = ("instance", "class", "n", "m", "status", "verdict", "gap", "bound", "residuals", "ms", "hashes")
    lines = [head, "", "| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in report["instances"]:
        cells = (
            f"`{row['name']}`",
            row["problem_class"],
            str(row["n"]),
            str(row["m"]),
            _cell(row["status"]),
            _verdict(row),
            _gap(row),
            _bound(row),
            _residual_cell(row),
            f"{row['solve_ms_median']:.3f}",
            str(row["n_hashes"]),
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _tex(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def render_latex(report: dict) -> str:
    """T2 as a self-contained tabular. The summary line is printed after it, not inside it."""
    lines = [
        "% T2 LP/MILP certificate results. residuals: primal, dual, duality gap.",
        r"\begin{tabular}{llrrllllllr}",
        r"\hline",
        r"instance & class & $n$ & $m$ & status & verdict & gap & bound & residuals & ms & hashes \\",
        r"\hline",
    ]
    for row in report["instances"]:
        cells = [
            _tex(row["name"]),
            _tex(row["problem_class"]),
            str(row["n"]),
            str(row["m"]),
            _tex(_cell(row["status"])),
            _tex(_verdict(row)),
            _tex(_gap(row)),
            _tex(_bound(row)),
            _tex(_residual_cell(row)),
            f"{row['solve_ms_median']:.3f}",
            str(row["n_hashes"]),
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def git_commit(repo: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
        return None
    return sha


def platform_block() -> dict[str, Any]:
    import highspy
    import numpy

    return {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "highspy": highspy.Highs().version(),
        "git": git_commit(REPO),
    }


def _solve_subprocess(path: Path) -> str:
    """One fresh interpreter. The hash seed is pinned; the determinism suite checks both seeds."""
    env = dict(os.environ, PYTHONHASHSEED="0")
    proc = subprocess.run(
        [sys.executable, "-m", "clara_core.lp", "solve", str(path)],
        cwd=CORE, env=env, capture_output=True, check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"subprocess solve {path.name} exited {proc.returncode}: {err}")
    return canonical.loads(proc.stdout)["output_sha256"]


def run_suite(names: list[str], runs: int) -> dict:
    from clara_core.lp.solve import solve_document

    paths = instance_paths()
    rows = []
    for name in names:
        path = paths[name]
        doc = canonical.loads(path.read_bytes())
        hashes: list[str] = []
        times: list[float] = []
        result: dict | None = None
        for _ in range(runs):
            t0 = time.perf_counter()
            result = solve_document(doc)
            times.append((time.perf_counter() - t0) * 1000.0)
            hashes.append(result["output_sha256"])
        hashes.append(_solve_subprocess(path))
        assert result is not None
        rows.append(summarise(name, result, hashes, times))
    return {"runs": runs, "platform": platform_block(), "instances": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T2 certificate table and the per-machine determinism record.")
    ap.add_argument("--runs", type=int, default=5, help="in-process solves per instance (default 5)")
    ap.add_argument("--out", type=Path, help="write the JSON record here")
    ap.add_argument("--latex", action="store_true", help="print the T2 table as LaTeX")
    ap.add_argument("instances", nargs="*", help="fixture stems; default is the determinism suite")
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs must be >= 1")
    available = instance_paths()
    names = args.instances or sorted(available)
    unknown = [n for n in names if n not in available]
    if unknown:
        print(f"bench: unknown instance(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    # Stable order, the same order as the determinism suite, whatever order the names were given.
    names = sorted(names)
    try:
        report = run_suite(names, args.runs)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as e:
        print(f"bench: {e}", file=sys.stderr)
        return 2
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table = render_latex(report) if args.latex else render_markdown(report)
    print(table)
    print(summary_line(report))
    failed = problems(report["instances"])
    for line in failed:
        print(f"bench: {line}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
