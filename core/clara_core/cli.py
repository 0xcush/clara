"""``clara-core``: budget solve/verify, project appraisal, and tax-transfer microsimulation.

``python -m clara_core.lp`` and ``python -m clara_core.cli`` both enter here.
``appraise`` and ``verify-appraisal`` re-derive NPV, BCR, payback and IRR.
``microsim`` and ``verify-microsim`` re-derive a static tax-benefit account.
The verifiers import no solver; ``verify-microsim`` does not call the producer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from clara_core import canonical
from clara_core.lp.schema import InputError, build_result, parse_budget, report_from_json
from clara_core.milp.schema import RESULT_SCHEMA_VERSION as MILP_RESULT
from clara_core.milp.exact_bb import DEFAULT_NODE_CAP, DEFAULT_NODE_PIVOT_CAP, Settings
from clara_core.milp.schema import build_milp_result, checker_inputs_from_json, milp_report_from_json


def _load(path: str):
    return canonical.loads(Path(path).read_bytes())


def verify_documents(doc, out) -> dict:
    """Rebuild the whole result from IN and the solver-reported fields of OUT; it must match byte for byte.

    For a MILP, the recorded branch-and-bound trees are checked rather than searched anew.
    """
    inp = parse_budget(doc)
    if isinstance(out, dict) and out.get("schema_version") == MILP_RESULT:
        bb, trees = checker_inputs_from_json(out)
        rebuilt = build_milp_result(inp, *milp_report_from_json(out), bb=bb, trees=trees).to_json()
        mode = None
    else:
        rebuilt = build_result(inp, *report_from_json(out)).to_json()
        mode = rebuilt["certificate"]["mode"]
    mismatch = sorted(k for k in set(rebuilt) | set(out) if canonical.dumps(rebuilt.get(k)) != canonical.dumps(out.get(k)))
    cert = rebuilt["certificate"]
    return {
        "verified": bool(cert["verified"]) and not mismatch,
        "problem_class": rebuilt["problem_class"],
        "status": rebuilt["status"],
        "mode": mode,
        "certificate_verified": cert["verified"],
        "mismatch": mismatch,
        "reason": cert["reason"],
        "input_sha256": inp.sha256,
    }


def _solve(args) -> int:
    from clara_core.lp.solve import solve_document
    from clara_core.lp.schema import parse_budget
    from clara_core.milp.schema import export_vipr_text

    bb = Settings(enabled=args.exact_bb == "on", node_cap=args.bb_node_cap, node_pivot_cap=args.bb_pivot_cap)
    doc = _load(args.input)
    out = solve_document(doc, threads=args.threads, time_limit=args.time_limit,
                         mip_rel_gap=args.mip_rel_gap, mip_abs_gap=args.mip_abs_gap, bb=bb)
    if args.vipr is not None:
        text = export_vipr_text(parse_budget(doc), out)
        if text is None:
            print("error: no VIPR certificate for this result "
                  f"({out.get('vipr_check', 'not a MILP')})", file=sys.stderr)
            return 1
        Path(args.vipr).write_text(text)
    sys.stdout.buffer.write(canonical.dumps(out) + b"\n")
    return 0


def _verify(args) -> int:
    summary = verify_documents(_load(args.input), _load(args.output))
    sys.stdout.buffer.write(canonical.dumps(summary) + b"\n")
    return 0 if summary["verified"] else 2


def _appraise(args) -> int:
    from clara_core.appraisal import appraise

    data = canonical.dumps(appraise(_load(args.input))) + b"\n"
    if args.output:
        Path(args.output).write_bytes(data)
    sys.stdout.buffer.write(data)
    return 0


def _verify_appraisal(args) -> int:
    from clara_core.appraisal import verify_appraisal

    summary = verify_appraisal(_load(args.input), _load(args.output))
    sys.stdout.buffer.write(canonical.dumps(summary) + b"\n")
    return 0 if summary["verified"] else 2


def _microsim(args) -> int:
    from clara_core.microsim import microsim

    data = canonical.dumps(microsim(_load(args.input))) + b"\n"
    if args.output:
        Path(args.output).write_bytes(data)
    sys.stdout.buffer.write(data)
    return 0


def _verify_microsim(args) -> int:
    from clara_core.microsim import verify_microsim

    summary = verify_microsim(_load(args.input), _load(args.output))
    sys.stdout.buffer.write(canonical.dumps(summary) + b"\n")
    return 0 if summary["verified"] else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="clara-core")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solve", help="solve a budget instance; prints the result with its certificate")
    s.add_argument("input")
    s.add_argument("--threads", type=int, default=1, help="HiGHS threads (recorded)")
    s.add_argument("--time-limit", type=float, default=None, help="HiGHS time limit in seconds (recorded)")
    s.add_argument("--exact-bb", choices=("on", "off"), default="on",
                   help="exact branch-and-bound in the MILP checker (recorded)")
    s.add_argument("--bb-node-cap", type=int, default=DEFAULT_NODE_CAP, help="exact B&B node cap (recorded)")
    s.add_argument("--bb-pivot-cap", type=int, default=DEFAULT_NODE_PIVOT_CAP,
                   help="exact B&B simplex iterations per node LP (recorded)")
    s.add_argument("--mip-rel-gap", type=float, default=None,
                   help="HiGHS mip_rel_gap (recorded; nonzero labels the solve heuristic unless certified)")
    s.add_argument("--mip-abs-gap", type=float, default=None,
                   help="HiGHS mip_abs_gap (recorded; nonzero labels the solve heuristic unless certified)")
    s.add_argument("--vipr", metavar="OUT.vipr", default=None,
                   help="write a VIPR 1.1 certificate from a completed exact B&B tree")
    s.set_defaults(fn=_solve)
    v = sub.add_parser("verify", help="re-derive the result from IN and OUT; exit 0 only if verified")
    v.add_argument("input")
    v.add_argument("output")
    v.set_defaults(fn=_verify)
    a = sub.add_parser("appraise", help="NPV, BCR, payback and IRR; with select, an NPV-maximising subset")
    a.add_argument("input")
    a.add_argument("-o", "--output", help="also write the canonical result here")
    a.set_defaults(fn=_appraise)
    va = sub.add_parser("verify-appraisal", help="re-derive an appraisal; exit 0 only if it verifies")
    va.add_argument("input")
    va.add_argument("output")
    va.set_defaults(fn=_verify_appraisal)
    m = sub.add_parser("microsim", help="static tax-transfer microsimulation; prints the canonical result")
    m.add_argument("input")
    m.add_argument("-o", "--output", help="also write the canonical result here")
    m.set_defaults(fn=_microsim)
    vm = sub.add_parser("verify-microsim", help="re-derive a microsimulation; exit 0 only if it verifies")
    vm.add_argument("input")
    vm.add_argument("output")
    vm.set_defaults(fn=_verify_microsim)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except (InputError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
