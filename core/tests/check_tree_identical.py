"""Solve the knapsack fixture with exact B&B and print its tree_sha256.

    uv run --project core [--python 3.11] python core/tests/check_tree_identical.py [--dump TREE.json]

The hash must not depend on the run or the interpreter (CPython 3.11 and 3.12 are supported).
"""

import argparse
import sys
from pathlib import Path

from clara_core import canonical
from clara_core.lp.solve import solve_document

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "milp_bb_knapsack.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", help="also write the canonical tree bytes here")
    args = ap.parse_args()
    out = solve_document(canonical.loads(FIXTURE.read_bytes()))
    bb = out["certificate"]["exact_bb"]
    if bb["status"] != "completed" or bb["tree_sha256"] != canonical.sha256(out["bb_tree"]):
        print(f"exact B&B did not complete: {bb['status']} {bb['reason']}", file=sys.stderr)
        return 1
    if args.dump:
        Path(args.dump).write_bytes(canonical.dumps(out["bb_tree"]))
    print(bb["tree_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
