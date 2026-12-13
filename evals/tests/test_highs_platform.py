"""The HiGHS floats core hashes must be the x86_64 ones in this project's environment too.

Build variables are a per-project uv setting, so each project that resolves highspy can end up with its own build;
this copy of the two clara_core pins in training/tests/test_highs_platform.py makes this suite fail on a fused one.
A highspy compiled with GCC's default `-ffp-contract=fast` (the manylinux aarch64 wheel) reports
`-0x1.fdea3d70a3d71p+11` for the floor row's lower range of this document instead of `-0x1.fdea3d70a3d70p+11`.
The pins are x86_64 values; never re-pin them. Why and the fix: core/README.md, "HiGHS on aarch64".
"""

import json

from clara_core import canonical
from clara_core.lp.solve import solve_document

DOC = {
    "budget": "5999",
    "budget_sweep": ["4799", "5999", "7199"],
    "groups": [{"cap": "1620", "id": "water", "programs": ["water_connections"]},
               {"floor": "840", "id": "infrastructure", "programs": ["rural_roads", "street_lighting"]}],
    "programs": [{"benefit": "120.73", "cost": "104.98", "hi": "24", "id": "water_connections"},
                 {"benefit": "112.30", "cost": "47.99", "hi": "35", "id": "rural_roads"},
                 {"benefit": "161.40", "cost": "73.70", "hi": "35", "id": "street_lighting"},
                 {"benefit": "353.94", "cost": "119.98", "hi": "16", "id": "cash_transfers"},
                 {"benefit": "165.11", "cost": "56.35", "hi": "33", "id": "childcare"}],
    "schema_version": "clara.core.lp.budget/1",
}


def core_solve(doc: dict) -> dict:
    return json.loads(canonical.dumps(solve_document(doc)))


def test_highs_ranging_is_unfused():
    got = float(core_solve(DOC)["solver_ranging"]["row_bound_dn"][2]).hex()
    assert got == "-0x1.fdea3d70a3d70p+11", (
        f"HiGHS reported {got}: this highspy build fuses multiply-adds, so core hashes will not match the "
        "x86_64 pins; use a highspy built with -ffp-contract=off")


def test_budget_output_hash_is_the_x86_64_one():
    assert core_solve(DOC)["output_sha256"] == "1a48796fe024eb039cb2bc5bf925f69f4c1b99efad760e336b65ca1f463a3e7d"
