"""The HiGHS floats a budget item hashes must be the x86_64 ones on every platform.

`core_solve` records HiGHS's reported floats (x, duals, reduced costs, ranging) and `output_sha256` /
`certificate_sha256` cover them, so the core citations in every budget item depend on their last bit. The
manylinux aarch64 highspy 1.15.1 wheel is compiled with GCC's default `-ffp-contract=fast` and fuses
`a*b+c` into `fmadd` (2,989 fused instructions in its libhighs; the x86_64 wheel has none), which moves
some results by an ulp. The same sdist built on aarch64 with `-ffp-contract=off` reproduces the x86_64
bytes. This document is the first budget item of the fixture dev split; a fused build reports
`-0x1.fdea3d70a3d71p+11` for the floor row's lower range instead of `-0x1.fdea3d70a3d70p+11`.

The pins are x86_64 values. core/tests and evals/tests carry the same two clara_core pins, so each project that
resolves highspy checks its own build.
"""

import json

import pytest
from clara_core import canonical
from clara_core.lp.solve import solve_document


def core_solve(doc: dict) -> dict:
    return json.loads(canonical.dumps(solve_document(doc)))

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


def test_highs_ranging_is_unfused():
    r = core_solve(DOC)
    got = float(r["solver_ranging"]["row_bound_dn"][2]).hex()
    assert got == "-0x1.fdea3d70a3d70p+11", (
        f"HiGHS reported {got}: this highspy build fuses multiply-adds, so budget items will not match the "
        "x86_64 pins; use a highspy built with -ffp-contract=off")


def test_budget_output_hash_is_the_x86_64_one():
    r = core_solve(DOC)
    assert r["output_sha256"] == "1a48796fe024eb039cb2bc5bf925f69f4c1b99efad760e336b65ca1f463a3e7d"


def test_training_records_the_same_result():
    tools = pytest.importorskip("clara_train.tools")
    assert tools.core_solve(DOC) == core_solve(DOC)
