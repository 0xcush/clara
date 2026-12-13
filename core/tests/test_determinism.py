import os
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import FIXTURES, load_fixture

from clara_core import canonical
from clara_core.lp.solve import solve_document

CORE = Path(__file__).resolve().parents[1]
# appraisal_*.json is not a budget instance; this suite solves every other fixture as one.
NAMES = sorted(p.stem for p in FIXTURES.glob("*.json") if not p.stem.startswith("appraisal_"))


@pytest.mark.parametrize("name", NAMES)
def test_determinism_in_process(name):
    a = canonical.dumps(solve_document(load_fixture(name)))
    b = canonical.dumps(solve_document(load_fixture(name)))
    assert a == b


@pytest.mark.parametrize("name", NAMES)
def test_determinism_fresh_subprocess(name):
    expected = canonical.dumps(solve_document(load_fixture(name))) + b"\n"
    for seed in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, "-m", "clara_core.lp", "solve", str(FIXTURES / f"{name}.json")],
            cwd=CORE, env=env, capture_output=True, check=True,
        )
        assert proc.stdout == expected


def test_determinism_verify_cli_roundtrip(tmp_path):
    for name in NAMES:
        out = tmp_path / f"{name}.out.json"
        out.write_bytes(canonical.dumps(solve_document(load_fixture(name))))
        proc = subprocess.run(
            [sys.executable, "-m", "clara_core.lp", "verify", str(FIXTURES / f"{name}.json"), str(out)],
            cwd=CORE, capture_output=True,
        )
        assert proc.returncode == 0, proc.stdout


# output_sha256 per fixture with highspy 1.15.1 and numpy 2.4.6, the same under CPython 3.11 and 3.12. A change
# here is a change in output bytes: regenerate only on purpose, and say why in the commit.
EXPECTED_OUTPUT_SHA256 = {
    "budget_bounds": "fc7bc2598e4ec2bee9c4cfae46a7162adf2bade759e42b342ca4d4f0c576cf57",
    "budget_groups": "a5a40be1a603b1c29d868f3698b52cf89a3dd8d2c38e261cccd7ef0dff0a761f",
    "budget_small": "27afb380dff7f1017245704be8ffa5d8cdb462aec4c506121e7649de6a2cdd38",
    "degenerate": "523cff0b25955e9588e867aee9ef9c50ff1017a0087309246652b1e4c28efc40",
    "infeasible": "e92059413047612a1a97add97219b4baf0214d7daaba2694b8d0d1b11ac140c9",
    "lp_ranging": "ca303558d29d1132dd5717cd292f897522342251e599c8839dfd959e966e959f",
    "milp_bb_group": "ff71b1880365d857eb8bd5b84df6f917276dd0f6ae892737ee2fa474fcc0ba3d",
    "milp_bb_knapsack": "da251fe5c10d6d5d5639f13344065c316a7753c8704cc77e966559fc064c6688",
    "milp_gap": "95ce76565d01d8e077a935bab53e58456913c0acdaee1d727878dcc22889fa06",
    "milp_infeasible": "230718e0cd6824b8da50141c378c8a211a54027e8d029afc3f7c78efa4cab310",
    "milp_int_infeasible": "c8e0dbb1af674d4e6cc4e7315e1451bbde10265876658e5adf333629c896d02b",
    "milp_zero_gap": "5f44ff6ee2dd0a07b2886819f2212ae6fc5d6501d311ada6c162d8aa7c088586",
}


def test_determinism_pinned_output_hashes():
    assert set(EXPECTED_OUTPUT_SHA256) == set(NAMES)
    got = {name: solve_document(load_fixture(name))["output_sha256"] for name in NAMES}
    assert got == EXPECTED_OUTPUT_SHA256
