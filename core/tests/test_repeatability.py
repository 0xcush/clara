"""Byte-identical output across 3 runs at each of HiGHS threads 1 and 4, each run a fresh subprocess.

The thread count is recorded (``lp.threads``, ``mip.threads``), so outputs for the two settings differ in
exactly those fields and the hashes over them. An instance whose output depended on the thread count in any
other way would be listed in THREAD_DEPENDENT with the observed difference and its case marked xfail.
None has so far.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import FIXTURES

from clara_core import canonical

CORE = Path(__file__).resolve().parents[1]
THREAD_DEPENDENT: dict[str, str] = {}
GENERATED = ["milp_stress"]
# appraisal_*.json is not a budget instance; the thread runs solve the budget fixtures only.
CASES = sorted(p.stem for p in FIXTURES.glob("*.json") if not p.stem.startswith("appraisal_")) + GENERATED


def _stress_doc() -> dict:
    """40 mixed programs, 4 groups and a sweep, from a fixed linear congruential sequence."""
    state = [12345]

    def draw(k: int) -> int:
        state[0] = (1103515245 * state[0] + 12345) % 2**31
        return state[0] % k

    kinds = ["continuous", "integer", "binary"]
    programs = []
    for j in range(40):
        kind = kinds[draw(3)]
        p = {"id": f"p{j:02d}", "kind": kind, "benefit": str(5 + draw(40)), "cost": str(3 + draw(17))}
        if kind != "binary":
            p["hi"] = str(1 + draw(4))
        programs.append(p)
    groups = [{"id": f"g{g}", "programs": [f"p{j:02d}" for j in range(g, 40, 4)], "cap": str(60 + draw(40))}
              for g in range(4)]
    return {"schema_version": "clara.core.lp.budget/1", "budget": "180", "budget_sweep": ["90", "180", "270"],
            "programs": programs, "groups": groups}


def _path(name: str, tmp_path: Path) -> Path:
    if name in GENERATED:
        path = tmp_path / f"{name}.json"
        path.write_bytes(canonical.dumps(_stress_doc()))
        return path
    return FIXTURES / f"{name}.json"


def _param(name: str):
    if name in THREAD_DEPENDENT:
        return pytest.param(name, marks=pytest.mark.xfail(reason=THREAD_DEPENDENT[name], strict=True))
    return name


@pytest.mark.parametrize("name", [_param(n) for n in CASES])
def test_repeatability_runs_and_threads(name, tmp_path):
    path = _path(name, tmp_path)
    outputs = {}
    for threads in (1, 4):
        for run in range(3):
            env = dict(os.environ, PYTHONHASHSEED=str(run))
            proc = subprocess.run(
                [sys.executable, "-m", "clara_core.lp", "solve", str(path), "--threads", str(threads)],
                cwd=CORE, env=env, capture_output=True, check=True,
            )
            outputs[(threads, run)] = proc.stdout
    for threads in (1, 4):
        runs = {outputs[(threads, run)] for run in range(3)}
        assert len(runs) == 1, f"threads={threads}: runs differ"
    one, four = canonical.loads(outputs[(1, 0)]), canonical.loads(outputs[(4, 0)])
    thread_keys = sorted(k for k in one["solver"]["options"] if k.endswith(".threads"))
    assert thread_keys and all(one["solver"]["options"][k] == "1" for k in thread_keys)
    assert all(four["solver"]["options"][k] == "4" for k in thread_keys)
    assert one["output_sha256"] != four["output_sha256"]
    # Setting the recorded thread count back to 1 and rehashing must give the threads=1 bytes exactly.
    four["solver"]["options"].update({k: "1" for k in thread_keys})
    assert canonical.dumps(canonical.with_hashes(four)) + b"\n" == outputs[(1, 0)]
