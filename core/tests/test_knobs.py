"""Every option handed to HiGHS, and every checker knob, is recorded in the output: receipts bind its hash."""

import subprocess
import sys
from pathlib import Path

import highspy
import pytest
from helpers import FIXTURES, load_fixture, with_sweep

from clara_core import canonical
from clara_core.lp.solve import option_str, solve_document
from clara_core.milp import exact_bb

CORE = Path(__file__).resolve().parents[1]
# Knobs required by name, per HiGHS instance kind.
REQUIRED = {"threads", "presolve", "random_seed", "time_limit", "primal_feasibility_tolerance",
            "dual_feasibility_tolerance"}
REQUIRED_MIP = REQUIRED | {"mip_rel_gap", "mip_abs_gap", "mip_feasibility_tolerance"}


@pytest.fixture
def handed(monkeypatch):
    """The option dict each HiGHS instance received, in creation order."""
    calls: list[dict] = []

    class Recording(highspy.Highs):
        def __init__(self):
            super().__init__()
            self.handed: dict = {}
            calls.append(self.handed)

        def setOptionValue(self, k, v):
            self.handed[k] = v
            return super().setOptionValue(k, v)

    monkeypatch.setattr(highspy, "Highs", Recording)
    return calls


def _recorded(out: dict, prefix: str) -> dict[str, str]:
    return {k[len(prefix):]: v for k, v in out["solver"]["options"].items() if k.startswith(prefix)}


CASES = [
    ("lp_ranging", None, 1, None),
    ("lp_ranging", [1, 6], 4, 30.0),
    ("milp_gap", None, 1, None),
    ("milp_bb_knapsack", [8, 12], 4, 12.5),
]


@pytest.mark.parametrize("name, sweep, threads, time_limit", CASES)
def test_knobs_every_highs_option_is_recorded(handed, name, sweep, threads, time_limit):
    doc = load_fixture(name)
    if sweep:
        doc = with_sweep(doc, sweep)
    out = solve_document(doc, threads=threads, time_limit=time_limit)
    lp, mip = _recorded(out, "lp."), _recorded(out, "mip.")
    assert set(out["solver"]["options"]) == {f"lp.{k}" for k in lp} | {f"mip.{k}" for k in mip}
    assert handed
    seen = set()
    for opts in handed:
        given = {k: option_str(v) for k, v in opts.items()}
        kind = "mip" if "mip_rel_gap" in opts else "lp"
        assert given == (mip if kind == "mip" else lp), kind
        seen.add(kind)
    assert seen == ({"lp", "mip"} if out["problem_class"] == "milp" else {"lp"})
    assert REQUIRED <= set(lp) and lp["threads"] == str(threads)
    if mip:
        assert REQUIRED_MIP <= set(mip) and mip["threads"] == str(threads)
        assert mip["time_limit"] == ("inf" if time_limit is None else canonical.float_str(time_limit))
        assert lp["time_limit"] == "inf"
    else:
        assert lp["time_limit"] == ("inf" if time_limit is None else canonical.float_str(time_limit))
    assert out["solver"]["version"] == highspy.Highs().version()


def test_knobs_exact_bb_settings_are_recorded():
    settings = exact_bb.Settings(enabled=True, node_cap=123, max_integer_columns=7, node_pivot_cap=456)
    out = canonical.loads(canonical.dumps(solve_document(load_fixture("milp_bb_knapsack"), bb=settings)))
    bb = out["certificate"]["exact_bb"]
    assert (bb["enabled"], bb["node_cap"], bb["max_integer_columns"], bb["node_pivot_cap"]) == (True, "123", "7", "456")
    assert out["bb_tree"]["rules"]["node_pivot_cap"] == "456"
    assert exact_bb.Settings.from_json(bb) == settings


def test_knobs_cli_flags_are_recorded(tmp_path):
    path = FIXTURES / "milp_bb_knapsack.json"
    proc = subprocess.run(
        [sys.executable, "-m", "clara_core.lp", "solve", str(path), "--threads", "4", "--time-limit", "30",
         "--exact-bb", "off", "--bb-node-cap", "77", "--bb-pivot-cap", "88"],
        cwd=CORE, capture_output=True, check=True,
    )
    out = canonical.loads(proc.stdout)
    opts = out["solver"]["options"]
    assert (opts["lp.threads"], opts["mip.threads"], opts["mip.time_limit"]) == ("4", "4", "30.0")
    bb = out["certificate"]["exact_bb"]
    assert (bb["enabled"], bb["node_cap"], bb["node_pivot_cap"], bb["status"]) == (False, "77", "88", "off")
    assert out["status"] == "measured_gap"
    result = tmp_path / "out.json"
    result.write_bytes(proc.stdout)
    verify = subprocess.run([sys.executable, "-m", "clara_core.lp", "verify", str(path), str(result)],
                            cwd=CORE, capture_output=True)
    assert verify.returncode == 0, verify.stdout
