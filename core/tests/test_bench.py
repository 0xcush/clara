"""T2 and T3 generators: one hash per fixture, and a hand-edited hash is flagged."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[1]
REPO = CORE.parent
RUN = CORE / "bench" / "run.py"
COMPARE = CORE / "bench" / "compare.py"


def _load_run():
    spec = importlib.util.spec_from_file_location("bench_run", RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _py(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=REPO, capture_output=True, text=True)


@pytest.fixture(scope="module")
def two_fixtures(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench") / "two.json"
    proc = _py(sys.executable, str(RUN), "--runs", "2", "--out", str(out), "budget_small", "infeasible")
    assert proc.returncode == 0, proc.stderr
    return proc, json.loads(out.read_text(encoding="utf-8")), out


def test_run_two_fixtures(two_fixtures):
    proc, data, _out = two_fixtures
    assert "bench: 2 instances, 2 certified, 0 with more than one output hash" in proc.stdout
    plat = data["platform"]
    assert plat["machine"] and plat["platform"] and plat["python"]
    assert plat["numpy"] and plat["highspy"]
    rows = {row["name"]: row for row in data["instances"]}
    assert set(rows) == {"budget_small", "infeasible"}
    assert rows["budget_small"]["status"] == "optimal"
    assert rows["budget_small"]["verified"] is True
    assert rows["budget_small"]["n_hashes"] == 1
    assert len(rows["budget_small"]["hashes"]) == 1
    assert rows["budget_small"]["n_solves"] == 3
    assert rows["infeasible"]["status"] == "infeasible"
    assert rows["infeasible"]["verified"] is True
    assert rows["infeasible"]["n_hashes"] == 1
    assert rows["infeasible"]["n_solves"] == 3
    assert "`budget_small`" in proc.stdout and "`infeasible`" in proc.stdout
    tex = _load_run().render_latex(data)
    assert r"\begin{tabular}" in tex
    assert r"budget\_small" in tex


def test_compare_flags_edited_hash(two_fixtures, tmp_path):
    _proc, data, path = two_fixtures
    edited = json.loads(json.dumps(data))
    edited["platform"]["machine"] = "edited-machine"
    row = next(r for r in edited["instances"] if r["name"] == "budget_small")
    row["hashes"] = ["0" * 64]
    other = tmp_path / "edited.json"
    other.write_text(json.dumps(edited), encoding="utf-8")

    proc = _py(sys.executable, str(COMPARE), str(path), str(other))
    assert proc.returncode == 1, proc.stdout
    assert "differ: budget_small" in proc.stdout
    assert "differ: infeasible" not in proc.stdout
    row_line = next(line for line in proc.stdout.splitlines() if line.startswith("| `budget_small`"))
    assert row_line.endswith("| no |")

    same = _py(sys.executable, str(COMPARE), str(path), str(path))
    assert same.returncode == 0, same.stdout
    assert "compare: 2 instances, 0 differ" in same.stdout

    latex = _py(sys.executable, str(COMPARE), "--latex", str(path), str(other))
    assert latex.returncode == 1
    assert r"\begin{tabular}" in latex.stdout
    assert r"budget\_small" in latex.stdout
    assert "differ: budget_small" in latex.stdout


def test_exit_rule_ignores_a_non_optimal_unverified_status():
    mod = _load_run()
    assert mod.problems([{"name": "x", "status": "optimal", "verified": False, "n_hashes": 1}])
    assert mod.problems([{"name": "x", "status": "proven_optimal", "verified": False, "n_hashes": 1}])
    assert mod.problems([{"name": "x", "status": "optimal", "verified": True, "n_hashes": 2}])
    assert mod.problems([{"name": "x", "status": "infeasible_unverified", "verified": False, "n_hashes": 1}]) == []
    assert mod.problems([{"name": "x", "status": "incumbent_not_optimal", "verified": False, "n_hashes": 1}]) == []
