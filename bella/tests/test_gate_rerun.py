"""A suite whose only failures are hang guards reruns those tests once, alone, at the 4x maximum (testbed, Nov 2026:
sw4 and sw8 lost an A100 hour each to lora.py subprocesses past their T(300) guards under other users' load, nothing
wrong). Any other failure, an error, a skip, more than RERUN_MAX timeouts or a failed rerun refuses as before
(RUN_CONTRACT.md, "Time scale"). gate.run is driven in process with the calibration and the bundle check stubbed and
pytest replaced by a stub that writes a synthetic JUnit report; the last tests run a real pytest on a stub suite."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import bella_testlib as lib

sys.path.insert(0, str(lib.BELLA))
import gate  # noqa: E402
import heartbeat  # noqa: E402

STUB = """import os
import subprocess
import sys

import pytest


@pytest.mark.contract
def test_holds():
    pass


@pytest.mark.contract
@pytest.mark.parametrize("case", ["403", "network"])
def test_slow(case):
    # A guard that trips unless the gate's rerun scale reaches it, as a lora.py subprocess under load does.
    if os.environ.get("BELLA_TEST_TIME_SCALE") != "4.00" or os.environ.get("STUB_ALWAYS_SLOW"):
        subprocess.run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.2)


@pytest.mark.contract
def test_other():
    pass
"""
DOC = """# stub contract

| # | Clause | Enforced by | Status |
|---|---|---|---|
| R1 | stub | `tests/test_stub.py::test_holds`, `tests/test_stub.py::test_slow` | enforced |
"""
TIMEOUT = "subprocess.TimeoutExpired: Command '[&apos;python&apos;, &apos;lora.py&apos;]' timed out after 300.0 seconds"
WAIT = "AssertionError: timed out waiting for &apos;step 3&apos;:&#10;hb lora"
ASSERT = "AssertionError: assert 1 == 2"
SLOW = ["tests/test_stub.py::test_slow[403]", "tests/test_stub.py::test_slow[network]"]


def bundle_dir(tmp_path: Path) -> Path:
    bundle = tmp_path / "bundle"
    (bundle / "tests").mkdir(parents=True)
    (bundle / "RUN_CONTRACT.md").write_text(DOC)
    (bundle / "tests" / "test_stub.py").write_text(STUB)
    return bundle


def case(nid: str, outcome: str = "pass", message: str = "") -> str:
    path, _, name = nid.partition("::")
    cls = path.removesuffix(".py").replace("/", ".")
    body = {"pass": "", "fail": f'<failure message="{message}">tb</failure>',
            "error": f'<error message="{message}">tb</error>',
            "skip": '<skipped type="pytest.skip" message="skipped"/>'}[outcome]
    return f'<testcase classname="{cls}" name="{name}">{body}</testcase>'


def report(cases: list[str]) -> str:
    n = {k: sum(f"<{k}" in c for c in cases) for k in ("failure", "error", "skipped")}
    return (f'<testsuites><testsuite name="pytest" tests="{len(cases)}" failures="{n["failure"]}" '
            f'errors="{n["error"]}" skipped="{n["skipped"]}">{"".join(cases)}</testsuite></testsuites>')


BASE = [case("tests/test_stub.py::test_holds"), case("tests/test_stub.py::test_other")]


def run_gate(tmp_path, monkeypatch, runs: list[tuple[int, list[str]]]) -> dict:
    """gate.run on the stub bundle; the n-th pytest call writes runs[n]'s cases as its JUnit report and exits with its
    code. Returns the calls (argv, env), the exit code and the job dir."""
    bundle = bundle_dir(tmp_path)
    seen: dict = {"calls": []}

    def suite(name, cmd, interval, phase="start", env=None):
        i = len(seen["calls"])
        seen["calls"].append((list(cmd), dict(env)))
        rc, cases = runs[i]
        Path(cmd[cmd.index("--junitxml") + 1]).write_text(report(cases))
        return rc

    monkeypatch.setattr(gate, "shipped_problems", lambda b: (0, []))
    monkeypatch.setattr(gate, "calibrate", lambda env: (1.5, 1.0, ""))
    monkeypatch.setattr(heartbeat, "run_with_heartbeat", suite)
    job_dir = tmp_path / "clara-t"
    job_dir.mkdir(mode=0o700)
    seen["rc"] = gate.run(bundle, job_dir, 60.0)
    seen["bundle"], seen["job_dir"] = bundle, job_dir
    return seen


def targets(cmd: list[str]) -> list[str]:
    return cmd[cmd.index("--basetemp") + 2:]


@pytest.mark.contract
@pytest.mark.parametrize("message", [TIMEOUT, WAIT], ids=["subprocess", "wait_for"])
def test_a_hang_guard_that_passes_on_rerun_passes_the_gate_with_the_rerun_line(tmp_path, monkeypatch, capsys,
                                                                               message):
    seen = run_gate(tmp_path, monkeypatch, [(1, BASE + [case(SLOW[0], "fail", message), case(SLOW[1])]),
                                            (0, [case(SLOW[0])])])
    out, err = capsys.readouterr()
    assert seen["rc"] == 0, err
    (first, first_env), (second, second_env) = seen["calls"]
    bundle = seen["bundle"]
    assert targets(first) == [str(bundle / "tests")]
    assert targets(second) == [f"{bundle / 'tests/test_stub.py'}::test_slow[403]"]
    # The suite's own options; only the report, basetemp and targets differ.
    assert first[:first.index("--junitxml")] == second[:second.index("--junitxml")]
    assert ["-m", "contract"] == second[second.index("pytest") + 1:second.index("pytest") + 3]
    assert Path(second[second.index("--basetemp") + 1]).is_relative_to(seen["job_dir"])
    assert first_env[gate.TIME_SCALE_ENV] == "1.50" and second_env[gate.TIME_SCALE_ENV] == "4.00"
    assert {k: v for k, v in second_env.items() if k not in ("TMPDIR", "CLARA_TMP", gate.TIME_SCALE_ENV)} == \
        {k: v for k, v in first_env.items() if k not in ("TMPDIR", "CLARA_TMP", gate.TIME_SCALE_ENV)}
    lines = err.splitlines()
    assert "gate: time scale 1.50 (calibration 1.50 s, reference 1.00 s)" in lines and "gate: time scale 1.50" in out
    assert f"gate: rerun {SLOW[0]}: passed" in lines, err
    assert lines[-1] == "gate: rerun 1 hang-guard timeout alone at time scale 4.00: pass", err
    assert lines[0] == "gate: time scale 1.50 (calibration 1.50 s, reference 1.00 s)"
    assert any(ln.startswith(f"gate: hang guard {SLOW[0]}: ") for ln in lines), err
    # No refusal tag on a gate that passes: launch.py takes the last one printed as the exit reason.
    assert not heartbeat.TAG_RE.search(err) and "gate: contract suite passed" in out
    # The rerun's report and scratch are gone with the first run's.
    assert not [p.name for p in seen["job_dir"].iterdir() if p.name.startswith("gate-")]


@pytest.mark.contract
def test_two_timeouts_rerun_together_and_a_required_one_counts_once_it_passes(tmp_path, monkeypatch, capsys):
    seen = run_gate(tmp_path, monkeypatch, [(1, BASE + [case(n, "fail", TIMEOUT) for n in SLOW]),
                                            (0, [case(n) for n in SLOW])])
    err = capsys.readouterr().err
    assert seen["rc"] == 0 and len(seen["calls"]) == 2, err
    assert [t.rsplit("::", 1)[1] for t in targets(seen["calls"][1][0])] == ["test_slow[403]", "test_slow[network]"]
    assert "gate: rerun 2 hang-guard timeouts alone at time scale 4.00: pass" in err.splitlines(), err


def refused(seen: dict, err: str, calls: int) -> None:
    assert seen["rc"] == gate.GATE_EXIT, err
    assert len(seen["calls"]) == calls, seen["calls"]
    assert err.splitlines()[-1] == "gate: contract suite failed (refuse:contract-suite)", err
    assert not [p.name for p in seen["job_dir"].iterdir() if p.name.startswith("gate-")]


@pytest.mark.contract
def test_a_timeout_that_fails_again_on_rerun_refuses(tmp_path, monkeypatch, capsys):
    seen = run_gate(tmp_path, monkeypatch, [(1, BASE + [case(SLOW[0], "fail", TIMEOUT), case(SLOW[1])]),
                                            (1, [case(SLOW[0], "fail", TIMEOUT)])])
    err = capsys.readouterr().err
    refused(seen, err, 2)
    lines = err.splitlines()
    assert f"gate: rerun {SLOW[0]}: failed" in lines
    assert "gate: rerun 1 hang-guard timeout alone at time scale 4.00: fail" in lines
    assert f"gate: contract suite failed: failed {SLOW[0]} (refuse:contract-suite)" in lines


@pytest.mark.contract
def test_a_rerun_that_skips_refuses(tmp_path, monkeypatch, capsys):
    seen = run_gate(tmp_path, monkeypatch, [(1, BASE + [case(SLOW[0], "fail", TIMEOUT), case(SLOW[1])]),
                                            (0, [case(SLOW[0], "skip")])])
    err = capsys.readouterr().err
    refused(seen, err, 2)
    assert f"gate: rerun {SLOW[0]}: skipped" in err.splitlines()
    assert "gate: rerun 1 hang-guard timeout alone at time scale 4.00: fail" in err.splitlines()


@pytest.mark.contract
def test_a_rerun_with_a_node_skip_or_a_missing_test_refuses(tmp_path, monkeypatch, capsys):
    node = (f'<testcase classname="tests.test_stub" name="test_slow[403]"><skipped type="pytest.skip" '
            f'message="{gate.NODE_SKIPS["bwrap"]}"/></testcase>')
    for i, rerun_cases in enumerate(([node], [case("tests/test_stub.py::test_other")])):
        seen = run_gate(tmp_path / str(i), monkeypatch,
                        [(1, BASE + [case(SLOW[0], "fail", TIMEOUT), case(SLOW[1])]), (0, rerun_cases)])
        err = capsys.readouterr().err
        refused(seen, err, 2)
        assert "gate: rerun 1 hang-guard timeout alone at time scale 4.00: fail" in err.splitlines(), err


@pytest.mark.contract
@pytest.mark.parametrize("first", [
    pytest.param((1, BASE + [case(SLOW[0], "fail", ASSERT), case(SLOW[1])]), id="assertion"),
    pytest.param((1, BASE + [case(SLOW[0], "fail", TIMEOUT), case(SLOW[1], "fail", ASSERT)]), id="mixed"),
    pytest.param((1, [case("tests/test_stub.py::test_holds")]
                  + [case(f"tests/test_stub.py::test_t[{i}]", "fail", TIMEOUT) for i in range(gate.RERUN_MAX + 1)]
                  + [case(n) for n in SLOW]), id="nine-timeouts"),
    pytest.param((1, BASE + [case(SLOW[0], "error", TIMEOUT), case(SLOW[1])]), id="timeout-as-error"),
    pytest.param((1, BASE + [case(SLOW[0], "fail", TIMEOUT), case(SLOW[1], "skip")]), id="timeout-and-skip"),
    pytest.param((1, [case("tests/test_stub.py::test_other"), case(SLOW[0], "fail", TIMEOUT), case(SLOW[1])]),
                 id="required-test-missing"),
    pytest.param((2, BASE + [case(SLOW[0], "fail", TIMEOUT), case(SLOW[1])]), id="pytest-exit-2"),
    pytest.param((1, BASE + [case(SLOW[0], "fail", "AssertionError: exited before &apos;step 3&apos;:"),
                             case(SLOW[1])]), id="wait-exited-early"),
    pytest.param((1, BASE + [case(SLOW[0], "fail", "AssertionError: subprocess.TimeoutExpired: quoted"),
                             case(SLOW[1])]), id="timeout-quoted-in-an-assertion"),
])
def test_anything_but_hang_guards_alone_refuses_without_a_rerun(tmp_path, monkeypatch, capsys, first):
    seen = run_gate(tmp_path, monkeypatch, [first])
    err = capsys.readouterr().err
    refused(seen, err, 1)
    assert "gate: rerun" not in err and "gate: hang guard" not in err, err


@pytest.mark.contract
def test_eight_timeouts_rerun_and_nine_do_not(tmp_path, monkeypatch, capsys):
    """RERUN_MAX is the limit itself: eight rerun here, nine refuse without one (above)."""
    assert gate.RERUN_MAX == 8
    many = [f"tests/test_stub.py::test_t[{i}]" for i in range(gate.RERUN_MAX)]
    seen = run_gate(tmp_path, monkeypatch, [(1, BASE + [case(n) for n in SLOW] + [case(n, "fail", TIMEOUT) for n in many]),
                                            (0, [case(n) for n in many])])
    err = capsys.readouterr().err
    assert seen["rc"] == 0 and len(targets(seen["calls"][1][0])) == 8, err
    assert err.splitlines()[-1] == "gate: rerun 8 hang-guard timeouts alone at time scale 4.00: pass", err


def real_suite(cmd, env):
    """A real pytest in place of the heartbeat runner (whose signal handlers would stay installed in this process)."""
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=lib.T(120)).returncode


def real_gate(tmp_path, monkeypatch, extra_env: dict | None = None) -> dict:
    bundle = bundle_dir(tmp_path)
    seen: dict = {"calls": []}

    def suite(name, cmd, interval, phase="start", env=None):
        seen["calls"].append(list(cmd))
        return real_suite(cmd, env | (extra_env or {}))

    monkeypatch.setattr(gate, "shipped_problems", lambda b: (0, []))
    monkeypatch.setattr(gate, "calibrate", lambda env: (1.0, 1.0, ""))
    monkeypatch.setattr(heartbeat, "run_with_heartbeat", suite)
    job_dir = tmp_path / "clara-t"
    job_dir.mkdir(mode=0o700)
    seen["rc"] = gate.run(bundle, job_dir, 60.0)
    seen["job_dir"] = job_dir
    return seen


@pytest.mark.contract
def test_a_real_pytest_rerun_of_two_subprocess_timeouts_passes_at_4x(tmp_path, monkeypatch, capsys):
    seen = real_gate(tmp_path, monkeypatch)
    out, err = capsys.readouterr()
    assert seen["rc"] == 0, out[-3000:] + err[-3000:]
    lines = err.splitlines()
    assert [f"gate: rerun {n}: passed" for n in SLOW] == [ln for ln in lines if ln.startswith("gate: rerun tests/")]
    assert lines[-1] == "gate: rerun 2 hang-guard timeouts alone at time scale 4.00: pass", err
    assert "gate: contract suite passed" in out


@pytest.mark.contract
def test_a_real_pytest_rerun_that_times_out_again_refuses(tmp_path, monkeypatch, capsys):
    seen = real_gate(tmp_path, monkeypatch, {"STUB_ALWAYS_SLOW": "1"})
    err = capsys.readouterr().err
    assert seen["rc"] == gate.GATE_EXIT and len(seen["calls"]) == 2, err[-3000:]
    assert "gate: rerun 2 hang-guard timeouts alone at time scale 4.00: fail" in err.splitlines(), err[-3000:]
    assert err.splitlines()[-1] == "gate: contract suite failed (refuse:contract-suite)"


GUARDS = """import os
import sys
import subprocess

sys.path.insert(0, os.environ["BELLA_TESTS"])
import bella_testlib as lib


def test_subprocess_guard():
    subprocess.run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.2)


def test_live_wait_for():
    live = lib.Live([sys.executable, "-c", "import time\\nwhile True:\\n    print('.', flush=True)\\n    time.sleep(0.05)"],
                    dict(os.environ))
    try:
        live.wait_for("never", timeout=0.3)
    finally:
        live.proc.kill()
        live.proc.wait()


def test_live_exited_early():
    lib.Live([sys.executable, "-c", "pass"], dict(os.environ)).wait_for("never", timeout=30)


def test_quoted():
    assert False, "subprocess.TimeoutExpired: quoted"
"""


@pytest.mark.contract
def test_the_hang_guards_match_what_pytest_reports_for_the_T_guards(tmp_path):
    """The prefixes are read off pytest's own JUnit message for a subprocess timeout and for bella_testlib's
    Live.wait_for, and miss its early-exit case and a quoted timeout."""
    t = tmp_path / "t"
    t.mkdir()
    (t / "test_guards.py").write_text(GUARDS)
    xml = tmp_path / "r.xml"
    env = {k: v for k, v in os.environ.items() if not lib.scrub(k)} | {"BELLA_TESTS": str(lib.BELLA / "tests")}
    env.pop(lib.TIME_SCALE_ENV, None)
    subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", os.devnull,
                    "--rootdir", str(t), "--basetemp", str(tmp_path / "pt"), "--junitxml", str(xml), str(t)],
                   env=env, capture_output=True, timeout=lib.T(120))
    got = {nid.split("::")[1]: gate.hang_guard(msg) for nid, msg in gate.junit_failures(xml)}
    assert got == {"test_subprocess_guard": True, "test_live_wait_for": True, "test_live_exited_early": False,
                   "test_quoted": False}, gate.junit_failures(xml)
