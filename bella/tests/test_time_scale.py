"""A contended node (testbed, Nov 2026: count 256, affinity 4, load 587; the suite 4.4x slower, 7-8 tests past their
300 s guards with nothing wrong): thread pools follow the session's affinity (env.sh), launch.py logs the CPU line,
gate.py run measures the node and hands the suite BELLA_TEST_TIME_SCALE, and bella_testlib.T stretches the hang
guards by it, never past 4x (RUN_CONTRACT.md, "Time scale")."""

import os
import re
import subprocess
import sys

import pytest

import bella_testlib as lib

sys.path.insert(0, str(lib.BELLA))
import gate  # noqa: E402
import heartbeat  # noqa: E402
import launch  # noqa: E402

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@pytest.mark.contract
@pytest.mark.parametrize("value, factor", [(None, 1.0), ("2.5", 2.5), ("1", 1.0), ("0.3", 1.0), ("abc", 1.0),
                                           ("", 1.0), ("nan", 1.0), ("-2", 1.0), ("9", 4.0), ("inf", 4.0)])
def test_the_helper_scales_by_the_env_value_clamped_to_1_and_4(monkeypatch, value, factor):
    if value is None:
        monkeypatch.delenv(lib.TIME_SCALE_ENV, raising=False)
    else:
        monkeypatch.setenv(lib.TIME_SCALE_ENV, value)
    assert lib.time_scale() == factor
    assert lib.T(300) == 300 * factor


@pytest.mark.contract
def test_the_gate_and_the_helper_name_one_variable_and_one_cap():
    assert gate.TIME_SCALE_ENV == lib.TIME_SCALE_ENV == "BELLA_TEST_TIME_SCALE"
    assert gate.TIME_SCALE_MAX == lib.TIME_SCALE_MAX == 4.0


SCALE_PROBE = """import os

import bella_testlib as lib


def test_scale():
    assert os.environ.get(lib.TIME_SCALE_ENV) == "2.50" and lib.T(300) == 750.0, os.environ.get(lib.TIME_SCALE_ENV)
"""


@pytest.mark.contract
def test_the_suite_keeps_the_gates_scale_past_its_environment_scrub(tmp_path):
    """conftest.clean_env drops every BELLA_ variable before each test; the scale the gate passes survives it, or T
    would read 1 in every test however slow the node."""
    assert not lib.scrub(lib.TIME_SCALE_ENV) and lib.scrub("BELLA_JOB")
    bundle = lib.copy_bundle(tmp_path / "bella")
    (bundle / "tests" / "test_scale_probe.py").write_text(SCALE_PROBE)
    env = {k: v for k, v in os.environ.items() if not lib.scrub(k)} | {lib.TIME_SCALE_ENV: "2.50"}
    r = subprocess.run([sys.executable, "-I", "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", os.devnull,
                        "--rootdir", str(bundle), "--confcutdir", str(bundle / "tests"),
                        "--basetemp", str(tmp_path / "pt"), str(bundle / "tests" / "test_scale_probe.py")],
                       env=env, cwd=bundle, capture_output=True, text=True, timeout=lib.T(300))
    assert r.returncode == 0 and "1 passed" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]


def gate_run(tmp_path, monkeypatch, measured: float, note: str = "") -> dict:
    """gate.run with the calibration stubbed and pytest stubbed out: the environment pytest would get, the
    calibration's environment and the gate's exit code."""
    seen: dict = {}

    def calibrate(env):
        seen["calibration_env"] = dict(env)
        return measured, 1.0, note

    def suite(name, cmd, interval, phase="start", env=None):
        seen["env"] = dict(env)
        return 0

    monkeypatch.setattr(gate, "shipped_problems", lambda bundle: (0, []))
    monkeypatch.setattr(gate, "calibrate", calibrate)
    monkeypatch.setattr(heartbeat, "run_with_heartbeat", suite)
    job_dir = tmp_path / "clara-t"
    job_dir.mkdir(mode=0o700)
    seen["rc"] = gate.run(lib.BELLA, job_dir, 60.0)
    return seen


@pytest.mark.contract
@pytest.mark.parametrize("measured, scale", [(2.5, "2.50"), (0.3, "1.00"), (1.0, "1.00"), (30.0, "4.00")])
def test_gate_run_passes_the_scale_to_pytest_and_logs_it(tmp_path, monkeypatch, capsys, measured, scale):
    seen = gate_run(tmp_path, monkeypatch, measured)
    out = capsys.readouterr().out
    assert seen["env"][gate.TIME_SCALE_ENV] == scale, seen["env"]
    assert f"gate: time scale {scale} (calibration {measured:.2f} s, reference 1.00 s)\n" in out, out
    # Measured under the suite's own environment.
    assert gate.TIME_SCALE_ENV not in seen["calibration_env"]
    assert {k: v for k, v in seen["env"].items() if k != gate.TIME_SCALE_ENV} == seen["calibration_env"]
    # A stubbed suite that wrote no report still fails the gate: the scale changes no verdict.
    assert seen["rc"] == gate.GATE_EXIT


@pytest.mark.contract
def test_the_gate_line_says_when_the_loop_stood_in_for_torch(tmp_path, monkeypatch, capsys):
    seen = gate_run(tmp_path, monkeypatch, 2.0, "integer loop: torch did not import")
    out = capsys.readouterr().out
    assert seen["env"][gate.TIME_SCALE_ENV] == "2.00", seen["env"]
    assert ("gate: time scale 2.00 (calibration 2.00 s, reference 1.00 s; integer loop: torch did not import)\n"
            in out), out


@pytest.mark.contract
def test_the_scale_is_the_clamped_ratio():
    assert gate.time_scale(0.5, 1.0) == 1.0 and gate.time_scale(1.5, 1.0) == 1.5 and gate.time_scale(9.0, 1.0) == 4.0
    assert gate.time_scale(gate.CALIBRATION_REFERENCE_S) == 1.0


@pytest.mark.contract
def test_the_suite_gets_the_thread_counts_as_digits_only(monkeypatch):
    for name in THREAD_VARS:
        monkeypatch.setenv(name, "4")
    env = gate.gate_env()
    assert all(env[name] == "4" for name in THREAD_VARS), env
    monkeypatch.setenv("OMP_NUM_THREADS", "4; echo")
    monkeypatch.setenv("MKL_NUM_THREADS", "0")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS")
    env = gate.gate_env()
    assert not set(THREAD_VARS) & set(env), env


def stub_workloads(monkeypatch, torch_result):
    calls: list = []

    def torch_seconds(env, threads, limit):
        calls.append(("torch", threads, limit, env))
        return torch_result

    def loop_seconds(env, limit):
        calls.append(("loop", limit))
        return 0.7

    monkeypatch.setattr(gate, "_torch_seconds", torch_seconds)
    monkeypatch.setattr(gate, "_loop_seconds", loop_seconds)
    return calls


@pytest.mark.contract
def test_calibrate_times_torch_against_its_reference_stopped_at_4x(monkeypatch):
    calls = stub_workloads(monkeypatch, (2.0, ""))
    assert gate.calibrate({"TMPDIR": "/t"}) == (2.0, gate.CALIBRATION_REFERENCE_S, "")
    assert [c[:3] for c in calls] == [("torch", 1, gate.CALIBRATION_REFERENCE_S * gate.TIME_SCALE_MAX)], calls
    assert gate.CALIBRATION_THREADS * gate.CALIBRATION_PROCS == 4  # the session's CPUs, as the reference ran
    assert calls[0][3] == {"TMPDIR": "/t", "HF_HOME": "/t/calibration-hf"}


@pytest.mark.contract
@pytest.mark.parametrize("why", ["torch did not import", "torch workload exit 1"])
def test_calibrate_falls_back_to_the_loop_and_says_why(monkeypatch, why):
    calls = stub_workloads(monkeypatch, (None, why))
    assert gate.calibrate({"TMPDIR": "/t"}) == (0.7, gate.LOOP_REFERENCE_S, f"integer loop: {why}")
    assert calls[1] == ("loop", gate.LOOP_REFERENCE_S * gate.TIME_SCALE_MAX), calls


@pytest.mark.contract
def test_the_shipped_gate_measures_and_its_seam_line_is_there_once():
    assert gate.CALIBRATION_FIXED_SCALE is None
    assert len(lib.FIXED_SCALE_RE.findall((lib.BELLA / "gate.py").read_text())) == 1


@pytest.mark.contract
def test_a_fixed_scale_stands_in_for_the_measurement(monkeypatch):
    calls = stub_workloads(monkeypatch, (2.0, ""))
    monkeypatch.setattr(gate, "CALIBRATION_FIXED_SCALE", 2.5)
    assert gate.calibrate({"TMPDIR": "/t"}) == (gate.CALIBRATION_REFERENCE_S * 2.5, gate.CALIBRATION_REFERENCE_S,
                                                gate.FIXED_NOTE)
    assert calls == []


@pytest.mark.contract
@pytest.mark.parametrize("value, fixed", [(None, 1.0), ("2.5", 2.5), ("9", 4.0)])
def test_a_stamped_copy_carries_this_suites_scale_and_the_source_is_untouched(tmp_path, monkeypatch, value, fixed):
    if value is None:
        monkeypatch.delenv(lib.TIME_SCALE_ENV, raising=False)
    else:
        monkeypatch.setenv(lib.TIME_SCALE_ENV, value)
    source = (lib.BELLA / "gate.py").read_bytes()
    bundle = lib.copy_bundle(tmp_path / "bella")
    # A copy in tmp_path, not the tree: on the node the bundle is under /dev/shm and the checkout under /tmp,
    # so a hard link of the real gate.py is a cross-device link. Stamping rewrites the bundle's inode only.
    linked = tmp_path / "gate.py"
    linked.write_bytes(source)
    os.unlink(bundle / "gate.py")
    os.link(linked, bundle / "gate.py")
    lib.stamp_bundle(bundle)
    assert linked.read_bytes() == source
    assert (lib.BELLA / "gate.py").read_bytes() == source
    assert (bundle / "gate.py").stat().st_ino != linked.stat().st_ino
    lines = lib.FIXED_SCALE_RE.findall((bundle / "gate.py").read_text())
    assert lines == [f"CALIBRATION_FIXED_SCALE: float | None = {fixed!r}"], lines
    assert gate.bundle_problems(bundle) == []
    r = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                        "import gate; print(gate.calibrate({}))", str(bundle)], capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.stdout == f"{(gate.CALIBRATION_REFERENCE_S * fixed, gate.CALIBRATION_REFERENCE_S, gate.FIXED_NOTE)}\n", \
        r.stdout + r.stderr


def fake_python(tmp_path, body: str) -> str:
    """An interpreter stand-in: ignores its arguments and runs `body` (sh)."""
    exe = tmp_path / "python"
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(0o755)
    return str(exe)


@pytest.mark.contract
def test_an_interpreter_without_torch_falls_back_to_the_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(gate.sys, "executable", fake_python(tmp_path, f"exit {gate.TORCH_MISSING}\n"))
    measured, reference, note = gate.calibrate(gate.gate_env() | {"TMPDIR": str(tmp_path)})
    assert reference == gate.LOOP_REFERENCE_S and note == "integer loop: torch did not import"
    assert 0 < measured < gate.LOOP_REFERENCE_S * gate.TIME_SCALE_MAX


@pytest.mark.contract
def test_the_processes_start_together_and_report_their_own_time(tmp_path, monkeypatch):
    # Each prints ready, waits for the parent's go line, then its timed seconds.
    monkeypatch.setattr(gate.sys, "executable", fake_python(tmp_path, "echo ready\nread go\necho 0.5000\n"))
    assert gate._torch_seconds({}, 1, 4.0) == (0.5, "")
    monkeypatch.setattr(gate.sys, "executable", fake_python(tmp_path, "echo ready\nread go\necho 99\n"))
    assert gate._torch_seconds({}, 1, 4.0) == (4.0, "")
    monkeypatch.setattr(gate.sys, "executable", fake_python(tmp_path, "echo ready\nread go\necho oops\n"))
    assert gate._torch_seconds({}, 1, 4.0) == (None, "torch workload printed no time")
    monkeypatch.setattr(gate.sys, "executable", fake_python(tmp_path, "exit 1\n"))
    assert gate._torch_seconds({}, 1, 4.0) == (None, "torch workload exit 1")


@pytest.mark.contract
def test_a_node_too_slow_to_get_ready_reads_as_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "CALIBRATION_READY_S", 0.5)
    monkeypatch.setattr(gate.sys, "executable", fake_python(tmp_path, "exec sleep 30\n"))
    assert gate._torch_seconds({}, 1, 4.0) == (4.0, "")


@pytest.mark.contract
def test_the_loop_is_killed_at_its_limit():
    assert gate._loop_seconds(gate.gate_env(), 0.05) == 0.05


@pytest.mark.contract
def test_the_loop_runs():
    env = gate.gate_env()
    r = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", gate.LOOP_CODE], env=env, capture_output=True,
                       text=True, timeout=lib.T(60))
    assert r.returncode == 0 and r.stdout == "" and r.stderr == "", r.stderr


@pytest.mark.contract
def test_the_torch_workload_runs_here_and_stops_itself_at_the_limit(tmp_path):
    """The real workload under this interpreter (the session venv's on the node): it imports, runs and reports, and
    a limit shorter than one step reads as the limit."""
    env = gate.gate_env() | {"TMPDIR": str(tmp_path), "HF_HOME": str(tmp_path / "hf")}
    assert gate._torch_seconds(env, 1, 0.001) == (0.001, "")
    measured, reference, note = gate.calibrate(env)
    assert note == "" and reference == gate.CALIBRATION_REFERENCE_S, note
    assert 0 < measured <= gate.CALIBRATION_REFERENCE_S * gate.TIME_SCALE_MAX


def source_env(tmp_path, path: str | None = None, preexec=None, **env):
    base = {k: v for k, v in os.environ.items() if k not in THREAD_VARS and not lib.scrub(k)}
    if path is not None:
        base["PATH"] = path + os.pathsep + base["PATH"]
    script = f'source "{lib.BELLA}/env.sh" && echo "$OMP_NUM_THREADS $MKL_NUM_THREADS $OPENBLAS_NUM_THREADS"'
    return subprocess.run(["bash", "-c", script], env={**base, "HOME": str(tmp_path / "home"), **env},
                          capture_output=True, text=True, timeout=lib.T(60), preexec_fn=preexec)


def fake_nproc(tmp_path):
    """nproc as GNU's on the CEDIA node: 256 with --all, else OMP_NUM_THREADS when set, else the affinity, 4."""
    d = tmp_path / "bin"
    d.mkdir()
    (d / "nproc").write_text('#!/bin/sh\n[ "$1" = --all ] && { echo 256; exit 0; }\n'
                             '[ -n "$OMP_NUM_THREADS" ] && { echo "$OMP_NUM_THREADS"; exit 0; }\necho 4\n')
    (d / "nproc").chmod(0o755)
    return str(d)


@pytest.mark.contract
def test_env_sh_sizes_thread_pools_to_the_affinity_not_the_host(tmp_path):
    r = source_env(tmp_path, fake_nproc(tmp_path))
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["4", "4", "4"], r.stdout


@pytest.mark.contract
def test_env_sh_keeps_a_value_already_set(tmp_path):
    r = source_env(tmp_path, fake_nproc(tmp_path), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    assert r.returncode == 0, r.stderr
    # MKL takes the affinity, not the OMP value nproc would otherwise report.
    assert r.stdout.split() == ["2", "4", "1"], r.stdout


@pytest.mark.contract
def test_env_sh_reads_the_real_affinity(tmp_path):
    cpu = min(os.sched_getaffinity(0))
    r = source_env(tmp_path, preexec=lambda: os.sched_setaffinity(0, {cpu}))
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["1", "1", "1"], r.stdout


@pytest.mark.contract
def test_the_cpu_line_names_count_affinity_and_load(monkeypatch):
    monkeypatch.setattr(launch.os, "cpu_count", lambda: 256)
    monkeypatch.setattr(launch.os, "sched_getaffinity", lambda pid: set(range(4)))
    real_open = open

    class Load:
        def __init__(self, path):
            assert path == "/proc/loadavg"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return "587.45 512.92 524.82 41/9001 4242\n"

    monkeypatch.setattr(launch, "open", lambda p, *a, **k: Load(p) if p == "/proc/loadavg" else real_open(p, *a, **k),
                        raising=False)
    assert launch.cpu_line() == "launch: preflight cpu: count 256, affinity 4, load 587.45 512.92 524.82"

    def unreadable(p, *a, **k):
        raise PermissionError(p)

    monkeypatch.setattr(launch, "open", unreadable, raising=False)
    monkeypatch.setattr(launch.os, "cpu_count", lambda: None)
    monkeypatch.setattr(launch.os, "sched_getaffinity", unreadable)
    assert launch.cpu_line() == "launch: preflight cpu: count unknown, affinity unknown, load unknown"


@pytest.mark.contract
@pytest.mark.parametrize("rc", [0, 3])
def test_every_launch_logs_the_cpu_line_and_keeps_its_exit_code(monkeypatch, capsys, rc):
    monkeypatch.setattr(launch, "_LOG", [])
    monkeypatch.setattr(launch, "relay", lambda *a, **k: rc)
    assert launch.main(["report", "--dry-run", "--assistant-disabled-confirmed"]) == rc
    out, err = capsys.readouterr()
    cpu = [ln for ln in err.splitlines() if ln.startswith("launch: preflight cpu: ")]
    assert len(cpu) == 1 and re.fullmatch(r"launch: preflight cpu: count \d+, affinity \d+, load [\d.]+ [\d.]+ [\d.]+",
                                          cpu[0]), err
    assert "launch: preflight cpu" not in out and cpu[0] not in launch._RUN["tail"], out


@pytest.mark.contract
def test_the_cpu_line_goes_to_the_panel_in_a_kernel(monkeypatch, capsys):
    logged = []
    monkeypatch.setattr(launch, "_LOG", [type("Log", (), {"add": lambda self, ln: logged.append(ln)})()])
    launch.note(launch.cpu_line())
    out, err = capsys.readouterr()
    assert out == err == "" and len(logged) == 1 and logged[0].startswith("launch: preflight cpu: count "), logged
