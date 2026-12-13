"""The notebook kernel runs image.toml's session_venv: nobody has observed that the testbed's
kernel interpreter is /tmp/venv-sesion. TESTBED.md step 0's cell checks it first, before the sealed dry run, the
bundle and any secret, from a constant held equal to image.toml here; launch.py's run 1 checks it again in a kernel
before the preflight, any key prompt, paste or decrypt (a100_check.kernel_python_problem, the same rule).

The rule: a venv's bin/python is a symlink to its base interpreter (or a copy), so the executable's realpath alone
cannot place it in the venv. A match is realpath(sys.prefix) == realpath(session_venv), sys.executable named in
session_venv/bin/ (its dir's realpath), and resolving to what session_venv/bin/python resolves to or to a file inside
the venv."""

from __future__ import annotations

import os
import re
import shutil
import sys
import tomllib
import types
import uuid
from pathlib import Path

import pytest

import bella_testlib as lib
import heartbeat
import launch
import node_check
from test_launch_panel import step0_cell
from test_launcher import ARGV1, PREFLIGHT_REAPER, SUBREAPER_OK, PanelLog, reaper_as_prefix, cut, no_key_path, run1_cut, stub_network  # noqa: F401 - cut

sys.path.insert(0, str(lib.BELLA))
import a100_check  # noqa: E402

CONST = re.compile(r'(?m)^_venv = "([^"]*)"  # image\.toml session_venv$')
BASE = os.path.realpath(sys._base_executable)


def cell_for(venv: str) -> str:
    """Step 0's cell as typed, its session_venv constant set to `venv`."""
    return step0_cell(venv)


def run_cell(venv: str, exe: str, prefix: str, capsys) -> dict:
    """The cell exec'd with this interpreter's sys.executable and sys.prefix set to (exe, prefix) for its run, and
    stand-ins for IPython.display, ipykernel.connect and get_ipython: its lines, displays, registered targets, and
    the SystemExit it raised, if any."""
    shown, targets = [], []
    disp = types.ModuleType("IPython.display")
    disp.Javascript, disp.display = (lambda s: s), shown.append
    conn = types.ModuleType("ipykernel.connect")
    conn.get_connection_file = lambda: f"/run/kernel-{uuid.uuid4()}.json"
    kernel = types.SimpleNamespace(comm_manager=types.SimpleNamespace(register_target=lambda n, f: targets.append(n)))
    glb = {"__name__": "__main__", "get_ipython": lambda: types.SimpleNamespace(kernel=kernel)}
    stopped = None
    saved = sys.executable, sys.prefix, {k: sys.modules.get(k) for k in ("IPython.display", "ipykernel.connect")}
    sys.modules["IPython.display"], sys.modules["ipykernel.connect"] = disp, conn
    sys.executable, sys.prefix = exe, prefix
    try:
        exec(compile(cell_for(venv), "step0", "exec"), glb)
    except SystemExit as e:
        stopped = e
    finally:
        sys.executable, sys.prefix = saved[0], saved[1]
        for k, v in saved[2].items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return {"lines": capsys.readouterr().out.splitlines(), "shown": shown, "targets": targets, "stopped": stopped}


def make_venv(root: Path, copy: bool = False) -> Path:
    """A venv as `python -m venv` lays it out: pyvenv.cfg with the base's dir as home, bin/python a symlink to the
    base (or a copy, --copies), bin/python3 a symlink to python."""
    (root / "bin").mkdir(parents=True)
    (root / "pyvenv.cfg").write_text(f"home = {os.path.dirname(BASE)}\nversion = 3.11.17\n")
    if copy:
        shutil.copy2(BASE, root / "bin" / "python")
    else:
        (root / "bin" / "python").symlink_to(BASE)
    (root / "bin" / "python3").symlink_to("python")
    return root


def cases(tmp_path: Path) -> list[tuple[str, str, str, str, str | None]]:
    """(name, session_venv, sys.executable, sys.prefix, the verdict)."""
    v = make_venv(tmp_path / "venv-sesion")
    c = make_venv(tmp_path / "venv-copies", copy=True)
    o = make_venv(tmp_path / "other-venv")
    (tmp_path / "link").symlink_to(v)
    (v / "bin" / "planted").symlink_to(shutil.which("sh") or "/bin/sh")
    pre, exe, other = "sys.prefix is not session_venv", "sys.executable is not in session_venv/bin", \
        "sys.executable resolves to another interpreter than session_venv/bin/python"
    return [("venv bin/python", str(v), f"{v}/bin/python", str(v), None),
            ("venv bin/python3", str(v), f"{v}/bin/python3", str(v), None),
            ("venv --copies", str(c), f"{c}/bin/python", str(c), None),
            ("session_venv through a link", str(tmp_path / "link"), f"{v}/bin/python", str(v), None),
            ("the base interpreter", str(v), BASE, sys.base_prefix, pre),
            ("another venv", str(v), f"{o}/bin/python", str(o), pre),
            ("prefix of the venv, executable of another", str(v), f"{o}/bin/python", str(v), exe),
            ("the venv's base named directly", str(v), BASE, str(v), exe),
            ("no executable", str(v), "", str(v), exe),
            ("a link in the venv's bin to another binary", str(v), f"{v}/bin/planted", str(v), other)]


def test_the_cell_and_run_1_give_one_verdict_on_every_case(tmp_path, capsys):
    for name, sv, exe, prefix, want in cases(tmp_path):
        assert a100_check.kernel_python_problem(sv, exe, prefix) == want, name
        out = run_cell(sv, exe, prefix, capsys)
        head = f"bella step0: kernel python {exe} prefix {prefix} venv {sv} "
        assert out["lines"][0] == head + (f"mismatch: {want}" if want else "ok"), (name, out["lines"])
        assert (out["stopped"] is None) == (want is None), name


def test_step_0_cell_constant_is_image_tomls_session_venv():
    toml = lib.BELLA / "image.toml"
    [embedded] = CONST.findall(step0_cell())
    assert embedded == node_check.image_session_venv(toml) == tomllib.loads(toml.read_text())["session_venv"]
    assert embedded == "/tmp/venv-sesion"


def test_step_0_cell_prints_ok_when_the_kernel_is_the_session_venv(tmp_path, capsys):
    v = make_venv(tmp_path / "venv-sesion")
    out = run_cell(str(v), f"{v}/bin/python", str(v), capsys)
    assert out["lines"] == [f"bella step0: kernel python {v}/bin/python prefix {v} venv {v} ok",
                            "bella sealed ok; probe registered"], out["lines"]
    assert out["stopped"] is None and out["targets"] == ["bella_probe"] and len(out["shown"]) == 1


@pytest.mark.parametrize("where", ["base", "other-venv"])
def test_step_0_cell_stops_before_the_sealed_check_on_another_interpreter(tmp_path, capsys, where):
    """A kernel on the base interpreter, or on a venv at another path: one line with both values and the expected
    venv, then SystemExit (a nonzero status: its code is text) before the sealed dry run, the probe target and the
    JavaScript."""
    v = make_venv(tmp_path / "venv-sesion")
    exe, prefix = (BASE, sys.base_prefix) if where == "base" else \
        (f"{make_venv(tmp_path / 'fake' / 'venv')}/bin/python", str(tmp_path / "fake" / "venv"))
    out = run_cell(str(v), exe, prefix, capsys)
    assert out["lines"] == [f"bella step0: kernel python {exe} prefix {prefix} venv {v} mismatch: sys.prefix is not "
                            "session_venv"], out["lines"]
    code = out["stopped"].code
    assert isinstance(code, str) and code.startswith("bella step0: stop: the kernel is not image.toml's session_venv")
    assert code.endswith("; stop the server")
    assert out["targets"] == [] and out["shown"] == []


# -- run 1 ------------------------------------------------------------------------------------------------------------

def in_kernel(monkeypatch, calls: list, exe: str, prefix: str) -> None:
    """launch.py as in a kernel whose interpreter is (exe, prefix), the comparison's call recorded."""
    monkeypatch.setattr(launch, "_kernel", lambda: object())

    def interp():
        calls.append(("kernel-python",))
        return exe, prefix

    # raising=False: on a launch.py without the check the run goes on, and the test fails on what it printed.
    monkeypatch.setattr(launch, "kernel_interpreter", interp, raising=False)


def launch_lines(argv: list[str], capsys) -> tuple[int | None, list[str]]:
    # _main_lined: the launch after the panel step (no page here), with the exit and session lines.
    rc = launch._main_lined(argv, True)
    return rc, capsys.readouterr().out.splitlines()


def spy_setup(monkeypatch) -> list:
    """launch.setup_venv recorded: one entry per call, its result (None as 0) once session_setup.sh has run."""
    real, seen = launch.setup_venv, []

    def spy(environ):
        rc = real(environ)
        seen.append(rc or 0)
        return rc

    monkeypatch.setattr(launch, "setup_venv", spy)
    return seen


def test_run_1_in_a_kernel_on_the_session_venv_prints_kernel_python_ok_first(cut, tmp_path, monkeypatch, capsys):
    """The kernel on image.toml's session_venv: `launch: preflight kernel-python ok` right after the bundle line,
    before the image check; a dry run with --preflight then goes on to the time line and key entry, in that order."""
    sv = run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls, {"api/models/futuros": 200})
    no_key_path(monkeypatch, calls)
    in_kernel(monkeypatch, calls, f"{sv}/bin/python", str(sv))
    rc, lines = launch_lines(ARGV1, capsys)
    assert rc == 5 and calls == [("kernel-python",), ("preflight", False, "lora-gemma-2-2b-dolly.toml")], calls
    assert reaper_as_prefix(lines)[1:5] == [PREFLIGHT_REAPER, SUBREAPER_OK, f"launch: preflight kernel-python: kernel python {sv}/bin/python prefix {sv}, "
                          f"image.toml session_venv {sv}", "launch: preflight kernel-python ok (0.0s)"], lines
    assert [ln.split()[2] for ln in lines if " ok (" in ln] == ["subreaper", "kernel-python", "image", "hub"], lines
    assert heartbeat.cell_problem(lines) is None, lines


def test_run_1_dry_in_a_kernel_on_the_session_venv_goes_on_to_key_entry(cut, tmp_path, monkeypatch, capsys):
    sv = run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls)
    no_key_path(monkeypatch, calls)
    in_kernel(monkeypatch, calls, f"{sv}/bin/python3", str(sv))
    setups = spy_setup(monkeypatch)
    rc, lines = launch_lines([*ARGV1, "--dry-run", "--preflight"], capsys)
    # Key entry only after session_setup.sh (install.py, then node_check's hub smoke and guard) exited 0.
    assert rc is None and [c[0] for c in calls] == ["kernel-python", "preflight", "time", "session_setup",
                                                    "hub_check", "read_secrets"], calls
    assert setups == [0], setups
    assert reaper_as_prefix(lines)[1:3] == [PREFLIGHT_REAPER, SUBREAPER_OK], lines
    assert lines[4] == "launch: preflight kernel-python ok (0.0s)" and lines[-1].startswith("launch: seal the blob")
    assert heartbeat.cell_problem(lines) is None, lines


def test_run_1_in_a_kernel_with_a_refusing_session_install_stops_before_key_entry(cut, tmp_path, monkeypatch, capsys):
    """session_setup.sh refusing after the preflight (here as node_check's hub smoke would: exit 5, refuse:node-imports):
    exit 5 at session_setup, no key entry, no seal line."""
    sv = run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls)
    no_key_path(monkeypatch, calls)

    def refusing(cmd, *a, **k):
        assert Path(cmd[1]).name == "session_setup.sh", cmd
        calls.append(("session_setup",))
        launch.say("node: refusing to run (fail closed) (refuse:node-imports)", err=True)
        launch._RUN["tag"] = "node-imports"
        return 5

    monkeypatch.setattr(launch, "relay", refusing)
    in_kernel(monkeypatch, calls, f"{sv}/bin/python3", str(sv))
    rc, lines = launch_lines([*ARGV1, "--dry-run", "--preflight"], capsys)
    assert rc == 5 and [c[0] for c in calls] == ["kernel-python", "preflight", "time", "session_setup"], calls
    assert not any(ln.startswith("launch: seal the blob") for ln in lines) and launch._SEALED["key"] is None
    assert any(ln.startswith("launch: exit 5 at session_setup: ") for ln in lines), lines


@pytest.mark.parametrize("where", ["base", "other-venv"])
def test_run_1_in_a_kernel_on_another_interpreter_refuses_before_the_preflight_and_any_key(cut, tmp_path, monkeypatch,
                                                                                          capsys, where):
    """The kernel on the base interpreter, or on a venv at another (fake) path: one tagged line with both values and
    image.toml's session_venv, exit 5 at preflight; a100_check.preflight, read_secrets, the sealed open and the
    kernel key are never reached and no seal line is printed. A dry run with --preflight prints it as a note and goes
    on."""
    sv = run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls)
    no_key_path(monkeypatch, calls)
    if where == "base":
        exe, prefix = BASE, sys.base_prefix
    else:
        fake = make_venv(tmp_path / "fake" / "venv")
        exe, prefix = f"{fake}/bin/python", str(fake)
    in_kernel(monkeypatch, calls, exe, prefix)
    setups = spy_setup(monkeypatch)
    rc, lines = launch_lines(ARGV1, capsys)
    assert rc == launch.BLOB_EXIT == 5 and calls == [("kernel-python",)], calls
    # The refusing run itself: the session install (setup_venv, session_setup.sh) never started, so nothing was
    # installed into this kernel's interpreter, and no key was read.
    assert setups == [] and not {"session_setup", "hub_check", "read_secrets"} & {c[0] for c in calls}, (setups, calls)
    refusal = (f"launch: preflight kernel-python: sys.prefix is not session_venv: kernel python {exe} prefix {prefix}, "
               f"image.toml session_venv {sv}; nothing ran; stop the server (refuse:kernel-python)")
    assert reaper_as_prefix(lines)[1:4] == [PREFLIGHT_REAPER, SUBREAPER_OK, refusal], lines
    assert lines[4] == f"launch: exit 5 at preflight: {heartbeat.EXIT_REASONS['kernel-python'][1]}", lines
    assert not any(ln.startswith("launch: seal the blob") for ln in lines) and launch._SEALED["key"] is None
    assert lines[-1].startswith("launch: exit 5; ") and heartbeat.cell_problem(lines) is None, lines

    calls.clear()
    launch._RUN["tail"].clear()
    rc, lines = launch_lines([*ARGV1, "--dry-run", "--preflight"], capsys)
    assert rc is None and [c[0] for c in calls] == ["kernel-python", "preflight", "time", "session_setup",
                                                    "hub_check", "read_secrets"], calls
    assert setups == [0], setups
    assert reaper_as_prefix(lines)[1:3] == [PREFLIGHT_REAPER, SUBREAPER_OK], lines
    assert lines[3] == (f"launch: preflight kernel-python note: dry run, sys.prefix is not session_venv: kernel python "
                        f"{exe} prefix {prefix}, image.toml session_venv {sv}"), lines
    assert lines[-1].startswith("launch: seal the blob") and heartbeat.cell_problem(lines) is None, lines


def test_outside_a_kernel_run_1_does_not_compare(cut, tmp_path, monkeypatch, capsys):
    """A terminal launch or a script: no kernel, no comparison (sys.executable there is whatever ran launch.py)."""
    run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    monkeypatch.setattr(launch, "_kernel", lambda: None)
    monkeypatch.setattr(launch, "kernel_interpreter", lambda: calls.append("kernel-python") or ("", ""), raising=False)
    assert launch.kernel_python(dry=False) is None and calls == []
    assert capsys.readouterr().out == ""


def test_kernel_python_lines_are_progress_lines_whatever_the_paths():
    """The reasons are one list in a100_check and heartbeat, the cell prints the same words, and a path with any
    character (a space, a newline, a semicolon, non-ASCII) is shown as path characters and ? only, cut to 240."""
    assert a100_check.KERNEL_PYTHON_WHY == heartbeat.KERNEL_PYTHON_WHY
    assert all(w in step0_cell() for w in a100_check.KERNEL_PYTHON_WHY[1:])
    odd = "/tmp/a b;c\nd\u00e9" + "x" * 400
    seen = a100_check.kernel_seen(odd, odd, odd)
    assert "\n" not in seen and ";" not in seen and len(seen) < 3 * 240 + 60
    for why in a100_check.KERNEL_PYTHON_WHY:
        for ln in (f"launch: preflight kernel-python: {seen}",
                   f"launch: preflight kernel-python note: dry run, {why}: {seen}",
                   a100_check.LINE.format(check="kernel-python", reason=f"{why}: {seen}", tag="kernel-python")):
            assert heartbeat.PROGRESS_RE.fullmatch(ln), ln
