"""session_setup.sh's completion marker, read off the real script.

The script runs for real in a copy of the bundle: a fresh venv from this interpreter, gate.py seal-venv, then install.py
and node_check.py, whose command-line mains are stubbed (as modules they are the real code, which gate.py imports), so
no wheel is fetched and no torch is needed. launch.venv_reuse_problem then judges the venv the script left."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import bella_testlib as lib
import launch
import node_check

# As a module the real file; as a script, the stub main: install.py writes its record, node_check.py exits as told.
STUB = '''import os, sys
_REAL = {real!r}
if __name__ == "__main__":
{main}
else:
    exec(compile(open(_REAL).read(), _REAL, "exec"))
'''
INSTALL_MAIN = '''    target = sys.argv[sys.argv.index("--target") + 1]
    rc = int(os.environ.get("STUB_INSTALL_RC", "0"))
    if rc == 0 and not os.environ.get("STUB_NO_INSTALL_RECORD"):
        with open(os.path.join(target, ".bella-install.json"), "w") as f:
            f.write('{"packages": {"stubpkg": {"version": "1.0", "sha256": "00"}}}\\n')
    sys.exit(rc)'''
NODE_MAIN = '''    rc = int(os.environ.get("STUB_NODE_RC", "0"))
    if rc:
        print("node: refusing to run (fail closed) (refuse:node-imports)", file=sys.stderr)
    sys.exit(rc)'''

FAKE_DF = """#!/bin/sh
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "tmpfs 4194304 0 4000000 0% /tmp"
"""


@pytest.fixture
def bundle(tmp_path) -> Path:
    b = lib.copy_bundle(tmp_path / "bundle")
    for name, main in (("install.py", INSTALL_MAIN), ("node_check.py", NODE_MAIN)):
        (b / name).write_text(STUB.format(real=str(lib.BELLA / name), main=main))
    return b


def run_setup(bundle: Path, tmp_path: Path, **extra) -> tuple[subprocess.CompletedProcess, dict]:
    home = tmp_path / "home"
    if not (home / ".git").exists():
        home.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(home)], check=True)
        (home / ".gitignore").write_text(".cache/\n")
    fake = tmp_path / "fakebin"
    fake.mkdir(exist_ok=True)
    (fake / "df").write_text(FAKE_DF)
    (fake / "df").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not lib.scrub(k)}
    (tmp_path / "venvroot").mkdir(exist_ok=True)
    env.update(HOME=str(home), PYTHON=sys.executable, PATH=f"{fake}:{os.environ['PATH']}", CLARA_SYNC_ROOT=str(home),
               BELLA_VENV_ROOT=str(tmp_path / "venvroot"), **extra)
    r = subprocess.run(["bash", str(bundle / "session_setup.sh")], env=env, capture_output=True, text=True,
                       timeout=lib.T(300), cwd="/")
    return r, env


def test_a_finished_setup_writes_its_marker_last_and_the_venv_is_reusable(bundle, tmp_path):
    """Exit 0: the marker sits beside the venv (not in it: the sealed tree is unchanged), names exactly
    launch.SETUP_INPUTS with this bundle's hashes and both records', no temp file is left, and launch reuses the venv."""
    r, env = run_setup(bundle, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1].startswith("session_setup: session venv ready at "), r.stdout
    marker = launch.setup_marker(env)
    venv = launch.venv_python(env).parent.parent
    # The venv on local disk under BELLA_VENV_ROOT/clara-<uid> (created 0700), the marker still in the
    # cache, recording the venv's path.
    assert venv == tmp_path / "venvroot" / f"clara-{os.getuid()}" / "venv"
    st = os.lstat(venv.parent)
    assert stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700, oct(st.st_mode)
    assert marker.parent == tmp_path / "home" / ".cache" / "clara" and marker.is_file() and not marker.is_symlink()
    rec = json.loads(marker.read_text())
    assert sorted(rec) == ["inputs", "install_record", "venv", "venv_record"] and rec["venv"] == str(venv), rec
    assert list(rec["inputs"]) == sorted(launch.SETUP_INPUTS) and set(rec["inputs"]) == set(launch.SETUP_INPUTS)
    assert [p.name for p in marker.parent.iterdir() if p.name.startswith(marker.name)] == [marker.name]
    # The venv's tree outside site-packages is still the one seal-venv recorded.
    tree = json.loads((venv / node_check.VENV_RECORD).read_text())["tree"]
    assert node_check.venv_tree(venv) == tree
    assert launch.venv_reuse_problem(env, here=bundle) is None
    # Another bundle's files: built for another lock.
    (bundle / "install.py").write_text((bundle / "install.py").read_text() + "# another lock\n")
    assert launch.venv_reuse_problem(env, here=bundle) == "built for another lock (install.py changed)"


@pytest.mark.parametrize("extra, rc, line", [
    ({"STUB_INSTALL_RC": "1"}, 5, "session_setup: install.py exited 1 (refuse:install)"),
    ({"STUB_NODE_RC": "5"}, 5, "node: refusing to run (fail closed) (refuse:node-imports)"),
])
def test_a_refused_setup_leaves_no_marker_and_drops_the_old_one(bundle, tmp_path, extra, rc, line):
    """A complete build, then a rebuild whose install.py or node_check.py refuses: the script exits with that refusal,
    the old marker went before the old venv did, no new one is written, and launch will not reuse what is left."""
    r, env = run_setup(bundle, tmp_path)
    assert r.returncode == 0 and launch.setup_marker(env).exists(), r.stdout + r.stderr
    r, env = run_setup(bundle, tmp_path, **extra)
    assert r.returncode == rc and line in r.stderr, r.stdout + r.stderr
    assert launch.venv_python(env).exists() and not launch.setup_marker(env).exists()
    assert launch.venv_reuse_problem(env, here=bundle) == "no completion marker (session_setup.sh did not finish)"


def test_a_failed_marker_write_still_exits_0_but_never_says_plain_ready(bundle, tmp_path):
    """The marker writer fails (here: install.py exits 0 without its record, so the writer cannot hash it). This start's
    venv stays usable (exit 0; launch's hub_check still runs on it), but the last line says the marker is missing
    instead of the plain ready line, and no marker or temp file is left: the next start rebuilds."""
    r, env = run_setup(bundle, tmp_path, STUB_NO_INSTALL_RECORD="1")
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout.strip().splitlines()
    assert out[-1] == ("session_setup: session venv ready (completion marker not written; the next start rebuilds "
                       "the venv)"), r.stdout + r.stderr
    assert not any(ln.startswith("session_setup: session venv ready at ") for ln in out), out
    marker = launch.setup_marker(env)
    assert not marker.exists() and not [p for p in marker.parent.iterdir() if p.name.startswith(marker.name)]


def test_the_marker_is_dropped_before_the_venv_and_written_after_node_check():
    """Text order in the script: rm of the marker, then rm -rf of the venv; node_check.py's check, then the marker
    writer (its file list launch.SETUP_INPUTS), then the ready line, nothing after it."""
    lines = [ln.strip() for ln in (lib.BELLA / "session_setup.sh").read_text().splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    rm_marker = lines.index('rm -f "$marker"')
    assert lines[rm_marker + 1] == 'rm -rf "$CLARA_VENV"', lines[rm_marker:rm_marker + 2]
    node = next(i for i, ln in enumerate(lines) if '"$here/node_check.py" --target "$PYLIB"' in ln)
    inputs = next(i for i, ln in enumerate(lines) if ln.startswith("setup_inputs=("))
    assert lines[inputs] == f"setup_inputs=({' '.join(launch.SETUP_INPUTS)})", lines[inputs]
    write = next(i for i, ln in enumerate(lines) if ln.startswith('"$venv_py" -I -S -B - "$marker"'))
    ready = next(i for i, ln in enumerate(lines) if ln.startswith('ready="session_setup: session venv ready at '))
    assert node < inputs < ready < write and lines[-1] == 'echo "$ready"', lines[node:]


# -- the session venv off the network-mounted home, in this user's own dir ---------------------------

FAKE_STAT = """#!/bin/sh
if [ "$4" = "{d}" ]; then echo "0 700"; else exec /usr/bin/stat "$@"; fi
"""


@pytest.mark.parametrize("bad", ["symlink", "group", "other", "foreign", "file"])
def test_a_venv_dir_that_is_not_this_users_own_refuses_before_anything_is_built(bundle, tmp_path, bad):
    """BELLA_VENV_ROOT/clara-<uid> must be a real dir of this user's with no group or other bits: a symlink (even to a
    dir of ours), a 0750 or 0705 dir, one another uid owns (injected stat) or a file refuses with venv-place, exit 5,
    before session_setup removes or builds anything, and no marker is written."""
    root = tmp_path / "venvroot"
    root.mkdir()
    d = root / f"clara-{os.getuid()}"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    if bad == "symlink":
        d.symlink_to(elsewhere)
    elif bad == "file":
        d.write_text("")
    else:
        d.mkdir()
        d.chmod({"group": 0o750, "other": 0o705, "foreign": 0o700}[bad])
    if bad == "foreign":
        (tmp_path / "fakebin").mkdir()
        (tmp_path / "fakebin" / "stat").write_text(FAKE_STAT.format(d=d))
        (tmp_path / "fakebin" / "stat").chmod(0o755)
    r, env = run_setup(bundle, tmp_path)
    assert r.returncode == 5, r.stdout + r.stderr
    lines = r.stderr.strip().splitlines()
    assert lines[-1] == "session_setup: the session venv's dir is not this user's own (refuse:venv-place)", lines
    assert any(ln.startswith(f"env.sh: refusing: the session venv's dir {d} ") and ln.endswith("(refuse:venv-place)")
               for ln in lines), lines
    assert not (elsewhere / "venv").exists() and not launch.setup_marker(env).exists()
    if bad != "symlink" and bad != "file":
        assert not (d / "venv").exists()


def test_a_marker_for_another_venv_path_rebuilds(bundle, tmp_path):
    """The marker records the venv it vouches for: one naming another path (another session's root, or a marker from
    before the move, with no path) is not reused."""
    r, env = run_setup(bundle, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    marker = launch.setup_marker(env)
    rec = json.loads(marker.read_text())
    rec["venv"] = "/tmp/clara-0/venv"
    marker.write_text(json.dumps(rec))
    assert launch.venv_reuse_problem(env, here=bundle) == "completion marker is for another venv (/tmp/clara-0/venv)"
    del rec["venv"]
    marker.write_text(json.dumps(rec))
    assert launch.venv_reuse_problem(env, here=bundle) == "completion marker is for another venv (None)"


def test_pip_writes_its_temp_files_beside_the_venv_not_on_the_home():
    """pip --target unpacks into TMPDIR first: on the network-mounted home that is the same slow write (a testbed launch)."""
    text = (lib.BELLA / "session_setup.sh").read_text()
    assert 'export TMPDIR="${CLARA_VENV%/*}/tmp"' in text and 'export TMPDIR="$CLARA_TMP"' not in text


# one test of each kind the node's conditions broke, run under node_like's layout. Red
# at c915da9: each fails there as on testbed-gpu-1 (node_like --src on that tree).
NODE_CASES = {
    # N1: no bwrap on the node
    "tests/test_sigterm.py::test_relay_returns_only_once_run_sh_group_is_empty_under_lazy_pid1": "bwrap",
    # N2: the image holds jupyter_ai
    "tests/test_chunk.py::test_stale_temp_with_live_pid_does_not_block_resume": "passed",
    # N3: the suite runs from a sealed session venv under /tmp
    "tests/test_runsh_gate.py::test_a_real_run_bundle_names_the_venv_that_holds_the_image_sites": "passed",
    "tests/test_node_check.py::test_venv_skips_image_packages": "passed",
    # N5: the base interpreter's dir holds another python3
    "tests/test_image_pin.py::test_the_session_venv_in_a_single_uid_namespace_passes_with_its_label": "passed",
}


def test_the_suite_passes_or_node_skips_under_the_nodes_conditions(tmp_path):
    """node_like builds a testbed launch's node on this host (a cut, an image venv holding jupyter_ai, the suite run from a
    sealed session venv under a scratch root, a base whose python3 is another Python, no bwrap on PATH); there each
    NODE_CASES test passes or skips with its NODE_SKIPS reason, and the gate admits the report."""
    import gate
    import node_like

    node = node_like.build(Path(tempfile.mkdtemp(prefix="bella-node-", dir="/dev/shm")))
    try:
        r, xml = node_like.run(node, list(NODE_CASES), timeout=900)
        got = node_like.outcomes(xml)
        want = {nid: k if k == "passed" else f"skipped: {gate.NODE_SKIPS[k]}" for nid, k in NODE_CASES.items()}
        assert got == want, r.stdout[-6000:] + r.stderr[-2000:]
        assert gate.junit_problems(xml, set()) == []
        assert gate.passed_line(gate.junit_node_skips(xml)) == \
            "gate: contract suite passed, 1 node skip (bwrap 1)"
        for why in ("bwrap",):
            assert f"{gate.NODE_SKIPS[why]}: 1 test(s)" in r.stdout, r.stdout[-3000:]
        assert f"({node.python})" in r.stdout and "bwrap" not in os.listdir(node.env["PATH"])
    finally:
        node_like.remove(node)
