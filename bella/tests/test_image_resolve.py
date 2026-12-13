"""With no recorded interpreter (image.toml python = ""), a real run resolves the image's Python at
start: the session venv's base, then image.toml's candidates in order. A candidate must be an ELF
binary outside $HOME and the temp dirs reporting the pinned series, and its realpath and every dir
above it root-owned with no group or other write bit and not writable by this user. The first that
passes is used and goes to the encrypted run record. None matching exits 5. A recorded path is the
only one tried. A resume on a different interpreter than the job's record names exits 9.

The operator host has no root-owned Python 3.11 and the tests run without root, so the passing interpreter
here is the system /usr/bin/python3.12 with the bundle's series set to 3.12; uv's 3.11, which the
other real-run tests use, is user-owned and is the refused case. node_check.py is stubbed to pass
(the test venv holds no locked wheels)."""

import json
import subprocess
import os
import re
import sys
from pathlib import Path

import pytest

import bella_testlib as lib
from test_runsh_gate import probe_bundle

ROOT_PY = "/usr/bin/python3.12"
ROOT_PY_LINK = "/usr/bin/python3"
USER_PY = sys.executable  # uv's 3.11 under the real home, outside the run's $HOME: user-owned

pytestmark = pytest.mark.skipif(not (os.path.exists(ROOT_PY) and os.stat(ROOT_PY).st_uid == 0),
                                reason="needs a root-owned /usr/bin/python3.12")


def configure(bundle, python="", candidates=(), series="3.12", session_venv=None):
    toml = bundle / "image.toml"
    text = re.sub(r'(?m)^python = ".*"$', f'python = "{python}"', toml.read_text())
    text = re.sub(r'(?m)^candidates = \[.*\]$', f"candidates = {json.dumps(list(candidates))}", text)
    text = re.sub(r'(?m)^version = "3\.11"$', f'version = "{series}"', text)
    if session_venv is not None:
        text = re.sub(r'(?m)^session_venv = ".*"$', f'session_venv = "{session_venv}"', text)
    toml.write_text(text)
    (bundle / "node_check.py").write_text("import sys\n\nsys.exit(0)\n")
    lib.stamp_bundle(bundle)


def run(env, script):
    return lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)


def record(keys) -> str:
    return keys.decrypt(keys.real_out / "commands.log.age").decode()


def test_first_root_owned_candidate_is_used_and_recorded(keys, tmp_path):
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    configure(bundle, candidates=["/nonexistent/python3.12", USER_PY, ROOT_PY, ROOT_PY_LINK])
    r = run(env, script)
    out = r.stdout + r.stderr
    assert f"run: image interpreter {ROOT_PY} ({ROOT_PY}), Python 3.12." in r.stdout and ", resolved" in r.stdout, out
    assert "candidate /nonexistent/python3.12: missing" in r.stderr
    assert f"candidate {USER_PY}: " in r.stderr and "is not root-owned" in r.stderr  # refused before it is run
    assert re.search(rf"image interpreter {re.escape(ROOT_PY)} realpath {re.escape(ROOT_PY)} python 3\.12\.\d+ resolved",
                     record(keys)), out


def test_user_writable_dir_outside_the_prefixes_is_refused(keys, tmp_path):
    """The realpath of uv's 3.11 is under the real home, not the run's $HOME, and not in a temp dir:
    the prefix check passes it, the ownership check refuses it."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    configure(bundle, candidates=[USER_PY], series="3.11")
    r = run(env, script)
    assert r.returncode == 5, r.stdout + r.stderr
    assert "is not root-owned" in r.stderr and "under " not in r.stderr
    assert "no image interpreter candidate matches Python 3.11" in r.stderr


def test_session_venv_base_is_tried_first(keys, tmp_path):
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    venv = tmp_path / "venv-sesion"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\ninclude-system-site-packages = false\n")
    configure(bundle, candidates=["/nonexistent/python3.12"], session_venv=str(venv))
    r = run(env, script)
    assert "run: image interpreter /usr/bin/python3 " in r.stdout, r.stdout + r.stderr
    assert "/nonexistent" not in r.stderr


def test_wrong_minor_only_exits_5(keys, tmp_path):
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    configure(bundle, candidates=[ROOT_PY], series="3.11")
    r = run(env, script)
    assert r.returncode == 5, r.stdout + r.stderr
    assert "reports Python '3.12" in r.stderr and "no image interpreter candidate matches Python 3.11" in r.stderr


def test_no_candidate_exits_5_before_any_record(keys, tmp_path):
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    configure(bundle, candidates=["/nonexistent/a", "relative/python3"])
    r = run(env, script)
    assert r.returncode == 5 and "no image interpreter candidate matches" in r.stderr, r.stdout + r.stderr
    assert "relative/python3: not an absolute path" in r.stderr
    assert not (keys.real_out / "commands.log.age").exists()


def test_recorded_path_is_the_only_one_tried(keys, tmp_path):
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    configure(bundle, python="/nonexistent/python3.12", candidates=[ROOT_PY])
    r = run(env, script)
    assert r.returncode == 5 and "image interpreter /nonexistent/python3.12: missing" in r.stderr, r.stdout + r.stderr
    assert "candidate" not in r.stderr


def test_resume_must_run_on_the_recorded_interpreter(keys, tmp_path):
    """The job's record names the interpreter it started on; a resume with another path (here the
    same binary through its python3 link) exits 9, the same one resumes."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    configure(bundle, candidates=[ROOT_PY])
    r = run(env, script)
    assert ", resolved" in r.stdout and r.returncode != 9, r.stdout + r.stderr
    configure(bundle, python=ROOT_PY_LINK)
    r = run(env, script)
    assert r.returncode == 9, r.stdout + r.stderr
    assert f"image interpreter changed since this job's last run: was {ROOT_PY}" in r.stderr
    configure(bundle, python=ROOT_PY)
    r = run(env, script)
    assert r.returncode != 9 and ", recorded" in r.stdout, r.stdout + r.stderr


def test_a_symlink_candidate_runs_its_checked_realpath(keys, tmp_path):
    """A candidate named through a symlink in a user-writable dir is checked by its realpath, and
    that realpath is what runs from then on: retargeting the link afterwards changes nothing. The
    record keeps the name, so a resume through another name still exits 9."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    link = Path.home() / f".bella-test-link-{os.getpid()}"  # the real home: not the run's $HOME
    link.symlink_to(ROOT_PY)
    try:
        configure(bundle, candidates=[str(link)])
        r = run(env, script)
        assert f"run: image interpreter {link} ({ROOT_PY}), Python 3.12." in r.stdout, r.stdout + r.stderr
        assert f"image interpreter {link} realpath {ROOT_PY} " in record(keys)
    finally:
        link.unlink()


def test_resume_with_the_record_deleted_fails_closed(keys, tmp_path):
    """Earlier encrypted state in the output dir and no run record naming an interpreter: exit 10,
    before any stage. An empty output dir is a first run and resolves."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    configure(bundle, candidates=[ROOT_PY])
    r = run(env, script)
    assert ", resolved" in r.stdout, r.stdout + r.stderr
    assert any(p.suffix == ".age" for p in keys.real_out.rglob("*") if p.name != "commands.log.age")
    (keys.real_out / "commands.log.age").unlink()
    r = run(env, script)
    assert r.returncode == 10, r.stdout + r.stderr
    assert "earlier encrypted state here but no run record naming its image interpreter" in r.stderr


def test_owner_checked_realpath_is_the_one_that_runs_after_a_retarget(tmp_path):
    """run.sh resolves a candidate once and runs that realpath: the version probe and every later
    exec take the resolved path, so retargeting the symlink after the checks changes nothing."""
    text = (lib.BELLA / "run.sh").read_text()
    loop = text[text.index("for cand in \"${tried[@]}\"; do"):text.index("if [ -z \"$image_py\" ]; then")]
    assert 'cand_real="$(realpath -e -- "$cand"' in loop and loop.count("realpath") == 1
    assert 'image_problem "$cand" "$cand_real"' in loop and 'real_image="$cand_real"' in loop
    fn = text[text.index("    image_problem() {"):text.index("    owner_problem() {")]
    assert "realpath -e" not in fn and '"$real" -I -S -B' in fn
    assert '[ "$image_source" = resolved ] && image_py="$real_image"' in text


@pytest.mark.parametrize("where", ["target-dir", "link-dir"])
def test_recorded_path_in_an_other_writable_dir_is_refused(keys, tmp_path, where):
    """A recorded path runs as written (a venv's python is a symlink), so its whole chain is checked
    once before exec: the link and its realpath, and every dir above both, owned by root or this
    user and never other-writable. Planted under the real home (outside the run's $HOME and the
    temp dirs, whose sticky 1777 would refuse first)."""
    import shutil

    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    base = Path.home() / f".bella-test-chain-{os.getpid()}"
    ok_dir, bad_dir = base / "ok", base / "open"
    ok_dir.mkdir(parents=True)
    bad_dir.mkdir()
    for x in (base, ok_dir):  # explicit modes: not the umask's (0002 under srt)
        x.chmod(0o755)
    bad_dir.chmod(0o777)
    try:
        if where == "target-dir":
            target = bad_dir / "python3.11"
            shutil.copy2(os.path.realpath(USER_PY), target)
            link = ok_dir / "python"
        else:
            target = Path(os.path.realpath(USER_PY))
            link = bad_dir / "python"
        link.symlink_to(target)
        configure(bundle, python=str(link), series="3.11")
        r = run(env, script)
        assert r.returncode == 5, r.stdout + r.stderr
        assert f"image interpreter {link}: {bad_dir} is other-writable" in r.stderr
    finally:
        bad_dir.chmod(0o755)
        shutil.rmtree(base)


def test_recorded_path_through_a_symlinked_ancestor_checks_the_physical_dir(keys, tmp_path):
    """A recorded path whose ancestor is a symlink into an other-writable dir: the lexical chain
    looks clean, the physical dir holding the interpreter link is what the check refuses."""
    import shutil

    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    base = Path.home() / f".bella-test-anc-{os.getpid()}"
    ok_dir, open_dir = base / "ok", base / "open"
    (open_dir / "bin").mkdir(parents=True)
    ok_dir.mkdir()
    for x in (base, ok_dir):  # explicit modes: not the umask's (0002 under srt)
        x.chmod(0o755)
    open_dir.chmod(0o777)
    try:
        (ok_dir / "data").symlink_to(open_dir)
        (open_dir / "bin" / "python").symlink_to(os.path.realpath(USER_PY))
        recorded = ok_dir / "data" / "bin" / "python"
        configure(bundle, python=str(recorded), series="3.11")
        r = run(env, script)
        assert r.returncode == 5, r.stdout + r.stderr
        assert f"image interpreter {recorded}: {open_dir} is other-writable" in r.stderr
    finally:
        open_dir.chmod(0o755)
        shutil.rmtree(base)


def test_recorded_symlink_loop_is_refused(keys, tmp_path):
    """A recorded path that is a symlink loop refuses (exit 5, naming the path); it never passes."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    loop = Path.home() / f".bella-test-loop-{os.getpid()}"
    loop.symlink_to(loop)
    try:
        configure(bundle, python=str(loop), series="3.11")
        r = run(env, script)
        assert r.returncode == 5 and f"image interpreter {loop}: " in r.stderr, r.stdout + r.stderr
    finally:
        loop.unlink()


def test_recorded_path_through_a_mid_path_symlink_with_dotdot_checks_every_dir_walked(keys, tmp_path):
    """A symlink that is not the last component, whose target passes through a dir another party
    controls and climbs out with `..`: lexical chains and realpaths never see that dir; resolving
    component by component, as the kernel does, enters it and refuses."""
    import shutil

    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    real = Path(os.path.realpath(USER_PY))
    base = Path.home() / f".bella-test-mid-{os.getpid()}"
    ok_dir, open_dir = base / "ok", base / "open"
    (open_dir / "scratch").mkdir(parents=True)
    ok_dir.mkdir()
    for x in (base, ok_dir):  # explicit modes: not the umask's (0002 under srt)
        x.chmod(0o755)
    open_dir.chmod(0o777)
    try:
        up = "../" * (len((open_dir / "scratch").parts) - 1)
        (ok_dir / "pybin").symlink_to(f"{open_dir}/scratch/{up}{str(real.parent).lstrip('/')}")
        (ok_dir / "python").symlink_to(ok_dir / "pybin" / real.name)
        assert os.path.realpath(ok_dir / "python") == str(real)
        configure(bundle, python=str(ok_dir / "python"), series="3.11")
        r = run(env, script)
        assert r.returncode == 5, r.stdout + r.stderr
        assert f"image interpreter {ok_dir / 'python'}: {open_dir} is other-writable" in r.stderr
    finally:
        open_dir.chmod(0o755)
        shutil.rmtree(base)
