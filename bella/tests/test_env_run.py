"""env.sh path guards, run.sh stage markers and key checks, script help."""

import os
import subprocess
import sys

import pytest

import bella_testlib as lib

BELLA = lib.BELLA
PATH_VARS = {"CLARA_OUT", "CLARA_CACHE", "CLARA_TMP", "CLARA_SYNC_ROOT", "HF_HOME", "PYLIB", "PIP_CACHE_DIR",
             "TRITON_CACHE_DIR"}


def source_env(home, **env):
    base = {k: v for k, v in os.environ.items() if k not in PATH_VARS}
    script = f'source "{BELLA}/env.sh" && echo "OUT=$CLARA_OUT HF=$HF_HOME LIB=$PYLIB SYNC=$CLARA_SYNC_ROOT"'
    return subprocess.run(["bash", "-c", script], env={**base, "HOME": str(home), **env},
                          capture_output=True, text=True, timeout=lib.T(60))


def git_init(path):
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)


def test_defaults_outside_git_are_accepted(tmp_path):
    r = source_env(tmp_path)
    assert r.returncode == 0, r.stderr
    c = f"{tmp_path}/.cache/clara"
    # The session venv off the home: BELLA_VENV_ROOT/clara-<uid>/venv (bella_testlib's per-process root here).
    v = f"{os.environ['BELLA_VENV_ROOT']}/clara-{os.getuid()}/venv"
    assert f"OUT={c}/out HF={c}/hf LIB={v}/lib/python3.11/site-packages SYNC={tmp_path}" in r.stdout


def test_home_as_synced_git_repo_is_refused(tmp_path):
    # The testbed case: home is a git repo pushed on session stop.
    git_init(tmp_path)
    r = source_env(tmp_path)
    assert r.returncode != 0
    for var in ("CLARA_OUT", "CLARA_TMP", "HF_HOME", "PIP_CACHE_DIR", "TRITON_CACHE_DIR"):
        assert f"refusing: {var}=" in r.stderr
    assert "refusing: CLARA_VENV=" not in r.stderr  # off the home: never in the synced tree
    assert "add to" in r.stderr and "/.cache/clara/out/" in r.stderr
    assert not (tmp_path / ".gitignore").exists()  # never edits the user's .gitignore


def test_ignored_paths_in_git_repo_are_accepted(tmp_path):
    git_init(tmp_path)
    (tmp_path / ".gitignore").write_text(".cache/\n")
    r = source_env(tmp_path)
    assert r.returncode == 0, r.stderr


def test_proyectos_is_refused_even_if_ignored(tmp_path):
    git_init(tmp_path)
    (tmp_path / ".gitignore").write_text("*\n")
    r = source_env(tmp_path, CLARA_OUT=str(tmp_path / "proyectos" / "p" / "out"))
    assert r.returncode != 0 and "~/proyectos" in r.stderr


def test_executing_env_sh_is_refused():
    r = subprocess.run(["bash", str(BELLA / "env.sh")], capture_output=True, text=True)
    assert r.returncode == 2 and "source this file" in r.stderr


def test_run_sh_stage_markers(keys):
    env = lib.make_env(keys)
    first = lib.run_sh(env, "bench", "--dry-run")
    assert first.returncode == 0, first.stdout + first.stderr
    marker = keys.root / "out" / "state" / "bench.done.age"
    assert b"bench.py" in keys.decrypt(marker)
    assert "bench already done" in lib.run_sh(env, "bench", "--dry-run").stdout
    forced = lib.run_sh(env, "bench", "--dry-run", "--force")
    assert forced.returncode == 0 and "run: bench\n" in forced.stdout
    assert lib.run_sh(env, "bogus").returncode == 2
    assert lib.run_sh(env, "lora", "--resume-from", "s3").returncode == 2


def test_run_sh_refuses_without_keys(keys, tmp_path):
    # A bundle cut while recipient.txt is the placeholder: nothing real can run.
    script, env, bundle = lib.real_run(keys, tmp_path / "real", recipient=False)
    (bundle / "keys" / "recipient.txt").write_text("# the operator host age recipient\nPLACEHOLDER\n")
    lib.stamp_bundle(bundle)
    del env["BELLA_AGE_KEY"]
    r = lib.run_sh(env, "bench", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 8 and "placeholder" in r.stderr
    # No job identity anywhere (env, file, tmpfs): refused too.
    env = lib.make_env(keys)
    del env["BELLA_AGE_KEY"]
    r = lib.run_sh(env, "bench", "--dry-run")
    assert r.returncode == 8 and "no job identity" in r.stderr
    assert not (keys.root / "out" / "bench.json.age").exists()


@pytest.mark.parametrize("script", ["install.py", "bench.py", "lora_smoke.py", "report.py", "manifest.py",
                                    "preflight.py", "node_check.py", "pack.py", "crypto.py", "assistant.py",
                                    "heartbeat.py", "launch.py", "tools/new_job_key.py"])
def test_scripts_have_help(script):
    r = subprocess.run([sys.executable, str(BELLA / script), "--help"], capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.returncode == 0 and "usage" in r.stdout


@pytest.mark.parametrize("mode, ok", [(0o700, True), (0o750, False), (0o705, False), (0o710, False)])
def test_the_session_venv_dir_is_this_users_with_no_group_or_other_bits(tmp_path, mode, ok):
    """env.sh makes BELLA_VENV_ROOT/clara-<uid> 0700 when missing and otherwise holds it to that: exit 5 with its
    tagged line before anything is created in it."""
    root = tmp_path / "root"
    d = root / f"clara-{os.getuid()}"
    d.mkdir(parents=True)
    d.chmod(mode)
    (tmp_path / "home").mkdir()
    try:
        r = source_env(tmp_path / "home", BELLA_VENV_ROOT=str(root))
    finally:
        d.chmod(0o700)
    if ok:
        assert r.returncode == 0 and f"LIB={d}/venv/lib/python3.11/site-packages" in r.stdout, r.stderr
    else:
        assert r.returncode == 5 and r.stderr.strip() == (
            f"env.sh: refusing: the session venv's dir {d} has mode {mode:o}, not 700 (refuse:venv-place)"), r.stderr
        assert not (d / "venv").exists()
