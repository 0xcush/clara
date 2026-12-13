"""A hard kill skips every wipe, so a job key and plaintext scratch can stay in <shm>/clara-<job>.
The operator's stop step runs crypto.py wipe-job after every run, and launch.py reaps every stale
clara-* dir before it places a key, under a node-wide flock the kernel releases when its holder
dies: a live launch holding it means nothing is reaped."""

import os
import signal
import subprocess
import sys

import pytest

import bella_testlib as lib

sys.path.insert(0, str(lib.BELLA))
import launch  # noqa: E402

HOLDER = """import fcntl, os, sys, time
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
fcntl.flock(fd, fcntl.LOCK_EX)
print("locked", flush=True)
time.sleep(600)
"""


def plant(shm, *jobs):
    for job in jobs:
        d = shm / f"clara-{job}"
        d.mkdir(mode=0o700)
        (d / "job.key").write_text("AGE-SECRET-KEY-" + "Q" * 10 + "\n")
        (d / "resume-state.bin").write_bytes(b"plaintext scratch")
    return [shm / f"clara-{job}" for job in jobs]


@pytest.fixture
def shm_env(shm, monkeypatch):
    monkeypatch.setenv("BELLA_SHM_ROOT", str(shm))
    return shm


def test_reap_wipes_every_stale_job_dir_and_logs_only_the_count(shm_env, capsys):
    dirs = plant(shm_env, "old-a", "old-b")
    n, fd = launch.reap_stale_jobs()
    try:
        assert n == 2 and fd is not None
        assert not any(d.exists() for d in dirs)
        err = capsys.readouterr().err
        assert "reaped 2 stale job dir(s)" in err and "old-a" not in err and "AGE-SECRET" not in err
    finally:
        os.close(fd)


def test_live_lock_skips_the_reap_and_a_killed_holder_releases_it(shm_env, capsys):
    dirs = plant(shm_env, "live")
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(shm_env / launch.LOCK_NAME)],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        assert launch.reap_stale_jobs() == (None, None)
        assert all(d.exists() for d in dirs)
        assert "live launch, reap skipped" in capsys.readouterr().err
    finally:
        holder.send_signal(signal.SIGKILL)
        holder.wait(timeout=lib.T(30))
    n, fd = launch.reap_stale_jobs()  # the kernel dropped the dead holder's lock
    try:
        assert n == 1 and not dirs[0].exists()
    finally:
        os.close(fd)


def test_lock_is_not_inherited_unless_passed(shm_env):
    _, fd = launch.reap_stale_jobs()
    try:
        assert not os.get_inheritable(fd)
    finally:
        os.close(fd)


@pytest.mark.parametrize("planted", [True, False], ids=["planted", "already-gone"])
def test_stop_step_wipe_job_is_idempotent(shm_env, planted):
    """The runbook's stop step, run as written: exit 0 and no clara-<job> left, twice in a row."""
    job = "stop-step"
    if planted:
        plant(shm_env, job)
    env = {"PATH": os.environ["PATH"], "BELLA_JOB": job, "BELLA_SHM_ROOT": str(shm_env)}
    for _ in range(2):
        r = subprocess.run([sys.executable, "-I", str(lib.BELLA / "crypto.py"), "wipe-job"], env=env,
                           capture_output=True, text=True, timeout=lib.T(60))
        assert r.returncode == 0, r.stderr
        assert not (shm_env / f"clara-{job}").exists()


def test_a_launch_that_cannot_take_the_lock_refuses_to_start(keys, shm_env, monkeypatch, capsys):
    """Running unlocked would leave this job's dir for the next launch to reap: with another launch
    holding the lock, the launcher places no key, starts nothing and exits 8."""
    import crypto
    from keys import blob

    monkeypatch.setattr(launch, "key_entry", lambda: blob.decode(blob.encode(str(keys.job), "hf_" + "x" * 34)))
    started = []
    monkeypatch.setattr(launch, "relay", lambda *a, **k: started.append(a) or 0)
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(shm_env / launch.LOCK_NAME)],
                              stdout=subprocess.PIPE, text=True)
    live = shm_env / f"clara-{crypto.job_name()}"  # the lock holder's run of the same job
    live.mkdir(mode=0o700, exist_ok=True)
    (live / "job.key").write_text("the live run's key\n")
    try:
        assert holder.stdout.readline().strip() == "locked"
        monkeypatch.delenv("BELLA_RECIPIENT_FILE", raising=False)
        rc = launch.main(["report", "--dry-run", "--assistant-disabled-confirmed", "--secrets"])
        assert rc == launch.KEY_EXIT and not started
        assert "one run per node at a time" in capsys.readouterr().err
        assert (live / "job.key").read_text() == "the live run's key\n"  # the refused launch wiped nothing
    finally:
        holder.send_signal(signal.SIGKILL)
        holder.wait(timeout=lib.T(30))
