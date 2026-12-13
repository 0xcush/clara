"""One run of a job at a time: run.sh's flock on <shm>/clara-<job>/run.lock.

A kernel that is SIGKILLed (a restart, the OOM killer) runs no handler: run.sh, started in its own session by
launch.relay, goes on as an orphan holding the GPU and the job's checkpoint dir, and a relaunch from the notebook would
write a second checkpoint stream beside it. So run.sh takes an exclusive flock on LOCK_NAME in the job's tmpfs dir
before it decrypts, stages or seals anything, and records its pid and process group in the file. Every process of the
run inherits the fd, so the kernel releases the lock only when the last of them is gone, however each ends; a lock file
whose holder died blocks nothing. While it is held, a launch of the same job (launch.py's check before any key entry,
and run.sh's own) refuses with one line naming the live group, `(refuse:job-live)`, and so do the Stop steps that would
remove the job dir under it (crypto.py wipe-job; preflight.py --after-wipe reports it). Ending the orphan is one
explicit operator action, never a side effect of a relaunch: `crypto.py stop-job` (STOP_CMD) sends SIGTERM to the
group, waits up to STOP_GRACE_S for the checkpoint, sends SIGKILL only after that, and confirms the group is gone.

Stdlib only: the launcher's interpreter (the image's) and preflight.py import it too."""

from __future__ import annotations

import fcntl
import os
import re
import signal
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path

LOCK_NAME = "run.lock"
# The platform sends SIGTERM and SIGKILLs 90 s later (RUN_CONTRACT.md R2; our job exits within 60 s of the signal).
STOP_GRACE_S = 90.0
# What the operator types in a temporary cell (TESTBED.md, steps 12 and 22). The session venv's interpreter: the
# checkpoint check needs pyrage, which the image's lacks; the bundle's crypto.py, unpacked beside the venv on local
# disk (the launcher cell). IPython hands `$(id -u)` to the shell as written.
STOP_CMD = "!BELLA_JOB={job} /tmp/clara-$(id -u)/venv/bin/python -I -B /tmp/clara-$(id -u)/bella/crypto.py stop-job"


def session_venv(environ) -> Path:
    """env.sh's CLARA_VENV on a real run: BELLA_VENV_ROOT (default /tmp, never TMPDIR)/clara-<uid>/venv, on local disk
    rather than the network-mounted home (a testbed run: one wheel took 0.9 s into /tmp, over 240 s into ~/.cache/clara)."""
    return Path(environ.get("BELLA_VENV_ROOT") or "/tmp") / f"clara-{os.getuid()}" / "venv"
RECORD_RE = re.compile(rb"pid (\d+) pgid (\d+)\n", re.ASCII)


class LockError(Exception):
    pass


@dataclass
class Live:
    """A held run lock: the pid and group run.sh recorded, and the groups of every process that has the file open."""
    path: Path
    pid: int | None
    pgid: int | None
    groups: set[int] = field(default_factory=set)

    @property
    def group(self) -> int | None:
        """The group to name and to stop: the recorded one while a process of it holds the file, else the holders'."""
        if self.pgid is not None and (self.pgid in self.groups or not self.groups):
            return self.pgid
        return min(self.groups) if self.groups else None


def lock_path(job_dir: Path) -> Path:
    return Path(job_dir) / LOCK_NAME


def read_record(path: Path) -> tuple[int | None, int | None]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return None, None
    try:
        m = RECORD_RE.fullmatch(os.read(fd, 128))
    finally:
        os.close(fd)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def holders(path: Path, proc: Path = Path("/proc")) -> dict[int, int]:
    """{pid: pgid} of every process this user can see that has `path` open (by device and inode)."""
    try:
        st = os.stat(path)
    except OSError:
        return {}
    want, out = (st.st_dev, st.st_ino), {}
    for d in os.listdir(proc):
        if not d.isdigit():
            continue
        try:
            fds = os.listdir(proc / d / "fd")
        except OSError:
            continue
        for fd in fds:
            try:
                fst = os.stat(proc / d / "fd" / fd)
            except OSError:
                continue
            if (fst.st_dev, fst.st_ino) == want:
                try:
                    out[int(d)] = os.getpgid(int(d))
                except OSError:
                    pass
                break
    return out


def held(path: Path) -> bool:
    """Whether a live process holds the run lock. A missing file, or a link in its place, holds nothing."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)  # also drops the probe's shared lock
    return False


def live(job_dir: Path) -> Live | None:
    """The live run holding this job's lock, or None."""
    path = lock_path(job_dir)
    if not held(path):
        return None
    pid, pgid = read_record(path)
    return Live(path, pid, pgid, set(holders(path).values()))


def prepare(job_dir: Path) -> Path:
    """Create the lock file in the (already checked, private) job dir, never through a link; return its path."""
    path = lock_path(job_dir)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
            raise LockError(f"{path}: not a regular file of uid {os.getuid()}")
    finally:
        os.close(fd)
    return path


def acquire(fd: int, path: Path, pid: int) -> Live | None:
    """Take the exclusive lock on `fd`, which run.sh opened on `path` and keeps; record pid and its group. None when
    taken; the holder when another run has it. The lock belongs to run.sh's open file, so it outlives this process."""
    st, lst = os.fstat(fd), os.lstat(path)
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (lst.st_dev, lst.st_ino):
        raise LockError(f"{path}: fd {fd} is not that regular file")
    if st.st_uid != os.getuid():
        raise LockError(f"{path}: owned by uid {st.st_uid}, not {os.getuid()}")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        rpid, rpgid = read_record(path)
        return Live(path, rpid, rpgid, set(holders(path).values()))
    os.ftruncate(fd, 0)
    os.pwrite(fd, f"pid {pid} pgid {os.getpgid(pid)}\n".encode(), 0)
    return None


def refusal(who: str, job: str, run: Live) -> str:
    """The one line a launch or a Stop step prints for a live run; it names the live group."""
    group = "unknown" if run.group is None else str(run.group)
    pid = "" if run.pid is None else f" (run.sh pid {run.pid})"
    # Fits the exit line's log block (heartbeat.LOG_MAX, 300) for a job name up to 40 chars and 7-digit pids.
    return f"{who}: job {job} still running in process group {group}{pid}; nothing ran; stop it: " \
           f"{STOP_CMD.format(job=job)} (refuse:job-live)"


def group_alive(pgid: int, proc: Path = Path("/proc")) -> bool:
    """Whether any process of the group is still running. Zombies are not: they hold no file, GPU or lock, and an
    orphan's are reaped by init, but a stand-in's parent may not have reaped it yet."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    for d in os.listdir(proc):
        if not d.isdigit():
            continue
        try:
            fields = (proc / d / "stat").read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if len(fields) > 2 and fields[2] == str(pgid) and fields[0] != "Z":
            return True
    return False


def stop(run: Live, say, grace_s: float = STOP_GRACE_S, poll_s: float = 0.2, tick_s: float = 15.0) -> bool:
    """SIGTERM to every group holding the lock, wait up to grace_s for them to end (the job checkpoints, seals and
    wipes), SIGKILL whatever is left only after that, then confirm each group is gone. True when all are gone."""
    groups = sorted(run.groups or ({run.pgid} if run.pgid is not None else set()))
    if not groups:
        say("crypto: stop-job: the lock is held but no process holding it is visible to this user; nothing signalled")
        return False
    own = os.getpgid(0)
    if own in groups:
        say(f"crypto: stop-job: process group {own} is this command's own; nothing signalled")
        return False
    for g in groups:
        try:
            os.killpg(g, signal.SIGTERM)
        except ProcessLookupError:
            pass
    say(f"crypto: stop-job: SIGTERM sent to process group {', '.join(map(str, groups))}; waiting up to "
        f"{grace_s:g} s for the checkpoint")
    t0 = last = time.monotonic()
    while any(group_alive(g) for g in groups) and time.monotonic() - t0 < grace_s:
        time.sleep(poll_s)
        if time.monotonic() - last >= tick_s:  # a temporary cell prints, so the idle cull sees it
            say(f"crypto: stop-job: waiting, {time.monotonic() - t0:.0f} s")
            last = time.monotonic()
    left = [g for g in groups if group_alive(g)]
    if left:
        say(f"crypto: stop-job: process group {', '.join(map(str, left))} still alive after {grace_s:g} s; SIGKILL")
        for g in left:
            try:
                os.killpg(g, signal.SIGKILL)
            except ProcessLookupError:
                pass
        t1 = time.monotonic()
        while any(group_alive(g) for g in left) and time.monotonic() - t1 < 10:
            time.sleep(poll_s)
    gone = True
    for g in groups:
        if group_alive(g):
            gone = False
            say(f"crypto: stop-job: process group {g} is still alive")
        else:
            say(f"crypto: stop-job: process group {g} gone after {time.monotonic() - t0:.1f} s")
    return gone and not held(run.path)
