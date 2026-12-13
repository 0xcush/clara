"""Scrub secrets from anything a bella job prints or writes: heartbeat lines, launcher output,
logs and reports all pass through redact(). run.sh pipes its own stdout and stderr through
`python -I -u bella/redact.py`, so a direct run is filtered too.

age identities are bech32 and case-insensitive: both cases are masked, whatever their source
(BELLA_AGE_KEY or a key file the process never exported)."""

from __future__ import annotations

import os
import re
import signal
import sys

# Variables whose values are secret wherever they appear. CLARA_HF_TOKEN_ENV names the variable the
# platform injects the Hugging Face token into.
SECRET_ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "BELLA_AGE_KEY")
PATTERNS = [
    re.compile(r"AGE-SECRET-KEY-1[0-9A-Z]{20,}", re.I),
    # Anywhere in a word: 'xhf_...' still carries the token.
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
]
MASK = "[REDACTED]"


def secret_values() -> list[str]:
    names = set(SECRET_ENV)
    if custom := os.environ.get("CLARA_HF_TOKEN_ENV"):
        names.add(custom)
    vals = [os.environ.get(n, "") for n in names]
    # Longest first so a value that contains another is masked whole.
    return sorted({v for v in vals if len(v) >= 8}, key=len, reverse=True)


def redact(text: str) -> str:
    for v in secret_values():
        text = text.replace(v, MASK)
    for p in PATTERNS:
        text = p.sub(MASK, text)
    return text


def say(*parts: object, file=None) -> None:
    print(redact(" ".join(str(p) for p in parts)), file=file or sys.stdout, flush=True)


# run.sh's filters run with --supervise: a job whose reader (the kernel's relay) is gone has no supervisor left and
# must not hold the GPU. run.sh prints and logs the reason; the deadline is the
# platform's grace, after which the watchdog SIGKILLs the group and seals and wipes in run.sh's place.
READER_GONE = "reader gone: kernel died"
DEADLINE_S = 90.0


def deadline_s() -> float:
    # A dry run (tests) may shorten it; a real run's environment never carries the variable past run.sh's re-exec.
    if os.environ.get("BELLA_DRY_RUN") == "1" and (v := os.environ.get("BELLA_READER_DEADLINE_S")):
        return float(v)
    return DEADLINE_S


def _alive(pid: int, group: bool) -> bool:
    try:
        (os.killpg if group else os.kill)(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if group:
        return True
    try:  # a run.sh that has exited but is not yet reaped by its parent is gone
        with open(f"/proc/{pid}/stat", "rb") as fh:
            return fh.read().rsplit(b")", 1)[1].split()[0] != b"Z"
    except (OSError, IndexError):
        return False


def _signal(pid: int, group: bool, sig: int) -> None:
    try:
        (os.killpg if group else os.kill)(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


# run.sh writes the launch receipt's seal arguments (--out, --config, --hub; NUL-separated, no secret among them) into
# the job's tmpfs dir once the receipt is open; the watchdog seals with them in cleanup's place. Wiped with the dir.
RECEIPT_ARGS = "receipt.args"
KILLED_EXIT = 128 + signal.SIGKILL


def receipt_args(environ=os.environ) -> list[str] | None:
    """The receipt's seal arguments run.sh recorded for this job, or None (no receipt open: a dry run, or a run
    stopped before the open)."""
    d = os.path.join(environ.get("BELLA_SHM_ROOT") or "/dev/shm", f"clara-{environ.get('BELLA_JOB') or 'smoke'}")
    try:
        fd = os.open(os.path.join(d, RECEIPT_ARGS), os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as fh:
        data = fh.read(1 << 16)
    *parts, last = data.split(b"\0")
    if last or not parts:
        return None
    return [p.decode("utf-8", "surrogateescape") for p in parts]


def final_seal(why: str) -> None:
    """What run.sh's EXIT trap would have done, after the group is gone, in its order: log `why`, close the launch
    receipt with the run's real exit (137, SIGKILL) and the reason, seal CLARA_OUT (so the index covers the receipt),
    wipe the job's tmpfs dir. Best effort, each step bounded."""
    import subprocess
    import time

    here = os.path.dirname(os.path.abspath(__file__))
    py = sys.executable
    out = os.environ.get("CLARA_OUT", "")

    def run(*args: str, stdin: bytes | None = None) -> int:
        try:
            return subprocess.run([py, "-B", *args], input=stdin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  timeout=60).returncode
        except (OSError, subprocess.SubprocessError):
            return -1

    if out and os.path.isdir(out) and run(f"{here}/crypto.py", "check") == 0:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        run(f"{here}/crypto.py", "append", f"{out}/commands.log.age", stdin=f"{stamp}\t{why}\n".encode())
        if (args := receipt_args()) is not None:
            run(f"{here}/launch_receipt.py", "seal", "--exit", str(KILLED_EXIT), "--reason", "reader-gone", *args)
        run(f"{here}/pack.py", "seal", "--out", out)
    run(f"{here}/crypto.py", "wipe-job")


def watchdog(target: int, group: bool, deadline: float, mutex: int) -> None:
    """In its own session, outside the group it watches: wait for the group to go, up to `deadline`, holding the
    flock on `mutex` so is_gone() answers; then SIGKILL it, wait for it to go, and seal and wipe in run.sh's place."""
    import time

    t0 = time.monotonic()
    while time.monotonic() - t0 < deadline:
        if not _alive(target, group):
            return
        time.sleep(0.2)
    _signal(target, group, signal.SIGKILL)
    t1 = time.monotonic()
    while _alive(target, group) and time.monotonic() - t1 < 10:
        time.sleep(0.1)
    what = f"process group {target}" if group else f"run.sh pid {target}"
    final_seal(f"{READER_GONE}; {what} still alive {deadline:.0f} s after it; SIGKILL, then sealed and wiped by the "
               "output filter's watchdog")


def spawn_watchdog(target: int, group: bool, keep: int) -> None:
    """Double fork: the watchdog is reparented away from the group and leaves no zombie in it."""
    pid = os.fork()
    if pid:
        os.waitpid(pid, 0)
        return
    try:
        os.setsid()
        if os.fork():
            os._exit(0)
        null = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        os.closerange(3, keep)
        os.closerange(keep + 1, 65536)
        watchdog(target, group, deadline_s(), keep)
    finally:
        os._exit(0)


# A file, not an abstract AF_UNIX socket: sandboxes that filter socket(2) refuse AF_UNIX (orchd's harness, EPERM), and
# a stop that cannot start leaves the orphan this exists to end.
GONE_NAME = "reader-gone.{runsh}"


def mutex_path(runsh: int, environ=os.environ) -> str:
    # In the job's tmpfs dir, wiped with it at the run's end (run.sh's cleanup or the watchdog's final_seal).
    d = os.path.join(environ.get("BELLA_SHM_ROOT") or "/dev/shm", f"clara-{environ.get('BELLA_JOB') or 'smoke'}")
    return os.path.join(d, GONE_NAME.format(runsh=runsh))


def reader_gone(runsh: int) -> None:
    """Once per run.sh (the other filter may see it too): start the deadline, then SIGTERM run.sh's group so every
    stage checkpoints at its next step boundary and exits; run.sh's TERM trap asks is_gone() why, prints and logs the
    reason, and its EXIT trap seals and wipes as on any stop. One signal only: bash drops a second trapped signal that
    arrives with it (a USR1 beside the TERM never ran its trap). The first filter takes an exclusive flock on
    mutex_path and hands it to the watchdog, which holds it until it ends; a lock file whose holder died answers no."""
    import fcntl

    if os.getppid() != runsh:  # run.sh is already gone; nothing to stop
        return
    group = os.getpgid(0) == runsh  # run.sh leads our group (launch.relay's own session); else signal it alone
    try:
        # No O_CREAT of the dir: before run.sh's run lock there is no job dir, and after its wipe none is wanted.
        mutex = os.open(mutex_path(runsh), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError:
        # No job dir yet (the reader died before run.sh's run lock) or it is unusable: nothing has run and no key is
        # placed, so stop run.sh all the same, with no watchdog; a run that went on would have no supervisor.
        _signal(runsh, group, signal.SIGTERM)
        return
    try:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:  # the other filter got there first
        os.close(mutex)
        return
    spawn_watchdog(runsh, group, mutex)
    os.close(mutex)  # the watchdog's copy shares the open file description, and with it the lock
    _signal(runsh, group, signal.SIGTERM)


def is_gone(runsh: int) -> bool:
    """Whether a filter of run.sh `runsh` saw its reader go: its watchdog holds the flock while the run lives."""
    import fcntl

    try:
        fd = os.open(mutex_path(runsh), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        os.close(fd)
    return False


def _write_all(fd: int, data: bytes) -> None:
    while data:
        data = data[os.write(fd, data):]


# --probe (a100_check's `reader` preflight check, before any key on run 1): the filter's own detection, on whatever
# stdout the launcher hands it, with the stop replaced by one report line on stderr. It never signals anything.
PROBE_READY = b"redact: probe ready\n"
PROBE_SEEN = "redact: probe: reader gone seen ({how})"


def _events(ev: int) -> str:
    import select

    return "|".join(n for n in ("POLLERR", "POLLHUP", "POLLNVAL") if ev & getattr(select, n)) or f"event {ev:#x}"


def main(argv: list[str] | None = None) -> int:
    import errno
    import select

    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--reader-gone"]:  # run.sh's TERM trap: 0 when the stop came from a dead reader
        return 0 if is_gone(int(argv[1])) else 1
    supervise, probe = "--supervise" in argv, "--probe" in argv
    # As run.sh's output filter: outlive any signal to the process group, end at EOF.
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    runsh = os.getppid()
    fin, fout = sys.stdin.fileno(), sys.stdout.fileno()
    poll = select.poll()
    poll.register(fin, select.POLLIN)
    # No events asked for: POLLERR/POLLHUP still come, once the reader has closed its end.
    poll.register(fout, 0)
    buf, muted = b"", False

    def gone(how: str) -> None:
        # Keep draining to EOF, so run.sh and the stage never die of SIGPIPE past their traps (that left the job key
        # in tmpfs and cut the run short unsealed).
        nonlocal muted
        if muted:
            return
        muted = True
        poll.unregister(fout)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, fout)
        os.close(null)
        if probe:
            _write_all(sys.stderr.fileno(), (PROBE_SEEN.format(how=how) + "\n").encode())
            raise SystemExit(0)
        if supervise:
            reader_gone(runsh)

    def emit(raw: bytes) -> None:
        if muted:
            return
        try:
            _write_all(fout, redact(raw.decode("utf-8", "surrogateescape")).encode("utf-8", "surrogateescape"))
        except BrokenPipeError:
            gone("EPIPE")
        except OSError as e:  # a pty whose master is closed
            if e.errno != errno.EIO:
                raise
            gone("EIO")

    if probe:
        _write_all(fout, PROBE_READY)
    while True:
        for fd, ev in poll.poll():
            if fd == fout:
                gone(_events(ev))
                continue
            chunk = os.read(fin, 65536)
            if not chunk:
                if buf:
                    emit(buf.replace(b"\r", b"\n"))
                return 1 if probe else 0
            # Universal newlines, as the text-mode stdin this filter read before: CRLF and a lone CR end a line too.
            buf += chunk
            hold = buf.endswith(b"\r")
            if hold:
                buf = buf[:-1]
            *lines, buf = buf.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
            for ln in lines:
                emit(ln + b"\n")
            if hold:
                buf += b"\r"


if __name__ == "__main__":
    sys.exit(main())
