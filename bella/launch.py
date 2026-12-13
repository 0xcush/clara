"""Notebook entry point for long jobs (R1, R6). The launcher cell runs it in the kernel:

    launch.main(["all", "--secrets", "--setup", "--assistant-disabled-confirmed"])

Runs bella/run.sh as a subprocess and relays its output into the cell line by line, through
redact(). The idle cull counts silent cells, nohup and tmux as idle, so the job must run attached
to a cell; its own Heartbeat prints at least every 60 s, and if the relay sees nothing for that
long it prints its own line. Before starting, every stage that will run must declare LONG_JOB and,
if long, HEARTBEAT = True and use Heartbeat; the assistant check runs here and again in run.sh.
SIGTERM, SIGINT and SIGHUP are forwarded to run.sh, which checkpoints. Every run, dry or real,
starts run.sh with an environment built from run.sh's keep lists (run_env), never the kernel's: an
exported function would shadow the builtins run.sh's checks rely on.

Bundle (every staged start, before key entry): gate.py verify-bundle on the unpacked bundle, run by this interpreter
(in the kernel, the image's) with -I -S -B as run.sh runs it, and the tarball's sha256 the launcher cell recorded in
~/.cache/clara/bundle.sha256 before it extracted (the bundle itself sits on local disk, BELLA_VENV_ROOT/clara-<uid>/
bella). A mismatch or a missing record exits 3 with one line: Stop, and upload a fresh bundle in a new session (a dry
run, which the cell never starts, may lack the record). Then
`launch: bundle sha256 <hex> verified`; the session line carries the same sha256. A tree without BUNDLE.json is a
development checkout: launch.py leaves it to run.sh, which skips the check on a dry run and refuses a real run
(exit 3) before env.sh is sourced.

Venv layout (a real run of a cut, after the bundle line, before key entry): image.toml's session_venv must exist with
a pyvenv.cfg whose home holds a python3 outside HOME and the scratch dirs (image.toml's python, when pinned), and its
site dir must pass node_check.site_dir_problems with that session_venv, as session_setup.sh's seal step will hold it.
Otherwise exit 5, `(refuse:venv-layout)`, with no paste opened and no key read (venv_layout_problem).

CPU (every staged launch, dry runs too, just before the reaper probe): `launch: preflight cpu: count <os.cpu_count>,
affinity <sched_getaffinity>, load <loadavg 1 5 15>` to the log (the panel in a kernel, stderr outside one), never a
refusal and never stream output.

Subreaper (every staged launch, dry runs too, after the venv-layout check and before the live-job check, the sealed
open and any decrypt): prctl(PR_SET_CHILD_SUBREAPER, 1), read back; `launch: preflight subreaper ok (0.0s)`, or
`launch: preflight subreaper: <why, errno>; nothing ran; stop the server (refuse:subreaper)`, exit 5. The run's orphans
(run.sh's output filters, which reach EOF only after run.sh exits) are then this process's to reap, whatever the pod's
PID 1 does; relay returns only once they are, and the flag's earlier value is put back on every way out.

Preflight (run 1 of a real run of a cut: --secrets with BELLA_SEALED empty, so also before getpass on a terminal
launch; a dry run only with --preflight), after the venv-layout check and before any key prompt, paste or decrypt:
first, in a kernel only, the kernel's interpreter (kernel_python: sys.executable and sys.prefix against image.toml's
session_venv by TESTBED.md step 0's rule; `launch: preflight kernel-python: kernel python <exe> prefix <prefix>,
image.toml session_venv <venv>` and `launch: preflight kernel-python ok (0.0s)`, or on a real run
`launch: preflight kernel-python: <why>: kernel python <exe> prefix <prefix>, image.toml session_venv <venv>; nothing
ran; stop the server (refuse:kernel-python)`, exit 5; a dry run prints it as a note); then a100_check.preflight on the job's config (--config, else jobs/<BELLA_JOB>.toml), one `launch: preflight <check> ok
(<s>s)` cell line per check (`reader`: run.sh's output filter sees this process close its pipe, and its pty too when
stdout is a terminal); a failing check prints `launch: preflight <check>: <reason>; nothing ran; stop the
server (refuse:<tag>)`, no seal line, and exits 5 at phase preflight. Then the session's time: `launch: session time
left ~XhYYm of 4h (SOURCE); need ~Zm for one chunk`, Z the rerun margin below; less than that, or an unknown start,
prints SESSION_SHORT_LINE and exits 5 (refuse:session-short) with no seal line.

Panel (in a kernel, every staged start; secondary): launch_panel.js displayed under the cell as application/javascript
with this kernel's id (from its connection file, kernel-<id>.json), and a bella_launch comm target registered once.
The page opens its own websocket to the kernel and a comm on that target; the comm carries the blob in and the log
out. On the testbed it has never connected (a testbed launch: the websocket opens and is closed with no
reply), so nothing waits for it: a start with no panel comm goes on to the sealed paste. A kernel logging at DEBUG (it
would log the cell source and comm messages) or without a kernel id in its connection file exits 5 before anything.

Key entry (--secrets; key_entry, default operator_delivered; README, "Key entry"), in this order: secrets the panel
already holds for this job (consumed once); getpass on a terminal; in any kernel, the sealed paste (sealed.py). A
start with the cell's BELLA_SEALED slot set (main's `sealed`) always takes the sealed path, whatever the panel holds.
Sealed paste: a start with the slot empty makes an X25519 identity in this kernel's memory (sealed.Ephemeral, held in
_SEALED, never written or printed), prints SEAL_LINE with its age recipient and key id, and returns None: nothing ran.
A rerun keeps that identity until it is used. The operator seals the blob to it (keys/make_blob.py seal), pastes the
armored text into BELLA_SEALED and runs the cell again; this start drops the identity, opens the paste with it, checks
the envelope names this job and this key id, decodes the blob in memory and removes BELLA_SEALED from the kernel's
namespace. Any refusal (malformed or tampered ciphertext, another key, another job, a restarted kernel or a replayed
paste whose identity is gone) exits 5 after SEALED_REFUSED, one line naming the check and never the input, and a
SEAL_LINE for a fresh identity. Without the image's cryptography 50.x the sealed path exits 5 with
SEALED_UNAVAILABLE_LINE. getpass is never used in a kernel. A malformed blob at the terminal prompt exits 5 before any
stage starts.

Session install (--setup, when the session venv is not built): on a real run, and a dry run with --preflight, after
the preflight and the time line and before any key entry, sealed open or blob read, session_setup.sh builds the venv,
installs the hash lock (the hub stack in front of the image) and runs node_check.py, whose hub smoke and Requires-Dist
guard refuse a broken stack while nothing is decrypted; run 1 then prints the seal line. Then, on every such start
whether or not the venv was just built (a failed install leaves its python behind), node_check.py --hub-check holds
the session lib to the lock and runs the hub smoke and the guard again; a refusal exits 5 at session_setup before any
key material. A dry run without --preflight runs session_setup.sh after key entry, as before, and no hub check. Then the job key goes to <shm>/clara-<job>/job.key (0600,
crypto.install_job_key) and the HF token into a pipe whose read end only run.sh inherits (BELLA_HF_TOKEN_FD), never an
environment variable; lora reads it once under crypto.py job. This process wipes the job dir when run.sh is done,
fails or is stopped, and run.sh's EXIT trap does too. Dropping the decoded blob and the identity frees Python objects;
that their memory is overwritten is not promised (heuristic; THREAT_MODEL.md).

Terminal (--terminal, opt-in; TESTBED.md, "Fallback: terminal launch"): for a session whose panel cannot reach
the kernel, launch.py run by hand in a JupyterLab Terminal of the same session, after the launcher cell has unpacked
the bundle. Refused (exit 5, before the bundle check and key entry) unless stdin is a terminal, and in a kernel, where
only the session line is printed (the one cell output allowed). The stage is lora and --config names a file in this
bundle's jobs/ (realpath), <job>.toml whose [job] name is <job>; that name is BELLA_JOB, as the cell's job constant
is, and a BELLA_JOB already set to another job is refused. Key entry is getpass on the terminal; every line is printed
there, the relay's heartbeat included. The flag never reaches run.sh. Without it nothing here changes.

Output: outside a kernel every line is printed as it comes. In a kernel only progress lines
(heartbeat.PROGRESS_RE) are stream output, the only text a saved notebook may hold (preflight.py --live); every
other line, this module's and the relayed run.sh and session_setup.sh output alike, goes to the panel's log (the last
LOG_LINES lines) as comm messages, which live in kernel and browser memory and never in the saved notebook.

Exit line (TESTBED.md, "When the cell exits"): on an exit other than 0, 75 or None, before the session line,
`launch: exit N at PHASE: REASON`. PHASE is the step that exited (heartbeat.EXIT_PHASES). REASON is fixed text: the
heartbeat.EXIT_REASONS entry for the refusal tag this module set or the last one a relayed step printed
(`(refuse:TAG)`, heartbeat.TAG_RE) when its code is N, else `reason not tagged; see the launch log` with the
jobs/README.md exit-table row for N. In a kernel it is followed by up to LOG_TAIL `launch: log:` lines, the last
stderr lines relayed or written here, each through redact() and the secret scan (log_line), then scanned across
lines for a key split between them (log_block), since the panel log holding them dies with the kernel. A sealed
paste that opens prints `launch: sealed blob opened for JOB (key id ID)`.

Session time (TESTBED.md, exit 75): after the exit code, one line says whether this session has room for another
chunk of the cell's --max-minutes (default 40): `launch: exit N; session time left ~XhYYm of 4h (SOURCE); bundle sha256 HEX|none; rerun|stop`.
The start is BELLA_SESSION_START_UTC (ISO 8601, set by the operator from the portal; operator), else
the oldest process this uid owns in the container (heuristic); BELLA_SESSION_HOURS defaults to 4.
`rerun` only on exit 75 with at least the rerun margin left: the chunk (--max-minutes, else CHUNK_S), the contract
suite (this session's last gate run, heartbeat.SUITE_RECORD; else SUITE_DEFAULT_S), RUN1_S and STOP_S, 75 min for a
40-min chunk with no record; anything else, an unknown start included, is `stop`. Run 1 refuses (session-short) under
the same margin.

    python bella/launch.py STAGE [--secrets] [--setup] [run.sh options]
    launch.main([STAGE, "--secrets", ...], sealed=BELLA_SEALED)    # the launcher cell
    python bella/launch.py lora --terminal --secrets --setup --config JOBS/JOB.toml [run.sh options]
    python bella/launch.py check-job SCRIPT.py ...      # exit 7 if a long job lacks a heartbeat
"""

from __future__ import annotations

import ast
import collections
import fcntl
import hashlib
import json
import os
import re
import selectors
import signal
import stat
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The kernel's interpreter runs this without env.sh; a .pyc in the bundle fails gate.py verify-bundle.
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import assistant  # noqa: E402
import sealed as sealed_box  # noqa: E402
from heartbeat import (EXIT_REASONS, INTERVAL, LOG_MAX, LOG_PREFIX, LOG_TAIL, LOG_WITHHELD, PANEL_JS,  # noqa: E402
                       PANEL_SLOT, PANEL_TEXT, PROGRESS_RE, SUITE_RECORD, TAG_RE, untagged_reason, withheld_run)
from keys import blob  # noqa: E402
from redact import redact  # noqa: E402

STAGES = {"bench": "bench.py", "lora": "lora_smoke.py", "report": "report.py"}
RUN_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
ALL = ["bench", "lora", "report"]
TERMINAL_FLAG = "--terminal"
# A dry run opts in to the pre-seal checks (a real run of a cut always runs them).
PREFLIGHT_FLAG = "--preflight"
LAUNCH_FLAGS = ("--secrets", "--setup", TERMINAL_FLAG, PREFLIGHT_FLAG)
TERMINAL_STAGE = "lora"
JOB_NAME_RE = re.compile(r"[A-Za-z0-9._-]+", re.ASCII)
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
BUNDLE_EXIT = 3
BLOB_EXIT = 5
KEY_EXIT = 8
CHUNK_EXIT = 75
SESSION_HOURS = 4.0
# After run.sh is reaped, the most launch.py waits for the rest of its process group: its output filters, which see EOF
# only once run.sh has exited, are orphans by then and gone once the node's init reaps them, in milliseconds. A stop
# runs to run.sh's exit within 60 s of the SIGTERM (tests/test_sigterm.py), and the platform SIGKILLs at 90 s: 10 s of
# the 30 s margin, then SIGKILL and up to GROUP_KILL_S more.
GROUP_GRACE_S = 10.0
GROUP_KILL_S = 2.0
# What one more launch costs before the portal's limit: the chunk (the cell's --max-minutes; CHUNK_S when it passes
# none: the first job's launcher passes 40, the 12B job's 270); the contract
# suite every real launch runs (this session's last gate run, as gate.py recorded it, else SUITE_DEFAULT_S: 10-15 min
# projected on the node, 1665 s measured on the operator host); run 1 with the preflight and the seal round trip; the Stop steps.
CHUNK_S = 40 * 60
SUITE_DEFAULT_S = 20 * 60
SUITE_MAX_S = 4 * 3600
RUN1_S = 5 * 60
STOP_S = 10 * 60
RERUN_MARGIN_S = CHUNK_S + SUITE_DEFAULT_S + RUN1_S + STOP_S
# The sha256 of the uploaded bella.tar.gz, written by the launcher cell before it extracts: in CLARA_CACHE, not
# beside the bundle, which is on local disk (BELLA_VENV_ROOT/clara-<uid>/bella). None: bundle_record(os.environ).
BUNDLE_RECORD: Path | None = None
SHA256_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
HOURS_RE = re.compile(r"\d{1,3}(?:\.\d{1,4})?", re.ASCII)
SEAL_LINE = "launch: seal the blob to {recipient} (key id {key_id}); paste it into BELLA_SEALED and run this cell again"
SEALED_REFUSED = "launch: sealed blob refused: {why}; nothing ran"
SEALED_OPENED = "launch: sealed blob opened for {job} (key id {key_id})"
EXIT_LINE = "launch: exit {rc} at {phase}: {reason}"
SEALED_UNAVAILABLE_LINE = ("launch: sealed path unavailable (the image's cryptography 50.x does not load); nothing ran; "
                           "stop the server")
NO_LIVE_KEY = "no live key in this kernel (restarted, or already used)"
SEALED_SLOT = "BELLA_SEALED"
TIME_LINE = "launch: session time left {left} of {total} ({source}); need ~{need}m for one chunk"
SESSION_SHORT_LINE = "launch: session too short for one chunk; nothing ran; stop the server (refuse:session-short)"
PANEL_DEBUG_LINE = "launch: kernel log at DEBUG; nothing ran; stop the server (TESTBED.md step 0)"
PANEL_NO_ID_LINE = "launch: no kernel id; nothing ran; stop the server (TESTBED.md step 0)"
LOG_LINES = 2000
# Log lines go to the panel in batches: at most this often, and at every progress line and the end.
LOG_PUSH_S = 0.5


def session_start(environ: dict, proc: Path = Path("/proc")) -> tuple[float | None, str]:
    """(start as a Unix time, source). BELLA_SESSION_START_UTC first: the operator copies it from the portal, the only
    authority on when the session ends. Else the oldest process of this uid under `proc`: in the session container
    that is the single-user server the portal started. (None, "unknown") when neither gives a time; a value the
    operator set but that does not parse is unknown too, never silently replaced by the heuristic."""
    raw = environ.get("BELLA_SESSION_START_UTC")
    if raw is not None:
        try:
            t = datetime.fromisoformat(raw.strip())
        except ValueError:
            return None, "unknown"
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return t.timestamp(), "operator"
    t = oldest_own_process_start(proc)
    return (t, "heuristic") if t is not None else (None, "unknown")


def oldest_own_process_start(proc: Path = Path("/proc")) -> float | None:
    """Start time (Unix) of the oldest process this uid owns: /proc/<pid>/stat field 22 (clock ticks since boot) plus
    /proc/stat btime. None when nothing can be read."""
    try:
        btime = next(int(ln.split()[1]) for ln in (proc / "stat").read_text().splitlines() if ln.startswith("btime "))
        hz = os.sysconf("SC_CLK_TCK")
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    uid, ticks = os.getuid(), []
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            if d.stat().st_uid != uid:
                continue
            # comm may hold spaces and parens: the fields after it start past the last ')'.
            rest = (d / "stat").read_text().rsplit(")", 1)[1].split()
            ticks.append(int(rest[19]))
        except (OSError, IndexError, ValueError):
            continue  # exited meanwhile, or unreadable
    return btime + min(ticks) / hz if ticks else None


def suite_seconds(environ: dict) -> float | None:
    """The contract suite's wall time on this session's last gate run (gate.py run, heartbeat.SUITE_RECORD in the shm
    root), or None: no record, or one that is linked, not ours or not a plausible number of seconds."""
    job = environ.get("BELLA_JOB") or ""
    if not JOB_NAME_RE.fullmatch(job):
        return None
    path = Path(environ.get("BELLA_SHM_ROOT") or "/dev/shm") / SUITE_RECORD.format(job=job)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as fh:
            st = os.fstat(fh.fileno())
            raw = fh.read(32)
    except OSError:
        return None
    text = raw.decode("ascii", "replace").strip()
    if not (stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and re.fullmatch(r"\d{1,6}", text)):
        return None
    return float(text) if 0 < int(text) <= SUITE_MAX_S else None


def chunk_seconds(argv: list[str]) -> float:
    """The chunk a launch runs: the last `--max-minutes N` in argv (run.sh's reading), N a positive number of minutes;
    CHUNK_S when there is none or it does not parse (run.sh and lora.py refuse such a value themselves)."""
    vals = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--max-minutes"]
    if not vals:
        return float(CHUNK_S)
    try:
        minutes = float(vals[-1])
    except ValueError:
        return float(CHUNK_S)
    return minutes * 60 if 0 < minutes < 100_000 else float(CHUNK_S)


def rerun_margin_s(environ: dict, chunk_s: float = CHUNK_S) -> float:
    """Session time one more launch needs: the chunk, the suite (recorded, else SUITE_DEFAULT_S), RUN1_S and STOP_S."""
    suite = suite_seconds(environ)
    return chunk_s + (SUITE_DEFAULT_S if suite is None else suite) + RUN1_S + STOP_S


def time_left(environ: dict, now: float | None = None, proc: Path = Path("/proc")) -> tuple[int | None, str, str]:
    """(seconds left or None when unknown, total as `<h>h`, source)."""
    now = time.time() if now is None else now
    start, source = session_start(environ, proc)
    try:
        hours = float(environ.get("BELLA_SESSION_HOURS") or SESSION_HOURS)
    except ValueError:
        hours, start, source = SESSION_HOURS, None, "unknown"
    if not 0 < hours < 1000 or not HOURS_RE.fullmatch(f"{hours:g}"):
        hours, start, source = SESSION_HOURS, None, "unknown"
    if start is not None and start > now + 60:  # a start in the future is a wrong clock or a wrong value
        start, source = None, "unknown"
    left = None if start is None else max(0, int(start + hours * 3600 - now))
    return left, f"{hours:g}h", source


def hm(left: int) -> str:
    return f"~{left // 3600}h{left % 3600 // 60:02d}m"


def session_line(rc: int, environ: dict, now: float | None = None, proc: Path = Path("/proc"),
                 bundle: str | None = None, margin_s: float | None = None, chunk_s: float = CHUNK_S) -> str:
    """The one line after the exit code that decides whether to rerun the cell (exit 75) or Stop. `bundle` is the
    verified bundle's recorded sha256 (none when it was not verified); `margin_s` defaults to rerun_margin_s for a
    chunk of `chunk_s`."""
    left, total, source = time_left(environ, now, proc)
    sha = f"bundle sha256 {bundle if bundle and SHA256_RE.fullmatch(bundle) else 'none'}"
    if left is None:
        return f"launch: exit {rc}; session time left unknown of {total} ({source}); {sha}; stop"
    margin = rerun_margin_s(environ, chunk_s) if margin_s is None else margin_s
    verdict = "rerun" if rc == CHUNK_EXIT and left >= margin else "stop"
    return f"launch: exit {rc}; session time left {hm(left)} of {total} ({source}); {sha}; {verdict}"


def run1_time(environ: dict, now: float | None = None, proc: Path = Path("/proc"),
              margin_s: float | None = None, chunk_s: float = CHUNK_S) -> tuple[str, bool]:
    """(TIME_LINE, short): run 1's account of the session before the seal line; short when the time left is under
    the rerun margin for a chunk of `chunk_s` or unknown (the seal line is then not offered)."""
    left, total, source = time_left(environ, now, proc)
    margin = rerun_margin_s(environ, chunk_s) if margin_s is None else margin_s
    line = TIME_LINE.format(left="unknown" if left is None else hm(left), total=total, source=source,
                            need=-(-int(margin) // 60))
    return line, left is None or left < margin


def _kernel():
    """The running ipykernel kernel, or None."""
    ip = sys.modules.get("IPython")
    try:
        shell = ip.get_ipython() if ip is not None else None
    except Exception:  # noqa: BLE001 - any failure means no kernel
        shell = None
    return getattr(shell, "kernel", None) if shell is not None else None


def masked_prompt() -> bool:
    """Whether a hidden prompt exists here: a terminal on stdin, or a running IPython kernel (where the panel takes the
    blob). Anywhere else getpass would read a pipe or a file, or echo the blob."""
    if sys.stdin is not None and sys.stdin.isatty():
        return True
    return _kernel() is not None


class EntryPending(Exception):
    """The panel waits for the blob: nothing ran; the operator submits it and runs the cell again."""


# The panel's comm messages, as launch_panel.js writes them (its MSG constant; tests/test_launch_panel.py checks that
# both agree). Frontend to kernel: {blob: str}. Kernel to frontend: {line: str} (one or more log lines, "\n"-joined)
# and {status: str}; a status starting with ready or refused makes the panel offer the input, held removes it.
PANEL_MSG = {"target": "bella_launch", "blob": "blob", "line": "line", "status": "status", "ready": "ready",
             "held": "held", "refused": "refused"}
KERNEL_ID_RE = re.compile(r"kernel-([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.json", re.ASCII)


def kernel_id() -> str | None:
    """This kernel's id as the Jupyter server knows it: the server names the connection file kernel-<id>.json."""
    try:
        from ipykernel.connect import get_connection_file

        name = Path(get_connection_file()).name
    except Exception:  # noqa: BLE001 - not an ipykernel, or no connection file
        return None
    m = KERNEL_ID_RE.fullmatch(name)
    return m.group(1) if m else None


def emits_debug(log) -> bool:
    """Whether a DEBUG record on `log` reaches a handler. traitlets sets an app's logger to DEBUG and filters at its
    handler (log_level, WARN by default), so the logger's own level alone says nothing."""
    import logging

    if isinstance(log, logging.LoggerAdapter):
        log = log.logger
    if not isinstance(log, logging.Logger) or not log.isEnabledFor(logging.DEBUG):
        return False
    node: logging.Logger | None = log
    while node is not None:
        if any(h.level <= logging.DEBUG for h in node.handlers):
            return True
        node = node.parent if node.propagate else None
    return False  # no handler: logging.lastResort, which takes WARNING and up


def logs_messages(kernel) -> bool:
    """Whether this kernel logs shell message contents: at DEBUG ipykernel's dispatch_shell logs every message's
    content, a pasted blob included, and Session.debug prints every message."""
    return emits_debug(getattr(kernel, "log", None)) or bool(getattr(getattr(kernel, "session", None), "debug", False))


def _comm_manager(kernel):
    own = getattr(kernel, "comm_manager", None)
    try:
        import comm

        mgr = comm.get_comm_manager()
    except Exception:  # noqa: BLE001 - no comm package: the kernel's own manager
        mgr = None
    # An ipykernel too old to hand the comm package its manager leaves a detached one there.
    return mgr if mgr is not None and (own is None or mgr is own) else own


class Panel:
    """The kernel side of launch_panel.js, one per kernel. The newest comm a panel opened gets the launch log and the
    status. A comm message carrying the blob is decoded here and the secrets held in _HELD for the next launch of the
    job. The handlers never log, print or repr a message. Log lines wait in kernel memory (the last LOG_LINES) until a
    comm is open; none reaches the cell's saved output."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.comm = None
        self.shown = 0
        self.registered = False
        self.lines: collections.deque[str] = collections.deque(maxlen=LOG_LINES)
        self.pushed = 0.0
        self.timer: threading.Timer | None = None

    def show(self, kernel, display) -> str | None:
        """Display the panel under the running cell; the refusal line when it cannot be shown."""
        if logs_messages(kernel):
            return PANEL_DEBUG_LINE
        kid = kernel_id()
        js = (HERE / PANEL_JS).read_text(encoding="utf-8")
        if kid is None or js.count(PANEL_SLOT) != 1:
            return PANEL_NO_ID_LINE
        if not self.registered:
            mgr = _comm_manager(kernel)
            # No comm manager: the panel cannot connect, and the sealed paste does not need it.
            if mgr is not None:
                mgr.register_target(PANEL_MSG["target"], self.on_open)
                self.registered = True
        display({"application/javascript": js.replace(PANEL_SLOT, kid), "text/plain": PANEL_TEXT}, raw=True)
        self.shown += 1
        return None

    def connected(self) -> bool:
        return self.comm is not None

    def on_open(self, comm, _msg) -> None:
        with self.lock:
            self.comm = comm
            comm.on_msg(lambda msg: self.on_msg(comm, msg))
            comm.on_close(lambda _m: self.on_close(comm))
            job = os.environ.get("BELLA_JOB", "")
            if job in _HELD:
                self.status(f"{PANEL_MSG['held']}: secrets in kernel memory for {job}; run the cell again", comm)
            else:
                self.status(f"{PANEL_MSG['ready']}: paste the {job or 'job'} secrets blob and Submit, then run the "
                            "cell again", comm)
            self._push()

    def on_close(self, comm) -> None:
        with self.lock:
            if self.comm is comm:
                self.comm = None

    def on_msg(self, comm, msg) -> None:
        raw = None
        try:
            data = msg.get("content", {}).get("data")
            if not (isinstance(data, dict) and set(data) == {PANEL_MSG["blob"]}
                    and isinstance(data[PANEL_MSG["blob"]], str)):
                self.status(f"{PANEL_MSG['refused']}: not a panel message; paste the blob again", comm)
                return
            raw = data.pop(PANEL_MSG["blob"])
            job = os.environ.get("BELLA_JOB", "")
            if not job:
                self.status(f"{PANEL_MSG['refused']}: no BELLA_JOB; run the launcher cell", comm)
                return
            try:
                secrets = blob.decode(raw)
            except blob.BlobError as e:
                self.status(f"{PANEL_MSG['refused']}: secrets blob refused: {e}; paste it again", comm)
                return
            _HELD[job] = secrets
            self.status(f"{PANEL_MSG['held']}: secrets in kernel memory for {job}; run the cell again", comm)
        except Exception as e:  # noqa: BLE001 - the comm manager would log a traceback; name the type only
            self.status(f"{PANEL_MSG['refused']}: {type(e).__name__} in the kernel; paste the blob again", comm)
        finally:
            raw = None  # noqa: F841 - drop this frame's reference

    def status(self, text: str, comm=None) -> None:
        self._send({PANEL_MSG["status"]: text}, comm or self.comm)

    @staticmethod
    def _send(data: dict, comm) -> bool:
        if comm is None:
            return False
        try:
            comm.send(data)
        except Exception:  # noqa: BLE001 - a closed comm: the lines wait for the next one
            return False
        return True

    def add(self, line: str) -> None:
        with self.lock:
            self.lines.append(line)
            if time.monotonic() - self.pushed >= LOG_PUSH_S:
                self._push()
            elif self.timer is None:
                self.timer = threading.Timer(LOG_PUSH_S, self.flush)
                self.timer.daemon = True
                self.timer.start()

    def flush(self) -> None:
        with self.lock:
            self._push()

    def _push(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        if self.lines and self._send({PANEL_MSG["line"]: "\n".join(self.lines)}, self.comm):
            self.lines.clear()
            self.pushed = time.monotonic()


_PANEL = Panel()
# Output routing. In a kernel, while launch.main runs: the panel, which takes every non-progress line.
_LOG: list = []


def put_line(text: str, stream=None) -> None:
    """One line in one write, then a flush. print() writes the text and the newline separately, and ipykernel's
    flush timer can fire between the two: the cell then holds the line with no newline and an output starting with
    one, an empty line cell_problem refuses (seen in the contract suite on a loaded host, 2026-11-12)."""
    stream = sys.stdout if stream is None else stream
    stream.write(text + "\n")
    stream.flush()


def say(text: str, err: bool = False) -> None:
    """Every line launch.py shows. Outside a kernel: printed (stdout, or stderr with err). In a kernel: a progress
    line (heartbeat.PROGRESS_RE) is printed to stdout, the only stream output it writes; any other line goes to the
    panel's log over its comm. A progress line's name and job fields take any [\\w.-] run, and a relayed line is
    only redacted: one that trips the secret scan goes to the panel instead (review 2026-11-03)."""
    if err:
        _RUN["tail"].extend(text.splitlines())
    if not _LOG:
        put_line(text, sys.stderr if err else sys.stdout)
        return
    log = _LOG[0]
    for ln in text.splitlines() or [""]:
        if PROGRESS_RE.fullmatch(ln) and not _hazard(ln):
            log.flush()
            put_line(ln)
        else:
            log.add(ln)


def _open_panel(kernel) -> str | None:
    """Show the panel under the cell and route this launch's lines to it; the refusal line if it cannot be shown."""
    from IPython.display import display

    why = _PANEL.show(kernel, display)
    if why is None:
        _LOG[:] = [_PANEL]
    return why


def cell(text: str) -> None:
    """A line for the cell itself, whatever PROGRESS_RE says: only the exit line's log block (log_block) uses it."""
    if _LOG:
        _LOG[0].flush()
    put_line(text)


def _close_log() -> None:
    if _LOG:
        _LOG.pop().flush()


# Secrets the panel took, per job, until the next launch of that job consumes them. Kernel memory only.
_HELD: dict[str, blob.Secrets] = {}


def operator_delivered() -> blob.Secrets:
    """The default key entry, in this order: what the panel holds for this job (consumed once); on a terminal, one
    hidden getpass paste of the blob make_blob.py printed, decoded in memory; in any kernel, the sealed paste
    (EntryPending: _main offers a recipient and nothing runs). getpass is never used in a kernel. Anywhere else it
    refuses before reading anything. blob.BlobError when it refuses, the blob is malformed, or nothing was entered."""
    import getpass

    job = os.environ.get("BELLA_JOB", "")
    if job in _HELD:
        return _HELD.pop(job)
    if _kernel() is not None:
        raise EntryPending
    if not masked_prompt():
        raise blob.BlobError("the secrets prompt needs the notebook or a terminal; run the launcher cell")
    try:
        raw = getpass.getpass("secrets blob: ")
    except EOFError:
        raise blob.BlobError("no secrets blob entered") from None
    return blob.decode(raw)


# The sealed paste's identity: one sealed_box.Ephemeral, made when a recipient is offered, dropped when a paste is
# opened (or refused). Kernel memory only.
_SEALED: dict = {"key": None}


def seal_offer() -> str:
    """SEAL_LINE for this kernel's live identity, made if there is none; SEALED_UNAVAILABLE_LINE without the image's
    cryptography."""
    if sealed_box.runtime_problem() is not None:
        return SEALED_UNAVAILABLE_LINE
    key = _SEALED["key"]
    if key is None or not key.live:
        key = _SEALED["key"] = sealed_box.Ephemeral()
    return SEAL_LINE.format(recipient=key.recipient, key_id=key.key_id)


def open_sealed(text: str, job: str) -> tuple[blob.Secrets | None, str | None]:
    """(secrets, None) from a pasted armored age file sealed to this kernel's identity for `job`, or (None, why) with
    why one of sealed_box.REASONS, blob.ENVELOPE_REASONS or NO_LIVE_KEY. The identity is gone either way."""
    key, _SEALED["key"] = _SEALED["key"], None
    if key is None or not key.live:
        return None, NO_LIVE_KEY
    raw = None
    try:
        raw = key.open(text)
        return blob.open_envelope(raw, job, key.key_id), None
    except (sealed_box.SealedError, blob.BlobError) as e:
        return None, str(e)
    finally:
        raw = key = None  # noqa: F841 - drop this frame's references (heuristic: Python does not zero memory)


def _drop_slot() -> None:
    """Remove the cell's BELLA_SEALED from the kernel's namespace once read (the cell source stays in IPython's
    input history: ciphertext to an identity that is gone)."""
    ip = sys.modules.get("IPython")
    try:
        shell = ip.get_ipython() if ip is not None else None
        if shell is not None:
            shell.user_ns.pop(SEALED_SLOT, None)
    except Exception:  # noqa: BLE001 - no shell, no namespace to clean
        pass


# The one place the key-entry mechanism is chosen: any function returning blob.Secrets (or raising
# blob.BlobError) can stand in for operator_delivered.
key_entry = operator_delivered


def read_secrets(environ: dict) -> tuple[blob.Secrets | None, str | None]:
    """(secrets, None) from key_entry, or (None, why) for a malformed blob or no BELLA_JOB."""
    if not environ.get("BELLA_JOB"):
        return None, "--secrets needs BELLA_JOB; the job key belongs to one job"
    try:
        return key_entry(), None
    except blob.BlobError as e:
        return None, f"secrets blob refused: {e}"


def venv_python(environ: dict) -> Path:
    """The interpreter session_setup.sh builds: env.sh's CLARA_VENV, BELLA_VENV_ROOT/clara-<uid>/venv on local disk."""
    import runlock

    return runlock.session_venv(environ) / "bin" / "python"


def declarations(path: Path) -> dict:
    out = {}
    for node in ast.parse(path.read_text(), filename=str(path)).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("LONG_JOB", "HEARTBEAT"):
                    out[t.id] = node.value.value
    return out


def check_job(path: Path) -> str | None:
    decl = declarations(path)
    if "LONG_JOB" not in decl:
        return f"{path.name}: no LONG_JOB declaration"
    if decl["LONG_JOB"] is True:
        if decl.get("HEARTBEAT") is not True:
            return f"{path.name}: LONG_JOB = True without HEARTBEAT = True"
        if "Heartbeat(" not in path.read_text():
            return f"{path.name}: declares HEARTBEAT but never enters a Heartbeat"
    return None


def stage_scripts(stage: str) -> list[Path]:
    return [HERE / STAGES[s] for s in (ALL if stage == "all" else [stage])]


def run_keep(run_sh: Path = HERE / "run.sh", name: str = "_bella_keep") -> list[str]:
    """A keep list from run.sh: _bella_keep (every run) or _bella_dry_keep (added on dry runs)."""
    m = re.search(rf"^{name}=\(([^)]*)\)", run_sh.read_text(), re.M)
    if m is None:
        _RUN["tag"] = "keep-list"
        raise SystemExit(f"launch: no {name} list in run.sh (refuse:keep-list)")
    names = m.group(1).split()
    if bad := [n for n in names if not re.fullmatch(r"[A-Z][A-Z0-9_]*", n) or n.startswith(("BASH", "LD_"))
               or n == "ENV"]:
        _RUN["tag"] = "keep-list"
        raise SystemExit(f"launch: {name} in run.sh names {bad} (refuse:keep-list)")
    return names


def run_env(environ: dict, run_sh: Path = HERE / "run.sh", dry: bool = False) -> dict:
    """The environment run.sh starts with: HOME, a fixed PATH and run.sh's keep list (plus its dry
    list on a dry run), built from scratch, so BASH_ENV, BASH_FUNC_* and LD_PRELOAD from the kernel
    never reach bash. LD_LIBRARY_PATH travels as BELLA_LD_LIBRARY_PATH; run.sh checks it before
    restoring it. A dry run uses this interpreter unless PYTHON names one: PATH no longer finds it.
    LC_ALL is always C, whatever the kernel's: run.sh's value checks must not see collation ranges.
    PYTHONDONTWRITEBYTECODE=1, fixed: no interpreter run.sh starts writes a pyc beside the unpacked bundle, before env.sh
    exports the same (a real run's clean re-exec drops it, and run.sh passes -B until env.sh)."""
    env = {"HOME": environ.get("HOME", ""), "PATH": RUN_PATH, "LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1"}
    names = run_keep(run_sh) + (run_keep(run_sh, "_bella_dry_keep") if dry else [])
    env.update({k: environ[k] for k in names if k in environ})
    if dry:
        env.setdefault("PYTHON", sys.executable)
    if "LD_LIBRARY_PATH" in environ:
        env["BELLA_LD_LIBRARY_PATH"] = environ["LD_LIBRARY_PATH"]
    return env


def relay(cmd: list[str], interval: float = INTERVAL, env: dict | None = None, pass_fds: tuple = ()) -> int:
    """Run cmd and relay its stdout and stderr, line by line through redact(), into say(). The last refusal tag
    (heartbeat.TAG_RE) either stream carries is kept for the exit line, and every stderr line goes to the tail its log
    block is cut from. The two pipes are read as they become ready, stderr first: their relative order is the order
    lines arrived, not a promise."""
    _RUN["tag"] = None
    if sys.platform.startswith("linux"):
        try:
            if get_subreaper() != 1:
                say("launch: relay refused: PR_GET_CHILD_SUBREAPER reads 0, not 1; stop the server "
                    "(refuse:subreaper)", err=True)
                return refuse("subreaper", BLOB_EXIT)
        except OSError as e:
            import errno

            say(f"launch: relay refused: prctl PR_GET_CHILD_SUBREAPER failed: errno {e.errno} "
                f"({errno.errorcode.get(e.errno, 'unknown')}); stop the server (refuse:subreaper)", err=True)
            return refuse("subreaper", BLOB_EXIT)
    # Its own session and process group: a stop signal goes to every process of the run (run.sh, crypto.py job, the
    # stage), not to one pid whose children may not hear it.
    before = children()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, pass_fds=pass_fds,
                            start_new_session=True)
    assert proc.stdout is not None and proc.stderr is not None

    def to_group(signum: int) -> None:
        try:
            os.killpg(proc.pid, signum)
        except (ProcessLookupError, PermissionError):
            pass

    # Restored afterwards: in the kernel these are the kernel's own handlers.
    prev = {sig: signal.signal(sig, lambda signum, frame: to_group(signum)) for sig in STOP_SIGNALS}
    t0 = time.monotonic()
    last = [t0]
    done = threading.Event()

    def watchdog() -> None:
        while not done.wait(min(1.0, interval / 2)):
            if time.monotonic() - last[0] >= interval:
                say(f"launch: alive t={time.monotonic() - t0:.0f}s")
                last[0] = time.monotonic()

    def emit(raw: bytes, err: bool) -> None:
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        text = raw.decode("utf-8", "replace")
        ln = redact(text)
        say(ln)
        if err:
            # Unredacted: redact() masks a key only once 20 characters of it sit on one line, so a split key's
            # redacted first half hides the match that withholds its second half (log_block scans both forms).
            _RUN["tail"].append(text)
        tags = TAG_RE.findall(ln)
        if tags and tags[-1] in EXIT_REASONS:
            _RUN["tag"] = tags[-1]
        last[0] = time.monotonic()

    sel = selectors.DefaultSelector()
    try:
        threading.Thread(target=watchdog, daemon=True).start()
        bufs = {}
        for f, err in ((proc.stderr, True), (proc.stdout, False)):
            sel.register(f, selectors.EVENT_READ, err)
            bufs[f.fileno()] = b""
        while sel.get_map():
            for key, _ in sorted(sel.select(), key=lambda kv: not kv[0].data):
                fd, err = key.fileobj.fileno(), key.data
                chunk = os.read(fd, 65536)
                if not chunk:
                    sel.unregister(key.fileobj)
                    if bufs[fd]:
                        emit(bufs[fd], err)
                    continue
                *lines, bufs[fd] = (bufs[fd] + chunk).split(b"\n")
                for raw in lines:
                    emit(raw, err)
        return proc.wait()
    finally:
        done.set()
        sel.close()
        if proc.poll() is None:  # this process is being torn down: let run.sh checkpoint and wipe
            to_group(signal.SIGTERM)
            proc.wait()
        # run.sh's output filters reach EOF only after run.sh exits: its reaping is not the group's end.
        settle_group(proc.pid, before)
        for f in (proc.stdout, proc.stderr):
            f.close()
        restore(prev)


def _pgid_has_running_member(pgid: int) -> bool:
    """False when every process in `pgid` is gone or a zombie (killpg(0) still succeeds on zombies)."""
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            st = open(f"/proc/{name}/stat").read().rsplit(")", 1)[1].split()
            if int(st[2]) == pgid and st[0] != "Z":
                return True
        except (OSError, ValueError, IndexError):
            continue
    return False


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return _pgid_has_running_member(pgid)


def children() -> set[int]:
    """This process's children, zombies included, from every thread (an orphan goes to one of them)."""
    out: set[int] = set()
    try:
        tasks = os.listdir("/proc/self/task")
    except OSError:
        return out
    for t in tasks:
        try:
            with open(f"/proc/self/task/{t}/children") as fh:
                out.update(int(p) for p in fh.read().split())
        except (OSError, ValueError):
            pass
    return out


def _pgid_of(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return int(fh.read().rsplit(")", 1)[1].split()[2])
    except (OSError, ValueError, IndexError):
        return None


def _orphan_leaders(extra: set[int]) -> set[int]:
    """One representative per orphan session: the leader (pgid == pid), else the smallest pid in that pgid."""
    by_pg: dict[int, list[int]] = {}
    for pid in extra:
        if (pg := _pgid_of(pid)) is not None:
            by_pg.setdefault(pg, []).append(pid)
    out: set[int] = set()
    for pg, pids in by_pg.items():
        out.add(pg if pg in pids else min(pids))
    return out


def _launcher_groups() -> set[int]:
    """Groups an orphan's killpg must never hit: this process's (the kernel's), its parent's (the Jupyter server's)
    and its session's."""
    out = {os.getpgrp(), os.getsid(0)}
    try:
        out.add(os.getpgid(os.getppid()))
    except OSError:
        pass
    return out


def _sigkill_orphan(pid: int) -> None:
    """SIGKILL the orphan and its whole group: setsid grandchildren, and the children of an orphan that set its own
    group without a new session, outlive kill(pid) alone. An orphan in one of the launcher's own groups (a child
    made outside run.sh, which starts its own session) is killed by pid only."""
    if (pg := _pgid_of(pid)) is not None and pg > 1 and pg not in _launcher_groups():
        try:
            os.killpg(pg, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _reap(target: int) -> None:
    """waitpid(target, WNOHANG) until nothing more is ready: a pid, or -pgid for one process group. Never -1: in a
    kernel, Popen objects and the kernel own other children."""
    while True:
        try:
            pid, _ = os.waitpid(target, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def _reap_subreaper_zombies(before: set[int]) -> None:
    """Zombies whose parent is this process but /proc/self/task/*/children missed them (seen under lazy PID 1)."""
    me = os.getpid()
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in before:
            continue
        try:
            st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
            if st[0] == "Z" and int(st[1]) == me:
                _reap(pid)
        except (OSError, ValueError, IndexError):
            continue


def settle_group(pgid: int | None, before: set[int]) -> None:
    """Return once process group `pgid` (run.sh's session, already reaped) has no process left and no child of this
    process is left that was not one before the run (`before`): the launch has not ended while any process it made
    lives on (the stop contract). As the child subreaper (subreaper_check), the orphans of the run are this
    process's to reap: run.sh's output filters, which reach EOF only after run.sh exits, and anything that left the
    group (setsid). Past GROUP_GRACE_S what is left is named and SIGKILLed; GROUP_KILL_S later the rest is named.
    pgid None: the orphans only."""
    deadline, killed = time.monotonic() + GROUP_GRACE_S, False
    while True:
        if pgid is not None:
            _reap(-pgid)
        extra = children() - before
        for pid in extra:
            _reap(pid)
        _reap_subreaper_zombies(before)
        extra = children() - before
        group = pgid is not None and group_alive(pgid)
        if not group and not extra:
            return
        if time.monotonic() >= deadline:
            if killed:
                if group:
                    say(f"launch: process group {pgid} still present {GROUP_KILL_S:g} s after SIGKILL (unreaped)",
                        err=True)
                for pid in sorted(extra):
                    try:
                        st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
                    except OSError:
                        continue
                    if st[0] == "Z":
                        if int(st[1]) == os.getpid():
                            _reap(pid)
                        continue
                    say(f"launch: unreaped pid={pid} pgid={_pgid_of(pid)} still present {GROUP_KILL_S:g} s after "
                        "SIGKILL", err=True)
                return
            if group:
                say(f"launch: process group {pgid} still alive {GROUP_GRACE_S:g} s after run.sh exited; SIGKILL",
                    err=True)
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            for pid in sorted(_orphan_leaders(extra)):
                say(f"launch: unreaped pid={pid} pgid={_pgid_of(pid)} {GROUP_GRACE_S:g} s after run.sh exited; SIGKILL",
                    err=True)
                _sigkill_orphan(pid)
            deadline, killed = time.monotonic() + GROUP_KILL_S, True
        time.sleep(0.01)


# prctl(2): as the child subreaper, launch.py gets every orphan of the run (leftover groups): a pod's
# PID 1 that never reaps would otherwise keep run.sh's exited filters as zombies in its group for good.
PR_SET_CHILD_SUBREAPER = 36
PR_GET_CHILD_SUBREAPER = 37
SUBREAPER_CHECK = "subreaper"


def _prctl(option: int, arg: int) -> None:
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(option, arg, 0, 0, 0) != 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))


def get_subreaper() -> int:
    import ctypes

    v = ctypes.c_int(-1)
    _prctl(PR_GET_CHILD_SUBREAPER, ctypes.addressof(v))
    return v.value


def set_subreaper(flag: int) -> None:
    _prctl(PR_SET_CHILD_SUBREAPER, flag)


def subreaper_check() -> int | None:
    """Every staged launch, dry runs too, before the sealed open and any decrypt: become the child subreaper and read
    it back. `launch: preflight subreaper ok (0.0s)`, or the refusal naming errno, exit 5 (refuse:subreaper)."""
    import errno
    import a100_check

    t0 = time.monotonic()
    why = None
    if not sys.platform.startswith("linux"):
        why = f"not Linux ({sys.platform})"
    else:
        try:
            set_subreaper(1)
            if (got := get_subreaper()) != 1:
                why = f"PR_GET_CHILD_SUBREAPER reads {got}, not 1"
        except OSError as e:
            why = f"prctl PR_SET_CHILD_SUBREAPER failed: errno {e.errno} ({errno.errorcode.get(e.errno, 'unknown')})"
    if why is None:
        say(a100_check.OK_LINE.format(check=SUBREAPER_CHECK, seconds=time.monotonic() - t0))
        return None
    say(a100_check.LINE.format(check=SUBREAPER_CHECK, reason=why, tag=SUBREAPER_CHECK))
    return refuse("subreaper", BLOB_EXIT)


REAPER_TAIL = "; the subreaper takes them from here"


def note(text: str) -> None:
    """A log line that is never stream output: the panel in a kernel, stderr outside one; not in the exit block."""
    if _LOG:
        _LOG[0].add(text)
    else:
        print(text, file=sys.stderr, flush=True)


def cpu_line() -> str:
    """Every staged launch, dry runs too, informative only (never a refusal): the CPUs the host reports, the ones this
    session may run on, and the load. CEDIA's node ran the contract suite 4.4x slower with count 256, affinity 4 and
    load 587 from other users' jobs (2026-11-12); the gate's time scale (gate.py) is what copes with it."""
    count = os.cpu_count() or "unknown"
    try:
        affinity = str(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        affinity = "unknown"
    try:
        with open("/proc/loadavg") as fh:
            load = " ".join(fh.read().split()[:3]) or "unknown"
    except OSError:
        load = "unknown"
    return f"launch: preflight cpu: count {count}, affinity {affinity}, load {load}"


def _hold_orphan() -> tuple[int, int]:
    """A shell leaves a cat blocked on a pipe behind and exits: the orphan's pid and the pipe's write end, which keeps
    it alive. Closing that end, or this process dying, ends it, so the orphan never outlives the probe."""
    r, w = os.pipe()
    try:
        # a background job's stdin is /dev/null before its own redirections: the pipe reaches it through fd 3
        p = subprocess.run(["/bin/sh", "-c", "exec 3<&0; cat <&3 >/dev/null 2>&1 3<&- & echo $!"], stdin=r,
                           capture_output=True, text=True, timeout=5)
        return int(p.stdout.strip()), w
    except BaseException:
        os.close(w)
        raise
    finally:
        os.close(r)


def _parent_of(pid: int) -> int:
    with open(f"/proc/{pid}/stat") as fh:
        return int(fh.read().rsplit(")", 1)[1].split()[1])


def reaper_probe(settle_s: float = 0.8) -> str:
    """Before subreaper_check, informative only (never a refusal): where an orphan of this process goes and whether
    that process reaps it, so a node whose PID 1 never reaps is a named fact. A shell leaves a
    child blocked on a pipe behind and exits; the child's parent is read while the pipe holds it alive, then the pipe
    is closed and the probe watches whether it is gone (reaped) or a zombie once it has ended. A fixed 0.2 s sleep
    could end and be reaped before the first read under load (load 22-60, 2026-11-20), so the orphan lives until it
    is released; a first read that fails anyway is retried once with a fresh orphan. The time is from the release.
    Under a second."""
    import re as _re

    w = -1
    try:
        for retry in (False, True):
            pid, w = _hold_orphan()
            try:
                ppid = _parent_of(pid)
                break
            except (OSError, ValueError, IndexError):
                os.close(w)
                w = -1
                if retry:
                    raise
        if ppid == os.getpid():
            os.close(w)
            w = -1
            os.waitpid(pid, 0)
            return f"launch: preflight reaper: orphans already come to this process{REAPER_TAIL}"
        try:  # some sandboxes mask PID 1's /proc entries: its name is a detail, not the answer
            with open(f"/proc/{ppid}/comm") as fh:
                comm = _re.sub(r"[^A-Za-z0-9._-]", "?", fh.read().strip())[:15] or "?"
        except OSError:
            comm = "?"
        os.close(w)
        w = -1
        t0 = time.monotonic()
        while time.monotonic() < t0 + settle_s:
            try:
                with open(f"/proc/{pid}/stat") as fh:
                    fh.read()
            except FileNotFoundError:
                ms = round((time.monotonic() - t0) * 1000)
                return f"launch: preflight reaper: orphans go to pid {ppid} ({comm}), reaped yes in {ms} ms{REAPER_TAIL}"
            except ProcessLookupError:  # caught mid-exit: the next open decides
                pass
            time.sleep(0.02)
        ms = round((time.monotonic() - t0) * 1000)
        return f"launch: preflight reaper: orphans go to pid {ppid} ({comm}), reaped no in {ms} ms{REAPER_TAIL}"
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as e:
        return f"launch: preflight reaper: could not tell ({type(e).__name__}){REAPER_TAIL}"
    finally:
        if w >= 0:
            os.close(w)


def hold_subreaper() -> tuple[int | None, set[int]]:
    """Before a launch: the subreaper flag to restore after it (None: unreadable, nothing to restore) and the
    children this process already had (the kernel's own)."""
    try:
        prev = get_subreaper() if sys.platform.startswith("linux") else None
    except OSError:
        prev = None
    return prev, children()


def release_subreaper(prev: int | None, before: set[int]) -> None:
    """After a launch, whatever way it ended: reap what it orphaned, then put the flag back, so a later cell's orphans
    go where they went before (in a kernel, launch.py runs inside the long-lived ipykernel). Never the other order:
    an orphan made in between would go to a parent that does not reap it."""
    settle_group(None, before)
    if prev is not None:
        try:
            if get_subreaper() != prev:
                set_subreaper(prev)
        except OSError:
            pass


def restore(prev: dict) -> None:
    for sig, h in prev.items():
        signal.signal(sig, signal.SIG_DFL if h is None else h)


def _stop(signum, frame):
    raise SystemExit(128 + signum)


LOCK_NAME = "clara.lock"


def reap_stale_jobs() -> tuple[int | None, int | None]:
    """Take the node-wide launch lock, then wipe every <shm>/clara-* dir: what an earlier launch
    killed before its wipe ran left there (a job key, plaintext scratch). The lock is an flock the
    kernel releases when its holder dies, however it dies; the caller keeps the fd open and passes
    it to run.sh, so it is held while any process of this run lives. When another launch holds it,
    nothing is reaped and the caller refuses to start (a run without the lock could be reaped). Returns (dirs reaped or None when skipped, lock fd or None). Logs only counts."""
    import crypto

    root = crypto.shm_root()
    fd = os.open(root / LOCK_NAME, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        say("launch: live launch, reap skipped", err=True)
        return None, None
    import runlock

    # Never a dir whose run lock is held: a run started without this lock (a dry run) and orphaned by a kernel kill.
    stale = [d for d in sorted(root.glob("clara-*")) if runlock.live(d) is None]
    for d in stale:
        crypto.wipe_tree(d)
    say(f"launch: reaped {len(stale)} stale job dir(s)", err=True)
    return len(stale), fd


def run_with_secrets(cmd: list[str], env: dict, secrets: blob.Secrets, job: str) -> int:
    """Place the job key, hand the token over a pipe, run, and wipe the job dir on every way out:
    run.sh done or failed, a stop signal before run.sh started (SystemExit), an error."""
    import crypto

    main_thread = threading.current_thread() is threading.main_thread()
    prev = {sig: signal.signal(sig, _stop) for sig in STOP_SIGNALS} if main_thread else {}
    r = w = lock = None
    try:
        try:
            _, lock = reap_stale_jobs()
            if lock is None:
                # Running without the lock would leave this job's dir for the next launch to reap.
                say("launch: another launch holds the node lock; one run per node at a time", err=True)
                return refuse("node-lock", KEY_EXIT)
            crypto.install_job_key(secrets.job_key, job)
            r, w = os.pipe()
            os.write(w, secrets.hf_token.encode())
            os.close(w)
            w = None
        except (crypto.CryptoError, OSError) as e:
            say(f"launch: job key not placed: {e}", err=True)
            return refuse("key-not-placed", KEY_EXIT)
        env = {**env, crypto.TOKEN_FD_VAR: str(r)}
        _RUN["phase"] = "run.sh"
        return relay(cmd, env=env, pass_fds=(r, lock))
    finally:
        # A stop signal now must not cut the wipe short.
        for sig in prev:
            signal.signal(sig, signal.SIG_IGN)
        for fd in (r, w):
            if fd is not None:
                os.close(fd)
        # Only under the lock: a refused launch must not wipe the live job dir of the launch that holds it.
        if lock is not None:
            wipe_job(job)
            os.close(lock)
        restore(prev)


def read_record(path: Path) -> str | None:
    """The 64-hex sha256 the launcher cell recorded, or None for a missing, linked or malformed record."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as fh:
            raw = fh.read(128)
    except OSError:
        return None
    text = raw.decode("ascii", "replace")
    text = text[:-1] if text.endswith("\n") else text
    return text if SHA256_RE.fullmatch(text) else None


def bundle_record(environ) -> Path:
    """The launcher cell's record of the uploaded tarball's sha256: CLARA_CACHE ($HOME/.cache/clara)/bundle.sha256."""
    return Path(environ.get("HOME", "")) / ".cache" / "clara" / "bundle.sha256"


def bundle_check(dry: bool, record: Path | None = None) -> tuple[int, str | None]:
    """(0, sha256) once the unpacked bundle is what its BUNDLE.json lists and the cell's record of the tarball's
    sha256 is there; prints the bundle line. (3 or 8, None) otherwise, with one line telling the operator to Stop:
    nothing re-extracts. A tree without BUNDLE.json is a development checkout, never an unpacked bundle (every cut
    holds one): (0, None), and run.sh decides as it always has, a dry run unverified, a real run refused with exit 3
    before env.sh is sourced."""
    record = record if record is not None else BUNDLE_RECORD or bundle_record(os.environ)

    def fresh(why: str, tag: str, rc: int = BUNDLE_EXIT) -> tuple[int, None]:
        say(f"launch: bundle not verified ({why}); Stop the server and upload a fresh bella.tar.gz in a new session",
            err=True)
        return refuse(tag, rc), None

    if not os.path.lexists(HERE / "BUNDLE.json"):
        say("launch: development checkout (no BUNDLE.json): bundle not verified; run.sh refuses a real run",
            err=True)
        return 0, None
    sha = read_record(record)
    # A drill from a cut unpacked by hand (tests, drills) has no tarball to record; the launcher cell never
    # passes --dry-run, so a launch always needs the record.
    drill = sha is None and dry and not os.path.lexists(record)
    if sha is None and not drill:
        return fresh(f"no sha256 record of the uploaded tarball at {record}", "bundle-record")
    # As run.sh runs it: isolated, no site, no bytecode, an environment built from scratch.
    env = {"HOME": os.environ.get("HOME", ""), "PATH": RUN_PATH, "LC_ALL": "C"}
    try:
        r = subprocess.run([sys.executable, "-I", "-S", "-B", str(HERE / "gate.py"), "verify-bundle"], env=env,
                           capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as e:
        return fresh(f"gate.py verify-bundle did not run: {type(e).__name__}", "bundle-gate")
    for ln in (r.stdout + r.stderr).splitlines():
        say(redact(ln), err=True)
    if r.returncode:
        if r.returncode == KEY_EXIT:
            return fresh(f"gate.py verify-bundle exit {r.returncode}", "bundle-recipient", KEY_EXIT)
        return fresh(f"gate.py verify-bundle exit {r.returncode}", "bundle-mismatch")
    if drill:
        say("launch: dry run without a bundle record: bundle verified, its tarball sha256 unknown", err=True)
        return 0, None
    say(f"launch: bundle sha256 {sha} verified")
    return 0, sha


def venv_layout_problem(home: str, toml: Path | None = None, venv_root: str | None = None) -> str | None:
    """Why image.toml's session_venv is not the image's venv that session_setup.sh will seal (gate.py seal-venv) and
    run.sh resolves the image interpreter through, or None: it exists with a pyvenv.cfg, whose home holds a python3
    outside HOME and the scratch dirs, a base by run.sh's rule that is the one image.toml pins when it pins one, and
    its site dir passes
    node_check.site_dir_problems with that session_venv. Checked before any key is read or any paste opened: attempt
    4's exit 5 came from the seal step after the open."""
    import node_check

    toml = HERE / "image.toml" if toml is None else toml
    sv = node_check.image_session_venv(toml)
    if not sv or not os.path.isabs(sv):
        return f"{toml.name} names no absolute session_venv"
    venv = Path(sv)
    try:
        if not venv.is_dir() or venv.is_symlink() or not (venv / "pyvenv.cfg").is_file():
            return f"session_venv {sv}: not a venv directory with a pyvenv.cfg"
        cfg = node_check.read_pyvenv(venv)
        pinned = tomllib.loads(toml.read_text()).get("python") or None
    except (OSError, ValueError, UnicodeDecodeError) as e:
        return f"session_venv {sv}: unreadable ({type(e).__name__})"
    base = cfg.get("home", "")
    if not os.path.isabs(base):
        return f"session_venv {sv}: pyvenv.cfg home is not an absolute path"
    real = os.path.realpath(os.path.join(base, "python3"))
    if not os.path.isfile(real):
        return f"session_venv {sv}: pyvenv.cfg home {base} holds no python3"
    homes = (os.path.realpath(home),) if home else ()
    if any(real == r or real.startswith(r.rstrip("/") + "/") for r in (*homes, *node_check.SCRATCH_ROOTS)):
        return f"session_venv {sv}: pyvenv.cfg home resolves to {real}, under HOME or a scratch dir, not the image"
    if pinned:
        # The pin is held to the venv's base by run.sh's rule (verify_image.venv_base: pyvenv.cfg executable, else
        # home/python<version>, else home/python3), never to home/python3 alone: on the node /usr/bin/python3 is
        # 3.10 beside the 3.11 base (a testbed run), and that comparison refused the right pin.
        import a100_check

        img = tomllib.loads(toml.read_text())
        series = ".".join(str(img.get("version") or "").split(".")[:2])
        vb = a100_check.verify_image_module().venv_base(sv, series, img.get("candidates") or ())
        base_real = vb.real if not vb.kind else real
        if os.path.realpath(pinned) != base_real:
            return f"session_venv {sv}: pyvenv.cfg home resolves to {base_real}, image.toml pins {pinned}"
    import runlock

    # Never under the session venv's dir (BELLA_VENV_ROOT/clara-<uid>; this process's root unless one is given) nor
    # under the cache, where it used to live.
    site = [str(venv / node_check.SITE_REL)]
    root = venv_root if venv_root is not None else os.environ.get("BELLA_VENV_ROOT")
    problems = node_check.site_dir_problems(site, runlock.session_venv({"BELLA_VENV_ROOT": root}), sv)
    problems += node_check.site_dir_problems(site, Path(home or "/nonexistent") / ".cache" / "clara" / "venv", sv)
    return problems[0] if problems else None


def preflight_config(rest: list[str], environ: dict) -> Path | None:
    """The job config the preflight sizes its checks from: run.sh's --config, else jobs/<BELLA_JOB>.toml."""
    configs = [rest[i + 1] for i, a in enumerate(rest[:-1]) if a == "--config"]
    if configs:
        return Path(configs[-1])
    job = environ.get("BELLA_JOB") or ""
    cand = HERE / "jobs" / f"{job}.toml"
    return cand if JOB_NAME_RE.fullmatch(job) and cand.is_file() else None


def kernel_interpreter() -> tuple[str, str]:
    """(sys.executable, sys.prefix) of this process: the kernel's, when launch.py runs in the cell."""
    return sys.executable or "", sys.prefix


def kernel_python(dry: bool) -> int | None:
    """In a kernel only: the kernel's interpreter against image.toml's session_venv (a100_check.kernel_python_problem,
    the rule TESTBED.md step 0 types). A match prints the comparison and the ok line; a mismatch refuses
    (refuse:kernel-python), on a dry run it is a note. Outside a kernel (a terminal launch, the tests' runs) None."""
    import a100_check
    import node_check

    if _kernel() is None:
        return None
    exe, prefix = kernel_interpreter()
    sv = node_check.image_session_venv(HERE / "image.toml")
    seen = a100_check.kernel_seen(exe, prefix, sv)
    why = a100_check.kernel_python_problem(sv, exe, prefix)
    check = a100_check.KERNEL_CHECK
    if why is None:
        say(f"launch: preflight {check}: {seen}")
        say(a100_check.OK_LINE.format(check=check, seconds=0.0))
        return None
    if dry:
        say(f"launch: preflight {check} note: dry run, {why}: {seen}")
        return None
    say(a100_check.LINE.format(check=check, reason=f"{why}: {seen}", tag=check))
    return refuse("kernel-python", BLOB_EXIT)


def pre_seal(environ: dict, rest: list[str], dry: bool) -> int | None:
    """Run 1's checks before the seal line (and before getpass, on a terminal launch): the kernel's interpreter
    (kernel_python), a100_check.preflight, then the session's time left against the rerun margin. Exit 5 with the
    failing check's tag, or None to go on to key entry."""
    import a100_check

    _RUN["phase"] = "preflight"
    if (rc := kernel_python(dry)) is not None:
        return rc
    # A pty as this process's stdout (--terminal): the reader probe runs over a pty too. In a kernel, stdout is the
    # kernel's stream, not a terminal.
    try:
        tty = sys.stdout is not None and sys.stdout.isatty()
    except (AttributeError, ValueError, OSError):
        tty = False
    failed = a100_check.preflight(environ, preflight_config(rest, environ), dry, say, bundle=HERE, tty=tty)
    if failed is not None:
        # The tag's own code (hub-unreachable is 12, not a refusal), else 5.
        return refuse(failed.tag, EXIT_REASONS.get(failed.tag, (BLOB_EXIT, ""))[0])
    line, short = run1_time(environ, chunk_s=chunk_seconds(rest))
    say(line)
    if short:
        say(SESSION_SHORT_LINE)
        return refuse("session-short", BLOB_EXIT)
    return None


# urllib opener for gated_access; None is precheck's own (no redirects followed). Tests swap in a recording one.
HUB_OPENER = None


def gated_access(token: str | None, rest: list[str], environ: dict) -> int | None:
    """Right after the secrets open on a real run: jobs/precheck.live_access for the job config's [model], a live
    authenticated HEAD of config.json at the pinned sha (never the HF cache: a cached snapshot proves nothing). None to
    go on; on 401/403/404, an unreachable hub, a missing token or a malformed config, its line and the exit code, with
    nothing started. No job config resolves (preflight_config): None, and lora.py's precheck decides as before."""
    config = preflight_config(rest, environ)
    if config is None:
        return None
    _RUN["phase"] = "access"
    sys.path.insert(0, str(HERE / "jobs"))
    import precheck

    try:
        with open(config, "rb") as fh:
            model = tomllib.load(fh)["model"]
        if not all(isinstance(model.get(k), str) for k in ("id", "revision", "token_env", "licence_name", "url")):
            raise KeyError("model")
    except (OSError, tomllib.TOMLDecodeError, KeyError, TypeError, AttributeError):
        say("launch: access: the job config's [model] table does not load (refuse:config-invalid)", err=True)
        return refuse("config-invalid", 2)
    rc, msg = precheck.live_access(model, token, opener=HUB_OPENER, who="launch: access")
    say(msg, err=bool(rc))
    if not rc:
        return None
    m = TAG_RE.search(msg)
    return refuse(m.group(1) if m else "hub-unreachable", rc)


def terminal_job(stage: str, rest: list[str], environ: dict, jobs: Path | None = None) -> tuple[str | None, str]:
    """(job, "") for a --terminal launch, or (None, why). The job is the config's, as the cell's constant names it:
    the config is <jobs>/<job>.toml after realpath, its [job] name is <job>, and BELLA_JOB, when set, is <job>."""
    jobs = HERE / "jobs" if jobs is None else jobs
    if stage != TERMINAL_STAGE:
        return None, f"{TERMINAL_FLAG} launches the {TERMINAL_STAGE} stage only"
    configs = [rest[i + 1] for i, a in enumerate(rest[:-1]) if a == "--config"]
    if len(configs) != 1 or rest.count("--config") != 1:
        return None, f"{TERMINAL_FLAG} needs one --config in the bundle's jobs/"
    try:
        real, home = Path(configs[0]).resolve(strict=True), jobs.resolve(strict=True)
    except (OSError, RuntimeError):
        return None, f"no config at {configs[0]}"
    job = real.name[:-len(".toml")] if real.name.endswith(".toml") else ""
    if real.parent != home or not JOB_NAME_RE.fullmatch(job) or not real.is_file():
        return None, f"the config is not a jobs/<job>.toml of this bundle ({home})"
    try:
        with open(real, "rb") as fh:
            name = tomllib.load(fh).get("job", {}).get("name")
    except (OSError, tomllib.TOMLDecodeError):
        return None, f"jobs/{real.name} does not parse"
    if name != job:
        return None, f"jobs/{real.name} names another job"
    if environ.get("BELLA_JOB", job) != job:
        return None, f"BELLA_JOB is set to another job; the config's is {job}"
    return job, ""


# This launch's state for its last lines: the verified bundle's sha256 (session line); the phase it is in and the
# refusal tag last set or relayed (exit line); the stderr lines it relayed or wrote (the exit line's log block).
_RUN: dict = {"bundle": None, "phase": "bundle", "tag": None, "tail": collections.deque(maxlen=LOG_TAIL)}


def refuse(tag: str, rc: int) -> int:
    """rc, with `tag` (heuristic.EXIT_REASONS) as the reason the exit line gives."""
    _RUN["tag"] = tag
    return rc


def exit_line(rc: int, phase: str, tag: str | None) -> str:
    """`launch: exit N at PHASE: REASON`: the tag's reason when its code is rc, else UNTAGGED and the exit-table row."""
    code, text = EXIT_REASONS.get(tag or "", (None, ""))
    return EXIT_LINE.format(rc=rc, phase=phase, reason=text if code == rc else untagged_reason(rc))


def _hazard(text: str) -> bool:
    """Whether a log line trips the after-wipe secret scan or the saved launcher's own checks (preflight.py)."""
    try:
        import preflight

        return preflight.text_hazard(text)
    except Exception:  # noqa: BLE001 - no scanner, no line
        return True


def log_line(text: str) -> str:
    """One line of the exit line's block: redacted, withheld on a secret-scan hit, printable ASCII, LOG_MAX chars."""
    text = redact(text)
    shown = "".join(c if " " <= c <= "~" else "?" for c in text)
    if _hazard(text) or _hazard(shown):
        shown = LOG_WITHHELD
    return (LOG_PREFIX + shown)[:LOG_MAX]


def _span_patterns() -> list[tuple[re.Pattern, bool]]:
    """(pattern, on the joined() projection) for the key and token formats a split can hide (gate.SPLIT_SCAN), each on
    the lines run together with no separator and on their projection, plus preflight's identity and hf_ prefixes.
    The age identity and GitHub's classic tokens are capped at their length, so a match ends where the key does and
    the next line is not withheld for starting with a letter."""
    import gate
    import preflight

    capped = {"age identity": re.compile(rf"AGE-SECRET-KEY-(?:1[{gate.BECH32}]{{0,58}})?", re.I),
              "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,36}|github_pat_[A-Za-z0-9_]{30,}")}
    pats = []
    for what, pat in gate.SECRET_PATTERNS:
        if what in gate.SPLIT_SCAN:
            raw = capped.get(what, pat)
            pats += [(raw, False), (capped.get(what, gate.JOINED_OVERRIDE.get(what, pat)), True)]
    return pats + [(preflight.NB_FORBIDDEN, False), (preflight.NB_FORBIDDEN, True)]


def _span_lines(texts: list[str]) -> set[int]:
    """Indexes of the lines a key or token match covers when the lines are read as one text."""
    raw, raw_of, proj, proj_of = [], [], [], []
    for i, t in enumerate(texts):
        raw.append(t)
        raw_of += [i] * len(t)
        kept = [c for c in t if "\x21" <= c <= "\x7e"]
        proj += kept
        proj_of += [i] * len(kept)
    text, ptext = "".join(raw), "".join(proj)
    out: set[int] = set()
    for pat, on_proj in _span_patterns():
        src, of = (ptext, proj_of) if on_proj else (text, raw_of)
        for m in pat.finditer(src):
            if m.end() > m.start():
                out.update(of[m.start():m.end()])
    return out


def _spans_hit(texts: list[str]) -> bool:
    """Whether lines that are each clean trip the scan once read together: run together with no separator, and one
    per line (text_hazard's own joined() projection then drops the newlines)."""
    return _hazard("".join(texts)) or _hazard("\n".join(texts))


def log_block(tail: list[str]) -> list[str]:
    """The exit line's log block: log_line on each line, then every line that takes part in a secret split across
    lines withheld as well (review 2026-11-03: two relayed stderr lines each carried half an age identity, and each
    passed log_line on its own).

    The tail holds the relayed lines unredacted (redact() masks a key half of 20+ characters, which would hide the
    match that withholds the other half), so the scan covers both forms.

    Keys and prefixed tokens: every line a match covers on the redacted lines run together (no separator), or on
    their joined() projection, is withheld, lines already withheld included in the text: a withheld line holding
    `AGE-SECRET-KEY-1` and part of the body also withholds the line holding the rest. Whatever else the scan refuses
    (high-entropy runs, base64 blobs, manifest patterns): in each run of lines still shown, the first window of
    adjacent lines that trips text_hazard, read on the redacted and the shown text, has its shortest tripping suffix
    withheld, so the lines before the split stay readable. A line after a key can be withheld when it starts with
    characters the key's format allows (a token of no fixed length): the scan errs that way. Each run of withheld lines
    is then one `[N lines withheld: secret pattern]` line, so nothing is dropped without a count."""
    out = [log_line(ln) for ln in tail]
    gone = (LOG_PREFIX + LOG_WITHHELD)[:LOG_MAX]
    red = [redact(ln) for ln in tail]
    try:
        spanned = _span_lines(red) | _span_lines(list(tail))
    except Exception:  # noqa: BLE001 - no scanner, no block
        return [gone] * len(out)
    for k in spanned:
        out[k] = gone
    shown = [ln[len(LOG_PREFIX):] for ln in out]

    def hit(a: int, b: int) -> bool:
        return any(_spans_hit(src[a:b + 1]) for src in (red, shown, tail))

    i, n = 0, len(out)
    while i < n:
        j = i + 1
        while out[i] != gone and j < n and out[j] != gone:
            if hit(i, j):
                k = next(k for k in range(j - 1, i - 1, -1) if hit(k, j))
                out[k:j + 1] = [gone] * (j + 1 - k)
                break
            j += 1
        i = j if out[i] == gone else i + 1
    block, run = [], 0
    for ln in [*out, None]:
        if ln == gone:
            run += 1
            continue
        if run:
            block.append(LOG_PREFIX + withheld_run(run))
            run = 0
        if ln is not None:
            block.append(ln)
    return block


def last_lines(rc: int) -> list[str]:
    """The lines before the session line: on rc other than 0 and 75, the exit line, then in a kernel the log block
    (log_block; the panel log, where these lines also went, dies with the kernel)."""
    if rc in (0, CHUNK_EXIT):
        return []
    lines = [exit_line(rc, _RUN["phase"], _RUN["tag"])]
    if _LOG:
        lines += log_block(list(_RUN["tail"]))
    return lines


def main(argv: list[str] | None = None, sealed: str | None = None) -> int | None:
    """The exit code, or None when key entry waits for a sealed paste and nothing ran. `sealed` is the launcher cell's
    BELLA_SEALED slot: an armored age file, or empty."""
    argv = sys.argv[1:] if argv is None else argv
    staged = bool(argv) and argv[0] in (*STAGES, "all")
    _RUN.update(bundle=None, phase="env", tag=None)
    _RUN["tail"].clear()
    kernel = _kernel() if staged else None
    if kernel is not None and TERMINAL_FLAG in argv[1:]:
        # The cell's path is the panel: --terminal is refused as a flag, before the panel and any phase.
        refuse("terminal", BLOB_EXIT)
        put_line(exit_line(BLOB_EXIT, "env", _RUN["tag"]))
        put_line(session_line(BLOB_EXIT, dict(os.environ), chunk_s=chunk_seconds(argv)))
        return BLOB_EXIT
    if kernel is not None:
        why = _open_panel(kernel)
        if why is not None:
            put_line(why)
            if why == PANEL_DEBUG_LINE:
                refuse("kernel-debug", BLOB_EXIT)
            else:
                refuse("kernel-no-id", BLOB_EXIT)
            put_line(exit_line(BLOB_EXIT, "env", _RUN["tag"]))
            put_line(session_line(BLOB_EXIT, dict(os.environ), chunk_s=chunk_seconds(argv)))
            return BLOB_EXIT
    pasted = sealed if isinstance(sealed, str) and sealed.strip() else None
    sealed = None
    try:
        return _main_lined(argv, staged, pasted, chunk_seconds(argv))
    finally:
        pasted = None
        _close_log()


def _main_lined(argv: list[str], staged: bool, pasted: str | None = None, chunk_s: float = CHUNK_S) -> int | None:
    # The rerun-or-stop line must also follow a stop signal (_stop raises SystemExit) or a crash.
    # subreaper_check sets the flag in _main; it is put back on every way out, after the orphans are reaped.
    prev, before = hold_subreaper()
    try:
        try:
            rc = _main(argv, pasted)
        except SystemExit as e:
            if staged:
                code = e.code if isinstance(e.code, int) and not isinstance(e.code, bool) else 1
                _last(code, chunk_s)
            raise
        except BaseException:
            if staged:
                _RUN["tag"] = "crash"
                _last(1, chunk_s)
            raise
        if staged and rc is not None:
            _last(rc, chunk_s)
        return rc
    finally:
        release_subreaper(prev, before)


def _last(rc: int, chunk_s: float = CHUNK_S) -> None:
    for i, ln in enumerate(last_lines(rc)):
        if i:
            cell(ln)
        else:
            say(ln)
    say(session_line(rc, dict(os.environ), bundle=_RUN["bundle"], chunk_s=chunk_s))


def _main(argv: list[str], pasted: str | None = None) -> int | None:
    if argv[:1] == ["check-job"]:
        problems = [p for p in (check_job(Path(a)) for a in argv[1:]) if p]
        for p in problems:
            say(f"launch: refusing: {p} (refuse:check-job)", err=True)
        return 7 if problems else 0
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in (*STAGES, "all"):
        say("usage: launch.py {bench|lora|report|all} [--secrets] [--setup] [--terminal] [run.sh options] | "
            "check-job SCRIPT.py ...\n" + __doc__)
        return 0 if argv[:1] in (["-h"], ["--help"]) else refuse("launch-usage", 2)
    stage, rest = argv[0], argv[1:]
    want_secrets, want_setup, terminal = "--secrets" in rest, "--setup" in rest, TERMINAL_FLAG in rest
    want_preflight = PREFLIGHT_FLAG in rest
    rest = [a for a in rest if a not in LAUNCH_FLAGS]
    if terminal:
        if _kernel() is not None or sys.stdin is None or not sys.stdin.isatty():
            why = f"{TERMINAL_FLAG} needs a terminal on stdin (a JupyterLab Terminal, not a cell or a pipe)"
        else:
            job, why = terminal_job(stage, rest, dict(os.environ))
        if why:
            say(f"launch: refusing: {why}; nothing ran", err=True)
            return refuse("terminal", BLOB_EXIT)
        os.environ["BELLA_JOB"] = job
    environ = dict(os.environ)
    _RUN["phase"] = "bundle"
    rc, _RUN["bundle"] = bundle_check("--dry-run" in rest)
    if rc:
        return rc
    if "--dry-run" not in rest and os.path.lexists(HERE / "BUNDLE.json"):
        # A real run of a cut: the image venv's layout before any secret is touched (a dry run never seals a venv;
        # a development checkout is refused by run.sh).
        _RUN["phase"] = "env"
        if why := venv_layout_problem(environ.get("HOME", "")):
            say(f"launch: {why}; nothing ran, no key read (refuse:venv-layout)", err=True)
            return refuse("venv-layout", BLOB_EXIT)
    dry = "--dry-run" in rest
    # Run 1 and every later start, before the preflight, any key prompt, paste or decrypt: no second run of a live job.
    _RUN["phase"] = "preflight"
    run1 = want_secrets and pasted is None and os.path.lexists(HERE / "BUNDLE.json") and (want_preflight or not dry)
    note(cpu_line())
    say(reaper_probe())
    if (rc := subreaper_check()) is not None:
        return rc
    if (rc := live_job(environ)) is not None:
        return rc
    if run1:
        # Run 1, before any key prompt, paste or decrypt: the node, then the session's time (pre_seal).
        if (rc := pre_seal(environ, rest, dry)) is not None:
            return rc
    # The session install (session_setup.sh, when the venv is not built), then on every such start, built just now or
    # not, node_check's hub check: the lib at the lock, the hub smoke and the Requires-Dist guard, before any key entry,
    # sealed open or blob read, so a broken or tampered stack refuses with nothing decrypted.
    early_setup = want_setup and (not dry or want_preflight)  # plain dry run (throwaway-key drill): old order
    if early_setup and (rc := setup_and_hub_check(environ)) is not None:
        return rc
    secrets = None
    if want_secrets and pasted is not None:
        # The slot is set: the sealed path, whatever the panel holds. The paste is read once and dropped.
        _RUN["phase"] = "sealed"
        _drop_slot()
        if not environ.get("BELLA_JOB"):
            say("launch: --secrets needs BELLA_JOB; the job key belongs to one job", err=True)
            return refuse("no-job", BLOB_EXIT)
        if sealed_box.runtime_problem() is not None:
            say(SEALED_UNAVAILABLE_LINE)
            return refuse("sealed-unavailable", BLOB_EXIT)
        key = _SEALED["key"]
        key_id = key.key_id if key is not None else None
        secrets, why = open_sealed(pasted, environ["BELLA_JOB"])
        pasted = key = None
        if why:
            say(SEALED_REFUSED.format(why=why))
            say(seal_offer())
            return refuse("sealed-refused", BLOB_EXIT)
        # A later exit is then visibly after the open; the kernel's key is dropped.
        say(SEALED_OPENED.format(job=environ["BELLA_JOB"], key_id=key_id))
    elif want_secrets:
        _RUN["phase"] = "secrets"
        try:
            secrets, why = read_secrets(environ)
        except EntryPending:
            _PANEL.status(f"{PANEL_MSG['ready']}: paste the {environ.get('BELLA_JOB')} secrets blob and Submit, then "
                          "run the cell again")
            line = seal_offer()
            say(line)
            if line == SEALED_UNAVAILABLE_LINE:
                return refuse("sealed-unavailable", BLOB_EXIT)
            return None
        if why:
            say(f"launch: {why}", err=True)
            if not environ.get("BELLA_JOB"):
                return refuse("no-job", BLOB_EXIT)
            return refuse("blob-refused", BLOB_EXIT)
    if secrets is not None and not dry:
        # The token exists from here on: before the assistant check, run.sh's contract suite, any download or any key
        # placed, the hub must answer it for the job's model at the pinned sha (the session install ran before key
        # entry).
        if (rc := gated_access(secrets.hf_token, rest, environ)) is not None:
            secrets = None
            return rc
    _RUN["phase"] = "assistant"
    ok, msg = assistant.decide(assistant.FLAG in rest, "--dry-run" in rest, assistant.detect())
    say(msg, err=not ok)
    if not ok:
        return refuse("assistant", 4)
    _RUN["phase"] = "check-job"
    problems = [p for p in (check_job(s) for s in stage_scripts(stage)) if p]
    for p in problems:
        say(f"launch: refusing: {p}", err=True)
    if problems:
        return refuse("check-job", 7)
    if (rc := inherited_env()) is not None:
        return rc
    if want_setup and not early_setup and (rc := setup_venv(environ)) is not None:
        return rc
    env = run_env(environ, dry="--dry-run" in rest)
    cmd = ["/bin/bash", str(HERE / "run.sh"), stage, *rest]
    if secrets is None:
        _RUN["phase"] = "run.sh"
        return relay(cmd, env=env)
    _RUN["phase"] = "secrets"
    return run_with_secrets(cmd, env, secrets, environ["BELLA_JOB"])


def inherited_env() -> int | None:
    """Exit 3 (env-inherited) when the kernel's environment would have bash source or preload code; None to go on."""
    _RUN["phase"] = "env"
    for var in ("BASH_ENV", "ENV", "LD_PRELOAD"):
        if os.environ.get(var):
            say(f"launch: refusing: {var} is set; a run never sources or preloads inherited code", err=True)
            return refuse("env-inherited", 3)
    return None


# The files session_setup.sh builds the venv from, hashed into its completion marker (the same list there).
SETUP_INPUTS = ("requirements-bella.txt", "install.py", "node_check.py", "gate.py", "session_setup.sh", "env.sh")
SETUP_MARKER = "venv.bella-setup-ok"
VENV_PROBE_S = 30


def setup_marker(environ: dict) -> Path:
    """session_setup.sh's completion marker, in CLARA_CACHE ($HOME/.cache/clara; in the venv, verify-site would refuse
    it). It names the venv it vouches for, which is on local disk and gone in a new session."""
    return Path(environ.get("HOME", "")) / ".cache" / "clara" / SETUP_MARKER


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def venv_reuse_problem(environ: dict, here: Path | None = None) -> str | None:
    """Why the session venv may not be reused on this start, or None: reuse needs session_setup.sh's marker naming
    this bundle's SETUP_INPUTS and the install and venv records as they are now, and the venv's python running.
    Integrity is still hub_check's and run.sh's: this only tells a finished build from an unfinished or stale one."""
    import install
    import node_check

    here = HERE if here is None else here
    py = venv_python(environ)
    venv = py.parent.parent
    if not os.access(py, os.X_OK):
        return f"no session venv at {venv}"
    marker = setup_marker(environ)
    try:
        if marker.is_symlink():
            return f"{marker.name} is a symlink"
        rec = json.loads(marker.read_text())
    except FileNotFoundError:
        return "no completion marker (session_setup.sh did not finish)"
    except (OSError, ValueError, UnicodeDecodeError) as e:
        return f"completion marker unreadable ({type(e).__name__})"
    if not isinstance(rec, dict) or not isinstance(rec.get("inputs"), dict):
        return "completion marker malformed"
    if rec.get("venv") != str(venv):
        return f"completion marker is for another venv ({rec.get('venv')})"
    records = {"install_record": venv / node_check.SITE_REL / install.RECORD_NAME,
               "venv_record": venv / node_check.VENV_RECORD}
    for key, path in records.items():
        try:
            now = _sha256(path)
        except OSError:
            return f"no {path.name}"
        if rec.get(key) != now:
            return f"{path.name} changed since setup"
    if set(rec["inputs"]) != set(SETUP_INPUTS):
        return "completion marker names other setup inputs"
    changed = []
    for name in SETUP_INPUTS:
        try:
            if rec["inputs"][name] != _sha256(here / name):
                changed.append(name)
        except OSError:
            changed.append(name)
    if changed:
        return f"built for another lock ({', '.join(changed)} changed)"
    try:
        r = subprocess.run([str(py), "-I", "-B", "-c", "import sys"], env={"PATH": os.defpath}, cwd="/",
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=VENV_PROBE_S)
    except subprocess.TimeoutExpired:
        return f"python hung past {VENV_PROBE_S} s"
    except OSError as e:
        return f"python did not start ({e.strerror or type(e).__name__})"
    if r.returncode:
        return f"python exited {r.returncode}"
    return None


# Whether the last setup_venv reused the venv rather than running session_setup.sh (setup_and_hub_check reads it).
_VENV = {"reused": False}


def setup_venv(environ: dict) -> int | None:
    """session_setup.sh unless the session venv is reusable (venv_reuse_problem): the venv, install.py's hash-locked
    lib (the hub stack in front of the image), then node_check.py's lock, hub smoke and Requires-Dist checks, then its
    completion marker. Its exit code, or None; a reuse sets _VENV["reused"]. hub_check runs after either way."""
    _VENV["reused"] = False
    if (why := venv_reuse_problem(environ)) is None:
        say("launch: session venv reused: complete for this bundle's lock")
        _VENV["reused"] = True
        return None
    say(f"launch: session venv not reusable: {why}; rebuilding", err=True)
    if (rc := inherited_env()) is not None:
        return rc
    _RUN["phase"] = "session_setup"
    rc = relay(["/bin/bash", str(HERE / "session_setup.sh")], env=environ)
    if rc:
        say(f"launch: session_setup.sh exited {rc}", err=True)
        return rc
    return None


REUSE_REBUILD = ("launch: session venv reused but its hub check refused; completion marker dropped, session_setup.sh "
                 "runs once more")


def setup_and_hub_check(environ: dict) -> int | None:
    """setup_venv, then hub_check, before any key entry. A reused venv whose hub check refuses (its lib changed after
    the marker was written: a locked package removed) loses its marker and is rebuilt once, then checked again; a
    second refusal is hub_check's exit and tag. A venv built on this start is never rebuilt: one rebuild per start."""
    _VENV["reused"] = False
    if (rc := setup_venv(environ)) is not None:
        return rc
    reused = _VENV["reused"]
    if (rc := hub_check(environ)) is None or not reused:
        return rc
    say(REUSE_REBUILD, err=True)
    setup_marker(environ).unlink(missing_ok=True)
    if (rc := setup_venv(environ)) is not None:
        return rc
    return hub_check(environ)


def session_lib(environ: dict) -> Path:
    """The session venv's site-packages, PYLIB (env.sh), where install.py puts the lock."""
    import node_check

    return venv_python(environ).parent.parent / node_check.SITE_REL


def hub_check(environ: dict) -> int | None:
    """node_check.py --hub-check under the session venv's interpreter: exit 5 with node_check's tag and its FAIL lines
    in the log block when the lib is not the lock's or the hub smoke or the Requires-Dist guard refuses. A failed
    install leaves the venv's python behind, so this runs whether or not session_setup.sh just ran. None to go on."""
    _RUN["phase"] = "session_setup"
    rc = relay([str(venv_python(environ)), "-I", "-B", str(HERE / "node_check.py"), "--hub-check", "--target",
                str(session_lib(environ))], env=environ)
    if rc:
        say(f"launch: node_check.py --hub-check exited {rc}", err=True)
        return rc
    return None


def wipe_job(job: str) -> None:
    import crypto
    import runlock

    try:
        d = crypto.shm_root() / f"clara-{crypto.job_name(job)}"
        if (run := runlock.live(d)) is not None:
            # A process of the run still holds its lock: its key stays until it ends or stop-job ends it.
            say(f"launch: job dir kept: process group {run.group} still holds the run lock; "
                f"{runlock.STOP_CMD.format(job=crypto.job_name(job))}", err=True)
            return
        crypto.wipe_tree(d)
    except crypto.CryptoError:
        pass


def live_job(environ: dict) -> int | None:
    """Before any key prompt, paste or decrypt, on every staged start: a live run of this job (run.sh's run lock, held
    by an orphan a kernel SIGKILL left) refuses with one line naming its process group and the one way to stop it
    (runlock.STOP_CMD), exit 8. Never stops it: that is the operator's explicit step. None: no live run."""
    import crypto
    import runlock

    try:
        job = crypto.job_name(environ.get("BELLA_JOB") or None)
        run = runlock.live(crypto.shm_root() / f"clara-{job}")
    except crypto.CryptoError:
        return None  # no usable shm root or job name: run.sh refuses either with its own tag
    if run is None:
        return None
    say(runlock.refusal("launch", job, run), err=True)
    return refuse("job-live", KEY_EXIT)


if __name__ == "__main__":
    sys.exit(main())
