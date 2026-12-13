"""R1: keep the notebook cell talking so the 45-min idle cull never fires on a live job.

The cull counts silent cells, nohup and tmux as idle even while the GPU is busy. A Heartbeat
thread prints one progress line every INTERVAL s (never more than MAX_GAP apart) from enter to
exit, whatever the main thread is doing: a step, a checkpoint, encryption, an upload, a pip
install. Lines carry only the phase (a fixed vocabulary), step, loss, tok/s, a numeric SLURM_JOB_ID
and elapsed time: no path, sample text or token material.

PROGRESS_RE is the vocabulary of a launcher cell's saved stream output (preflight.py): these
heartbeat lines, launch.py's "launch: alive t=Ns", its sealed-paste, refusal, opened, bundle, exit and session lines
(an age recipient is public), lora's "lora: step N/M loss L tok/s T s_step S", the hub uploaders' storage-full line
(lora.py, eval_job.py: a full repo is said once, so the cell shows it while the job runs) and the launch receipt's one
public line. Fixed words, numbers and hex only; the exit line's reason is EXIT_REASONS text or a jobs/README.md exit
row.
The one exception is the exit line's log block (LOG_LINE_RE), admitted only by cell_problem, right after an exit line.
The only other output it may hold is launch.py's panel display: PANEL_JS with its PANEL_SLOT filled by a kernel id,
and PANEL_TEXT as its text/plain.
ASCII only: in a str pattern the digit and word classes also take every script's digits and letters,
which would let a job= field carry arbitrary text into the remote store push.

    with Heartbeat("lora") as hb:
        hb.update(step=10, loss=1.23, tok_s=4100.0)

    python bella/heartbeat.py --name gate -- CMD ...    # run CMD under a heartbeat
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

# Before any bella import: no bytecode next to the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from redact import redact  # noqa: E402

INTERVAL = 60.0
MAX_GAP = 120.0
PHASES = {"start", "setup", "load", "train", "eval", "checkpoint", "encrypt", "upload", "download",
          "install", "bench", "report", "test", "done"}
# Why launch.py refused a sealed paste: sealed.REASONS, keys/blob.ENVELOPE_REASONS and launch.NO_LIVE_KEY, as fixed
# text (tests/test_sealed.py checks they agree). Never any part of the paste.
SEALED_REASONS = ("not age armor", "not an age v1 header", "not sealed to this kernel's key", "header MAC mismatch",
                  "payload does not authenticate", "the envelope is malformed", "sealed to another key id",
                  "sealed for another job", "the blob inside is malformed",
                  "no live key in this kernel (restarted, or already used)")
# launch.py's exit line on any exit but 0, 75 or none: `launch: exit N at PHASE: REASON`. PHASE says which step
# exited; REASON is EXIT_REASONS[tag] for the last refusal tag (`(refuse:TAG)`) the step printed, when the tag's code
# is N, else UNTAGGED and the jobs/README.md exit-table row for N. Never text from a child.
EXIT_PHASES = ("bundle", "preflight", "sealed", "secrets", "access", "assistant", "check-job", "env",
               "session_setup", "run.sh")
TAG_RE = re.compile(r"\(refuse:([a-z0-9]+(?:-[a-z0-9]+)*)\)", re.ASCII)
EXIT_REASONS: dict[str, tuple[int, str]] = {
    # launch.py
    "bundle-record": (3, "no sha256 record of the uploaded tarball; upload a fresh bundle in a new session"),
    "bundle-mismatch": (3, "the unpacked bundle differs from its BUNDLE.json; upload a fresh bundle in a new session"),
    "bundle-gate": (3, "gate.py verify-bundle did not run"),
    "bundle-recipient": (8, "keys/recipient.txt is a placeholder or malformed"),
    "kernel-debug": (5, "the kernel logs at DEBUG (TESTBED.md step 0)"),
    "kernel-no-id": (5, "no kernel id in the connection file (TESTBED.md step 0)"),
    "launch-usage": (2, "launch.py usage error"),
    "terminal": (5, "--terminal refused (a JupyterLab Terminal and a jobs/ config of this bundle only)"),
    "no-job": (5, "--secrets without BELLA_JOB"),
    "sealed-unavailable": (5, "the image's cryptography 50.x does not load"),
    "sealed-refused": (5, "the sealed paste was refused (the line above names the check)"),
    "blob-refused": (5, "the secrets blob was refused"),
    "node-lock": (8, "another launch holds the node lock"),
    "job-live": (8, "a live run of this job holds its run lock (an orphan after a kernel kill); stop it with "
                    "crypto.py stop-job"),
    "run-lock": (8, "the job's run lock could not be made or taken"),
    "reader-gone": (143, "the kernel died under the run (reader gone): it checkpointed, sealed, wiped its key and "
                         "stopped"),
    "job-stop": (8, "stop-job: the live run's process group did not go away"),
    "job-ckpt": (1, "stop-job: the run is gone; its newest checkpoint does not decrypt or could not be checked"),
    "key-not-placed": (8, "the job key could not be placed in tmpfs"),
    "assistant": (4, "an assistant is detected, or a real run lacks --assistant-disabled-confirmed"),
    "check-job": (7, "a stage lacks its LONG_JOB or HEARTBEAT declaration"),
    "env-inherited": (3, "BASH_ENV, ENV, LD_PRELOAD or another inherited variable is set"),
    "keep-list": (1, "run.sh has no well-formed keep list"),
    "crash": (1, "launch.py raised an exception"),
    "venv-layout": (5, "image.toml's session_venv is not the image's venv (missing, other base, or its site dir refused)"),
    "subreaper": (5, "launch.py could not become the child subreaper (prctl), so it could not reap the run's orphans"),
    "kernel-python": (5, "the notebook kernel's interpreter is not image.toml's session_venv (TESTBED.md step 0)"),
    "session-short": (5, "less session time left than one chunk, the contract suite and the Stop steps need"),
    # a100_check.py, run by launch.py before key entry
    "preflight-config": (5, "preflight: the job config gives no model, checkpoint repo or memory numbers"),
    "preflight-timeout": (5, "preflight: the whole check overran its 120 s budget"),
    "image-probe": (5, "preflight: the image venv's interpreter did not report its package versions"),
    "image-drift": (5, "preflight: an image package is not at the version image.toml pins (the image drifted)"),
    "ckpt-public": (5, "preflight: the checkpoint repo is readable without a token (public)"),
    "ckpt-unreachable": (5, "preflight: the checkpoint repo's anonymous read did not answer 401, 404 or 200"),
    "pypi-unreachable": (5, "preflight: pypi.org or files.pythonhosted.org is not reachable"),
    "disk-space": (5, "preflight: not enough free disk for the model, the venv and two checkpoints"),
    "reader-probe": (5, "preflight: run.sh's output filter did not see its reader go (a dead kernel would leave the "
                        "run holding the GPU)"),
    "a100-driver": (5, "preflight: the NVIDIA driver is older than torch's CUDA major"),
    "a100-cuda": (5, "preflight: torch.cuda.is_available() is False (no GPU, or none visible)"),
    "a100-device": (5, "preflight: the GPU has compute capability below 8.0 or no bf16"),
    "a100-memory": (5, "preflight: not enough free GPU memory for the job's estimate plus headroom"),
    "a100-step": (5, "preflight: the synthetic bf16 step failed on the GPU"),
    "job-python-missing": (5, "the image venv has no bin/python (or pyvenv.cfg names no home)"),
    "job-python-link": (5, "the image venv's bin/python resolves to another binary than its verified base"),
    "job-python-place": (5, "the image venv's bin/python is not root-owned, is writable, or sits under HOME or the "
                            "bundle"),
    # session_setup.sh
    "tmp-unreadable": (2, "cannot create or read the free space of pip's temp dir beside the session venv"),
    "tmp-space": (2, "not enough free space for pip's temp files beside the session venv (node /tmp is capped at 4 GB)"),
    "env-paths": (1, "env.sh refused a cache path (synced, or not creatable)"),
    "venv-create": (5, "python -m venv failed for the session venv"),
    "venv-place": (5, "the session venv's dir (BELLA_VENV_ROOT/clara-<uid>) is not a 0700 dir of this user's"),
    "venv-site": (5, "the session venv's site-packages is not PYLIB (Python 3.11 only)"),
    "setup-no-python": (5, "session_setup.sh found no image interpreter"),
    "seal-venv": (5, "gate.py seal-venv refused the new session venv"),
    "install": (5, "install.py failed (wheels, hashes or its time budget)"),
    # run.sh
    "usage": (2, "run.sh usage error"),
    "not-clean-exec": (3, "a real run did not start through the clean re-exec"),
    "env-function": (3, "a shell function defined outside run.sh and env.sh"),
    "gpu-env": (3, "a device list or LD_LIBRARY_PATH entry was refused"),
    "image-toml": (5, "image.toml pins no Python version"),
    "image-relative": (5, "image interpreter: not an absolute path"),
    "image-missing": (5, "image interpreter: missing"),
    "image-none": (5, "image interpreter: no image.toml candidate exists"),
    "image-owner": (5, "image interpreter: a path node is not root-owned and fails the non-root owner rule (the run "
                       "user's, writable, or a second owner)"),
    "image-owner-pin": (5, "image interpreter: a path node's non-root owner is not image.toml's owner_uid"),
    "image-sha256": (5, "image interpreter: non-root-owned and its sha256 is not in image.toml's accepted_sha256"),
    "image-overflowuid": (5, "image interpreter: a path node is owned by the unmapped overflowuid"),
    "image-writable": (5, "image interpreter: a path node is writable by this user, its group or others"),
    "image-under-home": (5, "image interpreter: under HOME or a temp dir, not the image"),
    "image-not-elf": (5, "image interpreter: not an ELF binary"),
    "image-version": (5, "image interpreter: not the Python series image.toml pins"),
    "image-symlinks": (5, "image interpreter: a symlink loop, a dangling or unreadable link"),
    "image-other": (5, "image interpreter: refused (the log names the check)"),
    "recipient-file": (8, "BELLA_RECIPIENT_FILE is set on a real run"),
    "venv-missing": (5, "no session venv (session_setup.sh did not build it)"),
    "venv-not-elf": (5, "the session venv interpreter is not an ELF binary"),
    "venv-version": (5, "the session venv interpreter is not Python 3.11"),
    "venv-integrity": (5, "gate.py verify-site refused the session venv"),
    "keys": (8, "crypto.py check refused the keys"),
    "resume-image": (9, "a resume on another image interpreter than the run record names"),
    "resume-image-owner": (9, "a resume on another non-root image owner or interpreter sha256 than the run record "
                              "names"),
    "resume-no-record": (10, "earlier encrypted state but no run record naming the image interpreter"),
    "receipt": (11, "the launch receipt could not be opened"),
    "receipt-seal": (11, "the launch receipt could not be sealed"),
    "token-fd": (8, "the token pipe run.sh was handed is not an open pipe"),
    "contract-suite": (3, "the contract suite (gate.py run) failed"),
    "preflight": (6, "preflight --live refused the synced home before the run"),
    "preflight-after": (6, "preflight fails after the run; do not push"),
    "dry-drill": (1, "the dry-run drill did not stop lora at step 6"),
    # stages and the scripts run.sh runs around them
    "lora-keys": (8, "lora: the job keys did not load"),
    "lora-config": (2, "lora: the job config was refused"),
    "lora-fingerprint": (2, "lora: the run record or a checkpoint is from another config; move the output dir aside"),
    "lora-token": (5, "lora: the HF token is malformed"),
    "lora-bound-key": (8, "lora: the job key is not the recipient this bundle binds to the job"),
    "lora-crash": (1, "lora: crashed; the traceback is in crash.txt.age, encrypted"),
    "lora-upload": (14, "lora: the final checkpoint did not reach the checkpoint repo; its local copy stands"),
    "memory": (2, "lora: the memory estimate exceeds the GPU or host memory less 2 GiB"),
    "eval-config": (2, "eval: the job config, an item file, the snapshot or the evalpack was refused"),
    "eval-private": (5, "eval: an item file holds a private item; only open held-out splits run on the testbed"),
    "eval-fingerprint": (2, "eval: the run record or a progress file is from another config or code; move the output "
                            "dir aside"),
    "eval-adapter": (8, "eval: the adapter checkpoint is not the pinned one or does not open with this job's key"),
    "eval-crash": (1, "eval: crashed; the traceback is in crash.txt.age, encrypted"),
    "fidelity-probe": (13, "fidelity: the determinism probe found CPU and CUDA logits that differ; outputs sealed"),
    "report-keys": (2, "report: the job keys did not load"),
    "stopped": (143, "stopped by a signal (SIGTERM, SIGINT or SIGHUP)"),
    "crypto-keys": (2, "crypto.py: a key did not load or the encrypted output was refused"),
    "no-token": (3, "a stage was started without the stage token run.sh issues after the gate"),
    "bundle-key-material": (3, "key material in the bundle; upload a fresh bundle in a new session"),
    "gate-job-dir": (3, "gate.py: the job's tmpfs dir is not usable"),
    "receipt-keys": (8, "the launch receipt: the job keys did not load"),
    "pack-seal": (2, "pack.py seal: no run dir, or the keys did not load"),
    "pack-identity": (1, "pack.py: the identity file holds not exactly one age identity (the operator host side)"),
    "pack-bundle": (1, "pack.py: the bundle tarball holds no BUNDLE.json (the operator host side)"),
    "pack-unpack": (1, "pack.py unpack found problems (the operator host side)"),
    # node_check.py
    "node-python": (5, "node_check: the interpreter is not Python 3.11"),
    "node-torch": (5, "node_check: torch is not the pinned series"),
    "node-venv": (5, "node_check: the session venv or lib is not as session_setup.sh built it"),
    "node-packages": (5, "node_check: a locked package is missing, at another version or not its wheel"),
    "node-image": (5, "node_check: an image package differs from image.toml"),
    "node-imports": (5, "node_check: the import smoke found a failing or unpinned import"),
    "hub-check": (5, "node_check --hub-check: the session lib, hub smoke or Requires-Dist guard refused before key entry"),
    # jobs/precheck.py, through lora
    "config-invalid": (2, "precheck: the job config is refused"),
    "token-malformed": (5, "precheck: the HF token is malformed"),
    "token-missing": (5, "precheck: the HF token variable is not set"),
    "gated-401": (5, "precheck: gated model refused (401): accept the licence, or the token lacks gated read"),
    "gated-403": (5, "precheck: gated model refused (403): accept the licence, or the token lacks gated read"),
    "gated-404": (5, "preflight or precheck: the pinned model revision was not found (404)"),
    "hub-unreachable": (12, "preflight, access or precheck: the hub is not reachable (5xx, timeout, connection or "
                            "DNS failure); nothing was refused, retry later"),
    "hub-env": (5, "precheck: an offline-mode or hub-endpoint variable is set; the hub check is never skipped"),
    "access-redirect": (5, "access or precheck: the hub redirected config.json at the pinned sha (a renamed or moved "
                           "repo)"),
    "revision-mismatch": (5, "preflight or precheck: the hub resolved the pinned revision to another sha"),
    "revision-unpinned": (5, "preflight: the job's model revision is not a full commit sha in the bundle's jobs/"),
    "config-unreadable": (5, "precheck: config.json at the pinned revision is not readable"),
    "token-scope": (5, "precheck: the token can write more than the checkpoint repo"),
}
UNTAGGED = "reason not tagged; see the launch log"
# a100_check.py's checks (a100_check.CHECKS, `config` for the job config it reads first, and launch.py's subreaper
# and kernel-python before both) and the characters its reasons are made of: fixed words, numbers, package names and
# versions, and kernel-python's paths (tests/test_a100_check.py checks they agree).
PREFLIGHT_REAPER = "reaper"  # informative only: launch.reaper_probe() before subreaper_check; never ok/refuse
PREFLIGHT_CHECKS = ("subreaper", "kernel-python", "config", "image", "hub", "ckpt-repo", "pypi", "disk", "reader",
                    "driver", "gpu", "gpu-memory", "gpu-step")
PREFLIGHT_SEQUENCE = (PREFLIGHT_REAPER, *PREFLIGHT_CHECKS)  # order in launch._main before the sealed open
PREFLIGHT_REASON = r"[A-Za-z0-9 .,:='+*~<>%()/@_?-]{1,240}"
# launch.py's kernel-python lines (a100_check.KERNEL_PYTHON_WHY, KERNEL_SEEN, clean_path): its reason, then the
# kernel's sys.executable and sys.prefix and image.toml's session_venv, each path characters only.
KERNEL_PYTHON_WHY = ("image.toml names no absolute session_venv", "sys.prefix is not session_venv",
                     "sys.executable is not in session_venv/bin",
                     "sys.executable resolves to another interpreter than session_venv/bin/python")
_KPY_PATH = r"[A-Za-z0-9._/+@=~?-]{1,240}"
# Where gate.py run records the contract suite's wall time for launch.py's rerun margin: in the shm root next to the
# job dir (which every exit wipes), so it lasts as long as the session's container and no longer.
SUITE_RECORD = "bella-suite-{job}.seconds"
# The block after an exit line (launch.py, E1): the last LOG_TAIL lines the step wrote to stderr, each redacted,
# secret-scanned (a hit is LOG_WITHHELD), printable ASCII and at most LOG_MAX chars. Free text, so admitted only there
# (cell_problem), never as a progress line of its own.
LOG_PREFIX = "launch: log: "
LOG_TAIL = 20
LOG_MAX = 300
LOG_WITHHELD = "[line withheld: secret pattern]"
# In the block, each run of withheld lines stands as one marker with its count, so the exit line's reason and the lines around the run stay.
LOG_WITHHELD_RUN = "[{n} {lines} withheld: secret pattern]"


def withheld_run(n: int) -> str:
    return LOG_WITHHELD_RUN.format(n=n, lines="line" if n == 1 else "lines")
LOG_LINE_RE = re.compile(r"launch: log: [\x20-\x7e]{0,%d}" % (LOG_MAX - len("launch: log: ")), re.ASCII)


def exit_rows(readme: Path | None = None) -> dict[int, str]:
    """{code: row} of jobs/README.md's exit-code table, each row as written there (launch_receipt.exit_row's parse)."""
    readme = Path(__file__).resolve().parent / "jobs" / "README.md" if readme is None else readme
    rows: dict[int, str] = {}
    try:
        text = readme.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return rows
    for line in text.splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|", line)
        if m and line.isascii():
            rows.setdefault(int(m.group(1)), line.strip())
    return rows


EXIT_ROWS = exit_rows()


def untagged_reason(code: int) -> str:
    return f"{UNTAGGED}; exit row: {EXIT_ROWS.get(code, 'none')}"


_LOSS = r"(?:-?\d+\.\d{4}|nan|-?inf)"
_RATE = r"(?:\d+|nan|inf)"
PROGRESS_RE = re.compile(
    rf"hb [\w.-]+ job=[\w.-]+ t=\d+s(?: phase=(?:{'|'.join(sorted(PHASES))}))?(?: step=\d+)?(?: loss={_LOSS})?"
    rf"(?: tok_s={_RATE})?"
    r"|launch: alive t=\d+s"
    rf"|lora: step \d+/\d+ loss {_LOSS} tok/s {_RATE}(?: s_step \d+\.\d{{2}})?"
    r"|hub: upload of [A-Za-z0-9._-]{1,80}\.age refused: repo storage full; checkpoints stay local-only until space is"
    r" freed"
    r"|bella: receipt sha256 [0-9a-f]{64} key [0-9a-f]{16} exit (?:-?\d+|none) (?:sealed|open|unsealed-killed)"
    r"|launch: (?:kernel log at DEBUG|no kernel id); nothing ran; stop the server \(TESTBED.md step 0\)"
    r"|launch: seal the blob to age1[02-9ac-hj-np-z]{58} \(key id [0-9a-f]{16}\); paste it into BELLA_SEALED and run"
    r" this cell again"
    rf"|launch: sealed blob refused: (?:{'|'.join(re.escape(r) for r in SEALED_REASONS)}); nothing ran"
    r"|launch: sealed path unavailable \(the image's cryptography 50\.x does not load\); nothing ran; stop the server"
    r"|launch: bundle sha256 [0-9a-f]{64} verified"
    r"|launch: sealed blob opened for [A-Za-z0-9._-]+ \(key id [0-9a-f]{16}\)"
    rf"|launch: exit -?\d+ at (?:{'|'.join(re.escape(p) for p in EXIT_PHASES)}): "
    rf"(?:{'|'.join(re.escape(t) for _, t in EXIT_REASONS.values())}"
    rf"|{re.escape(UNTAGGED)}; exit row: (?:none|{'|'.join(re.escape(r) for r in EXIT_ROWS.values()) or 'none'}))"
    r"|launch: exit -?\d+; session time left (?:~\d+h\d{2}m|unknown) of \d{1,3}(?:\.\d{1,4})?h"
    r" \((?:operator|heuristic|unknown)\); bundle sha256 (?:[0-9a-f]{64}|none); (?:rerun|stop)"
    rf"|launch: preflight (?:{'|'.join(map(re.escape, PREFLIGHT_CHECKS))}) ok \(\d+\.\ds\)"
    rf"|launch: preflight (?:{'|'.join(map(re.escape, PREFLIGHT_CHECKS))}): {PREFLIGHT_REASON}; nothing ran; stop the"
    rf" server \(refuse:(?:{'|'.join(map(re.escape, EXIT_REASONS))})\)"
    r"|launch: preflight image note: absent, (?:imported only when installed|cuda_only, first use):"
    r" [a-z0-9?][a-z0-9._-]{0,63}(?:, [a-z0-9?][a-z0-9._-]{0,63}){0,63}"
    rf"|launch: preflight kernel-python(?:: | note: dry run, (?:{'|'.join(map(re.escape, KERNEL_PYTHON_WHY))}): )"
    rf"(?:(?:{'|'.join(map(re.escape, KERNEL_PYTHON_WHY))}): )?kernel python {_KPY_PATH} prefix {_KPY_PATH},"
    rf" image\.toml session_venv {_KPY_PATH}(?:; nothing ran; stop the server \(refuse:kernel-python\))?"
    r"|launch: preflight GPU checks skipped \(dry run(?:, no GPU on this host)?\): network, disk and image checks only"
    r"|launch: preflight reaper: (?:orphans go to pid \d+ \([A-Za-z0-9._?-]{1,15}\), reaped (?:yes|no) in \d+ ms"
    r"|orphans already come to this process|could not tell \([A-Za-z]{1,40}\)); the subreaper takes them from here"
    r"|launch: preflight passed in \d+\.\ds"
    r"|launch: session time left (?:~\d+h\d{2}m|unknown) of \d{1,3}(?:\.\d{1,4})?h \((?:operator|heuristic|unknown)\);"
    r" need ~\d+m for one chunk"
    r"|launch: session too short for one chunk; nothing ran; stop the server \(refuse:session-short\)", re.ASCII)


def cell_problem(lines: list[str]) -> str | None:
    """Why these cell output lines are not what launch.py writes, or None: progress lines (PROGRESS_RE), and log lines
    (LOG_LINE_RE) only as the block of at most LOG_TAIL right after a `launch: exit N at` line."""
    block = None
    for ln in lines:
        if LOG_LINE_RE.fullmatch(ln):
            if block is None or block >= LOG_TAIL:
                return "a launch log line outside the block after an exit line"
            block += 1
            continue
        if not PROGRESS_RE.fullmatch(ln):
            return f"output line is not a progress line ({len(ln)} chars)"
        block = 0 if ln.startswith("launch: exit ") and " at " in ln.split(";", 1)[0] else None
    return None


# launch.py's one display: the panel's source, bundle-relative, the placeholder its kernel id replaces, and the fixed
# text/plain that stands for it in a saved notebook.
PANEL_JS = "launch_panel.js"
PANEL_SLOT = "__BELLA_KERNEL_ID__"
PANEL_TEXT = "bella: launch panel"


def job_id() -> str:
    # No Slurm on the node; the field is kept so runs elsewhere line up. Slurm ids are digits;
    # anything else would carry free text into the cell output, so it prints as none.
    v = os.environ.get("SLURM_JOB_ID", "")
    return v if re.fullmatch(r"[0-9]{1,20}", v, re.ASCII) else "none"


class Heartbeat:
    def __init__(self, name: str, interval: float = INTERVAL, stream=None) -> None:
        if not 0 < interval <= MAX_GAP:
            raise ValueError(f"heartbeat interval {interval} s outside (0, {MAX_GAP}]")
        self.name, self.interval = name, interval
        self.stream = stream or sys.stdout
        self.t0 = time.monotonic()
        self.fields: dict[str, object] = {"phase": "start"}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def update(self, phase: str | None = None, step: int | None = None, loss: float | None = None,
               tok_s: float | None = None) -> None:
        if phase is not None and phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}")
        with self._lock:
            for k, v in (("phase", phase), ("step", step), ("loss", loss), ("tok_s", tok_s)):
                if v is not None:
                    self.fields[k] = v

    def line(self) -> str:
        with self._lock:
            f = dict(self.fields)
        parts = [f"hb {self.name}", f"job={job_id()}", f"t={time.monotonic() - self.t0:.0f}s", f"phase={f['phase']}"]
        if "step" in f:
            parts.append(f"step={int(f['step'])}")
        if "loss" in f:
            parts.append(f"loss={float(f['loss']):.4f}")
        if "tok_s" in f:
            parts.append(f"tok_s={float(f['tok_s']):.0f}")
        return " ".join(parts)

    def beat(self) -> None:
        print(redact(self.line()), file=self.stream, flush=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.beat()

    def __enter__(self) -> "Heartbeat":
        self.beat()
        self._thread = threading.Thread(target=self._run, name=f"heartbeat-{self.name}", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.update(phase="done")
        self.beat()


def run_with_heartbeat(name: str, cmd: list[str], interval: float = INTERVAL, phase: str = "start",
                       env: dict | None = None) -> int:
    """Run cmd, relaying its output line by line through redact(), under a heartbeat."""
    with Heartbeat(name, interval) as hb:
        hb.update(phase=phase)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        assert proc.stdout is not None
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, lambda signum, frame: proc.send_signal(signum))
        for ln in proc.stdout:
            print(redact(ln.rstrip("\n")), flush=True)
        return proc.wait()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--interval", type=float, default=INTERVAL)
    ap.add_argument("--phase", default="start", choices=sorted(PHASES))
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        ap.error("no command")
    return run_with_heartbeat(args.name, cmd, args.interval, args.phase)


if __name__ == "__main__":
    sys.exit(main())
