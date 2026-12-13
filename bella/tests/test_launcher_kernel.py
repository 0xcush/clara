"""The committed launcher cell, verbatim, under a real ipykernel driven by nbclient with allow_stdin false and no
ipywidgets, as the A100 image's JupyterLab runs it (launch attempts 1 and 2, 2026-11-01 and 2026-11-02), in a fake
synced home with a bundle cut by manifest.py. The kernel's connection file is kernel-<id>.json, as the Jupyter server
names it.

No browser runs the panel's JavaScript here (tests/test_launch_panel.py runs it under node). A second kernel client
on the same connection file plays the panel: it sends the comm_open and comm_msg launch_panel.js sends (contents from
bella_testlib, which test_launch_panel.py checks against the JS's own frames) and reads the kernel's replies on iopub,
as the panel's websocket does. Run 1 unpacks the tarball and shows the panel; the client connects, is refused a
malformed blob and submits a canary blob; run 2 launches a dry run (--dry-run --dry-steps 4 is added by an import hook
a setup execute installs in the kernel: no notebook cell). The drill is the job's own, shortened as in
test_launcher_terminal.py: the same stages, killed and resumed at step 2 of 4 (test_lora_resume.py pins that the stage
lines match the default's), so the file fits the harness's budget under load. A thread saves the notebook as Jupyter
does while run 2 runs, so run.sh's own preflight --live checks see autosaved outputs, and preflight.py --live runs on
the sync root at the end. The canary must be absent from the saved notebook, every iopub message, every file under the
sync root, IPython's history db and the kernel's stderr and log. The job is the cell's own (lora-gemma-2-2b-dolly); its
keys/jobs record in the cut holds the canary job recipient, so the throwaway key passes the bound-recipient checks. The
session venv is a link to this interpreter whose setup finished for the cut (session_setup.sh's completion marker),
so session_setup.sh does not run."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import nbformat
import pytest
from jupyter_client import BlockingKernelClient
from nbclient import NotebookClient

from test_launcher import (PREFLIGHT_REAPER, SUBREAPER_OK, assert_lines_in_order, assert_subreaper_before_seal,
                           complete_setup, reaper_as_prefix)

import bella_testlib as lib
import heartbeat
import launch
import manifest
import preflight
from keys import blob
from test_launch_panel import kernel_line, step0_cell

sys.path.insert(0, str(lib.BELLA / "keys"))
import make_blob  # noqa: E402

JOB = "lora-gemma-2-2b-dolly"

# The job's drill over 4 steps, killed and checkpointed after step 2 (run.sh --dry-steps; lora.py).
RESUMED_AT = 2

# Kernel-side setup, run as an execute request that is not a notebook cell: --dry-run --dry-steps 4 for every
# launch.main, recorders on the kernel's input and getpass (ipykernel binds builtins.input and getpass.getpass to these
# on every execute request), and what the panel rests on: no ipywidgets, a kernel log above DEBUG.
SETUP = r'''
import importlib.abc, importlib.machinery, json, logging, sys
_bella_test = {"input": 0, "getpass": 0, "executable": sys.executable}
try:
    import ipywidgets
    _bella_test["ipywidgets"] = "importable"
except ImportError:
    _bella_test["ipywidgets"] = "ImportError"
_k = get_ipython().kernel
_bella_test["log_handler_levels"] = [h.level for h in _k.log.handlers]
_bella_test["log_propagates"] = _k.log.propagate
_bella_test["session_debug"] = bool(_k.session.debug)
_real_raw_input, _real_getpass = _k.raw_input, _k.getpass
def _rec_input(*a, **k):
    _bella_test["input"] += 1
    return _real_raw_input(*a, **k)
def _rec_getpass(*a, **k):
    _bella_test["getpass"] += 1
    return _real_getpass(*a, **k)
_k.raw_input, _k.getpass = _rec_input, _rec_getpass

class _DryLaunch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "launch":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        run = spec.loader.exec_module
        def exec_module(module):
            run(module)
            main = module.main
            module.main = lambda argv, **kw: main([*argv, "--dry-run", "--dry-steps", "4"], **kw)
        spec.loader.exec_module = exec_module
        return spec
sys.meta_path.insert(0, _DryLaunch())
print(json.dumps(_bella_test))
'''

REPORT = ("import json, launch; print(json.dumps({**_bella_test, 'held': sorted(launch._HELD), "
          "'sealed_key': launch._SEALED['key'] is not None, 'slot': 'BELLA_SEALED' in get_ipython().user_ns}))")
# The kernel's sealed identity, written by the kernel to a file outside every scanned root so the test can look for it:
# no output, so it is in no iopub message (the code itself names only the path).
IDENTITY_OUT = r'''
import launch as _l
from cryptography.hazmat.primitives.serialization import Encoding as _E, NoEncryption as _N, PrivateFormat as _P
from keys import blob as _b
with open({path!r}, "w") as _f:
    _f.write(_b.encode_identity(_l._SEALED["key"]._key.private_bytes(_E.Raw, _P.Raw, _N())))
del _l, _E, _N, _P, _b, _f
'''
SEAL_RE = re.compile(r"launch: seal the blob to (age1[02-9ac-hj-np-z]{58}) \(key id ([0-9a-f]{16})\); paste it into "
                     r"BELLA_SEALED and run this cell again")


class Recorder(NotebookClient):
    """Keeps every iopub message the kernel sends for an execute request."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.iopub: list[dict] = []

    def process_message(self, msg, cell, cell_index):
        self.iopub.append(copy.deepcopy(msg))
        return super().process_message(msg, cell, cell_index)


class PanelClient:
    """A second client on the kernel's connection file, standing in for launch_panel.js: shell messages out, every
    iopub message in (a thread drains them all, as the panel's websocket receives the kernel's broadcast)."""

    def __init__(self, connection_file: str) -> None:
        self.kc = BlockingKernelClient(connection_file=connection_file)
        self.kc.load_connection_file()
        self.kc.start_channels()
        self.kc.wait_for_ready(timeout=lib.T(60))
        self.iopub: list[dict] = []
        self.comm_id = uuid.uuid4().hex
        self.stop = threading.Event()
        self.t = threading.Thread(target=self.drain, daemon=True)
        self.t.start()

    def drain(self) -> None:
        while not self.stop.is_set():
            try:
                self.iopub.append(self.kc.get_iopub_msg(timeout=0.2))
            except Exception:  # noqa: BLE001 - queue.Empty
                continue

    def send(self, msg_type: str, content: dict) -> None:
        self.kc.shell_channel.send(self.kc.session.msg(msg_type, content))

    def data(self, comm_id: str | None = None) -> list[dict]:
        cid = comm_id or self.comm_id
        return [m["content"]["data"] for m in list(self.iopub)
                if m["msg_type"] == "comm_msg" and m["content"]["comm_id"] == cid]

    def statuses(self) -> list[str]:
        return [d["status"] for d in self.data() if "status" in d]

    def log(self) -> list[str]:
        """Every log line the panel shows: the line messages of any comm (the log is broadcast)."""
        return [ln for m in list(self.iopub) if m["msg_type"] == "comm_msg"
                for ln in str(m["content"]["data"].get(launch.PANEL_MSG["line"], "")).split("\n")
                if launch.PANEL_MSG["line"] in m["content"]["data"]]

    def wait_status(self, n: int, timeout: float = 60) -> str:
        end = time.monotonic() + lib.T(timeout)
        while time.monotonic() < end:
            got = self.statuses()
            if len(got) >= n:
                return got[n - 1]
            time.sleep(0.05)
        raise AssertionError(f"no status {n} from the kernel; got {self.statuses()}")

    def close(self) -> None:
        self.stop.set()
        self.t.join()
        self.kc.stop_channels()


READER_PROBE = r'''
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, {bundle!r})
try:
    import a100_check
    a100_check.run_checks([a100_check.reader_check(sys.stdout.isatty(), a100_check.HERE)], print)
except Exception as e:
    print("probe raised", type(e).__name__)
print("tty", sys.stdout.isatty())
'''


def side(client: Recorder, code: str) -> str:
    """Run `code` in the kernel as its own execute request, outside the notebook: its stdout."""
    scratch = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(code)])
    real, client.nb = client.nb, scratch
    try:
        cell = client.execute_cell(scratch.cells[0], 0)
    finally:
        client.nb = real
    return "".join(o.get("text", "") for o in cell.outputs if o.get("output_type") == "stream")


def save(nb, path: Path) -> None:
    """As Jupyter's contents manager writes a notebook: nbformat.write, then a rename into place."""
    tmp = path.with_name(f".~{path.name}")
    nbformat.write(nb, str(tmp), version=nbformat.NO_CONVERT)
    os.replace(tmp, path)


class Autosave:
    """Saves the notebook every `every` s while a cell runs, as JupyterLab's autosave does (every 120 s, about 1 s
    under RTC), so run.sh's preflight --live checks before and after the run read what the cell has written so far."""

    def __init__(self, client: Recorder, path: Path, every: float = 0.5) -> None:
        self.client, self.path, self.every, self.saves = client, path, every, 0
        self.stop = threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        while not self.stop.wait(self.every):
            try:
                nb = copy.deepcopy(self.client.nb)  # the cell's outputs grow under us; a torn copy is retried
            except RuntimeError:
                continue
            save(nb, self.path)
            self.saves += 1

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop.set()
        self.t.join()


def cut_with_job_recipient(tmp_path: Path, recipient: str, out: Path, stubs: dict[str, str] | None = None) -> str:
    """manifest.py's cut of HEAD's bella/, committed again in a scratch repo with keys/jobs/JOB.recipient set to
    `recipient` and each of `stubs` (bundle-relative path: text) in place. Returns the tarball's sha256."""
    top = subprocess.run(["git", "-C", str(lib.BELLA), "rev-parse", "--show-toplevel"], capture_output=True,
                         text=True, check=True).stdout.strip()
    src = tmp_path / "src"
    src.mkdir()
    archive = subprocess.run(["git", "-C", top, "archive", "HEAD", "bella"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(src)], input=archive, check=True)
    (src / "bella" / "keys" / "jobs" / f"{JOB}.recipient").write_text(recipient + "\n")
    for rel, text in (stubs or {}).items():
        (src / "bella" / rel).write_text(text)
    git = ["git", "-C", str(src), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "kernel test cut"]):
        subprocess.run([*git, *args], check=True, env=env)
    manifest.write_bundle(src / "bella", out)
    return hashlib.sha256(out.read_bytes()).hexdigest()


def kernelspec(root: Path) -> Path:
    """A python3 kernelspec for this interpreter, first on JUPYTER_PATH: a user or system python3 spec on the box
    must not pick another interpreter."""
    d = root / "kernels" / "python3"
    d.mkdir(parents=True)
    (d / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f",
                                                        "{connection_file}"],
                                               "display_name": "Python 3", "language": "python"}))
    return root


def stream_lines(cell) -> list[str]:
    return [ln for o in cell.outputs if o.get("output_type") == "stream" for ln in "".join(o["text"]).splitlines()]


def displays(cell) -> list[dict]:
    return [o for o in cell.outputs if o.get("output_type") == "display_data"]


def leaks(secrets: list[str], texts: list[str], roots: list[Path]) -> list[str]:
    found = [f"text {i}" for i, t in enumerate(texts) for s in secrets if s in t]
    for root in roots:
        for dirpath, _, names in os.walk(root, followlinks=False):
            for n in names:
                p = Path(dirpath) / n
                if p.is_symlink():
                    continue
                data = p.read_bytes()
                found += [f"{p}" for s in secrets if s.encode() in data]
    return found


class Session:
    """A synced home with the launcher and a cut, a kernel environment, and a client whose kernel writes its
    connection file as kernel-<id>.json, its stderr to a file and its IPython history to a db on disk."""

    def __init__(self, tmp_path: Path, keys, monkeypatch, bundle: bool = True,
                 stubs: dict[str, str] | None = None) -> None:
        self.tmp = tmp_path
        self.home = tmp_path / "home"
        self.work = self.home / "proyectos" / "p"
        self.work.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(self.home)], check=True)
        (self.home / ".gitignore").write_text(".cache/\n")
        self.nb_path = self.work / "bella-launcher.ipynb"
        self.nb_path.write_bytes((lib.BELLA / "bella-launcher.ipynb").read_bytes())
        self.sha = None
        if bundle:
            self.sha = cut_with_job_recipient(tmp_path, str(keys.job.to_public()), self.work / "bella.tar.gz", stubs)
        self.venv_root = lib.venv_root(tmp_path)
        venv = lib.session_venv(self.venv_root) / "bin"
        venv.mkdir(parents=True)
        (venv / "python").symlink_to(sys.executable)
        if bundle:
            # Finished for this cut (its source tree is what run 1 unpacks): --setup reuses the venv.
            complete_setup({"HOME": str(self.home), "BELLA_VENV_ROOT": str(self.venv_root)}, tmp_path / "src" / "bella")
        monkeypatch.setenv("JUPYTER_PATH", str(kernelspec(tmp_path / "jupyter")))
        (tmp_path / "tmp").mkdir()
        self.runtime = tmp_path / "runtime"
        self.runtime.mkdir()
        self.ipython = tmp_path / "ipython"
        self.history = self.ipython / "profile_default" / "history.sqlite"
        self.history.parent.mkdir(parents=True)
        self.stderr = tmp_path / "kernel.stderr"
        start = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        self.env = {"PATH": os.environ["PATH"], "HOME": str(self.home), "LANG": "C.UTF-8",
                    "TMPDIR": str(tmp_path / "tmp"), "BELLA_SHM_ROOT": str(keys.shm), "BELLA_VENV_ROOT": str(self.venv_root),
                    "CLARA_SYNC_ROOT": str(self.home), "BELLA_SESSION_START_UTC": start,
                    "IPYTHONDIR": str(self.ipython), "JUPYTER_PATH": os.environ["JUPYTER_PATH"],
                    "JUPYTER_RUNTIME_DIR": str(self.runtime), "MPLBACKEND": "agg"}
        self.nb = nbformat.read(str(self.nb_path), as_version=nbformat.NO_CONVERT)
        # nbclient's timeout and startup_timeout are traitlets Integer.
        self.client = Recorder(self.nb, kernel_name="python3", timeout=math.ceil(lib.T(1500)),
                               startup_timeout=math.ceil(lib.T(120)),
                               allow_errors=False, record_timing=False, store_widget_state=False,
                               ipython_hist_file=str(self.history), resources={"metadata": {"path": str(self.work)}})
        self.kernel_id = str(uuid.uuid4())
        km = self.client.create_kernel_manager()
        km.connection_file = str(self.runtime / f"kernel-{self.kernel_id}.json")

    def kernel(self):
        self._err = self.stderr.open("wb")
        return self.client.setup_kernel(env=self.env, stdout=self._err, stderr=self._err)

    def run(self):
        return self.client.execute_cell(self.nb.cells[0], 0)

    @property
    def bundle(self) -> Path:
        """Where the cell unpacks: on local disk beside the venv, BELLA_VENV_ROOT/clara-<uid>/bella."""
        return self.venv_root / f"clara-{os.getuid()}" / "bella"

    def preflight_live(self) -> subprocess.CompletedProcess:
        bundle = self.bundle
        return subprocess.run([sys.executable, str(bundle / "preflight.py"), "--live", "--sync-root", str(self.home),
                               "--bundle", str(bundle)], env={"PATH": os.environ["PATH"], "HOME": str(self.home)},
                              capture_output=True, text=True, timeout=lib.T(120))


def check_setup(info: dict) -> None:
    assert info["executable"] == sys.executable, info
    assert info["ipywidgets"] == "ImportError", info  # as on the A100 image: the panel must not need it
    # The kernel log emits nothing below WARN (traitlets sets the logger itself to DEBUG and filters at the handler).
    assert info["log_handler_levels"] and min(info["log_handler_levels"]) > 10, info
    assert info["log_propagates"] is False and info["session_debug"] is False, info


def check_panel(cell, kernel_id: str) -> None:
    [shown] = displays(cell)
    assert set(shown["data"]) == {"application/javascript", "text/plain"} and shown["metadata"] == {}
    assert shown["data"]["text/plain"] == heartbeat.PANEL_TEXT
    js = (lib.BELLA / heartbeat.PANEL_JS).read_text()
    assert shown["data"]["application/javascript"] == js.replace(heartbeat.PANEL_SLOT, kernel_id)
    assert preflight.panel_display_problem(dict(shown)) is None


def test_launcher_cell_under_a_kernel_without_stdin_or_ipywidgets(tmp_path, keys, monkeypatch):
    t0 = time.monotonic()
    s = Session(tmp_path, keys, monkeypatch)
    ident, tok = str(keys.job), "hf_" + hashlib.sha256(os.urandom(16)).hexdigest()[:34]
    canary = blob.encode(ident, tok)
    panel = None
    try:
        with s.kernel():
            client = s.client
            assert client.kc.allow_stdin is False  # what every execute request carries, as from the testbed's frontend
            check_setup(json.loads(side(client, SETUP)))

            # Run 1: unpack, bundle check, the panel and the sealed paste's recipient; nothing runs.
            cell = s.run()
            lines = stream_lines(cell)
            bundle = f"launch: bundle sha256 {s.sha} verified"
            assert_subreaper_before_seal(lines)
            offered = next(ln for ln in lines if SEAL_RE.fullmatch(ln))
            assert_lines_in_order(lines, bundle, PREFLIGHT_REAPER, SUBREAPER_OK, offered)
            assert len(lines) == 4  # bundle, reaper (measured), subreaper ok, seal
            assert not (s.work / "bella.tar.gz").exists()
            assert (s.home / ".cache" / "clara" / "bundle.sha256").read_text() == s.sha + "\n"
            assert (s.bundle / "BUNDLE.json").is_file() and not (s.home / ".cache" / "clara" / "bella").exists()
            check_panel(cell, s.kernel_id)
            # Run 1's reader probe in this kernel, the reader of the probe's pipe, as preflight runs
            # it from the unpacked bundle: its ok line on the kernel's own stdout, which is not a terminal.
            probe = side(client, READER_PROBE.format(bundle=str(s.bundle)))
            said = probe.splitlines()
            assert said[-1] == "tty False", said
            assert re.fullmatch(r"launch: preflight reader: pipe \S+ in \d+\.\d\ds", said[0]), said
            assert re.fullmatch(r"launch: preflight reader ok \(\d+\.\ds\)", said[1]), said
            assert heartbeat.PROGRESS_RE.fullmatch(said[1]) and said[2].startswith("launch: preflight passed in "), said
            save(s.nb, s.nb_path)  # an autosave between the runs: run 2's pre-run preflight reads run 1's outputs

            # The panel connects once the cell has returned: comm_open, the ready status and run 1's log lines.
            panel = PanelClient(client.km.connection_file)
            panel.send("comm_open", lib.panel_open_content(panel.comm_id))
            assert panel.wait_status(1).startswith(f"ready: paste the {JOB} secrets blob")
            assert "gate: bundle matches BUNDLE.json" in panel.log(), panel.log()
            panel.send("comm_msg", lib.panel_submit_content(panel.comm_id, "not a blob"))
            refused = panel.wait_status(2)
            assert refused.startswith("refused: secrets blob refused") and "not a blob" not in refused, refused
            panel.send("comm_msg", lib.panel_submit_content(panel.comm_id, canary))
            assert panel.wait_status(3) == f"held: secrets in kernel memory for {JOB}; run the cell again"

            # Run 2: the held secrets, the dry run, under autosave; the log goes over the comm.
            with Autosave(client, s.nb_path) as auto:
                cell = s.run()
            report = json.loads(side(client, REPORT))
            time.sleep(0.5)  # the drain thread's last batch
        save(s.nb, s.nb_path)
    finally:
        if panel is not None:
            panel.close()
        s._err.close()

    lines = stream_lines(cell)
    assert all(heartbeat.PROGRESS_RE.fullmatch(ln) for ln in lines), [ln for ln in lines
                                                                      if not heartbeat.PROGRESS_RE.fullmatch(ln)]
    bundle = f"launch: bundle sha256 {s.sha} verified"
    assert_subreaper_before_seal(lines)
    assert bundle in lines and offered not in lines
    assert lines[-1].startswith("launch: exit 0; ") and lines[-1].endswith(f"bundle sha256 {s.sha}; stop"), lines
    assert any(ln.startswith("hb ") or ln.startswith("lora: step ") for ln in lines), lines
    check_panel(cell, s.kernel_id)
    log = panel.log()
    assert any(re.search(rf"resumed from step {RESUMED_AT}\b", ln) for ln in log), log[-40:]
    assert not any("resumed from step" in ln for ln in lines)
    assert auto.saves > 0 and report["held"] == [], report

    r = s.preflight_live()
    assert r.returncode == 0 and r.stdout.endswith("preflight: 0 problems\n"), r.stdout + r.stderr

    # The canary: not in the saved notebook, any iopub message of either client, any file under the sync root, the
    # IPython history db, or the kernel's stderr and log.
    assert s.history.is_file() and s.stderr.is_file()
    iopub = [json.dumps(m, default=str) for m in client.iopub + panel.iopub]
    texts = [s.nb_path.read_text(), *iopub, s.stderr.read_bytes().decode("utf-8", "replace")]
    assert leaks([canary, tok, ident], texts, [s.home, s.ipython, s.runtime]) == []
    # No input request was ever made of a frontend without stdin.
    assert report["input"] == 0 and report["getpass"] == 0, report
    assert not any("StdinNotImplementedError" in m for m in iopub)
    assert not [m for m in client.iopub if m["msg_type"] == "error"]
    print(f"kernel test (panel): {time.monotonic() - t0:.1f} s, {len(client.iopub)} + {len(panel.iopub)} iopub "
          "messages")


def kernel_pid(client) -> int:
    return client.km.provisioner.process.pid


def proc_environ(pid: int) -> str:
    return Path(f"/proc/{pid}/environ").read_bytes().decode("utf-8", "replace")


def set_slot(nb, text: str) -> None:
    src = nb.cells[0].source
    empty = 'BELLA_SEALED = """\n"""'
    if text:
        assert src.count(empty) == 1
        nb.cells[0].source = src.replace(empty, 'BELLA_SEALED = """\n' + text + '"""')
    else:
        start = src.index('BELLA_SEALED = """') + len('BELLA_SEALED = """')
        nb.cells[0].source = src[:start] + "\n" + src[src.index('"""', start):]


def test_sealed_paste_under_a_kernel_with_no_comm_client(tmp_path, keys, monkeypatch):
    """The testbed's channel, and nothing else: cell execution, no stdin, no ipywidgets and no comm client at all. Run 1
    prints the seal line; the test seals a canary blob to that recipient with make_blob's code, as the operator does,
    and pastes it into BELLA_SEALED; run 2 launches the dry run under autosave. The canary's clear forms and the
    kernel's identity are absent from the saved notebook, every iopub message, IPython's history db, the kernel's
    stderr and log, the kernel's /proc environ and every file under the sync root; the paste itself (ciphertext) is
    in the notebook and the history db, as THREAT_MODEL.md says. Run 3 with the same paste is refused: the key is
    gone. The Stop check refuses the filled slot and passes once it is cleared."""
    t0 = time.monotonic()
    s = Session(tmp_path, keys, monkeypatch)
    ident, tok = str(keys.job), "hf_" + hashlib.sha256(os.urandom(16)).hexdigest()[:34]
    canary = blob.encode(ident, tok)
    secret_dir = tmp_path / "test-only"
    secret_dir.mkdir()
    try:
        with s.kernel():
            client = s.client
            assert client.kc.allow_stdin is False
            check_setup(json.loads(side(client, SETUP)))
            pid = kernel_pid(client)

            cell = s.run()
            lines = stream_lines(cell)
            bundle = f"launch: bundle sha256 {s.sha} verified"
            assert_subreaper_before_seal(lines)
            seal_line = next(ln for ln in lines if SEAL_RE.fullmatch(ln))
            assert_lines_in_order(lines, bundle, PREFLIGHT_REAPER, SUBREAPER_OK, seal_line)
            recipient, kid = SEAL_RE.fullmatch(seal_line).groups()
            assert kid == blob.key_id(recipient)
            again = stream_lines(s.run())  # a rerun keeps the key until it is used
            assert reaper_as_prefix(again) == reaper_as_prefix(lines), again  # the reaper line is measured
            side(client, IDENTITY_OUT.format(path=str(secret_dir / "eph")))
            eph = (secret_dir / "eph").read_text()
            assert blob.is_identity(eph) and make_blob.recipient_of(eph) == recipient

            paste = make_blob.seal(blob.seal_envelope(JOB, kid, canary), recipient)
            set_slot(s.nb, paste)
            save(s.nb, s.nb_path)
            with Autosave(client, s.nb_path) as auto:
                cell = s.run()
            run2 = stream_lines(cell)
            report = json.loads(side(client, REPORT))
            log = json.loads(side(client, "import json, launch; print(json.dumps(list(launch._PANEL.lines)))"))
            environ = proc_environ(pid)

            cell = s.run()  # run 3, the same paste: a replay
            run3 = stream_lines(cell)
        save(s.nb, s.nb_path)
    finally:
        s._err.close()

    assert all(heartbeat.PROGRESS_RE.fullmatch(ln) for ln in run2), run2
    bundle = f"launch: bundle sha256 {s.sha} verified"
    opened = launch.SEALED_OPENED.format(job=JOB, key_id=kid)
    assert_subreaper_before_seal(run2)
    assert_lines_in_order(run2, bundle, PREFLIGHT_REAPER, SUBREAPER_OK, opened)
    assert not any(SEAL_RE.fullmatch(ln) for ln in run2)
    assert run2[-1].startswith("launch: exit 0; ") and run2[-1].endswith(f"bundle sha256 {s.sha}; stop"), run2
    assert any(re.search(rf"resumed from step {RESUMED_AT}\b", ln) for ln in log), log[-40:]
    assert auto.saves > 0
    assert report["held"] == [] and report["sealed_key"] is False and report["slot"] is False, report
    assert report["input"] == 0 and report["getpass"] == 0, report

    refused = launch.SEALED_REFUSED.format(why=launch.NO_LIVE_KEY)
    fresh_line = next(ln for ln in run3 if SEAL_RE.fullmatch(ln))
    exit_sealed = launch.exit_line(5, "sealed", "sealed-refused")
    assert_subreaper_before_seal(run3)
    assert_lines_in_order(run3, bundle, PREFLIGHT_REAPER, SUBREAPER_OK, refused, fresh_line, exit_sealed)
    fresh = SEAL_RE.fullmatch(fresh_line)
    assert fresh and fresh.group(1) != recipient, run3
    log_start = run3.index(exit_sealed) + 1
    assert all(ln.startswith("launch: log: ") for ln in run3[log_start:-1]) and heartbeat.cell_problem(run3) is None

    # run.sh's own preflight --live admitted the filled slot under autosave (the run reached exit 0). The Stop checks
    # (no flag, and --after-wipe) refuse the launcher as the paste and the runs left it, naming TESTBED.md step 23; after
    # step 23 (slot emptied, outputs cleared, saved) both report 0 problems with no flag.
    bundle = s.bundle
    save(s.nb, s.nb_path)
    assert paste.splitlines()[1] in s.nb_path.read_text() and any(c.outputs for c in s.nb.cells)
    stop = [sys.executable, str(bundle / "preflight.py"), "--sync-root", str(s.home), "--bundle", str(bundle)]
    env = {"PATH": os.environ["PATH"], "HOME": str(s.home), "BELLA_SHM_ROOT": str(keys.shm)}
    r = subprocess.run(stop, env=env, capture_output=True, text=True, timeout=lib.T(120))
    assert r.returncode == 1 and preflight.STOP_SLOT in r.stderr, r.stdout + r.stderr
    assert paste.splitlines()[1] not in r.stdout + r.stderr
    for c in s.nb.cells:
        c.outputs, c.execution_count = [], None
    set_slot(s.nb, "")
    save(s.nb, s.nb_path)
    # The Stop step's after-wipe scan, after a full sealed dry-run launch and every preflight above: nothing wrote
    # bytecode under the unpacked bundle (a testbed launch's two hits in keys/__pycache__/blob.cpython-311.pyc).
    for args in ([], ["--after-wipe"]):
        r = subprocess.run([*stop, *args], env=env, capture_output=True, text=True, timeout=lib.T(300))
        assert r.returncode == 0 and r.stdout.endswith("preflight: 0 problems\n"), (args, r.stdout + r.stderr)
    assert not list(bundle.rglob("__pycache__")) and not list(bundle.rglob("*.pyc"))
    assert s.nb_path.read_bytes() == preflight.notebook_bytes(json.loads(s.nb_path.read_text()))

    # The clear forms and the kernel's identity, upper and lower case: nowhere. The paste is ciphertext to that
    # identity; it is in the history db (IPython stores cell sources), and that is all it is.
    assert s.history.is_file() and s.stderr.is_file()
    history = s.history.read_bytes()
    assert paste.splitlines()[1].encode() in history
    iopub = [json.dumps(m, default=str) for m in client.iopub]
    texts = [s.nb_path.read_text(), *iopub, s.stderr.read_bytes().decode("utf-8", "replace"), environ, *log]
    secrets = [canary, tok, ident, ident.lower(), eph, eph.lower()]
    assert leaks(secrets, texts, [s.home, s.ipython, s.runtime]) == []
    assert not [m for m in client.iopub if m["msg_type"] == "error"]
    print(f"kernel test (sealed): {time.monotonic() - t0:.1f} s, {len(client.iopub)} iopub messages")


def stub_run_sh(lines: list[str]) -> str:
    """A run.sh that prints `lines` to stderr and exits 5, keeping the real keep lists launch.py reads from it."""
    real = (lib.BELLA / "run.sh").read_text()
    keep = [m.group(0) for m in re.finditer(r"(?ms)^_bella(?:_dry)?_keep=\([^)]*\)$", real)]
    assert len(keep) == 2
    echo = "".join(f"echo {json.dumps(ln)} >&2\n" for ln in lines)
    return "#!/usr/bin/env bash\n" + "\n".join(keep) + "\n" + echo + "exit 5\n"


SETUP_REFUSAL = "session_setup: venv site-packages is /x, expected /y (Python 3.11 only) (refuse:venv-site)"
IMAGE_REFUSALS = ["run: image interpreter candidate /usr/local/bin/python3.11: missing",
                  "run: image interpreter candidate /usr/bin/python3.11: /usr is not root-owned",
                  "run: no image interpreter candidate matches Python 3.11 (image.toml candidates) "
                  "(refuse:image-overflowuid)"]


def test_exit_names_the_reason_in_the_cell(tmp_path, keys, monkeypatch):
    """A testbed launch's shape, in a real kernel with no comm client: a sealed paste opens, then a later step exits 5
    with its reason on stderr. The cell shows the bundle line, the sealed-opened line, `launch: exit 5 at PHASE:
    REASON`, the step's last stderr lines as the log block, and the session line. Run 2: session_setup.sh (stubbed)
    refuses. Run 4, the venv in place and a fresh paste: run.sh (stubbed) refuses the image interpreter. preflight
    --live admits the autosaved cell."""
    stubs = {"session_setup.sh": f"#!/usr/bin/env bash\necho 'session_setup: building'\n"
                                 f"echo {json.dumps(SETUP_REFUSAL)} >&2\nexit 5\n",
             "run.sh": stub_run_sh(IMAGE_REFUSALS)}
    s = Session(tmp_path, keys, monkeypatch, stubs=stubs)
    venv_py = lib.session_venv(s.venv_root) / "bin" / "python"
    venv_py.unlink()  # the session venv is not built yet: --setup runs session_setup.sh
    ident, tok = str(keys.job), "hf_" + hashlib.sha256(os.urandom(16)).hexdigest()[:34]
    canary = blob.encode(ident, tok)
    runs = []
    try:
        with s.kernel():
            client = s.client
            check_setup(json.loads(side(client, SETUP)))
            for paste_run in (0, 1):
                first = stream_lines(s.run())
                recipient, kid = SEAL_RE.fullmatch(first[-1]).groups()
                set_slot(s.nb, make_blob.seal(blob.seal_envelope(JOB, kid, canary), recipient))
                with Autosave(client, s.nb_path):
                    runs.append((kid, stream_lines(s.run())))
                set_slot(s.nb, "")
                if paste_run == 0:
                    venv_py.symlink_to(sys.executable)
        save(s.nb, s.nb_path)
    finally:
        s._err.close()

    phases = [("session_setup", "the session venv's site-packages is not PYLIB (Python 3.11 only)", SETUP_REFUSAL),
              ("run.sh", "image interpreter: a path node is owned by the unmapped overflowuid", IMAGE_REFUSALS[-1])]
    for (kid, lines), (phase, reason, last_err) in zip(runs, phases):
        bundle = f"launch: bundle sha256 {s.sha} verified"
        opened = launch.SEALED_OPENED.format(job=JOB, key_id=kid)
        exit_phase = f"launch: exit 5 at {phase}: {reason}"
        assert_subreaper_before_seal(lines)
        assert_lines_in_order(lines, bundle, PREFLIGHT_REAPER, SUBREAPER_OK, opened, exit_phase)
        assert lines[-1].startswith("launch: exit 5; session time left ") and lines[-1].endswith(
            f"bundle sha256 {s.sha}; stop"), lines
        block = lines[lines.index(exit_phase):-1]
        assert block and len(block) <= heartbeat.LOG_TAIL and f"launch: log: {last_err}" in block, block
        assert heartbeat.cell_problem(lines) is None, lines
    assert "launch: log: session_setup: building" not in runs[0][1]  # stdout is not in the block
    assert runs[0][1][-2] == "launch: log: launch: session_setup.sh exited 5"
    assert [f"launch: log: {e}" for e in IMAGE_REFUSALS] == runs[1][1][-4:-1]
    r = s.preflight_live()
    assert r.returncode == 0 and r.stdout.endswith("preflight: 0 problems\n"), r.stdout + r.stderr
    texts = [s.nb_path.read_text(), *(json.dumps(m, default=str) for m in s.client.iopub)]
    assert leaks([canary, tok, ident], texts, [s.home]) == []


def test_guide_step_0_probe_answers_the_nonce_digest(tmp_path, keys, monkeypatch):
    """TESTBED.md step 0's cell, as typed, in a fresh kernel: its Python half prints `bella sealed ok; probe registered`
    and drops its keys, it shows the probe JavaScript with this kernel's id and that result, and the kernel answers a
    comm_open on bella_probe with the sha256 of its nonce, which the page checks."""
    s = Session(tmp_path, keys, monkeypatch, bundle=False)
    panel = None
    try:
        with s.kernel():
            cell = nbformat.v4.new_code_cell(step0_cell(sys.prefix))
            scratch = nbformat.v4.new_notebook(cells=[cell])
            real, s.client.nb = s.client.nb, scratch
            try:
                out = s.client.execute_cell(cell, 0)
            finally:
                s.client.nb = real
            [shown] = displays(out)
            js = shown["data"]["application/javascript"]
            assert js.startswith(f'const KID = "{s.kernel_id}";\nconst PY = "sealed ok; probe registered";\n'), js[:120]
            # The Python half: the sealed path's dry run on this interpreter's cryptography, and the probe target.
            assert stream_lines(out) == [kernel_line(), "bella sealed ok; probe registered"], stream_lines(out)
            names = json.loads(side(s.client, "import json; print(json.dumps(sorted(n for n in ('_k', '_e', '_fk', "
                                              "'_fk2') if globals().get(n) is not None)))"))
            assert names == []  # the ephemeral keys and file keys are dropped
            panel = PanelClient(s.client.km.connection_file)
            nonce = uuid.uuid4().hex
            panel.send("comm_open", lib.panel_open_content(panel.comm_id, "bella_probe", {"nonce": nonce}))
            end = time.monotonic() + lib.T(60)
            while not panel.data() and time.monotonic() < end:
                time.sleep(0.05)
    finally:
        if panel is not None:
            panel.close()
        s._err.close()
    assert panel.data() == [{"sha256": hashlib.sha256(nonce.encode()).hexdigest()}]


def test_guide_step_0_stops_on_a_kernel_outside_the_session_venv(tmp_path, keys, monkeypatch):
    """TESTBED.md step 0's cell in a fresh kernel whose interpreter is not the cell's session_venv (here the constant
    names a fake venv; on the node it would be a kernel started from another Python): the cell prints the kernel's
    sys.executable and sys.prefix and the expected venv, and stops with an error status (SystemExit) before the sealed
    dry run, the probe target and the JavaScript."""
    import nbclient.exceptions

    fake = tmp_path / "fake" / "venv-sesion"
    (fake / "bin").mkdir(parents=True)
    s = Session(tmp_path, keys, monkeypatch, bundle=False)
    try:
        with s.kernel():
            cell = nbformat.v4.new_code_cell(step0_cell(str(fake)))
            scratch = nbformat.v4.new_notebook(cells=[cell])
            real, s.client.nb = s.client.nb, scratch
            try:
                with pytest.raises(nbclient.exceptions.CellExecutionError) as e:
                    s.client.execute_cell(cell, 0)
            finally:
                s.client.nb = real
            out = [ln for o in cell.outputs if o.get("name") == "stdout" for ln in "".join(o["text"]).splitlines()]
            assert out == [f"bella step0: kernel python {sys.executable} prefix {sys.prefix} venv {fake} mismatch: "
                           "sys.prefix is not session_venv"], out
            # IPython's own note on a SystemExit in a cell, on stderr; the testbed guide says to ignore it.
            err_text = "".join("".join(o["text"]) for o in cell.outputs if o.get("name") == "stderr")
            assert "To exit: use 'exit', 'quit', or Ctrl-D." in err_text and "sealed" not in err_text, err_text
            [err] = [o for o in cell.outputs if o.get("output_type") == "error"]
            assert err["ename"] == "SystemExit" and err["evalue"].startswith("bella step0: stop: "), err
            assert "SystemExit" in str(e.value) and displays(cell) == []
            assert side(s.client, "print('_bella_probe' in globals(), '_py' in globals())").strip() == "False False"
    finally:
        s._err.close()


def history_rows(db: Path) -> int:
    import sqlite3

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return con.execute("select count(*) from history").fetchone()[0]
    finally:
        con.close()


def test_silent_execute_from_a_second_client_measured(tmp_path, keys, monkeypatch):
    """Measured on this ipykernel: a requestExecute with silent=True and store_history=False sent
    through a second kernel connection, as the page's own connection would send it. Measured: no execute_input on
    iopub, no execution count, no IPython history row, the notebook untouched; its stream output and busy/idle status
    are still broadcast on iopub to every client, under the request's parent header. Not built on: nothing shows the
    page's kernel connection is reachable from our JavaScript (step 0 reports whether `window.jupyterapp` exists)."""
    s = Session(tmp_path, keys, monkeypatch, bundle=False)
    panel = None
    try:
        with s.kernel():
            side(s.client, "x = 1")
            panel = PanelClient(s.client.km.connection_file)
            time.sleep(1.0)
            saved = s.nb_path.read_bytes()
            rows = history_rows(s.history)
            count = json.loads(side(s.client, "import json; print(json.dumps(get_ipython().execution_count))"))
            before = len(s.client.iopub)
            msg_id = panel.kc.execute("print('silent-probe'); _bella_silent = 2", silent=True, store_history=False)
            reply = panel.kc.get_shell_msg(timeout=lib.T(60))
            time.sleep(1.0)
            other = [m for m in panel.iopub if m["parent_header"].get("msg_id") == msg_id]
            after = json.loads(side(s.client, "import json; print(json.dumps([get_ipython().execution_count, "
                                              "_bella_silent]))"))
            seen_by_nbclient = [m for m in s.client.iopub[before:] if m["parent_header"].get("msg_id") == msg_id]
            rows_after = history_rows(s.history)
    finally:
        if panel is not None:
            panel.close()
        s._err.close()
    assert reply["parent_header"]["msg_id"] == msg_id and reply["content"]["status"] == "ok"
    types = [m["msg_type"] for m in other]
    print(f"silent execute: iopub {types}, execution_count {count}->{after[0]}, history rows {rows}->{rows_after}")
    assert "execute_input" not in types and "execute_result" not in types
    assert ("stream", "silent-probe\n") in [(m["msg_type"], m["content"].get("text")) for m in other]
    assert types.count("status") == 2
    # The silent request ran (its name is bound) without a count; the next normal execute is the only new count.
    assert after[1] == 2 and after[0] == count + 1
    assert rows_after == rows + 2  # the two normal side executes; the silent one wrote none
    assert seen_by_nbclient == [] and s.nb_path.read_bytes() == saved
