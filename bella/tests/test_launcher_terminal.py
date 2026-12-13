"""The opt-in terminal launch: the testbed guide's fallback when the launch panel cannot reach
the kernel and the server offers terminals. launch.py runs by hand in a JupyterLab Terminal of the same session, takes
the blob at getpass on that terminal's pty, and prints every line there. The drill types the testbed guide's command
verbatim (plus --dry-run) into an interactive bash on a real pty, after the launcher cell's unpack lines ran alone on
a cut of this tree whose keys/jobs record holds the canary job recipient, and types the canary blob at the prompt.
The canary must be absent from the terminal transcript, from every argv and environment of every process under that
bash, from every file under the sync root, the cache, tmpfs and the temp dir, and from bash's history, which the
drill keeps on (HISTFILE set) to show the blob never reaches it even when the operator forgets `unset HISTFILE`.

Without the flag nothing changes: a kernel launch still takes the panel path, and --terminal in a kernel exits 5
before the panel and key entry."""

from __future__ import annotations

import hashlib
import json
import os
import pty
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import termios
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import pytest

import bella_testlib as lib
import heartbeat
import launch
from keys import blob
from test_launcher import PREFLIGHT_REAPER, SUBREAPER_OK, complete_setup, reaper_as_prefix

JOB = "lora-gemma-2-2b-dolly"
SHIPPED = lib.BELLA / "jobs" / f"{JOB}.toml"
ASSISTANT = "--assistant-disabled-confirmed"
PROMPT = "bella$ "


def runbook_command() -> str:
    """The fallback's one command, as the testbed guide prints it in its own code block."""
    text = (lib.BELLA / "TESTBED.md").read_text()
    section = text[text.index("## Fallback: terminal launch"):]
    cmds = re.findall(r"^\s*```(?:sh|bash)?\n\s*(env -u HISTFILE [^\n]+)\n\s*```", section, re.M)
    assert len(cmds) == 1, cmds
    return cmds[0].strip()


def unpack_lines() -> str:
    """The launcher cell's lines up to its unpack, run alone: record the tarball's sha256, extract, delete it."""
    nb = json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())
    src = "".join(nb["cells"][0]["source"])
    cut = src.index('os.environ["BELLA_JOB"] = BELLA_JOB\n')
    return src[:cut]


def cut_of_this_tree(tmp_path: Path, recipient: str, out: Path) -> str:
    """As test_launcher_kernel.cut_with_job_recipient, but of the working tree's bella/ (manifest.entries), so the
    drill runs the code under test, committed or not: a scratch repo with keys/jobs/JOB.recipient set to `recipient`,
    cut by manifest.py. Returns the tarball's sha256."""
    import manifest

    src = tmp_path / "src" / "bella"
    lib.copy_bundle(src)
    (src / "keys" / "jobs" / f"{JOB}.recipient").write_text(recipient + "\n")
    git = ["git", "-C", str(src.parent), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "terminal test cut"]):
        subprocess.run([*git, *args], check=True, env=env)
    manifest.write_bundle(src, out)
    return hashlib.sha256(out.read_bytes()).hexdigest()


class Term:
    """An interactive bash on a pseudo-terminal, as a JupyterLab Terminal gives one: it is the session leader and the
    pty is its controlling terminal, so getpass reads /dev/tty with echo off. Every byte shown is kept with its
    arrival time."""

    def __init__(self, env: dict, cwd: Path) -> None:
        self.pid, self.fd = pty.fork()
        if self.pid == 0:  # child: exec at once
            os.chdir(cwd)
            os.execve("/bin/bash", ["/bin/bash", "--norc", "--noprofile", "-i"], env)
        self.out = b""
        self.chunks: list[tuple[float, bytes]] = []
        self.eof = False

    def pump(self, timeout: float) -> None:
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return
        try:
            chunk = os.read(self.fd, 65536)
        except OSError:  # EIO: the slave side is closed
            chunk = b""
        if not chunk:
            self.eof = True
            return
        self.out += chunk
        self.chunks.append((time.monotonic(), chunk))

    def wait_for(self, needle: str, timeout: float, start: int = 0, abort: str | None = None) -> int:
        """Offset just past the first `needle` at or after `start`; fails at once if `abort` shows first."""
        deadline = time.monotonic() + lib.T(timeout)
        while time.monotonic() < deadline and not self.eof:
            i = self.out.find(needle.encode(), start)
            if i >= 0:
                return i + len(needle)
            assert abort is None or abort.encode() not in self.out[start:], self.text()[-4000:]
            self.pump(0.2)
        i = self.out.find(needle.encode(), start)
        assert i >= 0, f"no {needle!r} within {timeout} s:\n{self.text()[-4000:]}"
        return i + len(needle)

    def echo_off(self, timeout: float = 30) -> bool:
        deadline = time.monotonic() + lib.T(timeout)
        while time.monotonic() < deadline:
            if not termios.tcgetattr(self.fd)[3] & termios.ECHO:
                return True
            self.pump(0.01)
        return False

    def type(self, text: str) -> None:
        os.write(self.fd, text.encode())

    def close(self, timeout: float = 30) -> int:
        deadline = time.monotonic() + lib.T(timeout)
        while not self.eof and time.monotonic() < deadline:
            self.pump(0.2)
        if not self.eof:
            os.killpg(self.pid, signal.SIGKILL)  # our own bash's group only
        _, status = os.waitpid(self.pid, 0)
        os.close(self.fd)
        return os.waitstatus_to_exitcode(status)

    def text(self) -> str:
        return self.out.decode("utf-8", "replace")

    def line_gaps(self, since: float, until: float) -> float:
        """The longest stretch between two newlines the terminal showed in [since, until]."""
        times = [t for t, c in self.chunks if since <= t <= until and b"\n" in c]
        marks = [since, *times, until]
        return max(b - a for a, b in zip(marks, marks[1:]))


def secret_files(secrets: list[str], roots: list[Path]) -> list[str]:
    found = []
    for root in roots:
        for dirpath, _, names in os.walk(root, followlinks=False):
            for n in names:
                p = Path(dirpath) / n
                if p.is_symlink() or not p.is_file():
                    continue
                data = p.read_bytes()
                found += [f"{p}" for s in secrets if s.encode() in data]
    return found


def test_terminal_launch_on_a_pty_resumes_at_150_and_the_blob_is_never_seen(tmp_path, keys):
    t0 = time.monotonic()
    home = tmp_path / "home"
    work = home / "proyectos" / "p"
    work.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(home)], check=True)
    (home / ".gitignore").write_text(".cache/\n")
    sha = cut_of_this_tree(tmp_path, str(keys.job.to_public()), work / "bella.tar.gz")
    (work / "bella-launcher.ipynb").write_bytes((lib.BELLA / "bella-launcher.ipynb").read_bytes())
    # The cell's unpack lines alone (or the cell's first run, whose panel never connects): the bundle, on local disk
    # beside the venv, and its record in the home cache.
    root = lib.venv_root(tmp_path)
    r = subprocess.run([sys.executable, "-c", unpack_lines()], cwd=work, capture_output=True, text=True,
                       timeout=lib.T(120),
                       env={"PATH": os.environ["PATH"], "HOME": str(home), "BELLA_VENV_ROOT": str(root)})
    assert r.returncode == 0, r.stdout + r.stderr
    cache = home / ".cache" / "clara"
    bundle = lib.session_venv(root).parent / "bella"
    assert (cache / "bundle.sha256").read_text() == sha + "\n" and not (work / "bella.tar.gz").exists()
    assert (bundle / "BUNDLE.json").is_file() and not (cache / "bella").exists()
    lib.make_session_venv(lib.session_venv(root))  # an earlier launch's venv: --setup then has nothing to build
    complete_setup({"HOME": str(home), "BELLA_VENV_ROOT": str(root)}, bundle)  # its setup finished too

    ident, tok = str(keys.job), "hf_" + hashlib.sha256(os.urandom(16)).hexdigest()[:34]
    canary = blob.encode(ident, tok)
    (tmp_path / "tmp").mkdir()
    histfile = home / ".bash_history"
    start = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    # What a Lab Terminal inherits from the server: no BELLA_JOB (the cell's constant never reaches it).
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "LANG": "C.UTF-8", "TERM": "dumb",
           "TMPDIR": str(tmp_path / "tmp"), "BELLA_SHM_ROOT": str(keys.shm), "CLARA_SYNC_ROOT": str(home),
           "BELLA_SESSION_START_UTC": start, "PS1": PROMPT, "HISTFILE": str(histfile), "HISTSIZE": "500",
           "BELLA_VENV_ROOT": str(root)}
    # The job's drill, shortened (run.sh --dry-steps): the same stages, kill and resume at step 2 of 4, so the check
    # fits its budget under load; test_runsh_gate.py pins that the stages match the default's (resume at 150).
    # The testbed guide's command as typed, its venv and bundle root moved from /tmp to this test's (BELLA_VENV_ROOT's job on
    # the node).
    command = runbook_command().replace("/tmp/clara-$(id -u)/", f"{root}/clara-$(id -u)/") + " --dry-run --dry-steps 4"
    assert f"{root}/clara-$(id -u)/venv/bin/python -B {root}/clara-$(id -u)/bella/launch.py " in command
    assert "/tmp/clara-" not in command.replace(str(root), "")

    term = Term(env, home)
    watch = lib.ProcWatch(term.pid)
    try:
        at = term.wait_for(PROMPT, 30)
        term.type(command + "\n")
        at = term.wait_for("secrets blob: ", 120, at, abort="launch: exit ")
        # Typed only once getpass has turned echo off: its TCSAFLUSH drops typed-ahead input.
        assert term.echo_off(), term.text()[-2000:]
        typed_at = time.monotonic()
        term.type(canary + "\n")
        at = term.wait_for("launch: exit ", 420, at)
        at = term.wait_for(PROMPT, 60, at)
        ended = time.monotonic()
        term.type("history\n")
        at = term.wait_for(PROMPT, 30, at)
        term.type("exit\n")
    finally:
        rc = term.close()
        watch.stop()
    text = term.text()
    lines = [ln.rstrip("\r") for ln in text.splitlines()]

    assert rc == 0, text[-4000:]
    assert f"launch: bundle sha256 {sha} verified" in lines, text[-4000:]
    assert f"run: stage lora, job {JOB}, dry run 1" in lines, text[-4000:]
    assert any("resumed from step 2" in ln for ln in lines), text[-4000:]
    [last] = [ln for ln in lines if ln.startswith("launch: exit ")]
    assert last.startswith("launch: exit 0; ") and last.endswith(f"bundle sha256 {sha}; stop"), last
    assert heartbeat.PROGRESS_RE.fullmatch(last)
    assert terminal_flag_stripped(watch)
    # The job's own lines, and the heartbeat, on the terminal at least every MAX_GAP.
    assert any(ln.startswith(("hb lora ", "lora: step ")) for ln in lines)
    assert term.line_gaps(typed_at, ended) <= heartbeat.MAX_GAP

    secrets = [canary, tok, ident]
    assert [s[:6] for s in secrets if s in text] == []
    for pid, argv in watch.argv.items():
        environ = watch.environ.get(pid, b"")
        for s in secrets:
            assert s.encode() not in argv, f"cmdline of {pid}: {argv[:120]!r}"
            assert s.encode() not in environ, f"environ of {pid}: {argv[:120]!r}"
    assert len(watch.argv) > 5, watch.argv
    assert not (keys.shm / f"clara-{JOB}").exists()
    # History is on in this shell, and the command is in it; the blob, typed at getpass, is not.
    assert histfile.is_file() and "--terminal" in histfile.read_text()
    assert secret_files(secrets, [home, keys.shm, tmp_path / "tmp"]) == []
    print(f"terminal drill: {time.monotonic() - t0:.1f} s, {len(watch.argv)} processes")


def terminal_flag_stripped(watch: lib.ProcWatch) -> bool:
    """launch.py had --terminal; run.sh and everything under it never did."""
    launches = [a for a in watch.argv.values() if b"launch.py\0lora\0--terminal\0" in a]
    runs = [a for a in watch.argv.values() if b"run.sh\0lora\0" in a]
    return bool(launches) and bool(runs) and not [a for a in runs if b"--terminal" in a]


# --- refusals and the job name, in-process and fast -----------------------------------------------------------------


@pytest.fixture
def tty(monkeypatch):
    """stdin is a terminal (a pty's slave side), as in a Lab Terminal; no kernel."""
    master, slave = pty.openpty()
    stdin = os.fdopen(slave, "r")
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(launch, "_kernel", lambda: None)
    monkeypatch.setattr(launch, "_LOG", [])
    # launch.py sets BELLA_JOB in its own environment: undone after each test.
    monkeypatch.setenv("BELLA_JOB", "placeholder")
    monkeypatch.delenv("BELLA_JOB")
    yield
    stdin.close()
    os.close(master)


def entry_recorder(monkeypatch, secrets=None) -> list:
    """key_entry replaced: records BELLA_JOB at entry, then hands back `secrets` or refuses."""
    seen = []

    def entry():
        seen.append(os.environ.get("BELLA_JOB"))
        if secrets is None:
            raise blob.BlobError("test stops here")
        return secrets

    monkeypatch.setattr(launch, "key_entry", entry)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": pytest.fail("getpass with key_entry replaced"))
    return seen


def argv_for(config: Path | str, *extra: str) -> list[str]:
    return ["lora", "--terminal", "--secrets", ASSISTANT, "--config", str(config), "--dry-run", *extra]


def test_with_bella_job_unset_the_job_comes_from_the_config(tty, monkeypatch, capsys):
    seen = entry_recorder(monkeypatch)
    assert launch.main(argv_for(SHIPPED)) == launch.BLOB_EXIT
    assert seen == [JOB]
    out = capsys.readouterr()
    assert "secrets blob refused: test stops here" in out.err
    assert out.out.splitlines()[-1].startswith("launch: exit 5; ")


def test_a_config_outside_the_bundles_jobs_is_refused_before_key_entry(tty, tmp_path, monkeypatch, capsys):
    seen = entry_recorder(monkeypatch)
    outside = tmp_path / f"{JOB}.toml"
    shutil.copyfile(SHIPPED, outside)
    assert launch.main(argv_for(outside)) == launch.BLOB_EXIT
    out = capsys.readouterr()
    assert "launch: refusing: the config is not a jobs/<job>.toml of this bundle" in out.err
    assert "nothing ran" in out.err and seen == []
    # Before the bundle check: no gate line, no bundle line; the exit line, then a session line with no verified bundle.
    assert "gate:" not in out.out + out.err and "development checkout" not in out.err
    lines = out.out.splitlines()
    assert lines == ["launch: exit 5 at env: " + heartbeat.EXIT_REASONS["terminal"][1], lines[-1]]
    assert out.out.rstrip().endswith("bundle sha256 none; stop")
    # Through a path that leaves jobs/ and comes back: the same file, accepted.
    back = str(lib.BELLA / "jobs" / ".." / "jobs" / SHIPPED.name)
    assert launch.terminal_job("lora", ["--config", back], {}) == (JOB, "")


@pytest.mark.contract
def test_run_1_with_a_pty_as_stdout_probes_the_reader_over_a_pipe_and_over_a_pty(tmp_path, monkeypatch):
    """launch.py on a terminal (--terminal: its stdout is the Lab Terminal's pty): run 1's reader probe runs the cut's
    redact.py --probe over a pipe and over a fresh pty, both for real, before the time check and any key entry."""
    import threading

    from test_launcher import ARGV1, no_key_path, recorded_reader, run1_cut, stub_network

    cut = lib.copy_bundle(tmp_path / "cache" / "bella")
    lib.stamp_bundle(cut)
    monkeypatch.setattr(launch, "HERE", cut)
    monkeypatch.setattr(launch, "_LOG", [])
    run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    stub_network(monkeypatch, calls)
    results = recorded_reader(monkeypatch, calls)
    no_key_path(monkeypatch, calls)
    master, slave = pty.openpty()
    shown: list[bytes] = []

    def drain() -> None:
        while True:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                return
            if not chunk:
                return
            shown.append(chunk)

    th = threading.Thread(target=drain, daemon=True)
    th.start()
    out = os.fdopen(slave, "w", buffering=1)
    monkeypatch.setattr(sys, "stdout", out)
    try:
        rc = launch.main([*ARGV1, "--dry-run", "--preflight"])
    finally:
        monkeypatch.setattr(sys, "stdout", sys.__stdout__)
        out.close()
        th.join(lib.T(5))
        os.close(master)
    lines = [ln.rstrip("\r") for ln in b"".join(shown).decode().splitlines()]
    assert rc is None, lines
    assert [c[0] for c in calls] == ["preflight", "reader", "time", "session_setup", "hub_check", "read_secrets"], calls
    assert calls[1] == ("reader", True)
    ok = next(ln for ln in lines if ln.startswith("launch: preflight reader ok ("))
    assert heartbeat.PROGRESS_RE.fullmatch(ok), ok
    assert re.fullmatch(r"pipe \S+ in \d+\.\d\ds; pty \S+ in \d+\.\d\ds", results[0].detail), results


def test_terminal_job_refusals(tmp_path):
    jobs = tmp_path / "bundle" / "jobs"
    jobs.mkdir(parents=True)
    shutil.copyfile(SHIPPED, jobs / f"{JOB}.toml")
    (jobs / "other.toml").write_text('[job]\nname = "not-other"\n')
    (jobs / "broken.toml").write_text("[job\n")
    (jobs / "bad name.toml").write_text('[job]\nname = "bad name"\n')
    outside = tmp_path / "elsewhere.toml"
    outside.write_text('[job]\nname = "elsewhere"\n')
    (jobs / "elsewhere.toml").symlink_to(outside)
    ok = ["--config", str(jobs / f"{JOB}.toml")]

    def why(stage="lora", rest=ok, environ=None) -> str:
        job, reason = launch.terminal_job(stage, rest, environ or {}, jobs=jobs)
        assert job is None
        return reason

    assert launch.terminal_job("lora", ok, {}, jobs=jobs) == (JOB, "")
    assert launch.terminal_job("lora", ok, {"BELLA_JOB": JOB}, jobs=jobs) == (JOB, "")
    assert "lora stage only" in why(stage="all") and "lora stage only" in why(stage="report")
    assert "one --config" in why(rest=[]) and "one --config" in why(rest=["--config"])
    assert "one --config" in why(rest=[*ok, *ok])
    assert "no config at" in why(rest=["--config", str(jobs / "missing.toml")])
    assert "not a jobs/<job>.toml" in why(rest=["--config", str(jobs / "elsewhere.toml")])  # a link out of jobs/
    assert "not a jobs/<job>.toml" in why(rest=["--config", str(jobs / "bad name.toml")])
    assert "not a jobs/<job>.toml" in why(rest=["--config", str(jobs)])
    assert "names another job" in why(rest=["--config", str(jobs / "other.toml")])
    assert "does not parse" in why(rest=["--config", str(jobs / "broken.toml")])
    reason = why(environ={"BELLA_JOB": "lora-gemma-2-9b-dolly"})
    assert reason == f"BELLA_JOB is set to another job; the config's is {JOB}"


def test_terminal_without_a_tty_exits_5_before_anything(keys, tmp_path):
    """A pipe on stdin (a cell's `!`, a script, nohup): refused before the bundle check, never reading stdin."""
    env = lib.make_env(keys)
    del env["BELLA_AGE_KEY"], env["BELLA_JOB"]
    r = subprocess.run([sys.executable, str(lib.BELLA / "launch.py"), *argv_for(SHIPPED)], env=env,
                       input="not read\n", capture_output=True, text=True, timeout=lib.T(120))
    assert r.returncode == launch.BLOB_EXIT, r.stdout + r.stderr
    assert "launch: refusing: --terminal needs a terminal on stdin" in r.stderr and "nothing ran" in r.stderr
    assert "bundle" not in r.stderr and "secrets blob" not in r.stdout + r.stderr
    assert r.stdout.splitlines()[-1].startswith("launch: exit 5; ")
    assert not (keys.shm / f"clara-{JOB}").exists()


def test_the_flag_never_reaches_run_sh_and_the_blob_no_argv_or_environment(tty, monkeypatch):
    import pyrage

    raw = blob.encode(str(pyrage.x25519.Identity.generate()), "hf_" + "Zx9" * 12)
    secrets = blob.decode(raw)
    seen = entry_recorder(monkeypatch, secrets)
    ran = []
    monkeypatch.setattr(launch, "run_with_secrets", lambda cmd, env, s, job: ran.append((cmd, env, s, job)) or 0)
    monkeypatch.setattr(launch, "relay", lambda *a, **k: pytest.fail("relay without secrets"))
    assert launch.main(argv_for(SHIPPED, "--max-minutes", "40")) == 0
    [(cmd, env, got, job)] = ran
    assert seen == [JOB] and job == JOB and got is secrets and env["BELLA_JOB"] == JOB
    assert cmd[:3] == ["/bin/bash", str(lib.BELLA / "run.sh"), "lora"]
    assert "--terminal" not in cmd and "--secrets" not in cmd and "--setup" not in cmd
    assert cmd[3:] == [ASSISTANT, "--config", str(SHIPPED), "--dry-run", "--max-minutes", "40"]
    flat = " ".join(cmd) + " ".join(f"{k}={v}" for k, v in env.items())
    for s in (raw, secrets.job_key, secrets.hf_token):
        assert s not in flat
    assert not any(s in v for s in (raw, secrets.hf_token) for v in os.environ.values())


# --- the kernel path is unchanged -------------------------------------------------------------------------------------


class FakeKernel:
    def __init__(self) -> None:
        self.log = None
        self.session = types.SimpleNamespace(debug=False)
        self.targets: dict = {}
        self.comm_manager = types.SimpleNamespace(register_target=self.targets.__setitem__)


@pytest.fixture
def kernel(monkeypatch):
    """A fake kernel; showing the panel is recorded, never done."""
    k = FakeKernel()
    panel = launch.Panel()
    shown = []

    def show(kern, display):
        shown.append(kern)
        panel.shown += 1
        return None

    monkeypatch.setattr(panel, "show", show)
    monkeypatch.setattr(launch, "_PANEL", panel)
    monkeypatch.setattr(launch, "_LOG", [])
    monkeypatch.setattr(launch, "_HELD", {})
    monkeypatch.setattr(launch, "_kernel", lambda: k)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": pytest.fail("getpass in a kernel"))
    monkeypatch.setenv("BELLA_JOB", JOB)
    return types.SimpleNamespace(kernel=k, shown=shown)


def test_terminal_flag_in_a_kernel_exits_5_before_the_panel_and_key_entry(kernel, monkeypatch, capsys):
    monkeypatch.setattr(launch, "key_entry", lambda: pytest.fail("key entry"))
    monkeypatch.setattr(launch, "relay", lambda *a, **k: pytest.fail("run.sh"))
    assert launch.main(argv_for(SHIPPED)) == launch.BLOB_EXIT
    out = capsys.readouterr()
    lines = out.out.splitlines()
    assert len(lines) == 2 and lines[1].startswith("launch: exit 5; ") and lines[1].endswith("; stop")
    assert lines[0] == "launch: exit 5 at env: " + heartbeat.EXIT_REASONS["terminal"][1]
    assert all(heartbeat.PROGRESS_RE.fullmatch(ln) for ln in lines) and out.err == ""
    assert kernel.shown == [] and kernel.kernel.targets == {}


def test_a_kernel_launch_without_the_flag_still_takes_the_panel_path(kernel, monkeypatch, capsys):
    """The cell's own argv: the panel is shown and, with nothing held, the sealed paste's recipient is offered; nothing
    reaches getpass, and the same key is offered again until a paste uses it."""
    monkeypatch.setattr(launch, "relay", lambda *a, **k: pytest.fail("run.sh"))
    monkeypatch.setattr(launch, "_SEALED", {"key": None})
    argv = ["lora", "--secrets", "--setup", ASSISTANT, "--config", str(SHIPPED), "--max-minutes", "40", "--dry-run"]
    assert launch.main(argv) is None
    assert kernel.shown == [kernel.kernel]
    key = launch._SEALED["key"]
    line = launch.SEAL_LINE.format(recipient=key.recipient, key_id=key.key_id)
    assert reaper_as_prefix(capsys.readouterr().out.splitlines()) == [PREFLIGHT_REAPER, SUBREAPER_OK, line]
    assert launch.main(argv) is None and reaper_as_prefix(capsys.readouterr().out.splitlines()) == [PREFLIGHT_REAPER, SUBREAPER_OK, line]


def test_the_runbook_command_is_the_terminal_mode_launch():
    """The testbed guide's command, as bash splits it: history off for launch.py's own environment, the bundle's launch.py
    under the session venv with -B, the cell's arguments plus --terminal, the job's config in the bundle, no secret."""
    # The shell keeps `$(id -u)` one word; shlex does not know command substitution, so it stands in as UID here.
    assert runbook_command().count("/tmp/clara-$(id -u)/venv/bin/python ") == 1
    argv = shlex.split(runbook_command().replace("$(id -u)", "UID"))
    assert argv[:4] == ["env", "-u", "HISTFILE", "HISTSIZE=0"]
    assert argv[4:7] == ["/tmp/clara-UID/venv/bin/python", "-B", "/tmp/clara-UID/bella/launch.py"]
    assert argv[7:] == ["lora", "--terminal", "--secrets", "--setup", ASSISTANT, "--config",
                        f"/tmp/clara-UID/bella/jobs/{JOB}.toml", "--max-minutes", "40"]
    nb = json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())
    cell = "".join(nb["cells"][0]["source"])
    assert '["lora", "--secrets", "--setup", "--assistant-disabled-confirmed", "--config", _config,\n' \
           '                          "--max-minutes", "40"]' in cell
