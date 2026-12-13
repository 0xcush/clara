"""Decision 8 key entry: one hidden paste of a versioned base64 blob (job key, HF token). make_blob.py
builds it on the operator's side from what emit_job_key.py gave on the operator host; launch.py asks for it
itself, decodes it in memory, places the job key on tmpfs and hands the token over a pipe that only
the job reads. The blob, the key and the token are never in an argv, an exec'd environment or a
file other than the 0600 tmpfs key; a malformed blob exits 5 before anything runs and never shows
any part of itself."""

import ast
import base64
import json
import os
import pty
import re
import select
import signal
import stat
import subprocess
import sys
import threading
import time
import types

import pyrage
import pytest
from pyrage import x25519

import bella_testlib as lib
import crypto
import gate
import launch
from keys import blob

MAKE_BLOB = lib.BELLA / "keys" / "make_blob.py"
EMIT = lib.BELLA / "keys" / "emit_job_key.py"
ASSISTANT = "--assistant-disabled-confirmed"


def token() -> str:
    import secrets

    return "hf_" + secrets.token_hex(17)


def b64(obj) -> str:
    return base64.b64encode((obj if isinstance(obj, str) else json.dumps(obj)).encode()).decode()


def emit_args(keys, tmp_path, job="j1") -> list[str]:
    return [sys.executable, str(EMIT), job, "--recipient", str(keys.recipient_file), "--wrapped-dir",
            str(tmp_path / "wrapped")]


def emit(keys, tmp_path, job="j1") -> tuple[str, str]:
    """emit_job_key.py --out against the test operator recipient: (job-key part, identity)."""
    out = tmp_path / f"{job}.part"
    r = subprocess.run([*emit_args(keys, tmp_path, job), "--out", str(out)], capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.returncode == 0 and r.stdout == "", r.stderr
    part = out.read_text()
    ident = blob.read_job_key(part)
    assert ident not in r.stderr
    return part, ident


def run_pty(argv: list[str], typed: str | None = None, prompt: bytes = b"HF token") -> tuple[int, str]:
    """`argv` on a pseudo-terminal, as an operator runs it; `typed` answers the hidden prompt.
    Returns (exit code, everything the terminal showed)."""
    pid, fd = pty.fork()
    if pid == 0:  # child: exec at once
        os.execv(argv[0], argv)
    out, sent, deadline = b"", typed is None, time.monotonic() + lib.T(60)
    while time.monotonic() < deadline:
        r, _, _ = select.select([fd], [], [], 0.5)
        if r:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
        if not sent and prompt in out:
            os.write(fd, typed.encode() + b"\n")
            sent = True
    _, status = os.waitpid(pid, 0)
    os.close(fd)
    return os.waitstatus_to_exitcode(status), out.decode(errors="replace")


def identity_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if blob.is_identity(ln.strip())]


def launch_env(keys, **extra) -> dict:
    env = {**lib.make_env(keys), **extra}
    del env["BELLA_AGE_KEY"]
    return env


def launch_proc(args: list[str], env: dict, raw: str, script=lib.BELLA / "launch.py") -> subprocess.Popen:
    """launch.py with the blob typed at its prompt on a terminal: stdin is a pty, as the operator's, so getpass reads it
    with echo off (launch.py refuses a pipe). The pty's master is closed when the process is reaped."""
    import pty

    master, slave = pty.openpty()
    proc = subprocess.Popen([sys.executable, str(script), *args], env=env, stdin=slave,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    os.close(slave)
    # Type only once the prompt is up: getpass turns echo off with TCSAFLUSH, which drops typed-ahead input. A child
    # that never prompts (it refused first) leaves echo on; after the deadline the line is written anyway.
    import termios

    deadline = time.monotonic() + lib.T(60)
    while time.monotonic() < deadline and proc.poll() is None and termios.tcgetattr(master)[3] & termios.ECHO:
        time.sleep(0.01)
    if proc.poll() is None:
        os.write(master, (raw + "\n").encode())
    proc._pty_master = master  # kept open until the test ends: closing it early hangs up the child's stdin
    return proc


class KeyWatch:
    """Polls <shm>/clara-<job>/job.key and records the modes of the key and its dir while it exists."""

    def __init__(self, keys) -> None:
        self.keys, self.seen = keys, []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                st, dst = os.lstat(self.keys.keyfile), os.lstat(self.keys.job_dir)
                self.seen.append((stat.S_IMODE(st.st_mode), stat.S_ISREG(st.st_mode),
                                  stat.S_IMODE(dst.st_mode), stat.S_ISDIR(dst.st_mode)))
            except OSError:
                pass
            self._stop.wait(0.005)

    def stop(self) -> list:
        self._stop.set()
        self._t.join()
        return self.seen


def assert_key_was_private_and_is_gone(keys, seen) -> None:
    assert seen, "the job key never appeared in tmpfs"
    assert set(seen) == {(0o600, True, 0o700, True)}, set(seen)
    assert not keys.job_dir.exists()


# --- emit_job_key.py ---------------------------------------------------------------------------


@pytest.mark.contract
def test_key_entry_emit_job_key_stdout_rule(keys, tmp_path):
    """emit_job_key.py prints the job-key part only to a terminal. A pipe or a file on stdout is
    refused (exit 2) before any key is made; --out PATH writes a new 0600 file and refuses an
    existing one."""
    wrapped = tmp_path / "wrapped"
    # Terminal: printed.
    rc, shown = run_pty(emit_args(keys, tmp_path, "tty"))
    assert rc == 0, shown
    assert len(identity_lines(shown)) == 1 and (wrapped / "job-tty.key.age").is_file()
    # Pipe and file: refused, nothing made.
    r = subprocess.run(emit_args(keys, tmp_path, "pipe"), capture_output=True, text=True, timeout=lib.T(60),
                       start_new_session=True)
    assert r.returncode == 2 and r.stdout == "" and "--out" in r.stderr, r.stderr
    f = tmp_path / "stdout.txt"
    with open(f, "w") as fh:
        r = subprocess.run(emit_args(keys, tmp_path, "file"), stdout=fh, stderr=subprocess.PIPE, text=True,
                           timeout=lib.T(60))
    assert r.returncode == 2 and f.read_text() == "" and "--out" in r.stderr
    assert sorted(p.name for p in wrapped.iterdir()) == ["job-tty.key.age"]
    # --out: a new 0600 file, nothing on stdout; the wrapped copy opens with the operator identity.
    out = tmp_path / "out.part"
    r = subprocess.run([*emit_args(keys, tmp_path, "o1"), "--out", str(out)], capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.returncode == 0 and r.stdout == "", r.stderr
    assert stat.S_IMODE(os.lstat(out).st_mode) == 0o600
    ident = blob.read_job_key(out.read_text())
    assert ident not in r.stderr
    assert pyrage.decrypt((wrapped / "job-o1.key.age").read_bytes(), [keys.operator]).decode().strip() == ident
    # --out on an existing file: refused, file untouched, no key made.
    before = out.read_bytes()
    r = subprocess.run([*emit_args(keys, tmp_path, "o2"), "--out", str(out)], capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.returncode == 2 and "must not exist" in r.stderr and r.stdout == ""
    assert out.read_bytes() == before and not (wrapped / "job-o2.key.age").exists()
    # --out through a planted symlink: refused, the target untouched.
    target = tmp_path / "target"
    target.write_text("x")
    link = tmp_path / "link.part"
    link.symlink_to(target)
    r = subprocess.run([*emit_args(keys, tmp_path, "o3"), "--out", str(link)], capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.returncode == 2 and target.read_text() == "x"


@pytest.mark.contract
def test_key_entry_emit_job_key_keeps_the_key_wrapped_at_rest(keys, tmp_path):
    """emit_job_key.py writes the job identity only wrapped to the operator recipient and emits the
    job-key part; it refuses a placeholder recipient and an existing job."""
    part, ident = emit(keys, tmp_path)
    wrapped = tmp_path / "wrapped" / "job-j1.key.age"
    assert [p.name for p in wrapped.parent.iterdir()] == ["job-j1.key.age"]
    assert ident.encode() not in wrapped.read_bytes()
    assert pyrage.decrypt(wrapped.read_bytes(), [keys.operator]).decode().strip() == ident
    assert str(x25519.Identity.from_str(ident).to_public()) in part
    placeholder = tmp_path / "placeholder.txt"
    placeholder.write_text("# not set\nPLACEHOLDER\n")
    for recipient, job in ((placeholder, "j2"), (keys.recipient_file, "j1")):
        r = subprocess.run([sys.executable, str(EMIT), job, "--recipient", str(recipient), "--wrapped-dir",
                            str(tmp_path / "wrapped"), "--out", str(tmp_path / f"{job}-again.part")],
                           capture_output=True, text=True, timeout=lib.T(60))
        assert r.returncode == 2 and r.stdout == "", r.stderr
        assert not (tmp_path / f"{job}-again.part").exists()
    assert sorted(p.name for p in wrapped.parent.iterdir()) == ["job-j1.key.age"]


# --- make_blob.py and the decoder ----------------------------------------------------------------


@pytest.mark.contract
def test_key_entry_blob_round_trip(keys, tmp_path, monkeypatch):
    """emit_job_key.py (the operator host) -> job-key file -> make_blob.py (operator, token at a hidden prompt) ->
    launch.py's key entry, at its own hidden prompt, gives back the same job key and token."""
    import getpass

    part, ident = emit(keys, tmp_path)
    keyfile = tmp_path / "job.key"
    keyfile.write_text(part)
    tok = token()
    rc, shown = run_pty([sys.executable, str(MAKE_BLOB), str(keyfile)], tok)
    assert rc == 0, shown
    assert tok not in shown and ident not in shown  # the prompt does not echo; the blob is encoded
    lines = [ln.strip() for ln in shown.splitlines() if ln.strip() and "HF token" not in ln]
    assert lines[0].startswith("make_blob: sha256 make_blob.py "), shown  # keygen provenance, always first
    lines = lines[1:]
    assert len(lines) == 1, shown
    prompts = []
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": prompts.append(prompt) or lines[0] + "\n")
    monkeypatch.setattr(launch, "masked_prompt", lambda: True)  # the format round trip; the guard has its own test
    secrets, why = launch.read_secrets({"BELLA_JOB": "j1"})
    assert why is None and prompts == ["secrets blob: "]
    assert (secrets.job_key, secrets.hf_token) == (ident, tok)
    assert ident not in repr(secrets) and tok not in str(secrets)
    assert blob.decode(blob.encode(ident, tok)).hf_token == tok


@pytest.mark.contract
def test_key_entry_make_blob_refuses_file_or_pipe_stdout(keys, tmp_path):
    part, ident = emit(keys, tmp_path)
    keyfile = tmp_path / "job.key"
    keyfile.write_text(part)
    tok = token()
    # Pipe and file: refused before the prompt, nothing printed on stdout.
    r = subprocess.run([sys.executable, str(MAKE_BLOB), str(keyfile)], input=tok + "\n", capture_output=True,
                       text=True, timeout=lib.T(60), start_new_session=True)
    assert r.returncode == 2 and r.stdout == "" and "--force" in r.stderr, r.stderr
    out = tmp_path / "blob.txt"
    with open(out, "w") as fh:
        r = subprocess.run([sys.executable, str(MAKE_BLOB), str(keyfile)], stdout=fh, stderr=subprocess.PIPE,
                           input=tok + "\n", text=True, timeout=lib.T(60), start_new_session=True)
    assert r.returncode == 2 and out.read_text() == ""
    # --force: printed to the pipe (no terminal: getpass falls back to stdin).
    r = subprocess.run([sys.executable, str(MAKE_BLOB), str(keyfile), "--force"], input=tok + "\n",
                       capture_output=True, text=True, timeout=lib.T(60), start_new_session=True)
    assert r.returncode == 0, r.stderr
    s = blob.decode(r.stdout)
    assert (s.job_key, s.hf_token) == (ident, tok)
    # On a terminal: an empty token or a key file without an identity is refused, naming no secret.
    rc, shown = run_pty([sys.executable, str(MAKE_BLOB), str(keyfile)], "")
    assert rc == 2 and "empty HF token" in shown
    keyfile.write_text(f"# public key: {x25519.Identity.generate().to_public()}\n")
    rc, shown = run_pty([sys.executable, str(MAKE_BLOB), str(keyfile)], tok)
    assert rc == 2 and "exactly one age X25519 identity" in shown and tok not in shown


def malformed(ident: str = "", tok: str = "") -> dict[str, tuple[str, str]]:
    """case -> (blob, what the refusal must name), holding the given job key and token."""
    ident, tok = ident or str(x25519.Identity.generate()), tok or token()
    good = {"version": 1, "job_key": ident, "hf_token": tok}
    return {
        "bad-base64": ("@@not*base64@@" + tok, "not base64"),
        "bad-padding": (b64(good)[:-2] + "=", "not base64"),
        "bad-json": (b64('{"version": 1, "job_key": "' + ident + '", '), "not JSON"),
        "not-utf8": (base64.b64encode(b"\xff\xfe" + tok.encode()).decode(), "not JSON"),
        "not-object": (b64([1, ident, tok]), "not a JSON object"),
        "duplicate-field": (b64(f'{{"version": 1, "job_key": "{ident}", "job_key": "{ident}", "hf_token": "{tok}"}}'),
                            "duplicate field"),
        "wrong-version": (b64({**good, "version": 2}), "unsupported blob version"),
        "string-version": (b64({**good, "version": "1"}), "unsupported blob version"),
        "bool-version": (b64({**good, "version": True}), "unsupported blob version"),
        "missing-version": (b64({k: v for k, v in good.items() if k != "version"}), "missing field(s): version"),
        "missing-job-key": (b64({k: v for k, v in good.items() if k != "job_key"}), "missing field(s): job_key"),
        "missing-token": (b64({k: v for k, v in good.items() if k != "hf_token"}), "missing field(s): hf_token"),
        "extra-field": (b64({**good, "note": tok}), "1 unexpected field(s)"),
        "job-key-recipient": (b64({**good, "job_key": str(x25519.Identity.generate().to_public())}),
                              "job_key is not an age X25519 identity"),
        "job-key-truncated": (b64({**good, "job_key": ident[:-1]}), "job_key is not an age X25519 identity"),
        "job-key-bad-checksum": (b64({**good, "job_key": ident[:-1] + ("Q" if ident[-1] != "Q" else "P")}),
                                 "job_key is not an age X25519 identity"),
        "job-key-number": (b64({**good, "job_key": 7}), "job_key is not an age X25519 identity"),
        "empty-token": (b64({**good, "hf_token": ""}), "empty HF token"),
        "token-not-string": (b64({**good, "hf_token": None}), "hf_token is not a string"),
        "empty-blob": ("", "not JSON"),
    }


CASES = sorted(malformed())


def leaked(text: str, secret: str) -> bool:
    """Any 8-character piece of `secret` in `text`."""
    return any(secret[i:i + 8] in text for i in range(0, max(1, len(secret) - 7)))


@pytest.mark.contract
@pytest.mark.parametrize("case", CASES)
def test_key_entry_malformed_blob_exits_5_without_echo(keys, tmp_path, case):
    """Every malformed blob typed at launch.py's prompt: exit 5 before the session lib, any stage,
    any key file or any run dir, naming the problem; no 8-character piece of the blob, its decoded
    body or any secret in it shows up in the output."""
    ident, tok = str(x25519.Identity.generate()), token()
    raw, want = malformed(ident, tok)[case]
    with pytest.raises(blob.BlobError, match=want.replace("(", r"\(").replace(")", r"\)")):
        blob.decode(raw)
    out = tmp_path / "out"
    env = launch_env(keys, CLARA_OUT=str(out))
    proc = launch_proc(["report", "--dry-run", ASSISTANT, "--secrets", "--setup"], env, raw)
    text = proc.stdout.read()
    assert proc.wait(timeout=lib.T(60)) == 5, text
    assert f"secrets blob refused: {want}" in text, text
    for secret in (raw, ident, tok):
        assert not (secret and leaked(text, secret)), (case, text)
    assert not out.exists() and not keys.job_dir.exists()
    assert not (keys.root / "home" / ".cache").exists()  # --setup never ran


def test_key_entry_no_blob_entered_exits_5(keys, tmp_path):
    """At the prompt on a terminal, end of input (Ctrl-D) with nothing typed: exit 5, nothing read. With no terminal at
    all (stdin from /dev/null), the prompt is refused before reading."""
    proc = launch_proc(["report", "--dry-run", ASSISTANT, "--secrets"], launch_env(keys), "\x04")
    out = proc.stdout.read()
    proc.wait(timeout=lib.T(60))
    assert proc.returncode == 5 and "secrets blob refused: no secrets blob entered" in out, out
    proc = subprocess.run([sys.executable, str(lib.BELLA / "launch.py"), "report", "--dry-run", ASSISTANT, "--secrets"],
                          env=launch_env(keys), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=lib.T(60), start_new_session=True)
    assert proc.returncode == 5 and "needs the notebook or a terminal" in proc.stderr, proc.stderr


def test_key_entry_blob_needs_its_job(keys):
    assert launch.read_secrets({}) == (None, "--secrets needs BELLA_JOB; the job key belongs to one job")


# --- placing the key, handing the token, wiping --------------------------------------------------


@pytest.mark.contract
def test_key_entry_places_key_on_tmpfs_and_token_on_a_pipe(keys, monkeypatch):
    """A good blob: the job key is written only to <shm>/clara-<job>/job.key (0600 in a 0700 dir)
    while run.sh runs; the token reaches run.sh only as a pipe it inherits (the environment holds
    its fd number, never the token); the job dir is wiped when run.sh is done. key_entry is the one
    swappable function: replacing it replaces the mechanism."""
    ident, tok = str(keys.job), token()
    monkeypatch.delenv("BELLA_RECIPIENT_FILE")
    monkeypatch.setattr(launch, "key_entry", lambda: blob.decode(blob.encode(ident, tok)))
    seen = {}

    def relay(cmd, interval=launch.INTERVAL, env=None, pass_fds=()):
        st = os.lstat(keys.keyfile)
        fd = int(env[crypto.TOKEN_FD_VAR])
        seen.update(env=dict(env), key=keys.keyfile.read_text(), mode=stat.S_IMODE(st.st_mode),
                    dir_mode=stat.S_IMODE(os.lstat(keys.job_dir).st_mode), pass_fds=pass_fds,
                    fifo=stat.S_ISFIFO(os.fstat(fd).st_mode), piped=os.read(fd, 4096).decode(),
                    lock=os.readlink(f"/proc/self/fd/{pass_fds[-1]}"))
        return 0

    monkeypatch.setattr(launch, "relay", relay)
    assert launch.main(["report", "--dry-run", ASSISTANT, "--secrets"]) == 0
    assert seen["key"] == ident + "\n" and seen["mode"] == 0o600 and seen["dir_mode"] == 0o700
    # The token pipe, then the launch lock run.sh holds for the run's life (test_reaper.py).
    assert seen["fifo"] and seen["pass_fds"][0] == int(seen["env"][crypto.TOKEN_FD_VAR])
    assert len(seen["pass_fds"]) == 2 and seen["lock"] == str(keys.shm / launch.LOCK_NAME)
    assert seen["piped"] == tok
    assert "--secrets" not in seen["env"].values() and not any(tok in v or ident in v for v in seen["env"].values())
    assert "HF_TOKEN" not in seen["env"] and "BELLA_SECRETS" not in seen["env"]
    assert not keys.job_dir.exists()

    def failing(cmd, interval=launch.INTERVAL, env=None, pass_fds=()):
        assert keys.keyfile.exists()
        raise RuntimeError("relay broke")

    monkeypatch.setattr(launch, "relay", failing)
    with pytest.raises(RuntimeError):
        launch.main(["report", "--dry-run", ASSISTANT, "--secrets"])
    assert not keys.job_dir.exists()


@pytest.mark.contract
def test_key_entry_job_key_wiped_on_normal_exit(keys, tmp_path):
    """Through launch.py: the job key is 0600 in a 0700 dir while the run lasts, and gone after a
    clean exit."""
    ident, tok = str(keys.job), token()
    watch = KeyWatch(keys)
    proc = launch_proc(["report", "--dry-run", ASSISTANT, "--secrets"], launch_env(keys), blob.encode(ident, tok))
    text = proc.stdout.read()
    rc = proc.wait(timeout=lib.T(600))
    assert rc == 0, text
    assert_key_was_private_and_is_gone(keys, watch.stop())


@pytest.mark.contract
def test_key_entry_job_key_wiped_when_run_sh_fails(keys, tmp_path):
    """A real run whose contract suite fails (run.sh exit 3): the key was in place, private, and is
    gone afterwards."""
    from test_runsh_gate import probe_bundle

    _, env, bundle = probe_bundle(keys, tmp_path)  # a failing suite
    del env["BELLA_AGE_KEY"]
    watch = KeyWatch(keys)
    proc = launch_proc(["report", ASSISTANT, "--secrets"], env, blob.encode(str(keys.job), token()),
                       script=bundle / "launch.py")
    text = proc.stdout.read()
    assert proc.wait(timeout=lib.T(600)) == 3 and "contract suite failed" in text, text
    assert_key_was_private_and_is_gone(keys, watch.stop())


@pytest.mark.contract
def test_key_entry_job_key_wiped_when_run_sh_fails_in_a_bundle_with_an_evalpack(keys, tmp_path):
    """The same through a real-run copy that carries evalpack/ and its record, as every cut does: the bundle check
    passes, the probe suite fails (exit 3, refuse:contract-suite, never an evalpack mismatch) and the key is gone."""
    from test_runsh_gate import probe_bundle

    _, env, bundle = probe_bundle(keys, tmp_path)
    lib.stamp_bundle(bundle, evalpack=lib.plant_evalpack(bundle))
    assert gate.bundle_problems(bundle) == []
    del env["BELLA_AGE_KEY"]
    watch = KeyWatch(keys)
    proc = launch_proc(["report", ASSISTANT, "--secrets"], env, blob.encode(str(keys.job), token()),
                       script=bundle / "launch.py")
    text = proc.stdout.read()
    assert proc.wait(timeout=lib.T(600)) == 3 and "contract suite failed" in text, text
    assert f"bundle {gate.EVALPACK}" not in text and "records no evalpack" not in text, text
    assert_key_was_private_and_is_gone(keys, watch.stop())


@pytest.mark.contract
def test_key_entry_job_key_wiped_on_sigterm_to_launcher(keys, tmp_path):
    """Session stop: SIGTERM to launch.py mid-lora. It forwards to run.sh, which checkpoints and
    wipes, and wipes the job dir itself; lora ran under crypto.py job, the reader of the token pipe."""
    watch = KeyWatch(keys)
    proc = launch_proc(["lora", "--dry-run", ASSISTANT, "--secrets"], launch_env(keys),
                       blob.encode(str(keys.job), token()))
    procs = lib.ProcWatch(proc.pid)
    lines, deadline = [], time.monotonic() + lib.T(300)
    while time.monotonic() < deadline:
        ln = proc.stdout.readline()
        assert ln, "\n".join(lines)
        lines.append(ln)
        if "step 3" in ln or "hb lora" in ln:
            break
    assert watch.seen, "\n".join(lines)
    proc.send_signal(signal.SIGTERM)
    lines += proc.stdout.readlines()
    proc.wait(timeout=lib.T(120))
    argv = procs.stop()
    assert_key_was_private_and_is_gone(keys, watch.stop())
    lora = [a for a in argv.values() if b"lora_smoke.py\0--dry-run" in a and b"check-job" not in a]
    assert lora and all(b"crypto.py\0job\0" in a for a in lora), lora


# --- the token and the blob never in an argv or an environment ------------------------------------


def _pre_exec_fork(env: bytes, parent_env: bytes | None) -> bool:
    """A fork of the launcher caught before its exec: environ byte for byte the launcher's, and the
    only BELLA_SECRETS entry in it the harness's literal marker `BELLA_SECRETS=x`."""
    if parent_env is None or env != parent_env:
        return False
    entries = [e for e in env.split(b"\0") if e.startswith(b"BELLA_SECRETS")]
    return entries == [b"BELLA_SECRETS=x"]


def no_secret_in_procs(watch: lib.ProcWatch, secrets: list[str], parent_env: bytes | None = None) -> list[str]:
    """Where a secret or BELLA_SECRETS shows up. A process whose environ is byte for byte
    `parent_env` is a fork of the launcher caught before its exec (Linux shows the parent's
    environment until then), not a process the launcher handed an environment to: only the secrets
    are checked there."""
    found = []
    for pid, argv in watch.argv.items():
        env = watch.environ.get(pid, b"")
        for s in secrets:
            if s.encode() in argv:
                found.append(f"cmdline of {pid}: {argv[:80]!r}")
            if s.encode() in env:
                found.append(f"environ of {pid}: {argv[:80]!r}")
        if (b"BELLA_SECRETS" in env and not _pre_exec_fork(env, parent_env)) or b"BELLA_SECRETS" in argv:
            found.append(f"BELLA_SECRETS in {pid}: {argv[:80]!r}")
    return found


@pytest.mark.contract
def test_key_entry_token_in_no_cmdline_or_environ_of_a_real_run(keys, tmp_path):
    """A real run through launch.py with a pasted blob: no process it starts (run.sh's re-exec under
    env -i, the gate, pytest, node_check, preflight, the redact filters) has the token, the job key
    or the blob in /proc/<pid>/cmdline or /proc/<pid>/environ, nor any BELLA_SECRETS; run.sh got
    the token pipe's fd number."""
    from test_runsh_gate import probe_bundle

    _, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    del env["BELLA_AGE_KEY"]
    ident, tok = str(keys.job), token()
    raw = blob.encode(ident, tok)
    proc = launch_proc(["report", ASSISTANT, "--secrets"], {**env, "BELLA_SECRETS": "x"}, raw,
                       script=bundle / "launch.py")
    watch = lib.ProcWatch(proc.pid, period=0.005)
    text = proc.stdout.read()
    proc.wait(timeout=lib.T(600))
    watch.stop()
    assert "gate: contract suite passed" in text, text
    assert tok not in text and ident not in text and raw not in text
    # launch.py itself: its own environ is the caller's, BELLA_SECRETS="x" included.
    watch.argv.pop(proc.pid, None)
    launcher_env = watch.environ.pop(proc.pid, None)
    assert launcher_env is not None and b"BELLA_SECRETS=x" in launcher_env.split(b"\0")
    assert len(watch.argv) > 5, watch.argv
    assert no_secret_in_procs(watch, [tok, ident, raw], launcher_env) == []
    fds = [e for e in watch.environ.values() if b"\0BELLA_HF_TOKEN_FD=" in b"\0" + e]
    assert fds, "run.sh never got the token pipe"


@pytest.mark.contract
def test_key_entry_job_reads_token_pipe_once_into_memory_only(keys, tmp_path):
    """crypto.py job: the job reads the pipe once and closes it; the token is where hub.py reads it
    (os.environ) but in neither /proc/self/environ nor the environ or cmdline of a process the job
    starts."""
    tok = token()
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import os, subprocess, sys\n"
        "tok = os.environ['HF_TOKEN']\n"
        "fd = int(sys.argv[1])\n"
        "try:\n"
        "    os.fstat(fd)\n"
        "    closed = False\n"
        "except OSError:\n"
        "    closed = True\n"
        "own = open('/proc/self/environ', 'rb').read()\n"
        "child = subprocess.run([sys.executable, '-c', 'import sys; sys.stdout.buffer.write("
        "open(\"/proc/self/environ\", \"rb\").read() + b\"|\" + open(\"/proc/self/cmdline\", \"rb\").read())'],"
        " capture_output=True).stdout\n"
        "print(len(tok), closed, tok.encode() in own, tok.encode() in child, 'BELLA_HF_TOKEN_FD' in os.environ)\n")
    r, w = os.pipe()
    os.write(w, tok.encode())
    os.close(w)
    env = {k: v for k, v in lib.make_env(keys).items() if k not in ("HF_TOKEN", "BELLA_AGE_KEY")}
    env[crypto.TOKEN_FD_VAR] = str(r)
    out = subprocess.run([sys.executable, str(lib.BELLA / "crypto.py"), "job", str(probe), str(r)], env=env,
                         pass_fds=(r,), capture_output=True, text=True, timeout=lib.T(60))
    os.close(r)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [str(len(tok)), "True", "False", "False", "False"], out.stdout
    # Not a pipe, or no number: refused before the job runs.
    env[crypto.TOKEN_FD_VAR] = "1"
    bad = subprocess.run([sys.executable, str(lib.BELLA / "crypto.py"), "job", str(probe), "1"], env=env,
                         capture_output=True, text=True, timeout=lib.T(60))
    assert bad.returncode == 2 and "not a file descriptor number" in bad.stderr


@pytest.mark.contract
def test_key_entry_lora_gets_token_from_pipe_for_the_hub(keys, tmp_path):
    """lora_smoke.py under crypto.py job pushes to the (fake) hub with the piped token, which the
    fake HfApi checks; no process has the token in its cmdline or environ."""
    tok = token()
    site = tmp_path / "fake-hf-site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(lib.FAKE_HF_SITECUSTOMIZE)
    env = {k: v for k, v in lib.make_env(keys).items() if k != "HF_TOKEN"}
    env.update(PYTHONPATH=str(site), FAKE_HF_DIR=str(tmp_path / "fake-hf"))
    r, w = os.pipe()
    os.write(w, tok.encode())
    os.close(w)
    env[crypto.TOKEN_FD_VAR] = str(r)
    cmd = lib.lora_cmd(tmp_path / "out", "--hub", "org/repo")
    cmd[1:1] = [str(lib.BELLA / "crypto.py"), "job"]
    proc = subprocess.Popen(cmd, env=env, pass_fds=(r,), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    os.close(r)
    watch = lib.ProcWatch(proc.pid, period=0.005)
    text = proc.stdout.read()
    rc = proc.wait(timeout=lib.T(300))
    watch.stop()
    assert rc == 0, text
    assert list((tmp_path / "fake-hf").rglob("*.age")), text
    assert tok not in text
    assert no_secret_in_procs(watch, [tok]) == []


def test_secrets_prompt_refuses_without_a_terminal_or_kernel(keys, monkeypatch, capsys):
    """No tty and no notebook kernel (a pipe, a file, a background shell): the launcher refuses with exit 5 before
    reading anything, so the blob is never read from a pipe or echoed."""
    import io

    read = []
    monkeypatch.setattr(sys, "stdin", io.StringIO("a blob nobody should read\n"))
    monkeypatch.setattr("getpass.getpass", lambda prompt="": read.append(prompt) or "")
    monkeypatch.setattr(launch, "key_entry", launch.operator_delivered)
    rc = launch.main(["report", "--dry-run", ASSISTANT, "--secrets"])
    assert rc == launch.BLOB_EXIT == 5 and read == []
    assert "needs the notebook or a terminal" in capsys.readouterr().err


def test_launcher_cell_holds_no_secret_plumbing():
    """The launcher cell only runs launch.py (in the kernel, so its panel reaches the browser): no getpass, no input,
    no BELLA_SECRETS, no shell command; it unpacks with tarfile's data filter. BELLA_SEALED, empty as shipped, is the
    only name in it that can carry a secret, and it reaches launch.main only as its sealed argument."""
    cell = "".join(json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())["cells"][0]["source"])
    assert "BELLA_SECRETS" not in cell and "getpass" not in cell and "input(" not in cell
    assert not [ln for ln in cell.splitlines() if ln.strip().startswith("!")]
    assert '_t.extractall(_local, filter="data")' in cell and 'os.remove("bella.tar.gz")' in cell
    assert ('launch.main(["lora", "--secrets", "--setup", "--assistant-disabled-confirmed", "--config", _config,\n'
            '                          "--max-minutes", "40"], sealed=BELLA_SEALED)') in cell
    secretish = re.compile(r"secret|seal|token|key|pass|cred|blob|ident", re.I)
    tree = ast.parse(cell)
    bound, sealed = set(), []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            bound.add(n.id)
        elif isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.slice, ast.Constant):
            bound.add(str(n.slice.value))
        elif isinstance(n, ast.alias):
            bound.add(n.asname or n.name)
        if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == ["BELLA_SEALED"]:
            sealed.append(n.value)
    assert {b for b in bound if secretish.search(b)} == {"BELLA_SEALED"}
    assert len(sealed) == 1 and ast.literal_eval(sealed[0]).strip() == ""
    uses = [n for n in ast.walk(tree)
            if isinstance(n, ast.Name) and n.id == "BELLA_SEALED" and isinstance(n.ctx, ast.Load)]
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and [(k.arg, getattr(k.value, "id", None)) for k in n.keywords] == [("sealed", "BELLA_SEALED")]]
    assert len(uses) == 1 and len(calls) == 1 and ast.unparse(calls[0].func) == "launch.main"


def test_launcher_cell_refuses_a_missing_config_before_importing_anything(tmp_path, monkeypatch):
    """The cell's own job guard, run as written with an empty HOME: no unpacked bundle means a clear SystemExit naming
    the job's config, before `import launch` or any stage; it never falls back to another job or a bare stage."""
    cell = "".join(json.loads((lib.BELLA / "bella-launcher.ipynb").read_text())["cells"][0]["source"])
    start = cell.index('_job = os.environ["BELLA_JOB"]')
    guard = cell[:cell.index("# launch.py runs in this kernel")]  # the job, the unpack (no tarball here), the guard
    assert start < cell.index("import launch") and "raise SystemExit" in guard[start:]
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BELLA_VENV_ROOT", str(lib.venv_root(tmp_path)))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        exec(compile(guard, "launcher-guard", "exec"), {})
    assert e.value.code == ("launcher: unknown job lora-gemma-2-2b-dolly: "
                            "no jobs/lora-gemma-2-2b-dolly.toml in the bundle")
    jobs = lib.venv_root(tmp_path) / f"clara-{os.getuid()}" / "bella" / "jobs"  # the bundle on local disk
    jobs.mkdir(parents=True)
    (jobs / "lora-gemma-2-2b-dolly.toml").write_text("")
    exec(compile(guard, "launcher-guard", "exec"), {})  # present: passes


def test_launcher_cell_runs_the_gemma_2b_job_config():
    """The gemma-2-2b job config the launcher picks by name runs the lora stage on that model inside the unpacked,
    verified bundle (not the CPU smoke job a bare stage would run), in 40-min chunks."""
    import lora

    cfg = lora.load_config(lib.BELLA / "jobs" / "lora-gemma-2-2b-dolly.toml")
    assert cfg["model"]["id"] == "google/gemma-2-2b" and cfg["job"]["allowed_models"] == ["google/gemma-2-2b"]
    assert cfg["job"]["name"] == "lora-gemma-2-2b-dolly" and cfg["checkpoint"]["chunk_minutes"] == 40


class _Watch:
    def __init__(self, procs: dict[int, tuple[bytes, bytes]]):
        self.argv = {pid: a for pid, (a, _) in procs.items()}
        self.environ = {pid: e for pid, (_, e) in procs.items()}


def test_marker_exemption_flags_any_other_bella_secrets_value():
    for value in (b"y", b"x2", b"", b"not-the-marker"):
        env = b"PATH=/usr/bin\0BELLA_SECRETS=" + value + b"\0"
        found = no_secret_in_procs(_Watch({7: (b"bash\0run.sh", env)}), [], parent_env=env)
        assert found and "BELLA_SECRETS in 7" in found[0], (value, found)
    marker = b"PATH=/usr/bin\0BELLA_SECRETS=x\0"
    assert no_secret_in_procs(_Watch({7: (b"bash\0run.sh", marker)}), [], parent_env=marker) == []
    child = b"PATH=/usr/bin\0BELLA_SECRETS=x\0EXTRA=1\0"
    assert no_secret_in_procs(_Watch({8: (b"python3", child)}), [], parent_env=marker), "only a byte-identical fork is exempt"


def test_marker_exemption_never_hides_a_secret():
    tok, ident, raw = "hf_" + "Ab3" * 12, str(x25519.Identity.generate()), "eyJqb2Jfa2V5Ijoi"
    for secret in (tok, ident, raw):
        env = b"PATH=/usr/bin\0BELLA_SECRETS=x\0LEAK=" + secret.encode() + b"\0"
        found = no_secret_in_procs(_Watch({9: (b"bash\0run.sh", env)}), [tok, ident, raw], parent_env=env)
        assert any("environ of 9" in f for f in found), (secret[:4], found)
        argv = b"bash\0run.sh\0--x=" + secret.encode()
        found = no_secret_in_procs(_Watch({9: (argv, env)}), [tok, ident, raw], parent_env=env)
        assert any("cmdline of 9" in f for f in found), (secret[:4], found)


def test_key_entry_blob_round_trip_through_the_panel(keys, tmp_path, monkeypatch):
    """emit_job_key.py -> make_blob.py -> the panel of a kernel: the comm message decodes the same job key and token
    in the kernel, and the next launch of that job takes them, once. The blob reaches no status text, comm reply or
    display."""
    import IPython.display

    part, ident = emit(keys, tmp_path)
    keyfile = tmp_path / "job.key"
    keyfile.write_text(part)
    tok = token()
    rc, shown = run_pty([sys.executable, str(MAKE_BLOB), str(keyfile)], tok)
    assert rc == 0, shown
    raw = [ln.strip() for ln in shown.splitlines() if ln.strip() and "HF token" not in ln][1]
    displayed, targets, sent = [], {}, []
    kernel = types.SimpleNamespace(log=None, session=None,
                                   comm_manager=types.SimpleNamespace(register_target=targets.__setitem__))
    monkeypatch.setattr(IPython.display, "display", lambda obj, raw=False: displayed.append(obj))
    monkeypatch.setattr(launch, "_kernel", lambda: kernel)
    monkeypatch.setattr(launch, "kernel_id", lambda: "0f8e6b52-9c1d-4a7e-b3f0-2d5c8a9e1b47")
    monkeypatch.setattr(launch, "_PANEL", launch.Panel())
    monkeypatch.setattr(launch, "_LOG", [])
    monkeypatch.setattr(launch, "_HELD", {})
    monkeypatch.setattr("getpass.getpass", lambda prompt="": pytest.fail("getpass in a kernel"))
    monkeypatch.setenv("BELLA_JOB", "j1")
    with pytest.raises(launch.EntryPending):
        launch.operator_delivered()
    assert launch._open_panel(kernel) is None
    handlers = {}
    comm = types.SimpleNamespace(send=lambda data: sent.append(json.dumps(data)), on_msg=lambda cb: handlers.update(
        msg=cb), on_close=lambda cb: handlers.update(close=cb))
    targets["bella_launch"](comm, {"content": {"data": {}}})
    handlers["msg"]({"content": {"comm_id": "c", "data": {"blob": raw}}})
    assert json.loads(sent[-1]) == {"status": "held: secrets in kernel memory for j1; run the cell again"}
    for text in (*sent, json.dumps(displayed)):
        assert raw not in text and tok not in text and ident not in text
    secrets = launch.operator_delivered()
    assert (secrets.job_key, secrets.hf_token) == (ident, tok)
    with pytest.raises(launch.EntryPending):  # used once
        launch.operator_delivered()
