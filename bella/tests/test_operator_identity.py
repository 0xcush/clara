"""Operator-side job keys: make_blob.py new-job generates the per-job age X25519 identity on the
operator's machine (pure-Python RFC 7748, not constant-time, never on the node), writes it 0600 in a
0700 dir without ever overwriting, and prints its recipient and key id; the blob it prints is the
one launch.py decodes. Recipient strings are validated by keys/blob.py, and a job recipient recorded
in the bundle (keys/jobs/<job>.recipient) refuses a blob for another job with exit 8.

make_blob is loaded per test, never at collection: the node collects this file for `-m contract`
and must not import it."""

import ast
import hashlib
import importlib.util
import os
import pty
import re
import select
import stat
import subprocess
import sys
import time

import pyrage
import pytest
from pyrage import x25519

import bella_testlib as lib
import crypto
import launch
from keys import blob

MAKE_BLOB = lib.BELLA / "keys" / "make_blob.py"
ASSISTANT = "--assistant-disabled-confirmed"

# RFC 7748 section 5.2, as published in pyca/cryptography 50.0.2: vectors/cryptography_vectors/
# asymmetric/X25519/rfc7748.txt and tests/hazmat/primitives/test_x25519.py (1,000 iterations).
RFC7748_VECTORS = [
    ("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4",
     "e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c",
     "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"),
    ("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d",
     "e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493",
     "95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957"),
]
RFC7748_ITERATED = {
    1: "422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079",
    1000: "684cf59ba83309552800ef566f2f4d3c1c3887c49360e3875f2eb94d99532c51",
}


@pytest.fixture
def mb():
    spec = importlib.util.spec_from_file_location("make_blob_under_test", MAKE_BLOB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def token() -> str:
    import secrets

    return "hf_" + secrets.token_hex(17)


def op_env(home) -> dict:
    """The operator's machine: its own HOME, nothing of bella's in the environment."""
    return {"HOME": str(home), "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C"}


def new_job_cmd(job: str, *extra: str) -> list[str]:
    return [sys.executable, "-I", str(MAKE_BLOB), "new-job", job, *extra]


def run_pty(argv: list[str], env: dict, typed: str | None = None) -> tuple[int, str]:
    """argv on a pseudo-terminal, as the operator runs it; `typed` answers the hidden token prompt."""
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(argv[0], argv, env)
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
        if not sent and b"HF token" in out:
            os.write(fd, typed.encode() + b"\n")
            sent = True
    _, status = os.waitpid(pid, 0)
    os.close(fd)
    return os.waitstatus_to_exitcode(status), out.decode(errors="replace")


def field(text: str, name: str) -> str:
    vals = [ln.split(":", 1)[1].strip() for ln in text.splitlines() if ln.startswith(f"{name}:")]
    assert len(vals) == 1, text
    return vals[0]


def blob_lines(text: str) -> list[str]:
    out = []
    for ln in text.splitlines():
        try:
            blob.decode(ln)
        except blob.BlobError:
            continue
        out.append(ln.strip())
    return out


def mode(p) -> int:
    return stat.S_IMODE(os.lstat(p).st_mode)


# --- X25519 ---------------------------------------------------------------------------------


@pytest.mark.parametrize("scalar,u,out", RFC7748_VECTORS)
def test_x25519_rfc7748_vectors(mb, scalar, u, out):
    assert mb.x25519(bytes.fromhex(scalar), bytes.fromhex(u)).hex() == out


def test_x25519_rfc7748_iterated(mb):
    """k = u = 9; each step k, u = X25519(k, u), k."""
    k = u = mb.BASE_U
    for i in range(1, 1001):
        k, u = mb.x25519(k, u), k
        if i in RFC7748_ITERATED:
            assert k.hex() == RFC7748_ITERATED[i], i


def test_identity_is_a_valid_age_identity(mb):
    """pyrage parses the pure-Python identity and recipient and agrees on the public key; a file
    encrypted to the job and a test operator recipient opens with either identity alone."""
    ident, recipient = mb.new_identity()
    assert ident == ident.upper() and ident.startswith(blob.IDENTITY_HRP.upper() + "1")
    assert recipient.startswith("age1") and blob.is_identity(ident) and blob.is_recipient(recipient)
    job = x25519.Identity.from_str(ident)
    assert str(job.to_public()) == recipient
    assert str(x25519.Recipient.from_str(recipient)) == recipient
    assert mb.recipient_of(ident) == recipient
    operator_identity = x25519.Identity.generate()
    msg = os.urandom(4096)
    ct = pyrage.encrypt(msg, [x25519.Recipient.from_str(recipient), operator_identity.to_public()])
    assert pyrage.decrypt(ct, [job]) == msg
    assert pyrage.decrypt(ct, [operator_identity]) == msg
    with pytest.raises(pyrage.DecryptError):
        pyrage.decrypt(ct, [x25519.Identity.generate()])
    # And the other way: the encoder reproduces what age writes for a key it made.
    other = x25519.Identity.generate()
    assert mb.recipient_of(str(other)) == str(other.to_public())


def test_identities_are_fresh(mb):
    assert len({mb.new_identity()[0] for _ in range(8)}) == 8


# --- new-job ----------------------------------------------------------------------------------


def test_new_job_on_a_terminal(tmp_path, monkeypatch):
    """Key file 0600 in a 0700 dir made for it; recipient and key id shown; the blob holds that key
    and the typed token and round-trips through launch.py's decoder."""
    import getpass

    home = tmp_path / "home"
    home.mkdir()
    tok = token()
    rc, shown = run_pty(new_job_cmd("j1"), op_env(home), tok)
    assert rc == 0, shown
    keyfile = home / ".config" / "clara" / "jobs" / "j1.key"
    assert mode(keyfile) == 0o600 and stat.S_ISREG(os.lstat(keyfile).st_mode)
    assert mode(keyfile.parent) == 0o700
    ident = blob.read_job_key(keyfile.read_text())
    recipient = field(shown, "recipient")
    assert str(x25519.Identity.from_str(ident).to_public()) == recipient
    assert field(shown, "key id") == hashlib.sha256(recipient.encode()).hexdigest()[:16]
    assert tok not in shown and ident not in shown
    (raw,) = blob_lines(shown)
    prompts = []
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": prompts.append(prompt) or raw + "\n")
    monkeypatch.setattr(launch, "masked_prompt", lambda: True)  # in-process: pytest's stdin is no terminal
    secrets, why = launch.read_secrets({"BELLA_JOB": "j1"})
    assert why is None and prompts == ["secrets blob: "]
    assert (secrets.job_key, secrets.hf_token) == (ident, tok)


def test_new_job_refuses_a_reused_job(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    r = subprocess.run(new_job_cmd("j1", "--no-blob"), env=op_env(home), capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.returncode == 0, r.stderr
    keyfile = home / ".config" / "clara" / "jobs" / "j1.key"
    before = keyfile.read_bytes()
    for extra in ([], ["--no-blob"], ["--force"], ["--out", str(tmp_path / "elsewhere.key")]):
        r = subprocess.run(new_job_cmd("j1", *extra), env=op_env(home), input=token() + "\n", capture_output=True,
                           text=True, timeout=lib.T(60))
        assert r.returncode == 2 and "already has a key" in r.stderr and r.stdout == "", (extra, r.stderr)
    assert keyfile.read_bytes() == before and not (tmp_path / "elsewhere.key").exists()
    # --out to an existing file or a link is never written through.
    taken = tmp_path / "taken.key"
    taken.write_text("x")
    link = tmp_path / "link.key"
    link.symlink_to(tmp_path / "target")
    for out in (taken, link):
        r = subprocess.run(new_job_cmd("j2", "--no-blob", "--out", str(out)), env=op_env(home), capture_output=True,
                           text=True, timeout=lib.T(60))
        assert r.returncode == 2, r.stderr
    assert taken.read_text() == "x" and not (tmp_path / "target").exists()


def test_new_job_blob_only_to_a_terminal(tmp_path):
    """A pipe or a file on stdout gets the recipient and key id but not the blob, unless --force;
    the key is kept either way and the second form makes the blob from it."""
    home = tmp_path / "home"
    home.mkdir()
    tok = token()
    r = subprocess.run(new_job_cmd("p1"), env=op_env(home), input=tok + "\n", capture_output=True, text=True,
                       timeout=lib.T(60), start_new_session=True)
    assert r.returncode == 2 and "--force" in r.stderr, r.stderr
    assert blob_lines(r.stdout) == [] and blob.is_recipient(field(r.stdout, "recipient")) and field(r.stdout, "key id")
    keyfile = home / ".config" / "clara" / "jobs" / "p1.key"
    ident = blob.read_job_key(keyfile.read_text())
    assert ident not in r.stdout + r.stderr and tok not in r.stdout + r.stderr

    out = tmp_path / "out.txt"
    with open(out, "w") as fh:
        r = subprocess.run(new_job_cmd("f1"), env=op_env(home), stdout=fh, stderr=subprocess.PIPE,
                           input=tok + "\n", text=True, timeout=lib.T(60), start_new_session=True)
    assert r.returncode == 2 and blob_lines(out.read_text()) == []
    assert field(out.read_text(), "key id") == blob.key_id(field(out.read_text(), "recipient"))

    r = subprocess.run(new_job_cmd("f2", "--force"), env=op_env(home), input=tok + "\n", capture_output=True,
                       text=True, timeout=lib.T(60), start_new_session=True)
    assert r.returncode == 0, r.stderr
    (raw,) = blob_lines(r.stdout)
    s = blob.decode(raw)
    assert s.hf_token == tok and str(x25519.Identity.from_str(s.job_key).to_public()) == field(r.stdout, "recipient")

    # The second form, unchanged, on the key new-job kept.
    r = subprocess.run([sys.executable, "-I", str(MAKE_BLOB), str(keyfile), "--force"], env=op_env(home),
                       input=tok + "\n", capture_output=True, text=True, timeout=lib.T(60), start_new_session=True)
    assert r.returncode == 0, r.stderr
    assert (blob.decode(r.stdout).job_key, blob.decode(r.stdout).hf_token) == (ident, tok)


def test_new_job_no_blob_and_empty_token(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    r = subprocess.run(new_job_cmd("n1", "--no-blob"), env=op_env(home), capture_output=True, text=True,
                       timeout=lib.T(60), stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and "HF token" not in r.stdout + r.stderr, r.stderr
    assert blob.is_recipient(field(r.stdout, "recipient"))
    rc, shown = run_pty(new_job_cmd("n2"), op_env(home), "")
    assert rc == 2 and "empty HF token" in shown and "make_blob.py" in shown
    assert (home / ".config" / "clara" / "jobs" / "n2.key").is_file()


def test_new_job_key_dir_must_be_private(tmp_path):
    home = tmp_path / "home"
    (home / ".config" / "clara" / "jobs").mkdir(parents=True)
    os.chmod(home / ".config" / "clara" / "jobs", 0o755)
    r = subprocess.run(new_job_cmd("d1", "--no-blob"), env=op_env(home), capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.returncode == 2 and "0700" in r.stderr and r.stdout == ""
    assert list((home / ".config" / "clara" / "jobs").iterdir()) == []
    # --out into a new dir: made 0700, key 0600.
    out = tmp_path / "keys-here" / "d1.key"
    r = subprocess.run(new_job_cmd("d1", "--no-blob", "--out", str(out)), env=op_env(home), capture_output=True,
                       text=True, timeout=lib.T(60))
    assert r.returncode == 0, r.stderr
    assert mode(out) == 0o600 and mode(out.parent) == 0o700


def test_new_job_refuses_a_bad_job_name(tmp_path):
    for job in ("../x", ".hidden", "a/b", ""):
        r = subprocess.run(new_job_cmd(job, "--no-blob"), env=op_env(tmp_path), capture_output=True, text=True,
                           timeout=lib.T(60))
        assert r.returncode == 2, job
    assert not (tmp_path / ".config").exists()


LABEL = "not constant-time, operator machine only, never runs on the node"


def test_x25519_label():
    for rel in ("keys/make_blob.py", "keys/README.md", "THREAT_MODEL.md"):
        text = " ".join((lib.BELLA / rel).read_text().split())
        assert LABEL in text, rel


def test_help_names_new_job():
    r = subprocess.run([sys.executable, "-I", str(MAKE_BLOB), "--help"], capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.returncode == 0 and "new-job" in r.stdout and LABEL in " ".join(r.stdout.split())


# --- keygen provenance -----------------------------------------------------------------------

HASH_LINE = re.compile(r"^make_blob: sha256 make_blob\.py ([0-9a-f]{64}) blob\.py ([0-9a-f]{64})$", re.M)


def sha256_of(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_line(stderr: str) -> tuple[str, str]:
    (pair,) = HASH_LINE.findall(stderr)
    assert stderr.startswith("make_blob: sha256 "), stderr
    return pair


def keygen_copy(tmp_path, flip: str | None = None):
    """make_blob.py and blob.py copied side by side; `flip` names the file to change by one byte."""
    d = tmp_path / "keygen"
    d.mkdir()
    for name in ("make_blob.py", "blob.py"):
        raw = bytearray((lib.BELLA / "keys" / name).read_bytes())
        if name == flip:
            i = raw.index(b"Standard library only")  # in both docstrings: the copy still runs
            raw[i] = ord("s")
        (d / name).write_bytes(bytes(raw))
    return d / "make_blob.py"


def test_prints_the_hashes_of_the_files_loaded(tmp_path):
    for argv in (["--help"], ["new-job", "h1", "--no-blob"]):
        r = subprocess.run([sys.executable, "-I", str(MAKE_BLOB), *argv], env=op_env(tmp_path), capture_output=True,
                           text=True, timeout=lib.T(60))
        assert r.returncode == 0, r.stderr
        assert hash_line(r.stderr) == (sha256_of(MAKE_BLOB), sha256_of(lib.BELLA / "keys" / "blob.py"))
    # A copy prints its own bytes' hashes, not the repo's.
    copy = keygen_copy(tmp_path, flip="blob.py")
    r = subprocess.run([sys.executable, "-I", str(copy), "--help"], capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 0, r.stderr
    assert hash_line(r.stderr) == (sha256_of(copy), sha256_of(copy.parent / "blob.py"))
    assert sha256_of(copy.parent / "blob.py") != sha256_of(lib.BELLA / "keys" / "blob.py")


def test_self_check_with_the_right_pair_proceeds(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    pair = (sha256_of(MAKE_BLOB), sha256_of(lib.BELLA / "keys" / "blob.py"))
    r = subprocess.run(new_job_cmd("s1", "--no-blob", "--self-check", *pair), env=op_env(home),
                       capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 0, r.stderr
    assert hash_line(r.stderr) == pair and "self-check passed" in r.stderr
    assert blob.is_recipient(field(r.stdout, "recipient"))
    assert (home / ".config" / "clara" / "jobs" / "s1.key").is_file()
    # Upper-case hex and the option before the subcommand are the same check.
    r = subprocess.run([sys.executable, "-I", str(MAKE_BLOB), "--self-check", *(h.upper() for h in pair), "new-job",
                        "s2", "--no-blob"], env=op_env(home), capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("flip", ["make_blob.py", "blob.py"])
def test_self_check_refuses_a_changed_file(tmp_path, flip):
    """One byte of either file changed: exit 2 naming that file, before any key is made, read or prompted for."""
    pair = (sha256_of(MAKE_BLOB), sha256_of(lib.BELLA / "keys" / "blob.py"))
    copy = keygen_copy(tmp_path, flip=flip)
    other = "blob.py" if flip == "make_blob.py" else "make_blob.py"
    home = tmp_path / "home"
    home.mkdir()
    keyfile = tmp_path / "given.key"
    keyfile.write_text("# public key: x\n" + blob.encode_identity(os.urandom(32)) + "\n")
    keyfile.chmod(0o600)
    for argv in (["new-job", "c1"], ["new-job", "c1", "--no-blob"], ["new-job", "c1", "--force"], [str(keyfile)],
                 [str(keyfile), "--force"]):
        r = subprocess.run([sys.executable, "-I", str(copy), *argv, "--self-check", *pair], env=op_env(home),
                           input=token() + "\n", capture_output=True, text=True, timeout=lib.T(60))
        assert r.returncode == 2, (argv, r.stderr)
        assert f"make_blob: {flip} differs" in r.stderr and f"make_blob: {other} differs" not in r.stderr, r.stderr
        assert r.stdout == "" and "HF token" not in r.stderr, r.stderr
    assert not (home / ".config").exists()
    assert sorted(p.name for p in tmp_path.rglob("*.key")) == ["given.key"]


def test_self_check_refuses_a_malformed_hash(tmp_path):
    good = sha256_of(lib.BELLA / "keys" / "blob.py")
    for pair in (("abc", good), (good, "z" * 64), (good,)):
        r = subprocess.run(new_job_cmd("m1", "--no-blob", "--self-check", *pair), env=op_env(tmp_path),
                           capture_output=True, text=True, timeout=lib.T(60))
        assert r.returncode == 2 and r.stdout == "", (pair, r.stderr)
    assert not (tmp_path / ".config").exists()


# --- recipients -------------------------------------------------------------------------------


def test_parse_recipient(mb):
    _, good = mb.new_identity()
    assert len(blob.parse_recipient(good)) == 32
    assert blob.parse_recipient(f"  {good}\n") == blob.parse_recipient(good)
    committed = [ln for ln in (lib.BELLA / "keys" / "recipient.txt").read_text().splitlines()
                 if ln.strip() and not ln.startswith("#")]
    assert len(blob.parse_recipient(committed[0])) == 32

    data = blob.parse_recipient(good)
    cases = {
        "start with age1": blob.bech32_encode("agf", data),
        "Bech32": good[:-1] + ("q" if good[-1] != "q" else "p"),
        "an X25519 key is 32": blob.bech32_encode("age", data[:31]),
    }
    for why, bad in cases.items():
        with pytest.raises(blob.BlobError, match=why):
            blob.parse_recipient(bad)
    with pytest.raises(blob.BlobError, match="an X25519 key is 32"):
        blob.parse_recipient(blob.bech32_encode("age", data + b"\0"))
    with pytest.raises(blob.BlobError, match="start with age1"):
        blob.parse_recipient(mb.new_identity()[0])
    with pytest.raises(blob.BlobError, match="Bech32"):
        blob.parse_recipient(good[:10] + good[10:].upper())
    with pytest.raises(blob.BlobError, match="ASCII"):
        blob.parse_recipient(good + "é")


def test_bech32_encode_matches_age(mb):
    other = x25519.Identity.generate()
    d = blob.bech32_decode(str(other))
    assert blob.encode_identity(d[1]) == str(other)
    assert blob.bech32_decode(str(other.to_public()))[1] == blob.parse_recipient(str(other.to_public()))


# --- recorded job recipient --------------------------------------------------------------------


def record(bundle, job: str, recipient: str):
    p = bundle / "keys" / "jobs" / f"{job}.recipient"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"# {job}, from make_blob.py new-job\n{recipient}\n")
    return p


def test_recorded_recipient_matches_or_refuses(keys, tmp_path, monkeypatch):
    """install_job_key and load_job_identity accept the job's own identity and refuse another's;
    no record means no check; a malformed record is refused, never ignored."""
    monkeypatch.setattr(crypto, "JOB_RECIPIENT_DIR", tmp_path / "keys" / "jobs")
    job, other = str(keys.job), x25519.Identity.generate()
    monkeypatch.setenv("BELLA_AGE_KEY", job)

    assert crypto.recorded_job_recipient() is None
    crypto.install_job_key(str(other))
    assert str(crypto.load_job_identity().to_public()) == str(keys.job.to_public())

    rec = record(tmp_path, keys.job_name, str(keys.job.to_public()))
    crypto.install_job_key(job)
    assert str(crypto.load_job_identity().to_public()) == str(keys.job.to_public())
    rec.write_text(str(keys.job.to_public()).upper() + "\n")
    crypto.load_job_identity()

    record(tmp_path, keys.job_name, str(keys.job.to_public()))
    with pytest.raises(crypto.CryptoError, match="another job"):
        crypto.install_job_key(str(other))
    monkeypatch.setenv("BELLA_AGE_KEY", str(other))
    with pytest.raises(crypto.CryptoError, match="another job") as e:
        crypto.load_job_identity()
    assert blob.key_id(str(other.to_public())) in str(e.value)
    assert blob.key_id(str(keys.job.to_public())) in str(e.value)
    assert str(other) not in str(e.value)

    good = str(keys.job.to_public())
    for text, why in [(good[:-1] + ("q" if good[-1] != "q" else "p"), "Bech32"),
                      ("agf1" + good[4:], "start with age1"),
                      (blob.bech32_encode("age", b"\1" * 31), "32"),
                      (f"{good}\n{good}", "one recipient line"),
                      ("", "one recipient line")]:
        rec.write_text(text + "\n")
        with pytest.raises(crypto.CryptoError, match=why):
            crypto.load_job_identity()
    rec.unlink()
    rec.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(crypto.CryptoError, match="not a regular file"):
        crypto.recorded_job_recipient()


@pytest.mark.parametrize("pyrage_on_launcher", [True, False], ids=["venv-launcher", "image-launcher"])
def test_recorded_recipient_mismatch_exits_8(keys, tmp_path, pyrage_on_launcher):
    """Through launch.py in a copied bundle that records the job's recipient: a blob carrying another
    job's identity exits 8 and runs no stage. With pyrage on the launcher, install_job_key refuses it;
    on the image interpreter (no pyrage) run.sh's `crypto.py check` in the session venv does.
    The job's own identity runs through."""
    bundle = lib.copy_bundle(tmp_path / "bundle")
    record(bundle, keys.job_name, str(keys.job.to_public()))
    env = {**lib.make_env(keys), "CLARA_OUT": str(tmp_path / "out")}
    del env["BELLA_AGE_KEY"]
    pre = [] if pyrage_on_launcher else [
        "-c", "import runpy, sys; sys.modules['pyrage'] = None; sys.argv = sys.argv[1:]; "
              "runpy.run_path(sys.argv[0], run_name='__main__')"]
    argv = [sys.executable, *pre, str(bundle / "launch.py"), "report", "--dry-run", ASSISTANT, "--secrets"]

    def launch_with(ident: str) -> tuple[int, str]:
        # On a terminal, as the operator types it: launch.py refuses a piped blob. Type only once the prompt is up
        # (getpass's TCSAFLUSH drops typed-ahead input).
        import pty
        import termios
        import time

        master, slave = pty.openpty()
        p = subprocess.Popen(argv, env=env, stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             start_new_session=True)
        os.close(slave)
        deadline = time.monotonic() + lib.T(120)
        while time.monotonic() < deadline and p.poll() is None and termios.tcgetattr(master)[3] & termios.ECHO:
            time.sleep(0.01)
        if p.poll() is None:
            os.write(master, (blob.encode(ident, token()) + "\n").encode())
        out = p.communicate(timeout=lib.T(600))[0]
        os.close(master)
        return p.returncode, out

    rc, text = launch_with(str(x25519.Identity.generate()))
    assert rc == 8, text
    assert "another job" in text and "contract suite" not in text
    assert ("job key not placed" in text) == pyrage_on_launcher, text
    assert not (keys.shm / f"clara-{keys.job_name}").exists()

    rc, text = launch_with(str(keys.job))
    assert rc == 0, text


# --- make_blob stays off the node ---------------------------------------------------------------


def test_nothing_in_bella_imports_make_blob():
    """make_blob.py's X25519 is not constant-time: no bella code outside tests imports it, loads it
    by path or runs it. Prose (docstrings, messages, docs) may name it."""
    ref = re.compile(r"(?:.*/)?make_blob(?:\.py)?")
    found = []
    for p in sorted(lib.BELLA.rglob("*")):
        rel = p.relative_to(lib.BELLA).as_posix()
        if (not p.is_file() or rel.startswith(("tests/", ".venv/")) or "__pycache__" in rel.split("/")
                or rel == "keys/make_blob.py"):
            continue
        if p.suffix == ".py":
            for n in ast.walk(ast.parse(p.read_text(), filename=rel)):
                if isinstance(n, ast.Import):
                    names = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom):
                    names = [n.module or "", *(a.name for a in n.names)]
                elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                    names = [n.value.strip()] if ref.fullmatch(n.value.strip()) else []
                else:
                    continue
                if any("make_blob" in x for x in names):
                    found.append(f"{rel}:{n.lineno}")
        elif p.suffix in (".sh", ".ipynb") and "make_blob" in p.read_text():
            found.append(rel)
    assert found == []
