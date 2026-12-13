"""Encrypt at rest for everything a bella job produces (data rules 1 and 6).

Every output is an age file addressed to two X25519 recipients: the operator recipient
(keys/recipient.txt; its identity never leaves the operator host) and the per-job recipient, whose identity
lets the node resume. Plaintext exists only in process memory or under the job's tmpfs directory
<shm>/clara-<job>/, which the stop handlers wipe.

The job identity is read from BELLA_AGE_KEY (environment) or from BELLA_AGE_KEYFILE (default
<shm>/clara-<job>/job.key), which must be a regular file on tmpfs under the shm root, owned by this
user, mode 0600, opened without following links. Any other location is refused. <shm> is /dev/shm
unless BELLA_SHM_ROOT names another tmpfs or ramfs mount; the job dir and every scratch dir must be
real directories (not links) on tmpfs (statfs magic), owned by this user, mode 0700.

Key entry is install_job_key: launch.py hands it the job identity the operator delivered (README,
"Key entry") and it writes <shm>/clara-<job>/job.key, 0600, under the same checks. run.sh's EXIT
trap and launch.py wipe the job dir. The HF token never touches a file, an argv or an exec'd
environment: launch.py writes it into a pipe whose read end run.sh inherits (BELLA_HF_TOKEN_FD
names it), and the job that needs it runs under `crypto.py job SCRIPT ARGS...`, which reads the
pipe once, closes it and keeps the token in its own memory only (take_hf_token, run_job).

The operator recipient is keys/recipient.txt. BELLA_RECIPIENT_FILE replaces it only when
BELLA_DRY_RUN=1 (run.sh --dry-run and the tests); run.sh refuses it on a real run.

A job may have its public recipient recorded in the bundle at keys/jobs/<job>.recipient (the line
make_blob.py new-job prints). When it is there, a job identity whose recipient differs is refused:
by install_job_key when the launcher has pyrage, and in every case by load_job_identity, which
run.sh's `crypto.py check` calls in the session venv before any stage (exit 8 either way). It
catches a blob pasted for the wrong job; it adds nothing against someone who can edit the bundle.

    python bella/crypto.py put OUT.age < data       # encrypt stdin to OUT.age
    python bella/crypto.py append OUT.age < lines   # append to an encrypted log
    python bella/crypto.py check                    # both keys load (exit 2 if not)
    python bella/crypto.py wipe-job                 # overwrite and remove <shm>/clara-$BELLA_JOB; drop bundle bytecode
    python bella/crypto.py run-lock --prepare       # run.sh: create <shm>/clara-$BELLA_JOB/run.lock, print its path
    python bella/crypto.py run-lock --fd N --pid P  # run.sh: flock its fd N on it, record P and its group (runlock.py)
    python bella/crypto.py stop-job [--grace-s S]   # the operator: stop a live run of $BELLA_JOB, check its checkpoint
    python bella/crypto.py dry-keys --recipient-out FILE   # throwaway keys for --dry-run only
    python bella/crypto.py job SCRIPT [ARGS...]     # run SCRIPT with the HF token from its pipe
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import ctypes.util
import io
import os
import re
import shutil
import signal
import stat
import struct
import sys
import time
from pathlib import Path

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

try:
    import pyrage
    from pyrage import x25519
except ImportError:
    # The launcher's interpreter (the image's) has no pyrage: it only places the job key
    # (install_job_key) and wipes. Everything that encrypts runs in the session venv, which has it.
    pyrage = x25519 = None

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # -I leaves the script's own dir off sys.path
    sys.path.insert(0, str(HERE))
import runlock  # noqa: E402

AGE_MAGIC = b"age-encryption.org/v1\n"

RECIPIENT_FILE = HERE / "keys" / "recipient.txt"
JOB_RECIPIENT_DIR = HERE / "keys" / "jobs"
JOB_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
TMPFS = {"tmpfs", "ramfs"}
# statfs(2) f_type values (linux/magic.h).
TMPFS_MAGIC = {0x01021994: "tmpfs", 0x858458F6: "ramfs"}
TEMP_RE = re.compile(r"^\.(.+\.age)\.tmp-(\d+)$", re.ASCII)
# A live writer touches its temp file with every chunk; one this old was left by a kill.
STALE_TEMP_S = 600
CHUNK = 1 << 20


class CryptoError(Exception):
    pass


# --- keys -------------------------------------------------------------------------------------


def dry_run_env() -> bool:
    return os.environ.get("BELLA_DRY_RUN") == "1"


def operator_recipient(path: Path | str | None = None) -> x25519.Recipient:
    override = os.environ.get("BELLA_RECIPIENT_FILE") if dry_run_env() else None
    path = Path(path or override or RECIPIENT_FILE)
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) != 1 or not lines[0].startswith("age1"):
        raise CryptoError(f"{path}: placeholder or malformed operator recipient; the maintainer replaces it (keys/README.md)")
    try:
        return x25519.Recipient.from_str(lines[0])
    except pyrage.RecipientError:
        raise CryptoError(f"{path}: not an age X25519 recipient") from None


def fs_type(path: Path) -> str | None:
    """'tmpfs' or 'ramfs' if statfs(2) says so, else None. Follows nothing the caller has not
    already resolved."""
    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    buf = ctypes.create_string_buffer(256)  # struct statfs is 120 bytes on x86_64
    if libc.statfs(os.fsencode(str(path)), buf) != 0:
        return None
    return TMPFS_MAGIC.get(struct.unpack_from("l", buf.raw)[0] & 0xFFFFFFFF)


def mount_fstype(path: Path) -> str | None:
    """Filesystem type of the mount holding `path`, from /proc/self/mountinfo."""
    path = path.resolve()
    best, fstype = "", None
    try:
        lines = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        return None
    for ln in lines:
        left, _, right = ln.partition(" - ")
        mnt = left.split()[4].replace("\\040", " ")
        if (str(path) == mnt or str(path).startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best):
            best, fstype = mnt, right.split()[0]
    return fstype


def shm_root() -> Path:
    root = Path(os.environ.get("BELLA_SHM_ROOT") or "/dev/shm").resolve()
    if not root.is_dir():
        raise CryptoError(f"shm root {root} does not exist")
    if fs_type(root) not in TMPFS:
        raise CryptoError(f"shm root {root} is not on tmpfs; plaintext must never reach a persistent disk")
    return root


def job_name(job: str | None = None) -> str:
    job = job or os.environ.get("BELLA_JOB") or "smoke"
    if not JOB_RE.fullmatch(job):
        raise CryptoError(f"bad job name {job!r}")
    return job


def private_dir(d: Path, create: bool = True) -> Path:
    """mkdir 0700 if missing, then insist on a real directory on tmpfs, ours, mode 0700. A link
    planted in its place would send plaintext to whatever it points at."""
    if create:
        try:
            os.mkdir(d, 0o700)
        except FileExistsError:
            pass
    st = os.lstat(d)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise CryptoError(f"{d}: not a real directory (a link or a file); refusing to write plaintext there")
    if st.st_uid != os.getuid():
        raise CryptoError(f"{d}: owned by uid {st.st_uid}, not {os.getuid()}")
    if stat.S_IMODE(st.st_mode) != 0o700:
        raise CryptoError(f"{d}: mode {stat.S_IMODE(st.st_mode):04o}, must be 0700")
    if os.path.realpath(d) != str(d) or fs_type(d) not in TMPFS:
        raise CryptoError(f"{d}: resolves to {os.path.realpath(d)}, not a tmpfs directory")
    return d


def job_dir(job: str | None = None, create: bool = True) -> Path:
    d = shm_root() / f"clara-{job_name(job)}"
    if not create and not os.path.lexists(d):
        return d
    return private_dir(d, create)


def _under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def check_keyfile(path: Path) -> None:
    root = shm_root()
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise CryptoError(f"job key {path}: not a regular file")
    if not _under(path.resolve(), root) or fs_type(path.parent.resolve()) not in TMPFS:
        raise CryptoError(f"job key {path}: refused, key files are read only from under {root}")
    if st.st_uid != os.getuid():
        raise CryptoError(f"job key {path}: not owned by uid {os.getuid()}")
    if st.st_mode & 0o077:
        raise CryptoError(f"job key {path}: mode {stat.S_IMODE(st.st_mode):04o}, must be 0600")


def _blob():
    # keys/blob.py is stdlib only; crypto.py may run with -I, which leaves its own dir off sys.path.
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from keys import blob

    return blob


def recorded_job_recipient(job: str | None = None) -> str | None:
    """The job's recipient as recorded in the bundle (keys/jobs/<job>.recipient), or None when no
    record exists. A record that is a link, not one line, or not an age X25519 recipient is refused."""
    path = JOB_RECIPIENT_DIR / f"{job_name(job)}.recipient"
    if not os.path.lexists(path):
        return None
    if path.is_symlink() or not path.is_file():
        raise CryptoError(f"{path}: not a regular file")
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) != 1:
        raise CryptoError(f"{path}: expected one recipient line, found {len(lines)}")
    blob = _blob()
    try:
        blob.parse_recipient(lines[0])
    except blob.BlobError as e:
        raise CryptoError(f"{path}: {e}") from None
    return lines[0]


def check_job_recipient(recipient: str, job: str | None = None) -> None:
    """Refuse a job identity whose recipient is not the one recorded for this job. Compared as
    decoded keys, so a recased record still matches."""
    want = recorded_job_recipient(job)
    if want is None:
        return
    blob = _blob()
    have, want = (blob.encode_recipient(blob.parse_recipient(r)) for r in (recipient, want))
    if have != want:
        raise CryptoError(f"job identity (key id {blob.key_id(have)}) is not the one recorded for job "
                          f"{job_name(job)} (key id {blob.key_id(want)}); the blob is for another job")


def load_job_identity(job: str | None = None) -> x25519.Identity:
    ident = _load_job_identity(job)
    check_job_recipient(str(ident.to_public()), job)
    return ident


def _load_job_identity(job: str | None = None) -> x25519.Identity:
    if os.environ.get("BELLA_AGE_KEY"):
        try:
            return x25519.Identity.from_str(os.environ["BELLA_AGE_KEY"].strip())
        except pyrage.IdentityError:
            raise CryptoError("BELLA_AGE_KEY is not an age X25519 identity") from None
    path = Path(os.environ.get("BELLA_AGE_KEYFILE") or job_dir(job, create=False) / "job.key")
    if not path.exists() and not path.is_symlink():
        raise CryptoError(f"no job identity: set BELLA_AGE_KEY or place the key at {path} (README, key entry)")
    check_keyfile(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise CryptoError(f"job key {path}: {e.strerror}") from None
    with os.fdopen(fd) as fh:
        text = fh.read()
    try:
        return x25519.Identity.from_str(text.strip())
    except pyrage.IdentityError:
        raise CryptoError(f"job key {path}: not an age X25519 identity") from None


def write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)


def install_job_key(identity: str, job: str | None = None) -> Path:
    """Write the job identity to <shm>/clara-<job>/job.key (0600) in a checked private tmpfs dir,
    replacing a key a hard kill left behind, and check the result as load_job_identity will.
    Without pyrage (the image interpreter) the recorded-recipient check waits for `crypto.py check`."""
    if x25519 is not None:
        try:
            public = str(x25519.Identity.from_str(identity.strip()).to_public())
        except pyrage.IdentityError:
            raise CryptoError("job key is not an age X25519 identity") from None
        check_job_recipient(public, job)
    key = job_dir(job) / "job.key"
    wipe_file(key)
    write_private(key, identity.strip() + "\n")
    check_keyfile(key)
    return key


# --- wipe and stop handling -------------------------------------------------------------------

_WIPE: list[Path] = []


def wipe_file(path: Path) -> None:
    """Overwrite with zeros, then unlink. On tmpfs this mostly defeats a later reader of freed pages
    in the same mount; it is no protection against root during the session (THREAT_MODEL.md)."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISREG(st.st_mode) and st.st_size:
        try:
            zero = bytes(1 << 20)
            with open(path, "r+b", buffering=0) as fh:
                left = st.st_size
                while left > 0:
                    left -= fh.write(zero[: min(left, len(zero))])
        except OSError:
            pass
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def wipe_tree(root: Path) -> None:
    if not root.exists():
        return
    if root.is_file() or root.is_symlink():
        wipe_file(root)
        return
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for f in filenames:
            wipe_file(Path(dirpath) / f)
        for d in dirnames:
            p = Path(dirpath) / d
            if p.is_symlink():
                os.unlink(p)
            else:
                try:
                    os.rmdir(p)
                except OSError:
                    pass
    try:
        os.rmdir(root)
    except OSError:
        pass


def drop_bytecode(bundle: Path) -> None:
    """Remove every __pycache__ under the unpacked bundle. bella runs with -B and PYTHONDONTWRITEBYTECODE, so there
    should be none; one written anyway holds the bundle's string literals (key and token prefixes) in the clear."""
    if not bundle.is_dir() or bundle.is_symlink():
        return
    for dirpath, dirnames, _ in os.walk(bundle, followlinks=False):
        for d in [d for d in dirnames if d == "__pycache__"]:
            p = Path(dirpath) / d
            if p.is_symlink():
                p.unlink()
            else:
                shutil.rmtree(p, ignore_errors=True)
            dirnames.remove(d)


def register_wipe(path: Path) -> None:
    _WIPE.append(path)


def wipe_registered() -> None:
    while _WIPE:
        wipe_tree(_WIPE.pop())


atexit.register(wipe_registered)


class StopFlag:
    """SIGTERM/SIGINT/SIGHUP (a closed terminal or kernel hangs up the whole group) set a flag the training loop polls; the loop checkpoints and returns, and
    atexit wipes the scratch. `at` is the monotonic time of the first signal, for the R2 timing."""

    def __init__(self) -> None:
        self.at: float | None = None
        self.signum: int | None = None

    def __bool__(self) -> bool:
        return self.at is not None

    def _handler(self, signum, frame) -> None:
        if self.at is None:
            self.at, self.signum = time.monotonic(), signum

    def install(self) -> "StopFlag":
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, self._handler)
        return self


def exit_on_signal() -> None:
    """For stages with nothing to checkpoint: SIGTERM/SIGINT/SIGHUP exit 143 through atexit (wipe)."""
    def handler(signum, frame):
        print(f"crypto: stopped by signal {signum} (refuse:stopped)", file=sys.stderr, flush=True)
        raise SystemExit(143)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, handler)


# --- vault ------------------------------------------------------------------------------------


class _Chunked:
    """File-like with Python-level read/write, so pyrage's Rust loop re-enters the interpreter every
    CHUNK bytes and the heartbeat thread gets the GIL: a bare BytesIO or file stalls it for the
    whole file (R1)."""

    def __init__(self, fh) -> None:
        self.fh = fh

    def read(self, n: int = -1) -> bytes:
        return self.fh.read(CHUNK if n is None or n < 0 else min(n, CHUNK))

    def readinto(self, buf) -> int:
        view = memoryview(buf)[:CHUNK]
        data = self.fh.read(len(view))
        view[: len(data)] = data
        return len(data)

    def write(self, data) -> int:
        view = memoryview(data)
        for i in range(0, len(view), CHUNK):
            self.fh.write(view[i: i + CHUNK])
        return len(view)

    def flush(self) -> None:
        self.fh.flush()


def encrypt_stream(src, dst, recipients) -> None:
    pyrage.encrypt_io(_Chunked(src), _Chunked(dst), recipients)


def decrypt_stream(src, dst, identities) -> None:
    pyrage.decrypt_io(_Chunked(src), _Chunked(dst), identities)


def temp_is_stale(path: Path) -> bool:
    """A '.<name>.age.tmp-<pid>' no live writer of this run owns: older than STALE_TEMP_S, or its pid
    is gone or belongs to another process group. PIDs are reused across sessions, so a live pid
    alone proves nothing. The sweep below and preflight.py decide with this one function."""
    m = TEMP_RE.match(path.name)
    if not m:
        return False
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    if time.time() - st.st_mtime > STALE_TEMP_S:
        return True
    pid = int(m.group(2))
    if pid == os.getpid():
        return False
    try:
        return os.getpgid(pid) != os.getpgid(0)
    except OSError:
        return True


def clean_stale_temps(root: Path) -> list[Path]:
    """Remove stale '.<name>.age.tmp-<pid>' files (temp_is_stale), left by a killed writer."""
    removed = []
    if not root.is_dir():
        return removed
    for dirpath, _, filenames in os.walk(root, followlinks=False):
        for f in filenames:
            p = Path(dirpath) / f
            if temp_is_stale(p):
                p.unlink(missing_ok=True)
                removed.append(p)
    return removed


class Vault:
    """Writes ciphertext under `out` and plaintext scratch only under <shm>/clara-<job>/."""

    def __init__(self, out: Path, job: str | None = None, identity: x25519.Identity | None = None,
                 recipients: list | None = None) -> None:
        self.out = Path(out)
        self.job = job_name(job)
        self.identity = identity or load_job_identity(self.job)
        self.recipients = recipients or [operator_recipient(), self.identity.to_public()]
        self._scratch: Path | None = None
        clean_stale_temps(self.out)

    @property
    def scratch(self) -> Path:
        if self._scratch is None:
            d = private_dir(job_dir(self.job) / f"scratch-{os.getpid()}")
            register_wipe(d)
            self._scratch = d
        return self._scratch

    def path(self, rel: str | Path) -> Path:
        p = rel if Path(rel).is_absolute() else self.out / rel
        p = Path(p)
        if p.suffix != ".age":
            raise CryptoError(f"{p}: encrypted outputs end in .age")
        return p

    def _write(self, rel: str | Path, src: io.BufferedIOBase) -> Path:
        dst = self.path(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp-{os.getpid()}")
        try:
            with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644), "wb") as fh:
                encrypt_stream(src, fh, self.recipients)
            os.replace(tmp, dst)  # a kill mid-write leaves a .tmp, never a truncated .age
        finally:
            if tmp.exists():
                tmp.unlink()
        return dst

    def write_bytes(self, rel: str | Path, data: bytes) -> Path:
        return self._write(rel, io.BytesIO(data))

    def write_text(self, rel: str | Path, text: str) -> Path:
        return self.write_bytes(rel, text.encode())

    def write_file(self, rel: str | Path, src: Path) -> Path:
        """Encrypt a scratch file, then wipe it."""
        if not _under(Path(src).resolve(), shm_root()):
            raise CryptoError(f"{src}: plaintext sources must live under the shm root")
        with open(os.open(src, os.O_RDONLY | os.O_NOFOLLOW), "rb") as fh:
            dst = self._write(rel, fh)
        wipe_file(Path(src))
        return dst

    def read_bytes(self, rel: str | Path) -> bytes:
        with open(self.path(rel), "rb") as fh:
            buf = io.BytesIO()
            decrypt_stream(fh, buf, [self.identity])
        return buf.getvalue()

    def read_text(self, rel: str | Path) -> str:
        return self.read_bytes(rel).decode()

    def decrypt_to_scratch(self, rel: str | Path, name: str) -> Path:
        dst = self.scratch / name
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with open(self.path(rel), "rb") as src, open(os.open(dst, flags, 0o600), "wb") as fh:
            decrypt_stream(src, fh, [self.identity])
        return dst

    def append_text(self, rel: str | Path, text: str) -> Path:
        old = self.read_text(rel) if self.path(rel).exists() else ""
        return self.write_text(rel, old + text)

    def save_torch(self, rel: str | Path, obj) -> Path:
        import torch

        buf = io.BytesIO()
        torch.save(obj, buf)
        buf.seek(0)
        return self._write(rel, buf)

    def load_torch(self, rel: str | Path):
        import torch

        # Our own file, authenticated by age under the job key; pickle is acceptable here.
        return torch.load(io.BytesIO(self.read_bytes(rel)), map_location="cpu", weights_only=False)

    def close(self) -> None:
        if self._scratch is not None:
            wipe_tree(self._scratch)
            self._scratch = None


# age v1 (age-encryption.org/v1): header lines, a 16-byte nonce, then STREAM chunks of 64 KiB of
# plaintext plus a 16-byte Poly1305 tag; only the last chunk may be shorter, and it is empty only
# when it is the only one.
AGE_HEADER_MAX = 1 << 16
AGE_NONCE = 16
AGE_TAG = 16
AGE_CHUNK_CT = (64 << 10) + AGE_TAG
_AGE_ARG = re.compile(rb"[\x21-\x7e]+")
_B64 = re.compile(rb"[A-Za-z0-9+/]*")


def _b64_32(s: bytes) -> bool:
    """Canonical unpadded base64 of exactly 32 bytes (43 chars)."""
    import base64

    if len(s) != 43 or not _B64.fullmatch(s):
        return False
    raw = base64.b64decode(s + b"=")
    return len(raw) == 32 and base64.b64encode(raw).rstrip(b"=") == s


def age_check(path: Path) -> tuple[list[str] | None, str | None]:
    """Structure of an age v1 file as bella writes it: (stanza types, None) when the header parses
    (version line, stanzas, at least one '-> X25519 <32 bytes>' with a 43-char body, the
    '--- <32-byte MAC>' line) and the payload length fits a nonce plus 64 KiB+16 chunking; (None,
    None) when the file does not start with the age magic; (None, why) otherwise. Grease stanzas
    are dropped. Without an identity this is all a node can check: the MAC and the payload tags
    are verified only by a decrypt, on the operator host at unpack (THREAT_MODEL.md). Raises OSError."""
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        head = fh.read(AGE_HEADER_MAX)
    if not head.startswith(AGE_MAGIC):
        return None, None
    pos, stanzas, x25519_seen = len(AGE_MAGIC), [], False

    def next_line() -> bytes | None:
        nonlocal pos
        end = head.find(b"\n", pos)
        if end < 0:
            return None
        ln, pos = head[pos:end], end + 1
        return ln

    while True:
        ln = next_line()
        if ln is None:
            return None, "header not terminated"
        if ln.startswith(b"--- "):
            if not _b64_32(ln[4:]):
                return None, "malformed MAC line"
            break
        if not ln.startswith(b"-> "):
            return None, "malformed stanza line"
        args = ln[3:].split(b" ")
        if not all(_AGE_ARG.fullmatch(a) for a in args):
            return None, "malformed stanza arguments"
        body = []
        while True:
            bl = next_line()
            if bl is None or len(bl) > 64 or not _B64.fullmatch(bl):
                return None, "malformed stanza body"
            body.append(bl)
            if len(bl) < 64:
                break
        kind = args[0].decode("ascii")
        if kind == "X25519":
            if len(args) != 2 or not _b64_32(args[1]) or len(body) != 1 or not _b64_32(body[0]):
                return None, "malformed X25519 stanza"
            x25519_seen = True
        if not kind.endswith("-grease"):
            stanzas.append(kind)
    if not x25519_seen:
        return None, "no X25519 stanza"
    payload = size - pos - AGE_NONCE
    if payload < AGE_TAG:
        return None, f"payload of {max(payload, 0)} bytes after the nonce, need at least one {AGE_TAG}-byte tag"
    full, last = divmod(payload, AGE_CHUNK_CT)
    if not (last == 0 or last > AGE_TAG or (last == AGE_TAG and full == 0)):
        return None, f"payload of {payload} bytes does not fit 64 KiB+16 chunking"
    return stanzas, None


def is_age_file(path: Path) -> bool:
    try:
        return age_check(path)[0] is not None
    except OSError:
        return False


def age_stanzas(path: Path) -> list[str] | None:
    """Recipient stanza types of a well-formed age file (e.g. ['X25519', 'X25519']), else None.
    X25519 stanzas do not name their recipient: only a decrypt shows who can open it."""
    return age_check(path)[0]


# --- the HF token pipe ------------------------------------------------------------------------

TOKEN_FD_VAR = "BELLA_HF_TOKEN_FD"
TOKEN_MAX = 4096


def hf_token_var() -> str:
    """The variable the piped token is placed in: the one source for hub.token_env_name and the
    name lora.py requires its config's model.token_env to match."""
    return os.environ.get("CLARA_HF_TOKEN_ENV") or "HF_TOKEN"


def take_hf_token() -> str | None:
    """The token launch.py wrote into the pipe BELLA_HF_TOKEN_FD names, read once to EOF; the fd is
    closed whatever happens. None when no pipe was handed over or it was already drained."""
    raw = os.environ.get(TOKEN_FD_VAR)
    if not raw:
        return None
    if not raw.isascii() or not raw.isdigit() or int(raw) < 3:
        raise CryptoError(f"{TOKEN_FD_VAR} is not a file descriptor number")
    fd, data = int(raw), b""
    try:
        if not stat.S_ISFIFO(os.fstat(fd).st_mode):
            raise CryptoError(f"{TOKEN_FD_VAR} is not a pipe")
        while chunk := os.read(fd, TOKEN_MAX):
            data += chunk
            if len(data) > TOKEN_MAX:
                raise CryptoError("HF token pipe holds more than a token")
    except OSError as e:
        raise CryptoError(f"HF token pipe unreadable ({e.strerror})") from None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    tok = data.decode("ascii", "replace").strip()
    return tok or None


def run_job(script: str, args: list[str]) -> None:
    """Run `script` as __main__ in this process with the piped HF token where hub.py reads it. The
    token goes into os.environ's mapping only, never putenv: /proc/<pid>/environ shows the exec-time
    environment, and a putenv'd value would be in the environ of every process the job starts."""
    import runpy

    if __name__ == "__main__":
        sys.modules.setdefault("crypto", sys.modules["__main__"])
    tok = take_hf_token()
    os.environ.pop(TOKEN_FD_VAR, None)
    if tok is not None:
        env = os.environ
        env._data[env.encodekey(hf_token_var())] = env.encodevalue(tok)  # type: ignore[attr-defined]
    sys.argv = [script, *args]
    runpy.run_path(script, run_name="__main__")


IMAGE_LINE = re.compile(r"\timage interpreter (\S+) realpath (\S+) python (\S+) (resolved|recorded)$", re.M)
IMAGE_MISMATCH_EXIT = 9
IMAGE_RECORD_EXIT = 10


class MissingImageRecord(CryptoError):
    pass


def image_mismatch(log: Path, image: str, realpath: str, version: str) -> str | None:
    """Why this run's image interpreter differs from the one the job's run record names, or None.
    A resume must run on the interpreter its job started on: same path, realpath and full version.
    Prior encrypted state in the output dir (checkpoints, stage markers) with no record naming an
    interpreter raises MissingImageRecord: fail closed. An empty output dir is a first run, or a new
    node whose state is only on the hub; that case has nothing local to compare (THREAT_MODEL.md)."""
    prior = any(p.is_file() and p.suffix == ".age" and p != log for p in log.parent.rglob("*"))
    found = IMAGE_LINE.findall(Vault(log.parent).read_text(log.name)) if log.exists() else []
    if not found:
        if prior or log.exists():
            raise MissingImageRecord("this job has earlier encrypted state here but no run record naming its image "
                                     "interpreter; refusing to resume")
        return None
    was = found[-1][:3]
    if was != (image, realpath, version):
        return (f"image interpreter changed since this job's last run: was {was[0]} ({was[1]}, Python {was[2]}), "
                f"now {image} ({realpath}, Python {version}); refusing to resume")
    return None


# --- one run of a job at a time (runlock.py) ----------------------------------------------------

LIVE_EXIT = 8
STOP_GRACE_S = runlock.STOP_GRACE_S


def run_lock(prepare: bool, fd: int | None, pid: int | None) -> int:
    """run.sh's lock, before it decrypts or runs anything: --prepare makes the file in the checked job dir and prints
    its path; --fd N --pid P takes the flock on run.sh's fd N and records P. Exit 8 with one line naming the live group
    when another run holds it."""
    d = job_dir()
    if prepare:
        try:
            print(runlock.prepare(d))
        except (OSError, runlock.LockError) as e:
            print(f"run: the run lock in {d} could not be made: {e} (refuse:run-lock)", file=sys.stderr)
            return LIVE_EXIT
        return 0
    if fd is None or pid is None:
        print("run: run-lock needs --prepare, or --fd and --pid (refuse:run-lock)", file=sys.stderr)
        return LIVE_EXIT
    try:
        run = runlock.acquire(fd, runlock.lock_path(d), pid)
    except (OSError, runlock.LockError) as e:
        print(f"run: the run lock could not be taken: {e} (refuse:run-lock)", file=sys.stderr)
        return LIVE_EXIT
    if run is not None:
        print(runlock.refusal("run", job_name(), run), file=sys.stderr)
        return LIVE_EXIT  # the line ends (refuse:job-live)
    return 0


class _Sink:
    """Counts what a decrypt writes and keeps its first bytes; the plaintext goes nowhere else."""

    def __init__(self) -> None:
        self.n, self.head = 0, b""

    def write(self, data) -> int:
        if len(self.head) < 4:
            self.head += bytes(data[: 4 - len(self.head)])
        self.n += len(data)
        return len(data)

    def flush(self) -> None:
        pass


def newest_checkpoint(out: Path, job: str) -> Path | None:
    """The highest step-NNNNNN.age of the job's checkpoint dir: lora.py's $CLARA_OUT/lora/<job>/ckpt, else
    lora_smoke.py's $CLARA_OUT/lora/ckpt."""
    for d in (out / "lora" / job / "ckpt", out / "lora" / "ckpt"):
        found = sorted(p for p in d.glob("step-*.age") if re.fullmatch(r"step-\d{6}\.age", p.name, re.ASCII)
                       and p.is_file() and not p.is_symlink()) if d.is_dir() else []
        if found:
            return found[-1]
    return None


def stop_job(grace_s: float) -> int:
    """The operator's one kill-and-wait path for a live run of $BELLA_JOB (TESTBED.md, steps 12 and 22): SIGTERM
    to its group, up to grace_s for the checkpoint, SIGKILL only after, then the group must be gone and the newest
    checkpoint is decrypted in memory with the job key, or the line says exactly why not. Exit 0 when the group is gone
    (or there was none) and the checkpoint decrypts or none exists; 1 when it is gone but the checkpoint does not
    decrypt or cannot be checked; 8 when a group is still there."""
    job = job_name()
    run = runlock.live(shm_root() / f"clara-{job}")
    if run is None:
        print(f"crypto: stop-job: no live run of job {job}; nothing to stop")
        return 0
    print(f"crypto: stop-job: job {job} is running in process group {run.group} (run.sh pid {run.pid})", flush=True)
    # Read before the signal: the run's own cleanup wipes the job dir, key included, once it has checkpointed.
    ident, why = None, None
    if x25519 is None:
        why = "pyrage is not available to this interpreter; run it with the session venv's python"
    else:
        try:
            ident = load_job_identity(job)
        except (CryptoError, OSError) as e:
            why = f"the job key did not load ({e})"
    if not runlock.stop(run, lambda s: print(s, flush=True), grace_s):
        print(f"crypto: stop-job: job {job} is still running; stop the server from the portal (refuse:job-stop)",
              file=sys.stderr)
        return LIVE_EXIT
    out = Path(os.environ.get("CLARA_OUT") or Path.home() / ".cache" / "clara" / "out")
    ck = newest_checkpoint(out, job)
    if ck is None:
        print(f"crypto: stop-job: no checkpoint of job {job} under {out}; nothing to check")
        return 0
    if ident is None:
        print(f"crypto: stop-job: newest checkpoint {ck.name} not checked: {why} (refuse:job-ckpt)", file=sys.stderr)
        return 1
    sink = _Sink()
    try:
        with open(os.open(ck, os.O_RDONLY | os.O_NOFOLLOW), "rb") as fh:
            decrypt_stream(fh, sink, [ident])
    except Exception as e:  # noqa: BLE001 - any failure is the answer, said as such
        print(f"crypto: stop-job: newest checkpoint {ck.name} does NOT decrypt with the job key: "
              f"{type(e).__name__} (refuse:job-ckpt)", file=sys.stderr)
        return 1
    finally:
        ident = None
    kind = "a torch archive" if sink.head == b"PK\x03\x04" else "not a torch archive"
    print(f"crypto: stop-job: newest checkpoint {ck.name} decrypts ({sink.n} bytes, {kind})")
    return 0


# --- CLI --------------------------------------------------------------------------------------


def kept_bundle_refusal(who: str, bundle: Path | None = None) -> str | None:
    """The Stop steps run from the bundle a finished run keeps (F12): on a cut (BUNDLE.json present) it is held to
    BUNDLE.json first, by gate.py's own check, and a mismatch refuses before anything else runs. The check runs from
    the same tree, so a rewritten checker is not caught (THREAT_MODEL: same-uid code). None: go on."""
    bundle = Path(__file__).resolve().parent if bundle is None else bundle
    if not os.path.lexists(bundle / "BUNDLE.json"):
        return None
    sys.path.insert(0, str(bundle))
    import gate

    problems = gate.bundle_problems(bundle)
    if not problems:
        return None
    shown = "; ".join(problems[:3]) + (f"; +{len(problems) - 3} more" if len(problems) > 3 else "")
    return f"{who}: the kept bundle differs from its BUNDLE.json ({shown}); nothing ran (refuse:bundle-mismatch)"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["job"] and len(argv) >= 2:
        try:
            run_job(argv[1], argv[2:])
        except CryptoError as e:
            print(f"crypto: {e} (refuse:crypto-keys)", file=sys.stderr)
            return 2
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("put", "append"):
        sub.add_parser(name).add_argument("path", type=Path)
    sub.add_parser("wipe-job")
    p = sub.add_parser("run-lock")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--fd", type=int)
    p.add_argument("--pid", type=int)
    p = sub.add_parser("stop-job")
    p.add_argument("--grace-s", type=float, default=None)
    sub.add_parser("check")
    p = sub.add_parser("image-check")
    p.add_argument("log", type=Path)
    p.add_argument("image")
    p.add_argument("realpath")
    p.add_argument("version")
    p = sub.add_parser("dry-keys")
    p.add_argument("--recipient-out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "wipe-job":
            if (why := kept_bundle_refusal("crypto: wipe-job")) is not None:
                print(why, file=sys.stderr)
                return 3  # the line ends (refuse:bundle-mismatch)
            # Never under a live run of another process group (an orphan after a kernel kill): its key and its lock
            # would go, and a relaunch could then race it. run.sh's own cleanup runs this in the run's group.
            run = runlock.live(shm_root() / f"clara-{job_name()}")
            if run is not None and os.getpgid(0) not in run.groups:
                print(runlock.refusal("crypto: wipe-job", job_name(), run), file=sys.stderr)
                return LIVE_EXIT  # the line ends (refuse:job-live)
            # No checks here: a link planted in place of the dir is unlinked, never followed.
            wipe_tree(shm_root() / f"clara-{job_name()}")
            # The bundle this runs from (on local disk, BELLA_VENV_ROOT/clara-<uid>/bella; a cut, never a development
            # checkout and its venv), and one an earlier layout left in the home cache.
            for tree in ([HERE] if os.path.lexists(HERE / "BUNDLE.json") else []) + [
                    Path.home() / ".cache" / "clara" / "bella"]:
                drop_bytecode(tree)
            return 0
        if args.cmd == "run-lock":
            return run_lock(args.prepare, args.fd, args.pid)
        if args.cmd == "stop-job":
            if (why := kept_bundle_refusal("crypto: stop-job")) is not None:
                print(why, file=sys.stderr)
                return 3  # the line ends (refuse:bundle-mismatch)
            return stop_job(STOP_GRACE_S if args.grace_s is None else args.grace_s)
        if args.cmd == "check":
            operator_recipient()
            load_job_identity()
            print("crypto: operator recipient and job identity loaded")
            return 0
        if args.cmd == "image-check":
            try:
                why = image_mismatch(args.log, args.image, args.realpath, args.version)
            except MissingImageRecord as e:
                print(f"crypto: {e} (refuse:resume-no-record)", file=sys.stderr)
                return IMAGE_RECORD_EXIT
            if why:
                print(f"crypto: {why} (refuse:resume-image)", file=sys.stderr)
                return IMAGE_MISMATCH_EXIT
            return 0
        if args.cmd == "dry-keys":
            # Throwaway pair for --dry-run: the operator-side identity is dropped at once.
            args.recipient_out.write_text(str(x25519.Identity.generate().to_public()) + "\n")
            key = job_dir() / "job.key"
            if not key.exists():
                write_private(key, str(x25519.Identity.generate()) + "\n")
            return 0
        v = Vault(args.path.parent)
        data = sys.stdin.buffer.read()
        if args.cmd == "put":
            v.write_bytes(args.path, data)
        else:
            v.append_text(args.path, data.decode())
        return 0
    except CryptoError as e:
        print(f"crypto: {e} (refuse:crypto-keys)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
