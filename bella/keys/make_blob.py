"""Operator side: make the per-job age identity and the one blob the launcher reads.

    python make_blob.py new-job JOB [--out PATH] [--force | --no-blob]
    python make_blob.py JOB_KEY_FILE [--force]
    python make_blob.py seal JOB_KEY_FILE --to RECIPIENT [--job JOB] [--force]

new-job generates JOB's X25519 identity on this machine and writes it, age-keygen style, to a new
file (default ~/.config/clara/jobs/JOB.key): created with O_EXCL, mode 0600, in a 0700 directory,
made if missing. A JOB that already has a key file here is refused; nothing is ever overwritten.
It prints the job's public recipient and its key id (the first 16 hex digits of sha256 of the
recipient string) on every run, then reads the HF token at a hidden prompt and prints the blob.
--no-blob stops after the key: make the blob later with the second form.

The second form joins an existing job key file with the HF token. The token is read through a
hidden prompt, never from the command line or a file. The blob (keys/blob.py: base64 of versioned
JSON) is for the launcher's hidden prompt; it is printed only when stdout is a terminal, since a
file or a pipe would keep it, unless --force (exit 2 otherwise). Exit 2 on a reused JOB, a
malformed key file or an empty token, naming the problem but never the secret.

The job identity never touches the operator host: every output is also encrypted to the operator recipient, so
the operator host reads and resumes with its own identity. Losing this machine exposes this job's outputs,
not the operator identity or other jobs.

seal is the launcher's primary key entry (TESTBED.md, "Sealed paste"). The launcher cell prints the recipient
of an X25519 identity its kernel made in memory and the recipient's key id. seal builds the blob as the second form
does, wraps it in the sealed envelope (keys/blob.py: the job and that key id, bound) and encrypts the envelope to the
recipient as a standard age file (one X25519 stanza, ChaCha20-Poly1305 STREAM), ASCII-armored. Only the armored text
is printed, to a terminal unless --force; the operator pastes it into the cell's BELLA_SEALED slot. `age -r RECIPIENT
-a` over the same envelope is the same file format. The job is the key file's (its `# bella job key for JOB` line,
else its name, JOB.key); --job must agree with it. The recipient and key id go to stderr before the token prompt:
compare the key id with the cell's line before pasting anything. Nothing here can tell whether the recipient the cell
showed is the kernel's own; a page that swaps it gets the secrets (THREAT_MODEL.md, recipient substitution).

Every run first prints, to stderr, `make_blob: sha256 make_blob.py <hex> blob.py <hex>`: the
files this run loaded (blob.py is run from the very bytes hashed, never from a __pycache__ entry).
--self-check MAKE_BLOB_SHA256 BLOB_SHA256 exits 2, naming the file that differs, before any key is
generated or read and before any prompt, unless both match: the operator passes the hashes of the
commit the bundle is cut from (keys/README.md).

X25519 here is pure Python (RFC 7748 Montgomery ladder over os.urandom, clamped scalar):
not constant-time, operator machine only, never runs on the node. Python big-integer arithmetic
leaks timing; on a single-user machine generating one key per job there is no one to measure it.
ChaCha20, Poly1305 and HKDF-SHA256 here are pure Python too (RFC 8439, RFC 5869), on the same terms: operator
machine only, not constant-time, checked against the RFC vectors and against pyrage and `cryptography`
(tests/test_sealed.py). Standard library only; nothing else in bella imports this file.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import os
import re
import stat
import sys
import types
from pathlib import Path

MAKE_BLOB_PATH = Path(__file__).resolve()
BLOB_PATH = MAKE_BLOB_PATH.parent / "blob.py"
_SELF_SRC = MAKE_BLOB_PATH.read_bytes()


def _load_blob() -> tuple[types.ModuleType, bytes]:
    """blob.py executed from the bytes that get hashed: an import could run a cached .pyc whose source
    no longer matches, and the printed hash would vouch for code that did not run."""
    src = BLOB_PATH.read_bytes()
    mod = types.ModuleType("blob")
    mod.__file__ = str(BLOB_PATH)
    exec(compile(src, str(BLOB_PATH), "exec", dont_inherit=True), mod.__dict__)
    return mod, src


blob, _BLOB_SRC = _load_blob()
LOADED_SHA256 = {"make_blob.py": hashlib.sha256(_SELF_SRC).hexdigest(),
                 "blob.py": hashlib.sha256(_BLOB_SRC).hexdigest()}
SHA256_RE = re.compile(r"[0-9a-f]{64}")

# Same rule as crypto.JOB_RE, which this file cannot import (crypto needs the bundle's packages).
JOB_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
P = 2**255 - 19
A24 = 121665
BASE_U = (9).to_bytes(32, "little")


def x25519(k: bytes, u: bytes) -> bytes:
    """RFC 7748, section 5: the scalar k (clamped here) times the point with u-coordinate u.
    Not constant-time."""
    if len(k) != 32 or len(u) != 32:
        raise ValueError("X25519 takes 32-byte inputs")
    kb = bytearray(k)
    kb[0] &= 248
    kb[31] = (kb[31] & 127) | 64
    n = int.from_bytes(kb, "little")
    x1 = int.from_bytes(u, "little") & ((1 << 255) - 1)
    x2, z2, x3, z3, swap = 1, 0, x1, 1, 0
    for t in range(254, -1, -1):
        bit = n >> t & 1
        if swap ^ bit:
            x2, x3, z2, z3 = x3, x2, z3, z2
        swap = bit
        a, b, c, d = x2 + z2, x2 - z2, x3 + z3, x3 - z3
        aa, bb = a * a % P, b * b % P
        e = aa - bb
        da, cb = d * a % P, c * b % P
        x3, z3 = (da + cb) ** 2 % P, x1 * (da - cb) ** 2 % P
        x2, z2 = aa * bb % P, e * (aa + A24 * e) % P
    if swap:
        x2, z2 = x3, z3
    return (x2 * pow(z2, P - 2, P) % P).to_bytes(32, "little")



# --- ChaCha20-Poly1305 (RFC 8439) and HKDF-SHA256 (RFC 5869), for the age file seal writes -------------------------

_M32 = 0xFFFFFFFF


def _rotl(v: int, n: int) -> int:
    return ((v << n) & _M32) | (v >> (32 - n))


def chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    """RFC 8439 section 2.3: one 64-byte keystream block (32-bit counter, 96-bit nonce)."""
    if len(key) != 32 or len(nonce) != 12 or not 0 <= counter <= _M32:
        raise ValueError("ChaCha20 takes a 32-byte key, a 12-byte nonce and a 32-bit counter")
    init = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574,
            *(int.from_bytes(key[i:i + 4], "little") for i in range(0, 32, 4)),
            counter, *(int.from_bytes(nonce[i:i + 4], "little") for i in range(0, 12, 4))]
    x = list(init)
    for _ in range(10):
        for a, b, c, d in ((0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
                           (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)):
            x[a] = (x[a] + x[b]) & _M32
            x[d] = _rotl(x[d] ^ x[a], 16)
            x[c] = (x[c] + x[d]) & _M32
            x[b] = _rotl(x[b] ^ x[c], 12)
            x[a] = (x[a] + x[b]) & _M32
            x[d] = _rotl(x[d] ^ x[a], 8)
            x[c] = (x[c] + x[d]) & _M32
            x[b] = _rotl(x[b] ^ x[c], 7)
    return b"".join(((v + w) & _M32).to_bytes(4, "little") for v, w in zip(x, init))


def chacha20_xor(key: bytes, counter: int, nonce: bytes, data: bytes) -> bytes:
    """RFC 8439 section 2.4: data XOR the keystream from block `counter` on."""
    out = bytearray()
    for i in range(0, len(data), 64):
        block = chacha20_block(key, counter + i // 64, nonce)
        out += bytes(a ^ b for a, b in zip(data[i:i + 64], block))
    return bytes(out)


def poly1305(key: bytes, msg: bytes) -> bytes:
    """RFC 8439 section 2.5: the one-time authenticator."""
    if len(key) != 32:
        raise ValueError("Poly1305 takes a 32-byte key")
    r = int.from_bytes(key[:16], "little") & 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF
    s = int.from_bytes(key[16:], "little")
    p, acc = (1 << 130) - 5, 0
    for i in range(0, len(msg), 16):
        acc = (acc + int.from_bytes(msg[i:i + 16] + b"\x01", "little")) * r % p
    return ((acc + s) & ((1 << 128) - 1)).to_bytes(16, "little")


def _aead_mac(key: bytes, nonce: bytes, aad: bytes, ct: bytes) -> bytes:
    otk = chacha20_block(key, 0, nonce)[:32]
    pad = lambda b: b"\x00" * (-len(b) % 16)  # noqa: E731
    return poly1305(otk, aad + pad(aad) + ct + pad(ct) + len(aad).to_bytes(8, "little") + len(ct).to_bytes(8, "little"))


def aead_encrypt(key: bytes, nonce: bytes, plaintext: bytes, aad: bytes = b"") -> bytes:
    """RFC 8439 section 2.8: ChaCha20-Poly1305, ciphertext || 16-byte tag."""
    ct = chacha20_xor(key, 1, nonce, plaintext)
    return ct + _aead_mac(key, nonce, aad, ct)


def aead_decrypt(key: bytes, nonce: bytes, data: bytes, aad: bytes = b"") -> bytes:
    """Inverse of aead_encrypt; ValueError on a bad tag (compared in constant time) or short input."""
    if len(data) < 16:
        raise ValueError("ChaCha20-Poly1305: input shorter than a tag")
    ct, tag = data[:-16], data[-16:]
    if not hmac.compare_digest(_aead_mac(key, nonce, aad, ct), tag):
        raise ValueError("ChaCha20-Poly1305: authentication failed")
    return chacha20_xor(key, 1, nonce, ct)


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    """RFC 5869 with SHA-256; an empty salt is HashLen zero bytes."""
    if not 0 < length <= 255 * 32:
        raise ValueError("HKDF-SHA256 output length out of range")
    prk = hmac.new(salt or b"\x00" * 32, ikm, hashlib.sha256).digest()
    okm, t, i = b"", b"", 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([i]), hashlib.sha256).digest()
        okm, i = okm + t, i + 1
    return okm[:length]


AGE_VERSION_LINE = b"age-encryption.org/v1"
AGE_X25519_INFO = b"age-encryption.org/v1/X25519"
AGE_CHUNK = 64 * 1024


def age_encrypt(plaintext: bytes, recipient: bytes, rand=os.urandom) -> bytes:
    """A binary age v1 file of `plaintext` for one X25519 recipient (32-byte public key), as the age spec writes it:
    the stanza `-> X25519 <share>` and its 32-byte wrapped file key, the header HMAC, a 16-byte payload nonce and
    ChaCha20-Poly1305 STREAM chunks of 64 KiB."""
    if len(recipient) != 32:
        raise ValueError("an X25519 recipient is 32 bytes")
    file_key, eph = rand(16), rand(32)
    share = x25519(eph, BASE_U)
    shared = x25519(eph, recipient)
    if shared == bytes(32):
        raise ValueError("X25519 shared secret is all zero (a low-order recipient)")
    wrap_key = hkdf_sha256(shared, share + recipient, AGE_X25519_INFO, 32)
    body = aead_encrypt(wrap_key, bytes(12), file_key)
    b64 = lambda b: blob.b64_raw(b).encode("ascii")  # noqa: E731
    header = AGE_VERSION_LINE + b"\n-> X25519 " + b64(share) + b"\n" + b64(body) + b"\n---"
    mac = hmac.new(hkdf_sha256(file_key, b"", b"header", 32), header, hashlib.sha256).digest()
    nonce = rand(16)
    payload_key = hkdf_sha256(file_key, nonce, b"payload", 32)
    chunks = [plaintext[i:i + AGE_CHUNK] for i in range(0, len(plaintext), AGE_CHUNK)] or [b""]
    out = [header, b" ", b64(mac), b"\n", nonce]
    for n, chunk in enumerate(chunks):
        last = n == len(chunks) - 1
        out.append(aead_encrypt(payload_key, n.to_bytes(11, "big") + (b"\x01" if last else b"\x00"), chunk))
    return b"".join(out)


def seal(envelope: bytes, recipient: str) -> str:
    """The armored age file of `envelope` for an age1 recipient string."""
    return blob.armor(age_encrypt(envelope, blob.parse_recipient(recipient)))


JOB_LINE_RE = re.compile(r"#\s*bella job key for (\S+);")


def key_file_job(path: Path, text: str) -> str:
    """The job a key file belongs to: its `# bella job key for JOB;` line (new-job writes one), else its name."""
    m = JOB_LINE_RE.search(text)
    stem = path.name[:-len(".key")] if path.name.endswith(".key") else ""
    if m and stem and m.group(1) != stem:
        raise blob.BlobError(f"the key file names job {m.group(1)} but is called {path.name}")
    job = m.group(1) if m else stem
    if not JOB_RE.fullmatch(job):
        raise blob.BlobError("the key file names no job; pass a JOB.key file new-job wrote")
    return job


def new_identity() -> tuple[str, str]:
    """(identity, recipient) of a fresh age X25519 key, encoded as age-keygen writes them."""
    secret = os.urandom(32)
    return blob.encode_identity(secret), blob.encode_recipient(x25519(secret, BASE_U))


def recipient_of(identity: str) -> str:
    d = blob.bech32_decode(identity)
    if d is None or d[0] != blob.IDENTITY_HRP or len(d[1]) != 32:
        raise blob.BlobError("not an age X25519 identity")
    return blob.encode_recipient(x25519(d[1], BASE_U))


def default_key_path(job: str) -> Path:
    return Path.home() / ".config" / "clara" / "jobs" / f"{job}.key"


def private_parent(path: Path) -> None:
    """Make path's directory 0700 if missing; refuse one that is a link, not ours or open to others."""
    d = path.parent
    if not d.exists() and not d.is_symlink():
        d.parent.mkdir(parents=True, exist_ok=True)
        os.mkdir(d, 0o700)
        os.chmod(d, 0o700)  # mkdir's mode is cut by the umask
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode):
        raise OSError(f"{d} is not a directory (or is a link)")
    if st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise OSError(f"{d} must be ours and mode 0700 (it is {stat.S_IMODE(st.st_mode):04o}); "
                      f"chmod 700 it or pass --out in another directory")


def write_key(path: Path, job: str, identity: str, recipient: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(f"# bella job key for {job}; operator machine only, never on the operator host or the node\n"
                     f"# public key: {recipient}\n{identity}\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def emit_blob(job_key: str, force: bool, retry: str) -> int:
    """Ask for the token and print the blob, if stdout may hold it. `retry` says how to try again."""
    if not force and not os.isatty(sys.stdout.fileno()):
        print("make_blob: stdout is a file or a pipe; the blob would be stored there. Run it in a "
              f"terminal, or pass --force{retry}", file=sys.stderr)
        return 2
    sys.stdout.flush()
    token = getpass.getpass("HF token (hidden): ").strip()
    try:
        out = blob.encode(job_key, token)
    except blob.BlobError as e:
        print(f"make_blob: {e}{retry}", file=sys.stderr)
        return 2
    print(out)
    return 0


def new_job(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="make_blob.py new-job", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job")
    ap.add_argument("--out", type=Path, default=None, help="key file to create (default ~/.config/clara/jobs/JOB.key)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--force", action="store_true", help="print the blob even when stdout is not a terminal")
    g.add_argument("--no-blob", action="store_true", help="write the key and print its recipient only")
    add_self_check(ap)
    args = ap.parse_args(argv)
    if not JOB_RE.fullmatch(args.job):
        ap.error(f"bad job name {args.job!r}")
    default = default_key_path(args.job)
    path = args.out or default
    for p in {default, path}:
        if p.exists() or p.is_symlink():
            print(f"make_blob: {p} exists; job {args.job} already has a key here. Pick a new job name",
                  file=sys.stderr)
            return 2
    identity, recipient = new_identity()
    try:
        private_parent(path)
        write_key(path, args.job, identity, recipient)
    except FileExistsError:
        print(f"make_blob: {path} exists; pick a new job name", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"make_blob: cannot create {path}: {e.strerror or e}", file=sys.stderr)
        return 2
    print(f"job: {args.job}\nrecipient: {recipient}\nkey id: {blob.key_id(recipient)}", flush=True)
    print(f"make_blob: job key at {path} (0600)", file=sys.stderr)
    if args.no_blob:
        return 0
    return emit_blob(identity, args.force, f"; the key is kept: make the blob with make_blob.py {path}")



def seal_cmd(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="make_blob.py seal", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job_key_file", type=Path, help="the job's key file (new-job wrote it)")
    ap.add_argument("--to", required=True, metavar="RECIPIENT", help="the age1 recipient the launcher cell printed")
    ap.add_argument("--job", default=None, help="the job; must agree with the key file's")
    ap.add_argument("--force", action="store_true", help="print the sealed blob even when stdout is not a terminal")
    add_self_check(ap)
    args = ap.parse_args(argv)
    try:
        recipient = args.to.strip()
        blob.parse_recipient(recipient)
    except blob.BlobError as e:
        print(f"make_blob: {e}", file=sys.stderr)
        return 2
    if not args.force and not os.isatty(sys.stdout.fileno()):
        print("make_blob: stdout is a file or a pipe; the sealed blob would be stored there. Run it in a terminal, "
              "or pass --force", file=sys.stderr)
        return 2
    try:
        text = args.job_key_file.read_text()
        job_key = blob.read_job_key(text)
        job = key_file_job(args.job_key_file, text)
    except (OSError, UnicodeDecodeError):
        print(f"make_blob: cannot read {args.job_key_file}", file=sys.stderr)
        return 2
    except blob.BlobError as e:
        print(f"make_blob: {e}", file=sys.stderr)
        return 2
    if args.job is not None and args.job != job:
        print(f"make_blob: --job {args.job} is not the key file's job {job}", file=sys.stderr)
        return 2
    kid = blob.key_id(recipient)
    print(f"make_blob: sealing job {job} to {recipient} (key id {kid}); the cell must show this key id",
          file=sys.stderr, flush=True)
    token = getpass.getpass("HF token (hidden): ").strip()
    try:
        out = seal(blob.seal_envelope(job, kid, blob.encode(job_key, token)), recipient)
    except blob.BlobError as e:
        print(f"make_blob: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(out)
    sys.stdout.flush()
    return 0


def add_self_check(ap: argparse.ArgumentParser) -> None:
    # Declared for --help only; main() consumes it before dispatch.
    ap.add_argument("--self-check", nargs=2, metavar=("MAKE_BLOB_SHA256", "BLOB_SHA256"),
                    help="exit 2 before anything else unless these are the sha256 of make_blob.py and blob.py")


def self_check(argv: list[str]) -> tuple[int | None, list[str]]:
    """Strip --self-check from argv and compare; (2, _) on a mismatch or a malformed hash, else (None, rest)."""
    pre = argparse.ArgumentParser(prog="make_blob.py", add_help=False)
    pre.add_argument("--self-check", nargs=2, metavar=("MAKE_BLOB_SHA256", "BLOB_SHA256"))
    args, rest = pre.parse_known_args(argv)
    if args.self_check is None:
        return None, rest
    want = dict(zip(LOADED_SHA256, (h.lower() for h in args.self_check)))
    if not all(SHA256_RE.fullmatch(h) for h in want.values()):
        print("make_blob: --self-check takes two sha256 digests (64 hex digits each)", file=sys.stderr)
        return 2, rest
    differ = [name for name in LOADED_SHA256 if LOADED_SHA256[name] != want[name]]
    for name in differ:
        print(f"make_blob: {name} differs from the --self-check hash: loaded {LOADED_SHA256[name]}, expected "
              f"{want[name]}; no key made or read", file=sys.stderr)
    if differ:
        return 2, rest
    print("make_blob: self-check passed", file=sys.stderr)
    return None, rest


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    print("make_blob: sha256 " + " ".join(f"{k} {v}" for k, v in LOADED_SHA256.items()), file=sys.stderr, flush=True)
    rc, argv = self_check(argv)
    if rc is not None:
        return rc
    if argv[:1] == ["new-job"]:
        return new_job(argv[1:])
    if argv[:1] == ["seal"]:
        return seal_cmd(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job_key_file", type=Path, help="a key file new-job wrote, or 'new-job JOB' to make one")
    ap.add_argument("--force", action="store_true", help="print the blob even when stdout is not a terminal")
    add_self_check(ap)
    args = ap.parse_args(argv)
    if not args.force and not os.isatty(sys.stdout.fileno()):
        print("make_blob: stdout is a file or a pipe; the blob would be stored there. Run it in a terminal, "
              "or pass --force", file=sys.stderr)
        return 2
    try:
        job_key = blob.read_job_key(args.job_key_file.read_text())
    except (OSError, UnicodeDecodeError):
        print(f"make_blob: cannot read {args.job_key_file}", file=sys.stderr)
        return 2
    except blob.BlobError as e:
        print(f"make_blob: {e}", file=sys.stderr)
        return 2
    return emit_blob(job_key, True, "")


if __name__ == "__main__":
    sys.exit(main())
