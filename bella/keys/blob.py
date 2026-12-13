"""age key strings and the operator's secrets blob. Standard library only: the launcher decodes the
blob under the image interpreter (no pyrage there) and make_blob.py runs on the operator's machine.
Encoding and checks only; no curve arithmetic here (that is make_blob.py's, operator side).

The sealed path (launch.py, sealed.py, make_blob.py seal) adds two encodings, shared by both sides: age's ASCII armor
(strict PEM, RFC 7468, padded base64 in 64-column lines) with the canonical unpadded base64 of age headers, and the
sealed envelope, the plaintext make_blob.py seals to a kernel's ephemeral recipient: JSON with exactly `version` (1),
`job`, `key_id` (the ephemeral recipient's key id) and `blob` (the secrets blob above). open_envelope() refuses an
envelope for another job or another key before the blob is decoded.

The blob is what the operator pastes, once, into the launcher's hidden prompt: base64 of a JSON
object with exactly the fields `version` (1), `job_key` (the per-job age X25519 identity) and
`hf_token` (the Hugging Face token, non-empty). decode() raises BlobError naming the problem; no
message, exception or repr ever holds any part of the blob.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json

BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_GEN = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)
RECIPIENT_HRP = "age"
IDENTITY_HRP = "age-secret-key-"

BLOB_VERSION = 1
BLOB_FIELDS = ("version", "job_key", "hf_token")


def _polymod(values: list[int]) -> int:
    chk = 1
    for v in values:
        top = chk >> 25
        chk = (chk & 0x1FFFFFF) << 5 ^ v
        for i in range(5):
            if (top >> i) & 1:
                chk ^= _GEN[i]
    return chk


def bech32_decode(s: str) -> tuple[str, bytes] | None:
    """(hrp, data) of a BIP 173 Bech32 string in one case, or None. age does not apply BIP 173's
    90-character limit."""
    if not s.isascii() or (s.lower() != s and s.upper() != s):
        return None
    s = s.lower()
    pos = s.rfind("1")
    if pos < 1 or len(s) - pos - 1 < 6 or any(not 33 <= ord(c) <= 126 for c in s[:pos]):
        return None
    hrp, data = s[:pos], s[pos + 1:]
    if any(c not in BECH32 for c in data):
        return None
    d = [BECH32.index(c) for c in data]
    if _polymod([ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp] + d) != 1:
        return None
    acc = bits = 0
    out = bytearray()
    for v in d[:-6]:
        acc, bits = acc << 5 | v, bits + 5
        while bits >= 8:
            bits -= 8
            out.append(acc >> bits & 0xFF)
    if bits >= 5 or acc & ((1 << bits) - 1):
        return None
    return hrp, bytes(out)


def bech32_encode(hrp: str, data: bytes) -> str:
    """BIP 173 Bech32 of `data` under `hrp`, lower case (age upper-cases identities itself)."""
    acc = bits = 0
    d = []
    for b in data:
        acc, bits = acc << 8 | b, bits + 8
        while bits >= 5:
            bits -= 5
            d.append(acc >> bits & 31)
    if bits:
        d.append(acc << (5 - bits) & 31)
    pm = _polymod([ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp] + d + [0] * 6) ^ 1
    d += [(pm >> 5 * (5 - i)) & 31 for i in range(6)]
    return hrp + "1" + "".join(BECH32[v] for v in d)


def encode_recipient(public: bytes) -> str:
    if len(public) != 32:
        raise ValueError("an X25519 public key is 32 bytes")
    return bech32_encode(RECIPIENT_HRP, public)


def encode_identity(secret: bytes) -> str:
    if len(secret) != 32:
        raise ValueError("an X25519 secret key is 32 bytes")
    return bech32_encode(IDENTITY_HRP, secret).upper()


def key_id(recipient: str) -> str:
    """The short name for a job key: the first 16 hex digits of sha256 of its recipient string."""
    return hashlib.sha256(recipient.encode("ascii")).hexdigest()[:16]


def is_recipient(s: str) -> bool:
    """An age X25519 recipient: Bech32, hrp `age`, 32 bytes."""
    d = bech32_decode(s)
    return d is not None and d[0] == RECIPIENT_HRP and len(d[1]) == 32


def is_identity(s: str) -> bool:
    """An age X25519 identity: Bech32, hrp `age-secret-key-`, 32 bytes."""
    d = bech32_decode(s)
    return d is not None and d[0] == IDENTITY_HRP and len(d[1]) == 32


class BlobError(ValueError):
    """A malformed blob. The message names the problem only."""


def parse_recipient(s: str) -> bytes:
    """The 32-byte X25519 public key of an age recipient string, or BlobError naming what is wrong:
    not `age1`, a failed Bech32 checksum or encoding, or a key that is not 32 bytes. Surrounding
    whitespace is ignored. A recipient is public, so the messages may quote its prefix."""
    if not isinstance(s, str) or not s.strip().isascii():
        raise BlobError("recipient is not ASCII text")
    s = s.strip()
    if not s.lower().startswith(RECIPIENT_HRP + "1"):
        raise BlobError(f"recipient {s[:8]!r}... does not start with {RECIPIENT_HRP}1")
    d = bech32_decode(s)
    if d is None:
        raise BlobError("recipient is not valid Bech32 (checksum, character set, case or padding)")
    hrp, key = d
    if hrp != RECIPIENT_HRP:
        raise BlobError(f"recipient prefix is {hrp!r}, not {RECIPIENT_HRP!r}")
    if len(key) != 32:
        raise BlobError(f"recipient holds {len(key)} bytes; an X25519 key is 32")
    return key


class Secrets:
    """The decoded blob. repr and str hide both values, so a traceback or a stray print shows neither."""

    __slots__ = ("job_key", "hf_token")

    def __init__(self, job_key: str, hf_token: str) -> None:
        self.job_key, self.hf_token = job_key, hf_token

    def __repr__(self) -> str:
        return "Secrets(job_key=<hidden>, hf_token=<hidden>)"

    __str__ = __repr__


def _check(job_key, hf_token) -> None:
    if not isinstance(job_key, str) or not is_identity(job_key):
        raise BlobError("job_key is not an age X25519 identity")
    if not isinstance(hf_token, str):
        raise BlobError("hf_token is not a string")
    if not hf_token:
        raise BlobError("empty HF token")
    if hf_token != hf_token.strip() or any(c.isspace() for c in hf_token):
        raise BlobError("HF token holds whitespace")


def encode(job_key: str, hf_token: str) -> str:
    _check(job_key, hf_token)
    body = json.dumps({"version": BLOB_VERSION, "job_key": job_key, "hf_token": hf_token},
                      sort_keys=True, separators=(",", ":"))
    return base64.b64encode(body.encode()).decode("ascii")


def _no_duplicates(pairs: list) -> dict:
    out = {}
    for k, v in pairs:
        if k in out:
            raise BlobError("duplicate field")
        out[k] = v
    return out


def decode(blob: str) -> Secrets:
    """The secrets in a pasted blob, or BlobError. Surrounding whitespace (a pasted newline) is
    ignored; anything else that is not the exact format is refused."""
    try:
        raw = base64.b64decode(blob.strip().encode("ascii"), validate=True)
    except (binascii.Error, ValueError, UnicodeEncodeError, AttributeError):
        raise BlobError("not base64") from None
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except BlobError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise BlobError("not JSON") from None
    if not isinstance(obj, dict):
        raise BlobError("not a JSON object")
    missing = [f for f in BLOB_FIELDS if f not in obj]
    if missing:
        raise BlobError(f"missing field(s): {', '.join(missing)}")
    extra = len(set(obj) - set(BLOB_FIELDS))
    if extra:
        raise BlobError(f"{extra} unexpected field(s); the blob holds exactly {', '.join(BLOB_FIELDS)}")
    if type(obj["version"]) is not int or obj["version"] != BLOB_VERSION:
        raise BlobError(f"unsupported blob version (this launcher reads version {BLOB_VERSION})")
    _check(obj["job_key"], obj["hf_token"])
    return Secrets(obj["job_key"], obj["hf_token"])


def read_job_key(text: str) -> str:
    """The identity from a job key file (make_blob.py new-job writes one): '#' comment lines, then
    exactly one age X25519 identity line."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) != 1 or not is_identity(lines[0]):
        raise BlobError("the job key file must hold exactly one age X25519 identity line")
    return lines[0]


ARMOR_BEGIN = "-----BEGIN AGE ENCRYPTED FILE-----"
ARMOR_END = "-----END AGE ENCRYPTED FILE-----"
ARMOR_COLS = 64
# The launcher's slot holds one small envelope: a header of one or two stanzas and one payload chunk.
ARMOR_MAX = 16 * 1024


def b64_raw(data: bytes) -> str:
    """age header base64: standard alphabet, no padding."""
    return base64.b64encode(data).decode("ascii").rstrip("=")


def b64_raw_decode(s: str) -> bytes:
    """Strict inverse of b64_raw: no padding, no whitespace, canonical trailing bits (re-encodes to the input)."""
    if not s.isascii() or "=" in s or len(s) % 4 == 1:
        raise ValueError("not canonical unpadded base64")
    try:
        out = base64.b64decode(s + "=" * (-len(s) % 4), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("not canonical unpadded base64") from None
    if b64_raw(out) != s:
        raise ValueError("not canonical unpadded base64")
    return out


def armor(data: bytes) -> str:
    """age ASCII armor of a binary age file, as `age -a` writes it, with a final newline."""
    b = base64.b64encode(data).decode("ascii")
    lines = [b[i:i + ARMOR_COLS] for i in range(0, len(b), ARMOR_COLS)]
    return "\n".join([ARMOR_BEGIN, *lines, ARMOR_END]) + "\n"


def dearmor(text: str) -> bytes:
    """The binary age file in an armored block, or ValueError. Whitespace around the block and CRLF line ends are
    accepted; anything else non-canonical is refused (every line but the last exactly 64 columns, padded base64)."""
    if not isinstance(text, str) or not text.isascii() or len(text) > ARMOR_MAX:
        raise ValueError("not age armor")
    lines = text.strip().replace("\r\n", "\n").split("\n")
    if len(lines) < 3 or lines[0] != ARMOR_BEGIN or lines[-1] != ARMOR_END:
        raise ValueError("not age armor")
    body = lines[1:-1]
    if any(len(ln) != ARMOR_COLS for ln in body[:-1]) or not 0 < len(body[-1]) <= ARMOR_COLS:
        raise ValueError("not age armor")
    joined = "".join(body)
    try:
        data = base64.b64decode(joined, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("not age armor") from None
    if base64.b64encode(data).decode("ascii") != joined:
        raise ValueError("not age armor")
    return data


SEAL_VERSION = 1
SEAL_FIELDS = ("version", "job", "key_id", "blob")
KEY_ID_LEN = 16
# open_envelope's refusals, the whole set (launch.py prints them on a progress line).
ENVELOPE_MALFORMED = "the envelope is malformed"
ENVELOPE_OTHER_KEY = "sealed to another key id"
ENVELOPE_OTHER_JOB = "sealed for another job"
ENVELOPE_BAD_BLOB = "the blob inside is malformed"
ENVELOPE_REASONS = (ENVELOPE_MALFORMED, ENVELOPE_OTHER_KEY, ENVELOPE_OTHER_JOB, ENVELOPE_BAD_BLOB)


def seal_envelope(job: str, key_id: str, blob_text: str) -> bytes:
    """The plaintext make_blob.py seals: binds the blob to one job and one ephemeral recipient."""
    if not isinstance(job, str) or not job or not job.isascii() or any(c.isspace() for c in job):
        raise BlobError("bad job name")
    if not isinstance(key_id, str) or len(key_id) != KEY_ID_LEN or any(c not in "0123456789abcdef" for c in key_id):
        raise BlobError("bad key id")
    decode(blob_text)  # refuse to seal a malformed blob
    return json.dumps({"version": SEAL_VERSION, "job": job, "key_id": key_id, "blob": blob_text.strip()},
                      sort_keys=True, separators=(",", ":")).encode()


def open_envelope(raw: bytes, job: str, key_id: str) -> Secrets:
    """The secrets in a decrypted envelope, or BlobError: refused when it was sealed for another job or to another
    key (a replayed or substituted ciphertext), before the blob inside is decoded."""
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except (UnicodeDecodeError, ValueError, RecursionError, AttributeError):  # BlobError (a duplicate) included
        raise BlobError(ENVELOPE_MALFORMED) from None
    if not isinstance(obj, dict) or set(obj) != set(SEAL_FIELDS) or type(obj["version"]) is not int \
            or obj["version"] != SEAL_VERSION or not isinstance(obj["blob"], str):
        raise BlobError(ENVELOPE_MALFORMED)
    if obj["key_id"] != key_id:
        raise BlobError(ENVELOPE_OTHER_KEY)
    if obj["job"] != job:
        raise BlobError(ENVELOPE_OTHER_JOB)
    try:
        return decode(obj["blob"])
    except BlobError:
        raise BlobError(ENVELOPE_BAD_BLOB) from None
