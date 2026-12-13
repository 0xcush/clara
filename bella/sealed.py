"""Kernel side of the sealed paste, the launcher's primary key entry (TESTBED.md, "Sealed paste").

The testbed's page reaches the kernel only by plain cell execution (a testbed launch: no comm, no
terminal, no stdin, no ipywidgets). So the secrets blob travels in a cell source, encrypted: launch.py makes an
X25519 identity here, in kernel memory, and prints its age recipient; the operator seals the blob to it on their own
machine (keys/make_blob.py seal) and pastes the armored age file into the cell's BELLA_SEALED slot; the next run of the
cell opens it here and launch.py drops the identity. One identity opens one paste: success or failure, it is gone
and launch.py makes a new one. A kernel restart loses it, and every ciphertext sealed to it is then useless.

Format: standard age v1 (the C2SP age spec), ASCII-armored: X25519 recipient stanzas (HKDF-SHA256 with salt
share||recipient and info `age-encryption.org/v1/X25519`, ChaCha20-Poly1305 with a zero nonce over the 16-byte file
key), the header HMAC-SHA256 under HKDF(file key, "header"), and ChaCha20-Poly1305 STREAM chunks of 64 KiB under
HKDF(file key, nonce, "payload"). Stanzas of other types (rage's grease) are skipped. `age -r RECIPIENT -a` writes the
same format. The primitives are the image's `cryptography` (50.x, measured 2026-10-29), under the image interpreter
that runs the kernel; nothing here is installed on the node. The identity's private bytes are never extracted from
the OpenSSL key object; dropping it frees that object, and whether the allocator overwrites the memory is not
something Python can promise (heuristic). Errors name the failing check from a fixed set and never hold any part of
the input.
"""

from __future__ import annotations

import hashlib
import hmac
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keys import blob  # noqa: E402

CRYPTOGRAPHY_SERIES = "50."
VERSION_LINE = b"age-encryption.org/v1\n"
X25519_INFO = b"age-encryption.org/v1/X25519"
CHUNK = 64 * 1024
TAG = 16
MAX_STANZAS = 8
MAX_ARG = 128
MAX_BODY = 4096
MAC_LEN = 32

# The refusal reasons, the whole set: launch.py prints them on a progress line (heartbeat.PROGRESS_RE lists them).
NOT_ARMOR = "not age armor"
BAD_HEADER = "not an age v1 header"
WRONG_KEY = "not sealed to this kernel's key"
BAD_MAC = "header MAC mismatch"
BAD_PAYLOAD = "payload does not authenticate"
REASONS = (NOT_ARMOR, BAD_HEADER, WRONG_KEY, BAD_MAC, BAD_PAYLOAD)


class SealedError(ValueError):
    """A refused sealed blob. The message is one of REASONS."""


def runtime_problem() -> str | None:
    """None when the image's `cryptography` is importable here, in the 50.x series, with the primitives this module
    uses; else what is wrong. launch.py and preflight.py --live fail closed on it."""
    try:
        import cryptography
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey  # noqa: F401
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305  # noqa: F401
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: F401
    except Exception as e:  # noqa: BLE001 - any failure is the finding
        return f"cryptography does not import ({type(e).__name__})"
    v = getattr(cryptography, "__version__", "")
    if not (isinstance(v, str) and v.startswith(CRYPTOGRAPHY_SERIES)):
        return f"cryptography {v if isinstance(v, str) and v.isascii() and len(v) < 32 else '?'} is not the image's " \
               f"{CRYPTOGRAPHY_SERIES}x"
    return None


def _hkdf(ikm: bytes, salt: bytes, info: bytes) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt or None, info=info).derive(ikm)


def _vchar(s: bytes) -> bool:
    return 0 < len(s) <= MAX_ARG and all(0x21 <= c <= 0x7E for c in s)


def parse_header(data: bytes) -> tuple[list[tuple[list[bytes], bytes]], bytes, bytes, bytes]:
    """(stanzas as (args, body), the MACed header bytes, the MAC, the payload) of a binary age v1 file."""
    if not data.startswith(VERSION_LINE):
        raise SealedError(BAD_HEADER)
    pos, stanzas = len(VERSION_LINE), []
    try:
        while data.startswith(b"-> ", pos):
            end = data.index(b"\n", pos)
            args = data[pos + 3:end].split(b" ")
            if not all(_vchar(a) for a in args) or len(stanzas) >= MAX_STANZAS:
                raise SealedError(BAD_HEADER)
            pos, body = end + 1, b""
            while True:
                end = data.index(b"\n", pos)
                line = data[pos:end]
                pos = end + 1
                if len(line) > 64 or not line.isascii():
                    raise SealedError(BAD_HEADER)
                body += line
                if len(body) > MAX_BODY:
                    raise SealedError(BAD_HEADER)
                if len(line) < 64:
                    break
            stanzas.append((args, blob.b64_raw_decode(body.decode("ascii"))))
        if not stanzas or not data.startswith(b"--- ", pos):
            raise SealedError(BAD_HEADER)
        end = data.index(b"\n", pos)
        mac = blob.b64_raw_decode(data[pos + 4:end].decode("ascii"))
    except ValueError:  # index(), b64_raw_decode(), decode(), and the SealedErrors above (all BAD_HEADER)
        raise SealedError(BAD_HEADER) from None
    if len(mac) != MAC_LEN:
        raise SealedError(BAD_HEADER)
    return stanzas, data[:pos + 3], mac, data[end + 1:]


def _unwrap(stanzas, key) -> bytes:
    """The file key from the first X25519 stanza `key` opens, or WRONG_KEY."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    ours = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    for args, body in stanzas:
        if args[0] != b"X25519":
            continue
        try:
            if len(args) != 2:
                raise SealedError(BAD_HEADER)
            share = blob.b64_raw_decode(args[1].decode("ascii"))
        except ValueError:
            raise SealedError(BAD_HEADER) from None
        if len(share) != 32 or len(body) != 32:
            raise SealedError(BAD_HEADER)
        try:
            shared = key.exchange(X25519PublicKey.from_public_bytes(share))
        except ValueError:  # a low-order share: cryptography refuses the all-zero shared secret
            continue
        if shared == bytes(32):
            continue
        try:
            file_key = ChaCha20Poly1305(_hkdf(shared, share + ours, X25519_INFO)).decrypt(bytes(12), body, None)
        except InvalidTag:
            continue
        if len(file_key) == 16:
            return file_key
    raise SealedError(WRONG_KEY)


def open_age(data: bytes, key) -> bytes:
    """The plaintext of a binary age file for the X25519 private key object `key`, or SealedError."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

    stanzas, header, mac, payload = parse_header(data)
    file_key = _unwrap(stanzas, key)
    if not hmac.compare_digest(hmac.new(_hkdf(file_key, b"", b"header"), header, hashlib.sha256).digest(), mac):
        raise SealedError(BAD_MAC)
    if len(payload) < 16 + TAG:
        raise SealedError(BAD_PAYLOAD)
    nonce, rest = payload[:16], payload[16:]
    aead = ChaCha20Poly1305(_hkdf(file_key, nonce, b"payload"))
    out, n = [], 0
    while True:
        chunk, rest = rest[:CHUNK + TAG], rest[CHUNK + TAG:]
        last = not rest
        try:
            pt = aead.decrypt(n.to_bytes(11, "big") + (b"\x01" if last else b"\x00"), chunk, None)
        except InvalidTag:
            raise SealedError(BAD_PAYLOAD) from None
        if last and not pt and n:  # a final chunk is empty only when the whole payload is
            raise SealedError(BAD_PAYLOAD)
        out.append(pt)
        if last:
            return b"".join(out)
        n += 1


def open_armored(text: str, key) -> bytes:
    try:
        data = blob.dearmor(text)
    except ValueError:
        raise SealedError(NOT_ARMOR) from None
    return open_age(data, key)


class Ephemeral:
    """An X25519 identity that exists only in this object, for one open(). Its repr names the public key id only;
    the private bytes are never extracted from the key object."""

    __slots__ = ("_key", "recipient", "key_id")

    def __init__(self) -> None:
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        self._key = X25519PrivateKey.generate()
        self.recipient = blob.encode_recipient(self._key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
        self.key_id = blob.key_id(self.recipient)

    def __repr__(self) -> str:
        return f"Ephemeral(key_id={self.key_id}, {'live' if self._key is not None else 'used'})"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError("an ephemeral identity is not picklable")

    @property
    def live(self) -> bool:
        return self._key is not None

    def open(self, text: str) -> bytes:
        """The plaintext sealed to this identity; the identity is dropped first, so it serves one call whatever the
        outcome. SealedError (WRONG_KEY on a second call) otherwise."""
        key, self._key = self._key, None
        if key is None:
            raise SealedError(WRONG_KEY)
        try:
            return open_armored(text, key)
        finally:
            del key
