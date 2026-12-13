"""DSSE v1 pre-authentication encoding, strict base64, and Ed25519 SPKI PEM parsing.

The only cryptographic primitive borrowed is ``cryptography``'s Ed25519 verify; key
parsing is done here so no other part of that library is involved.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

# DER prefix of SubjectPublicKeyInfo { AlgorithmIdentifier { OID 1.3.101.112 (Ed25519) }, BIT STRING of 32 bytes }.
_SPKI_ED25519 = bytes.fromhex("302a300506032b6570032100")
_PEM = re.compile(rb"\A-----BEGIN PUBLIC KEY-----\r?\n([A-Za-z0-9+/=\r\n]+)-----END PUBLIC KEY-----\r?\n?\Z")
_STD = re.compile(r"\A[A-Za-z0-9+/]*={0,2}\Z")
_URL = re.compile(r"\A[A-Za-z0-9_-]*={0,2}\Z")


def pae(payload_type: str, body: bytes) -> bytes:
    t = payload_type.encode("utf-8")
    return b" ".join([b"DSSEv1", str(len(t)).encode("ascii"), t, str(len(body)).encode("ascii"), body])


def b64decode(s: str) -> bytes:
    """Padded standard or URL-safe base64 (DSSE accepts both); anything else is an error."""
    if not isinstance(s, str) or len(s) % 4:
        raise ValueError("base64 length is not a multiple of 4")
    if _STD.match(s):
        out = base64.b64decode(s, validate=True)
        alt = base64.b64encode(out).decode("ascii")
    elif _URL.match(s):
        out = base64.urlsafe_b64decode(s)
        alt = base64.urlsafe_b64encode(out).decode("ascii")
    else:
        raise ValueError("not base64")
    if alt != s:
        raise ValueError("non-canonical base64 padding bits")
    return out


def raw_public_key_from_pem(pem: bytes) -> bytes:
    m = _PEM.match(pem)
    if not m:
        raise ValueError("not a single PEM PUBLIC KEY block")
    try:
        der = base64.b64decode(re.sub(rb"[\r\n]", b"", m.group(1)), validate=True)
    except binascii.Error as e:
        raise ValueError(f"bad PEM base64: {e}") from None
    if len(der) != 44 or not der.startswith(_SPKI_ED25519):
        raise ValueError("not an Ed25519 SubjectPublicKeyInfo")
    return der[len(_SPKI_ED25519):]


def keyid(raw_public_key: bytes) -> str:
    return hashlib.sha256(raw_public_key).hexdigest()


def ed25519_verify(raw_public_key: bytes, signature: bytes, message: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(raw_public_key).verify(signature, message)
    except (InvalidSignature, ValueError):
        return False
    return True
