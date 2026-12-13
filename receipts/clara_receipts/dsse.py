"""DSSE v1 envelopes signed with Ed25519.

The signature covers ``PAE(payloadType, payload)``, never a re-serialisation of the
payload, so the payload bytes are exactly what was signed. The envelope itself is
written as JCS with standard padded base64.
"""

from __future__ import annotations

import base64
import hashlib
from typing import Protocol

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from clara_receipts import jcs

INTOTO_PAYLOAD_TYPE = "application/vnd.in-toto+json"


class Signer(Protocol):
    """``Ed25519PrivateKey`` or ``sshagent.AgentKey``."""

    def public_key(self) -> Ed25519PublicKey: ...

    def sign(self, data: bytes) -> bytes: ...


def pae(payload_type: str, body: bytes) -> bytes:
    t = payload_type.encode("utf-8")
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(body), body)


def raw_public_key(public_key: Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def keyid(public_key: Ed25519PublicKey) -> str:
    return hashlib.sha256(raw_public_key(public_key)).hexdigest()


def public_pem(public_key: Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)


def sign(payload_type: str, body: bytes, private_key: Signer) -> dict:
    sig = private_key.sign(pae(payload_type, body))
    return {
        "payload": base64.b64encode(body).decode("ascii"),
        "payloadType": payload_type,
        "signatures": [{"keyid": keyid(private_key.public_key()), "sig": base64.b64encode(sig).decode("ascii")}],
    }


def envelope_bytes(envelope: dict) -> bytes:
    return jcs.dumps(envelope)
