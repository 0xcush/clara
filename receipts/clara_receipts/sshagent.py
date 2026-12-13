"""Ed25519 signing through ssh-agent, so the private key never enters this process.

Agent protocol of RFC 9987 (message numbers as in OpenSSH ``authfd.h``): request identities
(11 -> 12), sign request (13 -> 14). An ssh-ed25519 agent signature over ``data`` is the plain
RFC 8032 signature over ``data``, so the DSSE envelope is the same as with the key in hand;
every signature is checked against the public key before it is used.
"""

from __future__ import annotations

import base64
import os
import socket
import struct
from collections.abc import Callable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from clara_receipts.keys import SigningKeyError

REQUEST_IDENTITIES = 11
IDENTITIES_ANSWER = 12
SIGN_REQUEST = 13
SIGN_RESPONSE = 14
MAX_REPLY = 256 * 1024
KEY_TYPE = b"ssh-ed25519"
SIGNATURE_LENGTH = 64  # RFC 8032 section 5.1.6


def _string(b: bytes) -> bytes:
    return struct.pack(">I", len(b)) + b


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise SigningKeyError("ssh-agent: truncated reply")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def u32(self) -> int:
        return struct.unpack(">I", self.take(4))[0]

    def string(self) -> bytes:
        return self.take(self.u32())

    def end(self) -> None:
        if self.pos != len(self.data):
            raise SigningKeyError("ssh-agent: trailing bytes in reply")


def key_blob(public_key: Ed25519PublicKey) -> bytes:
    line = public_key.public_bytes(serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH)
    return base64.b64decode(line.split()[1], validate=True)


def _recv_exact(s: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise SigningKeyError("ssh-agent: connection closed")
        buf += chunk
    return buf


def _exchange(s: socket.socket, msg: bytes) -> bytes:
    s.sendall(_string(msg))
    n = struct.unpack(">I", _recv_exact(s, 4))[0]
    if n == 0 or n > MAX_REPLY:
        raise SigningKeyError(f"ssh-agent: reply length {n} out of range")
    return _recv_exact(s, n)


def _unix_connect(sock_path: str) -> Callable[[], socket.socket]:
    def connect() -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(30)
        s.connect(sock_path)
        return s

    return connect


def _socket_path(sock_path: str | None) -> str:
    path = sock_path or os.environ.get("SSH_AUTH_SOCK")
    if not path:
        raise SigningKeyError("ssh-agent: SSH_AUTH_SOCK is not set")
    return path


def _request(connect: Callable[[], socket.socket], msg: bytes) -> bytes:
    with connect() as s:
        return _exchange(s, msg)


def identities(connect: Callable[[], socket.socket]) -> list[bytes]:
    reply = _Reader(_request(connect, bytes([REQUEST_IDENTITIES])))
    if reply.take(1)[0] != IDENTITIES_ANSWER:
        raise SigningKeyError("ssh-agent: refused to list identities")
    blobs = []
    for _ in range(reply.u32()):
        blobs.append(reply.string())
        reply.string()  # comment
    reply.end()
    return blobs


class AgentKey:
    """Duck-types the two methods of ``Ed25519PrivateKey`` that signing uses. ``connect`` opens
    a stream to the agent; by default the socket at ``sock_path`` or ``$SSH_AUTH_SOCK``."""

    def __init__(
        self,
        public_key: Ed25519PublicKey,
        sock_path: str | None = None,
        *,
        connect: Callable[[], socket.socket] | None = None,
    ):
        self._public = public_key
        self._blob = key_blob(public_key)
        self._connect = connect or _unix_connect(_socket_path(sock_path))
        if self._blob not in identities(self._connect):
            raise SigningKeyError("ssh-agent does not hold the requested ssh-ed25519 key")

    def public_key(self) -> Ed25519PublicKey:
        return self._public

    def sign(self, data: bytes) -> bytes:
        msg = bytes([SIGN_REQUEST]) + _string(self._blob) + _string(data) + struct.pack(">I", 0)
        reply = _Reader(_request(self._connect, msg))
        if reply.take(1)[0] != SIGN_RESPONSE:
            raise SigningKeyError("ssh-agent: refused to sign")
        sig = _Reader(reply.string())
        reply.end()
        if sig.string() != KEY_TYPE:
            raise SigningKeyError("ssh-agent: signature is not ssh-ed25519")
        raw = sig.string()
        sig.end()
        if len(raw) != SIGNATURE_LENGTH:
            raise SigningKeyError(f"ssh-agent: ssh-ed25519 signature is {len(raw)} bytes, not {SIGNATURE_LENGTH}")
        try:
            self._public.verify(raw, data)
        except InvalidSignature:
            raise SigningKeyError("ssh-agent: signature does not verify under the requested key") from None
        return raw
