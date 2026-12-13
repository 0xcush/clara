"""Signing keys: a passphrase-encrypted PKCS#8 PEM Ed25519 key, an Ed25519 key held by
ssh-agent, or, only on explicit request, an unencrypted PKCS#8 PEM.

Passphrases come from an environment variable or a file descriptor, never from argv, which
other users can read in ``/proc``. Key files must be regular files owned by the caller and
closed to group and others; the check is made on the open descriptor, so a swap between
check and read is not possible.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

# RFC 7468 labels: PKCS#8 EncryptedPrivateKeyInfo and unencrypted PrivateKeyInfo.
ENCRYPTED_PKCS8 = b"-----BEGIN ENCRYPTED PRIVATE KEY-----"
PLAIN_PKCS8 = b"-----BEGIN PRIVATE KEY-----"
_MAX_KEY_FILE = 64 * 1024


class SigningKeyError(ValueError):
    pass


def passphrase_from_env(name: str) -> bytes:
    value = os.environ.get(name)
    if value is None:
        raise SigningKeyError(f"passphrase variable {name} is not set")
    if not value:
        raise SigningKeyError(f"passphrase variable {name} is empty")
    return value.encode("utf-8")


def passphrase_from_fd(fd: int) -> bytes:
    """Everything readable from ``fd`` up to EOF, without one trailing newline."""
    with os.fdopen(fd, "rb", closefd=True) as f:
        value = f.read(_MAX_KEY_FILE)
    value = value.removesuffix(b"\n").removesuffix(b"\r")
    if not value:
        raise SigningKeyError(f"no passphrase on file descriptor {fd}")
    return value


def _read_key_file(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SigningKeyError(f"{path}: not a regular file")
        if st.st_uid != os.getuid():
            raise PermissionError(f"{path}: signing key is not owned by the current user")
        if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise PermissionError(f"{path}: signing key must not be accessible to group or others (chmod 600)")
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read(_MAX_KEY_FILE + 1)
    finally:
        os.close(fd)


def load_private_key(
    path: str | os.PathLike, passphrase: bytes | None = None, *, allow_unencrypted: bool = False
) -> Ed25519PrivateKey:
    p = Path(path)
    data = _read_key_file(p)
    if len(data) > _MAX_KEY_FILE:
        raise SigningKeyError(f"{p}: too large for a key file")
    head = data.lstrip()
    if head.startswith(ENCRYPTED_PKCS8):
        if passphrase is None:
            raise SigningKeyError(f"{p}: encrypted key; give the passphrase with --passphrase-env or --passphrase-fd")
        try:
            key = serialization.load_pem_private_key(data, password=passphrase)
        except ValueError:
            raise SigningKeyError(f"{p}: cannot decrypt the key (wrong passphrase or corrupt file)") from None
    elif head.startswith(PLAIN_PKCS8):
        if not allow_unencrypted:
            raise SigningKeyError(f"{p}: unencrypted key refused; pass --allow-unencrypted-key to use it anyway")
        if passphrase is not None:
            raise SigningKeyError(f"{p}: a passphrase was given but the key is not encrypted")
        key = serialization.load_pem_private_key(data, password=None)
    else:
        raise SigningKeyError(f"{p}: not a PKCS#8 PEM private key")
    if not isinstance(key, Ed25519PrivateKey):
        raise SigningKeyError(f"{p}: not an Ed25519 private key")
    return key


def load_ssh_public_key(path: str | os.PathLike) -> Ed25519PublicKey:
    """An OpenSSH ``ssh-ed25519 AAAA... comment`` line, naming which agent key signs."""
    key = serialization.load_ssh_public_key(Path(path).read_bytes().strip())
    if not isinstance(key, Ed25519PublicKey):
        raise SigningKeyError(f"{path}: not an ssh-ed25519 public key")
    return key
