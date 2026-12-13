"""Signing key custody: encrypted PKCS#8 by default, ssh-agent optionally, unencrypted only on request.

Every key and passphrase here is generated per test run and lives in a pytest temp dir.
"""

from __future__ import annotations

import os
import secrets
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from helpers import base_case, key_from_seed, sign_case, write_keypair

from clara_receipts import dsse, keys, sshagent
from clara_receipts.cli import main
from clara_receipts.sshagent import _Reader, _string
from clara_receipts.receipt import build_predicate, build_receipt, build_statement, sign_statement
from clara_receipts_verify.check import verify

SEED = b"\x0c" * 32
ENV = "CLARA_TEST_KEY_PASSPHRASE"


@pytest.fixture
def passphrase() -> bytes:
    return secrets.token_hex(16).encode()


@pytest.fixture
def encrypted(tmp_path, passphrase):
    priv, pub, key = write_keypair(tmp_path, SEED, passphrase)
    return priv, pub, key


def _cli_pubkey(capsys, *args) -> tuple[int, str]:
    code = main(["pubkey", *args])
    return code, capsys.readouterr().err


def test_encrypted_key_loads_with_its_passphrase(encrypted, passphrase):
    priv, _, key = encrypted
    assert priv.read_bytes().startswith(keys.ENCRYPTED_PKCS8)
    loaded = keys.load_private_key(priv, passphrase)
    assert dsse.keyid(loaded.public_key()) == dsse.keyid(key.public_key())


def test_encrypted_key_wrong_passphrase_refused(encrypted, passphrase):
    priv, _, _ = encrypted
    with pytest.raises(keys.SigningKeyError, match="cannot decrypt") as e:
        keys.load_private_key(priv, passphrase + b"x")
    assert passphrase.decode() not in str(e.value)


def test_encrypted_key_without_passphrase_refused(encrypted):
    priv, _, _ = encrypted
    with pytest.raises(keys.SigningKeyError, match="encrypted key"):
        keys.load_private_key(priv)


def test_passphrase_from_env(monkeypatch, passphrase):
    monkeypatch.setenv(ENV, passphrase.decode())
    assert keys.passphrase_from_env(ENV) == passphrase


def test_passphrase_env_missing_or_empty_refused(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    with pytest.raises(keys.SigningKeyError, match="not set"):
        keys.passphrase_from_env(ENV)
    monkeypatch.setenv(ENV, "")
    with pytest.raises(keys.SigningKeyError, match="empty"):
        keys.passphrase_from_env(ENV)


def test_passphrase_from_fd(passphrase):
    r, w = os.pipe()
    os.write(w, passphrase + b"\n")
    os.close(w)
    assert keys.passphrase_from_fd(r) == passphrase
    r, w = os.pipe()
    os.close(w)
    with pytest.raises(keys.SigningKeyError, match="no passphrase"):
        keys.passphrase_from_fd(r)


def test_unencrypted_key_requires_flag(tmp_path):
    priv, _, key = write_keypair(tmp_path, SEED)
    with pytest.raises(keys.SigningKeyError, match="--allow-unencrypted-key"):
        keys.load_private_key(priv)
    loaded = keys.load_private_key(priv, allow_unencrypted=True)
    assert dsse.keyid(loaded.public_key()) == dsse.keyid(key.public_key())
    with pytest.raises(keys.SigningKeyError, match="not encrypted"):
        keys.load_private_key(priv, b"unused", allow_unencrypted=True)


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o660, 0o601])
@pytest.mark.parametrize("encrypt", [True, False], ids=["encrypted", "unencrypted"])
def test_key_readable_by_others_refused(tmp_path, passphrase, mode, encrypt):
    priv, _, _ = write_keypair(tmp_path, SEED, passphrase if encrypt else None)
    os.chmod(priv, mode)
    with pytest.raises(PermissionError, match="chmod 600"):
        keys.load_private_key(priv, passphrase if encrypt else None, allow_unencrypted=True)


def test_key_symlink_and_non_pkcs8_refused(tmp_path, passphrase):
    priv, _, _ = write_keypair(tmp_path, SEED, passphrase)
    link = tmp_path / "link.pem"
    link.symlink_to(priv)
    with pytest.raises(OSError):
        keys.load_private_key(link, passphrase)
    openssh = tmp_path / "openssh"
    fd = os.open(openssh, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(
            key_from_seed(SEED).private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.OpenSSH,
                serialization.NoEncryption(),
            )
        )
    with pytest.raises(keys.SigningKeyError, match="not a PKCS#8"):
        keys.load_private_key(openssh, allow_unencrypted=True)


def test_non_ed25519_key_refused(tmp_path, passphrase):
    p = tmp_path / "p256.pem"
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(
            ec.generate_private_key(ec.SECP256R1()).private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.BestAvailableEncryption(passphrase),
            )
        )
    with pytest.raises(keys.SigningKeyError, match="not an Ed25519"):
        keys.load_private_key(p, passphrase)


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl not installed")
def test_openssl_genpkey_encrypted_key_loads(tmp_path, passphrase):
    """The key the README tells the operator to make with openssl."""
    out = tmp_path / "k.pem"
    env = {**os.environ, ENV: passphrase.decode()}
    subprocess.run(
        ["openssl", "genpkey", "-algorithm", "ed25519", "-aes-256-cbc", "-pass", f"env:{ENV}", "-out", str(out)],
        check=True, capture_output=True, env=env,
    )
    os.chmod(out, 0o600)
    assert out.read_bytes().startswith(keys.ENCRYPTED_PKCS8)
    keys.load_private_key(out, passphrase)


def test_cli_has_no_option_that_takes_a_passphrase_value():
    for cmd in ("sign", "pubkey"):
        with pytest.raises(SystemExit):
            main([cmd, "--key", "k.pem", "--passphrase", "x"])
        with pytest.raises(SystemExit):
            main([cmd, "--key", "k.pem", "--password", "x"])


def test_cli_key_sources(encrypted, passphrase, monkeypatch, capsys):
    priv, _, key = encrypted
    want = dsse.keyid(key.public_key())
    monkeypatch.delenv(ENV, raising=False)
    code, err = _cli_pubkey(capsys, "--key", str(priv), "--passphrase-env", ENV)
    assert code == 2 and "not set" in err
    monkeypatch.setenv(ENV, passphrase.decode() + "x")
    code, err = _cli_pubkey(capsys, "--key", str(priv), "--passphrase-env", ENV)
    assert code == 2 and "cannot decrypt" in err and passphrase.decode() not in err
    monkeypatch.setenv(ENV, passphrase.decode())
    code, err = _cli_pubkey(capsys, "--key", str(priv), "--passphrase-env", ENV)
    assert code == 0 and want in err
    r, w = os.pipe()
    os.write(w, passphrase)
    os.close(w)
    code, err = _cli_pubkey(capsys, "--key", str(priv), "--passphrase-fd", str(r))
    assert code == 0 and want in err
    code, err = _cli_pubkey(capsys, "--key", str(priv))
    assert code == 2 and "encrypted key" in err


def test_cli_unencrypted_key_needs_flag_and_mode_600(tmp_path, capsys):
    priv, _, key = write_keypair(tmp_path, SEED)
    code, err = _cli_pubkey(capsys, "--key", str(priv))
    assert code == 2 and "--allow-unencrypted-key" in err
    code, err = _cli_pubkey(capsys, "--key", str(priv), "--allow-unencrypted-key")
    assert code == 0 and dsse.keyid(key.public_key()) in err
    os.chmod(priv, 0o644)
    code, err = _cli_pubkey(capsys, "--key", str(priv), "--allow-unencrypted-key")
    assert code == 2 and "chmod 600" in err


class FakeAgent:
    """The agent side of RFC 9987 for list-identities and sign, over a socketpair per connection,
    so the client's framing and parsing run where the sandbox forbids binding AF_UNIX sockets."""

    def __init__(self, held: list, reply=None, mangle=None):
        self.held = held
        self.reply = reply  # overrides the sign reply body, to test error handling
        self.mangle = mangle  # (signature, data) -> raw signature bytes the agent returns

    def connect(self) -> socket.socket:
        client, server = socket.socketpair()
        threading.Thread(target=self._serve, args=(server,), daemon=True).start()
        return client

    def _serve(self, s: socket.socket) -> None:
        with s:
            n = struct.unpack(">I", _recv(s, 4))[0]
            msg = _recv(s, n)
            if msg[0] == sshagent.REQUEST_IDENTITIES:
                body = bytes([sshagent.IDENTITIES_ANSWER]) + struct.pack(">I", len(self.held))
                for key in self.held:
                    body += _string(sshagent.key_blob(key.public_key())) + _string(b"test")
            elif msg[0] == sshagent.SIGN_REQUEST:
                r = _Reader(msg[1:])
                blob, data, flags = r.string(), r.string(), r.u32()
                key = next(k for k in self.held if sshagent.key_blob(k.public_key()) == blob)
                raw = key.sign(data)
                if self.mangle is not None:
                    raw = self.mangle(raw, data)
                sig = _string(sshagent.KEY_TYPE) + _string(raw)
                body = self.reply if self.reply is not None else bytes([sshagent.SIGN_RESPONSE]) + _string(sig)
                assert flags == 0
            else:
                body = bytes([5])
            s.sendall(_string(body))


def _recv(s: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        buf += s.recv(n - len(buf))
    return buf


def test_ssh_agent_protocol_signs_the_same_envelope():
    agent_key = sshagent.AgentKey(key_from_seed(SEED).public_key(), connect=FakeAgent([key_from_seed(SEED)]).connect)
    case = base_case()
    via_agent = sign_statement(build_statement(build_predicate(**case["kwargs"])), agent_key)
    assert via_agent == sign_case(case, key_from_seed(SEED))[1]


def test_ssh_agent_protocol_errors():
    pub = key_from_seed(SEED).public_key()
    with pytest.raises(keys.SigningKeyError, match="does not hold"):
        sshagent.AgentKey(pub, connect=FakeAgent([key_from_seed(b"\x0d" * 32)]).connect)
    other_sig = _string(sshagent.KEY_TYPE) + _string(key_from_seed(b"\x0d" * 32).sign(b"x"))
    for reply, match in [
        (bytes([5]), "refused to sign"),
        (bytes([sshagent.SIGN_RESPONSE]) + _string(other_sig), "does not verify"),
        (bytes([sshagent.SIGN_RESPONSE]) + _string(_string(b"ssh-rsa") + _string(bytes(64))), "not ssh-ed25519"),
        (bytes([sshagent.SIGN_RESPONSE]) + _string(other_sig)[:-1], "truncated"),
        (bytes([sshagent.SIGN_RESPONSE]) + _string(other_sig) + b"\x00", "trailing"),
    ]:
        agent = FakeAgent([key_from_seed(SEED)])
        agent_key = sshagent.AgentKey(pub, connect=agent.connect)
        agent.reply = reply
        with pytest.raises(keys.SigningKeyError, match=match):
            agent_key.sign(b"data")


OTHER = key_from_seed(b"\x0d" * 32)


@pytest.mark.parametrize(
    ("mangle", "match"),
    [
        (lambda sig, data: OTHER.sign(data), "does not verify"),
        (lambda sig, data: sig + b"\x00", "65 bytes, not 64"),
        (lambda sig, data: sig[:63], "63 bytes, not 64"),
    ],
    ids=["other_key", "trailing_bytes", "63_bytes"],
)
def test_ssh_agent_bad_signature_never_reaches_a_receipt(mangle, match):
    agent = FakeAgent([key_from_seed(SEED)], mangle=mangle)
    agent_key = sshagent.AgentKey(key_from_seed(SEED).public_key(), connect=agent.connect)
    case = base_case()
    with pytest.raises(keys.SigningKeyError, match=match):
        build_receipt(agent_key, **case["kwargs"])
    with pytest.raises(keys.SigningKeyError, match=match):
        sign_statement(build_statement(build_predicate(**case["kwargs"])), agent_key)


def _af_unix_allowed() -> bool:
    try:
        socket.socket(socket.AF_UNIX).close()
    except OSError:
        return False
    return True


@pytest.fixture
def agent():
    """A real ssh-agent, stopped after the test. Its socket sits in a short temp dir because
    AF_UNIX paths are limited to 108 bytes."""
    if shutil.which("ssh-agent") is None or shutil.which("ssh-add") is None:
        pytest.skip("ssh-agent not installed")
    if not _af_unix_allowed():
        pytest.skip("AF_UNIX sockets are not permitted here (sandbox); FakeAgent tests cover the protocol")
    sock_dir = Path(tempfile.mkdtemp(prefix="ag"))
    sock = sock_dir / "s"
    proc = subprocess.Popen(["ssh-agent", "-D", "-a", str(sock)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.05)
        else:
            pytest.fail("ssh-agent did not start")
        yield str(sock)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        shutil.rmtree(sock_dir, ignore_errors=True)


def _ssh_add(tmp_path, sock: str, seed: bytes) -> None:
    key_file = tmp_path / f"id_{seed.hex()[:8]}"
    fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(
            key_from_seed(seed).private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.OpenSSH, serialization.NoEncryption()
            )
        )
    subprocess.run(["ssh-add", "-q", str(key_file)], check=True, capture_output=True, env={**os.environ, "SSH_AUTH_SOCK": sock})


def _ssh_pub(tmp_path, seed: bytes):
    pub = key_from_seed(seed).public_key()
    path = tmp_path / f"id_{seed.hex()[:8]}.pub"
    path.write_bytes(pub.public_bytes(serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH) + b" test\n")
    return path


def test_ssh_agent_signs_the_same_envelope(tmp_path, agent):
    _ssh_add(tmp_path, agent, SEED)
    agent_key = sshagent.AgentKey(keys.load_ssh_public_key(_ssh_pub(tmp_path, SEED)), agent)
    case = base_case()
    statement = build_statement(build_predicate(**case["kwargs"]))
    via_agent = sign_statement(statement, agent_key)
    # Ed25519 is deterministic: the agent's envelope is byte-identical to signing with the key in hand.
    assert via_agent == sign_case(case, key_from_seed(SEED))[1]
    pub = dsse.public_pem(key_from_seed(SEED).public_key())
    assert verify(via_agent, pub, case["manifest_bytes"], case["artefacts"], require_artefacts=True)["ok"]


def test_ssh_agent_without_the_key_refused(tmp_path, agent):
    _ssh_add(tmp_path, agent, b"\x0d" * 32)
    with pytest.raises(keys.SigningKeyError, match="does not hold"):
        sshagent.AgentKey(keys.load_ssh_public_key(_ssh_pub(tmp_path, SEED)), agent)


def test_ssh_agent_cli(tmp_path, agent, monkeypatch, capsys):
    _ssh_add(tmp_path, agent, SEED)
    monkeypatch.setenv("SSH_AUTH_SOCK", agent)
    code, err = _cli_pubkey(capsys, "--ssh-agent-key", str(_ssh_pub(tmp_path, SEED)))
    assert code == 0 and dsse.keyid(key_from_seed(SEED).public_key()) in err


def test_ssh_agent_cli_option_errors(tmp_path, monkeypatch, capsys):
    pub = _ssh_pub(tmp_path, SEED)
    code, err = _cli_pubkey(capsys, "--ssh-agent-key", str(pub), "--allow-unencrypted-key")
    assert code == 2 and "apply to --key only" in err
    monkeypatch.setenv("CLARA_TEST_UNUSED", "x")
    code, err = _cli_pubkey(capsys, "--ssh-agent-key", str(pub), "--passphrase-env", "CLARA_TEST_UNUSED")
    assert code == 2 and "apply to --key only" in err
    monkeypatch.delenv("SSH_AUTH_SOCK", raising=False)
    code, err = _cli_pubkey(capsys, "--ssh-agent-key", str(pub))
    assert code == 2 and "SSH_AUTH_SOCK" in err

