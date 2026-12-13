"""crypto.py: two-recipient encryption, where the job identity may come from, the wipe."""

import os
import shutil
import signal
import subprocess
import sys
import time

import pyrage
import pytest
from pyrage import x25519

import bella_testlib as lib
import crypto
from crypto import CryptoError, Vault


def files_under(root):
    return [p for p in root.rglob("*") if p.is_file()]


@pytest.mark.contract
def test_enc_roundtrip_and_no_key_on_disk(keys, monkeypatch):
    keys.place_keyfile()
    v = Vault(keys.root / "out")
    payload = os.urandom(3 << 20)
    path = v.write_bytes("ckpt/step-000001.age", payload)
    assert v.read_bytes(path) == payload
    assert keys.decrypt(path, keys.operator) == payload  # the operator host can always decrypt
    assert keys.decrypt(path, keys.job) == payload  # the node can resume
    assert crypto.age_stanzas(path) == ["X25519", "X25519"]
    # The job identity is on tmpfs only; nothing on the persistent side holds it or the plaintext.
    secret = str(keys.job).encode()
    for f in files_under(keys.root):
        raw = f.read_bytes()
        assert secret not in raw and payload[:64] not in raw, f
    assert crypto.mount_fstype(keys.keyfile) in crypto.TMPFS

    # Same result with the identity in the environment and no key file at all.
    keys.keyfile.unlink()
    monkeypatch.setenv("BELLA_AGE_KEY", str(keys.job))
    assert Vault(keys.root / "out").read_bytes(path) == payload


@pytest.mark.contract
def test_enc_plaintext_only_in_shm(keys):
    keys.place_keyfile()
    v = Vault(keys.root / "out")
    assert keys.shm in v.scratch.parents and crypto.mount_fstype(v.scratch) in crypto.TMPFS
    plain = v.scratch / "adapter.bin"
    plain.write_bytes(b"PK\x03\x04" + b"w" * 1000)
    v.write_file("adapter/adapter.bin.age", plain)
    assert not plain.exists()  # wiped once encrypted
    v.save_torch("ckpt/step-000002.age", {"w": list(range(10))})
    assert v.load_torch("ckpt/step-000002.age") == {"w": list(range(10))}
    back = v.decrypt_to_scratch("adapter/adapter.bin.age", "adapter.bin")
    assert keys.shm in back.parents and back.read_bytes().startswith(b"PK\x03\x04")
    with pytest.raises(CryptoError, match="end in .age"):
        v.write_bytes("ckpt/step-000003.pt", b"x")
    outside = keys.root / "plain.bin"
    outside.write_bytes(b"x")
    with pytest.raises(CryptoError, match="under the shm root"):
        v.write_file("x.age", outside)
    for f in files_under(keys.root / "out"):
        assert f.read_bytes().startswith(b"age-encryption.org/v1\n"), f
    scratch = v.scratch
    v.close()
    assert not scratch.exists()


def test_tamper_is_detected(keys):
    keys.place_keyfile()
    v = Vault(keys.root / "out")
    p = v.write_bytes("x.age", b"result " * 1000)
    raw = bytearray(p.read_bytes())
    raw[-10] ^= 1
    p.write_bytes(bytes(raw))
    with pytest.raises((pyrage.DecryptError, OSError)):  # decrypt_io surfaces stream errors as OSError
        v.read_bytes(p)


def test_wrong_identity_is_refused(keys):
    keys.place_keyfile()
    p = Vault(keys.root / "out").write_bytes("x.age", b"result")
    with pytest.raises(pyrage.DecryptError):
        keys.decrypt(p, x25519.Identity.generate())


def test_placeholder_recipient_is_refused(keys, monkeypatch, tmp_path):
    """The committed recipient loads; a placeholder in its place stops every encryption."""
    monkeypatch.delenv("BELLA_RECIPIENT_FILE")
    assert "PLACEHOLDER" not in crypto.RECIPIENT_FILE.read_text()
    assert str(crypto.operator_recipient()).startswith("age1")
    placeholder = tmp_path / "recipient.txt"
    placeholder.write_text("# the operator host age recipient\nPLACEHOLDER\n")
    monkeypatch.setattr(crypto, "RECIPIENT_FILE", placeholder)
    with pytest.raises(CryptoError, match="placeholder"):
        crypto.operator_recipient()
    keys.place_keyfile()
    with pytest.raises(CryptoError, match="placeholder"):
        Vault(keys.root / "out")


def test_key_outside_shm_is_refused(keys, monkeypatch):
    disk_key = keys.root / "job.key"
    fd = os.open(disk_key, os.O_WRONLY | os.O_CREAT, 0o600)
    os.write(fd, (str(keys.job) + "\n").encode())
    os.close(fd)
    monkeypatch.setenv("BELLA_AGE_KEYFILE", str(disk_key))
    with pytest.raises(CryptoError, match="refused"):
        crypto.load_job_identity()
    # A symlink from tmpfs to the disk copy is refused too.
    keys.job_dir.mkdir(mode=0o700)
    keys.keyfile.symlink_to(disk_key)
    monkeypatch.delenv("BELLA_AGE_KEYFILE")
    with pytest.raises(CryptoError, match="not a regular file"):
        crypto.load_job_identity()


def test_key_mode_must_be_0600(keys):
    keys.place_keyfile()
    os.chmod(keys.keyfile, 0o644)
    with pytest.raises(CryptoError, match="0600"):
        crypto.load_job_identity()


def test_shm_root_must_be_tmpfs(keys, monkeypatch):
    if crypto.mount_fstype(keys.root) in crypto.TMPFS:
        pytest.skip("test tmp dir is itself on tmpfs")
    monkeypatch.setenv("BELLA_SHM_ROOT", str(keys.root))
    with pytest.raises(CryptoError, match="not on tmpfs"):
        crypto.shm_root()


CHILD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
from crypto import Vault, exit_on_signal
exit_on_signal()
v = Vault(sys.argv[2])
(v.scratch / "log.txt").write_text("step 1 loss 2.0\n" * 1000)
print(v.scratch, flush=True)
time.sleep(60)
"""


def test_wipe_removes_key_and_plaintext_on_sigterm(keys):
    env = lib.make_env(keys, key_mode="file")
    proc = subprocess.Popen([sys.executable, "-c", CHILD, str(lib.BELLA), str(keys.root / "out")], env=env,
                            stdout=subprocess.PIPE, text=True)
    scratch = proc.stdout.readline().strip()
    assert scratch and os.path.exists(f"{scratch}/log.txt")
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=lib.T(30)) == 143
    assert not os.path.exists(scratch)
    assert keys.keyfile.exists()  # the stage leaves the key; run.sh's exit wipes it
    r = subprocess.run([sys.executable, str(lib.BELLA / "crypto.py"), "wipe-job"], env=env, timeout=lib.T(30))
    assert r.returncode == 0 and not keys.job_dir.exists()


def test_wipe_overwrites_before_unlink(tmp_path, monkeypatch):
    p = tmp_path / "f"
    p.write_bytes(b"secret" * 100)
    seen = {}
    real_unlink = os.unlink

    def spy(path, *a, **k):
        seen["content"] = open(path, "rb").read()
        return real_unlink(path, *a, **k)

    monkeypatch.setattr(crypto.os, "unlink", spy)
    crypto.wipe_file(p)
    assert seen["content"] == bytes(600) and not p.exists()


def test_no_job_identity_is_an_error(keys):
    with pytest.raises(CryptoError, match="no job identity"):
        crypto.load_job_identity()


def test_job_identity_from_env_never_reaches_disk(keys, monkeypatch):
    monkeypatch.setenv("BELLA_AGE_KEY", str(keys.job))
    v = Vault(keys.root / "out")
    v.write_text("a.age", "x")
    _ = v.scratch
    time.sleep(0.01)
    secret = str(keys.job).encode()
    for root in (keys.root, keys.shm):
        for f in files_under(root):
            assert secret not in f.read_bytes(), f


def test_symlinked_job_dir_is_refused(keys, tmp_path):
    keys.place_keyfile()
    disk = tmp_path / "persistent"
    disk.mkdir(mode=0o700)
    # The job dir itself replaced by a link to persistent disk.
    os.rename(keys.keyfile, keys.shm / "job.key.bak")
    os.rmdir(keys.job_dir)
    keys.job_dir.symlink_to(disk)
    v = Vault(keys.root / "out", job=keys.job_name, identity=keys.job,
              recipients=[keys.operator.to_public(), keys.job.to_public()])
    with pytest.raises(CryptoError, match="not a real directory"):
        _ = v.scratch
    with pytest.raises(CryptoError, match="not a real directory"):
        crypto.job_dir()
    assert not list(disk.iterdir())
    r = subprocess.run([sys.executable, str(lib.BELLA / "crypto.py"), "dry-keys", "--recipient-out",
                        str(tmp_path / "r.txt")], env=lib.make_env(keys), capture_output=True, text=True,
                        timeout=lib.T(60))
    assert r.returncode == 2 and "not a real directory" in r.stderr and not list(disk.iterdir())
    # wipe-job removes the link, never what it points at.
    (disk / "keep").write_text("x")
    r = subprocess.run([sys.executable, str(lib.BELLA / "crypto.py"), "wipe-job"], env=lib.make_env(keys),
                       timeout=lib.T(60))
    assert r.returncode == 0 and not os.path.lexists(keys.job_dir) and (disk / "keep").exists()

    # A link one level down (the scratch dir), wrong mode, or someone else's dir: refused as well.
    keys.job_dir.mkdir(mode=0o700)
    (keys.job_dir / f"scratch-{os.getpid()}").symlink_to(disk)
    with pytest.raises(CryptoError, match="not a real directory"):
        _ = v.scratch
    os.unlink(keys.job_dir / f"scratch-{os.getpid()}")
    os.chmod(keys.job_dir, 0o755)
    with pytest.raises(CryptoError, match="must be 0700"):
        crypto.job_dir()
    os.chmod(keys.job_dir, 0o700)
    # Not tmpfs: a real directory on disk named as the shm root is refused before any job dir.
    if crypto.fs_type(tmp_path) not in crypto.TMPFS:
        os.environ["BELLA_SHM_ROOT"] = str(tmp_path)
        try:
            with pytest.raises(CryptoError, match="not on tmpfs"):
                crypto.job_dir()
        finally:
            os.environ["BELLA_SHM_ROOT"] = str(keys.shm)
    assert crypto.fs_type(keys.shm) in crypto.TMPFS


def test_recipient_override_only_on_dry_runs(keys, monkeypatch):
    assert str(crypto.operator_recipient()) == str(keys.operator.to_public())  # BELLA_DRY_RUN=1 (fixture)
    monkeypatch.delenv("BELLA_DRY_RUN")
    # The committed keys/recipient.txt, override ignored.
    assert str(crypto.operator_recipient()) == crypto.RECIPIENT_FILE.read_text().split()[-1] != str(keys.operator.to_public())


def test_heartbeat_holds_during_100mb_encrypt(keys):
    import io

    import heartbeat
    from test_heartbeat import Stamped, gaps

    keys.place_keyfile()
    v = Vault(keys.root / "out")
    data = os.urandom(100 * 10**6)
    recipients = [keys.operator.to_public(), keys.job.to_public()]
    out = Stamped()
    spans = []
    with heartbeat.Heartbeat("enc", interval=0.02, stream=out):
        # In memory (BytesIO both ways, as save_torch and pack's hashing feed it): nothing here
        # releases the GIL but the chunked Python-level reads and writes.
        t0 = time.monotonic()
        ct = io.BytesIO()
        crypto.encrypt_stream(io.BytesIO(data), ct, recipients)
        pt = io.BytesIO()
        ct.seek(0)
        crypto.decrypt_stream(ct, pt, [keys.job])
        spans.append((t0, time.monotonic()))
        # Through the vault, to and from disk.
        t0 = time.monotonic()
        p = v.write_bytes("ckpt/step-000001.age", data)
        back = v.read_bytes(p)
        spans.append((t0, time.monotonic()))
    assert pt.getvalue() == data and back == data
    for t0, t1 in spans:
        stamps = [t0] + [t for t, _ in out.lines if t0 <= t <= t1] + [t1]
        # Unchunked, pyrage holds the GIL for the whole in-memory file and the gap equals the
        # encrypt + decrypt time (~0.5 s here); chunked, the beats keep close to their 20 ms pace.
        # Load stretches every gap and the span with it, so the bound is a tenth of the span, 0.15 s floor.
        assert max(gaps(stamps)) <= max(0.15, 0.1 * (t1 - t0)), (t1 - t0, max(gaps(stamps)))


def age_specimens(keys, d):
    """A magic line over plaintext, a real header over a payload age's chunking cannot produce,
    and a real age file to the operator host and job recipients."""
    d.mkdir(parents=True, exist_ok=True)
    fake = d / "magic.age"
    fake.write_bytes(crypto.AGE_MAGIC + b"step 1 loss 2.3\n")
    bad_len = d / "badlen.age"
    bad_len.write_bytes(lib.age_header() + bytes(crypto.AGE_NONCE + crypto.AGE_CHUNK_CT + 8))
    real = d / "real.age"
    real.write_bytes(pyrage.encrypt(b"x" * 70000, [keys.operator.to_public(), keys.job.to_public()]))
    return fake, bad_len, real


@pytest.mark.contract
def test_age_structure_checked(keys, tmp_path):
    import hub
    import manifest
    import preflight

    out = tmp_path / "out"
    fake, bad_len, real = age_specimens(keys, out)
    assert crypto.age_check(fake) == (None, "malformed stanza line")
    assert crypto.age_check(bad_len)[1].endswith("does not fit 64 KiB+16 chunking")
    assert crypto.age_check(real) == (["X25519", "X25519"], None)
    assert sorted(preflight.scan_out(out)) == sorted(
        f"{p}: malformed age file ({crypto.age_check(p)[1]})" for p in (fake, bad_len))
    home = tmp_path / "home"
    home.mkdir()
    for p in (fake, bad_len, real):
        shutil.copyfile(p, home / p.name)
    assert sorted(preflight.scan_sync(home, bundle=None)) == sorted(
        f"{home / p.name}: malformed age file ({crypto.age_check(p)[1]})" for p in (fake, bad_len))
    assert sorted(manifest.check_staged(out)) == sorted(
        f"{p.name}: malformed age file ({crypto.age_check(p)[1]})" for p in (fake, bad_len))
    for p in (fake, bad_len):
        assert not preflight.is_age(p)
        with pytest.raises(hub.HubError, match="refusing"):
            hub.require_age(p)
    hub.require_age(real)
    assert "the operator host checks the MAC" in (lib.BELLA / "THREAT_MODEL.md").read_text()
