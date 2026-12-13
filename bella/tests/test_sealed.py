"""The sealed paste (launch.py, sealed.py, keys/make_blob.py seal): the operator's pure-Python ChaCha20-Poly1305 and
HKDF-SHA256 against the RFC vectors and `cryptography`; make_blob's age files against sealed.py, pyrage and the age
CLI (when on PATH); every refusal fixed text, never the input; the identity serves one open.

Vectors: pyca/cryptography's test vectors, cryptography_vectors 50.0.2 (PyPI wheel sha256
51641f03a3eb4edbe9fb68e3a3574d25f86aa502d06391fffa886330d02778a0): KDF/rfc-5869-HKDF-SHA256.txt (RFC 5869 A.1-A.3),
ciphers/ChaCha20/rfc7539.txt (RFC 7539 A.2), poly1305/rfc7539.txt (RFC 7539 A.3), and
ciphers/ChaCha20Poly1305/openssl.txt COUNT 1-2 (OpenSSL's evpciph.txt; the key, nonce and AAD of RFC 7539 A.5, the
second with a wrong tag). RFC 8439 obsoletes RFC 7539 with the same algorithms."""

from __future__ import annotations

import base64
import os
import pickle
import shutil
import subprocess
import sys

import pyrage
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF as CryptoHKDF
from pyrage import x25519

import bella_testlib as lib

from test_launcher import PREFLIGHT_REAPER, SUBREAPER_OK, assert_lines_in_order, assert_subreaper_before_seal

sys.path.insert(0, str(lib.BELLA / "keys"))
import heartbeat  # noqa: E402
import launch  # noqa: E402
import make_blob  # noqa: E402
import sealed  # noqa: E402
from keys import blob  # noqa: E402

from test_blob import run_pty  # noqa: E402

MAKE_BLOB = lib.BELLA / "keys" / "make_blob.py"
JOB = "lora-gemma-2-2b-dolly"
H = bytes.fromhex

HKDF = [  # (ikm, salt, info, length, okm)
    ("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b",
     "000102030405060708090a0b0c", "f0f1f2f3f4f5f6f7f8f9", 42,
     "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"),
    (("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f"
      "303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f"),
     ("606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f808182838485868788898a8b8c8d8e8f"
      "909192939495969798999a9b9c9d9e9fa0a1a2a3a4a5a6a7a8a9aaabacadaeaf"), ("b0b1b2b3b4b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7c8c9cacbcccdcecfd0d1d2d3d4d5d6d7d8d9dadbdcdddedf"
      "e0e1e2e3e4e5e6e7e8e9eaebecedeeeff0f1f2f3f4f5f6f7f8f9fafbfcfdfeff"), 82,
     ("b11e398dc80327a1c8e7f78c596a49344f012eda2d4efad8a050cc4c19afa97c59045a99cac7827271cb41c65e590e09"
      "da3275600c2f09b8367793a9aca3db71cc30c58179ec3e87c14c01d5c1f3434f1d87")),
    ("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b",
     "", "", 42,
     "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8"),
]
CHACHA20 = [  # (key, nonce, initial block counter, plaintext, ciphertext)
    ("0000000000000000000000000000000000000000000000000000000000000000", "000000000000000000000000", 0,
     ("000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
      "00000000000000000000000000000000"),
     ("76b8e0ada0f13d90405d6ae55386bd28bdd219b8a08ded1aa836efcc8b770dc7da41597c5157488d7724e03fb8d84a37"
      "6a43b8f41518a11cc387b669b2ee6586")),
    ("0000000000000000000000000000000000000000000000000000000000000001", "000000000000000000000002", 1,
     ("416e79207375626d697373696f6e20746f20746865204945544620696e74656e6465642062792074686520436f6e7472"
      "696275746f7220666f72207075626c69636174696f6e20617320616c6c206f722070617274206f6620616e2049455446"
      "20496e7465726e65742d4472616674206f722052464320616e6420616e792073746174656d656e74206d616465207769"
      "7468696e2074686520636f6e74657874206f6620616e204945544620616374697669747920697320636f6e7369646572"
      "656420616e20224945544620436f6e747269627574696f6e222e20537563682073746174656d656e747320696e636c75"
      "6465206f72616c2073746174656d656e747320696e20494554462073657373696f6e732c2061732077656c6c20617320"
      "7772697474656e20616e6420656c656374726f6e696320636f6d6d756e69636174696f6e73206d61646520617420616e"
      "792074696d65206f7220706c6163652c207768696368206172652061646472657373656420746f"),
     ("a3fbf07df3fa2fde4f376ca23e82737041605d9f4f4f57bd8cff2c1d4b7955ec2a97948bd3722915c8f3d337f7d37005"
      "0e9e96d647b7c39f56e031ca5eb6250d4042e02785ececfa4b4bb5e8ead0440e20b6e8db09d881a7c6132f420e527950"
      "42bdfa7773d8a9051447b3291ce1411c680465552aa6c405b7764d5e87bea85ad00f8449ed8f72d0d662ab052691ca66"
      "424bc86d2df80ea41f43abf937d3259dc4b2d0dfb48a6c9139ddd7f76966e928e635553ba76c5c879d7b35d49eb2e62b"
      "0871cdac638939e25e8a1e0ef9d5280fa8ca328b351c3c765989cbcf3daa8b6ccc3aaf9f3979c92b3720fc88dc95ed84"
      "a1be059c6499b9fda236e7e818b04b0bc39c1e876b193bfe5569753f88128cc08aaa9b63d1a16f80ef2554d7189c411f"
      "5869ca52c5b83fa36ff216b9c1d30062bebcfd2dc5bce0911934fda79a86f6e698ced759c3ff9b6477338f3da4f9cd85"
      "14ea9982ccafb341b2384dd902f3d1ab7ac61dd29c6f21ba5b862f3730e37cfdc4fd806c22f221")),
    ("1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0", "000000000000000000000002", 42,
     ("2754776173206272696c6c69672c20616e642074686520736c6974687920746f7665730a446964206779726520616e64"
      "2067696d626c6520696e2074686520776162653a0a416c6c206d696d737920776572652074686520626f726f676f7665"
      "732c0a416e6420746865206d6f6d65207261746873206f757467726162652e"),
     ("62e6347f95ed87a45ffae7426f27a1df5fb69110044c0d73118effa95b01e5cf166d3df2d721caf9b21e5fb14c616871"
      "fd84c54f9d65b283196c7fe4f60553ebf39c6402c42234e32a356b3e764312a61a5532055716ead6962568f87d3f3f77"
      "04c6a8d1bcd1bf4d50d6154b6da731b187b58dfd728afa36757a797ac188d1")),
]
POLY1305 = [  # (key, message, tag)
    ("0000000000000000000000000000000000000000000000000000000000000000", ("000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
      "00000000000000000000000000000000"), "00000000000000000000000000000000"),
    ("0000000000000000000000000000000036e5f6b5c5e06070f0efca96227a863e", ("416e79207375626d697373696f6e20746f20746865204945544620696e74656e6465642062792074686520436f6e7472"
      "696275746f7220666f72207075626c69636174696f6e20617320616c6c206f722070617274206f6620616e2049455446"
      "20496e7465726e65742d4472616674206f722052464320616e6420616e792073746174656d656e74206d616465207769"
      "7468696e2074686520636f6e74657874206f6620616e204945544620616374697669747920697320636f6e7369646572"
      "656420616e20224945544620436f6e747269627574696f6e222e20537563682073746174656d656e747320696e636c75"
      "6465206f72616c2073746174656d656e747320696e20494554462073657373696f6e732c2061732077656c6c20617320"
      "7772697474656e20616e6420656c656374726f6e696320636f6d6d756e69636174696f6e73206d61646520617420616e"
      "792074696d65206f7220706c6163652c207768696368206172652061646472657373656420746f"), "36e5f6b5c5e06070f0efca96227a863e"),
    ("36e5f6b5c5e06070f0efca96227a863e00000000000000000000000000000000", ("416e79207375626d697373696f6e20746f20746865204945544620696e74656e6465642062792074686520436f6e7472"
      "696275746f7220666f72207075626c69636174696f6e20617320616c6c206f722070617274206f6620616e2049455446"
      "20496e7465726e65742d4472616674206f722052464320616e6420616e792073746174656d656e74206d616465207769"
      "7468696e2074686520636f6e74657874206f6620616e204945544620616374697669747920697320636f6e7369646572"
      "656420616e20224945544620436f6e747269627574696f6e222e20537563682073746174656d656e747320696e636c75"
      "6465206f72616c2073746174656d656e747320696e20494554462073657373696f6e732c2061732077656c6c20617320"
      "7772697474656e20616e6420656c656374726f6e696320636f6d6d756e69636174696f6e73206d61646520617420616e"
      "792074696d65206f7220706c6163652c207768696368206172652061646472657373656420746f"), "f3477e7cd95417af89a6b8794c310cf0"),
    ("1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0", ("2754776173206272696c6c69672c20616e642074686520736c6974687920746f7665730a446964206779726520616e64"
      "2067696d626c6520696e2074686520776162653a0a416c6c206d696d737920776572652074686520626f726f676f7665"
      "732c0a416e6420746865206d6f6d65207261746873206f757467726162652e"), "4541669a7eaaee61e708dc7cbcc5eb62"),
    ("0200000000000000000000000000000000000000000000000000000000000000", "ffffffffffffffffffffffffffffffff", "03000000000000000000000000000000"),
    ("02000000000000000000000000000000ffffffffffffffffffffffffffffffff", "02000000000000000000000000000000", "03000000000000000000000000000000"),
    ("0100000000000000000000000000000000000000000000000000000000000000", "fffffffffffffffffffffffffffffffff0ffffffffffffffffffffffffffffff11000000000000000000000000000000", "05000000000000000000000000000000"),
    ("0100000000000000000000000000000000000000000000000000000000000000", "fffffffffffffffffffffffffffffffffbfefefefefefefefefefefefefefefe01010101010101010101010101010101", "00000000000000000000000000000000"),
    ("0200000000000000000000000000000000000000000000000000000000000000", "fdffffffffffffffffffffffffffffff", "faffffffffffffffffffffffffffffff"),
    ("0100000000000000040000000000000000000000000000000000000000000000", ("e33594d7505e43b900000000000000003394d7505e4379cd010000000000000000000000000000000000000000000000"
      "01000000000000000000000000000000"), "14000000000000005500000000000000"),
    ("0100000000000000040000000000000000000000000000000000000000000000", "e33594d7505e43b900000000000000003394d7505e4379cd010000000000000000000000000000000000000000000000", "13000000000000000000000000000000"),
]
AEAD = [  # (key, nonce, aad, plaintext, ciphertext, tag, authentic)
    ("1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0", "000000000102030405060708", "f33388860000000000004e91",
     ("496e7465726e65742d4472616674732061726520647261667420646f63756d656e74732076616c696420666f72206120"
      "6d6178696d756d206f6620736978206d6f6e74687320616e64206d617920626520757064617465642c207265706c6163"
      "65642c206f72206f62736f6c65746564206279206f7468657220646f63756d656e747320617420616e792074696d652e"
      "20497420697320696e617070726f70726961746520746f2075736520496e7465726e65742d4472616674732061732072"
      "65666572656e6365206d6174657269616c206f7220746f2063697465207468656d206f74686572207468616e20617320"
      "2fe2809c776f726b20696e2070726f67726573732e2fe2809d"),
     ("64a0861575861af460f062c79be643bd5e805cfd345cf389f108670ac76c8cb24c6cfc18755d43eea09ee94e382d26b0"
      "bdb7b73c321b0100d4f03b7f355894cf332f830e710b97ce98c8a84abd0b948114ad176e008d33bd60f982b1ff37c855"
      "9797a06ef4f0ef61c186324e2b3506383606907b6a7c02b0f9f6157b53c867e4b9166c767b804d46a59b5216cde7a4e9"
      "9040c5a40433225ee282a1b0a06c523eaf4534d7f83fa1155b0047718cbc546a0d072b04b3564eea1b422273f548271a"
      "0bb2316053fa76991955ebd63159434ecebb4e466dae5a1073a6727627097a1049e617d91d361094fa68f0ff77987130"
      "305beaba2eda04df997b714d6c6f2c29a6ad5cb4022b02709b"),
     "eead9d67890cbb22392336fea1851f38", True),
    ("1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0", "000000000102030405060708", "f33388860000000000004e91",
     ("496e7465726e65742d4472616674732061726520647261667420646f63756d656e74732076616c696420666f72206120"
      "6d6178696d756d206f6620736978206d6f6e74687320616e64206d617920626520757064617465642c207265706c6163"
      "65642c206f72206f62736f6c65746564206279206f7468657220646f63756d656e747320617420616e792074696d652e"
      "20497420697320696e617070726f70726961746520746f2075736520496e7465726e65742d4472616674732061732072"
      "65666572656e6365206d6174657269616c206f7220746f2063697465207468656d206f74686572207468616e20617320"
      "2fe2809c776f726b20696e2070726f67726573732e2fe2809d"),
     ("64a0861575861af460f062c79be643bd5e805cfd345cf389f108670ac76c8cb24c6cfc18755d43eea09ee94e382d26b0"
      "bdb7b73c321b0100d4f03b7f355894cf332f830e710b97ce98c8a84abd0b948114ad176e008d33bd60f982b1ff37c855"
      "9797a06ef4f0ef61c186324e2b3506383606907b6a7c02b0f9f6157b53c867e4b9166c767b804d46a59b5216cde7a4e9"
      "9040c5a40433225ee282a1b0a06c523eaf4534d7f83fa1155b0047718cbc546a0d072b04b3564eea1b422273f548271a"
      "0bb2316053fa76991955ebd63159434ecebb4e466dae5a1073a6727627097a1049e617d91d361094fa68f0ff77987130"
      "305beaba2eda04df997b714d6c6f2c29a6ad5cb4022b02709b"),
     "eead9d67890cbb22392336fea1851f39", False),
]


# --- the operator's primitives ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("ikm,salt,info,length,okm", HKDF)
def test_hkdf_sha256_rfc5869(ikm, salt, info, length, okm):
    assert make_blob.hkdf_sha256(H(ikm), H(salt), H(info), length) == H(okm)


@pytest.mark.parametrize("key,nonce,counter,pt,ct", CHACHA20)
def test_chacha20_rfc7539(key, nonce, counter, pt, ct):
    assert make_blob.chacha20_xor(H(key), counter, H(nonce), H(pt)) == H(ct)


@pytest.mark.parametrize("key,msg,tag", POLY1305)
def test_poly1305_rfc7539(key, msg, tag):
    assert make_blob.poly1305(H(key), H(msg)) == H(tag)


@pytest.mark.parametrize("key,nonce,aad,pt,ct,tag,authentic", AEAD)
def test_chacha20_poly1305_vectors(key, nonce, aad, pt, ct, tag, authentic):
    key, nonce, aad = H(key), H(nonce), H(aad)
    if authentic:
        assert make_blob.aead_encrypt(key, nonce, H(pt), aad) == H(ct) + H(tag)
        assert make_blob.aead_decrypt(key, nonce, H(ct) + H(tag), aad) == H(pt)
    else:
        with pytest.raises(ValueError, match="authentication failed"):
            make_blob.aead_decrypt(key, nonce, H(ct) + H(tag), aad)


def test_primitives_agree_with_cryptography():
    for n in (0, 1, 15, 16, 17, 63, 64, 65, 200):
        key, nonce, aad, pt = os.urandom(32), os.urandom(12), os.urandom(n % 23), os.urandom(n)
        assert make_blob.aead_encrypt(key, nonce, pt, aad) == ChaCha20Poly1305(key).encrypt(nonce, pt, aad)
        ikm, salt, info = os.urandom(n + 1), os.urandom(n % 40), os.urandom(n % 30)
        ours = make_blob.hkdf_sha256(ikm, salt, info, 32)
        assert ours == CryptoHKDF(algorithm=hashes.SHA256(), length=32, salt=salt or None, info=info).derive(ikm)


# --- format and interop ----------------------------------------------------------------------------------------------

def envelope(key_id: str, job: str = JOB) -> tuple[bytes, str, str]:
    """(envelope, its blob, the blob's token)."""
    tok = "hf_" + base64.b32encode(os.urandom(20)).decode().lower()
    good = blob.encode(make_blob.new_identity()[0], tok)
    return blob.seal_envelope(job, key_id, good), good, tok


@pytest.mark.contract
def test_make_blob_seal_opens_in_sealed_and_binds_job_and_key():
    e = sealed.Ephemeral()
    env, good, tok = envelope(e.key_id)
    paste = make_blob.seal(env, e.recipient)
    assert paste.startswith(blob.ARMOR_BEGIN + "\n") and paste.endswith(blob.ARMOR_END + "\n")
    assert all(len(ln) == 64 for ln in paste.splitlines()[1:-2]) and good not in paste and tok not in paste
    raw = e.open(paste)
    secrets = blob.open_envelope(raw, JOB, e.key_id)
    assert secrets.hf_token == tok and not e.live
    with pytest.raises(blob.BlobError, match="^sealed for another job$"):
        blob.open_envelope(raw, "another-job", e.key_id)
    with pytest.raises(blob.BlobError, match="^sealed to another key id$"):
        blob.open_envelope(raw, JOB, "0" * 16)


def test_make_blob_age_files_decrypt_under_pyrage_and_pyrage_files_open_in_sealed():
    for size in (0, 1, 300, 9000):
        ident = x25519.Identity.generate()
        pt = os.urandom(size)
        data = blob.dearmor(make_blob.seal(pt, str(ident.to_public())))
        assert pyrage.decrypt(data, [ident]) == pt
        e = sealed.Ephemeral()
        theirs = pyrage.encrypt(pt, [x25519.Recipient.from_str(e.recipient)])  # rage adds a grease stanza
        assert e.open(blob.armor(theirs)) == pt


@pytest.mark.parametrize("size", [0, 1, 65535, 65536, 65537, 131072])
def test_stream_chunk_boundaries_interop_with_pyrage_both_ways(size):
    """age STREAM at 64 KiB chunk edges, below the armor cap: a full final chunk is marked last, an empty final chunk
    only for an empty payload. A review claimed a multiple of 64 KiB breaks; measured both ways, it does not."""
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat

    pt = bytes(i % 251 for i in range(size))
    key = X25519PrivateKey.generate()
    ident = x25519.Identity.from_str(
        blob.encode_identity(key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())))
    assert sealed.open_age(pyrage.encrypt(pt, [ident.to_public()]), key) == pt
    assert pyrage.decrypt(make_blob.age_encrypt(pt, blob.parse_recipient(str(ident.to_public()))), [ident]) == pt


def test_age_cli_both_ways(tmp_path):
    age = shutil.which("age")
    if age is None:
        pytest.skip("the age CLI is not on PATH: pyrage covers the format here")
    ident = x25519.Identity.generate()
    (tmp_path / "id.txt").write_text(str(ident) + "\n")
    (tmp_path / "in.age").write_text(make_blob.seal(b"sealed to the CLI", str(ident.to_public())))
    r = subprocess.run([age, "-d", "-i", str(tmp_path / "id.txt"), str(tmp_path / "in.age")], capture_output=True,
                       timeout=lib.T(60))
    assert r.returncode == 0 and r.stdout == b"sealed to the CLI", r.stderr
    e = sealed.Ephemeral()
    env, _, tok = envelope(e.key_id)
    r = subprocess.run([age, "-r", e.recipient, "-a"], input=env, capture_output=True, timeout=lib.T(60))
    assert r.returncode == 0, r.stderr
    assert blob.open_envelope(e.open(r.stdout.decode()), JOB, e.key_id).hf_token == tok


# --- refusals --------------------------------------------------------------------------------------------------------

def refuse(paste: str, why: str, e: sealed.Ephemeral | None = None) -> None:
    e = e or sealed.Ephemeral()
    with pytest.raises(sealed.SealedError) as info:
        e.open(paste)
    assert str(info.value) == why and why in sealed.REASONS
    assert not e.live  # gone whatever the outcome
    for frag in [paste.strip()][:bool(paste.strip())] + [ln for ln in paste.splitlines() if len(ln) > 20]:
        assert frag not in repr(info.value) and frag not in str(info.value.__context__ or "")
    assert info.value.__cause__ is None


def tampered(mutate) -> tuple[str, sealed.Ephemeral]:
    """A fresh identity and make_blob's file for it with `mutate` applied to the binary age file, re-armored."""
    e = sealed.Ephemeral()
    return blob.armor(mutate(blob.dearmor(make_blob.seal(envelope(e.key_id)[0], e.recipient)))), e


def refuse_tampered(mutate, why: str) -> None:
    paste, e = tampered(mutate)
    refuse(paste, why, e)


def flip_mac(data: bytes) -> bytes:
    i = data.index(b"\n--- ") + 5
    j = data.index(b"\n", i)
    mac = bytearray(blob.b64_raw_decode(data[i:j].decode()))
    mac[0] ^= 1
    return data[:i] + blob.b64_raw(bytes(mac)).encode() + data[j:]


def flip_wrapped_key(data: bytes) -> bytes:
    i = data.index(b"\n", data.index(b"-> X25519 ")) + 1
    j = data.index(b"\n", i)
    body = bytearray(blob.b64_raw_decode(data[i:j].decode()))
    body[0] ^= 1
    return data[:i] + blob.b64_raw(bytes(body)).encode() + data[j:]


@pytest.mark.contract
def test_wrong_key_tampering_and_truncation_are_refused_without_echo():
    e = sealed.Ephemeral()
    env, good, _ = envelope(e.key_id)
    paste = make_blob.seal(env, e.recipient)
    refuse(paste, sealed.WRONG_KEY)  # another kernel's identity
    refuse_tampered(lambda d: d[:-1] + bytes([d[-1] ^ 1]), sealed.BAD_PAYLOAD)  # the payload's Poly1305 tag
    refuse_tampered(lambda d: d[:-5], sealed.BAD_PAYLOAD)  # truncated payload
    refuse_tampered(lambda d: d[:d.index(b"\n--- ") + 70], sealed.BAD_PAYLOAD)  # no payload at all
    refuse_tampered(flip_mac, sealed.BAD_MAC)
    refuse_tampered(flip_wrapped_key, sealed.WRONG_KEY)
    refuse_tampered(lambda d: d.replace(b"-> X25519 ", b"-> X25519  ", 1), sealed.BAD_HEADER)
    lines = paste.splitlines()
    # The last body line lost: still canonical armor (64-column lines), a truncated file.
    refuse_tampered(lambda d: d[:len(d) - (len(d) % 48 or 48)], sealed.BAD_PAYLOAD)
    refuse("\n".join(lines[:-1]), sealed.NOT_ARMOR)  # no END line
    refuse("\n".join(lines[:2] + [lines[2][:-4]] + lines[3:]) + "\n", sealed.NOT_ARMOR, e)  # a short middle line
    refuse(good, sealed.NOT_ARMOR)  # a clear blob
    refuse(blob.armor(b"age-encryption.org/v1\n--- " + b"A" * 43 + b"\n"), sealed.BAD_HEADER)
    refuse("", sealed.NOT_ARMOR)
    refuse("x" * (blob.ARMOR_MAX + 1), sealed.NOT_ARMOR)


def test_a_second_open_is_refused_and_the_key_never_shows():
    e = sealed.Ephemeral()
    paste = make_blob.seal(envelope(e.key_id)[0], e.recipient)
    assert e.open(paste)
    refuse(paste, sealed.WRONG_KEY, e)  # used once
    assert "key_id=" + e.key_id in repr(e) and "used" in repr(e)
    with pytest.raises(TypeError):
        pickle.dumps(sealed.Ephemeral())
    assert not hasattr(e, "__dict__")


def test_refusal_reasons_are_the_progress_vocabulary():
    assert heartbeat.SEALED_REASONS == (*sealed.REASONS, *blob.ENVELOPE_REASONS, launch.NO_LIVE_KEY)
    for why in heartbeat.SEALED_REASONS:
        assert heartbeat.PROGRESS_RE.fullmatch(launch.SEALED_REFUSED.format(why=why))


# --- the paste as the cell holds it (a testbed launch) -------------------------------------------------------------

def cell_launch(monkeypatch, capsys, paste_of) -> tuple:
    """launch.main's sealed path outside a kernel, as the launcher cell calls it, with run.sh stubbed: (exit, the lines
    it printed, what reached run.sh). `paste_of(paste)` turns make_blob's armored file into the slot's text."""
    ran = []
    monkeypatch.setenv("BELLA_JOB", JOB)
    monkeypatch.setattr(launch, "_LOG", [])
    monkeypatch.setattr(launch, "run_with_secrets", lambda cmd, env, secrets, job: ran.append(job) or 0)
    monkeypatch.setattr(launch, "relay", lambda *a, **k: pytest.fail("run.sh without secrets"))
    e = sealed.Ephemeral()
    monkeypatch.setattr(launch, "_SEALED", {"key": e})
    paste = make_blob.seal(envelope(e.key_id)[0], e.recipient)
    rc = launch.main(["report", "--dry-run", "--assistant-disabled-confirmed", "--secrets"], sealed=paste_of(paste))
    lines = [ln for ln in capsys.readouterr().out.splitlines() if heartbeat.PROGRESS_RE.fullmatch(ln)]
    assert not e.live
    return rc, lines, ran, e


@pytest.mark.parametrize("name, paste_of", [
    ("surrounding whitespace", lambda p: "\n\n   " + p + "   \n\t\n"),
    ("blank line before the closing quotes", lambda p: p + "\n"),
    ("CRLF", lambda p: p.replace("\n", "\r\n")),
    ("trailing spaces after the armor", lambda p: p.rstrip("\n") + "   \t \n"),
    ("all of them", lambda p: "\r\n  \t" + p.replace("\n", "\r\n") + "  \r\n\r\n \r\n"),
])
def test_a_paste_with_blank_lines_crlf_and_trailing_spaces_opens(monkeypatch, capsys, name, paste_of):
    """Whitespace outside the armor body (around it, after its END line, CRLF line ends) opens, and the cell says so
    before anything runs: a later exit is then visibly after the open. preflight --live admits the same slot (the cell
    is autosaved while the run reads it). keys/blob.dearmor does the stripping; nothing here widens it."""
    import preflight

    rc, lines, ran, e = cell_launch(monkeypatch, capsys, paste_of)
    assert rc == 0 and ran == [JOB], (name, lines)
    assert launch.SEALED_OPENED.format(job=JOB, key_id=e.key_id) in lines, lines
    assert not any(ln.startswith("launch: sealed blob refused") for ln in lines)
    e2 = sealed.Ephemeral()
    slot = paste_of(make_blob.seal(envelope(e2.key_id)[0], e2.recipient))
    assert preflight.sealed_slot(f'BELLA_SEALED = """{slot}"""\nx = 1\n')[2] is None, name


def inner_blank(p: str) -> str:
    lines = p.splitlines()
    return "\n".join(lines[:2] + [""] + lines[2:]) + "\n"


def inner_trailing(p: str) -> str:
    lines = p.splitlines()
    return "\n".join(lines[:1] + [lines[1] + " "] + lines[2:]) + "\n"


@pytest.mark.parametrize("paste_of", [inner_blank, inner_trailing], ids=["blank-line", "trailing-space-in-body"])
def test_a_blank_line_inside_the_armor_is_refused_with_its_line(monkeypatch, capsys, paste_of):
    """Inside the armor body nothing is tolerated (a blank line, a trailing space on a body line): refused with its
    reason line, a fresh seal line and the exit line at the sealed phase, never silently and never echoing the
    paste. preflight --live refuses the same slot."""
    import preflight

    rc, lines, ran, e = cell_launch(monkeypatch, capsys, paste_of)
    e2 = sealed.Ephemeral()
    slot = paste_of(make_blob.seal(envelope(e2.key_id)[0], e2.recipient))
    assert preflight.sealed_slot(f'BELLA_SEALED = """{slot}"""\nx = 1\n')[2] is not None
    assert rc == launch.BLOB_EXIT and ran == []
    refused = launch.SEALED_REFUSED.format(why=sealed.NOT_ARMOR)
    assert_subreaper_before_seal(lines)
    fresh = launch._SEALED["key"]
    seal_line = launch.SEAL_LINE.format(recipient=fresh.recipient, key_id=fresh.key_id)
    exit_sealed = launch.exit_line(5, "sealed", "sealed-refused")
    assert_lines_in_order(lines, PREFLIGHT_REAPER, SUBREAPER_OK, refused, seal_line, exit_sealed)
    assert lines[-1].startswith("launch: exit 5; ")
    assert not any(ln.startswith("launch: sealed blob opened") for ln in lines)


@pytest.mark.contract
def test_runtime_is_the_images_cryptography_series(monkeypatch):
    assert sealed.runtime_problem() is None
    import cryptography

    monkeypatch.setattr(cryptography, "__version__", "49.0.0")
    assert sealed.runtime_problem() == "cryptography 49.0.0 is not the image's 50.x"
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.ciphers.aead", None)
    assert sealed.runtime_problem() in ("cryptography does not import (ImportError)",
                                        "cryptography does not import (ModuleNotFoundError)")


# --- make_blob.py seal on a terminal ---------------------------------------------------------------------------------

def keyfile(tmp_path, job: str = JOB):
    ident, recipient = make_blob.new_identity()
    path = tmp_path / f"{job}.key"
    make_blob.write_key(path, job, ident, recipient)
    return path, ident


def test_seal_cli_prints_only_the_armored_file_to_a_terminal(tmp_path):
    path, ident = keyfile(tmp_path)
    e = sealed.Ephemeral()
    tok = "hf_" + "Pq8" * 12
    rc, shown = run_pty([sys.executable, str(MAKE_BLOB), "seal", str(path), "--to", e.recipient], tok)
    assert rc == 0, shown
    assert f"(key id {e.key_id}); the cell must show this key id" in shown
    body = shown[shown.index(blob.ARMOR_BEGIN):shown.index(blob.ARMOR_END) + len(blob.ARMOR_END)]
    assert ident not in shown and tok not in shown
    secrets = blob.open_envelope(e.open(body.replace("\r\n", "\n") + "\n"), JOB, e.key_id)
    assert (secrets.job_key, secrets.hf_token) == (ident, tok)


def test_seal_cli_refuses_a_pipe_a_bad_recipient_and_another_job(tmp_path):
    path, _ = keyfile(tmp_path)
    e = sealed.Ephemeral()
    r = subprocess.run([sys.executable, str(MAKE_BLOB), "seal", str(path), "--to", e.recipient], capture_output=True,
                       text=True, input="", timeout=lib.T(60))
    assert r.returncode == 2 and "stdout is a file or a pipe" in r.stderr and blob.ARMOR_BEGIN not in r.stdout
    rc, shown = run_pty([sys.executable, str(MAKE_BLOB), "seal", str(path), "--to", "age1notarecipient"])
    assert rc == 2 and "recipient" in shown
    rc, shown = run_pty([sys.executable, str(MAKE_BLOB), "seal", str(path), "--to", e.recipient, "--job", "other"])
    assert rc == 2 and "is not the key file's job" in shown
    renamed = tmp_path / "other.key"
    path.rename(renamed)
    rc, shown = run_pty([sys.executable, str(MAKE_BLOB), "seal", str(renamed), "--to", e.recipient])
    assert rc == 2 and f"names job {JOB} but is called other.key" in shown
