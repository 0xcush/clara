"""Receipt construction, signature semantics, CLIs and determinism."""

from __future__ import annotations

import base64
import json
import os
import secrets
import subprocess
import sys

import pytest
from helpers import (
    ANSWER,
    CODE_COMMIT,
    DOCUMENTS,
    QUESTION,
    SCHEMAS,
    base_case,
    key_from_seed,
    load_schemas,
    sign_case,
    validator,
    write_keypair,
)
from jsonschema import Draft202012Validator

from clara_receipts import dsse, jcs
from clara_receipts.receipt import Cite, ReceiptError, build_predicate, build_receipt
from clara_receipts_verify.check import verify

KEY = key_from_seed(b"\x01" * 32)
PUB = dsse.public_pem(KEY.public_key())


def _failed(verdict: dict) -> set[str]:
    return {c["check"] for c in verdict["checks"] if not c["ok"]}


def test_schema_files_are_valid_2020_12():
    names = sorted(p.name for p in SCHEMAS.glob("*.schema.json"))
    assert names == ["dsse-envelope-v0.schema.json", "receipt-v0.schema.json", "snapshot-v0.schema.json", "statement-v0.schema.json"]
    for schema in load_schemas().values():
        Draft202012Validator.check_schema(schema)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_receipt_shape():
    case = base_case()
    statement, env_bytes = sign_case(case, KEY)
    env = jcs.loads(env_bytes)
    assert not list(validator("dsse-envelope-v0").iter_errors(env))
    assert not list(validator("statement-v0").iter_errors(statement))
    assert env_bytes == jcs.dumps(env)
    assert base64.b64decode(env["payload"]) == jcs.dumps(statement)
    assert env["signatures"][0]["keyid"] == dsse.keyid(KEY.public_key())
    pred = statement["predicate"]
    assert "created_at" not in json.dumps(statement)
    assert statement["subject"] == [{"name": "answer", "digest": {"sha256": pred["answer_sha256"]}}]
    assert statement["predicateType"] == "https://futuros.xyz/clara/receipt/v0"
    assert [c["span"] for c in pred["citations"]] == [{"start": 0, "end": 10}, None, {"start": 1, "end": 3}]
    assert pred["core"][1]["certificate_sha256"] is None


def test_pae_matches_dsse_definition():
    assert dsse.pae("t", b"body") == b"DSSEv1 1 t 4 body"
    assert dsse.pae("application/vnd.in-toto+json", b"") == b"DSSEv1 28 application/vnd.in-toto+json 0 "


def test_reordered_payload_fails_signature():
    """Same JSON content, other key order: DSSE signs the payload bytes, so the signature no longer holds."""
    case = base_case()
    statement, env_bytes = sign_case(case, KEY)
    env = jcs.loads(env_bytes)
    reordered = json.dumps(dict(reversed(list(statement.items()))), ensure_ascii=False).encode()
    assert jcs.loads(reordered) == statement and reordered != jcs.dumps(statement)
    env["payload"] = base64.b64encode(reordered).decode()
    verdict = verify(jcs.dumps(env), PUB, case["manifest_bytes"], case["artefacts"])
    assert not verdict["ok"]
    assert _failed(verdict) == {"signature", "payload_canonical"}


def test_wrong_public_key_fails():
    case = base_case()
    _, env_bytes = sign_case(case, KEY)
    other = dsse.public_pem(key_from_seed(b"\x02" * 32).public_key())
    verdict = verify(env_bytes, other, case["manifest_bytes"], case["artefacts"])
    assert not verdict["ok"]
    assert _failed(verdict) == {"keyid", "signature"}


def test_url_safe_base64_envelope_accepted():
    """DSSE verifiers must accept URL-safe base64; the signed bytes are the same."""
    case = base_case()
    _, env_bytes = sign_case(case, KEY)
    env = jcs.loads(env_bytes)
    env["payload"] = base64.urlsafe_b64encode(base64.b64decode(env["payload"])).decode()
    env["signatures"][0]["sig"] = base64.urlsafe_b64encode(base64.b64decode(env["signatures"][0]["sig"])).decode()
    assert verify(jcs.dumps(env), PUB, case["manifest_bytes"], case["artefacts"])["ok"]


def test_producer_rejects_bad_inputs():
    case = base_case()
    kw = case["kwargs"]
    with pytest.raises(ReceiptError):
        build_predicate(**{**kw, "code_commit": CODE_COMMIT.upper()})
    with pytest.raises(ReceiptError):
        build_predicate(**{**kw, "cites": [Cite("readme.txt#p000000")] * 2})
    with pytest.raises(ReceiptError):
        build_predicate(**{**kw, "cites": [Cite("readme.txt#p000000", (0, 10_000))]})
    with pytest.raises(ReceiptError):
        build_predicate(**{**kw, "cites": [Cite("readme.txt#p000000", (3, 3))]})
    with pytest.raises(ValueError):
        build_predicate(**{**kw, "cites": [Cite("readme.txt#p000009")]})


def _altered_snapshot_case(field: str, value) -> dict:
    """The manifest changed after the Snapshot was built, so only citation()'s pre-sign proof
    check stands between the change and a signature."""
    case = base_case()
    case["kwargs"]["snapshot"].manifest[field] = value
    return case


def test_presign_check_refuses_altered_root():
    root = base_case()["manifest"]["root"]
    for bad in ("0" * 64, root[:-1] + ("0" if root[-1] != "0" else "1")):
        with pytest.raises(ReceiptError, match="does not verify against the snapshot root"):
            build_receipt(KEY, **_altered_snapshot_case("root", bad)["kwargs"])


def test_presign_check_refuses_altered_tree_size():
    n = base_case()["manifest"]["tree_size"]
    for bad in (0, 1, n * 2, n * 4 + 1):
        with pytest.raises(ReceiptError, match="does not verify against the snapshot root"):
            build_receipt(KEY, **_altered_snapshot_case("tree_size", bad)["kwargs"])
    # Cited leaves 0, 5 and 9 have the same path shapes in 11 leaves as in 12, so the proof
    # check passes; the tree_size check against the rebuilt tree refuses it.
    assert n == 12
    with pytest.raises(ReceiptError, match="tree_size differs"):
        build_receipt(KEY, **_altered_snapshot_case("tree_size", n - 1)["kwargs"])


def test_question_and_answer_hash_canonical_text():
    case = base_case()
    a = build_predicate(**case["kwargs"])
    b = build_predicate(**{**case["kwargs"], "question": QUESTION.replace("\n", "\r\n").encode(), "answer": "\ufeff" + ANSWER})
    assert a == b


def test_determinism_same_inputs_same_bytes():
    a = sign_case(base_case(), KEY)[1]
    b = sign_case(base_case(), KEY)[1]
    assert a == b


def _run(module: str, *args, cwd=None, env=None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", module, *args], capture_output=True, cwd=cwd, env=env)


def test_determinism_cli_across_processes_and_verifier_cli(tmp_path):
    src = tmp_path / "src"
    for path, data in DOCUMENTS.items():
        (src / path).parent.mkdir(parents=True, exist_ok=True)
        (src / path).write_bytes(data)
    passphrase = secrets.token_hex(16)
    priv, pub, _ = write_keypair(tmp_path, b"\x01" * 32, passphrase.encode())
    env = {**os.environ, "CLARA_TEST_KEY_PASSPHRASE": passphrase}
    manifest = tmp_path / "manifest.json"
    assert _run("clara_receipts", "snapshot", str(src), "--out", str(manifest)).returncode == 0
    files = {}
    for name, data in (("q.txt", QUESTION.encode()), ("a.txt", ANSWER.encode()), ("w.bin", b"w"), ("i", b"i"), ("o", b"o")):
        files[name] = tmp_path / name
        files[name].write_bytes(data)
    cites = tmp_path / "cites.json"
    cites.write_bytes(jcs.dumps([{"chunk_id": "notes/budget.md#p000002", "span": {"start": 0, "end": 4}}]))
    outs = []
    for k in range(2):
        out = tmp_path / f"r{k}.json"
        proc = _run(
            "clara_receipts", "sign", "--key", str(priv), "--passphrase-env", "CLARA_TEST_KEY_PASSPHRASE", "--question", str(files["q.txt"]), "--answer", str(files["a.txt"]),
            "--snapshot", str(manifest), "--cite", "readme.txt#p000000", "--citations", str(cites),
            "--model-name", "synthetic/test", "--weights", str(files["w.bin"]), "--code-commit", CODE_COMMIT,
            "--core", str(files["i"]), str(files["o"]), "-", "--out", str(out), env=env,
        )
        assert proc.returncode == 0, proc.stderr
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]

    args = [
        str(tmp_path / "r0.json"), "--pubkey", str(pub), "--snapshot", str(manifest),
        "--artefact", f"question={files['q.txt']}", "--artefact", f"answer={files['a.txt']}",
        "--artefact", f"weights={files['w.bin']}", "--artefact", f"core[0].input={files['i']}",
        "--artefact", f"core[0].output={files['o']}", "--require-artefacts",
    ]
    proc = _run("clara_receipts_verify", *args)
    assert proc.returncode == 0, proc.stdout
    verdict = jcs.loads(proc.stdout)
    assert verdict["ok"] and proc.stdout == jcs.dumps(verdict) + b"\n"
    assert _run("clara_receipts_verify", *args[:-1], "--artefact", f"adapter={files['w.bin']}").returncode == 1
    assert _run("clara_receipts_verify", *args, "--artefact", f"bogus={files['w.bin']}").returncode == 2
    pub_other = tmp_path / "other.pem"
    pub_other.write_bytes(dsse.public_pem(key_from_seed(b"\x09" * 32).public_key()))
    assert _run("clara_receipts_verify", str(tmp_path / "r0.json"), "--pubkey", str(pub_other)).returncode == 1
