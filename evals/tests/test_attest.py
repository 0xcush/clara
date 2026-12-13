"""Receipts for scripted-oracle transcripts on the training fixture snapshot."""

import base64
import copy
import hashlib
import json
import os
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from clara_receipts import jcs
from clara_receipts_verify.check import verify

from agent.backends import Scripted
from agent.formats import JsonTools
from agent.run import run_condition, write
from agent.systems import script
from attest.run import main

PASSPHRASE = "attest-fixture-pass"
ENV_NAME = "ATTEST_TEST_PASSPHRASE"
WEIGHTS = hashlib.sha256(b"attest-fixture-weights").hexdigest()


def _answer(row: dict) -> str:
    for message in reversed(row["messages"]):
        if message.get("role") == "assistant" and message.get("content"):
            return message["content"]
    return ""


def _pick(gov_items, family: str) -> dict:
    for name in ("dev", "test-template", "test-country", "test-year", "train"):
        for item in gov_items[name]:
            if item.get("family") == family:
                return item
    raise AssertionError(family)


def _vdem_only(gov_items):
    for rows in gov_items.values():
        for item in rows:
            text = _answer(item)
            if "[vdem:" in text and "[wb:" not in text and "[core:" not in text:
                return item
    return None


@pytest.fixture(scope="module")
def signing(tmp_path_factory):
    os.environ[ENV_NAME] = PASSPHRASE
    directory = tmp_path_factory.mktemp("attest-key")
    key = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
    priv = directory / "attest-test.pem"
    fd = os.open(priv, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.BestAvailableEncryption(PASSPHRASE.encode()),
        ))
    os.chmod(priv, 0o600)
    yield priv
    os.environ.pop(ENV_NAME, None)


@pytest.fixture(scope="module")
def oracle(gov_items, gov_env, tmp_path_factory):
    items = [_pick(gov_items, "lookup"), _pick(gov_items, "change"), _pick(gov_items, "budget")]
    vdem = _vdem_only(gov_items)
    if vdem is not None:
        items.append(vdem)
    fmt = JsonTools(gov_env.schemas)
    backend = Scripted(script("oracle", items, fmt, gov_env), label="scripted:oracle")
    meta, rows = run_condition("oracle", items, gov_env, backend, fmt, seed=0)
    directory = tmp_path_factory.mktemp("transcripts")
    write(directory / "oracle.jsonl", meta, rows)
    return {"dir": directory, "meta": meta, "rows": rows, "env": gov_env}


def _run(transcripts: Path, out: Path, key: Path, paths: dict, latex: bool = False):
    argv = [
        "--transcripts", str(transcripts),
        "--manifest", str(paths["manifest"]),
        "--vdem-manifest", str(paths["vdem"]),
        "--snapshot-seed", str(paths["seed"]),
        "--key", str(key),
        "--passphrase-env", ENV_NAME,
        "--weights-sha256", WEIGHTS,
        "--out", str(out),
    ]
    if latex:
        argv.append("--latex")
    status = main(argv)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    return status, report


def _case(tmp_path, meta, rows):
    directory = tmp_path / "transcripts"
    directory.mkdir()
    write(directory / "case.jsonl", meta, rows)
    return directory


def _tool_body(row, predicate):
    for message in row["messages"]:
        if message.get("role") != "tool":
            continue
        body = json.loads(message["content"])
        if predicate(body):
            return message, body
    raise AssertionError("no matching tool result")


@pytest.fixture(scope="module")
def clean(oracle, signing, gov_paths, tmp_path_factory):
    out = tmp_path_factory.mktemp("attest-out")
    status, report = _run(oracle["dir"], out, signing, gov_paths, latex=True)
    return {"status": status, "report": report, "out": out, "oracle": oracle}


def test_oracle_receipts_verify(clean, gov_env):
    report = clean["report"]
    assert clean["status"] == 0
    assert report["n_answers"] >= 3
    assert report["n_receipted"] == report["n_answers"]
    assert report["unresolved"] == 0 and report["multi_root"] == 0 and report["core_mismatch"] == 0
    assert report["core_rejected"] == 0
    assert report["receipt_bytes"]["median"] > 0
    assert report["receipt_bytes"]["p95"] >= report["receipt_bytes"]["median"]
    assert report["sign_ms"]["p95"] >= report["sign_ms"]["median"] >= 0
    assert report["verify_ms"]["p95"] >= report["verify_ms"]["median"] >= 0
    text = (clean["out"] / "report.md").read_text(encoding="utf-8")
    assert "does not prove that the answer is correct" in text
    assert "core_rejected 0" in text
    tex = (clean["out"] / "t4.tex").read_text(encoding="utf-8")
    assert "sign ms" in tex and "receipt bytes" in tex and "verify ms" in tex
    assert "core mismatch 0, core rejected 0" in tex
    pub = (clean["out"] / "pubkey.pem").read_bytes()
    manifests = {
        "wb": jcs.dumps(gov_env.snap.view.tree.manifest),
        "vdem": jcs.dumps(gov_env.snap.vdem.tree.manifest),
    }
    saw_core = False
    for answer in report["answers"]:
        assert answer["verified"] and answer["receipt"]
        blob = (clean["out"] / answer["receipt"]).read_bytes()
        verdict = verify(blob, pub, manifests[answer["tree"]])
        assert verdict["ok"], verdict
        if answer["n_cites"]:
            assert answer["n_resolved"] == answer["n_cites"]
        predicate = json.loads(base64.b64decode(json.loads(blob)["payload"]))["predicate"]
        saw_core = saw_core or predicate["core"]
    assert saw_core


def test_flipping_an_answer_byte_fails_verification(clean, gov_env):
    row = next(r for r in clean["oracle"]["rows"] if r["family"] == "lookup" and r["outcome"] == "answer")
    answer = _answer(row).encode()
    record = next(a for a in clean["report"]["answers"] if a["id"] == row["id"])
    blob = (clean["out"] / record["receipt"]).read_bytes()
    pub = (clean["out"] / "pubkey.pem").read_bytes()
    manifest = jcs.dumps(gov_env.snap.view.tree.manifest)
    assert verify(blob, pub, manifest, {"answer": answer})["ok"]
    flipped = bytearray(answer)
    for i, byte in enumerate(flipped):
        if 97 <= byte <= 122:
            flipped[i] = byte - 32
            break
    else:
        raise AssertionError("answer has no ascii letter")
    verdict = verify(blob, pub, manifest, {"answer": bytes(flipped)})
    assert not verdict["ok"]
    assert any(c["check"] == "artefact:answer" and not c["ok"] for c in verdict["checks"])


def test_unknown_cite_is_unresolved(oracle, signing, gov_paths, tmp_path):
    row = copy.deepcopy(next(r for r in oracle["rows"] if r["family"] == "lookup"))
    token = "[wb:wdi:NO.SUCH:ZZZ:1999]"
    for message in reversed(row["messages"]):
        if message.get("role") == "assistant" and message.get("content"):
            message["content"] += " " + token
            break
    out = tmp_path / "out"
    status, report = _run(_case(tmp_path, oracle["meta"], [row]), out, signing, gov_paths)
    assert status == 0
    assert report["unresolved"] == 1
    assert report["answers"][0]["unresolved"] == ["wb:wdi:NO.SUCH:ZZZ:1999"]
    assert report["n_receipted"] == 1


def test_two_trees_are_multi_root(oracle, signing, gov_paths, gov_env, tmp_path):
    row = copy.deepcopy(next(r for r in oracle["rows"] if r["family"] == "lookup"))
    cid = next(c for c, value in gov_env.snap.vdem.cells.items() if value is not None)
    rec = gov_env.snap.vdem.cite(cid)
    message, body = _tool_body(row, lambda b: isinstance(b.get("cite"), list))
    body["cite"].append(rec)
    message["content"] = json.dumps(body, sort_keys=True, ensure_ascii=False)
    for message in reversed(row["messages"]):
        if message.get("role") == "assistant" and message.get("content"):
            message["content"] += f" [{cid}]"
            break
    out = tmp_path / "out"
    status, report = _run(_case(tmp_path, oracle["meta"], [row]), out, signing, gov_paths)
    assert status == 0
    assert report["n_answers"] == 1 and report["multi_root"] == 1 and report["n_receipted"] == 0
    assert report["answers"][0]["receipt"] is None
    assert not list((out / "receipts").glob("*.json"))


def test_tampered_core_output_is_core_mismatch(oracle, signing, gov_paths, tmp_path):
    row = copy.deepcopy(next(r for r in oracle["rows"] if r["family"] == "budget"))
    message, body = _tool_body(row, lambda b: b.get("tool") == "solve_budget" and "output_sha256" in b)
    assert body["output_sha256"] != "0" * 64
    body["output_sha256"] = "0" * 64
    message["content"] = json.dumps(body, sort_keys=True, ensure_ascii=False)
    out = tmp_path / "out"
    status, report = _run(_case(tmp_path, oracle["meta"], [row]), out, signing, gov_paths)
    assert status == 0
    assert report["core_mismatch"] == 1 and report["core_rejected"] == 0 and report["n_receipted"] == 1
    blob = (out / report["answers"][0]["receipt"]).read_bytes()
    predicate = json.loads(base64.b64decode(json.loads(blob)["payload"]))["predicate"]
    assert predicate["core"] and all(c["output_sha256"] != "0" * 64 for c in predicate["core"])
    pub = (out / "pubkey.pem").read_bytes()
    assert verify(blob, pub)["ok"]


def _retry_after_error(row: dict, document) -> dict:
    """Insert a malformed solve_budget call, answered with the executor's error, before the good one."""
    out = copy.deepcopy(row)
    messages = out["messages"]
    at = next(i for i, m in enumerate(messages) if m.get("role") == "assistant"
              and any(c.get("name") == "solve_budget" for c in m.get("tool_calls") or []))
    bad = {"id": "call_bad", "name": "solve_budget", "arguments": {"document": document}}
    error = {"tool": "solve_budget", "status": "error", "error": "solve_budget: malformed document"}
    messages[at:at] = [
        {"role": "assistant", "content": "", "tool_calls": [bad]},
        {"role": "tool", "content": json.dumps(error, sort_keys=True)},
    ]
    return out


@pytest.mark.parametrize("document", [{"programs": "not a list"}, "not a dict"])
def test_errored_call_then_retry_is_core_rejected(oracle, signing, gov_paths, tmp_path, document):
    row = next(r for r in oracle["rows"] if r["family"] == "budget")
    out = tmp_path / "out"
    _, clean_report = _run(_case(tmp_path, oracle["meta"], [row]), out, signing, gov_paths)
    base = tmp_path / "retry"
    base.mkdir()
    status, report = _run(_case(base, oracle["meta"], [_retry_after_error(row, document)]),
                          base / "out", signing, gov_paths)
    assert status == 0
    assert report["core_rejected"] == 1 and report["core_mismatch"] == 0
    assert report["answers"][0]["core_rejected"] == 1 and report["n_receipted"] == 1

    def bound(directory, rep):
        blob = (directory / rep["answers"][0]["receipt"]).read_bytes()
        return json.loads(base64.b64decode(json.loads(blob)["payload"]))["predicate"]["core"]

    assert bound(base / "out", report) == bound(out, clean_report)
    assert "core_rejected 1" in (base / "out" / "report.md").read_text(encoding="utf-8")


def test_success_on_a_rejected_document_is_core_mismatch(oracle, signing, gov_paths, tmp_path):
    row = copy.deepcopy(next(r for r in oracle["rows"] if r["family"] == "budget"))
    for message in row["messages"]:
        for call in message.get("tool_calls") or []:
            if call.get("name") == "solve_budget":
                call["arguments"] = {"document": {"programs": "not a list"}}
    out = tmp_path / "out"
    status, report = _run(_case(tmp_path, oracle["meta"], [row]), out, signing, gov_paths)
    assert status == 0
    assert report["core_mismatch"] >= 1 and report["core_rejected"] == 0
