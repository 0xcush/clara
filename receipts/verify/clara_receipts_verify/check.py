"""Receipt verification. Every check is listed in the verdict; the receipt holds only if all pass.

A check whose inputs could not be established fails with detail ``not run``; nothing is
skipped silently.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from clara_receipts_verify import dsse, jcs, merkle, text

INTOTO_PAYLOAD_TYPE = "application/vnd.in-toto+json"
VERIFIER = "clara_receipts_verify/0"
_HEX64 = re.compile(r"\A[0-9a-f]{64}\Z")
_CORE_ARTEFACT = re.compile(r"\Acore\[(\d+)\]\.(input|output|certificate)\Z")
TEXT_ARTEFACTS = {"question": "question_sha256", "answer": "answer_sha256"}
MODEL_ARTEFACTS = {"weights": "weights_sha256", "adapter": "adapter_sha256"}


class UsageError(ValueError):
    pass


def _schema_dir() -> Path:
    here = Path(__file__).resolve().parent
    packaged = here / "schemas"
    return packaged if packaged.is_dir() else here.parents[1] / "schemas"


def _validators() -> dict[str, Draft202012Validator]:
    schemas = {p.name: json.loads(p.read_text("utf-8")) for p in sorted(_schema_dir().glob("*.schema.json"))}
    registry = Registry().with_resources(
        (s["$id"], Resource.from_contents(s, default_specification=DRAFT202012)) for s in schemas.values()
    )
    return {
        name: Draft202012Validator(schemas[f"{name}.schema.json"], registry=registry)
        for name in ("dsse-envelope-v0", "statement-v0", "snapshot-v0")
    }


_VALIDATORS = _validators()


def _schema_errors(name: str, instance) -> str | None:
    errors = sorted(_VALIDATORS[name].iter_errors(instance), key=lambda e: list(e.absolute_path))
    if not errors:
        return None
    e = errors[0]
    where = "/".join(str(p) for p in e.absolute_path) or "(root)"
    return f"{where}: {e.message}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Verdict:
    def __init__(self):
        self.checks: list[dict] = []

    def add(self, name: str, ok: bool, detail: str | None = None) -> bool:
        self.checks.append({"check": name, "ok": bool(ok), "detail": None if ok else (detail or "failed")})
        return bool(ok)

    def run(self, name: str, fn) -> bool:
        """``fn`` returns None on success or a failure reason; an exception is a failure."""
        try:
            reason = fn()
        except Exception as e:  # a malformed receipt must yield a failed check, not a crash
            reason = f"{type(e).__name__}: {e}"
        return self.add(name, reason is None, reason)

    def skip(self, name: str) -> None:
        self.add(name, False, "not run")

    def result(self) -> dict:
        return {"checks": self.checks, "ok": bool(self.checks) and all(c["ok"] for c in self.checks), "verifier": VERIFIER}


def parse_artefact_name(name: str) -> tuple:
    if name in TEXT_ARTEFACTS or name in MODEL_ARTEFACTS:
        return (name,)
    m = _CORE_ARTEFACT.match(name)
    if m:
        return ("core", int(m.group(1)), m.group(2))
    raise UsageError(f"unknown artefact {name!r}: question, answer, weights, adapter, core[i].input|output|certificate")


def verify(
    envelope_bytes: bytes,
    public_key_pem: bytes,
    manifest_bytes: bytes | None = None,
    artefacts: dict[str, bytes] | None = None,
    require_artefacts: bool = False,
) -> dict:
    """``require_artefacts``: every digest the receipt binds must be matched by a given artefact."""
    artefacts = artefacts or {}
    for name in artefacts:
        parse_artefact_name(name)
    v = _Verdict()
    st: dict = {}

    def envelope_json():
        st["env"] = jcs.parse(envelope_bytes)
        if not isinstance(st["env"], dict):
            return "envelope is not a JSON object"

    def public_key():
        st["pub"] = dsse.raw_public_key_from_pem(public_key_pem)

    v.run("public_key", public_key)
    if not v.run("envelope_json", envelope_json):
        return v.result()
    env = st["env"]

    v.run("envelope_schema", lambda: _schema_errors("dsse-envelope-v0", env))
    v.run(
        "payload_type",
        lambda: None if env.get("payloadType") == INTOTO_PAYLOAD_TYPE else f"payloadType {env.get('payloadType')!r}",
    )

    def keyid():
        sigs = env["signatures"]
        if not isinstance(sigs, list) or len(sigs) != 1:
            return "expected exactly one signature"
        want = dsse.keyid(st["pub"])
        if sigs[0]["keyid"] != want:
            return f"keyid {sigs[0]['keyid']!r} is not sha256 of the public key ({want})"

    def signature():
        payload = dsse.b64decode(env["payload"])
        sig = dsse.b64decode(env["signatures"][0]["sig"])
        if not isinstance(env["payloadType"], str):
            return "payloadType is not a string"
        if not dsse.ed25519_verify(st["pub"], sig, dsse.pae(env["payloadType"], payload)):
            return "Ed25519 signature over PAE(payloadType, payload) does not verify"

    if "pub" in st:
        v.run("keyid", keyid)
        v.run("signature", signature)
    else:
        v.skip("keyid")
        v.skip("signature")

    def statement_json():
        st["payload"] = dsse.b64decode(env["payload"])
        st["stmt"] = jcs.parse(st["payload"])

    if not v.run("statement_json", statement_json):
        return v.result()
    stmt = st["stmt"]
    v.run("statement_schema", lambda: _schema_errors("statement-v0", stmt))
    v.run(
        "payload_canonical",
        lambda: None if jcs.canonicalize(stmt) == st["payload"] else "payload is not the JCS form of the statement",
    )
    pred = stmt.get("predicate") if isinstance(stmt, dict) else None
    if not isinstance(pred, dict):
        v.add("predicate", False, "statement has no predicate object")
        return v.result()

    v.run(
        "subject_digest",
        lambda: None
        if stmt["subject"][0]["digest"]["sha256"] == pred["answer_sha256"]
        else "subject digest differs from predicate.answer_sha256",
    )

    citations = pred.get("citations")
    if not isinstance(citations, list):
        citations = []
        v.add("citations", False, "citations is not a list")

    def unique():
        keys = [jcs.canonicalize([c.get("chunk_id"), c.get("span")]) for c in citations]
        if len(set(keys)) != len(keys):
            return "duplicate citation"

    v.run("citations_unique", unique)
    for i, c in enumerate(citations):
        _check_citation(v, i, c, pred)

    if manifest_bytes is not None:
        _check_snapshot(v, manifest_bytes, pred, citations)

    for name in sorted(artefacts):
        v.run(f"artefact:{name}", lambda name=name: _check_artefact(name, artefacts[name], pred))
    if require_artefacts:
        v.run("artefacts_complete", lambda: _missing_artefacts(pred, artefacts))
    return v.result()


def bound_artefacts(pred: dict) -> list[str]:
    """Names of the artefacts whose digests the predicate binds (null digests bind nothing)."""
    names = ["question", "answer", "weights"]
    if pred["model"]["adapter_sha256"] is not None:
        names.append("adapter")
    for i, call in enumerate(pred["core"]):
        names += [f"core[{i}].{part}" for part in ("input", "output", "certificate") if call[f"{part}_sha256"] is not None]
    return names


def _missing_artefacts(pred: dict, artefacts: dict) -> str | None:
    missing = [n for n in bound_artefacts(pred) if n not in artefacts]
    return f"no artefact given for {', '.join(missing)}" if missing else None


def _check_citation(v: _Verdict, i: int, c: dict, pred: dict) -> None:
    def leaf_hash():
        if not _HEX64.match(c["chunk_sha256"]):
            return "malformed chunk_sha256"
        data = c["chunk_id"].encode("utf-8") + b"\x00" + bytes.fromhex(c["chunk_sha256"])
        if merkle.hash_leaf(data).hex() != c["leaf_hash"]:
            return "leaf_hash is not SHA256(0x00 || chunk_id || 0x00 || chunk_sha256)"

    def inclusion():
        proof = c["inclusion_proof"]
        path = proof["path"]
        if not all(isinstance(h, str) and _HEX64.match(h) for h in path):
            return "malformed proof element"
        if not _HEX64.match(c["leaf_hash"]) or not _HEX64.match(pred["snapshot"]["root"]):
            return "malformed leaf hash or root"
        ok = merkle.verify_inclusion(
            bytes.fromhex(c["leaf_hash"]),
            proof["leaf_index"],
            pred["snapshot"]["tree_size"],
            [bytes.fromhex(h) for h in path],
            bytes.fromhex(pred["snapshot"]["root"]),
        )
        if not ok:
            return "inclusion proof does not reach the snapshot root"

    def span():
        s = c["span"]
        if s is not None and not (0 <= s["start"] < s["end"]):
            return "span must satisfy 0 <= start < end"

    v.run(f"citation[{i}].leaf_hash", leaf_hash)
    v.run(f"citation[{i}].inclusion", inclusion)
    v.run(f"citation[{i}].span", span)


def _check_snapshot(v: _Verdict, manifest_bytes: bytes, pred: dict, citations: list) -> None:
    st: dict = {}

    def manifest_json():
        st["m"] = jcs.parse(manifest_bytes)

    if not v.run("snapshot.manifest_json", manifest_json):
        return
    m = st["m"]
    if not v.run("snapshot.manifest_schema", lambda: _schema_errors("snapshot-v0", m)):
        return

    def leaves():
        ids = [leaf["chunk_id"].encode("utf-8") for leaf in m["leaves"]]
        if any(a >= b for a, b in zip(ids, ids[1:])):
            return "leaves are not in strictly increasing chunk id order"
        for leaf in m["leaves"]:
            data = leaf["chunk_id"].encode("utf-8") + b"\x00" + bytes.fromhex(leaf["chunk_sha256"])
            if merkle.hash_leaf(data).hex() != leaf["leaf_hash"]:
                return f"leaf {leaf['chunk_id']!r}: leaf_hash does not match"
        if sum(d["chunks"] for d in m["documents"]) != len(m["leaves"]):
            return "document chunk counts do not add up to the leaf count"

    def root():
        head = merkle.tree_head([bytes.fromhex(leaf["leaf_hash"]) for leaf in m["leaves"]]).hex()
        if head != m["root"]:
            return "manifest root is not the tree head of its leaves"
        if m["root"] != pred["snapshot"]["root"]:
            return "receipt root differs from the manifest root"

    def tree_size():
        if not m["tree_size"] == len(m["leaves"]) == pred["snapshot"]["tree_size"]:
            return "tree_size differs between receipt, manifest and leaf count"

    def snapshot_id():
        body = {k: val for k, val in m.items() if k != "snapshot_id"}
        sid = _sha256(jcs.canonicalize(body))
        if sid != m["snapshot_id"]:
            return "manifest snapshot_id is not sha256 of its JCS body"
        if sid != pred["snapshot"]["snapshot_id"]:
            return "receipt snapshot_id differs from the manifest"

    v.run("snapshot.leaves", leaves)
    v.run("snapshot.root", root)
    v.run("snapshot.tree_size", tree_size)
    v.run("snapshot.snapshot_id", snapshot_id)

    for i, c in enumerate(citations):

        def in_snapshot(c=c):
            idx = c["inclusion_proof"]["leaf_index"]
            if not 0 <= idx < len(m["leaves"]):
                return "leaf_index outside the manifest"
            leaf = m["leaves"][idx]
            for k in ("chunk_id", "chunk_sha256", "leaf_hash"):
                if leaf[k] != c[k]:
                    return f"{k} differs from manifest leaf {idx}"
            if c["span"] is not None and c["span"]["end"] > leaf["chars"]:
                return f"span ends after the chunk ({leaf['chars']} code points)"

        v.run(f"citation[{i}].in_snapshot", in_snapshot)


def _check_artefact(name: str, data: bytes, pred: dict) -> str | None:
    key = parse_artefact_name(name)
    if key[0] in TEXT_ARTEFACTS:
        want, got = pred[TEXT_ARTEFACTS[key[0]]], _sha256(text.canonical(data))
    elif key[0] in MODEL_ARTEFACTS:
        want, got = pred["model"][MODEL_ARTEFACTS[key[0]]], _sha256(data)
    else:
        _, i, part = key
        if i >= len(pred["core"]):
            return f"receipt has {len(pred['core'])} core calls"
        want, got = pred["core"][i][f"{part}_sha256"], _sha256(data)
    if want != got:
        return f"sha256 {got} does not match the receipt ({want})"
    return None
