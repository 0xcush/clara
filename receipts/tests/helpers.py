from __future__ import annotations

import base64
import json
import os
import re
from collections import Counter
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from clara_receipts import dsse, jcs
from clara_receipts.receipt import Cite, CoreCall, Model, build_predicate, build_statement, sha256_hex, sign_statement
from clara_receipts.snapshot import Snapshot, build_manifest

RECEIPTS = Path(__file__).resolve().parents[1]
REPO = RECEIPTS.parent
SCHEMAS = RECEIPTS / "schemas"
VECTORS = Path(__file__).resolve().parent / "vectors"

# Filled by the tamper tests, printed in the pytest terminal summary.
MUTATION_COUNTS: Counter = Counter()


def _go_func_body(source: str, func: str) -> str:
    return re.search(r"^func %s\(\) .*?^\}$" % func, source, re.S | re.M).group(0)


def _go_hd(text: str) -> list[bytes]:
    return [bytes.fromhex(h) for h in re.findall(r'hd\("([0-9a-f]*)"\)', text)]


def merkle_constants() -> dict:
    """LeafInputs, NodeHashes and RootHashes from the copied constants.go, as bytes."""
    source = (VECTORS / "merkle" / "testonly" / "constants.go").read_text()
    roots = _go_func_body(source, "RootHashes")
    assert "EmptyRootHash()," in roots.splitlines()[2]
    return {
        "leaves": _go_hd(_go_func_body(source, "LeafInputs")),
        # NodeHashes is one Go slice literal per level, separated by "}, {".
        "nodes": [_go_hd(level) for level in _go_func_body(source, "NodeHashes").split("}, {")],
        "roots": _go_hd(_go_func_body(source, "EmptyRootHash")) + _go_hd(roots),
    }


def _b64(s: str) -> bytes:
    return base64.b64decode(s, validate=True)


def inclusion_probes() -> list[tuple[str, dict]]:
    """transparency-dev's inclusion probes: (path relative to the vector dir, probe with bytes decoded)."""
    root = VECTORS / "merkle" / "inclusion"
    out = []
    for p in sorted(root.rglob("*.json")):
        raw = json.loads(p.read_bytes())
        probe = {
            "leaf_index": raw["leafIdx"],
            "tree_size": raw["treeSize"],
            "root": _b64(raw["root"]),
            "leaf_hash": _b64(raw["leafHash"]),
            "proof": [_b64(h) for h in raw["proof"] or []],
            "desc": raw["desc"],
            "want_err": raw["wantErr"],
        }
        out.append((p.relative_to(root).as_posix(), probe))
    return out


def load_schemas() -> dict[str, dict]:
    return {p.name.removesuffix(".schema.json"): json.loads(p.read_text()) for p in sorted(SCHEMAS.glob("*.schema.json"))}


def registry() -> Registry:
    return Registry().with_resources(
        (s["$id"], Resource.from_contents(s, default_specification=DRAFT202012)) for s in load_schemas().values()
    )


def validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(load_schemas()[name], registry=registry())


def key_from_seed(seed: bytes) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(seed)


def write_keypair(
    directory: Path, seed: bytes = bytes(range(32)), passphrase: bytes | None = None
) -> tuple[Path, Path, Ed25519PrivateKey]:
    """Throwaway test key in a temp dir: PKCS#8 PEM (mode 600, encrypted if a passphrase is given) and SPKI PEM."""
    key = key_from_seed(seed)
    enc = serialization.BestAvailableEncryption(passphrase) if passphrase else serialization.NoEncryption()
    priv = directory / "test-signing-key.pem"
    fd = os.open(priv, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, enc))
    pub = directory / "test-signing-key.pub.pem"
    pub.write_bytes(dsse.public_pem(key.public_key()))
    return priv, pub, key


DOCUMENTS = {
    "notes/budget.md": (
        "# Budget note\r\n\r\nThe 2026 allocation covers three programs.\nEach has a cap.\n\n"
        "Café rural recibe 20 unidades.\n\n  \t\nUnused trailing paragraph.\n"
    ).encode("utf-8"),
    "data/programs.json": b'[{"id":"a","cost":"2"},{"id":"b","cost":"5"},{"id":"c","cost":"1"}]',
    "data/meta.json": b'{"source":"synthetic","licence":"CC0-1.0","rows":3,"ratio":0.25}',
    "readme.txt": "\ufeffSynthetic snapshot for receipt tests.\n".encode("utf-8"),
}

QUESTION = "¿Cómo asignar un presupuesto de 20 entre los programas a, b y c?\n"
ANSWER = "Fund a at 5, b at 1.4 and c at 3 units; benefit 49 [1][2].\n"
WEIGHTS = b"synthetic weights, not a model"
ADAPTER = b"synthetic adapter"
CORE_FILES = [
    (b'{"budget":"20"}', b'{"x":["5","1.4","3"]}', b'{"verified":true}'),
    (b'{"budget":"30"}', b'{"x":["5","4","3"]}', None),
]
CODE_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def base_case(adapter: bool = True) -> dict:
    """A receipt with every optional value exercised, and every artefact it binds."""
    manifest = build_manifest(DOCUMENTS)
    snapshot = Snapshot(manifest)
    kwargs = dict(
        question=QUESTION,
        answer=ANSWER,
        snapshot=snapshot,
        cites=[
            Cite("notes/budget.md#p000002", (0, 10)),
            Cite("data/programs.json#r000001"),
            Cite("data/meta.json#k:licence", (1, 3)),
        ],
        model=Model("synthetic/test-model", sha256_hex(WEIGHTS), sha256_hex(ADAPTER) if adapter else None),
        code_commit=CODE_COMMIT,
        core=[CoreCall.from_bytes(*c) for c in CORE_FILES],
    )
    artefacts = {"question": QUESTION.encode(), "answer": ANSWER.encode(), "weights": WEIGHTS}
    if adapter:
        artefacts["adapter"] = ADAPTER
    for i, (inp, out, cert) in enumerate(CORE_FILES):
        artefacts[f"core[{i}].input"] = inp
        artefacts[f"core[{i}].output"] = out
        if cert is not None:
            artefacts[f"core[{i}].certificate"] = cert
    return {"kwargs": kwargs, "manifest": manifest, "manifest_bytes": jcs.dumps(manifest), "artefacts": artefacts}


def sign_case(case: dict, key: Ed25519PrivateKey) -> tuple[dict, bytes]:
    statement = build_statement(build_predicate(**case["kwargs"]))
    return statement, sign_statement(statement, key)


def resign(statement: dict, key: Ed25519PrivateKey) -> bytes:
    return sign_statement(statement, key)


def envelope(data: bytes) -> dict:
    return jcs.loads(data)
