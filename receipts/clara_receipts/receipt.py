"""Answer receipts: an in-toto Statement v1 whose subject is the answer, signed in DSSE.

The predicate binds the question, the snapshot root with an inclusion proof per cited
chunk, the model, the code commit and every core call. It has no timestamp, so the same
inputs and key give the same envelope bytes (Ed25519 signing is deterministic).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from clara_receipts import dsse, jcs, merkle, text
from clara_receipts.snapshot import Snapshot

SCHEMA_VERSION = "clara.receipts.receipt/0"
STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
PREDICATE_TYPE = "https://futuros.xyz/clara/receipt/v0"
SUBJECT_NAME = "answer"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class ReceiptError(ValueError):
    pass


def _hex(name: str, value: str | None, nullable: bool = False) -> str | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str) or not _SHA256.match(value):
        raise ReceiptError(f"{name}: expected 64 lowercase hex characters, got {value!r}")
    return value


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Cite:
    chunk_id: str
    span: tuple[int, int] | None = None


@dataclass(frozen=True)
class Model:
    name: str
    weights_sha256: str
    adapter_sha256: str | None = None


@dataclass(frozen=True)
class CoreCall:
    """Digests of a core call's exact input, output and certificate bytes."""

    input_sha256: str
    output_sha256: str
    certificate_sha256: str | None = None

    @classmethod
    def from_bytes(cls, input: bytes, output: bytes, certificate: bytes | None = None) -> CoreCall:
        return cls(sha256_hex(input), sha256_hex(output), None if certificate is None else sha256_hex(certificate))


def citation(snapshot: Snapshot, cite: Cite) -> dict:
    index, leaf = snapshot.leaf(cite.chunk_id)
    span = None
    if cite.span is not None:
        start, end = cite.span
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= leaf["chars"]):
            raise ReceiptError(f"{cite.chunk_id!r}: span {cite.span} outside [0, {leaf['chars']}] or empty")
        span = {"start": start, "end": end}
    path = snapshot.tree.inclusion_proof(index)
    # Never sign a proof the strict check would reject against the signed root and tree_size.
    m = snapshot.manifest
    if not merkle.verify_inclusion(bytes.fromhex(leaf["leaf_hash"]), index, m["tree_size"], path, bytes.fromhex(m["root"])):
        raise ReceiptError(f"{cite.chunk_id!r}: inclusion proof does not verify against the snapshot root")
    return {
        "chunk_id": cite.chunk_id,
        "chunk_sha256": leaf["chunk_sha256"],
        "leaf_hash": leaf["leaf_hash"],
        "inclusion_proof": {"leaf_index": index, "path": [h.hex() for h in path]},
        "span": span,
    }


def build_predicate(
    *,
    question: bytes | str,
    answer: bytes | str,
    snapshot: Snapshot,
    cites: list[Cite],
    model: Model,
    code_commit: str,
    core: list[CoreCall],
) -> dict:
    if len(set(cites)) != len(cites):
        raise ReceiptError("duplicate citation")
    if not isinstance(code_commit, str) or not _COMMIT.match(code_commit):
        raise ReceiptError(f"code_commit: expected 40 lowercase hex characters, got {code_commit!r}")
    if not isinstance(model.name, str) or not model.name:
        raise ReceiptError("model.name: expected a non-empty string")
    m = snapshot.manifest
    citations = [citation(snapshot, c) for c in cites]
    # The proof walk does not pin tree_size for every index (RFC 9162 paths share shapes across
    # sizes), so a manifest edited after loading must also match the tree rebuilt from its leaves.
    if m["root"] != snapshot.tree.root.hex() or m["tree_size"] != snapshot.tree.size:
        raise ReceiptError("snapshot root or tree_size differs from the tree of its leaves")
    return {
        "schema_version": SCHEMA_VERSION,
        "question_sha256": sha256_hex(text.canonical_bytes(question)),
        "answer_sha256": sha256_hex(text.canonical_bytes(answer)),
        "snapshot": {"root": m["root"], "tree_size": m["tree_size"], "snapshot_id": m["snapshot_id"]},
        "citations": citations,
        "model": {
            "name": model.name,
            "weights_sha256": _hex("model.weights_sha256", model.weights_sha256),
            "adapter_sha256": _hex("model.adapter_sha256", model.adapter_sha256, nullable=True),
        },
        "code_commit": code_commit,
        "core": [
            {
                "input_sha256": _hex(f"core[{i}].input_sha256", c.input_sha256),
                "output_sha256": _hex(f"core[{i}].output_sha256", c.output_sha256),
                "certificate_sha256": _hex(f"core[{i}].certificate_sha256", c.certificate_sha256, nullable=True),
            }
            for i, c in enumerate(core)
        ],
    }


def build_statement(predicate: dict) -> dict:
    return {
        "_type": STATEMENT_TYPE,
        "subject": [{"name": SUBJECT_NAME, "digest": {"sha256": predicate["answer_sha256"]}}],
        "predicateType": PREDICATE_TYPE,
        "predicate": predicate,
    }


def sign_statement(statement: dict, private_key: dsse.Signer) -> bytes:
    """The DSSE envelope as JCS bytes; the payload is the JCS form of the statement."""
    env = dsse.sign(dsse.INTOTO_PAYLOAD_TYPE, jcs.dumps(statement), private_key)
    return dsse.envelope_bytes(env)


def build_receipt(private_key: dsse.Signer, **kwargs) -> bytes:
    return sign_statement(build_statement(build_predicate(**kwargs)), private_key)
