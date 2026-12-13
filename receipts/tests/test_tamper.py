"""Claim C8: every single-field mutation of a receipt is rejected.

The mutation list comes from the schemas (``mutations.Walker``): the DSSE envelope schema
reaches the statement through ``contentSchema`` and the statement schema reaches the
predicate through ``$ref``, so every envelope, statement and predicate field is mutated.
"""

from __future__ import annotations

import copy

import pytest
from helpers import MUTATION_COUNTS, base_case, key_from_seed, load_schemas, registry, resign, sign_case
from mutations import Walker

from clara_receipts import dsse, jcs
from clara_receipts_verify.check import verify

KEY = key_from_seed(b"\x07" * 32)
PUB = dsse.public_pem(KEY.public_key())

# Fields only the key holder asserts: nothing outside the receipt pins them, so a re-signed
# receipt may change them and still verify. Everything else is pinned by the artefacts and
# snapshot given to the verifier.
SIGNER_ASSERTED = {"/predicate/model/name", "/predicate/code_commit", "/predicate/citations"}
SIGNER_ASSERTED_PREFIXES = ("/predicate/citations/[]/span",)


def _signer_asserted(path: str) -> bool:
    p = path.removeprefix("/payload/<content>")
    return p in SIGNER_ASSERTED or p.startswith(SIGNER_ASSERTED_PREFIXES)


def _walker(name: str) -> Walker:
    return Walker(registry(), load_schemas()[name])


@pytest.fixture(scope="module", params=[True, False], ids=["adapter", "no_adapter"])
def case(request):
    c = base_case(adapter=request.param)
    statement, env_bytes = sign_case(c, KEY)
    c.update(statement=statement, env_bytes=env_bytes)
    verdict = verify(env_bytes, PUB, c["manifest_bytes"], c["artefacts"], require_artefacts=True)
    assert verdict["ok"], [x for x in verdict["checks"] if not x["ok"]]
    return c


def test_tamper_mutations_cover_every_schema_path(case):
    for name, instance in (("dsse-envelope-v0", jcs.loads(case["env_bytes"])), ("snapshot-v0", case["manifest"])):
        walker = _walker(name)
        static = walker.schema_paths()
        mutated = {m.path for m in walker.mutations(instance)}
        assert static - mutated == set(), f"{name}: schema paths with no mutation"
    static = _walker("dsse-envelope-v0").schema_paths()
    assert "/payload/<content>/predicate/citations/[]/inclusion_proof/path/[]" in static
    assert "/signatures/[]/keyid" in static


def test_tamper_every_envelope_field_rejected(case):
    """Without the key: any change to the envelope, statement or predicate fails verification."""
    muts = list(_walker("dsse-envelope-v0").mutations(jcs.loads(case["env_bytes"])))
    accepted = []
    for m in muts:
        data = jcs.dumps(m.value)
        assert data != case["env_bytes"], (m.path, m.desc)
        if verify(data, PUB, case["manifest_bytes"], case["artefacts"])["ok"]:
            accepted.append((m.path, m.desc))
    assert accepted == []
    MUTATION_COUNTS["envelope (unsigned)"] += len(muts)


def test_tamper_every_field_rejected_without_snapshot_or_artefacts(case):
    """The signature alone rejects every mutation; artefacts and snapshot are not needed for that."""
    muts = list(_walker("dsse-envelope-v0").mutations(jcs.loads(case["env_bytes"])))
    accepted = [(m.path, m.desc) for m in muts if verify(jcs.dumps(m.value), PUB)["ok"]]
    assert accepted == []
    MUTATION_COUNTS["envelope (unsigned, receipt and key only)"] += len(muts)


def test_tamper_resigned_statement_rejected_unless_signer_asserted(case):
    """With the key: a re-signed lie is still caught wherever an artefact or the snapshot pins the field."""
    muts = list(_walker("statement-v0").mutations(case["statement"]))
    passed_asserted, wrongly_accepted = set(), []
    for m in muts:
        verdict = verify(resign(m.value, KEY), PUB, case["manifest_bytes"], case["artefacts"], require_artefacts=True)
        if verdict["ok"]:
            if _signer_asserted(m.path):
                passed_asserted.add(m.path)
            else:
                wrongly_accepted.append((m.path, m.desc))
    assert wrongly_accepted == []
    # The signer-asserted list is tight: each entry has a mutation that really goes undetected.
    assert {"/predicate/model/name", "/predicate/code_commit", "/predicate/citations"} <= passed_asserted
    assert any(p.startswith(SIGNER_ASSERTED_PREFIXES) for p in passed_asserted)
    MUTATION_COUNTS["statement (re-signed)"] += len(muts)


def test_tamper_snapshot_manifest_rejected(case):
    muts = list(_walker("snapshot-v0").mutations(case["manifest"]))
    accepted = []
    for m in muts:
        data = jcs.dumps(m.value)
        assert data != case["manifest_bytes"]
        if verify(case["env_bytes"], PUB, data, case["artefacts"])["ok"]:
            accepted.append((m.path, m.desc))
    assert accepted == []
    MUTATION_COUNTS["snapshot manifest"] += len(muts)


def test_tamper_artefacts_rejected(case):
    n = 0
    for name, data in case["artefacts"].items():
        for bad in (data + b"x", data[:-1], b""):
            arts = {**case["artefacts"], name: bad}
            verdict = verify(case["env_bytes"], PUB, case["manifest_bytes"], arts)
            assert not verdict["ok"], name
            failed = {c["check"] for c in verdict["checks"] if not c["ok"]}
            assert failed == {f"artefact:{name}"}, (name, failed)
            n += 1
    MUTATION_COUNTS["artefact bytes"] += n


def _inclusion_mutations(statement: dict):
    """Proofs RFC 9162 section 2.1.3.2 rejects, per citation, in a statement the key holder re-signs."""
    pred = statement["predicate"]
    n = pred["snapshot"]["tree_size"]

    def edit(fn):
        s = copy.deepcopy(statement)
        fn(s["predicate"])
        return s

    for i, c in enumerate(pred["citations"]):
        proof = c["inclusion_proof"]

        def at(p, i=i):
            return p["citations"][i]["inclusion_proof"]

        yield i, "leaf_index = tree_size", edit(lambda p, at=at: at(p).update(leaf_index=n))
        yield i, "leaf_index = tree_size + 7", edit(lambda p, at=at: at(p).update(leaf_index=n + 7))
        yield i, "leaf_index = -1", edit(lambda p, at=at: at(p).update(leaf_index=-1))
        yield i, "tree_size = 0", edit(lambda p: p["snapshot"].update(tree_size=0))
        yield i, "path extended by the root", edit(lambda p, at=at: at(p)["path"].append(p["snapshot"]["root"]))
        yield i, "path extended by its last element", edit(lambda p, at=at, proof=proof: at(p)["path"].append(proof["path"][-1]))
        yield i, "path truncated", edit(lambda p, at=at: at(p)["path"].pop())
        yield i, "path emptied", edit(lambda p, at=at: at(p).update(path=[]))
        yield i, "tree_size doubled", edit(lambda p: p["snapshot"].update(tree_size=2 * n))


def test_tamper_resigned_strict_inclusion(case):
    """Re-signed with the key and checked without the manifest: only the inclusion check stands
    between these proofs and acceptance, and it rejects every one."""
    muts = list(_inclusion_mutations(case["statement"]))
    assert len(muts) == 9 * len(case["statement"]["predicate"]["citations"])
    for i, desc, statement in muts:
        verdict = verify(resign(statement, KEY), PUB)
        assert not verdict["ok"], (i, desc)
        failed = {c["check"] for c in verdict["checks"] if not c["ok"]}
        assert f"citation[{i}].inclusion" in failed or "statement_schema" in failed, (i, desc, failed)
    MUTATION_COUNTS["inclusion proof (re-signed)"] += len(muts)
