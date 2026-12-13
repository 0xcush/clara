"""Producer and verifier agree on 1000 random snapshots and receipts."""

from __future__ import annotations

from helpers import key_from_seed
from hypothesis import given, settings
from hypothesis import strategies as st

from clara_receipts import dsse, jcs
from clara_receipts.receipt import Cite, CoreCall, Model, build_predicate, build_statement, sign_statement
from clara_receipts.snapshot import Snapshot, build_manifest
from clara_receipts_verify import jcs as vjcs
from clara_receipts_verify import merkle as vmerkle
from clara_receipts_verify.check import verify

hex64 = st.binary(min_size=32, max_size=32).map(bytes.hex)
names = st.text(st.characters(codec="ascii", categories=["Ll", "Nd"]), min_size=1, max_size=6)
paragraph = st.text(st.characters(blacklist_categories=["Cs", "Cc"]), min_size=1, max_size=30).filter(lambda s: s.strip(" \t"))
text_doc = st.lists(paragraph, min_size=0, max_size=6).map(lambda ps: "\n\n".join(ps).encode("utf-8"))
scalar = st.none() | st.booleans() | st.integers(-(10**6), 10**6) | st.floats(allow_nan=False, allow_infinity=False) | st.text(max_size=10)
json_doc = (st.lists(scalar, max_size=6) | st.dictionaries(st.text(max_size=6), scalar, max_size=6) | scalar).map(jcs.dumps)


@st.composite
def cases(draw):
    docs = {}
    for name in draw(st.lists(names, min_size=1, max_size=5, unique=True)):
        kind = draw(st.sampled_from(["txt", "md", "json"]))
        docs[f"{name}.{kind}"] = draw(json_doc if kind == "json" else text_doc)
    manifest = build_manifest(docs)
    leaves = manifest["leaves"]
    cites = []
    if leaves:
        for i in draw(st.lists(st.integers(0, len(leaves) - 1), max_size=4, unique=True)):
            leaf = leaves[i]
            span = None
            if leaf["chars"] > 0 and draw(st.booleans()):
                start = draw(st.integers(0, leaf["chars"] - 1))
                span = (start, draw(st.integers(start + 1, leaf["chars"])))
            cites.append(Cite(leaf["chunk_id"], span))
    core = [CoreCall(draw(hex64), draw(hex64), draw(st.none() | hex64)) for _ in range(draw(st.integers(0, 3)))]
    return {
        "manifest": manifest,
        "kwargs": dict(
            question=draw(st.text(max_size=40)),
            answer=draw(st.text(max_size=40)),
            snapshot=Snapshot(manifest),
            cites=cites,
            model=Model(draw(names), draw(hex64), draw(st.none() | hex64)),
            code_commit=draw(st.binary(min_size=20, max_size=20)).hex(),
            core=core,
        ),
        "seed": draw(st.binary(min_size=32, max_size=32)),
    }


@settings(max_examples=1000)
@given(cases())
def test_producer_and_verifier_agree(case):
    key = key_from_seed(case["seed"])
    pub = dsse.public_pem(key.public_key())
    statement = build_statement(build_predicate(**case["kwargs"]))
    env_bytes = sign_statement(statement, key)
    manifest = case["manifest"]
    verdict = verify(env_bytes, pub, jcs.dumps(manifest))
    assert verdict["ok"], [c for c in verdict["checks"] if not c["ok"]]
    # Independent recomputations agree with the producer's.
    assert vjcs.canonicalize(statement) == jcs.dumps(statement)
    assert vjcs.canonicalize(manifest) == jcs.dumps(manifest)
    head = vmerkle.tree_head([bytes.fromhex(leaf["leaf_hash"]) for leaf in manifest["leaves"]])
    assert head.hex() == manifest["root"]
    wrong = dsse.public_pem(key_from_seed(bytes(b ^ 0xFF for b in case["seed"])).public_key())
    assert not verify(env_bytes, wrong, jcs.dumps(manifest))["ok"]
