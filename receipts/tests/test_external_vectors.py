"""Both implementations against transparency-dev/merkle's inclusion probes and tree constants,
copied unchanged into tests/vectors/merkle (PROVENANCE.md)."""

from __future__ import annotations

import pytest
from helpers import inclusion_probes, merkle_constants

from clara_receipts import merkle
from clara_receipts.merkle import MerkleTree, leaf_hash
from clara_receipts_verify import merkle as vmerkle

PROBES = inclusion_probes()
CONSTANTS = merkle_constants()
IMPLS = {"producer": merkle.verify_inclusion, "verifier": vmerkle.verify_inclusion}


def test_external_vectors_present():
    assert len(PROBES) == 98
    assert len(CONSTANTS["leaves"]) == 8 and len(CONSTANTS["roots"]) == 9
    assert [len(level) for level in CONSTANTS["nodes"]] == [8, 4, 2, 1]
    assert sum(not p["want_err"] for _, p in PROBES) == 6


@pytest.mark.parametrize("impl", sorted(IMPLS))
@pytest.mark.parametrize(("name", "probe"), PROBES, ids=[n for n, _ in PROBES])
def test_external_vectors_inclusion_probe(impl, name, probe):
    got = IMPLS[impl](probe["leaf_hash"], probe["leaf_index"], probe["tree_size"], probe["proof"], probe["root"])
    assert got is not probe["want_err"], probe["desc"]


@pytest.mark.parametrize("n", range(9))
def test_external_vectors_roots(n):
    leaves = CONSTANTS["leaves"][:n]
    assert MerkleTree([leaf_hash(x) for x in leaves]).root == CONSTANTS["roots"][n]
    assert vmerkle.tree_head([vmerkle.hash_leaf(x) for x in leaves]) == CONSTANTS["roots"][n]


def test_external_vectors_producer_proofs_match_upstream():
    """Every accepted upstream probe over the LeafInputs tree is the proof our tree produces."""
    leaves = [leaf_hash(x) for x in CONSTANTS["leaves"]]
    matched = 0
    for _, p in PROBES:
        if p["want_err"]:
            continue
        i, n = p["leaf_index"], p["tree_size"]
        if n <= len(leaves) and p["leaf_hash"] == leaves[i]:
            tree = MerkleTree(leaves[:n])
            assert tree.root == p["root"] == CONSTANTS["roots"][n]
            assert tree.inclusion_proof(i) == p["proof"]
            matched += 1
    assert matched == 5
