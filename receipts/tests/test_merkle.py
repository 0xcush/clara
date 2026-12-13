"""RFC 6962 / RFC 9162 Merkle trees: published vectors, a naive reference, and every proof up to n = 64."""

from __future__ import annotations

import hashlib

import pytest
from helpers import merkle_constants

from clara_receipts.merkle import EMPTY_ROOT, MerkleTree, leaf_hash, node_hash, verify_inclusion
from clara_receipts_verify import merkle as vmerkle

# transparency-dev/merkle testonly/constants.go, copied unchanged (tests/vectors/merkle/PROVENANCE.md).
CONSTANTS = merkle_constants()
LEAF_INPUTS = CONSTANTS["leaves"]
ROOTS = CONSTANTS["roots"]
NODES = CONSTANTS["nodes"]


# Naive reference: RFC 6962 sections 2.1 (MTH) and 2.1.1 (PATH), transcribed literally.
def mth(d: list[bytes]) -> bytes:
    n = len(d)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return hashlib.sha256(b"\x00" + d[0]).digest()
    k = 1
    while k * 2 < n:
        k *= 2
    return hashlib.sha256(b"\x01" + mth(d[:k]) + mth(d[k:])).digest()


def path(m: int, d: list[bytes]) -> list[bytes]:
    n = len(d)
    if n == 1:
        return []
    k = 1
    while k * 2 < n:
        k *= 2
    if m < k:
        return path(m, d[:k]) + [mth(d[k:])]
    return path(m - k, d[k:]) + [mth(d[:k])]


def _data(n: int) -> list[bytes]:
    return [b"leaf %d" % i for i in range(n)]


@pytest.mark.parametrize("n", range(len(ROOTS)))
def test_merkle_rfc6962_root_vectors(n):
    leaves = [leaf_hash(x) for x in LEAF_INPUTS[:n]]
    assert MerkleTree(leaves).root == ROOTS[n]
    assert vmerkle.tree_head([vmerkle.hash_leaf(x) for x in LEAF_INPUTS[:n]]) == ROOTS[n]


def test_merkle_rfc6962_node_vectors_are_the_8_leaf_proofs():
    tree = MerkleTree([leaf_hash(x) for x in LEAF_INPUTS])
    for level, row in enumerate(NODES[:-1]):
        assert tree.levels[level] == row
    assert tree.root == NODES[-1][0]
    for i in range(8):
        want = [NODES[level][(i >> level) ^ 1] for level in range(3)]
        assert tree.inclusion_proof(i) == want
        assert vmerkle.verify_inclusion(NODES[0][i], i, 8, want, ROOTS[8])


def test_merkle_empty_and_hash_domains():
    assert MerkleTree([]).root == EMPTY_ROOT == hashlib.sha256(b"").digest()
    assert leaf_hash(b"x") == hashlib.sha256(b"\x00x").digest()
    assert node_hash(b"a" * 32, b"b" * 32) == hashlib.sha256(b"\x01" + b"a" * 32 + b"b" * 32).digest()


@pytest.mark.parametrize("n", range(1, 65))
def test_merkle_matches_naive_reference_and_every_proof_verifies(n):
    data = _data(n)
    tree = MerkleTree([leaf_hash(x) for x in data])
    root = mth(data)
    assert tree.root == root
    assert vmerkle.tree_head([vmerkle.hash_leaf(x) for x in data]) == root
    for m in range(n):
        proof = tree.inclusion_proof(m)
        assert proof == path(m, data)
        assert vmerkle.verify_inclusion(leaf_hash(data[m]), m, n, proof, root)
        assert verify_inclusion(leaf_hash(data[m]), m, n, proof, root)
        # Wrong index, wrong size, truncated or extended path, other leaf: all rejected.
        assert not vmerkle.verify_inclusion(leaf_hash(data[m]), m, n, proof, hashlib.sha256(root).digest())
        assert not vmerkle.verify_inclusion(leaf_hash(b"other"), m, n, proof, root)
        if n > 1:
            assert not vmerkle.verify_inclusion(leaf_hash(data[m]), (m + 1) % n, n, proof, root)
            assert not vmerkle.verify_inclusion(leaf_hash(data[m]), m, n, proof[:-1], root)
        assert not vmerkle.verify_inclusion(leaf_hash(data[m]), m, n, proof + [root], root)
        for j in range(len(proof)):
            bad = list(proof)
            bad[j] = hashlib.sha256(bad[j]).digest()
            assert not vmerkle.verify_inclusion(leaf_hash(data[m]), m, n, bad, root)


def test_merkle_index_outside_tree():
    tree = MerkleTree([leaf_hash(b"a")])
    with pytest.raises(IndexError):
        tree.inclusion_proof(1)
    assert not vmerkle.verify_inclusion(leaf_hash(b"a"), 1, 1, [], tree.root)
    assert not vmerkle.verify_inclusion(leaf_hash(b"a"), -1, 1, [], tree.root)
    assert not vmerkle.verify_inclusion(leaf_hash(b"a"), 0, 0, [], tree.root)
