"""RFC 9162 section 2.1.3.2 exactly, in the producer's helper and the independent verifier.

Each rejection case is built so that a laxer walk would accept it: the root is the one the
truncated or over-long path really reaches, so only the index, size and path-length checks
of the RFC can refuse it. Whole receipts with these proofs: ``test_tamper_resigned_strict_inclusion``.
"""

from __future__ import annotations

import pytest

from clara_receipts import merkle
from clara_receipts.merkle import EMPTY_ROOT, MerkleTree, leaf_hash, node_hash
from clara_receipts_verify import merkle as vmerkle

IMPLS = {"producer": merkle.verify_inclusion, "verifier": vmerkle.verify_inclusion}

LEAVES = [leaf_hash(b"leaf %d" % i) for i in range(5)]
TREE = MerkleTree(LEAVES)


@pytest.fixture(params=sorted(IMPLS))
def check(request):
    return IMPLS[request.param]


def test_strict_inclusion_accepts_every_valid_proof(check):
    for i, leaf in enumerate(LEAVES):
        assert check(leaf, i, TREE.size, TREE.inclusion_proof(i), TREE.root)
    assert check(LEAVES[0], 0, 1, [], LEAVES[0])


@pytest.mark.parametrize("index", [5, 6, 2**64 - 1])
def test_strict_inclusion_rejects_index_at_or_past_tree_size(check, index):
    assert not check(LEAVES[4], index, 5, TREE.inclusion_proof(4), TREE.root)


@pytest.mark.parametrize("index", [-1, -5, -(2**64)])
def test_strict_inclusion_rejects_negative_index(check, index):
    # -1 & 3 == 3: a walk on masked bits would treat -1 as the last leaf of a 4-leaf tree.
    four = MerkleTree(LEAVES[:4])
    assert check(LEAVES[3], 3, 4, four.inclusion_proof(3), four.root)
    assert not check(LEAVES[3], index, 4, four.inclusion_proof(3), four.root)


def test_strict_inclusion_rejects_empty_tree(check):
    # Without the size check the walk ends at once with r == leaf == root.
    assert not check(EMPTY_ROOT, 0, 0, [], EMPTY_ROOT)
    assert not check(LEAVES[0], 0, 0, [], LEAVES[0])


def test_strict_inclusion_rejects_leftover_path_elements(check):
    # sn reaches 0 with elements left; a walk that stopped there would match the root.
    for i in range(5):
        proof = TREE.inclusion_proof(i)
        assert not check(LEAVES[i], i, 5, proof + [LEAVES[0]], TREE.root)
    assert not check(LEAVES[0], 0, 1, [LEAVES[1]], LEAVES[0])


def test_strict_inclusion_rejects_path_ending_before_sn_reaches_zero(check):
    # The 2-leaf proof reaches the 2-leaf root, but the statement claims 4 leaves.
    root2 = node_hash(LEAVES[0], LEAVES[1])
    assert check(LEAVES[0], 0, 2, [LEAVES[1]], root2)
    assert not check(LEAVES[0], 0, 4, [LEAVES[1]], root2)
    assert not check(LEAVES[0], 0, 3, [LEAVES[1]], root2)


def test_strict_inclusion_rejects_tree_size_with_another_path_shape(check):
    for i in range(5):
        proof = TREE.inclusion_proof(i)
        for size in (1, 2, 3, 4, 9, 10, 16):
            assert not check(LEAVES[i], i, size, proof, TREE.root), (i, size)


def test_strict_inclusion_does_not_pin_tree_size_by_itself(check):
    # Leaves 0..3 of a 5-leaf tree have the same path shape in trees of 6..8 leaves, so the
    # RFC walk accepts those sizes too. tree_size is bound by being signed next to the root.
    proof = TREE.inclusion_proof(0)
    assert all(check(LEAVES[0], 0, size, proof, TREE.root) for size in (5, 6, 7, 8))
    assert not check(LEAVES[4], 4, 6, TREE.inclusion_proof(4), TREE.root)


def test_strict_inclusion_rejects_non_integers_and_short_hashes(check):
    proof = TREE.inclusion_proof(1)
    assert not check(LEAVES[1], True, 5, proof, TREE.root)
    assert not check(LEAVES[1], 1.0, 5, proof, TREE.root)
    assert not check(LEAVES[1], 1, 5.0, proof, TREE.root)
    assert not check(LEAVES[1][:31], 1, 5, proof, TREE.root)
    assert not check(LEAVES[1], 1, 5, proof, TREE.root + b"\x00")
    assert not check(LEAVES[1], 1, 5, [proof[0][:31]] + proof[1:], TREE.root)
    assert not check(b"", 0, 1, [], b"")


@pytest.mark.parametrize("index", [-1, 5, True])
def test_strict_inclusion_producer_refuses_to_prove_outside_tree(index):
    with pytest.raises(IndexError):
        TREE.inclusion_proof(index)
    with pytest.raises(IndexError):
        MerkleTree([]).inclusion_proof(0)
