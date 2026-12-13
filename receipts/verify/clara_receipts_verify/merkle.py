"""RFC 9162 Merkle hashing and inclusion proof verification, written independently of the producer.

Section numbers follow draft-ietf-trans-rfc6962-bis-42, the draft RFC 9162 was published from.
"""

from __future__ import annotations

import hashlib


def hash_leaf(data: bytes) -> bytes:
    return hashlib.sha256(bytes([0]) + data).digest()


def hash_children(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(bytes([1]) + left + right).digest()


def tree_head(leaf_hashes: list[bytes]) -> bytes:
    """MTH of RFC 9162 section 2.1.1, by the recursive split at the largest power of two below n."""
    n = len(leaf_hashes)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return leaf_hashes[0]
    k = 1 << ((n - 1).bit_length() - 1)
    return hash_children(tree_head(leaf_hashes[:k]), tree_head(leaf_hashes[k:]))


def verify_inclusion(leaf: bytes, index: int, size: int, path: list[bytes], root: bytes) -> bool:
    """RFC 9162 section 2.1.3.2, step by step. An empty tree has no inclusion proofs, and every
    hash must be 32 bytes."""
    if type(index) is not int or type(size) is not int:
        return False
    if size == 0 or index < 0 or index >= size:
        return False
    for h in [leaf, root, *path]:
        if type(h) is not bytes or len(h) != 32:
            return False
    fn, sn, r = index, size - 1, leaf
    for p in path:
        # Step 4a: elements left once sn is 0.
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            r = hash_children(p, r)
            if not fn & 1:
                while fn and not fn & 1:
                    fn >>= 1
                    sn >>= 1
        else:
            r = hash_children(r, p)
        fn >>= 1
        sn >>= 1
    # Step 5: a path that ran out before sn reached 0 fails here.
    return sn == 0 and r == root
