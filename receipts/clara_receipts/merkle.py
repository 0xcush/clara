"""RFC 6962 / RFC 9162 Merkle tree over SHA-256.

``leaf = SHA256(0x00 || data)``, ``node = SHA256(0x01 || left || right)``. Built bottom-up:
adjacent pairs are hashed and an unpaired last node is carried up unchanged, which yields
the same tree as the RFC's recursive split at the largest power of two below n.
"""

from __future__ import annotations

import hashlib


def leaf_hash(data: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + data).digest()


def node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


EMPTY_ROOT = hashlib.sha256(b"").digest()


class MerkleTree:
    def __init__(self, leaf_hashes: list[bytes]):
        for h in leaf_hashes:
            if len(h) != 32:
                raise ValueError("leaf hashes must be 32 bytes")
        self.levels: list[list[bytes]] = [list(leaf_hashes)]
        level = self.levels[0]
        while len(level) > 1:
            nxt = [node_hash(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
            if len(level) % 2:
                nxt.append(level[-1])
            self.levels.append(nxt)
            level = nxt

    @property
    def size(self) -> int:
        return len(self.levels[0])

    @property
    def root(self) -> bytes:
        return self.levels[-1][0] if self.size else EMPTY_ROOT

    def inclusion_proof(self, index: int) -> list[bytes]:
        """Audit path for leaf ``index``, leaf to root, as in RFC 9162 section 2.1.3.1
        (numbering of draft-ietf-trans-rfc6962-bis-42, from which RFC 9162 was published)."""
        if not _is_index(index) or not 0 <= index < self.size:
            raise IndexError(f"leaf index {index!r} outside tree of size {self.size}")
        path = []
        for level in self.levels[:-1]:
            sibling = index ^ 1
            if sibling < len(level):
                path.append(level[sibling])
            index >>= 1
        return path


def _is_index(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def verify_inclusion(leaf: bytes, index: int, size: int, path: list[bytes], root: bytes) -> bool:
    """RFC 9162 section 2.1.3.2. Fails on ``size == 0``, an index outside ``[0, size)``, a path
    with elements left once ``sn`` reaches 0, a path that ends before it does, and any hash
    that is not 32 bytes."""
    if not (_is_index(index) and _is_index(size)) or size <= 0 or not 0 <= index < size:
        return False
    if any(not isinstance(h, bytes) or len(h) != 32 for h in (leaf, root, *path)):
        return False
    fn, sn, r = index, size - 1, leaf
    for p in path:
        if sn == 0:
            return False
        if fn % 2 == 1 or fn == sn:
            r = node_hash(p, r)
            while fn % 2 == 0 and fn != 0:
                fn //= 2
                sn //= 2
        else:
            r = node_hash(r, p)
        fn //= 2
        sn //= 2
    return sn == 0 and r == root
