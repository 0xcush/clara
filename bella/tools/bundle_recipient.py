"""The job recipient as embedded in a cut bundle, checked against the bundle's own BUNDLE.json.

    python3 -I bundle_recipient.py BUNDLE.tar.gz JOB

Exit 0 printing the bundle commit, the recipient, its key id and the file's sha256; exit 1 with one
`MISS:` line when the record is absent, unlisted, differs from its listed sha256 or is not exactly
one age X25519 recipient line. Standard library only: ready.sh runs it under the system python3
from a worktree of the commit being readied, so nothing is imported from the tree it inspects.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile

BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_GEN = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)


class Miss(Exception):
    pass


def _polymod(values: list[int]) -> int:
    chk = 1
    for v in values:
        top = chk >> 25
        chk = (chk & 0x1FFFFFF) << 5 ^ v
        for i in range(5):
            if (top >> i) & 1:
                chk ^= _GEN[i]
    return chk


def is_recipient(s: str) -> bool:
    """keys/blob.is_recipient: lower-case Bech32, hrp `age`, 32 data bytes, valid checksum."""
    if not s.isascii() or s.lower() != s:
        return False
    pos = s.rfind("1")
    if s[:pos] != "age" or len(s) - pos - 1 < 6 or any(c not in BECH32 for c in s[pos + 1:]):
        return False
    d = [BECH32.index(c) for c in s[pos + 1:]]
    if _polymod([ord(c) >> 5 for c in "age"] + [0] + [ord(c) & 31 for c in "age"] + d) != 1:
        return False
    nbits = 5 * (len(d) - 6)
    acc = 0
    for v in d[:-6]:
        acc = acc << 5 | v
    pad = nbits % 8
    return nbits // 8 == 32 and pad < 5 and acc & ((1 << pad) - 1) == 0


def key_id(recipient: str) -> str:
    """keys/blob.key_id: the first 16 hex digits of sha256 of the recipient string."""
    return hashlib.sha256(recipient.encode("ascii")).hexdigest()[:16]


def read(tgz: str, job: str) -> dict:
    rel = f"keys/jobs/{job}.recipient"
    try:
        with tarfile.open(tgz, "r:gz") as t:
            members = {m.name: m for m in t.getmembers()}
            pre = "bella/" if "bella/BUNDLE.json" in members else ""
            if pre + "BUNDLE.json" not in members or not members[pre + "BUNDLE.json"].isfile():
                raise Miss("BUNDLE.json is not in the bundle")
            info = json.load(t.extractfile(members[pre + "BUNDLE.json"]))
            m = members.get(pre + rel)
            if m is None:
                raise Miss(f"{rel} is not in the bundle")
            if not m.isfile():
                raise Miss(f"{rel} is not a regular file")
            raw = t.extractfile(m).read()
    except (OSError, EOFError, tarfile.TarError, ValueError) as e:
        raise Miss(f"cannot read {tgz}: {type(e).__name__}") from None
    if not isinstance(info, dict) or not isinstance(info.get("files"), list):
        raise Miss("BUNDLE.json has no files list")
    ent = [f for f in info["files"] if isinstance(f, dict) and f.get("path") == rel]
    if len(ent) != 1:
        raise Miss(f"{rel} is listed {len(ent)} times in BUNDLE.json, not once")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != ent[0].get("sha256"):
        raise Miss(f"{rel} sha256 {digest} differs from BUNDLE.json")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise Miss(f"{rel} is not ASCII") from None
    line = text[:-1] if text.endswith("\n") else text
    if "\n" in line or "\r" in line or not is_recipient(line):
        raise Miss(f"{rel} is not exactly one age recipient line")
    return {"commit": info.get("commit"), "recipient": line, "key_id": key_id(line), "sha256": digest}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: bundle_recipient.py BUNDLE.tar.gz JOB", file=sys.stderr)
        return 2
    try:
        r = read(argv[0], argv[1])
    except Miss as e:
        print(f"MISS: {e}")
        return 1
    print(f"bundle commit {r['commit']}")
    print(f"recipient {r['recipient']}")
    print(f"key id {r['key_id']}")
    print(f"file sha256 {r['sha256']} (listed in BUNDLE.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
