"""``python -m clara_receipts_verify RECEIPT.json --pubkey PUB [--snapshot MANIFEST] [--artefact name=path ...]
[--require-artefacts]``.

Prints the verdict as JCS and exits 0 only if every check passes (1 otherwise, 2 on usage errors).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from clara_receipts_verify import jcs
from clara_receipts_verify.check import UsageError, parse_artefact_name, verify


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m clara_receipts_verify")
    ap.add_argument("receipt", help="DSSE envelope (JSON)")
    ap.add_argument("--pubkey", required=True, help="Ed25519 public key, SubjectPublicKeyInfo PEM")
    ap.add_argument("--snapshot", help="snapshot manifest the receipt cites")
    ap.add_argument(
        "--artefact", action="append", default=[], metavar="NAME=PATH",
        help="recompute a bound digest from a file: question, answer, weights, adapter, core[i].input|output|certificate",
    )
    ap.add_argument(
        "--require-artefacts", action="store_true",
        help="fail unless an artefact is given for every digest the receipt binds",
    )
    args = ap.parse_args(argv)
    try:
        artefacts = {}
        for item in args.artefact:
            name, sep, path = item.partition("=")
            if not sep:
                raise UsageError(f"--artefact {item!r}: expected NAME=PATH")
            parse_artefact_name(name)
            if name in artefacts:
                raise UsageError(f"--artefact {name} given twice")
            artefacts[name] = Path(path).read_bytes()
        verdict = verify(
            Path(args.receipt).read_bytes(),
            Path(args.pubkey).read_bytes(),
            Path(args.snapshot).read_bytes() if args.snapshot else None,
            artefacts,
            require_artefacts=args.require_artefacts,
        )
    except (UsageError, OSError) as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
    sys.stdout.buffer.write(jcs.canonicalize(verdict) + b"\n")
    return 0 if verdict["ok"] else 1
