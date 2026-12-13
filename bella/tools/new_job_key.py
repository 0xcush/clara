"""Operator-host side: make a per-job age identity for a bella run.

    python bella/tools/new_job_key.py JOB [--recipient FILE] [--identity-dir DIR] [--bundle-dir DIR]

Writes the plaintext job identity to DIR/JOB.key on the operator host (default ~/.config/clara/jobs/, file
0600, dir 0700) and the same identity encrypted to the operator recipient to
bella/keys/job-JOB.key.age, which may travel in the bundle: the node cannot open it. Prints the
two paths and the job's public recipient; the identity itself is never printed. Getting the
plaintext identity into /dev/shm/clara-JOB/job.key (or BELLA_AGE_KEY) on the node is the manual
key-entry step (README.md, 'Key entry').
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pyrage
from pyrage import x25519

BELLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BELLA))
from crypto import JOB_RE, CryptoError, operator_recipient, write_private  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job")
    ap.add_argument("--recipient", type=Path, default=BELLA / "keys" / "recipient.txt")
    ap.add_argument("--identity-dir", type=Path, default=Path.home() / ".config" / "clara" / "jobs")
    ap.add_argument("--bundle-dir", type=Path, default=BELLA / "keys")
    args = ap.parse_args(argv)
    if not JOB_RE.fullmatch(args.job):
        ap.error(f"bad job name {args.job!r}")
    try:
        host_recipient = operator_recipient(args.recipient)
    except CryptoError as e:
        print(f"new_job_key: {e}", file=sys.stderr)
        return 2
    key_path = args.identity_dir / f"{args.job}.key"
    wrapped = args.bundle_dir / f"job-{args.job}.key.age"
    if key_path.exists() or wrapped.exists():
        print(f"new_job_key: {key_path} or {wrapped} exists; pick a new job name", file=sys.stderr)
        return 2
    args.identity_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.identity_dir, 0o700)
    ident = x25519.Identity.generate()
    secret = str(ident) + "\n"
    write_private(key_path, secret)
    args.bundle_dir.mkdir(parents=True, exist_ok=True)
    wrapped.write_bytes(pyrage.encrypt(secret.encode(), [host_recipient]))
    print(f"new_job_key: identity for {args.job} written to {key_path} (0600, the operator host only)")
    print(f"new_job_key: wrapped copy for the bundle: {wrapped}")
    print(f"new_job_key: job recipient {ident.to_public()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
