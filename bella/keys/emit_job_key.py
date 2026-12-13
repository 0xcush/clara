"""Retired: not part of the runbook. The operator makes the job identity on their own machine
(make_blob.py new-job), so no job key is generated on or carried from the operator host. Kept only because
tests/test_blob.py builds its job-key fixtures with it; delete it once those move to new-job.

    python bella/keys/emit_job_key.py JOB [--out PATH] [--recipient FILE] [--wrapped-dir DIR]

Generates a fresh X25519 identity, writes it wrapped to the operator recipient as DIR/job-JOB.key.age
(default bella/keys/, git-ignored; the node cannot open it, so it may ride in the bundle), and
emits the job-key part: two comment lines and the identity line. It goes to stdout only when
stdout is a terminal; a file or a pipe would keep it, so that is refused (exit 2) unless --out
PATH names a new file, created 0600 and never overwritten. The operator host never holds the HF token, so
the operator joins the two on their side: carry this output to their machine, run make_blob.py on
it, paste the blob into the launcher, then delete it. The operator identity is never read here.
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
from crypto import JOB_RE, CryptoError, operator_recipient  # noqa: E402


def open_out(path: Path) -> int:
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job")
    ap.add_argument("--out", type=Path, default=None, help="write the job-key part to this new file (0600)")
    ap.add_argument("--recipient", type=Path, default=BELLA / "keys" / "recipient.txt")
    ap.add_argument("--wrapped-dir", type=Path, default=BELLA / "keys")
    args = ap.parse_args(argv)
    if not JOB_RE.fullmatch(args.job):
        ap.error(f"bad job name {args.job!r}")
    if args.out is None and not os.isatty(sys.stdout.fileno()):
        print("emit_job_key: stdout is a file or a pipe; the job key would be stored there. Run it in a "
              "terminal, or pass --out PATH", file=sys.stderr)
        return 2
    try:
        host_recipient = operator_recipient(args.recipient)
    except CryptoError as e:
        print(f"emit_job_key: {e}", file=sys.stderr)
        return 2
    wrapped = args.wrapped_dir / f"job-{args.job}.key.age"
    if wrapped.exists():
        print(f"emit_job_key: {wrapped} exists; pick a new job name", file=sys.stderr)
        return 2
    out_fd = None
    if args.out is not None:
        try:
            out_fd = open_out(args.out)
        except OSError as e:
            print(f"emit_job_key: cannot create {args.out}: {e.strerror}; it must not exist", file=sys.stderr)
            return 2
    ident = x25519.Identity.generate()
    part = (f"# bella job key for {args.job}; give to make_blob.py, then delete\n"
            f"# public key: {ident.to_public()}\n{ident}\n")
    try:
        args.wrapped_dir.mkdir(parents=True, exist_ok=True)
        with open(wrapped, "xb") as fh:
            fh.write(pyrage.encrypt(f"{ident}\n".encode(), [host_recipient]))
    except OSError as e:
        if out_fd is not None:
            os.close(out_fd)
            args.out.unlink()
        print(f"emit_job_key: cannot write {wrapped}: {e.strerror}", file=sys.stderr)
        return 2
    print(f"emit_job_key: wrapped copy for {args.job} at {wrapped}", file=sys.stderr)
    if out_fd is None:
        sys.stdout.write(part)
    else:
        with os.fdopen(out_fd, "w") as fh:
            fh.write(part)
        print(f"emit_job_key: job-key part at {args.out} (0600); delete it once the blob is made", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
