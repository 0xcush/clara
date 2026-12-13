"""``python -m clara_receipts {snapshot,prove,sign,pubkey}``."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from clara_receipts import dsse, jcs, keys, sshagent
from clara_receipts.receipt import Cite, CoreCall, Model, ReceiptError, build_receipt, citation
from clara_receipts.snapshot import Snapshot, SnapshotError, snapshot_directory


def _file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write(data: bytes, out: str | None) -> None:
    if out:
        Path(out).write_bytes(data)
    else:
        sys.stdout.buffer.write(data + b"\n")


def _snapshot(args) -> int:
    manifest = snapshot_directory(args.directory)
    _write(jcs.dumps(manifest), args.out)
    if args.out:
        sys.stdout.write(f"{manifest['root']} {manifest['tree_size']} {manifest['snapshot_id']}\n")
    return 0


def _load_snapshot(path: str) -> Snapshot:
    return Snapshot(jcs.loads(Path(path).read_bytes()))


def _prove(args) -> int:
    snap = _load_snapshot(args.manifest)
    _write(jcs.dumps([citation(snap, Cite(c)) for c in args.chunk_id]), None)
    return 0


def _cites(args) -> list[Cite]:
    cites = [Cite(c) for c in args.cite]
    if args.citations:
        for entry in jcs.loads(Path(args.citations).read_bytes()):
            span = entry.get("span")
            cites.append(Cite(entry["chunk_id"], None if span is None else (span["start"], span["end"])))
    return cites


def _signer(args) -> dsse.Signer:
    if args.ssh_agent_key:
        if args.passphrase_env or args.passphrase_fd is not None or args.allow_unencrypted_key:
            raise keys.SigningKeyError("passphrase and --allow-unencrypted-key options apply to --key only")
        return sshagent.AgentKey(keys.load_ssh_public_key(args.ssh_agent_key))
    passphrase = None
    if args.passphrase_env:
        passphrase = keys.passphrase_from_env(args.passphrase_env)
    elif args.passphrase_fd is not None:
        passphrase = keys.passphrase_from_fd(args.passphrase_fd)
    return keys.load_private_key(args.key, passphrase, allow_unencrypted=args.allow_unencrypted_key)


def _sign(args) -> int:
    key = _signer(args)
    weights = args.weights_sha256 or _file_sha256(args.weights)
    adapter = args.adapter_sha256 or (_file_sha256(args.adapter) if args.adapter else None)
    core = []
    for inp, out, cert in args.core:
        core.append(
            CoreCall.from_bytes(
                Path(inp).read_bytes(), Path(out).read_bytes(), None if cert == "-" else Path(cert).read_bytes()
            )
        )
    envelope = build_receipt(
        key,
        question=Path(args.question).read_bytes(),
        answer=Path(args.answer).read_bytes(),
        snapshot=_load_snapshot(args.snapshot),
        cites=_cites(args),
        model=Model(args.model_name, weights, adapter),
        code_commit=args.code_commit,
        core=core,
    )
    _write(envelope, args.out)
    return 0


def _pubkey(args) -> int:
    key = _signer(args).public_key()
    sys.stdout.buffer.write(dsse.public_pem(key))
    sys.stderr.write(f"keyid {dsse.keyid(key)}\n")
    return 0


def _key_options(parser: argparse.ArgumentParser) -> None:
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--key", help="Ed25519 PKCS#8 PEM, passphrase-encrypted, mode 600; never inside the repo")
    src.add_argument("--ssh-agent-key", metavar="PUB", help="sign with the ssh-agent key whose ssh-ed25519 public key is in PUB")
    pw = parser.add_mutually_exclusive_group()
    pw.add_argument("--passphrase-env", metavar="NAME", help="read the key passphrase from environment variable NAME")
    pw.add_argument("--passphrase-fd", metavar="FD", type=int, help="read the key passphrase from file descriptor FD")
    parser.add_argument(
        "--allow-unencrypted-key", action="store_true", help="accept an unencrypted PKCS#8 key (still mode 600)"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m clara_receipts")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("snapshot", help="chunk a directory of documents into a Merkle snapshot manifest")
    s.add_argument("directory")
    s.add_argument("--out", help="manifest path (default: stdout)")
    s.set_defaults(fn=_snapshot)

    p = sub.add_parser("prove", help="citations with inclusion proofs for chunk ids")
    p.add_argument("manifest")
    p.add_argument("chunk_id", nargs="+")
    p.set_defaults(fn=_prove)

    g = sub.add_parser("sign", help="build and sign a receipt")
    _key_options(g)
    g.add_argument("--question", required=True, help="question text file")
    g.add_argument("--answer", required=True, help="answer text file")
    g.add_argument("--snapshot", required=True, help="snapshot manifest")
    g.add_argument("--cite", action="append", default=[], metavar="CHUNK_ID", help="cited chunk without a span")
    g.add_argument("--citations", help='JSON list of {"chunk_id": ..., "span": {"start", "end"} | null}')
    g.add_argument("--model-name", required=True)
    w = g.add_mutually_exclusive_group(required=True)
    w.add_argument("--weights", help="weights file to hash")
    w.add_argument("--weights-sha256")
    a = g.add_mutually_exclusive_group()
    a.add_argument("--adapter", help="adapter file to hash")
    a.add_argument("--adapter-sha256")
    g.add_argument("--code-commit", required=True, help="40-hex git commit")
    g.add_argument(
        "--core", nargs=3, action="append", default=[], metavar=("IN", "OUT", "CERT"),
        help="core call: exact input, output and certificate files ('-' for no certificate)",
    )
    g.add_argument("--out", help="receipt path (default: stdout)")
    g.set_defaults(fn=_sign)

    k = sub.add_parser("pubkey", help="print the PEM public key for a signing key (keyid on stderr)")
    _key_options(k)
    k.set_defaults(fn=_pubkey)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except (SnapshotError, ReceiptError, keys.SigningKeyError, jcs.JCSError, OSError, ValueError, TypeError) as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
