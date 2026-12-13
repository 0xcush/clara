"""Seal a run's outputs on the node; decrypt and verify them on the operator host.

    python bella/pack.py seal [--out DIR]                                          # node, default $CLARA_OUT
    python bella/pack.py unpack RUN_DIR --identity PATH --dest DIR [--bundle DIR]  # the operator host only

seal streams every .age file under the run dir through the job identity (nothing reaches disk)
and always writes index.json.age: path, size and sha256 of each ciphertext and of its plaintext;
age files the job cannot open (not written by this job) as `foreign`, with their ciphertext hash;
interrupted writes (`.<name>.age.tmp-<pid>`) as `stale`; every cleartext file with its sha256 and
the pack-policy.toml rule that allows it, if any; and the sha256 of the bundle's BUNDLE.json
(gate.py hash).
run.sh seals on every exit it sees.

unpack decrypts the index with the operator identity, checks every listed file, decrypts the age files
and copies the cleartext ones into DEST, and fails on: a missing or altered file, a file outside
the index (an age file written after the last seal, e.g. by a SIGKILLed run; --allow-unindexed
decrypts those too), a foreign or stale file, cleartext the policy does not allow, an index path
that would land outside DEST (absolute, '..', or through a symlinked directory), a source path that
resolves outside RUN_DIR, a BUNDLE.json hash that differs from the one the node sealed and the
contract gate logged, or a commands.log in which the gate failed or holds a pass line that does not
directly follow its own gate start. --bundle is the bella.tar.gz that was uploaded (or a directory holding its
BUNDLE.json); a dev checkout without one stands for itself, as in the dry runs.

age authenticates each file under its own file key, but anyone holding the public recipients can
write a valid age file: the index catches loss and corruption, not a forger with node access
(THREAT_MODEL.md).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tarfile
from pathlib import Path, PurePosixPath

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

import pyrage
from pyrage import x25519

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preflight  # noqa: E402
from crypto import decrypt_stream  # noqa: E402

INDEX = "index.json.age"
# commands.log lines run.sh writes around the contract gate: a start line, then exactly one result.
GATE_START = re.compile(r"contract suite started, code sha256 ([0-9a-f]{64})")
GATE_PASS = re.compile(r"contract suite passed, code sha256 ([0-9a-f]{64})")
GATE_FAIL = "contract suite failed"
LOG_LINE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ\t([^\t\n]*)", re.ASCII)


class HashSink:
    def __init__(self, fh=None) -> None:
        self.h, self.n, self.fh = hashlib.sha256(), 0, fh

    def write(self, b) -> int:
        self.h.update(b)
        self.n += len(b)
        if self.fh is not None:
            self.fh.write(b)
        return len(b)

    def flush(self) -> None:
        if self.fh is not None:
            self.fh.flush()


def run_files(root: Path) -> list[Path]:
    files, _ = preflight.list_tree(root)
    return [p for p in files if p.relative_to(root).as_posix() != INDEX]


def seal(root: Path, vault) -> dict:
    import gate

    pol = preflight.load_policy()
    index = {"code_sha256": gate.bundle_sha256(HERE), "encrypted": [], "foreign": [], "stale": [], "cleartext": []}
    for p in run_files(root):
        rel = p.relative_to(root).as_posix()
        entry = {"path": rel, "ct_bytes": p.stat().st_size, "ct_sha256": preflight.sha256_file(p)}
        if preflight.is_temp(p):
            index["stale"].append(entry)
        elif preflight.is_age(p):
            sink = HashSink()
            try:
                with open(p, "rb") as fh:
                    decrypt_stream(fh, sink, [vault.identity])
            except (pyrage.DecryptError, OSError):
                index["foreign"].append(entry)
                continue
            index["encrypted"].append({**entry, "pt_bytes": sink.n, "pt_sha256": sink.h.hexdigest()})
        else:
            rule = preflight.out_rule(rel, p, pol)
            index["cleartext"].append({"path": rel, "bytes": entry["ct_bytes"], "sha256": entry["ct_sha256"],
                                       "policy": rule.reason if rule else None})
    vault.write_text(root / INDEX, json.dumps(index, indent=1) + "\n")
    return index


def read_identity(path: Path) -> x25519.Identity:
    keys = [ln.strip() for ln in path.read_text().splitlines() if ln.strip().upper().startswith("AGE-SECRET-KEY-")]
    if len(keys) != 1:
        raise SystemExit(f"pack: {path} must hold exactly one age X25519 identity (refuse:pack-identity)")
    return x25519.Identity.from_str(keys[0])


def safe_rel(rel: str) -> str | None:
    """rel if it is a plain relative path, else None."""
    if not isinstance(rel, str) or not rel or "\\" in rel or "\0" in rel:
        return None
    pp = PurePosixPath(rel)
    if pp.is_absolute() or any(part in ("", ".", "..") for part in rel.split("/")):
        return None
    return rel


def safe_target(dest: Path, rel: str) -> Path | None:
    """DEST/rel, refusing anything that resolves outside DEST or passes through a symlink."""
    if safe_rel(rel) is None:
        return None
    root = dest.resolve()
    cur = root
    for part in rel.split("/")[:-1]:
        cur = cur / part
        if cur.is_symlink() or (cur.exists() and not cur.is_dir()):
            return None
    out = root / rel
    if out.is_symlink() or root not in out.resolve().parents:
        return None
    return out


def open_new(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600), "wb")


def bundle_identity(bundle: Path) -> str:
    """gate.bundle_sha256 of an uploaded tarball or a bundle directory."""
    import gate

    if bundle.is_file():
        with tarfile.open(bundle) as tar:
            fh = tar.extractfile(f"bella/{gate.BUNDLE_JSON}")
            if fh is None:
                raise SystemExit(f"pack: {bundle} holds no bella/{gate.BUNDLE_JSON} (refuse:pack-bundle)")
            return hashlib.sha256(fh.read()).hexdigest()
    return gate.bundle_sha256(bundle)


def gate_log(run_dir: Path, identity) -> tuple[list[str], list[str]]:
    """(code sha256 of every gate pass, problems) from commands.log.age. Every line is exactly
    'timestamp TAB message' with no other tab. A run is clean only if no line anywhere mentions a
    failed gate and every pass line directly follows the start line run.sh wrote for the same hash:
    a pass appended after a failure, or one with no gate start of its own, is refused."""
    log = run_dir / "commands.log.age"
    if not log.exists():
        return [], []
    buf = io.BytesIO()
    with open(log, "rb") as fh:
        decrypt_stream(fh, buf, [identity])
    hashes, problems, prev = [], [], ""
    lines = buf.getvalue().decode(errors="replace").split("\n")
    if lines[-1] == "":
        lines.pop()  # the newline that ends the last line
    for n, line in enumerate(lines, 1):
        m = LOG_LINE.fullmatch(line)
        if m is None:
            problems.append(f"commands.log line {n}: not 'timestamp TAB message' with one tab")
        if GATE_FAIL in line:
            problems.append(f"commands.log line {n}: the contract gate failed in this run")
        msg = m.group(1) if m else ""
        if "contract suite passed" in line:
            p, start = GATE_PASS.fullmatch(msg), GATE_START.fullmatch(prev)
            if p is None or start is None or start.group(1) != p.group(1):
                problems.append(f"commands.log line {n}: gate pass without its own gate start just before it")
            else:
                hashes.append(p.group(1))
        prev = msg
    return hashes, problems


def unpack(run_dir: Path, identity: x25519.Identity, dest: Path, allow_unindexed: bool = False,
           bundle: Path | None = HERE) -> list[str]:
    problems = []
    pol = preflight.load_policy()
    run_root = run_dir.resolve()

    def inside(p: Path) -> bool:
        # A symlinked directory in the run dir would otherwise lead the decrypt anywhere.
        return run_root in Path(os.path.realpath(p)).parents

    idx_path = run_dir / INDEX
    if not idx_path.exists():
        return [f"{idx_path}: no index; seal the run on the node first"]
    if not inside(idx_path) or idx_path.is_symlink():
        return [f"{INDEX}: resolves outside {run_dir}, refused"]
    _, links = preflight.list_tree(run_dir)
    problems += [f"{preflight.show(p.relative_to(run_dir))}: symlink in the run dir, refused" for p in links]
    buf = io.BytesIO()
    try:
        with open(idx_path, "rb") as fh:
            decrypt_stream(fh, buf, [identity])
        index = json.loads(buf.getvalue())
    except (pyrage.DecryptError, OSError, ValueError) as err:
        return [f"{INDEX}: does not decrypt with this identity ({err})"]
    dest.mkdir(parents=True, exist_ok=True)

    logged_hashes, log_problems = gate_log(run_dir, identity)
    problems += log_problems
    if bundle is not None:
        local = bundle_identity(bundle)
        node = index.get("code_sha256")
        if node != local:
            problems.append(f"bundle code sha256 {node} sealed on the node, {local} in {bundle}")
        for logged in logged_hashes:
            if logged != local:
                problems.append(f"contract gate passed for code sha256 {logged}, {local} in {bundle}")

    listed = {}
    for kind in ("encrypted", "foreign", "stale", "cleartext"):
        for e in index.get(kind, []):
            if safe_rel(e.get("path")) is None:
                problems.append(f"index path {e.get('path')!r}: absolute or '..', refused")
                continue
            listed[e["path"]] = (kind, e)
    for p in run_files(run_dir):
        rel = p.relative_to(run_dir).as_posix()
        if rel in listed:
            continue
        age = preflight.is_age(p) and not preflight.is_temp(p)
        if age and allow_unindexed:
            listed[rel] = ("encrypted", {"path": rel})
        else:
            problems.append(f"{preflight.show(rel)}: {'' if age else 'cleartext, '}not in the index")

    for rel, (kind, e) in sorted(listed.items()):
        src = run_dir / rel
        if not inside(src):
            problems.append(f"{rel}: resolves outside {run_dir}, refused")
            continue
        if kind in ("foreign", "stale"):
            problems.append(f"{rel}: {kind} file ({'not written by this job' if kind == 'foreign' else 'interrupted write'})")
            continue
        if not src.is_file() or src.is_symlink():
            problems.append(f"{rel}: in the index, missing")
            continue
        want = e.get("ct_sha256") or e.get("sha256")
        if want and preflight.sha256_file(src) != want:
            problems.append(f"{rel}: {'ciphertext' if kind == 'encrypted' else 'file'} differs from the index")
            continue
        if kind == "cleartext":
            if preflight.out_rule(rel, src, pol) is None:
                problems.append(f"{rel}: cleartext, not on pack-policy.toml")
                continue
            out = safe_target(dest, rel)
            if out is None:
                problems.append(f"{rel}: would land outside {dest}, refused")
                continue
            with open(src, "rb") as fh, open_new(out) as ofh:
                ofh.write(fh.read())
            continue
        out = safe_target(dest, rel[: -len(".age")] if rel.endswith(".age") else rel)
        if out is None:
            problems.append(f"{rel}: would land outside {dest}, refused")
            continue
        try:
            with open(src, "rb") as fh, open_new(out) as ofh:
                sink = HashSink(ofh)
                decrypt_stream(fh, sink, [identity])
        except (pyrage.DecryptError, OSError) as err:
            problems.append(f"{rel}: does not decrypt with the operator identity ({err})")
            out.unlink(missing_ok=True)
            continue
        if "pt_sha256" in e and sink.h.hexdigest() != e["pt_sha256"]:
            problems.append(f"{rel}: plaintext differs from the index")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seal")
    s.add_argument("--out", type=Path, default=None)
    u = sub.add_parser("unpack")
    u.add_argument("run_dir", type=Path)
    u.add_argument("--identity", type=Path, required=True)
    u.add_argument("--dest", type=Path, required=True)
    u.add_argument("--bundle", type=Path, default=HERE, help="the bella.tar.gz the run used, or its directory")
    u.add_argument("--allow-unindexed", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "seal":
        from crypto import CryptoError, Vault

        out = args.out or Path(os.environ.get("CLARA_OUT", ""))
        if not out.is_dir():
            print(f"pack: no run dir {out} (refuse:pack-seal)", file=sys.stderr)
            return 2
        try:
            index = seal(out, Vault(out))
        except CryptoError as e:
            print(f"pack: {e} (refuse:pack-seal)", file=sys.stderr)
            return 2
        print(f"pack: sealed {len(index['encrypted'])} encrypted, {len(index['foreign'])} foreign, "
              f"{len(index['stale'])} stale, {len(index['cleartext'])} cleartext files")
        return 0
    problems = unpack(args.run_dir, read_identity(args.identity), args.dest, args.allow_unindexed, args.bundle)
    for p in problems:
        print(f"pack: FAIL {preflight.show(p)}", file=sys.stderr)
    print(f"pack: unpacked into {args.dest}, {len(problems)} problems")
    if problems:
        print("pack: unpack found problems (refuse:pack-unpack)", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
