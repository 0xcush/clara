"""Rule-1 gate for the bella/ upload bundle.

Everything under bella/ goes to a testbed that platform staff can read and that auto-pushes to
the testbed's remote store. `check` fails on anything that is not plain source/config text, is large, looks
like a secret, weights or data, or is a symlink. `list` prints what would be uploaded. `bundle`
cuts from git: the files tracked under the root at HEAD, read from the commit, checked as a set,
written to a byte-reproducible tarball whose BUNDLE.json records the commit; a tree with any
untracked, modified or staged path is refused, with no override. `check --staged DIR` checks a staged run instead: every file is an age file with the two
X25519 stanzas bella writes (the operator host + job recipient) or is on pack-policy.toml; with --identity (the operator host
only) each age file must also decrypt with the operator identity, since X25519 stanzas do not name
their recipient.

The secret scan is gate.py's, the one scan bella has: patterns matched line by line, again line by line
with controls and non-ASCII dropped, and on the printable-ASCII projection (backslash-newline and
every character outside 0x21-0x7E removed). It
refuses any age identity, private key block, `HF_TOKEN=` with a value and file named like an age
identity (only the exact path keys/recipient.txt is exempt), and a keys/recipient.txt that is
missing, the placeholder or not an age recipient. It has no allowlist: tests that need such strings build them at test time in a tmp
dir. It does not catch a secret spelled with escapes (\\xNN, \\uNNNN), base64 or any other encoding,
or assembled at runtime: no pattern scan can (THREAT_MODEL.md).

Every cut also carries evalpack/: the eval job's code (eval_job.py), copied at cut time from the same commit out of
EVALPACK_SOURCES (less EVALPACK_EXCLUDE), the agent harness and the packages it imports unchanged. Each file sits at evalpack/<repo path>;
BUNDLE.json records the commit, every source path with its sha256 and their digest (`evalpack`), and gate.py's
bundle check holds evalpack/ to that record on every run. The pack is generated, never tracked under bella/ (a
tracked evalpack/ is refused), and a commit that holds some sources but not all is refused; one with none (a test
tree) cuts without a pack. The sources' tree must be clean, as bella/'s.

    python bella/manifest.py check [--root DIR]
    python bella/manifest.py check --staged DIR [--identity PATH]
    python bella/manifest.py list [--root DIR] [--json]
    python bella/manifest.py bundle OUT.tar.gz [--root DIR]
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate  # noqa: E402
import preflight  # noqa: E402
from gate import SECRET_PATTERNS, SPLIT_SCAN, joined, key_name_problem, recipient_problem  # noqa: E402,F401

JOB_RECIPIENT_GLOB = "keys/jobs/*.recipient"
ALLOWED_SUFFIXES = {".py", ".sh", ".txt", ".md", ".json", ".toml", ".cfg", ".lock"}
ALLOWED_NAMES = {".gitignore"}
# Exact bundle paths allowed despite their suffix; their content is still scanned as text.
ALLOWED_PATHS = {"bella-launcher.ipynb", "bella-launcher-gemma-4-12b.ipynb", "bella-launcher-gemma-4-e4b-gov.ipynb",
                 "bella-launcher-gemma-4-12b-gov.ipynb", "bella-launcher-gemma-4-e4b-gov-eval.ipynb",
                 "bella-launcher-gemma-4-e4b-grpo-eval.ipynb",
                 "bella-launcher-gemma-4-12b-gov-eval.ipynb", "bella-launcher-gemma-4-e4b-fidelity.ipynb",
                 "bella-launcher-gemma-4-12b-fidelity.ipynb", "bella-launcher-qwen3-5-9b-gov.ipynb",
                 "bella-launcher-qwen3-5-9b-gov-eval.ipynb", "bella-launcher-gemma-4-e4b-grpo.ipynb",
                 "bella-launcher-qwen35-27b-teacher.ipynb", "bella-launcher-qwen35-sweep.ipynb",
                 "bella-launcher-qwen3-5-9b-gov-lr2.ipynb", "bella-launcher-qwen3-5-9b-gov-lr2-eval.ipynb",
                 "bella-launcher-qwen3-5-9b-gov-lr2v-eval.ipynb",
                 "bella-launcher-gemma-4-e4b-gov-lr2.ipynb", "bella-launcher-gemma-4-e4b-gov-lr2-eval.ipynb",
                 "bella-launcher-qwen3-5-4b-gov-lr2.ipynb", "bella-launcher-qwen3-5-4b-gov-lr2-eval.ipynb",
                 "bella-launcher-gemma-4-e4b-gov-v2.ipynb", "bella-launcher-gemma-4-e4b-gov-v2-eval.ipynb",
                 "bella-launcher-qwen3-5-9b-gov-v3.ipynb", "bella-launcher-qwen3-5-9b-gov-v3-eval.ipynb",
                 "bella-launcher-qwen3-5-9b-gov-v4.ipynb", "bella-launcher-qwen3-5-9b-gov-v4-eval.ipynb",
                 "launch_panel.js"}
MAX_BYTES = 1_000_000
# Source files whose name trips SECRET_NAME_GLOBS but hold no key; their content is still scanned.
NAME_EXEMPT = {"tools/new_job_key.py", "keys/emit_job_key.py", "tests/test_keys.py"}
# Job identities wrapped to the operator recipient (tools/new_job_key.py); ciphertext, useless on the node.
WRAPPED_KEY_GLOB = "keys/job-*.key.age"
# Local build state, never part of the bundle; bella/.gitignore ignores the same set.
EXCLUDED_DIRS = {".venv", "__pycache__", ".pytest_cache"}

# The eval job's code, copied into evalpack/<path> at cut time: (repo dir, a basename glob matched at any depth, or
# the exact top-level names). The agent harness, training's tools, renderers and rewards, the core solver, the evals
# snapshot and the receipts modules it builds on (not receipts' signing, keys or CLI), and the data files those modules
# read by path: the snapshot's two source manifests (public WB and V-Dem URLs and sha256), the Gemma 4 template pins,
# the metric registry's labels, and the core's JSON Schemas (clara_train.tools reads budget_input.schema.json for the
# solve_budget tool; the testbed, Nov 2026, the job died without it).
EVALPACK = gate.EVALPACK
EVALPACK_SOURCES: tuple[tuple[str, str | tuple[str, ...]], ...] = (
    ("evals/agent", "*.py"),
    ("evals/clara_evals", "*.py"),
    ("training/clara_train", "*.py"),
    ("core/clara_core", "*.py"),
    ("core/schemas", "*.json"),
    ("receipts/clara_receipts", ("__init__.py", "jcs.py", "merkle.py", "snapshot.py", "text.py")),
    ("training/sources", ("manifest.json", "vdem_manifest.json", "gemma4_it.json", "qwen35.json",
                          "futuros_metrics.json")),
)
# Files a source glob takes that the pack leaves out: the bench's manifest-check CLI imports receipts' verifier, which
# is not packed; nothing the job runs imports it (tests/test_eval_job.py holds every packed import to the pack).
EVALPACK_EXCLUDE = frozenset({"evals/clara_evals/check.py"})
# grpo_job.py is a bella entry point (the walk above), not an evalpack source. The GRPO math and the agent loop
# it imports are already in EVALPACK_SOURCES.

SECRET_NAME_GLOBS = [
    ".env", ".env.*", "*.env", "*.pem", "*key*", "*secret*", "*credential*", "*.p12", "*.pfx",
    "id_rsa*", "id_ed25519*", "id_ecdsa*", ".netrc", ".pypirc", "*.kdbx",
]
DATA_NAME_GLOBS = [
    "*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt", "*.gguf", "*.onnx", "*.h5", "*.npy",
    "*.npz", "*.pkl", "*.pickle", "*.parquet", "*.arrow", "*.csv", "*.tsv", "*.jsonl", "*.zip",
    "*.tar", "*.gz", "*.zst", "*.xz", "*.7z",
]
# Magic bytes of weight, archive and columnar-data formats.
DATA_MAGIC = [
    (b"PK\x03\x04", "zip/npz/torch archive"),
    (b"\x1f\x8b", "gzip"),
    (b"\x80\x02", "pickle"), (b"\x80\x03", "pickle"), (b"\x80\x04", "pickle"), (b"\x80\x05", "pickle"),
    (b"\x93NUMPY", "numpy array"),
    (b"PAR1", "parquet"),
    (b"\x89HDF", "hdf5"),
    (b"GGUF", "gguf"),
    (b"ARROW1", "arrow"),
    (b"(\xb5/\xfd", "zstd"),
]
# Candidate tokens for the entropy check. '/' and '.' split, so URL paths and hex digests in
# lockfiles never form one candidate.
ENTROPY_TOKEN = re.compile(r"[A-Za-z0-9+_=\-]{24,}")
ENTROPY_BITS = 4.2


@dataclass(frozen=True)
class Entry:
    path: str  # relative to root, '/'-separated
    size: int
    sha256: str


def job_recipient_problem(path: Path) -> str | None:
    """Why a keys/jobs/<job>.recipient is not exactly one public age X25519 recipient line, or None."""
    from keys.blob import is_recipient

    try:
        text = path.read_text(encoding="ascii")
    except (UnicodeDecodeError, OSError):
        return "not ASCII text"
    lines = text.splitlines()
    if len(lines) != 1 or not text.endswith("\n") or not is_recipient(lines[0].strip()):
        return "not exactly one age recipient line"
    return None


def shannon_bits(s: str) -> float:
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def high_entropy_tokens(text: str) -> list[str]:
    hits = []
    for tok in ENTROPY_TOKEN.findall(text):
        # Random keys mix cases and digits; identifiers, CONSTANT_NAMES and hex digests do not.
        if not (re.search(r"[a-z]", tok) and re.search(r"[A-Z]", tok) and re.search(r"[0-9]", tok)):
            continue
        if shannon_bits(tok) >= ENTROPY_BITS:
            hits.append(tok)
    return hits


def walk(root: Path) -> tuple[list[Path], list[str]]:
    """Files to ship, plus symlink violations (symlinks are never followed)."""
    files, problems = [], []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        d = Path(dirpath)
        keep = []
        for name in sorted(dirnames):
            p = d / name
            if p.is_symlink():
                problems.append(f"{p.relative_to(root).as_posix()}: symlink")
            elif name not in EXCLUDED_DIRS:
                keep.append(name)
        dirnames[:] = keep
        for name in sorted(filenames):
            files.append(d / name)
    return sorted(files), problems


def _matches(name: str, globs: list[str]) -> str | None:
    low = name.lower()
    return next((g for g in globs if fnmatch.fnmatchcase(low, g)), None)


def check_file(path: Path, rel: str) -> list[str]:
    problems = []
    if path.is_symlink():
        return [f"{rel}: symlink"]
    if not path.is_file():
        return [f"{rel}: not a regular file"]
    name = path.name
    if fnmatch.fnmatchcase(rel, WRAPPED_KEY_GLOB):
        return [] if preflight.is_age(path) else [f"{rel}: wrapped job key without an age header"]
    if why := key_name_problem(rel):
        problems.append(f"{rel}: {why}")
    elif rel not in NAME_EXEMPT and (g := _matches(name, SECRET_NAME_GLOBS)):
        problems.append(f"{rel}: secret-like name ({g})")
    if g := _matches(name, DATA_NAME_GLOBS):
        problems.append(f"{rel}: weights/data file name ({g})")
    if path.suffix == ".recipient":
        # A job's public recipient (make_blob.py new-job): only directly under keys/jobs/, and only exactly one age
        # X25519 recipient line, so the suffix can never carry an identity or anything else.
        if not fnmatch.fnmatchcase(rel, JOB_RECIPIENT_GLOB) or "/" in rel[len("keys/jobs/"):]:
            problems.append(f"{rel}: a .recipient file belongs directly under keys/jobs/")
        elif why := job_recipient_problem(path):
            problems.append(f"{rel}: {why}")
    elif name not in ALLOWED_NAMES and rel not in ALLOWED_PATHS and path.suffix.lower() not in ALLOWED_SUFFIXES:
        problems.append(f"{rel}: extension {path.suffix or '(none)'} not on allowlist")
    size = path.stat().st_size
    if size > MAX_BYTES:
        problems.append(f"{rel}: {size} bytes > {MAX_BYTES}")
        return problems
    raw = path.read_bytes()
    for magic, what in DATA_MAGIC:
        if raw.startswith(magic):
            problems.append(f"{rel}: binary content ({what})")
            return problems
    if b"\x00" in raw:
        problems.append(f"{rel}: binary content (NUL bytes)")
        return problems
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        problems.append(f"{rel}: not UTF-8 text")
        return problems
    for lineno, what in gate.secret_findings(text):
        problems.append(f"{rel}:{lineno}: {what}" if lineno else
                        f"{rel}: {what} (split by whitespace or characters outside printable ASCII)")
    for lineno, line in enumerate(gate.raw_lines(text), 1):
        for tok in high_entropy_tokens(line):
            problems.append(f"{rel}:{lineno}: high-entropy string ({tok[:6]}..., {len(tok)} chars)")
    return problems


def check(root: Path) -> list[str]:
    files, problems = walk(root)
    for f in files:
        problems.extend(check_file(f, f.relative_to(root).as_posix()))
    if why := recipient_problem(root):
        problems.append(why)
    return problems


def check_staged(root: Path, identity_path: Path | None = None) -> list[str]:
    """Every staged file is bella ciphertext or an [[out]] entry of pack-policy.toml, by exact path.
    No size limit: a staged run never goes to remote store (preflight.py applies the 100 MB rule there)."""
    from crypto import age_check

    identity = None
    if identity_path is not None:
        import pack

        identity = pack.read_identity(identity_path)
    if not root.is_dir():
        return [f"{preflight.show(root)}: staged dir does not exist"]
    pol = preflight.load_policy()
    files, links = preflight.list_tree(root)
    problems = [f"{preflight.show(p.relative_to(root))}: symlink" for p in links]
    for f in files:
        rel = f.relative_to(root).as_posix()
        name = preflight.show(rel)
        if preflight.is_temp(f):
            problems.append(f"{name}: stale partial write")
            continue
        try:
            stanzas, malformed = age_check(f)
        except OSError as e:
            problems.append(f"{name}: unreadable ({e.strerror})")
            continue
        if malformed:
            problems.append(f"{name}: malformed age file ({malformed})")
            continue
        if stanzas is None:
            if preflight.out_rule(rel, f, pol) is None:
                problems.append(f"{name}: cleartext, not on pack-policy.toml")
            elif found := gate.secret_findings(f.read_bytes().decode("utf-8", "replace"), gate.KEY_MATERIAL):
                problems.append(f"{name}: key material in allowed cleartext ({found[0][1]})")
            continue
        if stanzas != ["X25519", "X25519"]:
            problems.append(f"{name}: age stanzas {stanzas}, expected the operator host and job X25519 recipients")
        if identity is not None:
            import pyrage
            from pack import HashSink

            try:
                with open(f, "rb") as fh:
                    pyrage.decrypt_io(fh, HashSink(), [identity])
            except (pyrage.DecryptError, OSError):
                problems.append(f"{name}: not addressed to the operator recipient")
    return problems


def entries(root: Path) -> list[Entry]:
    """Every bundle file but BUNDLE.json, which never lists itself."""
    files, _ = walk(root)
    out = []
    for f in files:
        if f == root / "BUNDLE.json":
            continue
        raw = f.read_bytes()
        out.append(Entry(f.relative_to(root).as_posix(), len(raw), hashlib.sha256(raw).hexdigest()))
    return out


def bundle_digest(es: list[Entry]) -> str:
    """sha256 over the sorted 'sha256  path' lines: identifies the bundle content without git."""
    body = "".join(f"{e.sha256}  {e.path}\n" for e in es)
    return hashlib.sha256(body.encode()).hexdigest()


def git_commit(root: Path) -> dict:
    def git(*args: str) -> str | None:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    sha = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", ".")
    return {"commit": sha, "dirty": bool(dirty) if dirty is not None else None}


def bundle_info(root: Path, es: list[Entry]) -> dict:
    return {**git_commit(root), "bundle_sha256": bundle_digest(es), "files": [e.__dict__ for e in es]}


def _refuse(why: str, paths: list[str] = ()) -> SystemExit:
    return SystemExit("manifest: refusing to bundle, " + why + "".join(f"\n  {p}" for p in paths))


def _git(cwd: Path, *args: str) -> bytes:
    # The commit's own objects only: no refs/replace substitution, and no GIT_* variable (GIT_DIR,
    # GIT_INDEX_FILE, GIT_OBJECT_DIRECTORY, ...) pointing git at another index or object store.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    r = subprocess.run(["git", "--no-replace-objects", "-C", str(cwd), *args], capture_output=True, env=env)
    if r.returncode:
        raise _refuse(f"git {args[0]} failed: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout


def git_files(root: Path) -> tuple[str, int, list[tuple[str, bytes, bool]]]:
    """(commit, commit time, [(path under root, content, executable)]) for every file git tracks
    under root at HEAD, content read from the commit. Refuses a root with any untracked, modified or
    staged path (no override: a cut never mixes HEAD with local changes), a symlink (walk refuses
    them in the tree too) and a gitlink."""
    root = root.resolve()
    top = Path(_git(root, "rev-parse", "--show-toplevel").decode().strip()).resolve()
    prefix = root.relative_to(top).as_posix()
    spec = "." if prefix == "." else f"{prefix}/"
    status = _git(top, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--", spec)
    if dirty := [rec.decode(errors="replace") for rec in status.split(b"\0") if rec]:
        raise _refuse("the tree has uncommitted changes; commit or remove them, then cut:", dirty)
    commit = _git(top, "rev-parse", "HEAD").decode().strip()
    when = int(_git(top, "show", "-s", "--format=%ct", commit).decode().strip())
    out, bad = [], []
    for rec in _git(top, "ls-tree", "-r", "-z", "--full-tree", commit, "--", spec).split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, kind, sha = meta.decode().split()
        rel = path.decode()
        rel = rel if prefix == "." else rel[len(prefix) + 1:]
        if kind == "commit":
            bad.append(f"{rel}: submodule (gitlink)")
        elif mode == "120000":
            bad.append(f"{rel}: symlink")
        elif any(part in EXCLUDED_DIRS for part in rel.split("/")[:-1]):
            bad.append(f"{rel}: tracked under an excluded dir")
        elif rel.split("/")[0] == EVALPACK:
            bad.append(f"{rel}: {EVALPACK}/ is generated at cut time, never tracked")
        else:
            out.append((rel, _git(top, "cat-file", "blob", sha), mode == "100755"))
    if bad:
        raise _refuse("the commit holds entries a bundle cannot carry:", bad)
    return commit, when, out


def _evalpack_match(rel: str, pattern: str | tuple[str, ...]) -> bool:
    if isinstance(pattern, tuple):
        return rel in pattern
    return fnmatch.fnmatchcase(rel.rsplit("/", 1)[-1], pattern)


def evalpack_takes(d: str, rel: str, pattern: str | tuple[str, ...]) -> bool:
    """Whether `d/rel` goes into the pack: its source entry's pattern takes it and EVALPACK_EXCLUDE does not drop it."""
    return _evalpack_match(rel, pattern) and f"{d}/{rel}" not in EVALPACK_EXCLUDE


def evalpack_files(root: Path, commit: str) -> list[tuple[str, bytes, bool]]:
    """[(repo path, content, executable)] of EVALPACK_SOURCES at `commit` in root's repo, content read from the
    commit. [] when the commit holds none of the source dirs (a test tree); a commit with some but not all, a source
    with uncommitted changes, a symlink or a gitlink refuses."""
    top = Path(_git(Path(root).resolve(), "rev-parse", "--show-toplevel").decode().strip()).resolve()
    dirs = [d for d, _ in EVALPACK_SOURCES]
    status = _git(top, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--", *dirs)
    out, bad, present = [], [], set()
    for d, pattern in EVALPACK_SOURCES:
        for rec in _git(top, "ls-tree", "-r", "-z", "--full-tree", commit, "--", f"{d}/").split(b"\0"):
            if not rec:
                continue
            meta, path = rec.split(b"\t", 1)
            mode, kind, sha = meta.decode().split()
            full = path.decode()
            rel = full[len(d) + 1:]
            if any(part in EXCLUDED_DIRS for part in rel.split("/")[:-1]) or not evalpack_takes(d, rel, pattern):
                continue
            present.add(d)
            if kind == "commit":
                bad.append(f"{full}: submodule (gitlink)")
            elif mode == "120000":
                bad.append(f"{full}: symlink")
            else:
                out.append((full, _git(top, "cat-file", "blob", sha), mode == "100755"))
    if not present:
        return []
    if missing := [d for d in dirs if d not in present]:
        raise _refuse(f"the commit holds some {EVALPACK} sources but not these:", missing)
    if bad:
        raise _refuse(f"the {EVALPACK} sources hold entries a bundle cannot carry:", bad)
    if dirty := [rec.decode(errors="replace") for rec in status.split(b"\0") if rec]:
        raise _refuse(f"the {EVALPACK} sources have uncommitted changes; commit or remove them, then cut:", dirty)
    return sorted(out)


def evalpack_info(commit: str, files: list[tuple[str, bytes, bool]]) -> dict:
    """BUNDLE.json's `evalpack` record: what gate.evalpack_problems holds evalpack/ to."""
    recs = [{"path": p, "sha256": hashlib.sha256(data).hexdigest()} for p, data, _ in files]
    return {"commit": commit, "dir": EVALPACK, "sources": [[d, list(p) if isinstance(p, tuple) else p]
                                                         for d, p in EVALPACK_SOURCES],
            "exclude": sorted(EVALPACK_EXCLUDE),
            "files": recs, "sha256": gate.evalpack_digest(recs)}


def write_bundle(root: Path, out: Path) -> dict:
    """The tarball of exactly the files git tracks under root at HEAD, as committed, plus evalpack/ from the same
    commit (evalpack_files), after check()
    on that same file set. Reproducible: two cuts of one commit are byte-identical (entries in byte
    order, mtime the commit time, uid/gid 0, no owner names, modes 0644/0755, GNU format with no pax
    records, gzip with mtime 0 and no file name). Cleartext by design: code may be (hard rule 1)."""
    import tempfile

    commit, when, files = git_files(root)
    pack = evalpack_files(root, commit)
    files = files + [(f"{EVALPACK}/{p}", data, xbit) for p, data, xbit in pack]
    with tempfile.TemporaryDirectory(prefix="bella-cut-") as tmp:
        cut = Path(tmp) / "bella"
        for rel, data, xbit in files:
            p = cut / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            p.chmod(0o755 if xbit else 0o644)
        if not files:
            cut.mkdir()
        problems = check(cut)
        if problems:
            raise _refuse("check failed on the committed files:", problems)
        es = entries(cut)
    info = {"commit": commit, "dirty": False, "bundle_sha256": bundle_digest(es), "files": [e.__dict__ for e in es]}
    if pack:
        info["evalpack"] = evalpack_info(commit, pack)
    payload = [(rel, data, xbit) for rel, data, xbit in files if rel != "BUNDLE.json"]
    payload.append(("BUNDLE.json", (json.dumps(info, indent=1) + "\n").encode(), False))
    write_tar(payload, when, out)
    return info


def write_shipped(root: Path, out: Path) -> dict:
    """Re-pack an unpacked cut (the bundle on the node: no git checkout of its own) from the tree as shipped: exactly
    the files its BUNDLE.json lists, each matching its sha256 there (an extra, missing or changed file refuses),
    check() on them, BUNDLE.json byte for byte, and write_bundle's tar rules (entry mtime 0: the cut's commit time is
    not in BUNDLE.json). No git. The contract fixtures cut this way on the node; the operator host cuts with write_bundle."""
    root = Path(root)
    raw = (root / "BUNDLE.json").read_bytes()
    if problems := gate.bundle_problems(root):
        raise _refuse("the tree is not what its BUNDLE.json lists:", problems)
    if problems := check(root):
        raise _refuse("check failed on the shipped files:", problems)
    info = json.loads(raw)
    payload = [(f["path"], (root / f["path"]).read_bytes(), os.access(root / f["path"], os.X_OK))
               for f in info["files"]]
    payload.append(("BUNDLE.json", raw, False))
    write_tar(payload, 0, out)
    return info


def write_tar(payload: list[tuple[str, bytes, bool]], when: int, out: Path) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for rel, data, xbit in sorted(payload, key=lambda t: t[0].encode()):
            ti = tarfile.TarInfo(f"bella/{rel}")
            ti.size, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = len(data), when, 0, 0, "", ""
            ti.mode = 0o755 if xbit else 0o644
            tar.addfile(ti, io.BytesIO(data))
    with open(out, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
        gz.write(buf.getvalue())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "list", "bundle"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
        if name == "list":
            p.add_argument("--json", action="store_true")
        if name == "check":
            p.add_argument("--staged", type=Path, default=None, help="check a staged run dir instead")
            p.add_argument("--identity", type=Path, default=None, help="operator identity (the operator host side only)")
        if name == "bundle":
            p.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    root = args.root

    if args.cmd == "check" and args.staged is not None:
        problems = check_staged(args.staged, args.identity)
        for p in problems:
            print(f"FAIL {p}")
        print(f"manifest: staged {args.staged}, {len(problems)} problems")
        return 1 if problems else 0
    if args.cmd == "check":
        problems = check(root)
        for p in problems:
            print(f"FAIL {p}")
        n = len(entries(root))
        print(f"manifest: {n} files under {root}, {len(problems)} problems")
        return 1 if problems else 0
    if args.cmd == "list":
        es = entries(root)
        if args.json:
            print(json.dumps({"bundle_sha256": bundle_digest(es), "files": [e.__dict__ for e in es]}, indent=1))
        else:
            for e in es:
                print(f"{e.path}\t{e.size}\t{e.sha256}")
            print(f"# {len(es)} files, {sum(e.size for e in es)} bytes, bundle_sha256 {bundle_digest(es)}")
        return 0
    info = write_bundle(root, args.out)
    print(f"manifest: wrote {args.out} ({len(info['files'])} files + BUNDLE.json, "
          f"bundle_sha256 {info['bundle_sha256']}, commit {info['commit']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
