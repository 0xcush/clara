"""The contract gate run.sh passes before every real run (RUN_CONTRACT.md).

    python -I -S -B bella/gate.py verify-bundle     # the bundle is what BUNDLE.json lists, keyless
    python -I -S -B bella/gate.py hash              # sha256 of BUNDLE.json, as logged and unpacked
    python -I -S -B bella/gate.py verify-site DIR   # the session venv is the one session_setup.sh built
    python -I -S -B bella/gate.py seal-venv --image-python PY VENV SITE...  # session_setup.sh only
    python -I -B bella/gate.py run                  # the contract suite, isolated, then the JUnit check
    python -I -B bella/gate.py issue-token          # one stage's admission ticket (run.sh only)

`verify-bundle` runs first, before any other bundle code: every file under the bundle must be
listed in BUNDLE.json with its sha256, and every listed file must be there, so no planted test
module, conftest or .pyc is ever imported (`__pycache__` dirs are removed first: bella never writes
bytecode, -B everywhere). It then refuses key material anywhere in the tree (exit 3: an age
identity, a private key block, `HF_TOKEN=` with a value, a file named like an age identity) and a
`keys/recipient.txt` that is the placeholder or not an age recipient (exit 8).

The secret scan lives here, standard library only, and is the one scan bella has: manifest.py
check runs all of it on the bundle before it is cut, verify-bundle the key-material part on the
node, preflight.py the patterns on the launcher notebook. It matches patterns line by line on the
raw text (lines split on LF only), again per logical line (shell backslash-newline joined) with
controls and non-ASCII dropped (ASCII whitespace kept), and on
its printable-ASCII projection (backslash-newline and every character outside 0x21-0x7E removed); an escaped, encoded or runtime-assembled secret is not caught (THREAT_MODEL.md). BUNDLE.json is not in its own listing; its sha256 is the code identity
run.sh logs, the stage tokens carry and pack.py seals, and the operator host compares it with the BUNDLE.json
of the tarball it uploaded. Code running as the same uid on the node can rewrite the bundle and
BUNDLE.json together; that is caught only at unpack on the operator host (THREAT_MODEL.md).

`run` first holds the bundle to BUNDLE.json as verify-bundle does (exit 3, or 8 for keys/recipient.txt, tagged), so
the suite's fixtures take that tree as shipped and never re-cut it from git (on the node the bundle is unpacked on
local disk, BELLA_VENV_ROOT/clara-<uid>/bella, outside the home repo). It then executes `python -I -m pytest -m contract` with this interpreter (the session venv's, by
absolute path in run.sh) and an explicit environment: nothing is inherited but a fixed PATH, HOME,
TMPDIR (with the basetemp, in the job's tmpfs dir and wiped when the suite ends), CUDA_VERSION and env.sh's thread
counts (OMP/MKL/OPENBLAS_NUM_THREADS, digits only), plus BELLA_TEST_TIME_SCALE, which a fixed CPU torch calibration
run just before sets (TIME_SCALE_ENV, calibrate); plugin autoload is off, no ini file is read, conftest files above
tests/ are ignored, xfail is strict and the JUnit report goes to the job's tmpfs dir. Exit 0 needs pytest
exit 0 and a report with tests > 0, no xfail, error or failure, no skip but a node skip, and every non-slow test
RUN_CONTRACT.md names among the passed ones; anything else exits 3, except a run whose only failures are 1 to
RERUN_MAX hang guards (HANG_GUARDS): those tests rerun once, alone, at TIME_SCALE_MAX, and the gate passes only when
every one of them passes there with a clean report (RUN_CONTRACT.md, "Time scale"). A node skip is a test that cannot run on the
node skipping, in a cut only, with one of NODE_SKIPS' reasons word for word (a testbed run: no bwrap there); the
pass line counts them by reason, and a test RUN_CONTRACT.md names is never one.

Stage scripts (bench, lora, report) refuse a real run unless run.sh handed them a token it wrote
into the job's tmpfs dir after this gate passed; the stage checks and deletes it. The token stops
a stage started by hand; it is no barrier to code running as our uid (THREAT_MODEL.md).
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
CODE_SUFFIXES = {".py", ".toml", ".sh"}
EXCLUDED_DIRS = {".venv", "__pycache__", ".pytest_cache"}
REF_RE = re.compile(r"`(tests/\w+\.py)::(\w+)`")
PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# The skips the gate admits, each by its exact reason (tests/bella_testlib.node_skip raises them, in a cut only; a
# development checkout fails instead). Any other skip fails the suite.
NODE_SKIP = "node-skip: "
NODE_SKIPS = {
    "bwrap": NODE_SKIP + "bwrap absent: no unprivileged user and pid namespace to run the test under",
    "unshipped": NODE_SKIP + "reads a file outside the bundle, which the cut does not ship",
    "image-owner": NODE_SKIP + "the base interpreter is not this user's on a writable mount, which the test needs",
}
GATE_EXIT = 3
BUNDLE_JSON = "BUNDLE.json"
RECIPIENT = "keys/recipient.txt"
KEY_EXIT = 8

# --- secret scan ------------------------------------------------------------------------------
# No leading word boundary on the token prefixes: a word character in front ('xhf_...', a cell id,
# a job= field) would otherwise hide the token. The age prefix is refused in any case followed by
# any letter or digit, Bech32 body or not: a truncated or mangled identity is still key material.
# Only the bare prefix, or the prefix and '1' followed by a non-alphanumeric (a regex such as
# redact.py's, prose), passes. The other token formats are case-sensitive (their issuers reject a
# recased token). HF_TOKEN counts as set when it is assigned (`=` or `+=`) a quoted non-empty
# literal, an ANSI-C or locale string ($'...', $"..."), a backslash-newline continuation or, right
# after the equals sign, eight or more unquoted characters; a $VAR reference, an empty value and a
# keyword argument bound to a short name do not.
SECRET_PATTERNS = [
    ("private key header", re.compile(r"-----BEGIN[A-Z0-9 ]*PRIVATE ?KEY(?: ?BLOCK)?-----")),
    ("age identity", re.compile(r"AGE-SECRET-KEY-(?:1[A-Za-z0-9]|[A-Za-z02-9])", re.I)),
    ("HF_TOKEN with a value", re.compile(
        r"HF_TOKEN[ \t]*\+?=(?:[ \t]*(?:\$[\"']|\"[^\"$\s]|'[^'$\s])|\\(?:\r?\n|$)|[^\s\"'$\\]{8})")),
    ("OpenAI-style sk- token", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}")),
    ("Hugging Face hf_ token", re.compile(r"hf_[A-Za-z0-9]{30,}")),
    ("GitHub token", re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("GitLab token", re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}")),
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}")),
    ("JSON web token", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.")),
    # The CEDIA remote and other git remotes stay out of the bundle.
    ("GitLab URL", re.compile(r"https?://[^\s\"'<>]*gitlab", re.I)),
    ("git remote", re.compile(r"\bgit@[A-Za-z0-9.\-]+:|ssh:/{2}\S+")),
]
# What verify-bundle refuses on the node: private key material, not every token format.
KEY_MATERIAL = {"private key header", "age identity", "HF_TOKEN with a value"}
# Tokens, key headers and HF_TOKEN assignments hold no character that matters outside printable
# ASCII, so these are also matched on the joined text (joined()). Not the URL and remote patterns,
# which would join unrelated words.
SPLIT_SCAN = {"private key header", "age identity", "HF_TOKEN with a value", "OpenAI-style sk- token",
              "Hugging Face hf_ token", "GitHub token", "GitLab token", "AWS access key id", "Slack token",
              "JSON web token"}
# On the joined text the age pattern wants a key-shaped run (the prefix, '1' and 20 Bech32
# characters), and an unquoted HF_TOKEN value eight token characters: prose and keyword arguments
# would otherwise join into a match with the next word.
BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
JOINED_OVERRIDE = {
    "age identity": re.compile(rf"AGE-SECRET-KEY-1[{BECH32}]{{20,}}", re.I),
    "HF_TOKEN with a value": re.compile(r"HF_TOKEN\+?=(?:\$[\"']|\"[^\"$]|'[^'$]|[A-Za-z0-9_\-.]{8})"),
}
CONTINUATION = re.compile(r"\\\r?\n")
ASCII_LINE = frozenset(map(chr, range(0x20, 0x7F))) | {"\t", "\n", "\r"}


def joined(text: str) -> str:
    """The printable-ASCII projection of the text: backslash-newline removed, then every character
    outside 0x21-0x7E (whitespace, controls, format characters, combining marks, braille blanks,
    fillers, any other non-ASCII) dropped, so a token split by any of them reads whole."""
    text = CONTINUATION.sub("", text)
    return "".join(c for c in text if "\x21" <= c <= "\x7e")


def ascii_lines(text: str) -> str:
    """The text with every control and non-ASCII character dropped and ASCII whitespace kept, so a
    raw rule that needs a whitespace boundary (the HF_TOKEN value) applies as it does to clean text."""
    return "".join(c for c in text if c in ASCII_LINE)


def raw_lines(text: str) -> list[str]:
    """Lines as an editor and grep number them: split on LF only, one trailing CR dropped.
    str.splitlines would also break on U+2028, U+0085, VT, FF and others, shifting every later number."""
    return [line[:-1] if line.endswith("\r") else line for line in text.split("\n")]


def logical_lines(text: str) -> list[tuple[int, str]]:
    """(first line number, ascii_lines() of the logical line): a projected line ending in an odd
    number of backslashes is a shell continuation and joins the next one, backslash removed."""
    out, start, buf = [], None, ""
    for lineno, line in enumerate(raw_lines(text), 1):
        line = ascii_lines(line)
        start = lineno if start is None else start
        tail = len(line) - len(line.rstrip("\\"))
        if tail % 2:
            buf += line[:-1]
            continue
        out.append((start, buf + line))
        start, buf = None, ""
    if start is not None:
        out.append((start, buf))
    return out


def secret_findings(text: str, only: set[str] | None = None) -> list[tuple[int | None, str]]:
    """(line number, pattern name) for every match on the raw text, line by line, then for a pattern
    not found there: the raw rules on each logical line of the ascii-only projection, reported at
    the logical line's first line, so junk or a continuation inside a match hides nothing the raw
    rule refuses; then (None, name) for a match only on the joined text."""
    pats = [(w, p) for w, p in SECRET_PATTERNS if only is None or w in only]
    out, found = [], set()
    for lineno, line in enumerate(raw_lines(text), 1):
        for what, pat in pats:
            if pat.search(line):
                out.append((lineno, what))
                found.add(what)
    logical = logical_lines(text)
    squeezed = joined(text)
    for what, pat in pats:
        if what not in SPLIT_SCAN or what in found:
            continue
        hit = next((lineno for lineno, line in logical if pat.search(line)), None)
        if hit is not None:
            out.append((hit, what))
        elif JOINED_OVERRIDE.get(what, pat).search(squeezed):
            out.append((None, what))
    return out


def key_name_problem(rel: str) -> str | None:
    """Why a bundle path is named like an age identity file, or None. Only the exact path
    keys/recipient.txt is exempt; any other .txt under a keys/ dir, in any case, is refused."""
    parts = rel.lower().split("/")
    name = parts[-1]
    if rel == RECIPIENT:
        return None
    if (fnmatch.fnmatchcase(name, "*identity*.txt") or name.endswith(".age-key") or name == "keys.txt"
            or ("keys" in parts[:-1] and name.endswith(".txt"))):
        return "named like an age identity file"
    return None


def key_material_problems(bundle: Path = HERE) -> list[str]:
    """Key material anywhere under `bundle`, BUNDLE.json included: identity file names and the
    KEY_MATERIAL patterns. Symlinks are not followed and local build dirs are skipped:
    bundle_problems refuses both in a cut bundle."""
    problems = []
    for dirpath, dirnames, filenames in os.walk(bundle, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        for n in sorted(filenames):
            p = Path(dirpath) / n
            rel = p.relative_to(bundle).as_posix()
            if why := key_name_problem(rel):
                problems.append(f"{rel}: {why}")
            if p.is_symlink() or not p.is_file():
                continue
            text = p.read_bytes().decode("utf-8", "replace")
            for lineno, what in secret_findings(text, KEY_MATERIAL):
                problems.append(f"{rel}{'' if lineno is None else f':{lineno}'}: {what}")
    return problems


def recipient_problem(bundle: Path = HERE) -> str | None:
    """Why `bundle`'s keys/recipient.txt cannot be encrypted to, or None: missing, still the
    placeholder, or not exactly one age X25519 recipient line."""
    sys.path.insert(0, str(HERE))
    from keys.blob import is_recipient

    p = bundle / RECIPIENT
    try:
        if p.is_symlink():
            return f"{RECIPIENT}: a symlink"
        text = p.read_text()
    except (OSError, UnicodeDecodeError):
        return f"{RECIPIENT}: missing or unreadable; real runs encrypt to the operator recipient in it"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if any("PLACEHOLDER" in ln.upper() for ln in lines) or not lines:
        return f"{RECIPIENT}: still the placeholder; the maintainer sets the operator recipient (keys/README.md)"
    if len(lines) != 1 or not is_recipient(lines[0]):
        return f"{RECIPIENT}: not exactly one age X25519 recipient line"
    return None


def code_files(bundle: Path) -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(bundle):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        out += [Path(dirpath) / f for f in filenames if Path(f).suffix in CODE_SUFFIXES or f == "conftest.py"]
    return sorted(out, key=lambda p: p.relative_to(bundle).as_posix())


def code_sha256(bundle: Path = HERE) -> str:
    """sha256 over 'sha256  path' lines of every *.py, *.toml, *.sh in the bundle, sorted by path."""
    lines = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(bundle).as_posix()}\n"
                    for p in code_files(bundle))
    return hashlib.sha256(lines.encode()).hexdigest()


def bundle_sha256(bundle: Path = HERE) -> str:
    """sha256 of BUNDLE.json: the code identity. A dev checkout has none (dry runs only); then the
    digest of its code files stands in."""
    b = bundle / BUNDLE_JSON
    if b.is_file() and not b.is_symlink():
        return hashlib.sha256(b.read_bytes()).hexdigest()
    return code_sha256(bundle)


def bundle_problems(bundle: Path = HERE) -> list[str]:
    """Differences between the files under `bundle` and its BUNDLE.json: extra, missing or changed
    files, links, and a BUNDLE.json that lists itself."""
    b = bundle / BUNDLE_JSON
    try:
        info = json.loads(b.read_bytes()) if not b.is_symlink() else None
        listed = {f["path"]: f["sha256"] for f in info["files"]}
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in listed.items()):
            raise TypeError("path and sha256 must be strings")
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"{BUNDLE_JSON}: missing or malformed ({type(e).__name__}: {e}); a real run needs the bundle "
                "manifest.py cut"]
    problems = []
    if BUNDLE_JSON in listed:
        problems.append(f"{BUNDLE_JSON} lists itself; it never approves its own content")
    found = {}
    for dirpath, dirnames, filenames in os.walk(bundle, followlinks=False):
        d = Path(dirpath)
        keep = []
        for n in sorted(dirnames):
            p = d / n
            if p.is_symlink():
                problems.append(f"{p.relative_to(bundle).as_posix()}: symlink")
            elif n == "__pycache__":
                shutil.rmtree(p)
            else:
                keep.append(n)
        dirnames[:] = keep
        for n in filenames:
            p = d / n
            rel = p.relative_to(bundle).as_posix()
            if rel == BUNDLE_JSON:
                continue
            if p.is_symlink() or not p.is_file():
                problems.append(f"{rel}: not a regular file")
                continue
            found[rel] = p
    for rel in sorted(found.keys() - listed.keys()):
        problems.append(f"{rel}: not in {BUNDLE_JSON}")
    for rel in sorted(listed.keys() - found.keys() - {BUNDLE_JSON}):
        problems.append(f"{rel}: in {BUNDLE_JSON}, missing")
    for rel in sorted(found.keys() & listed.keys()):
        if hashlib.sha256(found[rel].read_bytes()).hexdigest() != listed[rel]:
            problems.append(f"{rel}: differs from {BUNDLE_JSON}")
    return problems + evalpack_problems(bundle, info)


EVALPACK = "evalpack"
HEX40, HEX64 = re.compile(r"[0-9a-f]{40}", re.ASCII), re.compile(r"[0-9a-f]{64}", re.ASCII)


def evalpack_digest(files: list[dict]) -> str:
    """sha256 over the sorted 'sha256  path' lines of the pack's source files (manifest.bundle_digest's form)."""
    body = "".join(f"{f['sha256']}  {f['path']}\n" for f in sorted(files, key=lambda f: f["path"]))
    return hashlib.sha256(body.encode()).hexdigest()


def evalpack_problems(bundle: Path = HERE, info: dict | None = None) -> list[str]:
    """Differences between evalpack/ and BUNDLE.json's `evalpack` record (manifest.py write_bundle): the source
    commit, each source file's repo path and sha256, and their digest. Every file under evalpack/ must be a recorded
    source at its recorded sha256, every recorded source must be there, BUNDLE.json's own listing of evalpack/ must
    be exactly the record, and the digest must be the record's files'. A bundle with neither the dir nor the record
    carries no eval code and passes; one without the other is refused."""
    if info is None:
        try:
            info = json.loads((bundle / BUNDLE_JSON).read_bytes())
        except (OSError, ValueError) as e:
            return [f"{BUNDLE_JSON}: unreadable ({type(e).__name__}); the evalpack cannot be checked"]
    pack, d = info.get("evalpack"), bundle / EVALPACK
    if pack is None:
        return [f"{EVALPACK}/: present, but {BUNDLE_JSON} records no evalpack"] if os.path.lexists(d) else []
    try:
        files = pack["files"]
        rec = {f["path"]: f["sha256"] for f in files}
        if not (isinstance(pack["commit"], str) and HEX40.fullmatch(pack["commit"]) and isinstance(pack["sha256"], str)
                and HEX64.fullmatch(pack["sha256"]) and len(rec) == len(files) and files
                and all(isinstance(p, str) and isinstance(h, str) and HEX64.fullmatch(h) for p, h in rec.items())):
            raise TypeError("commit, sha256 or a file entry is not of the recorded form")
        bad = [p for p in rec if p.startswith("/") or ".." in p.split("/") or "\\" in p]
        if bad:
            raise ValueError(f"source path {bad[0]!r} is not relative")
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        return [f"{BUNDLE_JSON}: evalpack record malformed ({type(e).__name__}: {e})"]
    problems = []
    if evalpack_digest(files) != pack["sha256"]:
        problems.append(f"{EVALPACK}: the record's files do not hash to its sha256 {pack['sha256'][:12]}")
    listed = {f["path"][len(EVALPACK) + 1:]: f["sha256"] for f in info.get("files", [])
              if isinstance(f, dict) and isinstance(f.get("path"), str) and f["path"].startswith(EVALPACK + "/")}
    if listed != rec:
        problems.append(f"{EVALPACK}: {BUNDLE_JSON} lists other files or hashes under {EVALPACK}/ than its record")
    if d.is_symlink() or (os.path.lexists(d) and not d.is_dir()):
        return problems + [f"{EVALPACK}: not a real directory"]
    found = {}
    for dirpath, dirnames, filenames in os.walk(d, followlinks=False):
        for n in sorted(dirnames):
            if (Path(dirpath) / n).is_symlink():
                problems.append(f"{EVALPACK}/{(Path(dirpath) / n).relative_to(d).as_posix()}: symlink")
        dirnames[:] = sorted(n for n in dirnames if not (Path(dirpath) / n).is_symlink() and n != "__pycache__")
        for n in filenames:
            p = Path(dirpath) / n
            rel = p.relative_to(d).as_posix()
            if p.is_symlink() or not p.is_file():
                problems.append(f"{EVALPACK}/{rel}: not a regular file")
            else:
                found[rel] = p
    for rel in sorted(found.keys() - rec.keys()):
        problems.append(f"{EVALPACK}/{rel}: not a recorded source")
    for rel in sorted(rec.keys() - found.keys()):
        problems.append(f"{EVALPACK}/{rel}: recorded source missing")
    for rel in sorted(found.keys() & rec.keys()):
        if hashlib.sha256(found[rel].read_bytes()).hexdigest() != rec[rel]:
            problems.append(f"{EVALPACK}/{rel}: differs from its source at {pack['commit'][:12]}")
    return problems


def marks(fn: ast.FunctionDef) -> set[str]:
    out = set()
    for d in fn.decorator_list:
        src = ast.unparse(d)
        out |= {m for m in ("contract", "slow") if f"mark.{m}" in src}
    return out


def required_tests(bundle: Path) -> set[str]:
    """Test IDs named in RUN_CONTRACT.md that every gate run must pass: all of them except those
    marked `slow` or not marked `contract` (tests/test_contract_doc.py pins which those are). A named
    test whose file or function is missing stays required, so the gate can never pass without it."""
    out = set()
    for path, name in REF_RE.findall((bundle / "RUN_CONTRACT.md").read_text()):
        try:
            tree = ast.parse((bundle / path).read_text())
        except (OSError, SyntaxError):
            out.add(f"{path}::{name}")
            continue
        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        m = marks(fns[name]) if name in fns else {"contract"}
        if "contract" in m and "slow" not in m:
            out.add(f"{path}::{name}")
    return out


def node_skipped(case: ET.Element) -> str | None:
    """The NODE_SKIPS key of a test case skipped with that reason exactly, else None."""
    el = case.find("skipped")
    if el is None or el.get("type") != "pytest.skip" or case.find("failure") is not None or \
            case.find("error") is not None:
        return None
    return next((k for k, why in NODE_SKIPS.items() if el.get("message") == why), None)


def junit_node_skips(xml: Path) -> dict[str, int]:
    """How many test cases skipped with each NODE_SKIPS reason, in NODE_SKIPS order (zero counts left out)."""
    try:
        root = ET.parse(xml).getroot()
    except (OSError, ET.ParseError):
        return {}
    keys = [k for case in root.iter("testcase") if (k := node_skipped(case))]
    return {k: keys.count(k) for k in NODE_SKIPS if k in keys}


def passed_line(skips: dict[str, int]) -> str:
    if not skips:
        return "gate: contract suite passed"
    n = sum(skips.values())
    return (f"gate: contract suite passed, {n} node skip{'s' if n != 1 else ''} ("
            + ", ".join(f"{k} {c}" for k, c in skips.items()) + ")")


def junit_problems(xml: Path, required: set[str]) -> list[str]:
    try:
        root = ET.parse(xml).getroot()
    except (OSError, ET.ParseError) as e:
        return [f"no JUnit report ({e})"]
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    counts = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    node = sum(1 for case in root.iter("testcase") if node_skipped(case))
    other = sum(1 for case in root.iter("testcase") if case.find("skipped") is not None and not node_skipped(case))
    counts["skipped"] = max(counts["skipped"] - node, other)
    problems = []
    if counts["tests"] == 0:
        problems.append("no tests ran")
    problems += [f"{counts[k]} {k}" for k in ("failures", "errors", "skipped") if counts[k]]
    passed = set()
    for case in root.iter("testcase"):
        if any(case.find(t) is not None for t in ("failure", "error", "skipped")):
            continue
        path = case.get("classname", "").replace(".", "/") + ".py"
        passed.add(f"{path}::{case.get('name', '').split('[')[0]}")
    missing = sorted(required - passed)
    if missing:
        problems.append(f"named in RUN_CONTRACT.md but not passed: {missing}")
    return problems


NAMED_MAX = 10

# The suite's hang guards (subprocess, wait and finish timeouts in tests/) scale with the node: CEDIA's ran the suite
# in 5,970 s instead of ~1,345 s under other users' load (2026-11-12) and 7-8 tests hit a guard with nothing wrong.
# Those were subprocesses importing torch and transformers to run a tiny LoRA config job, so the calibration times
# that shape: CALIBRATION_PROCS interpreters import both, build the dry-run jobs' tiny random Gemma-2 (jobs/*.toml
# [dry_run]) and, started together, run CALIBRATION_STEPS forward, backward and AdamW steps. A plain Python loop read
# ~1x on that node (one 10M-iteration loop: 0.99 s there, 1.43 s on the operator host). The imports are not timed: the image
# ships compiled bytecode, the operator host's uv env compiles transformers from source (~10 s), and the gap is not the node's.
# Each process runs CALIBRATION_THREADS torch thread, so the work is the same on every host and four of them fill
# the session's 4 CPUs: the jobs' 4 each would put 16 threads on 4 CPUs, and on the loaded development host that never finished 40
# steps in 60 s (one 4-thread process alone: 3.6-24.1 s, against 1.5 s on 1 thread; 4 per process on the unpinned
# the operator host read 4.2-6.4 s against 1.67). The mean step time over the operator host's, clamped to [1, 4], goes to the suite as
# TIME_SCALE_ENV and tests/bella_testlib.T applies it. Assertions about time never scale.
TIME_SCALE_ENV = "BELLA_TEST_TIME_SCALE"
TIME_SCALE_MAX = 4.0
CALIBRATION_PROCS = 4
CALIBRATION_STEPS = 40
CALIBRATION_THREADS = 1
# Exit code of a calibration process that cannot import torch or transformers.
TORCH_MISSING = 3
CALIBRATION_CODE = """import sys, time
try:
    import torch
    from transformers import AutoModelForCausalLM, Gemma2Config
except ImportError:
    sys.exit(3)
threads, limit, steps = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(threads)
torch.manual_seed(0)
cfg = Gemma2Config(vocab_size=288, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                   num_key_value_heads=2, head_dim=16, max_position_embeddings=128, attn_implementation="eager")
model = AutoModelForCausalLM.from_config(cfg)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x = torch.randint(0, 288, (8, 64), generator=torch.Generator().manual_seed(0))
print("ready", flush=True)
sys.stdin.readline()
t0 = time.monotonic()
for _ in range(steps):
    model(input_ids=x, labels=x).loss.backward()
    opt.step()
    opt.zero_grad()
    if time.monotonic() - t0 >= limit:
        break
print(f"{min(time.monotonic() - t0, limit):.4f}", flush=True)
"""
# Imports and the model build, untimed, before the processes start together; past it the node counts as 4x slow.
CALIBRATION_READY_S = 240.0
# The operator host (16-vCPU EPYC, uv's Python 3.11 with torch and transformers, OMP/MKL/OPENBLAS at 4, pinned to 4 CPUs, its
# usual load of 7-18): median 1.667 s over 12 runs (1.43-2.84 s).
CALIBRATION_REFERENCE_S = 1.67
# Fallback when torch or transformers does not import: the same CALIBRATION_PROCS processes each run this loop, timed
# wall to wall. the operator host: median 0.995 s over 20 runs (0.85-1.51 s) pinned to 4 CPUs.
LOOP_CODE = "s = 0\nfor i in range(4_000_000):\n    s = (s * 31 + i) % 1_000_003\n"
LOOP_REFERENCE_S = 1.0
# Shipped None. A test bundle's copy carries the outer suite's scale here instead (bella_testlib.stamp_bundle): some
# 60 contract tests run a nested gate.py run, and 25 s and ~78 CPU-s of calibration in each pushed the operator host harness's
# shards past their limit . Those nested suites are probes; the outer
# measurement is the node's.
CALIBRATION_FIXED_SCALE: float | None = None
FIXED_NOTE = "fixed by the test bundle"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
THREADS_RE = re.compile(r"[1-9][0-9]{0,3}")


def junit_unpassed(xml: Path) -> list[tuple[str, str]]:
    """(failed | error | skipped, node id) for each test case that did not pass, in report order."""
    try:
        root = ET.parse(xml).getroot()
    except (OSError, ET.ParseError):
        return []
    out = []
    for case in root.iter("testcase"):
        kind = next((t for t in ("failure", "error", "skipped") if case.find(t) is not None), None)
        if kind and not node_skipped(case):
            path = case.get("classname", "").replace(".", "/") + ".py"
            out.append(({"failure": "failed"}.get(kind, kind), f"{path}::{case.get('name', '')}"))
    return out


def named_lines(unpassed: list[tuple[str, str]], limit: int = NAMED_MAX) -> list[str]:
    """One tagged line per unpassed test, at most `limit`, then `+N more`: the cell's log block shows the last
    stderr lines, each cut at heartbeat.LOG_MAX, so one test per line keeps every name readable there (N4)."""
    lines = [f"gate: contract suite failed: {kind} {nid} (refuse:contract-suite)" for kind, nid in unpassed[:limit]]
    if len(unpassed) > limit:
        lines.append(f"gate: contract suite failed: +{len(unpassed) - limit} more (refuse:contract-suite)")
    return lines


# One line per failed or errored test with its failure message. Free text from the suite, so it is held to launch.log_line's rules before it is printed.
FAIL_MSG_MAX = 200
# Withheld, never silent: the line still names the test, unless its id is what trips the scan.
FAIL_WITHHELD = "(output withheld: secret pattern)"
FAIL_ID_WITHHELD = "gate: FAIL (test id withheld: secret pattern)"


def junit_failures(xml: Path) -> list[tuple[str, str]]:
    """(node id, message) for each failed or errored test case, in report order: the message attribute's lines (or,
    without one, the element text's), stripped, blank lines dropped, still one per line. failure_line scans them
    before it joins them with ' / ': the '/' would keep a key split across two lines from re-forming (review
    2026-11-03)."""
    try:
        root = ET.parse(xml).getroot()
    except (OSError, ET.ParseError):
        return []
    out = []
    for case in root.iter("testcase"):
        el = next((e for t in ("failure", "error") if (e := case.find(t)) is not None), None)
        if el is None:
            continue
        path = case.get("classname", "").replace(".", "/") + ".py"
        text = el.get("message") or el.text or ""
        msg = "\n".join(ln.strip() for ln in text.splitlines() if ln.strip())
        out.append((f"{path}::{case.get('name', '')}", msg or "(no failure message)"))
    return out


def _withheld(text: str) -> bool:
    try:
        import preflight

        return bool(secret_findings(text)) or preflight.text_hazard(text)
    except Exception:  # noqa: BLE001 - no scanner, no line
        return True


def failure_line(nid: str, msg: str) -> str:
    """`gate: FAIL <node id>: <message>`: the message's lines joined with ' / ', redacted, non-printable characters as
    '?', cut at FAIL_MSG_MAX chars, `(refuse:` defanged. The whole line is withheld when the gate's or preflight's
    scan trips on the unjoined message (its lines as they are, each line, and the lines run together with no
    separator; secret_findings adds the joined() projection of each) or on the raw, redacted or shown line
    (launch.log_line checks the redacted text only: a token here withholds the line). A withheld line keeps the test
    id (cleaned as above), `gate: FAIL <id> (output withheld: secret pattern)`, when the id alone passes the same
    scan; else it is FAIL_ID_WITHHELD."""
    from redact import redact

    def clean(text: str) -> str:
        # A message quoting a cell's `(refuse:TAG)` must not become the exit line's tag (launch.py keeps the last one).
        return "".join(c if " " <= c <= "~" else "?" for c in redact(text)).replace("(refuse:", "(refuse ")

    parts = msg.splitlines() or [""]
    unjoined = [msg, "".join(parts), *parts]
    msg = " / ".join(parts)
    raw = f"{nid}: {msg}"
    shown = f"{clean(nid)}: {clean(msg)[:FAIL_MSG_MAX]}"
    if any(_withheld(t) for t in (*unjoined, *map(redact, unjoined), raw, redact(raw), shown)):
        ids = nid.splitlines() or [""]
        if any(_withheld(t) for t in (nid, "".join(ids), *ids, redact(nid), clean(nid))):
            return FAIL_ID_WITHHELD
        return f"gate: FAIL {clean(nid)} {FAIL_WITHHELD}"
    return f"gate: FAIL {shown}"


def failure_lines(failures: list[tuple[str, str]], limit: int = NAMED_MAX) -> list[str]:
    """failure_line for at most `limit` tests, then `+N more`. Printed after named_lines so the cell's log block
    (the last LOG_TAIL stderr lines) keeps them: each carries its node id, so an id line cut from the top loses
    nothing."""
    lines = [failure_line(nid, msg) for nid, msg in failures[:limit]]
    if len(failures) > limit:
        lines.append(f"gate: FAIL +{len(failures) - limit} more")
    return lines


def record_suite_seconds(job_dir: Path, seconds: float) -> None:
    """The suite's wall time for launch.py's rerun margin, next to the job dir in the shm root (the job dir is wiped
    on every exit; the record goes with the session's container)."""
    from heartbeat import SUITE_RECORD

    job = job_dir.name.removeprefix("clara-")
    path = job_dir.parent / SUITE_RECORD.format(job=job)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(f"{max(1, round(seconds))}\n")
    except OSError as e:
        print(f"gate: suite time not recorded ({type(e).__name__})", file=sys.stderr, flush=True)


def gate_env() -> dict:
    env = {"PATH": PATH, "HOME": os.environ.get("HOME", "/"), "LANG": "C.UTF-8",
           "TMPDIR": os.environ.get("CLARA_TMP") or "/tmp", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    if os.environ.get("CUDA_VERSION"):
        env["CUDA_VERSION"] = os.environ["CUDA_VERSION"]
    # env.sh's thread counts (the session's affinity), so the suite's jobs size their pools as the real job does.
    for name in THREAD_VARS:
        if THREADS_RE.fullmatch(os.environ.get(name, "")):
            env[name] = os.environ[name]
    return env


def _loop_seconds(env: dict, limit: float) -> float:
    """Wall seconds for CALIBRATION_PROCS interpreters running LOOP_CODE at once; `limit` when they have not all
    finished by then (they are killed)."""
    t0 = time.monotonic()
    procs = [subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", LOOP_CODE], env=env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
             for _ in range(CALIBRATION_PROCS)]
    try:
        for p in procs:
            p.wait(timeout=max(0.0, t0 + limit - time.monotonic()))
    except subprocess.TimeoutExpired:
        return limit
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
    return time.monotonic() - t0


def _line(proc: subprocess.Popen, deadline: float) -> str | None:
    """The next stdout line of proc, stripped, or None at EOF or past the deadline."""
    import select

    left = deadline - time.monotonic()
    if left <= 0 or not select.select([proc.stdout], [], [], left)[0]:
        return None
    ln = proc.stdout.readline()
    return ln.strip() if ln else None


def _torch_seconds(env: dict, threads: int, limit: float) -> tuple[float | None, str]:
    """(mean seconds of the timed steps, "") from CALIBRATION_PROCS processes started together, each stopping itself
    at `limit`; (limit, "") when they are not ready within CALIBRATION_READY_S or never report; (None, why) when torch
    or transformers does not import or a process fails."""
    cmd = [sys.executable, "-I", "-B", "-c", CALIBRATION_CODE, str(threads), repr(limit), str(CALIBRATION_STEPS)]
    procs = [subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True) for _ in range(CALIBRATION_PROCS)]
    try:
        deadline = time.monotonic() + CALIBRATION_READY_S
        for p in procs:
            ln = _line(p, deadline)
            if ln == "ready":
                continue
            if ln is None and p.poll() is None:
                return limit, ""
            rc = p.wait()
            return None, "torch did not import" if rc == TORCH_MISSING else f"torch workload exit {rc}"
        for p in procs:
            p.stdin.write("go\n")
            p.stdin.flush()
        deadline = time.monotonic() + limit + 30
        times = []
        for p in procs:
            ln = _line(p, deadline)
            try:
                times.append(min(float(ln), limit) if ln is not None else limit)
            except ValueError:
                return None, "torch workload printed no time"
        return sum(times) / len(times), ""
    except OSError as e:
        return None, f"torch workload {type(e).__name__}"
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()


def calibrate(env: dict) -> tuple[float, float, str]:
    """(measured seconds, its reference, note) under the suite's environment: the torch workload against
    CALIBRATION_REFERENCE_S, stopped at 4x it; when torch or transformers does not import, LOOP_CODE against
    LOOP_REFERENCE_S, killed at 4x it, and the note says so. Hugging Face's cache goes to the suite's TMPDIR. A test
    bundle's CALIBRATION_FIXED_SCALE stands in for the measurement, and the note says that too."""
    if CALIBRATION_FIXED_SCALE is not None:
        return CALIBRATION_REFERENCE_S * CALIBRATION_FIXED_SCALE, CALIBRATION_REFERENCE_S, FIXED_NOTE
    env = env | {"HF_HOME": os.path.join(env.get("TMPDIR", "/tmp"), "calibration-hf")}
    measured, why = _torch_seconds(env, CALIBRATION_THREADS, CALIBRATION_REFERENCE_S * TIME_SCALE_MAX)
    if measured is not None:
        return measured, CALIBRATION_REFERENCE_S, ""
    return _loop_seconds(env, LOOP_REFERENCE_S * TIME_SCALE_MAX), LOOP_REFERENCE_S, f"integer loop: {why}"


def time_scale(measured: float, reference: float = CALIBRATION_REFERENCE_S) -> float:
    """measured / reference, clamped to [1, TIME_SCALE_MAX]: a fast node never shortens a guard."""
    return min(max(measured / reference, 1.0), TIME_SCALE_MAX)


def pytest_cmd(bundle: Path, xml: Path, basetemp: Path | None = None, targets: list[str] | None = None) -> list[str]:
    """The contract suite's argv; `targets` (node ids) stand in for the tests dir on a rerun."""
    tests = bundle / "tests"
    base = ["--basetemp", str(basetemp)] if basetemp is not None else []
    return [sys.executable, "-I", "-B", "-m", "pytest", "-m", "contract", "-q", "-p", "no:cacheprovider", "-c", os.devnull,
            "--rootdir", str(bundle), "--confcutdir", str(tests), "-o", "xfail_strict=true", "--junitxml", str(xml),
            *base, *(targets if targets is not None else [str(tests)])]


# Contention that arrives after calibrate is not in the scale (testbed, Nov 2026: sw4's suite took 3,145 s and sw8's
# 3,660 s against ~1,600 s; one and two lora.py subprocesses past their T(300) guards, nothing wrong, the same bundle
# passing twice that day). So a suite whose only failures are hang guards reruns those tests once, alone, at
# TIME_SCALE_MAX; any other failure, an error, a skip or a missing required test refuses as before. What the suite's
# T() guards raise, and so all that counts as a hang guard (the first line of the JUnit failure message):
# - subprocess.TimeoutExpired: subprocess.run / communicate / wait with timeout=T(...), which is bella_testlib's
#   run_sh, run_lora, Live.finish and make_session_venv and every timeout=lib.T(...) call in tests/;
# - `AssertionError: timed out waiting for `: bella_testlib.Live.wait_for (and test_sigterm.py's copy of it) past its
#   T() deadline; its early-exit case says `exited before` and is not one.
# Other deadline loops assert with messages that also cover a real failure (an early EOF, a wrong value) and are left
# out. More than RERUN_MAX timeouts means the node is unusable for the suite: refuse.
RERUN_MAX = 8
HANG_GUARDS = ("subprocess.TimeoutExpired: ", "AssertionError: timed out waiting for ")


def hang_guard(msg: str) -> bool:
    """Whether a junit_failures message is one a T() guard raises: its first line starts with a HANG_GUARDS prefix."""
    first = msg.split("\n", 1)[0]
    return first.startswith(HANG_GUARDS)


def junit_passed(xml: Path) -> set[str]:
    """Node ids (junit_unpassed's form) of the test cases that passed."""
    try:
        root = ET.parse(xml).getroot()
    except (OSError, ET.ParseError):
        return set()
    return {case.get("classname", "").replace(".", "/") + ".py::" + case.get("name", "") for case in root.iter("testcase")
            if not any(case.find(t) is not None for t in ("failure", "error", "skipped"))}


def rerun_targets(rc: int, xml: Path, required: set[str]) -> list[str] | None:
    """The node ids to rerun when every problem of the first run is a hang-guard failure: pytest exit 1, 1 to
    RERUN_MAX failures (no error or skip) whose messages are all hang guards, and nothing else wrong in the report
    once those tests are left out of the required set. None otherwise."""
    if rc != 1:
        return None
    unpassed = junit_unpassed(xml)
    failures = dict(junit_failures(xml))
    if not unpassed or len(unpassed) > RERUN_MAX or any(kind != "failed" for kind, _ in unpassed):
        return None
    ids = [nid for _, nid in unpassed]
    if len(set(ids)) != len(ids) or not all(hang_guard(failures.get(nid, "")) for nid in ids):
        return None
    if junit_problems(xml, required - {nid.split("[")[0] for nid in ids}) != [f"{len(ids)} failures"]:
        return None
    return ids


def rerun(bundle: Path, job_dir: Path, ids: list[str], env: dict, interval: float) -> tuple[bool, list[str]]:
    """The hang-guard tests `ids` once, in one pytest process, at TIME_SCALE_MAX, with the suite's options, a JUnit
    report and basetemp of their own in the job dir (wiped after). (passed, lines): passed only when pytest exits 0,
    the report has no failure, error or skip (node skips included) and every id is among its passed tests."""
    from crypto import wipe_file, wipe_tree
    from heartbeat import run_with_heartbeat

    lines = []
    targets = []
    for nid in ids:
        path, _, name = nid.partition("::")
        if not (bundle / path).is_file():
            return False, [f"gate: rerun {nid}: not a test file in the bundle"]
        targets.append(f"{bundle / path}::{name}")
    xml = job_dir / f"gate-{os.getpid()}-rerun.xml"
    scratch = job_dir / f"gate-{os.getpid()}-rerun"
    tmp, basetemp = scratch / "tmp", scratch / "pytest"
    tmp.mkdir(mode=0o700, parents=True)
    env = env | {"TMPDIR": str(tmp), "CLARA_TMP": str(tmp), TIME_SCALE_ENV: f"{TIME_SCALE_MAX:.2f}"}
    try:
        rc = run_with_heartbeat("contract-rerun", pytest_cmd(bundle, xml, basetemp, targets), interval, phase="test",
                                env=env)
    finally:
        wipe_tree(scratch)
    problems = [f"pytest exit {rc}"] if rc else []
    problems += junit_problems(xml, set())
    passed, unpassed = junit_passed(xml), dict((nid, kind) for kind, nid in junit_unpassed(xml))
    node = sum(junit_node_skips(xml).values())
    if node:
        problems.append(f"{node} node skips")
    failures = junit_failures(xml)
    wipe_file(xml)
    for nid in ids:
        lines.append(f"gate: rerun {nid}: {'passed' if nid in passed else unpassed.get(nid, 'not run')}")
    if missing := [nid for nid in ids if nid not in passed]:
        problems.append(f"{len(missing)} of {len(ids)} not passed")
    n = len(ids)
    verdict = "fail" if problems else "pass"
    lines.append(f"gate: rerun {n} hang-guard timeout{'s' if n != 1 else ''} alone at time scale "
                 f"{TIME_SCALE_MAX:.2f}: {verdict}")
    if problems:
        lines += [f"gate: rerun FAIL {p}" for p in problems] + failure_lines(failures)
    return not problems, lines


def shipped_problems(bundle: Path) -> tuple[int, list[str]]:
    """(exit, problems) for the bundle the suite is about to run on, as verify-bundle checks it: every file
    BUNDLE.json lists with its sha256, nothing else, no key material, a well-formed keys/recipient.txt. The suite's
    fixtures take this tree as it is (tests/bella_testlib.py cut); nothing re-cuts it from git."""
    if problems := bundle_problems(bundle):
        return GATE_EXIT, problems
    if problems := key_material_problems(bundle):
        return GATE_EXIT, problems
    if why := recipient_problem(bundle):
        return KEY_EXIT, [why]
    return 0, []


def run(bundle: Path, job_dir: Path, interval: float) -> int:
    sys.path.insert(0, str(HERE))
    from crypto import wipe_file, wipe_tree
    from heartbeat import run_with_heartbeat

    rc, problems = shipped_problems(bundle)
    if rc:
        for p in problems:
            print(f"gate: FAIL bundle {p}", file=sys.stderr)
        refused = "gate: the bundle is not the one BUNDLE.json seals; the contract suite did not run"
        if rc == KEY_EXIT:
            print(f"{refused} (refuse:bundle-recipient)", file=sys.stderr, flush=True)
        else:
            print(f"{refused} (refuse:bundle-mismatch)", file=sys.stderr, flush=True)
        return rc
    xml = job_dir / f"gate-{os.getpid()}.xml"
    # The suite's scratch (fixtures plant secret patterns) sits in the job's tmpfs dir, which wipe-job removes
    # whatever happens to this process; on a normal end it goes here, pass or fail. Never under ~/.cache/clara/tmp,
    # where it outlived the run (preflight --after-wipe).
    scratch = job_dir / f"gate-{os.getpid()}"
    tmp, basetemp = scratch / "tmp", scratch / "pytest"
    tmp.mkdir(mode=0o700, parents=True)
    env = gate_env() | {"TMPDIR": str(tmp), "CLARA_TMP": str(tmp)}
    measured, reference, note = calibrate(env)
    scale = time_scale(measured, reference)
    env[TIME_SCALE_ENV] = f"{scale:.2f}"
    note = f"; {note}" if note else ""
    scale_line = f"gate: time scale {scale:.2f} (calibration {measured:.2f} s, reference {reference:.2f} s{note})"
    # Also on stderr: the cell's log block shows only stderr, and after sw8 the scale was not visible there.
    print(scale_line, flush=True)
    print(scale_line, file=sys.stderr, flush=True)
    t0 = time.monotonic()
    try:
        rc = run_with_heartbeat("contract", pytest_cmd(bundle, xml, basetemp), interval, phase="test", env=env)
    finally:
        wipe_tree(scratch)
    required = required_tests(bundle)
    problems = [f"pytest exit {rc}"] if rc else []
    problems += junit_problems(xml, required)
    unpassed = junit_unpassed(xml)
    failures = junit_failures(xml)
    skips = junit_node_skips(xml)
    ids = rerun_targets(rc, xml, required) if problems else None
    wipe_file(xml)
    rerun_lines: list[str] = []
    if ids:
        # No refusal tag before a rerun that may pass: launch.py reads the last tag printed as the exit reason.
        for nid, msg in failures:
            print(failure_line(nid, msg).replace("gate: FAIL ", "gate: hang guard ", 1), file=sys.stderr, flush=True)
        ok, rerun_lines = rerun(bundle, job_dir, ids, env, interval)
        record_suite_seconds(job_dir, time.monotonic() - t0)
        if ok:
            for ln in rerun_lines:
                print(ln, file=sys.stderr, flush=True)
            print(passed_line(skips), flush=True)
            return 0
    else:
        record_suite_seconds(job_dir, time.monotonic() - t0)
    for p in problems:
        print(f"gate: FAIL {p}", file=sys.stderr, flush=True)
    if problems:
        for ln in named_lines(unpassed) + failure_lines(failures) + rerun_lines:
            print(ln, file=sys.stderr, flush=True)
        print("gate: contract suite failed (refuse:contract-suite)", file=sys.stderr, flush=True)
        return GATE_EXIT
    print(passed_line(skips), flush=True)
    return 0


def site_problems(target: Path) -> list[str]:
    """The session lib and the venv around it: node_check.site_problems on the wheels, venv_problems
    on pyvenv.cfg, bin/ and the image .pth against what session_setup.sh recorded."""
    sys.path.insert(0, str(HERE))
    import node_check

    target = Path(target)
    venv = target.parents[2] if len(target.parents) > 2 else target
    problems = node_check.site_problems(target)
    if venv / node_check.SITE_REL != target:
        return problems + [f"{target}: not a session venv's {node_check.SITE_REL}"]
    return problems + node_check.venv_problems(venv, image_python(), node_check.image_session_venv(HERE / "image.toml"))


def image_python(bundle: Path = HERE) -> str | None:
    """The image interpreter image.toml pins, or None when it is still the placeholder."""
    import tomllib

    return tomllib.loads((bundle / "image.toml").read_text()).get("python") or None


def seal_venv(venv: Path, sites: list[str], image: str) -> list[str]:
    sys.path.insert(0, str(HERE))
    import node_check

    return node_check.seal_venv(venv, sites, image, node_check.image_session_venv(HERE / "image.toml"))


def issue_token(job_dir: Path) -> Path:
    path = job_dir / f"stage-{secrets.token_hex(8)}.token"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(bundle_sha256(HERE) + "\n")
    return path


def consume_token(stage: str) -> None:
    """A real run of `stage` goes ahead only with a token run.sh issued after the gate; the token
    is deleted on use. Exit 3 otherwise."""
    sys.path.insert(0, str(HERE))
    from crypto import CryptoError, job_dir

    def refuse(why: str) -> None:
        print(f"{stage}: refusing a real run: {why}; start it with run.sh (README.md) (refuse:no-token)",
              file=sys.stderr)
        sys.exit(GATE_EXIT)

    if os.environ.get("BELLA_DRY_RUN"):
        refuse("BELLA_DRY_RUN is set")
    tok = os.environ.get("BELLA_STAGE_TOKEN")
    if not tok:
        refuse("no stage token")
    path = Path(tok)
    try:
        jd = job_dir(create=False)
        st = os.lstat(path)
    except (CryptoError, OSError) as e:
        refuse(f"stage token unusable ({e})")
    if path.parent != jd or not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        refuse("stage token is not a private file in the job's tmpfs dir")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd) as fh:
        body = fh.read().strip()
    os.unlink(path)
    if body != bundle_sha256(HERE):
        refuse("stage token was issued for other code")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify-bundle")
    h = sub.add_parser("hash")
    h.add_argument("--bundle", type=Path, default=HERE)
    v = sub.add_parser("verify-site")
    v.add_argument("target", type=Path)
    sv = sub.add_parser("seal-venv")
    sv.add_argument("--image-python", required=True)
    sv.add_argument("venv", type=Path)
    sv.add_argument("sites", nargs="*")
    r = sub.add_parser("run")
    r.add_argument("--interval", type=float, default=60.0)
    sub.add_parser("issue-token")
    args = ap.parse_args(argv)
    if args.cmd == "hash":
        print(bundle_sha256(args.bundle))
        return 0
    if args.cmd == "verify-bundle":
        problems = bundle_problems(HERE)
        for p in problems:
            print(f"gate: FAIL bundle {p}", file=sys.stderr)
        if problems:
            print("gate: the bundle is not what BUNDLE.json lists; refusing to run (refuse:bundle-mismatch)",
                  file=sys.stderr)
            return GATE_EXIT
        # Only now, with every file matching BUNDLE.json, is bundle code (keys/blob.py) imported.
        problems = key_material_problems(HERE)
        for p in problems:
            print(f"gate: FAIL bundle {p}", file=sys.stderr)
        if problems:
            print("gate: key material in the bundle; refusing to run (refuse:bundle-key-material)", file=sys.stderr)
            return GATE_EXIT
        if why := recipient_problem(HERE):
            print(f"gate: FAIL bundle {why} (refuse:bundle-recipient)", file=sys.stderr)
            return KEY_EXIT
        print("gate: bundle matches BUNDLE.json", flush=True)
        return 0
    if args.cmd in ("verify-site", "seal-venv"):
        problems = site_problems(args.target) if args.cmd == "verify-site" else seal_venv(args.venv, args.sites, args.image_python)
        for p in problems:
            print(f"gate: FAIL {p}", file=sys.stderr)
        if problems and args.cmd == "verify-site":
            print("gate: verify-site refused the session venv (refuse:venv-integrity)", file=sys.stderr)
        elif problems:
            print("gate: seal-venv refused the session venv (refuse:seal-venv)", file=sys.stderr)
        return 5 if problems else 0
    sys.path.insert(0, str(HERE))
    from crypto import CryptoError, job_dir

    try:
        jd = job_dir()
    except CryptoError as e:
        print(f"gate: {e} (refuse:gate-job-dir)", file=sys.stderr)
        return GATE_EXIT
    if args.cmd == "issue-token":
        print(issue_token(jd))
        return 0
    return run(HERE, jd, args.interval)


if __name__ == "__main__":
    sys.exit(main())
