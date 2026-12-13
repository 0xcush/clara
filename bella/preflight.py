"""R4 gate: what the testbed's remote store would receive, and what a run leaves in CLARA_OUT.

    python bella/preflight.py [--sync-root DIR] [--out DIR] [--bundle DIR] [--live]
    python bella/preflight.py --after-wipe [--cache DIR] [--budget-s S] [...]   # the Stop step, after wipe-job

Synced tree (default $CLARA_SYNC_ROOT, else $HOME): remote store drops files over 100 MB and the tree is
pushed in the clear, so every file this session adds or changes must be at most 100 MB and be one
of: an age file (crypto.age_check: the full header and a payload length that fits age's chunking;
only the operator host can check the MAC), the launcher notebook, or a file of the bundle manifest (BUNDLE.json) at its path
with its sha256. The only other entries are the pack-policy.toml [[sync]] rules: the home's top-level .gitignore and
JupyterLab's checkpoint of the launcher, held to the same launcher check on its own. The launcher's cells must be those
of one of the bundle's own launchers (LAUNCHERS: one per job, verified against BUNDLE.json), uploaded for its job as
bella-launcher.ipynb. --live, which run.sh passes for its checks
while the cell runs, also admits the two things a paste and a run leave behind, in the launcher and in its checkpoint,
each on its own: outputs (and execution counts) the running cell writes and JupyterLab autosaves, which are stream
text of progress lines only (heartbeat.PROGRESS_RE; launch.py's exit-line log block only right after its exit line,
heartbeat.cell_problem) and launch.py's panel display, exactly: data keys application/javascript and text/plain, the
text heartbeat.PANEL_TEXT, the JavaScript the bundle's launch_panel.js with only its kernel-id slot filled by a UUID,
and empty metadata; and the BELLA_SEALED slot (the sealed paste, launch.py) holding one ASCII-armored age file whose
header parses with an X25519 stanza and that trips no secret pattern. The cell is then compared with the slot emptied,
and the secret scans run on the notebook, outputs included, without the block (its base64 is ciphertext to a key that
lived only in the kernel's memory, high entropy by construction). Without --live (the Stop check, --after-wipe
included) the slot must be empty or blank and every output cleared: TESTBED.md step 23, the cleanup, does both, so
neither the paste nor the exit line's log block of child stderr reaches the remote store push. Saved widget state (notebook
metadata `widgets`) is refused with or without --live. Anything else in the slot (a clear blob, an identity, text that
is not age armor) is refused with or without --live.
--live also fails closed when the image's cryptography 50.x does not load here (sealed.runtime_problem), the
library the sealed path opens the paste with. A root that is the top of a git
work tree is read from git: every tracked file, committed ones included (the push publishes them),
and every untracked file that is not ignored; any other root is walked in full. Every symlink is an
offence.

CLARA_OUT (default $CLARA_OUT): sits outside the synced tree (env.sh enforces it), so no size
limit; every file must be a complete age file except the [[out]] entries of the policy and the
temp file of a live writer (crypto.temp_is_stale, the rule the sweep uses).

Bundle files are cleartext by exact bundle-relative path and sha256, as listed in BUNDLE.json
(`manifest.py bundle`); without BUNDLE.json (a dev checkout) the files themselves are the list.
--after-wipe (the Stop step, after `crypto.py wipe-job` and TESTBED.md step 23's cleanup of the launcher) adds a
secret scan with gate.secret_findings, the token and key-material patterns (gate.SPLIT_SCAN: an hf_
token, an AGE-SECRET-KEY identity, a private key block, HF_TOKEN with a value, ...) plus the
operator's secrets blob (keys/blob.py), with every base64 run of 80 or more characters decoded and
rescanned. It reads every file of the synced home, git-ignored ones included (the whole tree less
the cache and the root's .git), every regular file under the cache (default ~/.cache/clara,
env.sh's fixed CLARA_CACHE) except two stores that are not scanned: the site-packages of a session venv
an earlier session left in the cache (venv/lib/python3.11/site-packages; the venv itself is now on local disk,
/tmp/clara-<uid>, not synced) and the HF hub blob store (hf/hub/*/blobs, binary model files), and every
regular file of the bundle (--bundle, default this file's dir: BELLA_VENV_ROOT/clara-<uid>/bella on local
disk, beside the venv), its own scope when it sits outside the cache (a cut; a development checkout without
BUNDLE.json is named and not scanned). Out, tmp, the rest of the cache and a bundle an earlier layout left at
~/.cache/clara/bella are scanned. A file crypto.age_check accepts is ciphertext and is counted, not scanned.
Symlinks are not followed; a directory it cannot list is an offence.
It also requires that no <shm>/clara-* entry remains (<shm> is $BELLA_SHM_ROOT, else /dev/shm), and
that <shm> can be listed. A hit names the file and the pattern, never the value; the scanned and
skipped scopes are printed. A binary file (a NUL in its first 8 KiB) gets the patterns but not the base64
decode-and-rescan: a pasted blob is text, so it sits in a file without a NUL (an assumption, stated in a scope
line). It prints a start line (files, bytes) once the file list is known, a progress line at least every 30 s,
and stops at --budget-s (default 240 s) with the problem "scan budget exhausted after X of Y bytes; not shown
clean": it never passes on a partial scan.

A .pyc under the bundle (--bundle, or an earlier layout's cache/bella) that compiles from that tree's own source at
its path is reported as "bytecode under the bundle: delete it", not scanned; any other .pyc is scanned like every
file.

pack-policy.toml [[platform]] (the synced home only): files the platform writes (~/.jupyter/**, ~/.nv/**,
~/.local/share/jupyter/**, ~/.ipython/**) are printed
as notes, "platform file (not bella's)", not problems, once the after-wipe secret patterns find nothing in them.

Exit 1 lists every offending path; a missing root is an offence.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import fnmatch
import hashlib
import importlib.util
import json
import marshal
import os
import re
import stat
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# Before any bella import: run from the unpacked bundle, a .pyc of keys/blob.py would hold the literals the secret scan
# looks for (a testbed launch: two hits in keys/__pycache__/blob.cpython-311.pyc).
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from crypto import AGE_MAGIC, age_check, is_age_file, temp_is_stale  # noqa: E402
from heartbeat import PANEL_JS, PANEL_SLOT, PANEL_TEXT, PROGRESS_RE, cell_problem  # noqa: E402
import gate  # noqa: E402
import runlock  # noqa: E402
import sealed  # noqa: E402

POLICY = HERE / "pack-policy.toml"
# remote store drops files over 100 MB; decimal, the smaller reading of "MB". Synced tree only.
MAX_BYTES = 100_000_000
# A write interrupted between open and rename (crypto.Vault): ciphertext, but never complete.
TEMP_RE = re.compile(r"^\..+\.age\.tmp-\d+$", re.ASCII)
VERSION_LINE = re.compile(r"^[\w .+-]+: [\w .+-]*$")
EXCLUDED_DIRS = {".venv", "__pycache__", ".pytest_cache"}
UPLOAD_TARBALL = "bella.tar.gz"
# The temp name Jupyter's atomic save writes next to a notebook before renaming it into place.
SAVE_TEMP = ".~"
# The launcher notebook is pushed in the clear: its cell must be ours, its outputs progress lines
# only (heartbeat.PROGRESS_RE), its metadata these keys only, and all of it small.
NB_MAX_BYTES = 64 * 1024
NB_KEYS = {"cells", "metadata", "nbformat", "nbformat_minor"}
NB_META_KEYS = {"kernelspec", "language_info"}
CELL_KEYS = {"cell_type", "execution_count", "id", "metadata", "outputs", "source"}
CELL_META_FLAGS = {"collapsed", "scrolled", "trusted"}
OUTPUT_KEYS = {"output_type", "name", "text"}
# launch.py's panel display as Jupyter saves it (--live only): these keys, exactly.
PANEL_OUTPUT_KEYS = {"output_type", "data", "metadata"}
PANEL_MIME = "application/javascript"
PANEL_KERNEL_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.ASCII)
# Values, not only keys: the python3 kernelspecs Jupyter and ipykernel write, the language_info
# ipykernel writes for a 3.11 kernel, and the cell ids nbformat 4.5 allows.
NB_KERNELSPECS = [{"display_name": "Python 3", "language": "python", "name": "python3"},
                  {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}]
NB_LANGUAGE_INFO = {"codemirror_mode": {"name": "ipython", "version": 3}, "file_extension": ".py",
                    "mimetype": "text/x-python", "name": "python", "nbconvert_exporter": "python",
                    "pygments_lexer": "ipython3"}
NB_PY_VERSION = re.compile(r"3\.11\.\d{1,3}", re.ASCII)
NB_MINORS = {4, 5}
NB_CELL_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
# Token prefixes no cell id or progress-line field ever holds, at any length: the fields are free
# words (name, job=), so a token fits them whatever the secret scan's minimum length.
NB_FORBIDDEN = re.compile(r"hf_|age-secret-key", re.I)
NB_MAX_COUNT = 99_999
# A \uXXXX escape spells any text past the pattern scans below; nbformat never writes one for the
# characters a launcher holds.
JSON_U_ESCAPE = re.compile(rb"(?<!\\)(?:\\\\)*\\u")


@dataclass(frozen=True)
class Rule:
    scope: str  # "sync" or "out"
    path: str  # '/'-separated, matched segment by segment
    reason: str
    sources_sha256: str | None = None
    same_as: str | None = None
    content: str | None = None


@dataclass
class Policy:
    bundle_reason: str
    rules: list[Rule] = field(default_factory=list)

    def scope(self, name: str) -> list[Rule]:
        return [r for r in self.rules if r.scope == name]


PLATFORM_NOTE = "platform file (not bella's)"


def platform_matches(rel: str, pattern: str) -> bool:
    """A [[platform]] glob: DIR/** is every file below DIR (segments as path_matches), nothing else."""
    if not pattern.endswith("/**"):
        return path_matches(rel, pattern)
    head, parts = pattern[:-3].split("/"), rel.split("/")
    return len(parts) > len(head) and all(fnmatch.fnmatchcase(x, y) for x, y in zip(parts, head))


def load_policy(path: Path = POLICY) -> Policy:
    data = tomllib.loads(path.read_text())
    pol = Policy(data["bundle"]["reason"])
    for scope in ("sync", "out", "platform"):
        for r in data.get(scope, []):
            pol.rules.append(Rule(scope, r["path"], r["reason"], r.get("sources_sha256"), r.get("same_as"),
                                  r.get("content")))
    return pol


def show(p: Path | str) -> str:
    """A path printable whatever bytes its name holds."""
    return os.fsencode(str(p)).decode("utf-8", "backslashreplace")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_age(path: Path) -> bool:
    """A structurally valid age file (crypto.age_check), not just one that starts with the magic."""
    return is_age_file(path)


def is_temp(path: Path) -> bool:
    return bool(TEMP_RE.match(path.name))


def path_matches(rel: str, pattern: str) -> bool:
    a, b = rel.split("/"), pattern.split("/")
    return len(a) == len(b) and all(fnmatch.fnmatchcase(x, y) for x, y in zip(a, b))


def notebook_sources_sha256(path: Path) -> str | None:
    """sha256 over the cell types and sources, the part of a notebook outputs do not change."""
    try:
        nb = json.loads(path.read_text())
        cells = [[c["cell_type"], "".join(c["source"]) if isinstance(c["source"], list) else c["source"]]
                 for c in nb["cells"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return hashlib.sha256(json.dumps(cells, sort_keys=True).encode()).hexdigest()


class DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs: list) -> dict:
    out = {}
    for k, v in pairs:
        if k in out:
            raise DuplicateKey(f"duplicate key {k!r}")
        out[k] = v
    return out


def notebook_bytes(nb: dict) -> bytes:
    """The notebook as nbformat writes it, and as bella-launcher.ipynb is committed."""
    return (json.dumps(nb, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode()


def _is_int(v) -> bool:
    return type(v) is int


def _text(v) -> str | None:
    """A notebook multiline string (a str, or a list of str nbformat splits it into) joined, else None."""
    if isinstance(v, str):
        return v
    if isinstance(v, list) and all(isinstance(t, str) for t in v):
        return "".join(v)
    return None


def panel_template(bundle: Path = HERE) -> tuple[str, str] | None:
    """The bundle's launch_panel.js split at its one kernel-id slot, or None when it is missing or malformed."""
    try:
        js = (bundle / PANEL_JS).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    parts = js.split(PANEL_SLOT)
    return (parts[0], parts[1]) if len(parts) == 2 else None


def panel_display_problem(o: dict, template: tuple[str, str] | None = None) -> str | None:
    """Why a display_data output is not launch.py's panel display, or None. The JavaScript must be the bundle's
    launch_panel.js byte for byte with its slot holding one kernel id; no other display is admitted."""
    template = template or panel_template()
    if set(o) != PANEL_OUTPUT_KEYS:
        return "a display with keys other than output_type, data, metadata"
    if o["metadata"] != {}:
        return "a display with metadata"
    data = o["data"]
    if not isinstance(data, dict) or set(data) != {PANEL_MIME, "text/plain"}:
        return "a display whose data is not exactly the launch panel's javascript and its fixed text"
    if _text(data["text/plain"]) != PANEL_TEXT:
        return "a display whose text/plain is not the launch panel's fixed text"
    if template is None:
        return f"no {PANEL_JS} with one kernel-id slot in the bundle"
    js, (head, tail) = _text(data[PANEL_MIME]), template
    if js is None or not (js.startswith(head) and js.endswith(tail) and len(js) >= len(head) + len(tail)
                          and PANEL_KERNEL_ID.fullmatch(js[len(head):len(js) - len(tail)])):
        return f"javascript that is not {PANEL_JS} with a kernel id in its slot"
    return None


# The launcher cell's sealed-paste slot: `BELLA_SEALED = """`, as shipped a newline, then the closing quotes. A paste
# may land on the opening line or run into the closing quotes; the slot is whatever lies between the two.
SLOT_OPEN = 'BELLA_SEALED = """'
SLOT_SHIPPED = "\n"


def sealed_slot(source: str) -> tuple[str, str | None, str | None]:
    """(source with the slot as shipped, the slot's content or None when it is as shipped, why the slot is refused or
    None). A source without exactly one slot is returned as is: the sources comparison decides."""
    if source.count(SLOT_OPEN) != 1:
        return source, None, None
    start = source.index(SLOT_OPEN) + len(SLOT_OPEN)
    end = source.find('"""', start)
    if end < 0:
        return source, None, "BELLA_SEALED is not closed"
    block = source[start:end]
    emptied = source[:start] + SLOT_SHIPPED + source[end:]
    if block == SLOT_SHIPPED:
        return emptied, None, None
    if not block.strip():
        # Blank lines left by a clear: the run reads nothing there; the pushed launcher must still be as shipped.
        return emptied, block, None
    try:
        stanzas = sealed.parse_header(gate_dearmor(block))[0]
    except (ValueError, sealed.SealedError):
        return emptied, block, "BELLA_SEALED holds something other than a sealed (age-armored) blob"
    if not any(args[0] == b"X25519" for args, _ in stanzas):
        return emptied, block, "BELLA_SEALED holds an age file with no X25519 stanza"
    import manifest

    if any(pat.search(block) for _, pat in manifest.SECRET_PATTERNS) or re.search(r"AGE-SECRET-KEY-1", block, re.I):
        return emptied, block, "BELLA_SEALED holds a secret pattern"
    return emptied, block, None


def gate_dearmor(block: str) -> bytes:
    from keys import blob

    return blob.dearmor(block)


def _cells(nb: dict) -> list:
    return [[c["cell_type"], "".join(c["source"]) if isinstance(c["source"], list) else c["source"]]
            for c in nb["cells"]]


# One launcher per job, each naming its BELLA_JOB, all in the bundle (BUNDLE.json hashes them). On the testbed the one
# for the job is uploaded as bella-launcher.ipynb, the only launcher path pack-policy.toml admits (TESTBED.md).
LAUNCHERS = ("bella-launcher.ipynb", "bella-launcher-gemma-4-12b.ipynb", "bella-launcher-gemma-4-e4b-gov.ipynb",
             "bella-launcher-gemma-4-12b-gov.ipynb", "bella-launcher-gemma-4-e4b-gov-eval.ipynb",
             "bella-launcher-gemma-4-12b-gov-eval.ipynb", "bella-launcher-gemma-4-e4b-grpo-eval.ipynb",
             "bella-launcher-gemma-4-e4b-fidelity.ipynb",
             "bella-launcher-gemma-4-12b-fidelity.ipynb", "bella-launcher-qwen3-5-9b-gov.ipynb",
             "bella-launcher-qwen3-5-9b-gov-eval.ipynb", "bella-launcher-gemma-4-e4b-grpo.ipynb",
             "bella-launcher-qwen35-27b-teacher.ipynb", "bella-launcher-qwen35-sweep.ipynb",
             "bella-launcher-qwen3-5-9b-gov-lr2.ipynb", "bella-launcher-qwen3-5-9b-gov-lr2-eval.ipynb",
             "bella-launcher-qwen3-5-9b-gov-lr2v-eval.ipynb",
             "bella-launcher-gemma-4-e4b-gov-lr2.ipynb", "bella-launcher-gemma-4-e4b-gov-lr2-eval.ipynb",
             "bella-launcher-qwen3-5-4b-gov-lr2.ipynb", "bella-launcher-qwen3-5-4b-gov-lr2-eval.ipynb",
             "bella-launcher-gemma-4-e4b-gov-v2.ipynb", "bella-launcher-gemma-4-e4b-gov-v2-eval.ipynb",
             "bella-launcher-qwen3-5-9b-gov-v3.ipynb", "bella-launcher-qwen3-5-9b-gov-v3-eval.ipynb",
             "bella-launcher-qwen3-5-9b-gov-v4.ipynb", "bella-launcher-qwen3-5-9b-gov-v4-eval.ipynb")


def launcher_sha256() -> str | None:
    """notebook_sources_sha256 of the bundle's first job's launcher."""
    return notebook_sources_sha256(HERE / LAUNCHERS[0])


def launcher_sha256s(bundle: Path = HERE) -> frozenset[str]:
    """notebook_sources_sha256 of each of the bundle's launchers: a pushed launcher must hold the cells of one."""
    return frozenset(h for h in (notebook_sources_sha256(bundle / n) for n in LAUNCHERS) if h)


# The Stop check (no --live) admits the launcher only as shipped: TESTBED.md step 23 clears what a paste and a run leave.
STOP_SLOT = ("BELLA_SEALED is not empty (TESTBED.md step 23, the cleanup: delete the sealed paste so the slot reads as "
             "shipped, then save)")
STOP_OUTPUTS = "outputs not cleared (TESTBED.md step 23, the cleanup: Edit, Clear All Outputs, then save)"


def launcher_problem(path: Path, sources_sha256: str | frozenset[str] | None = None, live: bool = True) -> str | None:
    """Why `path` is not the launcher notebook as it may be pushed, or None. remote store receives the
    raw bytes, so they must be the canonical serialization of what is checked: no duplicate key,
    no \\u escape, nothing json.loads reads differently from a reader of the file. With `live` (run.sh's
    own checks, while the cell runs) the slot may hold one age armor block and the cell may hold progress-line
    outputs, its exit block and the panel display, all still secret-scanned. Without it (the Stop check) the slot
    must be empty and every output cleared (STOP_SLOT, STOP_OUTPUTS). `sources_sha256` is one sources hash or a set
    of them, any of which the cells may match; it defaults to the bundle's launchers (launcher_sha256s)."""
    sources_sha256 = sources_sha256 or launcher_sha256s()
    shipped = {sources_sha256} if isinstance(sources_sha256, str) else set(sources_sha256)
    raw = path.read_bytes()
    if len(raw) > NB_MAX_BYTES:
        return f"{len(raw)} bytes > {NB_MAX_BYTES}"
    if JSON_U_ESCAPE.search(raw):
        return "a \\u escape in the raw JSON"
    try:
        nb = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except DuplicateKey as e:
        return f"{e} in the raw JSON"
    if not isinstance(nb, dict) or notebook_bytes(nb) != raw:
        return "not the canonical serialization (sorted keys, indent 1, UTF-8, final newline)"
    try:
        cells = _cells(nb)
    except (KeyError, TypeError):
        return "cells differ from the launcher"
    # The sealed slot: compared emptied; its block is checked here and kept out of the secret scans below, which
    # read the notebook as it would be with the slot cleared (the block is ciphertext: high entropy by design).
    filled = False
    for i, c in enumerate(cells):
        if c[0] != "code" or not isinstance(c[1], str):
            continue
        emptied, block, why = sealed_slot(c[1])
        if why:
            return why
        if block is not None:
            if not live:
                return STOP_SLOT
            cells[i] = [c[0], emptied]
            nb["cells"][i] = {**nb["cells"][i], "source": emptied}
            filled = True
    if hashlib.sha256(json.dumps(cells, sort_keys=True).encode()).hexdigest() not in shipped:
        return "cells differ from the launcher"
    if filled:
        raw = notebook_bytes(nb)
    if set(nb) - NB_KEYS:
        return "unexpected top-level keys"
    if not _is_int(nb.get("nbformat")) or nb["nbformat"] != 4 or nb.get("nbformat_minor") not in NB_MINORS \
            or not _is_int(nb.get("nbformat_minor")):
        return f"nbformat {nb.get('nbformat')!r}.{nb.get('nbformat_minor')!r}, need 4.{sorted(NB_MINORS)}"
    meta = nb.get("metadata", {})
    if isinstance(meta, dict) and "widgets" in meta:
        return ("widget state saved in the notebook metadata (Settings: Save Widget State Automatically must be "
                "off; clear the outputs and save)")
    if not isinstance(meta, dict) or set(meta) - NB_META_KEYS:
        return f"notebook metadata keys {sorted(meta) if isinstance(meta, dict) else meta!r}"
    if "kernelspec" in meta and meta["kernelspec"] not in NB_KERNELSPECS:
        return "kernelspec is not one the launcher runs under"
    if "language_info" in meta:
        li = meta["language_info"]
        if not isinstance(li, dict) or {k: v for k, v in li.items() if k != "version"} != NB_LANGUAGE_INFO \
                or not isinstance(li.get("version"), str) or not NB_PY_VERSION.fullmatch(li["version"]):
            return "language_info is not ipykernel's for Python 3.11"
    for c in nb["cells"]:
        if not isinstance(c, dict) or set(c) - CELL_KEYS:
            return "unexpected cell keys"
        n = c.get("execution_count")
        if n is not None and not (_is_int(n) and 1 <= n <= NB_MAX_COUNT):
            return "execution_count is not null or a small count"
        if "id" in c and not (isinstance(c["id"], str) and NB_CELL_ID.fullmatch(c["id"])):
            return "cell id is not [A-Za-z0-9_-]{1,64}"
        cm = c.get("metadata", {})
        if not isinstance(cm, dict) or set(cm) - CELL_META_FLAGS or not all(isinstance(v, bool) for v in cm.values()):
            return "cell metadata beyond collapsed/scrolled/trusted flags"
        outputs = c.get("outputs", [])
        if not isinstance(outputs, list):
            return "outputs not a list"
        if outputs and not live:
            return STOP_OUTPUTS
        streamed = []
        for o in outputs:
            if isinstance(o, dict) and o.get("output_type") == "display_data":
                if why := panel_display_problem(o):
                    return why
                continue
            if (not isinstance(o, dict) or set(o) - OUTPUT_KEYS or o.get("output_type") != "stream"
                    or o.get("name") not in ("stdout", "stderr")):
                return "an output other than stdout/stderr stream text or the launch panel display"
            text = _text(o.get("text", ""))
            if text is None:
                return "stream text not a string"
            streamed.append(text)
        # The cell's stream text as one: launch.py's log block is admitted only right after its exit line.
        if why := cell_problem("".join(streamed).splitlines()):
            return why
    import manifest

    # The raw bytes, and each string as a reader reassembles it: a secret split across the items of
    # a source or stream-text list never appears whole in the raw JSON.
    def joined(v) -> str:
        return "".join(v) if isinstance(v, list) else v if isinstance(v, str) else ""

    texts = [raw.decode("utf-8", "replace")]
    for c in nb["cells"]:
        texts.append(joined(c.get("source", "")))
        outs = [joined(o.get("text", "")) for o in c.get("outputs", [])]
        texts += outs + ["".join(outs)]
    for text in texts:
        for what, pat in manifest.SECRET_PATTERNS + [("age identity", re.compile(r"AGE-SECRET-KEY-1", re.I))]:
            if pat.search(text):
                return f"secret pattern ({what})"
        if manifest.high_entropy_tokens(text):
            return "high-entropy string"
    # Below the scan's minimum lengths too: no cell id or progress-line field is ever a token.
    for c in nb["cells"]:
        if NB_FORBIDDEN.search(c.get("id", "")):
            return "cell id holds a token prefix (hf_ or AGE-SECRET-KEY)"
        if any(NB_FORBIDDEN.search(joined(o.get("text", ""))) for o in c.get("outputs", [])):
            return "progress line holds a token prefix (hf_ or AGE-SECRET-KEY)"
    return None


def launcher_why(p: Path, live: bool) -> str | None:
    """launcher_problem against the bundle's launcher, with a malformed file a reason too."""
    try:
        return launcher_problem(p, launcher_sha256s(), live)
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as e:
        return f"not a readable notebook ({type(e).__name__})"


def bundle_manifest(bundle: Path) -> dict[str, str]:
    """{bundle-relative path: sha256} the bundle was cut with."""
    b = bundle / "BUNDLE.json"
    if b.exists():
        info = json.loads(b.read_text())
        listed = {f["path"]: f["sha256"] for f in info["files"]}
        listed["BUNDLE.json"] = sha256_file(b)
        return listed
    sys.path.insert(0, str(HERE))
    import manifest

    return {e.path: e.sha256 for e in manifest.entries(bundle)}


def list_tree(root: Path) -> tuple[list[Path], list[Path]]:
    """(files, symlinks) under root, without following any link."""
    files, links = [], []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        d = Path(dirpath)
        keep = []
        for name in dirnames:
            if (d / name).is_symlink():
                links.append(d / name)
            elif name != ".git":
                keep.append(name)
        dirnames[:] = keep
        for name in filenames:
            (links if (d / name).is_symlink() else files).append(d / name)
    return sorted(files), sorted(links)


def git_delta(root: Path) -> list[Path] | None:
    """Files a push of root publishes: every tracked file (committed ones are pushed as they are)
    and every untracked file that is not ignored. None if root is not the top of a work tree."""
    if not (root / ".git").exists():
        return None
    r = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                       capture_output=True)
    if r.returncode:
        return None
    out = {os.fsdecode(p) for p in r.stdout.split(b"\0") if p}
    return sorted(root / p for p in out if os.path.lexists(root / p))


def check_sync_file(p: Path, root: Path, pol: Policy, bundle: Path | None, listed: dict[str, str] | None,
                    live: bool = False, notes: list[str] | None = None) -> list[str]:
    rel = p.relative_to(root).as_posix()
    if live and p.name.startswith(SAVE_TEMP) and any(
            r.sources_sha256 and path_matches(f"{rel.rsplit('/', 1)[0]}/{p.name[len(SAVE_TEMP):]}", r.path)
            for r in pol.scope("sync") if "/" in rel):
        # Jupyter's atomic save of the launcher while the cell runs: .~NAME next to it, renamed into place in a
        # moment. Admitted only under --live (the Stop check refuses it): as the launcher would be, gone, or still
        # being written (not yet JSON) with no secret pattern in it.
        try:
            why = launcher_why(p, live)
            if why is not None and why.startswith("not a readable notebook"):
                hits = file_secrets(p)
                why = None if not hits else f"secret pattern ({', '.join(hits)})"
        except OSError:
            return []
        return [] if why is None else [f"{show(p)}: autosave of the launcher refused ({why})"]
    try:
        size = p.stat().st_size
        stanzas, malformed = age_check(p)
    except OSError as e:
        return [f"{show(p)}: unreadable ({e.strerror})"]
    problems, launcher = [], None
    if size > MAX_BYTES:
        problems.append(f"{show(p)}: {size} bytes > {MAX_BYTES} (remote store drops it)")
    if is_temp(p):
        return problems + [f"{show(p)}: stale partial write"]
    if stanzas is not None:
        return problems
    if malformed:
        return problems + [f"{show(p)}: malformed age file ({malformed})"]
    try:
        if bundle is not None and listed is not None and (bundle == p.parent or bundle in p.parents):
            brel = p.relative_to(bundle).as_posix()
            if brel in listed:
                if sha256_file(p) == listed[brel]:
                    return problems
                return problems + [f"{show(p)}: bundle file differs from BUNDLE.json"]
        for r in pol.scope("sync"):
            if not path_matches(rel, r.path):
                continue
            if r.sources_sha256:
                # Why the launcher is refused goes with the refusal: the operator acts on it (outputs, widget state).
                launcher = launcher_why(p, live)
                if launcher is None:
                    return problems
            if r.same_as:
                twin = (p.parent / r.same_as).resolve()
                # The copy qualifies as the launcher would, on its own: JupyterLab writes it on an explicit save, so
                # after a paste and a run it may hold another slot value or other outputs than the autosaved file.
                twin_rules = [t for t in pol.scope("sync") if t.sources_sha256
                              and root in twin.parents and path_matches(twin.relative_to(root).as_posix(), t.path)]
                if twin_rules:
                    launcher = launcher_why(p, live)
                    if launcher is None:
                        return problems
            if not r.sources_sha256 and not r.same_as:
                return problems
    except OSError as e:
        return problems + [f"{show(p)}: unreadable ({e.strerror})"]
    if p.name == UPLOAD_TARBALL:
        return problems + [f"{show(p)}: the upload bundle; unpack it outside the synced tree and delete it (README.md)"]
    if any(platform_matches(rel, r.path) for r in pol.scope("platform")):
        # Not ours and not a problem, but never a place to hide a secret: the after-wipe patterns run on it here.
        try:
            hits = file_secrets(p)
        except OSError as e:
            return problems + [f"{show(p)}: unreadable, not scanned for secrets ({e.strerror})"]
        if hits:
            return problems + [f"{show(p)}: secret pattern ({what})" for what in hits]
        if notes is not None:
            notes.append(f"{show(p)}: {PLATFORM_NOTE}")
        return problems
    why = f" (launcher: {launcher})" if launcher else ""
    return problems + [f"{show(p)}: cleartext, not on pack-policy.toml{why}"]


def scan_sync(root: Path, pol: Policy | None = None, bundle: Path | None = HERE, live: bool = False,
              notes: list[str] | None = None) -> list[str]:
    pol = pol or load_policy()
    if not root.is_dir():
        return [f"{show(root)}: synced root does not exist"]
    root = root.resolve()
    delta = git_delta(root)
    if delta is None:
        files, links = list_tree(root)
    else:
        links = [p for p in delta if p.is_symlink()]
        files = [p for p in delta if not p.is_symlink() and p.is_file()]
    bundle = bundle.resolve() if bundle is not None else None
    listed = bundle_manifest(bundle) if bundle is not None and (bundle == root or root in bundle.parents) else None
    problems = [f"{show(p)}: symlink" for p in links]
    for p in files:
        problems += check_sync_file(p, root, pol, bundle, listed, live, notes)
    return problems


def out_rule(rel: str, p: Path, pol: Policy) -> Rule | None:
    for r in pol.scope("out"):
        if rel == r.path:
            if r.content == "version-lines":
                try:
                    lines = p.read_text().splitlines()
                except (OSError, UnicodeDecodeError):
                    return None
                if p.stat().st_size > 8192 or not lines or not all(VERSION_LINE.match(ln) for ln in lines):
                    return None
            return r
    return None


def scan_out(root: Path, pol: Policy | None = None) -> list[str]:
    """A run dir: age files only, plus the [[out]] entries; no size limit (not synced)."""
    pol = pol or load_policy()
    if not root.is_dir():
        return [f"{show(root)}: run dir does not exist"]
    files, links = list_tree(root)
    problems = [f"{show(p)}: symlink" for p in links]
    for p in files:
        rel = p.relative_to(root).as_posix()
        if is_temp(p):
            # A live writer's temp is renamed in a moment; the sweep and this check agree on stale.
            if temp_is_stale(p):
                problems.append(f"{show(p)}: stale partial write")
            continue
        try:
            stanzas, malformed = age_check(p)
        except OSError as e:
            problems.append(f"{show(p)}: unreadable ({e.strerror})")
            continue
        if malformed:
            problems.append(f"{show(p)}: malformed age file ({malformed})")
        elif stanzas is None and out_rule(rel, p, pol) is None:
            problems.append(f"{show(p)}: cleartext in a run dir, must be age")
    return problems


# --after-wipe. The full-shape token and key patterns only: the URL and remote patterns would flag
# third-party caches that merely name a remote store host.
WIPE_PATTERNS = gate.SPLIT_SCAN
# The operator's secrets blob (keys/blob.py encode): base64 of sort_keys JSON, so it always opens
# with '{"hf_token":'. Its token and identity are base64 and match no plain pattern. The prefix is
# computed, so no file of the bundle (this one included) holds it.
BLOB_NAME = "secrets blob"
BLOB_RE = re.compile(re.escape(base64.b64encode(b'{"hf_token":').decode("ascii")))
# Base64 runs this long are decoded and rescanned: a blob, or a token or key wrapped in another
# encoding layer. Standard and URL-safe alphabets.
# Each run is searched from its first character only (the lookbehind): a match can only start there, and without it
# the engine retries from every position inside a long run, quadratic in its length.
B64_RUN = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{80,}={0,2}")
B64_MIN = 80
WIPE_NAMES = [w for w, _ in gate.SECRET_PATTERNS] + [BLOB_NAME]
# Not scanned, relative to the cache: the hash-locked wheels as pip installed them in a session venv sessions before
# an earlier layout left there (the venv is now BELLA_VENV_ROOT/clara-<uid>/venv, off the home), and the HF hub's
# content-addressed blobs (public model weights and datasets, fetched anonymously).
WIPE_SKIP = ("venv/lib/python3.11/site-packages", "hf/hub/*/blobs")
# Read in chunks so a checkpoint-sized file never sits whole in memory; the overlap keeps a match
# that straddles a chunk boundary (tokens are far shorter).
WIPE_CHUNK = 8 << 20
WIPE_OVERLAP = 64 << 10
# Binary: a NUL in the first BINARY_PROBE bytes, as git and grep decide it.
BINARY_PROBE = 8 << 10
WIPE_BUDGET_S = 240.0
WIPE_PROGRESS_S = 15.0

# The plain scan (gate.secret_findings' three passes, names only) on C-speed byte operations: gate's per-character
# projections run at about 1 MB/s, too slow for a home on the Stop step's budget. plain_findings gives the same
# names; tests/test_preflight.py checks it against gate.secret_findings.
#
# A prefilter per pattern first, on one projection of the bytes: every byte outside 0x21-0x7E and every backslash
# dropped, then lowercased. A match on a raw line, a logical line or gate.joined's text is made of printable
# characters, and everything gate's projections remove between them is a byte this one drops, so the match's
# printable non-backslash characters read contiguously here and the lowercased fixed part of the pattern below
# (word anchors dropped, spaces left out, a trailing count at its minimum) matches. No hit: the pattern cannot match.
_PROJECT_DROP = bytes(b for b in range(256) if not 0x21 <= b <= 0x7E or b == 0x5C)
PREFILTERS = {
    "private key header": re.compile(rb"-----begin[a-z0-9]*privatekey"),
    "age identity": re.compile(rb"age-secret-key-"),
    "HF_TOKEN with a value": re.compile(rb"hf_token"),
    "OpenAI-style sk- token": re.compile(rb"sk-[a-z0-9_-]{20}"),
    "Hugging Face hf_ token": re.compile(rb"hf_[a-z0-9]{30}"),
    "GitHub token": re.compile(rb"gh[pousr]_[a-z0-9]{30}|github_pat_[a-z0-9_]{30}"),
    "GitLab token": re.compile(rb"glpat-[a-z0-9_-]{20}"),
    "AWS access key id": re.compile(rb"akia[0-9a-z]{16}"),
    "Slack token": re.compile(rb"xox[abprs]-[a-z0-9-]{10}"),
    "JSON web token": re.compile(rb"eyj[a-z0-9_-]{10,}\.eyj[a-z0-9_-]{10,}\."),
}
BLOB_PREFILTER = re.compile(re.escape(BLOB_RE.pattern.replace("\\", "").lower().encode("ascii")))
# gate.joined: backslash-newline removed, then everything outside 0x21-0x7E.
_JOIN_DROP = bytes(b for b in range(256) if not 0x21 <= b <= 0x7E)
_CONTINUATION = re.compile(rb"\\\r?\n")
# gate.ascii_lines: controls and non-ASCII dropped, ASCII whitespace kept.
_LINE_DROP = bytes(b for b in range(256) if not (0x20 <= b <= 0x7E or b in (0x09, 0x0A, 0x0D)))
# A line ending in an odd run of backslashes joins the next, one backslash and the newline removed. Led by the
# backslash, so the engine skips to candidates; the leftmost match starts the run, so the run is whole.
_BACKSLASHES_NL = re.compile(rb"\\+\n")


def _join_continuation(m: re.Match) -> bytes:
    run = m.group()
    return run[:-2] if (len(run) - 1) % 2 else run


# The raw-line patterns over a whole text: none spans a newline except at a line's end, where $ also matches.
_MULTILINE = {w: re.compile(p.pattern, p.flags | re.M) for w, p in gate.SECRET_PATTERNS if w in WIPE_PATTERNS}
_PATTERNS = dict(gate.SECRET_PATTERNS)


def joined_text(data: bytes) -> str:
    """gate.joined of data read as Latin-1."""
    return _CONTINUATION.sub(b"", data).translate(None, _JOIN_DROP).decode("ascii")


def logical_text(data: bytes) -> str:
    """gate.logical_lines' lines of data read as Latin-1, joined by LF."""
    # raw_lines: split on LF, one trailing CR off each line (the last one too).
    d = data[:-1] if data.endswith(b"\r") else data
    d = d.replace(b"\r\n", b"\n").translate(None, _LINE_DROP)
    d = _BACKSLASHES_NL.sub(_join_continuation, d)
    if (len(d) - len(d.rstrip(b"\\"))) % 2:  # the last line is a continuation of nothing
        d = d[:-1]
    return d.decode("ascii")


def _line_at(text: str, i: int) -> str:
    return text[text.rfind("\n", 0, i) + 1:(text.find("\n", i) + 1 or len(text) + 1) - 1]


def _on_a_line(pat: re.Pattern, multi: re.Pattern, text: str, raw: bool) -> bool:
    """Whether `pat` matches one line of `text`, as gate searches line by line: every whole-text match is
    confirmed on its own line (a match that ends at a newline could otherwise count)."""
    for m in multi.finditer(text):
        line = _line_at(text, m.start())
        if raw and line.endswith("\r"):
            line = line[:-1]
        if pat.search(line):
            return True
    return False


def plain_findings(text: str, data: bytes | None = None) -> set[str]:
    """{name for _, name in gate.secret_findings(text, WIPE_PATTERNS)}, plus BLOB_NAME for the blob prefix on the
    text, its joined projection or the text without whitespace. `data` is text's Latin-1 bytes; characters above
    U+00FF are dropped, as every projection of the scan drops them."""
    data = text.encode("latin-1", "ignore") if data is None else data
    mine = data.translate(None, _PROJECT_DROP).lower()
    possible = [w for w, rx in PREFILTERS.items() if w in WIPE_PATTERNS and rx.search(mine)]
    blob = BLOB_PREFILTER.search(mine) is not None
    if not possible and not blob:
        return set()
    if len(text) != len(data):
        text = data.decode("latin-1")
    found = set()
    logical = joined = None
    # raw_lines takes one CR off the last line too, where no LF follows for the whole-text search's \r?\n.
    raw = text[:-1] if text.endswith("\r") else text
    for w in possible:
        pat = _PATTERNS[w]
        if _on_a_line(pat, _MULTILINE[w], raw, raw=True):
            found.add(w)
            continue
        logical = logical_text(data) if logical is None else logical
        if _on_a_line(pat, _MULTILINE[w], logical, raw=False):
            found.add(w)
            continue
        joined = joined_text(data) if joined is None else joined
        if gate.JOINED_OVERRIDE.get(w, pat).search(joined):
            found.add(w)
    if blob:
        joined = joined_text(data) if joined is None else joined
        if BLOB_RE.search(text) or BLOB_RE.search(joined) or BLOB_RE.search(re.sub(r"\s+", "", text)):
            found.add(BLOB_NAME)
    return found


# A block of base64-only lines (MIME, coreutils `base64` and PEM wrap at 64-76 columns): joined
# before the run search, so a line-wrapped blob is decoded too.
# The first line may carry other text before its base64 tail (a prompt, a label, binary junk).
B64_WRAPPED = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{40,}={0,2}[ \t]*\r?\n"
                         r"(?:[ \t]*[A-Za-z0-9+/_-]{40,}={0,2}[ \t]*\r?\n)+(?:[ \t]*[A-Za-z0-9+/_-]+={0,2})?")


def b64_runs(text: str):
    yield from (m.group() for m in B64_RUN.finditer(text))
    for m in B64_WRAPPED.finditer(text):
        joined = re.sub(r"\s+", "", m.group())
        if len(joined) >= B64_MIN:
            yield joined


def b64_decoded(text: str) -> list[str]:
    """Each base64 run of at least B64_MIN characters, on one line or wrapped over several, decoded
    and read as Latin-1. A run that is not a multiple of four is decoded at every alignment, so a
    blob inside a longer run is still read."""
    out = []
    for run in b64_runs(text):
        run = run.rstrip("=").replace("-", "+").replace("_", "/")
        for shift in range(4 if len(run) % 4 else 1):
            body = run[shift:]
            body = body[:len(body) - len(body) % 4]
            try:
                out.append(base64.b64decode(body, validate=True).decode("latin-1"))
            except (binascii.Error, ValueError):
                continue
    return out


def text_secrets(text: str, depth: int = 2, data: bytes | None = None) -> set[str]:
    """Pattern names found in text and in its base64 runs decoded, `depth` levels deep (a blob
    inside a base64 attachment is two), never the text. `data` is the text's Latin-1 bytes, when
    the caller has them; depth 0 is the plain scan alone (a binary file)."""
    found = plain_findings(text, data)
    if depth:
        for decoded in b64_decoded(text):
            found |= text_secrets(decoded, depth - 1)
    return found


AGE_IDENTITY_RE = re.compile(r"AGE-SECRET-KEY-1", re.I)


def text_hazard(text: str) -> bool:
    """Whether text trips the after-wipe secret scan (text_secrets) or what launcher_problem refuses in a saved
    output (manifest's patterns, an identity prefix, a high-entropy string, a token prefix). launch.py withholds a log
    line on it, so the line can never fail the Stop check or a later --live check."""
    import manifest

    if text_secrets(text) or NB_FORBIDDEN.search(text) or AGE_IDENTITY_RE.search(text):
        return True
    return any(pat.search(text) for _, pat in manifest.SECRET_PATTERNS) or bool(manifest.high_entropy_tokens(text))


def is_binary(head: bytes) -> bool:
    return b"\0" in head[:BINARY_PROBE]


class ScanBudget(Exception):
    """The after-wipe scan ran out of its time budget."""


class Progress:
    """Bytes read so far against the total, a progress line every WIPE_PROGRESS_S, and the deadline."""

    def __init__(self, total: int, budget_s: float, out=None, t0: float | None = None) -> None:
        self.total, self.done, self.out = total, 0, out or sys.stdout
        self.t0 = time.monotonic() if t0 is None else t0
        self.deadline, self.last = self.t0 + budget_s, self.t0

    def step(self, n: int = 0) -> None:
        self.done += n
        now = time.monotonic()
        if now - self.last >= WIPE_PROGRESS_S:
            self.last = now
            print(f"preflight: after-wipe progress {self.done} of {self.total} bytes, {now - self.t0:.0f} s",
                  file=self.out, flush=True)
        if now >= self.deadline:
            raise ScanBudget


def file_secrets(path: Path, progress: Progress | None = None) -> list[str]:
    """Names of the patterns found in a regular file, in pattern order; never the matched text.
    Bytes decode as Latin-1, so binary content reads without error and every non-ASCII byte is a
    character the scan's projections drop. A binary file (is_binary on its first bytes) gets the
    plain scan only. ScanBudget from `progress` between chunks."""
    found: set[str] = set()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as fh:
        tail, depth = b"", None
        while chunk := fh.read(WIPE_CHUNK):
            if depth is None:
                depth = 0 if is_binary(chunk) else 2
            data = tail + chunk
            found |= text_secrets(data.decode("latin-1"), depth, data)
            tail = chunk[-WIPE_OVERLAP:]
            if progress is not None:
                progress.step(len(chunk))
    return [w for w in WIPE_NAMES if w in found]


def file_is_binary(path: Path) -> bool:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as fh:
        return is_binary(fh.read(BINARY_PROBE))


@dataclass
class ScanCounts:
    age: int = 0
    age_bytes: int = 0
    scanned: int = 0
    binary: int = 0
    binary_bytes: int = 0


def secret_problems(files: list[Path], progress: Progress | None = None,
                    counts: ScanCounts | None = None) -> tuple[list[str], int, int, int]:
    """(problems, age files skipped, bytes skipped, bytes scanned). A file crypto.age_check accepts
    (the age-encryption.org/v1 header and a payload length that fits age's chunking) is ciphertext
    and is not pattern-scanned; one that only starts with the age magic is scanned like any other.
    The byte counts keep the Stop step's time budget honest. ScanBudget propagates from `progress`;
    `counts` holds what was done until then."""
    problems, c = [], counts if counts is not None else ScanCounts()
    for p in files:
        try:
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode):
                continue
            if age_check(p)[0] is not None:
                c.age += 1
                c.age_bytes += st.st_size
                if progress is not None:
                    progress.step(st.st_size)
                continue
            if file_is_binary(p):
                c.binary += 1
                c.binary_bytes += st.st_size
            hits = file_secrets(p, progress)
            c.scanned += st.st_size
        except OSError as e:
            problems.append(f"{show(p)}: unreadable, not scanned for secrets ({e.strerror})")
            continue
        problems += [f"{show(p)}: secret pattern ({what})" for what in hits]
    return problems, c.age, c.age_bytes, c.scanned


BYTECODE_PROBLEM = "bytecode under the bundle: delete it"
PYC_MAX = 16 << 20


def bundle_bytecode(p: Path, bundle: Path) -> bool:
    """Whether p is a __pycache__/*.pyc under the bundle that this interpreter compiles from the bundle's own source at
    the same path: its code object equals compile() of <dir>/<module>.py at the level its name says. A pyc of another
    Python (magic), of other source, or not a regular file is not, and gets the secret scan like any other file. Only
    pycs under our own bundle are unmarshalled."""
    try:
        if (p.suffix != ".pyc" or p.parent.name != "__pycache__" or bundle not in p.parents
                or not stat.S_ISREG(os.lstat(p).st_mode) or os.lstat(p).st_size > PYC_MAX):
            return False
        parts = p.name.split(".")
        if len(parts) not in (3, 4) or parts[1] != sys.implementation.cache_tag:
            return False
        opt = 0
        if len(parts) == 4:
            m = re.fullmatch(r"opt-([12])", parts[2])
            if m is None:
                return False
            opt = int(m.group(1))
        src = p.parent.parent / f"{parts[0]}.py"
        if src.is_symlink() or not src.is_file():
            return False
        data = p.read_bytes()
        if data[:4] != importlib.util.MAGIC_NUMBER or len(data) < 16:
            return False
        return marshal.loads(data[16:]) == compile(src.read_bytes(), str(src), "exec", dont_inherit=True,
                                                   optimize=opt)
    except (OSError, ValueError, EOFError, TypeError, SyntaxError):
        return False


def wipe_skips(cache: Path) -> list[str]:
    return [(cache / s).as_posix() for s in WIPE_SKIP]


def walk_files(root: Path, prune) -> tuple[list[Path], list[str]]:
    """(regular-file candidates, problems) under root, without following links; `prune(dir)` drops a
    directory. A directory that cannot be listed is a problem, never a silent gap."""
    files, problems = [], []

    def unreadable(e: OSError) -> None:
        problems.append(f"{show(e.filename)}: unreadable dir, not scanned for secrets ({e.strerror})")

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=unreadable):
        d = Path(dirpath)
        dirnames[:] = sorted(n for n in dirnames if not (d / n).is_symlink() and not prune(d / n))
        files += [d / n for n in filenames if not (d / n).is_symlink()]
    return sorted(files), problems


def cache_files(cache: Path) -> tuple[list[Path], list[str]]:
    """Regular files under the cache outside WIPE_SKIP, without following links."""
    skips = wipe_skips(cache)
    return walk_files(cache, lambda d: any(fnmatch.fnmatchcase(d.as_posix(), s) for s in skips))


def sync_files(root: Path, cache: Path) -> tuple[list[Path], list[str]]:
    """Every file of the synced home, git-ignored ones included (a dotfile the push skips still
    sits on CEDIA's node), less the cache, which has its own scope and skips, and .git at the root
    (git's own store: committed files are read in the work tree)."""
    return walk_files(root, lambda d: d == cache or d == root / ".git")


def shm_leftovers(shm: Path) -> tuple[list[Path], list[str]]:
    """(clara-* entries, problems). A root that is missing or cannot be listed proves nothing."""
    try:
        names = os.listdir(shm)
    except OSError:
        return [], [f"shm root {show(shm)} missing or unreadable; cannot confirm clara-* gone"]
    return sorted(shm / n for n in names if fnmatch.fnmatchcase(n, "clara-*")), []


def file_bytes(files: list[Path]) -> int:
    total = 0
    for p in files:
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            total += st.st_size
    return total


def after_wipe(sync: Path, cache: Path, shm: Path, budget_s: float = WIPE_BUDGET_S,
               out=None, bundle: Path | None = None) -> tuple[list[str], list[str]]:
    """(problems, scope lines) of the after-wipe check. Prints its start line once the file list is
    known and progress lines while it scans (to `out`, default stdout); stops at `budget_s` with a
    problem, never a silent pass. `bundle` is the unpacked bundle on local disk, scanned as its own
    scope unless it sits under the synced home or the cache (None: none outside them). A development
    checkout (no BUNDLE.json; never what the node runs) is named and not scanned."""
    out = out or sys.stdout
    t0 = time.monotonic()
    sync = sync.resolve() if sync.is_dir() else sync
    cache = cache.resolve() if cache.is_dir() else cache
    shm = shm.resolve() if shm.is_dir() else shm
    bundle = bundle.resolve() if bundle is not None and bundle.is_dir() else bundle
    home, home_bad = sync_files(sync, cache) if sync.is_dir() else ([], [])
    cached, cache_bad = cache_files(cache) if cache.is_dir() else ([], [])
    local = bundle is not None and not any(r == bundle or r in bundle.parents for r in (sync, cache))
    cut = local and bundle.is_dir() and os.path.lexists(bundle / "BUNDLE.json")
    bundled, bundle_bad = walk_files(bundle, lambda d: False) if cut else ([], [])
    # Bytecode of the bundle's own source: its own problem, not the literals it holds as secret hits.
    trees = [t for t in (bundle, cache / "bella") if t is not None]
    pyc = [p for p in cached + bundled if any(bundle_bytecode(p, t) for t in trees)]
    drop = set(pyc)
    cached, bundled = [p for p in cached if p not in drop], [p for p in bundled if p not in drop]
    total = file_bytes(home) + file_bytes(cached) + file_bytes(bundled)
    print(f"preflight: after-wipe start {len(home) + len(cached) + len(bundled)} files, {total} bytes, "
          f"budget {budget_s:g} s", file=out, flush=True)
    progress = Progress(total, budget_s, out, t0)
    counts = ScanCounts()
    found, exhausted = [], []
    try:
        for files in (home, cached, bundled):
            found += secret_problems(files, progress, counts)[0]
    except ScanBudget:
        exhausted = [f"scan budget exhausted after {progress.done} of {total} bytes; not shown clean"]
    pats = ", ".join(w for w in WIPE_NAMES if w in WIPE_PATTERNS or w == BLOB_NAME)
    scopes = [f"secret patterns: {pats}; base64 runs of >= {B64_MIN} chars decoded and rescanned in text files",
              f"binary files (a NUL in the first {BINARY_PROBE} bytes): {counts.binary} files, {counts.binary_bytes}"
              " bytes, patterns only, base64 not decoded; assumption: a pasted blob is text, in a file without a NUL",
              f"scanned {show(sync)}: synced home, {len(home)} files (the whole tree, git-ignored files"
              f" included, less the cache and {show(sync / '.git')})"
              if sync.is_dir() else f"scanned {show(sync)}: synced home, missing",
              f"scanned {show(cache)}: cache, {len(cached)} files (out, tmp and the rest of the cache)"
              if cache.is_dir() else f"scanned {show(cache)}: cache, missing (nothing to scan)"]
    if cut:
        scopes.append(f"scanned {show(bundle)}: bundle on local disk, {len(bundled)} files")
    elif local and bundle.is_dir():
        scopes.append(f"skipped {show(bundle)}: development checkout (no BUNDLE.json), not scanned")
    elif local:
        scopes.append(f"scanned {show(bundle)}: bundle on local disk, missing (nothing to scan)")
    venv_site, blob_store = wipe_skips(cache)
    scopes += [f"skipped {show(venv_site)}: session venv site-packages, not scanned",
               f"skipped {show(blob_store)}: HF hub blob store (binary model files), not scanned",
               f"skipped {counts.age} age ciphertext files, {counts.age_bytes} bytes (header checked)",
               f"pattern-scanned {counts.scanned} bytes in all",
               f"took {time.monotonic() - t0:.1f} s of a {budget_s:g} s budget"]
    scopes += ["skipped symlinks: not followed",
               f"checked {show(shm)}/clara-*: must be gone"]
    left, shm_bad = shm_leftovers(shm)
    problems = (home_bad + cache_bad + bundle_bad + [f"{show(p)}: {BYTECODE_PROBLEM}" for p in pyc] + found + exhausted
                + shm_bad)
    for p in left:
        run = runlock.live(p) if p.is_dir() and not p.is_symlink() else None
        if run is None:
            problems.append(f"{show(p)}: job tmpfs dir left after wipe-job")
        else:  # an orphan run after a kernel kill: wipe-job refused it; the one way out is stop-job
            job = p.name[len("clara-"):]
            problems.append(f"{show(p)}: a live run of job {job} holds its run lock in process group {run.group}; "
                            f"stop it: {runlock.STOP_CMD.format(job=job)}, then step 22 again")
    return problems, scopes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sync-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--bundle", type=Path, default=HERE)
    ap.add_argument("--live", action="store_true", help="admit the running launcher's progress-line outputs and sealed paste (run.sh)")
    ap.add_argument("--after-wipe", action="store_true",
                    help="the Stop step: also scan the home and cache for secrets and require <shm>/clara-* gone")
    ap.add_argument("--cache", type=Path, default=None, help="default ~/.cache/clara")
    ap.add_argument("--budget-s", type=float, default=WIPE_BUDGET_S,
                    help=f"--after-wipe time budget in seconds (default {WIPE_BUDGET_S:g}); exhausted is a problem")
    args = ap.parse_args(argv)
    if args.after_wipe and args.live:
        ap.error("--after-wipe is the Stop check; it never admits launcher outputs or a filled BELLA_SEALED (--live)")
    if args.after_wipe:
        import crypto

        if (why := crypto.kept_bundle_refusal("preflight: after-wipe", args.bundle)) is not None:
            print(why, file=sys.stderr)
            return 3  # the line ends (refuse:bundle-mismatch)
    sync = args.sync_root or Path(os.environ.get("CLARA_SYNC_ROOT") or Path.home())
    pol = load_policy()
    notes: list[str] = []
    problems = scan_sync(sync, pol, args.bundle, args.live, notes)
    for n in notes:
        print(f"preflight: note {n}")
    if args.live and (why := sealed.runtime_problem()) is not None:
        problems.append(f"sealed path: {why}; the launcher cannot open a sealed paste with this interpreter")
    out = args.out or (Path(os.environ["CLARA_OUT"]) if os.environ.get("CLARA_OUT") else None)
    if out is not None:
        problems += scan_out(out, pol)
    if args.after_wipe:
        cache = args.cache or Path.home() / ".cache" / "clara"
        shm = Path(os.environ.get("BELLA_SHM_ROOT") or "/dev/shm")
        found, scopes = after_wipe(sync, cache, shm, args.budget_s, bundle=args.bundle)
        problems += found
        for line in scopes:
            print(f"preflight: after-wipe {line}")
    for p in problems:
        print(f"preflight: FAIL {p}", file=sys.stderr)
    print(f"preflight: {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
