"""Import the job's import set and hold every distribution it loads to a pin.

    python -I bella/tools/import_smoke.py [--offline] [--json] [--site DIR ...] [--bella DIR]
                                          [--image-toml FILE] [--lock FILE]

The import set is every third-party top-level module an `import` or `from` statement names in
<bella>/*.py and <bella>/jobs/*.py, found by AST (an import inside a function counts), less the evalpack's own
packages (EVALPACK_MODULES), plus REQUIRED. After importing it, every loaded module with a file on disk is mapped to the
distribution whose RECORD lists that file, so namespace packages and a second dist-info of the
same name resolve to the copy actually imported. Each distribution is classed:

    lock      requirements-bella.txt: version and wheel sha256 (install.py, node_check.py); the
              class wins over [packages], so the closure is the image plus the lock, and a
              distribution the lock shadows (the hub stack) needs no image pin
    image     image.toml [packages]: version plus the sha256 of the installed dist-info RECORD,
              trust on first use (heuristic) until that hash is committed to accepted_sha256
    unpinned  neither; a module file no distribution lists, outside the stdlib and this bundle,
              is unpinned under its module name

--offline sets HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE and HF_DATASETS_OFFLINE and makes socket
connect, connect_ex (AF_UNIX excepted: local IPC), create_connection and getaddrinfo raise before
anything third-party is imported. An attempt fails the smoke even when the importer swallowed the
error. --site adds a site dir (its .pth files too) as the session venv's site-packages would.

Prints one line per distribution (name, version, class, RECORD sha256) and a last line
`import smoke: N distributions, U unpinned`; --json prints the observation as JSON instead.
Exit 0 when U is 0, every import succeeded and none tried the network; else 5, naming each
unpinned distribution. Output carries names, versions, classes and hashes only: no path, no
environment value, no exception text. Stdlib at module level (verify_image is stdlib too):
nothing third-party runs before the network is blocked.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.metadata as md
import json
import os
import re
import site
import socket
import sys
import sysconfig
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
BUNDLE = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import verify_image  # noqa: E402

REFUSED = 5
# What the job loads whether or not a bella module names it at top level (lora.py builds trainers
# through them; safetensors and accelerate come in under transformers and peft).
REQUIRED = ["torch", "transformers", "peft", "trl", "accelerate", "datasets", "safetensors", "pyrage",
            # the eval job's harness (evalpack/), which the walk below does not read: its locked third-party imports.
            # Not jsonschema: it imports its optional format checkers when they are installed (the uv env has them
            # through jupyter-server's extra; the lock installs none); tests/test_eval_job.py holds its closure.
            "jinja2", "highspy"]
# The eval job's packages: eval_job.py imports them from the bundle's evalpack/ (manifest.py EVALPACK_SOURCES), never
# from an installed distribution.
EVALPACK_MODULES = ("agent", "clara_evals", "clara_train", "clara_core", "clara_receipts")
OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([A-Za-z0-9_.+\-]+)")
CLASSES = ("lock", "image", "unpinned")

NETWORK: list[str] = []


def block_network() -> None:
    for k in OFFLINE_ENV:
        os.environ[k] = "1"

    def deny(what: str):
        def blocked(*_a, **_k):
            NETWORK.append(what)
            raise OSError(f"import smoke: network blocked ({what})")
        return blocked

    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def guard(orig, what: str):
        def call(self, address):
            if self.family == getattr(socket, "AF_UNIX", None):
                return orig(self, address)
            return deny(what)()
        return call

    socket.socket.connect = guard(connect, "connect")
    socket.socket.connect_ex = guard(connect_ex, "connect_ex")
    socket.create_connection = deny("create_connection")
    socket.getaddrinfo = deny("getaddrinfo")


def local_names(bella: Path) -> set[str]:
    """Module names the job resolves inside the bundle rather than from an installed distribution."""
    names = set()
    for d in (bella, bella / "jobs", bella / "tools"):
        if d.is_dir():
            names |= {p.stem for p in d.glob("*.py")}
            names |= {p.name for p in d.iterdir() if p.is_dir()}
    return names | set(EVALPACK_MODULES)


def job_modules(bella: Path) -> list[str]:
    """Third-party top-level modules named by import statements in <bella>/*.py and jobs/*.py."""
    found: set[str] = set()
    for p in sorted(bella.glob("*.py")) + sorted(bella.glob("jobs/*.py")):
        for node in ast.walk(ast.parse(p.read_bytes(), filename=p.name)):
            if isinstance(node, ast.Import):
                found |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    skip = set(sys.stdlib_module_names) | set(sys.builtin_module_names) | local_names(bella) | {"__future__"}
    return sorted(found - skip)


def import_all(names: list[str]) -> list[dict]:
    errors = []
    for name in names:
        try:
            importlib.import_module(name)
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # noqa: BLE001 - a failed import is a finding, not a crash
            errors.append({"module": name, "error": type(e).__name__})
    return errors


def read_lock(path: Path) -> dict[str, str]:
    """{name: version} from requirements-bella.txt (install.read_lock without the hashes)."""
    out = {}
    for line in path.read_text().splitlines():
        if m := PIN.match(line.strip()):
            out[verify_image.norm(m.group(1))] = m.group(2)
    return out


def stdlib_dirs() -> list[str]:
    paths = sysconfig.get_paths()
    return list(dict.fromkeys(os.path.realpath(paths[k]) for k in ("stdlib", "platstdlib")))


def is_under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def is_stdlib(path: str, roots: list[str]) -> bool:
    parts = Path(path).parts
    return any(is_under(path, r) for r in roots) and "site-packages" not in parts and "dist-packages" not in parts


def record_file(dist) -> Path | None:
    for f in dist.files or []:
        if f.name == "RECORD" and f.parent.name.endswith(".dist-info"):
            return Path(dist.locate_file(f))
    return None


def file_index(dists: list, resolve: bool) -> dict[str, int]:
    """{file: index into dists}; the first distribution on sys.path that lists a file owns it."""
    index: dict[str, int] = {}
    for i, d in enumerate(dists):
        for f in d.files or []:
            p = str(d.locate_file(f))
            index.setdefault(os.path.realpath(p) if resolve else os.path.normpath(p), i)
    return index


def loaded_distributions(local_roots: list[Path]) -> tuple[list[dict], list[str]]:
    """The distributions owning a file of a loaded module, and modules whose file none owns."""
    dists = list(md.distributions())
    by_norm = file_index(dists, resolve=False)
    by_real: dict[str, int] | None = None
    std = stdlib_dirs()
    # Only the bundle's own module dirs: the uv env's .venv sits under bella/ on the operator host.
    local = {os.path.realpath(d) for r in local_roots for d in (r, r / "jobs", r / "tools")}
    used: dict[int, None] = {}
    unowned = []
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not isinstance(f, str) or not os.path.isabs(f):
            # builtin, frozen, or a module object built at runtime by code that is itself mapped
            # (torch.ops and torch.classes report "_ops.py" and "_classes.py")
            continue
        real = os.path.realpath(f)
        if is_stdlib(real, std) or os.path.dirname(real) in local:
            continue
        i = by_norm.get(os.path.normpath(os.path.abspath(f)))
        if i is None:
            by_real = file_index(dists, resolve=True) if by_real is None else by_real
            i = by_real.get(real)
        if i is None:
            unowned.append(name.split(".")[0])
        else:
            used[i] = None
    out = []
    for i in used:
        d = dists[i]
        rec = record_file(d)
        try:
            sha = verify_image.sha256_file(rec) if rec is not None else None
        except OSError:
            sha = None
        out.append({"name": verify_image.norm(d.metadata["Name"] or ""), "version": d.version, "record_sha256": sha})
    return sorted(out, key=lambda e: (e["name"], e["version"])), sorted(set(unowned))


def classify(dists: list[dict], lock: set[str] | dict, pins: dict[str, str]) -> list[dict]:
    """Each distribution with its class: `lock`, `image` or `unpinned`. Versions are not checked
    here (node_check.py does, against the lock and [packages])."""
    out = []
    for d in dists:
        n = verify_image.norm(d["name"])
        cls = "lock" if n in lock else "image" if n in pins else "unpinned"
        out.append({**d, "name": n, "class": cls})
    return out


def unowned_entries(modules: list[str]) -> list[dict]:
    return [{"name": f"module:{m}", "version": None, "record_sha256": None, "class": "unpinned"} for m in modules]


def observe(bella: Path, sites: list[str], offline: bool) -> dict:
    if offline:
        block_network()
    for s in sites:
        site.addsitedir(s)
    modules = list(dict.fromkeys(job_modules(bella) + REQUIRED))
    errors = import_all(modules)
    dists, unowned = loaded_distributions([bella, BUNDLE])
    return {"modules": modules, "distributions": dists, "unowned": unowned, "import_errors": errors,
            "network": list(NETWORK), "offline": offline}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="block the network before importing")
    ap.add_argument("--json", action="store_true", help="print the observation as JSON")
    ap.add_argument("--site", action="append", default=[], help="site dir to add before importing")
    ap.add_argument("--bella", type=Path, default=BUNDLE, help="tree whose imports form the import set")
    ap.add_argument("--image-toml", type=Path, default=BUNDLE / "image.toml")
    ap.add_argument("--lock", type=Path, default=BUNDLE / "requirements-bella.txt")
    args = ap.parse_args(argv)
    try:
        cfg = verify_image.load(args.image_toml)
        lock = read_lock(args.lock)
    except (verify_image.ConfigError, OSError) as e:
        print(f"import smoke: FAIL {type(e).__name__}: pins unreadable", file=sys.stderr)
        return REFUSED
    obs = observe(args.bella.resolve(), args.site, args.offline)
    entries = classify(obs["distributions"], lock, cfg["packages"]) + unowned_entries(obs["unowned"])
    obs["distributions"] = entries
    unpinned = [e for e in entries if e["class"] == "unpinned"]
    if args.json:
        print(json.dumps(obs, indent=1, sort_keys=True), flush=True)
    else:
        for e in entries:
            print(f"import: {e['name']} {e['version']} {e['class']} record_sha256 {e['record_sha256']}")
        print(f"import smoke: {len(entries)} distributions, {len(unpinned)} unpinned", flush=True)
    for e in unpinned:
        print(f"import smoke: FAIL unpinned {e['name']} {e['version']}: in neither requirements-bella.txt "
              "nor image.toml [packages]", file=sys.stderr)
    for e in obs["import_errors"]:
        print(f"import smoke: FAIL import {e['module']}: {e['error']}", file=sys.stderr)
    if obs["network"]:
        print(f"import smoke: FAIL {len(obs['network'])} network attempt(s) while importing: "
              + ", ".join(sorted(set(obs["network"]))), file=sys.stderr)
    return REFUSED if unpinned or obs["import_errors"] or obs["network"] else 0


if __name__ == "__main__":
    sys.exit(main())
