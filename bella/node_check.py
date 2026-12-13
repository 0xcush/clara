"""R5: record the node's versions and fail closed when they drift from what bella was built for.

    python bella/node_check.py [--dry-run] [--target DIR]
    python -I -B bella/node_check.py --hub-check --target DIR   # launch.py, before key entry

Captures Python, torch, the container's CUDA_VERSION, torch's CUDA build, cuDNN, the driver, the
GPU name, SLURM_JOB_ID and the version of every locked package. Prints them (version strings only),
writes them to $CLARA_OUT/env-summary.txt (cleartext, version strings only) and the full run record
to $CLARA_OUT/node/run-record-<utc>.json.age.

Fails (exit 5) on Python != 3.11.x, torch != 2.11.x, a locked package at another version or
missing from the install record, an installed file that differs from its wheel RECORD, a file in
the session lib no wheel installed (a planted plugin, sitecustomize or .pyc), an image package
shadowed there, a wheel whose sha256 is not in the lock, or an image package (image.toml
[packages]) at another version, without a RECORD, or, once accepted_sha256 is non-empty, with a
RECORD sha256 not in it. Each image package's RECORD sha256 goes into the run record, labelled
trust-on-first-use (heuristic) until it is committed to accepted_sha256.
Then (non-dry runs) the hub smoke and the Requires-Dist guard, both before any key is read on a
real run (launch.py runs session_setup.sh, and so this, before key entry): huggingface_hub, httpx2
and transformers imported in a child with the session lib first on sys.path, the first
huggingface-hub dist-info the locked version and in the lib, huggingface_hub.__file__ in the lib;
and every Requires-Dist (linux, cp311, no extras) of every locked package met by the lib in front
of the image, each unmet one named with the version found (install.unmet_requires).
CUDA_VERSION (12.4.1 runtime measured) and torch.version.cuda (12.8 build) differ on the node by
design; both are recorded, neither fails. --dry-run checks the local uv env and skips the wheel
hash, which only install.py records, the image pins, which the operator host env does not meet, the hub
smoke, the Requires-Dist guard and the import smoke.

Import pins (non-dry runs): tools/import_smoke.py runs under this interpreter (-I, --offline, the
session lib as a site dir) on the job's import set, and every distribution it loaded goes into
the run record as `import_pins`: name, version, class (`lock`: requirements-bella.txt, wheel
sha256; `image`: image.toml [packages]; `unpinned`), the dist-info RECORD sha256 observed here,
and a label: `pinned` for lock, `heuristic / TOFU` for an image package while accepted_sha256 is
empty and for every unpinned one, `heuristic / accepted` or `heuristic / NOT accepted` for an
image package once it is not. While accepted_sha256 is empty (first use) an unpinned distribution
is printed with its version and RECORD sha256 as `unpinned (first use, heuristic)` and the run
goes on; once it is non-empty an unpinned distribution refuses (exit 5), as does any image
package whose RECORD sha256 is not in it (image_check). A failed import or a network attempt
during the imports refuses either way; a --no-record run that already refuses skips the smoke.
The record is encrypted: the observed hashes come back to the operator host only that way, and
`verify_image.py accept --from` turns a decrypted record into the lines to commit. A [packages]
entry in image.toml's cuda_only that is not installed passes while accepted_sha256 is empty, one in
its optional list whenever it is not installed.

With BELLA_IMPORT_PINS naming the job's tmpfs dir (a real directory, ours, mode 0700), a
recording run also writes <dir>/import-pins.json for the launch receipt:

    {"distributions": [{"name": str, "version": str | null, "class": str, "label": str}, ...]}

names, versions, classes and labels only: no hash, no path, no environment value.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

# Before any bella import: run by the image interpreter with -I it would write bytecode next to the bundle and the
# session lib (a file no wheel installed).
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import install  # noqa: E402
import jobenv  # noqa: E402

sys.path.insert(0, str(HERE / "tools"))
import import_smoke  # noqa: E402
import verify_image  # noqa: E402

LONG_JOB = False
IMAGE_TOML = HERE / "image.toml"
PYTHON_SERIES = "3.11."
TORCH_SERIES = "2.11."
# Written by session_setup.sh next to the wheels; nothing else may sit in the session lib.
IMAGE_PTH = "_bella_image.pth"
PTH_LINE = re.compile(r"^import site; site\.addsitedir\('[^'\\\n]*'\)$")
# session_setup.sh records the venv it built here (gate.py seal-venv): the image interpreter's site
# dirs the .pth may name, and every path outside site-packages with its link target or sha256.
VENV_RECORD = "bella-venv.json"
SITE_REL = "lib/python3.11/site-packages"
PYVENV_KEYS = {"home", "include-system-site-packages", "version", "executable", "command"}
# Never an image site dir: anything we, or code running as us, can write to at will.
SCRATCH_ROOTS = ("/tmp", "/var/tmp", "/dev/shm")
SCRIPT_ENTRY = re.compile(r"\.\./\.\./bin/[^/\\.][^/\\]*")
SESSION_VENV_LINE = re.compile(r'^session_venv = "([^"]*)"$')
# install.PROTECTED as module names. huggingface_hub is the lock's now (install.PROTECTED says why).
PROTECTED_IMPORTS = {"torch", "transformers", "accelerate", "datasets", "evaluate", "numpy", "tokenizers",
                     "safetensors", "triton"}
REPORTED = ["torch", "transformers", "accelerate", "datasets", "numpy", "safetensors", "tokenizers"]
# The hub smoke: these imported under this interpreter with the session lib first on sys.path, before any key is
# read. huggingface-hub must then be the lock's, from the lib: transformers reads its version from the first
# dist-info, so a stale one ahead of ours fails here too.
HUB_SMOKE_MODULES = ("huggingface_hub", "httpx2", "transformers")
HUB_DIST, HUB_MODULE = "huggingface-hub", "huggingface_hub"
HUB_SMOKE_TIMEOUT_S = 300
HUB_SMOKE = r"""
import json, os, site, sys
from importlib import metadata
target, mods = sys.argv[1], json.loads(sys.argv[2])
if target:
    site.addsitedir(target)
    if target in sys.path:
        sys.path.remove(target)
    sys.path.insert(0, target)
out = {"errors": []}
for m in mods:
    try:
        __import__(m)
    except BaseException as e:  # noqa: BLE001 - a failed import is the finding
        out["errors"].append([m, type(e).__name__])
d = next(iter(metadata.distributions(name=sys.argv[3])), None)
out["version"] = d.version if d is not None else None
out["dist_site"] = os.path.realpath(str(d.locate_file(""))) if d is not None else None
f = getattr(sys.modules.get(sys.argv[4]), "__file__", None)
out["file"] = os.path.realpath(f) if isinstance(f, str) else None
print(json.dumps(out))
"""
SMOKE = HERE / "tools" / "import_smoke.py"
SMOKE_TIMEOUT_S = 600
IMPORT_PINS = jobenv.IMPORT_PINS_FILE
LABEL_PINNED, LABEL_TOFU = "pinned", "heuristic / TOFU"
UNPINNED_TOFU = "unpinned (first use, heuristic)"
# Kept out of the smoke's environment: it needs none of them to import.
SECRET_ENV = re.compile(r"TOKEN|KEY|SECRET|PASSW|CREDENTIAL", re.I)


def setup_determinism(seed: int) -> dict:
    """Every job calls this before building a model. CUBLAS_WORKSPACE_CONFIG must be set before
    CUDA initialises; env.sh exports it, this is the fallback."""
    import numpy as np
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return {"seed": seed, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": False, "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")}


def nvidia_smi() -> dict:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return {"driver": None, "gpu": None}
    if r.returncode or not r.stdout.strip():
        return {"driver": None, "gpu": None}
    driver, _, gpu = r.stdout.splitlines()[0].partition(",")
    return {"driver": driver.strip(), "gpu": gpu.strip()}


def observe(target: Path | None) -> dict:
    import torch

    path = [str(target)] if target else None
    pins = install.read_pins()
    obs = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": os.environ.get("CUDA_VERSION"),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        **nvidia_smi(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID") or "none",
        "locked": {n: install.installed_version(n, path) for n in pins},
        "image": {n: install.installed_version(n) for n in REPORTED},
        "image_python": image_python(),
    }
    return obs


def image_python() -> dict:
    """The binary this interpreter runs (a venv's python resolves to the image's), for accept."""
    real = os.path.realpath(sys.executable)
    try:
        return {"realpath": real, "sha256": verify_image.sha256_file(Path(real))}
    except OSError:
        return {"realpath": real, "sha256": None}


def record_file(dist) -> Path | None:
    """The dist-info RECORD a wheel install lists as its own last entry."""
    for f in dist.files or []:
        if f.name == "RECORD" and f.parent.name.endswith(".dist-info"):
            return Path(dist.locate_file(f))
    return None


def image_packages(pins: dict[str, str], accepted: list[str], path: list[str] | None = None) -> dict[str, dict]:
    """Version and RECORD sha256 of each image.toml package as this interpreter imports it."""
    out = {}
    for name in pins:
        dist = install.find_dist(name, path)
        rec = record_file(dist) if dist is not None else None
        try:
            sha = verify_image.sha256_file(rec) if rec is not None else None
        except OSError:
            sha = None
        err = "not installed" if dist is None else None if sha else "no readable RECORD in its dist-info"
        out[name] = {"version": dist.version if dist is not None else None, "record_sha256": sha,
                     "trust": verify_image.trust(sha, accepted), "error": err}
    return out


def image_check(obs: dict, dry_run: bool, toml: Path = IMAGE_TOML, path: list[str] | None = None) -> list[str]:
    """Record the image packages in obs; outside a dry run, hold them to image.toml. A malformed
    image.toml fails either way."""
    try:
        cfg = verify_image.load(toml)
    except verify_image.ConfigError as e:
        obs["image_packages"] = {}
        return [str(e)]
    pins, accepted = cfg["packages"], cfg["accepted_sha256"]
    obs["image_packages"] = image_packages(pins, accepted, path)
    # Label from the observed hashes, not from the list being non-empty.
    trusts = {p["trust"] for p in obs["image_packages"].values()}
    obs["image_trust"] = (verify_image.TOFU if not accepted else
                          verify_image.PINNED if trusts <= {verify_image.PINNED} else "NOT in accepted_sha256")
    return [] if dry_run else verify_image.package_problems(obs["image_packages"], pins, accepted, cfg["cuda_only"],
                                                                   cfg["optional"])


def run_smoke(target: Path | None, toml: Path, extra: tuple[str, ...] = ()) -> dict:
    """import_smoke.py under this interpreter, as the job's imports would run."""
    cmd = [sys.executable, "-I", "-B", str(SMOKE), "--offline", "--json", "--image-toml", str(toml), *extra]
    if target:
        cmd += ["--site", str(target)]
    env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=SMOKE_TIMEOUT_S, env=env, cwd="/")
    try:
        res = json.loads(r.stdout)
    except ValueError:
        res = None
    if not isinstance(res, dict) or not isinstance(res.get("distributions"), list):
        raise RuntimeError(f"import smoke exited {r.returncode} without a result")
    return res


def import_label(entry: dict, accepted: list[str]) -> str:
    if entry["class"] == "lock":
        return LABEL_PINNED
    if entry["class"] == "unpinned" or not accepted:
        return LABEL_TOFU
    return "heuristic / accepted" if entry.get("record_sha256") in accepted else "heuristic / NOT accepted"


def import_check(obs: dict, dry_run: bool, toml: Path = IMAGE_TOML, target: Path | None = None,
                 lock: dict | None = None) -> list[str]:
    """Run the import smoke, record what the job loads in obs["import_pins"] and refuse per the
    trust model in the module docstring. Skipped on a dry run."""
    if dry_run:
        return []
    try:
        cfg = verify_image.load(toml)
    except verify_image.ConfigError:
        obs["import_pins"] = []
        return []  # image_check reports it
    lock = install.read_lock() if lock is None else lock
    try:
        res = run_smoke(target, toml)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
        obs["import_pins"] = []
        return [f"import smoke: {type(e).__name__}: {e}"]
    raw = [{k: d.get(k) for k in ("name", "version", "record_sha256")} for d in res["distributions"]
           if not str(d.get("name", "")).startswith("module:")]
    entries = import_smoke.classify(raw, lock, cfg["packages"]) + import_smoke.unowned_entries(res.get("unowned", []))
    accepted = cfg["accepted_sha256"]
    for e in entries:
        e["label"] = import_label(e, accepted)
    obs["import_pins"], obs["import_tofu"] = entries, not accepted
    problems = [f"import smoke: import {e['module']} failed ({e['error']})" for e in res.get("import_errors", [])]
    if res.get("network"):
        problems.append(f"import smoke: {len(res['network'])} network attempt(s) while importing offline")
    for e in entries:
        if e["class"] == "unpinned" and accepted:
            problems.append(f"{e['name']} {e['version']}: imported by the job, in neither requirements-bella.txt "
                            "nor image.toml [packages]")
    return problems


def import_summary(obs: dict) -> list[str]:
    pins = obs.get("import_pins")
    if pins is None:
        return [f"node: import pins not checked ({obs.get('import_skipped', 'dry run')})"]
    n = {c: sum(e["class"] == c for e in pins) for c in import_smoke.CLASSES}
    lines = [f"node: import pins: {len(pins)} distributions, {n['lock']} lock, {n['image']} image, "
             f"{n['unpinned']} unpinned"]
    if obs.get("import_tofu"):
        lines += [f"node: import {e['name']} {e['version']} record_sha256 {e['record_sha256']} {UNPINNED_TOFU}"
                  for e in pins if e["class"] == "unpinned"]
    return lines


def write_import_pins(obs: dict, env: dict[str, str]) -> Path | None:
    """<BELLA_IMPORT_PINS>/import-pins.json for the launch receipt; format in the module docstring."""
    d = env.get(jobenv.IMPORT_PINS_ENV)
    if not d or obs.get("import_pins") is None:
        return None
    from crypto import private_dir

    dest = private_dir(Path(d), create=False) / IMPORT_PINS
    doc = {"distributions": [{k: e[k] for k in ("name", "version", "class", "label")} for e in obs["import_pins"]]}
    tmp = dest.with_name(f".{IMPORT_PINS}.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, dest)
    return dest


def script_entry(rel) -> bool:
    """A console script pip --target listed as ../../bin/NAME: install.py removes <target>/bin after each package,
    so the entry names nothing; any other path outside the lib is still checked (and fails)."""
    return SCRIPT_ENTRY.fullmatch(str(rel)) is not None


def record_hash_ok(dist, rel) -> bool | None:
    if rel.hash is None:
        return None
    algo, want = rel.hash.mode, rel.hash.value
    try:
        data = Path(dist.locate_file(rel)).read_bytes()
    except OSError:
        return False
    got = base64.urlsafe_b64encode(hashlib.new(algo, data).digest()).rstrip(b"=").decode()
    return got == want


def pth_lines(sites: list[str]) -> list[str]:
    return [f"import site; site.addsitedir({p!r})" for p in sites]


def venv_tree(venv: Path) -> dict[str, str]:
    """{path: 'dir' | 'link:<target>' | 'file:<sha256>'} for the venv outside its site-packages."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(venv, followlinks=False):
        d = Path(dirpath)
        for n in dirnames + filenames:
            p = d / n
            rel = p.relative_to(venv).as_posix()
            if rel == VENV_RECORD or rel == SITE_REL or rel.startswith(SITE_REL + "/"):
                continue
            if p.is_symlink():
                out[rel] = f"link:{os.readlink(p)}"
            elif p.is_dir():
                out[rel] = "dir"
            else:
                out[rel] = f"file:{hashlib.sha256(p.read_bytes()).hexdigest()}"
        dirnames[:] = [n for n in dirnames if (d / n).relative_to(venv).as_posix() != SITE_REL]
    return out


def read_pyvenv(venv: Path) -> dict[str, str]:
    cfg = {}
    for ln in (venv / "pyvenv.cfg").read_text().splitlines():
        if ln.strip():
            k, sep, v = ln.partition("=")
            if not sep:
                raise ValueError(f"pyvenv.cfg line without '=': {ln[:40]!r}")
            cfg[k.strip()] = v.strip()
    return cfg


def pyvenv_problems(cfg: dict[str, str]) -> list[str]:
    problems = [f"pyvenv.cfg: unexpected key {k}" for k in sorted(set(cfg) - PYVENV_KEYS)]
    if cfg.get("include-system-site-packages") != "false":
        problems.append("pyvenv.cfg: include-system-site-packages must be false")
    if not cfg.get("version", "").startswith(PYTHON_SERIES):
        problems.append(f"pyvenv.cfg: version {cfg.get('version')!r}, need {PYTHON_SERIES}x")
    if not os.path.isabs(cfg.get("home", "")):
        problems.append("pyvenv.cfg: home is not an absolute path")
    return problems


def image_session_venv(toml: Path = IMAGE_TOML) -> str | None:
    """image.toml's session_venv read the way run.sh reads it: the last `session_venv = "..."` line."""
    found = None
    try:
        text = Path(toml).read_text()
    except (OSError, UnicodeDecodeError):
        return None
    for ln in text.splitlines():
        m = SESSION_VENV_LINE.match(ln)
        if m:
            found = m.group(1)
    return found or None


def in_session_venv(p: str, session_venv: str | None) -> bool:
    """p is a dir inside image.toml's session_venv as configured. Neither path may pass through a symlink:
    a link elsewhere that resolves into the venv, or a session_venv that is itself a link, is not it."""
    if not session_venv or not os.path.isabs(session_venv) or not os.path.isabs(p):
        return False
    sv = os.path.normpath(session_venv)
    if os.path.realpath(sv) != sv or not os.path.isdir(sv):
        return False
    norm = os.path.normpath(p)
    return norm.startswith(sv + "/") and os.path.realpath(p) == norm


def site_dir_problems(sites: list[str], venv: Path, session_venv: str | None = None) -> list[str]:
    """The image's site dirs are never ours to write: not under the venv's cache dir, and under a scratch
    root only inside the image's own session venv (image.toml session_venv; /tmp/venv-sesion on the node)."""
    problems = []
    cache = os.path.realpath(venv.parent)
    for p in sites:
        real = os.path.realpath(p)
        if not os.path.isabs(p) or not os.path.isdir(p) or not p.endswith(("site-packages", "dist-packages")):
            problems.append(f"image site dir {p!r}: not an absolute site-packages directory")
        elif real == cache or real.startswith(cache + "/"):
            problems.append(f"image site dir {p!r}: under {cache}, not the image's")
        elif any(real == r or real.startswith(r + "/") for r in SCRATCH_ROOTS) and not in_session_venv(p, session_venv):
            problems.append(f"image site dir {p!r}: under a scratch dir and not inside image.toml's session_venv "
                            f"{session_venv!r}")
    return problems


def interpreter_id(path: str) -> dict[str, str]:
    """The image interpreter as recorded: the path it is run by, its realpath and that file's sha256."""
    real = os.path.realpath(path)
    return {"path": path, "realpath": real, "sha256": hashlib.sha256(Path(real).read_bytes()).hexdigest()}


def seal_venv(venv: Path, sites: list[str], image_python: str, session_venv: str | None = None) -> list[str]:
    """Write the .pth reaching the image's site dirs and the venv record (session_setup.sh only)."""
    venv = Path(venv)
    problems = site_dir_problems(sites, venv, session_venv) + pyvenv_problems(read_pyvenv(venv))
    if not os.path.isabs(image_python) or not os.path.isfile(image_python):
        problems.append(f"image interpreter {image_python!r}: not an absolute path to a file")
    if problems:
        return problems
    (venv / SITE_REL / IMAGE_PTH).write_text("".join(ln + "\n" for ln in pth_lines(sites)))
    rec = {"image_sites": sites, "image_python": interpreter_id(image_python), "tree": venv_tree(venv)}
    (venv / VENV_RECORD).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return []


def venv_problems(venv: Path, image_python: str | None = None, session_venv: str | None = None) -> list[str]:
    """The venv is the one session_setup.sh recorded: same tree outside site-packages (pyvenv.cfg,
    bin/ and its interpreter links included), a pyvenv.cfg for 3.11 without system site-packages,
    a .pth naming exactly the recorded image site dirs, and bin/python resolving to the recorded
    image interpreter binary, unchanged. With image_python (image.toml), the record must name it."""
    venv = Path(venv)
    rp = venv / VENV_RECORD
    try:
        if rp.is_symlink():
            raise ValueError("a symlink")
        rec = json.loads(rp.read_text())
        sites, tree = rec["image_sites"], rec["tree"]
        if not (isinstance(sites, list) and all(isinstance(p, str) for p in sites) and isinstance(tree, dict)):
            raise TypeError("image_sites must be a list of paths, tree a mapping")
        cfg = read_pyvenv(venv)
    except (OSError, ValueError, KeyError, TypeError, UnicodeDecodeError) as e:
        return [f"{venv}: no usable venv record or pyvenv.cfg ({type(e).__name__}: {e}); run session_setup.sh"]
    problems = pyvenv_problems(cfg) + site_dir_problems(sites, venv, session_venv)
    img = rec.get("image_python")
    if not isinstance(img, dict) or not all(isinstance(img.get(k), str) for k in ("path", "realpath", "sha256")):
        problems.append(f"{rp}: no image interpreter recorded; run session_setup.sh")
    else:
        if image_python is not None and img["path"] != image_python:
            problems.append(f"{rp}: venv built from {img['path']}, image.toml pins {image_python}")
        try:
            now_img = interpreter_id(img["path"])
        except OSError as e:
            now_img = {"path": img["path"], "realpath": f"unreadable ({e.strerror})", "sha256": ""}
        if now_img != img:
            problems.append(f"image interpreter {img['path']}: differs from the venv record")
        for name in ("python", "python3", "python3.11"):
            exe = venv / "bin" / name
            if os.path.lexists(exe) and os.path.realpath(exe) != img["realpath"]:
                problems.append(f"{exe}: resolves to {os.path.realpath(exe)}, not the recorded image interpreter")
    now = venv_tree(venv)
    for rel in sorted(now.keys() | tree.keys()):
        if now.get(rel) != tree.get(rel):
            what = "missing" if rel not in now else "not in the record" if rel not in tree else "changed"
            problems.append(f"{venv / rel}: {what} since session_setup.sh built the venv")
    pth = venv / SITE_REL / IMAGE_PTH
    try:
        lines = pth.read_text().splitlines() if not pth.is_symlink() else None
    except OSError:
        lines = None
    if lines != pth_lines(sites):
        problems.append(f"{pth}: does not name exactly the recorded image site dirs")
    return problems


def site_problems(target: Path, lock: dict | None = None) -> list[str]:
    """Every distribution in the session lib is a locked one at its locked version, every file came
    from a wheel's RECORD (hash intact) or is one of ours; no link, no image package shadowed. A
    planted dist-info with a self-consistent RECORD is not in the lock, so it fails too."""
    target = Path(target)
    lock = install.read_lock() if lock is None else lock
    if not target.is_dir():
        return [f"{target}: no session lib; run session_setup.sh"]
    import importlib.metadata as md

    problems, listed = [], set()
    for d in md.distributions(path=[str(target)]):
        name = install.norm(d.metadata["Name"] or "")
        if name in install.PROTECTED:
            problems.append(f"{target}: shadows image package {name}")
        elif name not in lock:
            problems.append(f"{target}: {name} {d.version} is not in the lock")
        elif d.version != lock[name][0]:
            problems.append(f"{target}: {name} {d.version} installed, {lock[name][0]} locked")
        for f in d.files or []:
            if script_entry(f):
                continue
            listed.add(os.path.normpath(str(d.locate_file(f))))
            if record_hash_ok(d, f) is False:
                problems.append(f"{name}: {f} differs from the wheel RECORD")
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        for n in dirnames + filenames:
            p = Path(dirpath) / n
            if p.is_symlink():
                problems.append(f"{p}: symlink in the session lib")
            elif p.parent == target and (p.name.split("-")[0].removesuffix(".py") in PROTECTED_IMPORTS):
                problems.append(f"{p}: shadows an image package")
        for n in filenames:
            p = Path(dirpath) / n
            if p.is_symlink() or os.path.normpath(str(p)) in listed:
                continue
            if p.parent == target and n == install.RECORD_NAME:
                continue
            if p.parent == target and n == IMAGE_PTH:
                lines = p.read_text().splitlines()
                if lines and all(PTH_LINE.match(ln) for ln in lines):
                    continue
                problems.append(f"{p}: unexpected content")
                continue
            problems.append(f"{p}: in the session lib but in no wheel RECORD")
    return problems


def check(obs: dict, target: Path | None, dry_run: bool, lock: dict | None = None) -> list[str]:
    lock = install.read_lock() if lock is None else lock
    problems = []
    if not obs["python"].startswith(PYTHON_SERIES):
        problems.append(f"python {obs['python']}, need {PYTHON_SERIES}x")
    if not obs["torch"].startswith(TORCH_SERIES):
        problems.append(f"torch {obs['torch']}, need {TORCH_SERIES}x (never reinstall torch on the node)")
    path = [str(target)] if target else None
    record = {}
    if not dry_run:
        rp = Path(target) / install.RECORD_NAME if target else None
        if rp is None or not rp.exists():
            problems.append(f"no install record in {target}: run session_setup.sh")
        else:
            try:
                data = json.loads(rp.read_text())
            except (ValueError, UnicodeDecodeError):
                data = None
            pkgs = (data.get("packages") or {}) if isinstance(data, dict) else None
            if not isinstance(pkgs, dict) or not all(isinstance(v, dict) for v in pkgs.values()):
                problems.append(f"{rp}: malformed install record, expected {{\"packages\": {{name: {{...}}}}}}")
            elif not pkgs:
                problems.append(f"{rp}: install record lists no packages")
            else:
                record = pkgs
        problems += site_problems(target, lock) if target else []
    for name, (version, hashes) in lock.items():
        dist = install.find_dist(name, path)
        if dist is None:
            problems.append(f"{name}: not installed")
            continue
        if dist.version != version:
            problems.append(f"{name}: {dist.version} installed, {version} locked")
        bad = [str(f) for f in dist.files or [] if not script_entry(f) and record_hash_ok(dist, f) is False]
        if bad:
            problems.append(f"{name}: installed files differ from the wheel RECORD: {bad[:5]}")
        if not dry_run:
            sha = record.get(name, {}).get("sha256")
            if sha not in hashes:
                problems.append(f"{name}: wheel sha256 {sha} not in the lock")
    return problems


# The Requires-Dist fallback runs exactly when packaging is missing, so it parses PEP 508 itself: the name ends at the
# first character a name cannot hold, the marker follows the first `;` (for `name @ url`, the first `;` after
# whitespace, since a URL may hold one).
REQ_NAME = re.compile(r"\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")
MARKER_TOKEN = re.compile(r"""\s*(?:'([^']*)'|"([^"]*)"|(===|==|!=|<=|>=|~=|<|>|\(|\))|([A-Za-z_][A-Za-z0-9_.]*))""")
VERSION_VARS = {"python_version", "python_full_version", "implementation_version", "platform_release"}
RELEASE = re.compile(r"\d+(?:\.\d+)*")


def requirement_needs(req: str, dist: str) -> bool:
    """Whether Requires-Dist `req` names `dist` (PEP 503 names) and its marker holds on the node (install.NODE_MARKERS,
    no extras). A marker this parser cannot read counts as holding: the refusal then names a candidate rather than
    no one."""
    m = REQ_NAME.match(req)
    if m is None or install.norm(m.group(1)) != install.norm(dist):
        return False
    rest = req[m.end():]
    marker = re.split(r"\s;", rest, maxsplit=1) if rest.lstrip().startswith("@") else rest.split(";", 1)
    if len(marker) < 2 or not marker[1].strip():
        return True
    try:
        return marker_holds(marker[1], install.NODE_MARKERS)
    except ValueError:
        return True


def marker_holds(marker: str, env: dict) -> bool:
    """A PEP 508 environment marker evaluated against `env`: and/or/parentheses, version comparisons on the version
    variables (release segments, `==X.*`, `~=`), string comparisons and `in`/`not in` otherwise. ValueError on
    anything else."""
    toks, pos = [], 0
    while marker[pos:].strip():
        m = MARKER_TOKEN.match(marker, pos)
        if m is None:
            raise ValueError(f"marker: cannot read {marker[pos:]!r}")
        s1, s2, op, word = m.groups()
        toks.append(("str", s1 if s1 is not None else s2) if op is None and word is None else
                    ("op", op) if op is not None else ("word", word))
        pos = m.end()
    i = 0

    def take(kind=None, val=None):
        nonlocal i
        if i >= len(toks) or (kind and toks[i][0] != kind) or (val and toks[i][1] != val):
            raise ValueError(f"marker: unexpected {toks[i] if i < len(toks) else 'end'} in {marker!r}")
        i += 1
        return toks[i - 1]

    def peek(val):
        return i < len(toks) and toks[i][1] == val and toks[i][0] in ("word", "op")

    def value():
        kind, v = take()
        if kind == "str":
            return v, None
        if kind != "word" or v not in env:
            raise ValueError(f"marker: unknown variable {v!r}")
        return env[v], v

    def atom():
        if peek("("):
            take("op", "(")
            r = either()
            take("op", ")")
            return r
        (lhs, lvar) = value()
        if peek("not"):
            take("word", "not")
            take("word", "in")
            op = "not in"
        elif peek("in"):
            take("word", "in")
            op = "in"
        else:
            op = take("op")[1]
            if op in ("(", ")"):
                raise ValueError(f"marker: no operator in {marker!r}")
        rhs, rvar = value()
        return compare(lhs, op, rhs, lvar or rvar)

    def both():
        r = atom()
        while peek("and"):
            take("word", "and")
            r = atom() and r
        return r

    def either():
        r = both()
        while peek("or"):
            take("word", "or")
            r = both() or r
        return r

    out = either()
    if i != len(toks):
        raise ValueError(f"marker: trailing {toks[i]} in {marker!r}")
    return out


def compare(lhs: str, op: str, rhs: str, var: str | None) -> bool:
    if op == "in":
        return lhs in rhs
    if op == "not in":
        return lhs not in rhs
    if op == "===":
        return lhs == rhs
    if var == "extra":
        lhs, rhs = install.norm(lhs), install.norm(rhs)
    if var in VERSION_VARS and RELEASE.fullmatch(lhs) and (RELEASE.fullmatch(rhs) or re.fullmatch(
            r"\d+(?:\.\d+)*\.\*", rhs) and op in ("==", "!=")):
        a = [int(x) for x in lhs.split(".")]
        if rhs.endswith(".*"):
            b = [int(x) for x in rhs[:-2].split(".")]
            same = (a + [0] * len(b))[:len(b)] == b
            return same if op == "==" else not same
        b = [int(x) for x in rhs.split(".")]
        n = max(len(a), len(b))
        a, b = a + [0] * (n - len(a)), b + [0] * (n - len(b))
        if op == "~=":
            k = len(rhs.split(".")) - 1
            if k < 1:
                raise ValueError(f"marker: ~={rhs} needs two release segments")
            return a >= b and a[:k] == b[:k]
        return {"==": a == b, "!=": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]
    if op in ("==", "!="):
        return (lhs == rhs) == (op == "==")
    raise ValueError(f"marker: {op} on non-version values {lhs!r}, {rhs!r}")


def requires_problems(lock: dict, target: Path | None, path: list[str] | None = None) -> list[str]:
    """Every Requires-Dist (linux, cp311, no extras) of every locked package, met by the session lib in front of the
    image's site-packages: one line naming the package, the requirement and what was found, so a drift is refused
    here rather than met as an ImportError after the job key is in place."""
    try:
        unmet = install.unmet_requires(list(lock), str(target) if target else None, path)
    except ImportError as e:
        # The guard parses requirements with the image's packaging: without the image it cannot run, so it refuses
        # naming who needs the missing module rather than dying on a traceback the cell does not tag.
        need = (e.name or "packaging").split(".")[0]
        here = ([str(target)] if target else []) + list(sys.path if path is None else path)
        who = [f"{install.norm(n)} {d.version}" for n in lock if (d := install.find_dist(n, here)) is not None
               and any(requirement_needs(r, need) for r in d.requires or [])]
        return [f"{w} requires {need}: not installed (the Requires-Dist guard needs it)" for w in who] or \
            [f"Requires-Dist guard: {need} not installed, nothing checked"]
    out = []
    for name, version, req, have in unmet:
        out.append(f"{name} {version} requires {req}: " + (f"{have} installed" if have else "not installed"))
    return out


def hub_smoke(target: Path | None, lock: dict | None = None, python: str = sys.executable,
              modules=HUB_SMOKE_MODULES, timeout: float = HUB_SMOKE_TIMEOUT_S) -> list[str]:
    """Import HUB_SMOKE_MODULES in a child of `python` (-I -B, offline, no secret in its environment) with the session
    lib first on sys.path; refuse unless each imports, the first huggingface-hub dist-info is the locked version, and
    both it and huggingface_hub.__file__ sit in the session lib. Public code only: safe before any decrypt."""
    lock = install.read_lock() if lock is None else lock
    want = (lock.get(HUB_DIST) or (None,))[0]
    if target is None or want is None:
        return [f"hub import smoke: no session lib or no {HUB_DIST} in the lock"]
    env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
    env.update({k: "1" for k in import_smoke.OFFLINE_ENV})
    cmd = [python, "-I", "-B", "-c", HUB_SMOKE, str(target), json.dumps(list(modules)), HUB_DIST, HUB_MODULE]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd="/")
        res = json.loads(r.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return [f"hub import smoke: no answer in {timeout:g} s"]
    except (OSError, ValueError, IndexError):
        return ["hub import smoke: the child gave no result"]
    lib = os.path.realpath(target)
    problems = [f"hub import smoke: import {m} failed ({e})" for m, e in res.get("errors", [])]
    if res.get("version") != want:
        problems.append(f"hub import smoke: {HUB_DIST} {res.get('version')} is the first on sys.path, {want} locked")
    if not res.get("dist_site") or not in_lib(res["dist_site"], lib):
        problems.append(f"hub import smoke: the first {HUB_DIST} dist-info is not in the session lib")
    if not res.get("file") or not in_lib(res["file"], lib):
        problems.append(f"hub import smoke: {HUB_MODULE} imported from outside the session lib")
    return problems


HUB_CHECK_OK = "node: hub check passed: session lib at the lock, hub smoke and Requires-Dist guard clean"
HUB_CHECK_TAG = "hub-check"


def hub_check(target: Path | None, lock: dict | None = None) -> list[str]:
    """launch.py's check before any key entry, on every real start, the venv just built or not (a failed install
    leaves the venv's python behind): the session lib holds exactly the lock (site_problems: versions, RECORD hashes,
    nothing planted, so a stale dist-info put in beside ours is refused), every locked distribution is the first of
    its name, then the hub smoke and the Requires-Dist guard. No torch import, no record: safe to run every time."""
    lock = install.read_lock() if lock is None else lock
    if target is None or not Path(target).is_dir():
        return [f"{target}: no session lib; run session_setup.sh"]
    problems = site_problems(Path(target), lock)
    for name, (version, _) in lock.items():
        have = install.installed_version(name, [str(target)])
        if have is None:
            problems.append(f"{name}: not installed")
        elif have != version:
            problems.append(f"{name}: {have} installed, {version} locked")
    return problems + hub_smoke(target, lock) + requires_problems(lock, target)


def in_lib(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def refuse_tag(problems: list[str]) -> str:
    """The refusal tag (heartbeat.EXIT_REASONS) for the first problem: launch.py's exit line names its kind."""
    p = problems[0]
    if p.startswith("python "):
        return "node-python"
    if p.startswith("torch "):
        return "node-torch"
    if "import smoke" in p or "imported by the job" in p or "import pins" in p or IMPORT_PINS in p:
        return "node-imports"
    if "image.toml" in p or "accepted_sha256" in p or p.startswith("image "):
        return "node-image"
    if "session_setup.sh" in p or "pyvenv.cfg" in p or "session lib" in p or "venv" in p or IMAGE_PTH in p:
        return "node-venv"
    return "node-packages"


def env_summary(obs: dict) -> str:
    lines = [f"{k}: {obs[k]}" for k in ("python", "torch", "cuda_runtime", "torch_cuda", "cudnn", "driver", "gpu")]
    lines += [f"locked {n}: {v}" for n, v in obs["locked"].items()]
    lines += [f"image {n}: {v}" for n, v in obs["image"].items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--target", type=Path, default=None, help="session lib, default $PYLIB")
    ap.add_argument("--seed", type=int, default=int(os.environ.get("CLARA_SEED", 1234)))
    ap.add_argument("--no-record", action="store_true", help="check only, write nothing")
    ap.add_argument("--hub-check", action="store_true", help="only the session lib, hub smoke and Requires-Dist guard "
                    "(launch.py, before key entry)")
    args = ap.parse_args(argv)
    if args.hub_check:
        target = args.target or (Path(os.environ["PYLIB"]) if os.environ.get("PYLIB") else None)
        problems = hub_check(target)
        if not problems:
            print(HUB_CHECK_OK, flush=True)
        # Its own tag: the cell names this check, not the full node_check's kind of first problem.
        return fail_closed(problems, HUB_CHECK_TAG)
    target = None if args.dry_run else (args.target or (Path(os.environ["PYLIB"]) if os.environ.get("PYLIB") else None))
    obs = observe(target)
    obs["determinism"] = setup_determinism(args.seed)
    print(f"node: SLURM_JOB_ID={obs['slurm_job_id']} python {obs['python']} torch {obs['torch']} "
          f"CUDA_VERSION {obs['cuda_runtime']} torch.version.cuda {obs['torch_cuda']} cudnn {obs['cudnn']} "
          f"driver {obs['driver']} gpu {obs['gpu']}", flush=True)
    print("node: locked " + ", ".join(f"{n} {v}" for n, v in obs["locked"].items()), flush=True)
    problems = check(obs, target, args.dry_run) + image_check(obs, args.dry_run, IMAGE_TOML)
    if not args.dry_run:
        # After the session install and before any key is read (session_setup.sh runs first in launch.py): the hub
        # stack imports from the lib, then every locked package's Requires-Dist is met.
        problems += hub_smoke(target) + requires_problems(install.read_lock(), target)
    print("node: image " + ", ".join(f"{n} {p['version']}" for n, p in obs["image_packages"].items())
          + f"; RECORD sha256 {obs.get('image_trust', 'not checked')}", flush=True)
    if problems and args.no_record:
        # The verdict is already refuse and nothing is recorded: the smoke's evidence would be lost.
        obs["import_skipped"] = "already refusing"
    else:
        problems += import_check(obs, args.dry_run, IMAGE_TOML, target)
    print("\n".join(import_summary(obs)), flush=True)
    obs["problems"] = problems
    if not args.no_record:
        try:
            write_import_pins(obs, dict(os.environ))
        except Exception as e:  # noqa: BLE001 - the receipt must not seal without it
            problems.append(f"{IMPORT_PINS}: not written ({type(e).__name__}: {e})")
    if not args.no_record and os.environ.get("CLARA_OUT"):
        from crypto import Vault

        out = Path(os.environ["CLARA_OUT"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "env-summary.txt").write_text(env_summary(obs))
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        Vault(out).write_text(f"node/run-record-{stamp}.json.age", json.dumps(obs, indent=1, default=str) + "\n")
    return fail_closed(problems)


def fail_closed(problems: list[str], tag: str | None = None) -> int:
    """Every refusal of main(), the full check and --hub-check alike: one FAIL line per problem, then the refusing line
    tagged `tag` (--hub-check: hub-check) or refuse_tag(problems) (node-venv, node-packages, node-imports, ...), all
    heartbeat.EXIT_REASONS rows; exit 5, or 0 when there is none."""
    for p in problems:
        print(f"node: FAIL {p}", file=sys.stderr)
    if problems:
        print(f"node: refusing to run (fail closed) (refuse:{tag or refuse_tag(problems)})", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
