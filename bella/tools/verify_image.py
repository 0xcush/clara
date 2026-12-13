"""Node side: identify the image interpreter and the packages the job takes from it.

    python3 -I -S bella/tools/verify_image.py [--image-toml FILE] [--python PY] [--work-dir DIR ...]
    python3 bella/tools/verify_image.py accept --from DECRYPTED_RUN_RECORD   # on the operator host
    python bella/tools/verify_image.py owner-resume LOG.age UID SHA256         # run.sh, a resume on the node

Resolves the base interpreter from image.toml's session_venv by venv_base (pyvenv.cfg `executable`,
else home/python<version>, else home/python3, then realpath), prints its path, version and sha256,
then the job interpreter (--python, default $session_venv/bin/python), its sys.prefix, and each
[packages] entry's installed version and the sha256 of its dist-info RECORD file as that job
interpreter imports them: the image packages are not in the base tree, the session venv reaches
them through _bella_image.pth. Exits 5 on a version
that does not match image.toml, a base binary or its directory we can write to, any of them under
$HOME, $CLARA_SYNC_ROOT, a --work-dir or the bundle, a job interpreter that is not that binary
(see below), a package missing from the job interpreter, or, when accepted_sha256 is non-empty,
any printed hash not in it. With accepted_sha256 empty the hashes are printed as
trust-on-first-use (heuristic) and the exit is 0: committing them is what pins them. A
[packages] entry also named in `cuda_only` (listed from torch's metadata, never observed) that
the job interpreter lacks is reported, not refused, until accepted_sha256 is non-empty. One in
`optional` (imported only when installed) may be absent at any time; present, it is held to its
pin like any other. What requirements-bella.txt locks (the hub stack among it) is not an image
package and is not queried here: the session lib sits in front of the image, and node_check.py
holds it to the lock.

`accept --from` reads a node_check run record decrypted on the operator host and prints what to commit:
the accepted_sha256 lines (the interpreter, every image package's RECORD, every distribution the
import smoke saw outside the lock) and [packages] entries for the distributions it found unpinned,
at the version observed. It never edits image.toml; a reviewer pastes the output. These hashes
pin dist-info RECORD files the image installed, not wheels: a heuristic, as below.

`owner-resume` is run.sh's resume check for an image interpreter with a non-root owner (run.sh's
image_owner_problem): the job's encrypted run record, read with the job key, names for each run
the interpreter and, after it, `image-owner: LABEL uid=N sha256=H` when that run's owner was not
root. Exit 0 when the record names no run yet or its last run had this uid and sha256; exit 9,
one line ending (refuse:resume-image-owner), when it had another owner or hash, or a root-owned
interpreter (no owner line), or the record cannot be read. It imports crypto.py (pyrage), so it
runs under the session venv as crypto.py does; everything else here is stdlib.

Nothing is executed until the base binary passes the location, permission and sha256 checks and
the job interpreter is shown to be it: its realpath is the base binary, or it is a copy with the
same sha256 and a pyvenv.cfg whose home is the base binary's directory, and a venv python that is
missing or anything else is a hard fail with no fallback to the base. With a pyvenv.cfg `version`
the base's own --version must then give it (base_version_problem: scrubbed, bounded). The job
interpreter then runs with -I -B (site processing on, so the .pth is read) only to report its version, prefix and
the metadata of the pinned packages. A RECORD hash pins the install record, not the files it
lists, and any of this can be defeated by whoever controls the node (THREAT_MODEL.md).
Stdlib only: this runs before any venv exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

BUNDLE = Path(__file__).resolve().parents[1]
REFUSED = 5
TOFU = "trust-on-first-use (heuristic)"
PINNED = "pinned: in accepted_sha256 (heuristic)"
SHA256 = re.compile(r"[0-9a-f]{64}")
# Run by the job interpreter itself: what it imports is what the job gets. Names only, no hashing.
QUERY = r"""
import json, os, sys
from importlib import metadata
out = {"version": "%d.%d.%d" % sys.version_info[:3], "prefix": sys.prefix, "executable": sys.executable,
       "base_executable": getattr(sys, "_base_executable", None), "packages": {}}
for name in json.loads(sys.argv[1]):
    found = list(metadata.distributions(name=name))
    sites = [str(d.locate_file("")) for d in found]
    if not found:
        out["packages"][name] = {"error": "not in job interpreter"}
    elif len(set(sites)) < len(sites):
        out["packages"][name] = {"error": "%d dist-info dirs in one site dir" % len(found)}
    else:
        d = found[0]
        rec = next((str(d.locate_file(f)) for f in d.files or []
                    if f.name == "RECORD" and f.parent.name.endswith(".dist-info")), None)
        out["packages"][name] = {"version": d.version, "record": rec, "site": sites[0]}
print(json.dumps(out))
"""


class ConfigError(ValueError):
    pass


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def load(path: Path) -> dict:
    """image.toml, its fields type-checked: a malformed pin must refuse, never pass as empty."""
    try:
        cfg = tomllib.loads(path.read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"{path}: unreadable ({type(e).__name__}: {e})") from e
    version, venv = cfg.get("version"), cfg.get("session_venv")
    accepted, packages = cfg.get("accepted_sha256"), cfg.get("packages")
    cuda_only = cfg.get("cuda_only", [])
    optional = cfg.get("optional", [])
    candidates, recorded = cfg.get("candidates", []), cfg.get("python", "")
    owner = cfg.get("owner_uid", "")
    if owner != "" and (type(owner) is not int or owner < 0):
        raise ConfigError(f"{path}: owner_uid must be empty or a uid, got {owner!r}")
    if not isinstance(candidates, list) or not all(isinstance(c, str) for c in candidates):
        raise ConfigError(f"{path}: candidates must be a list of paths")
    if not isinstance(recorded, str):
        raise ConfigError(f"{path}: python must be a path or empty")
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ConfigError(f"{path}: version must be a full release like 3.11.17, got {version!r}")
    if not isinstance(venv, str) or not os.path.isabs(venv):
        raise ConfigError(f"{path}: session_venv must be an absolute path, got {venv!r}")
    if not isinstance(accepted, list) or not all(isinstance(h, str) and SHA256.fullmatch(h) for h in accepted):
        raise ConfigError(f"{path}: accepted_sha256 must be a list of lowercase hex sha256 digests")
    if not isinstance(packages, dict) or not all(isinstance(v, str) and v for v in packages.values()):
        raise ConfigError(f"{path}: [packages] must map names to version strings")
    pins = {norm(k): v for k, v in packages.items()}
    if not isinstance(cuda_only, list) or not all(isinstance(n, str) and norm(n) in pins for n in cuda_only):
        raise ConfigError(f"{path}: cuda_only must list names that are in [packages]")
    if not isinstance(optional, list) or not all(isinstance(n, str) and norm(n) in pins for n in optional):
        raise ConfigError(f"{path}: optional must list names that are in [packages]")
    return {"version": version, "session_venv": venv, "accepted_sha256": accepted, "packages": pins,
            "cuda_only": sorted({norm(n) for n in cuda_only}), "optional": sorted({norm(n) for n in optional}),
            "candidates": candidates, "python": recorded, "owner_uid": owner}


def version_matches(pin: str, got: str | None) -> bool:
    """Exact, "X.Y.*" for a final release in that series (no pre-release, dev or local label), or
    "*" for any installed version."""
    if got is None:
        return False
    if pin == "*":
        return True
    if pin.endswith(".*"):
        rest = got[len(pin) - 1:]
        return got == pin[:-2] or (got.startswith(pin[:-1]) and re.fullmatch(r"\d+(\.\d+)*", rest) is not None)
    return got == pin


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_pyvenv(venv: Path) -> dict[str, list[str]]:
    """pyvenv.cfg's `key = value` lines: every value of each key, stripped, in file order."""
    try:
        lines = (Path(venv) / "pyvenv.cfg").read_text().splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"{venv}/pyvenv.cfg: unreadable ({type(e).__name__})") from e
    out: dict[str, list[str]] = {}
    for k, sep, v in (ln.partition("=") for ln in lines):
        if sep:
            out.setdefault(k.strip(), []).append(v.strip())
    return out


def read_pyvenv_home(venv: Path) -> str:
    homes = read_pyvenv(venv).get("home", [])
    if len(homes) != 1 or not os.path.isabs(homes[0]):
        raise ConfigError(f"{venv}/pyvenv.cfg: need exactly one absolute `home`, found {homes!r}")
    return homes[0]


# The image venv's base interpreter: one rule for a100_check.job_python, run.sh (venv_base, base_version_problem:
# its interpreter resolution and the job-interpreter check) and verify() here, held to one table
# (tests/python_layouts.py). The base is pyvenv.cfg `executable` when present, else home/python<X.Y> from pyvenv.cfg
# `version`, else home/python3. It must sit in home (its realpath's directory is home's realpath) and be admitted:
# exactly an image.toml candidate or home's own python<series>, python3 or python, nothing else. With a `version`, it must report that X.Y from
# its own --version: run with no import of ours, a fixed
# PATH and no PYTHON* variable, within VERSION_PROBE_S (run.sh's version_probe_s). Python 3.11+ venvs write
# `executable` and `version`; uv's write neither (home/python3, as before).
VERSION_PROBE_S = 5.0
PROBE_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
# Refusal kinds, the same in run.sh. no-home, cfg: pyvenv.cfg itself. base, home, candidate: where the base is.
# version, probe: what it says it is. A caller's own bin/python rule adds link.
VENV_WHY = {
    "no-home": "the image venv's pyvenv.cfg names no home",
    "cfg": "the image venv's pyvenv.cfg executable or version is malformed",
    "base": "the base pyvenv.cfg names is missing",
    "home": "the base is not in pyvenv.cfg home",
    "candidate": "the base is not an image.toml candidate or home's python<series>, python3 or python",
    "version": "the base's --version says {got}, not pyvenv.cfg version",
    "probe-timeout": "the base's --version did not answer in {s:g} s",
    "probe-exit": "the base's --version exited {rc}",
    "probe-output": "the base's --version printed no Python version",
}
SERIES_RE = re.compile(r"(\d+)\.(\d+)(?:\.\d+)?(?:[a-z+][0-9A-Za-z.+]*)?")


@dataclass
class VenvBase:
    """What venv_base read and chose; kind is "" when the base passed, else a VENV_WHY kind (why says it)."""
    venv: str
    home: str = ""
    executable: str | None = None
    version: str | None = None
    py3_real: str = ""
    via: str = ""
    path: str = ""
    real: str = ""
    candidate: str | None = None
    kind: str = ""
    why: str = ""

    def fail(self, kind: str, **kw) -> "VenvBase":
        self.kind = kind if not kind.startswith("probe") else "probe"
        self.why = VENV_WHY[kind].format(**kw)
        return self

    def detail(self) -> str:
        """The why with every path, for verify_image's FAIL line."""
        return (f"{self.venv}/pyvenv.cfg: {self.why}: base {self.path or '-'} ({self.via or '-'}) -> "
                f"{self.real or '-'}, home {self.home or '-'}, executable {self.executable}, version {self.version}")


def venv_base(venv: str, series: str, candidates=()) -> VenvBase:
    """The image venv's base interpreter by the rule above, without running anything; base_version_problem runs it."""
    vb = VenvBase(str(venv))
    try:
        cfg = read_pyvenv(Path(venv))
    except ConfigError:
        return vb.fail("no-home")
    homes = cfg.get("home", [])
    if len(homes) != 1 or not os.path.isabs(homes[0]):
        return vb.fail("no-home")
    vb.home = homes[0]
    vb.py3_real = os.path.realpath(os.path.join(vb.home, "python3"))
    exes, vers = cfg.get("executable", []), cfg.get("version", [])
    vb.executable, vb.version = (exes or [None])[0], (vers or [None])[0]
    if len(exes) > 1 or len(vers) > 1 or (exes and not os.path.isabs(exes[0])):
        return vb.fail("cfg")
    m = SERIES_RE.fullmatch(vb.version) if vb.version is not None else None
    if vb.version is not None and m is None:
        return vb.fail("cfg")
    if vb.executable is not None:
        vb.via, vb.path = "executable", vb.executable
    elif m is not None:
        vb.via, vb.path = "version", os.path.join(vb.home, f"python{m.group(1)}.{m.group(2)}")
    else:
        vb.via, vb.path = "python3", os.path.join(vb.home, "python3")
    vb.real = os.path.realpath(vb.path)
    named = [c for c in candidates or () if isinstance(c, str) and os.path.isabs(c) and os.path.exists(c)]
    vb.candidate = next((c for c in named if os.path.realpath(c) == vb.real), None)
    if not os.path.isfile(vb.real):
        return vb.fail("base")
    if os.path.dirname(vb.real) != os.path.realpath(vb.home):
        return vb.fail("home")
    admitted = [os.path.join(vb.home, n) for n in ([f"python{series}"] if series else []) + ["python3", "python"]]
    if vb.candidate is None and not any(os.path.realpath(a) == vb.real for a in admitted if os.path.exists(a)):
        return vb.fail("candidate")
    return vb


def base_version_problem(vb: VenvBase, timeout: float | None = None) -> VenvBase:
    """With a pyvenv.cfg `version`, the base's own --version must give its X.Y. Run as `base -I -S -B --version`
    with PROBE_ENV, from /, in its own session; past the timeout the whole group is killed."""
    if vb.kind or vb.version is None:
        return vb
    s = VERSION_PROBE_S if timeout is None else timeout
    try:
        p = subprocess.Popen([vb.real, "-I", "-S", "-B", "--version"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=dict(PROBE_ENV), cwd="/",
                             start_new_session=True)
    except OSError:
        return vb.fail("probe-exit", rc="on exec")
    try:
        out, _ = p.communicate(timeout=s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.communicate()
        return vb.fail("probe-timeout", s=s)
    if p.returncode:
        return vb.fail("probe-exit", rc=p.returncode)
    got = re.fullmatch(rb"Python (\d+)\.(\d+)\.(\d+)\S*\s*", out)
    if got is None:
        return vb.fail("probe-output")
    want = SERIES_RE.fullmatch(vb.version)
    if (got.group(1), got.group(2)) != (want.group(1).encode(), want.group(2).encode()):
        return vb.fail("version", got=b".".join(got.groups()).decode())
    return vb


def under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def location_problems(paths: list[str], roots: list[str]) -> list[str]:
    problems = []
    for p in paths:
        for r in roots:
            if under(p, r) or under(os.path.realpath(p), r):
                problems.append(f"{p}: under {r}, not the image")
                break
    return problems


def writable_problems(binary: str, home: str) -> list[str]:
    """The binary, the directory holding it and the venv's home dir: write access to any of them
    is enough to swap the interpreter. Directories further up are not checked."""
    problems = []
    for p in dict.fromkeys([binary, os.path.dirname(binary), os.path.realpath(home)]):
        if os.access(p, os.W_OK):
            problems.append(f"{p}: writable by uid {os.getuid()}, so not the image's")
    return problems


def binary_problems(binary: str) -> list[str]:
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        return [f"{binary}: not an executable file"]
    with open(binary, "rb") as fh:
        if fh.read(4) != b"\x7fELF":
            return [f"{binary}: not an ELF binary"]
    return []


def job_python_problems(job: str, real: str, base_sha: str) -> list[str]:
    """Before any exec: the job interpreter is the verified base binary (normally a symlink to it)
    or a byte-identical copy run from a venv whose home is the base binary's directory."""
    if not os.path.isfile(job) or not os.access(job, os.X_OK):
        return [f"{job}: no job interpreter (session venv missing or damaged; not falling back to the base)"]
    job_real = os.path.realpath(job)
    cfg = Path(os.path.dirname(os.path.dirname(job))) / "pyvenv.cfg"
    home_ok = True
    if cfg.exists() or job_real != real:
        try:
            home_ok = os.path.realpath(read_pyvenv_home(cfg.parent)) == os.path.dirname(real)
        except ConfigError:
            home_ok = False
    problems = [] if home_ok else [f"{cfg}: home is not the verified base's directory {os.path.dirname(real)}"]
    if job_real == real:
        return problems
    try:
        same = sha256_file(Path(job_real)) == base_sha
    except OSError:
        same = False
    if not same:
        problems.append(f"{job}: resolves to {job_real}, not the verified base {real}, and is not a copy of it")
    return problems


def query(job: str, names: list[str]) -> dict:
    """Ask the job interpreter itself: -I (no PYTHON* vars, no user site) but not -S, so the
    session venv's site-packages and _bella_image.pth are in effect, as they are for the job."""
    r = subprocess.run([job, "-I", "-B", "-c", QUERY, json.dumps(names)], capture_output=True, text=True,
                       timeout=120, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}, cwd="/")
    if r.returncode:
        raise ConfigError(f"{job}: query exited {r.returncode}: {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout)


def package(job: str, info: dict) -> dict:
    if info.get("error"):
        return {"version": None, "record_sha256": None, "record": None, "error": info["error"] + (f" {job}" if info["error"].startswith("not in") else "")}
    rec = info.get("record")
    try:
        sha, err = (sha256_file(Path(rec)), None) if rec else (None, "RECORD: missing in its dist-info")
    except OSError:
        sha, err = None, f"{rec}: missing"
    return {"version": info["version"], "record_sha256": sha, "record": rec, "site": info["site"], "error": err}


def trust(sha: str | None, accepted: list[str]) -> str:
    if not accepted:
        return TOFU
    return PINNED if sha in accepted else "NOT in accepted_sha256"


def package_problems(pkgs: dict[str, dict], pins: dict[str, str], accepted: list[str],
                     cuda_only: list[str] = (), optional: list[str] = ()) -> list[str]:
    """Shared with node_check.py: each pinned package installed at its pin, its RECORD present
    and, once accepted_sha256 is non-empty, its RECORD hash in it. A cuda_only entry that is not
    installed at all passes while accepted_sha256 is empty (first use), an optional one always."""
    problems = []
    for name, pin in pins.items():
        p = pkgs.get(name) or {}
        if p.get("version") is None and (name in optional or (not accepted and name in cuda_only)):
            continue
        if p.get("error"):
            problems.append(f"{name}: {p['error']}")
            continue
        if not version_matches(pin, p.get("version")):
            problems.append(f"{name}: {p.get('version')} installed, image.toml pins {pin}")
        if accepted and p.get("record_sha256") not in accepted:
            problems.append(f"{name}: RECORD sha256 {p.get('record_sha256')} not in accepted_sha256")
    return problems


def verify(cfg: dict, roots: list[str], python: str | None = None) -> tuple[dict, list[str]]:
    venv = Path(cfg["session_venv"])
    home = read_pyvenv_home(venv)
    series = ".".join(cfg["version"].split(".")[:2])
    vb = venv_base(str(venv), series, cfg.get("candidates", []))
    path, real = vb.path, vb.real
    accepted = cfg["accepted_sha256"]
    job = python or str(venv / "bin" / "python")
    obs: dict = {"path": path, "realpath": real, "home": home, "job_python": job, "prefix": None,
                 "version": None, "packages": {}, "base_via": vb.via}
    if vb.kind:
        return obs, [vb.detail()]
    problems = binary_problems(real)
    if problems:
        return obs, problems
    obs["sha256"] = sha256_file(Path(real))
    obs["trust"] = trust(obs["sha256"], accepted)
    problems = location_problems([path, real, home], roots) + writable_problems(real, home)
    if accepted and obs["sha256"] not in accepted:
        problems.append(f"{real}: sha256 {obs['sha256']} not in accepted_sha256")
    problems += job_python_problems(job, real, obs["sha256"])
    if problems:
        return obs, problems  # nothing is executed that was refused
    if base_version_problem(vb).kind:
        return obs, [vb.detail()]
    q = query(job, list(cfg["packages"]))
    obs["version"], obs["prefix"], obs["job_executable"] = q["version"], q["prefix"], q["executable"]
    if q["version"] != cfg["version"]:
        problems.append(f"{job}: Python {q['version']}, image.toml pins {cfg['version']}")
    base = q.get("base_executable")
    if base is None or os.path.realpath(base) != real:
        problems.append(f"{job}: reports base executable {base}, not the verified {real}")
    for name in cfg["packages"]:
        pkg = package(job, q["packages"][name])
        pkg["trust"] = trust(pkg["record_sha256"], accepted)
        obs["packages"][name] = pkg
    problems += package_problems(obs["packages"], cfg["packages"], accepted, cfg["cuda_only"], cfg["optional"])
    return obs, problems


def roots_from(env: dict[str, str], work_dirs: list[str]) -> list[str]:
    roots = [env.get("HOME", ""), env.get("CLARA_SYNC_ROOT", ""), *work_dirs, str(BUNDLE)]
    return list(dict.fromkeys(os.path.realpath(r) for r in roots if r and os.path.isabs(r)))


def report(obs: dict, cfg: dict) -> list[str]:
    lines = [f"image: interpreter {obs['path']} -> {obs['realpath']}",
             f"image: job interpreter {obs['job_python']} sys.prefix {obs['prefix'] or 'not run'}",
             f"image: version {obs['version'] or 'not run'} (pinned {cfg['version']})"]
    if obs.get("sha256"):
        lines.append(f"image: sha256 {obs['sha256']} {obs['trust']}")
    for name, p in obs["packages"].items():
        lines.append(f"image: package {name} {p['version']} (pinned {cfg['packages'][name]}) "
                     f"record_sha256 {p['record_sha256']} {p['trust']}")
    if not cfg["accepted_sha256"]:
        lines.append(f"image: {TOFU}: accepted_sha256 is empty, nothing above is pinned")
    return lines


def accept_lines(rec: dict) -> list[str]:
    """What to commit to image.toml from one decrypted node_check run record."""
    if not isinstance(rec, dict) or not isinstance(rec.get("image_packages"), dict):
        raise ConfigError("not a node_check run record: no image_packages")
    pins = rec.get("import_pins")
    if not isinstance(pins, list):
        raise ConfigError("run record has no import_pins: it predates the import smoke or was a dry run")
    hashes: dict[str, str] = {}
    py = rec.get("image_python") or {}
    if isinstance(py.get("sha256"), str) and SHA256.fullmatch(py["sha256"]):
        hashes[py["sha256"]] = f"interpreter {py.get('realpath')}"
    missing = []
    for name, p in sorted(rec["image_packages"].items()):
        sha = p.get("record_sha256")
        if sha:
            hashes.setdefault(sha, f"{name} {p.get('version')} RECORD")
        else:
            missing.append(name)
    add, unowned = [], []
    for e in pins:
        if e.get("class") not in ("image", "unpinned"):
            continue
        if str(e.get("name", "")).startswith("module:"):
            unowned.append(e["name"])
            continue
        if e.get("record_sha256"):
            hashes.setdefault(e["record_sha256"], f"{e['name']} {e.get('version')} RECORD")
        if e["class"] == "unpinned":
            add.append(f'{e["name"]} = "{e.get("version")}"')
    out = [f"# verify_image.py accept: python {rec.get('python')}, torch {rec.get('torch')}, "
           f"{len(hashes)} hashes. Review, then paste into image.toml; this tool never edits it.",
           "accepted_sha256 = ["]
    out += [f'    "{h}",  # {why}' for h, why in hashes.items()]
    out.append("]")
    out.append(f"# [packages] additions: {len(add)} distributions the job loaded outside the lock and [packages]")
    out += sorted(add)
    if missing:
        out.append("# in [packages] but not installed on the node; drop them before committing accepted_sha256,")
        out.append("# or the next run refuses: " + ", ".join(missing))
    if unowned:
        out.append("# modules no distribution owns; [packages] cannot pin these: " + ", ".join(sorted(set(unowned))))
    return out


def accept_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="verify_image.py accept", description="print accepted_sha256 and [packages] "
                                 "lines from a decrypted node_check run record")
    ap.add_argument("--from", dest="record", type=Path, required=True, help="decrypted run-record-*.json")
    args = ap.parse_args(argv)
    try:
        lines = accept_lines(json.loads(args.record.read_text()))
    except (ConfigError, OSError, ValueError) as e:
        print(f"image: FAIL accept: {e}", file=sys.stderr)
        return REFUSED
    print("\n".join(lines), flush=True)
    return 0


RESUME_EXIT = 9
# run.sh's labels: a non-root owner (tofu or its pins), or this user's on a read-only mount (self-ro, a testbed run).
OWNER_LABEL = r"(tofu|owner-pinned|sha256-pinned|pinned|self-ro(?:-owner-pinned|-sha256-pinned|-pinned)?)"
OWNER_LINE = re.compile(rf"\timage-owner: {OWNER_LABEL} uid=(\d+) sha256=([0-9a-f]{{64}})$")


def owner_resume_problem(record: str, uid: str, sha: str) -> str | None:
    """Why this run's non-root image owner and interpreter sha256 differ from the last run the job's record names, or
    None. Each `image interpreter` line (crypto.IMAGE_LINE) starts a run; an `image-owner` line after it is that
    run's owner. No run yet: None (crypto.py image-check has already refused earlier state without a record)."""
    import crypto

    last, runs = None, 0
    for line in record.splitlines():
        if crypto.IMAGE_LINE.search(line):
            runs, last = runs + 1, None
        elif m := OWNER_LINE.search(line):
            last = (m.group(2), m.group(3))
    if runs == 0:
        return None
    if last is None:
        return f"this job's last run had a root-owned image interpreter, now owner uid {uid} sha256 {sha}"
    if last != (uid, sha):
        return f"image owner changed since this job's last run: was uid {last[0]} sha256 {last[1]}, now uid {uid} " \
               f"sha256 {sha}"
    return None


def owner_resume_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="verify_image.py owner-resume")
    ap.add_argument("log", type=Path)
    ap.add_argument("uid")
    ap.add_argument("sha256")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(BUNDLE))
    try:
        import crypto

        text = crypto.Vault(args.log.parent).read_text(args.log.name) if args.log.exists() else ""
        why = owner_resume_problem(text, args.uid, args.sha256)
    except Exception as e:  # noqa: BLE001 - an unreadable record fails closed, named by its class
        why = f"the run record could not be read ({type(e).__name__})"
    if why:
        print(f"image: {why}; refusing to resume (refuse:resume-image-owner)", file=sys.stderr)
        return RESUME_EXIT
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["accept"]:
        return accept_main(argv[1:])
    if argv[:1] == ["owner-resume"]:
        return owner_resume_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-toml", type=Path, default=BUNDLE / "image.toml")
    ap.add_argument("--python", help="job interpreter to query (default: $session_venv/bin/python)")
    ap.add_argument("--work-dir", action="append", default=[], help="refuse an interpreter under it")
    ap.add_argument("--json", action="store_true", help="print the observation as JSON instead")
    args = ap.parse_args(argv)
    try:
        cfg = load(args.image_toml)
        obs, problems = verify(cfg, roots_from(dict(os.environ), args.work_dir), args.python)
    except (ConfigError, OSError, ValueError, subprocess.TimeoutExpired) as e:
        print(f"image: FAIL {e}", file=sys.stderr)
        return REFUSED
    obs["problems"] = problems
    print(json.dumps(obs, indent=1, sort_keys=True) if args.json else "\n".join(report(obs, cfg)), flush=True)
    for p in problems:
        print(f"image: FAIL {p}", file=sys.stderr)
    return REFUSED if problems else 0


if __name__ == "__main__":
    sys.exit(main())
