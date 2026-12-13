"""Session install: add the packages the image lacks, hash-locked, wheels only, within a time budget.

    python bella/install.py [--target DIR] [--budget 900] [--wheelhouse URL_OR_DIR] [--fresh]
    python bella/install.py --dry-run     # local: check the uv env against the pins, no pip
    python bella/install.py pin           # regenerate requirements-bella.txt hashes (uv, cp311)

The node has no compiler and loses its home at session end, so the session lib is rebuilt every
session (session_setup.sh). Each locked package is fetched with pip --require-hashes
--only-binary=:all: --no-deps --no-cache-dir into a wheel dir under TMPDIR, then installed from
that dir into --target (default $PYLIB), one package at a time, each timed. The image's torch,
transformers, accelerate, datasets and evaluate (PROTECTED) are never installed: the target sits in
front of the image's site-packages on PYTHONPATH, so a locked package shadows the image's copy. When the budget runs out the install stops with a message;
--wheelhouse installs the same hashes from a pinned wheel directory or URL instead of PyPI.

A download that stalls (a testbed run: pluggy, 12 of 17, held most of the 900 s budget; the same install
resumed on that target finished all 17 in 56.2 s) or fails is retried: each try is cut at DOWNLOAD_TIMEOUT_S,
at most DOWNLOAD_TRIES per package, BACKOFF_S apart, all inside the budget. A package whose tries all stall,
or a budget that runs out, stops with exit 4 and the command that resumes on the same target; a resume skips
every package the record names at its locked version with a locked wheel hash and that is installed there.
The 900 s budget stays: one package's worst case is 3 x 120 s plus 20 s of backoff.

The record (versions, wheel sha256, seconds and wheel bytes per package) is written next to the
packages as .bella-install.json; node_check.py checks it against the lock and refuses, before any key
is read, on a locked package whose Requires-Dist the target and the image leave unmet (unmet_requires).

The lock carries the hub stack (huggingface-hub 2.4.0 and its HTTP client httpx2) at the test
image's versions: the node's own hub is not the one tested, so this one sits in front of it.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from heartbeat import INTERVAL, Heartbeat  # noqa: E402
from redact import redact  # noqa: E402

LONG_JOB = True
HEARTBEAT = True

REQS = HERE / "requirements-bella.txt"
RECORD_NAME = ".bella-install.json"
BUDGET_S = 900.0
# Per download try: the largest locked wheel is a few MB and a testbed launch's 17 took 56.2 s in all.
DOWNLOAD_TIMEOUT_S = 120.0
DOWNLOAD_TRIES = 3
BACKOFF_S = (5.0, 15.0)
# Preinstalled on the image; installing any of these would shadow the image's copy. huggingface-hub is
# not among them: the lock carries the hub stack the test image carries, and the target sits in front of
# the image's hub on purpose (a testbed run's image has another hub and no httpx2).
PROTECTED = {"torch", "transformers", "accelerate", "datasets", "evaluate", "numpy", "tokenizers",
             "safetensors", "triton"}
PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([A-Za-z0-9_.+\-]+)")
HASH = re.compile(r"--hash=sha256:([0-9a-f]{64})")
# The node: CPython 3.11.17 on x86_64 Linux.
NODE_TARGET = ["--python-version", "3.11", "--python-platform", "x86_64-manylinux_2_28"]


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read_lock(path: Path = REQS) -> dict[str, tuple[str, list[str]]]:
    """{name: (version, [sha256, ...])} from a pip --generate-hashes file."""
    lock: dict[str, tuple[str, list[str]]] = {}
    cur = None
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if m := PIN.match(s):
            cur = norm(m.group(1))
            lock[cur] = (m.group(2), [])
        if cur is not None:
            lock[cur][1].extend(HASH.findall(s))
    return lock


def read_pins(path: Path = REQS) -> dict[str, str]:
    return {n: v for n, (v, _) in read_lock(path).items()}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_dist(name: str, path: list[str] | None = None) -> md.Distribution | None:
    dists = md.distributions(path=path) if path is not None else md.distributions()
    for d in dists:
        if norm(d.metadata["Name"] or "") == norm(name):
            return d
    return None


def installed_version(name: str, path: list[str] | None = None) -> str | None:
    d = find_dist(name, path)
    return d.version if d else None


# Requirement markers are evaluated for the node, not for whatever host runs the check: CPython 3.11.17
# on x86_64 Linux, no extras.
NODE_MARKERS = {"os_name": "posix", "sys_platform": "linux", "platform_system": "Linux",
                "platform_machine": "x86_64", "platform_python_implementation": "CPython",
                "implementation_name": "cpython", "implementation_version": "3.11.17",
                "python_version": "3.11", "python_full_version": "3.11.17", "extra": ""}


def unmet_requires(names, target: str | None, path: list[str] | None = None) -> list[tuple[str, str, str, str | None]]:
    """(package, its version, requirement, version found or None) for each Requires-Dist of the named
    packages that the first distribution of that name on target + path (default sys.path) does not
    satisfy. The first distribution of a name is the one an import gets, as on the node, where the
    target sits in front of the image's site-packages. A named package that is not installed is skipped:
    node_check reports it as not installed."""
    from packaging.requirements import Requirement

    dists: dict[str, md.Distribution] = {}
    for d in md.distributions(path=([target] if target else []) + list(sys.path if path is None else path)):
        dists.setdefault(norm(d.metadata["Name"] or ""), d)
    out = []
    for name in names:
        dist = dists.get(norm(name))
        for r in (dist.requires or []) if dist is not None else []:
            req = Requirement(r)
            if req.marker and not req.marker.evaluate(NODE_MARKERS):
                continue
            have = dists.get(norm(req.name))
            if have is None or (req.specifier and not req.specifier.contains(have.version, prereleases=True)):
                out.append((norm(name), dist.version, str(req), have.version if have else None))
    return out


def missing_runtime_deps(names: list[str], target: str | None) -> list[str]:
    """Requires-Dist of the pinned packages that nothing on target + sys.path satisfies."""
    return [f"{n} needs {req} (found {have})" for n, _, req, have in unmet_requires(names, target)]


def pip_base() -> list[str]:
    return [sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-cache-dir"]


def requirement_line(name: str, version: str, hashes: list[str]) -> str:
    return f"{name}=={version} " + " ".join(f"--hash=sha256:{h}" for h in hashes) + "\n"


def download_cmd(req: Path, wheel_dir: Path, wheelhouse: str | None) -> list[str]:
    cmd = [*pip_base(), "download", "--require-hashes", "--only-binary=:all:", "--no-deps", "-r", str(req),
           "-d", str(wheel_dir)]
    if wheelhouse:
        cmd += ["--no-index", "--find-links", wheelhouse]
    return cmd


def install_cmd(req: Path, wheel_dir: Path, target: Path) -> list[str]:
    return [*pip_base(), "install", "--require-hashes", "--only-binary=:all:", "--no-deps", "--upgrade",
            "--no-index", "--find-links", str(wheel_dir), "--target", str(target), "-r", str(req)]


def node_tags() -> set:
    """Wheel tags CPython 3.11 accepts on the node (Ubuntu 22.04, glibc 2.35, x86_64)."""
    from packaging import tags

    plats = [f"manylinux_2_{m}_x86_64" for m in range(35, 4, -1)]
    plats += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64"]
    return set(tags.cpython_tags((3, 11), ["cp311", "abi3", "none"], plats)) | set(
        tags.compatible_tags((3, 11), "cp311", plats))


def node_wheel_hashes(name: str, version: str) -> set[str]:
    """sha256 of the PyPI wheels of name==version that the node can install."""
    import urllib.request

    from packaging.utils import parse_wheel_filename

    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=60) as r:
        files = json.load(r)["urls"]
    ok = node_tags()
    return {f["digests"]["sha256"] for f in files
            if f["filename"].endswith(".whl") and parse_wheel_filename(f["filename"])[3] & ok}


def cmd_pin(_: argparse.Namespace) -> int:
    """Rewrite REQS from its pins with hashes of the node's wheels only (local; needs uv and PyPI)."""
    header = [ln for ln in REQS.read_text().splitlines() if ln.startswith("#")]
    pins = "".join(f"{n}=={v}\n" for n, v in read_pins().items())
    cmd = ["uv", "pip", "compile", "-", "--no-python-downloads", "--python", sys.executable, *NODE_TARGET,
           "--no-deps", "--only-binary", ":all:", "--generate-hashes", "--no-header", "--no-annotate"]
    print("+", " ".join(cmd), flush=True)
    body = subprocess.run(cmd, input=pins, capture_output=True, text=True, check=True).stdout
    REQS.write_text("\n".join(header) + "\n" + body)
    out = header[:]
    for name, (version, hashes) in read_lock().items():
        keep = sorted(set(hashes) & node_wheel_hashes(name, version))
        if not keep:
            raise SystemExit(f"install: no cp311 manylinux x86_64 wheel for {name}=={version}")
        out.append(f"{name}=={version} \\")
        out += [f"    --hash=sha256:{h}" + (" \\" if i < len(keep) - 1 else "") for i, h in enumerate(keep)]
    REQS.write_text("\n".join(out) + "\n")
    print(f"install: pinned {REQS}")
    return 0


def cmd_dry_run() -> int:
    pins = read_pins()
    wrong = {n: (v, installed_version(n)) for n, v in pins.items() if installed_version(n) != v}
    if wrong:
        print(f"install: local env disagrees with pins (pinned, found): {wrong}", file=sys.stderr)
        return 1
    print(f"install: dry run, local env matches {REQS.name}: {pins}")
    return 0


def run_pip(cmd: list[str], timeout: float) -> None:
    print("+", redact(" ".join(cmd)), flush=True)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    tail = "\n".join(r.stdout.splitlines()[-15:])
    if r.returncode:
        print(redact(tail), file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(r.returncode, cmd)


def resume_cmd(target: Path, budget: float) -> str:
    return f"{sys.executable} {HERE / 'install.py'} --target {target} --budget {budget:g}"


def download(cmd: list[str], wheel_dir: Path, deadline: float, what: str) -> str | None:
    """One package's download: up to DOWNLOAD_TRIES tries, each cut at DOWNLOAD_TIMEOUT_S and at the deadline, a
    fresh wheel dir each time. None when it finished; "budget" when the deadline cut it; "stalled" when every try
    timed out; "failed" when the last try failed otherwise."""
    why = "failed"
    for n in range(1, DOWNLOAD_TRIES + 1):
        left = deadline - time.monotonic()
        if left <= 0:
            return "budget"
        shutil.rmtree(wheel_dir, ignore_errors=True)
        limit = min(DOWNLOAD_TIMEOUT_S, left)
        try:
            run_pip(cmd, limit)
            return None
        except subprocess.TimeoutExpired:
            if limit < DOWNLOAD_TIMEOUT_S:
                return "budget"
            why = "stalled"
            print(f"install: download of {what} did not finish in {DOWNLOAD_TIMEOUT_S:g} s (try {n} of "
                  f"{DOWNLOAD_TRIES}){'; retrying' if n < DOWNLOAD_TRIES else ''}", file=sys.stderr, flush=True)
        except subprocess.CalledProcessError as e:
            why = "failed"
            print(f"install: download of {what} failed (exit {e.returncode}, try {n} of {DOWNLOAD_TRIES})"
                  f"{'; retrying' if n < DOWNLOAD_TRIES else ''}", file=sys.stderr, flush=True)
        if n < DOWNLOAD_TRIES:
            time.sleep(max(0.0, min(BACKOFF_S[min(n, len(BACKOFF_S)) - 1], deadline - time.monotonic())))
    return why


def drop_scripts(target: Path) -> None:
    """pip --target leaves console scripts in <target>/bin (RECORD: ../../bin/NAME), and the next package's
    --upgrade replaces that dir whole. Jobs import modules, never run these, so none stays: node_check flags any
    file there as in no wheel RECORD."""
    scripts = target / "bin"
    if scripts.is_symlink() or scripts.is_file():
        scripts.unlink()
    elif scripts.is_dir():
        shutil.rmtree(scripts)


def cmd_install(args: argparse.Namespace) -> int:
    lock = read_lock()
    if bad := sorted(set(lock) & PROTECTED):
        print(f"install: refusing, image packages in the lock: {bad}", file=sys.stderr)
        return 2
    target = Path(args.target or os.environ.get("PYLIB") or Path.home() / ".cache/clara/pylib")
    if args.fresh and target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    record_path = target / RECORD_NAME
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    if record.get("requirements_sha256") != sha256(REQS):
        record = {}
    done: dict = record.get("packages", {})
    tmp = Path(tempfile.mkdtemp(prefix="bella-wheels-"))
    t0 = time.monotonic()
    deadline = t0 + args.budget
    try:
        with Heartbeat("install", args.heartbeat_interval) as hb:
            hb.update(phase="install")
            for i, (name, (version, hashes)) in enumerate(lock.items(), 1):
                prev = done.get(name, {})
                if (prev.get("version") == version and prev.get("sha256") in hashes
                        and installed_version(name, [str(target)]) == version):
                    print(f"install: {name}=={version} already in {target}")
                    continue
                req = tmp / f"{name}.txt"
                req.write_text(requirement_line(name, version, hashes))
                wheel_dir = tmp / name
                t_pkg = time.monotonic()
                resume = (f"Resume on the same target: {resume_cmd(target, args.budget)} (or --wheelhouse "
                          f"URL_OR_DIR, or a larger --budget).")
                why = download(download_cmd(req, wheel_dir, args.wheelhouse), wheel_dir, deadline,
                               f"{name} ({i}/{len(lock)})")
                if why == "stalled":
                    print(f"install: download of {name} ({i}/{len(lock)}) did not finish in {DOWNLOAD_TIMEOUT_S:g} "
                          f"s, {DOWNLOAD_TRIES} tries; done: {sorted(done)}. {resume}", file=sys.stderr, flush=True)
                    return 4
                for step, cmd in (("download", None), ("install", install_cmd(req, wheel_dir, target))):
                    left = deadline - time.monotonic()
                    try:
                        if step == "download":
                            if why == "budget":
                                raise subprocess.TimeoutExpired(download_cmd(req, wheel_dir, args.wheelhouse), 0)
                            if why == "failed":
                                raise subprocess.CalledProcessError(1, download_cmd(req, wheel_dir, args.wheelhouse))
                            continue
                        if left <= 0:
                            raise subprocess.TimeoutExpired(cmd, 0)
                        run_pip(cmd, left)
                    except subprocess.TimeoutExpired:
                        print(f"install: budget of {args.budget:.0f} s spent during {step} of {name} "
                              f"({i}/{len(lock)}); done: {sorted(done)}. {resume}", file=sys.stderr, flush=True)
                        return 4
                    except subprocess.CalledProcessError as e:
                        print(f"install: {step} of {name} failed (exit {e.returncode})", file=sys.stderr)
                        return 1
                drop_scripts(target)
                wheels = sorted(wheel_dir.glob("*.whl"))
                if len(wheels) != 1 or sha256(wheels[0]) not in hashes:
                    print(f"install: {name}: expected one wheel with a locked hash, got {wheels}", file=sys.stderr)
                    return 1
                secs = round(time.monotonic() - t_pkg, 1)
                done[name] = {"version": version, "wheel": wheels[0].name, "sha256": sha256(wheels[0]),
                              "seconds": secs, "wheel_bytes": wheels[0].stat().st_size}
                record = {"python": sys.version.split()[0], "requirements": REQS.name,
                          "requirements_sha256": sha256(REQS), "source": args.wheelhouse or "pypi.org",
                          "packages": done}
                record_path.write_text(json.dumps(record, indent=1) + "\n")
                print(f"install: {name}=={version} in {secs} s, wheel {done[name]['wheel_bytes']} bytes", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    shadow = sorted(n for n in (norm(d.metadata["Name"] or "") for d in md.distributions(path=[str(target)]))
                    if n in PROTECTED)
    if shadow:
        print(f"install: {target} shadows image packages: {shadow}; remove them", file=sys.stderr)
        return 1
    wrong = {n: installed_version(n, [str(target)]) for n, (v, _) in lock.items()
             if installed_version(n, [str(target)]) != v}
    if wrong:
        print(f"install: versions in {target} differ from the lock: {wrong}", file=sys.stderr)
        return 1
    for m in missing_runtime_deps(list(lock), str(target)):
        print(f"install: warning: unmet dependency: {m}", file=sys.stderr)
    print(f"install: {len(lock)} packages in {target} in {time.monotonic() - t0:.1f} s "
          f"(budget {args.budget:.0f} s), {sum(d.get('wheel_bytes', 0) for d in done.values())} wheel bytes: "
          + ", ".join(f"{n} {d['seconds']} s" for n, d in done.items()))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="install", choices=["install", "pin"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--target", type=Path, default=None, help="default $PYLIB")
    ap.add_argument("--budget", type=float, default=BUDGET_S, help="seconds for the whole install")
    ap.add_argument("--wheelhouse", default=None, help="pinned wheel dir or URL instead of PyPI")
    ap.add_argument("--fresh", action="store_true", help="empty --target first (new session)")
    ap.add_argument("--heartbeat-interval", type=float, default=INTERVAL)
    args = ap.parse_args(argv)
    if args.cmd == "pin":
        return cmd_pin(args)
    return cmd_dry_run() if args.dry_run else cmd_install(args)


if __name__ == "__main__":
    sys.exit(main())
