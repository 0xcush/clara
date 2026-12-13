"""The contract suite the way the node's `gate.py run` runs it, one shard at a time.

    python -I -B bella/tools/gate_shard.py cover N
    python -I -B bella/tools/gate_shard.py run K N
    python -I -B bella/tools/gate_shard.py --bella DIR run K N

`cover` packs the contract files heaviest-first onto the lightest shard (ties by name, then by
shard index) using bella/tools/contract_weights.txt. An unlisted file counts 60 s. It exits 0
only when the shards partition those files and every file named by gate.required_tests is in one.

`run` is gate.run without shipped_problems (a source tree has no BUNDLE.json): gate.gate_env,
gate.calibrate, gate.pytest_cmd with only the trailing tests directory replaced by this shard's
files, and gate.junit_problems. The harness environment is not passed through. Scratch lives on
tmpfs, as the node's job dir does, and TMPDIR is refused when it is longer than 40 characters: a
~110-character TMPDIR breaks the forkserver's AF_UNIX socket.

The tmpfs is /run/user/<uid>, not /dev/shm where the node's job dir sits: the operator host has bwrap, the
node does not (gate.NODE_SKIPS), and the bwrap tests mount a fresh /dev (`--dev /dev`) that hides a
tmp_path under /dev/shm. With scratch there they fail on the operator host for a reason the node never meets.
"""

from __future__ import annotations

import ast
import atexit
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
BELLA = Path(__file__).resolve().parent.parent
# -I leaves the script's directory on sys.path, not bella/, so `import gate` would miss.
sys.path.insert(0, str(BELLA))
import gate  # noqa: E402

WEIGHTS = Path(__file__).resolve().parent / "contract_weights.txt"
DEFAULT_S = 60.0
# Longer than this and multiprocessing's forkserver socket raises
# "AF_UNIX path too long" (measured at ~110 characters).
TMP_MAX = 40
SCRATCH_ROOTS = (Path(f"/run/user/{os.getuid()}"), Path("/dev/shm"))
SCRATCH_PREFIX = "bgs-"


def load_weights(path: Path = WEIGHTS) -> dict[str, float]:
    """`tests/<file>.py <seconds>` per line; # comments and blank lines skipped."""
    out = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.split("#", 1)[0].split()
            if len(line) == 2:
                out[line[0]] = float(line[1])
    return out


def _module_contract(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    else:
        return False
    if not any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets):
        return False
    return "mark.contract" in ast.unparse(node)


def is_contract(path: Path) -> bool:
    """True when the file has a contract test gate.marks would see, or a module pytestmark."""
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return False
    if any(_module_contract(n) for n in tree.body):
        return True
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and "contract" in gate.marks(node):
            return True
    return False


def contract_files(bella: Path) -> list[str]:
    """`tests/test_*.py` paths, relative to bella, that hold a contract test."""
    tests = bella / "tests"
    if not tests.is_dir():
        return []
    return [f"tests/{p.name}" for p in sorted(tests.glob("test_*.py")) if is_contract(p)]


def pack(n: int, files: list[str], weights: dict[str, float]) -> list[list[str]]:
    """Heaviest first onto the lightest shard. Equal weights break by name; equal shards by index."""
    bins = [[0.0, i, []] for i in range(n)]
    for f in sorted(files, key=lambda f: (-weights.get(f, DEFAULT_S), f)):
        b = min(bins, key=lambda b: (b[0], b[1]))
        b[0] += weights.get(f, DEFAULT_S)
        b[2].append(f)
    return [sorted(b[2]) for b in bins]


def pytest_argv(bundle: Path, xml: Path, basetemp: Path | None, files: list[str]) -> list[str]:
    """gate.pytest_cmd with only its final tests-directory argument replaced by `files`."""
    cmd = gate.pytest_cmd(bundle, xml, basetemp)
    return [*cmd[:-1], *files]


def suite_env(tmp: Path, scale: float) -> dict[str, str]:
    """gate.gate_env() plus this run's TMPDIR, CLARA_TMP and BELLA_TEST_TIME_SCALE. Nothing else."""
    env = gate.gate_env()
    env["TMPDIR"] = str(tmp)
    env["CLARA_TMP"] = str(tmp)
    env[gate.TIME_SCALE_ENV] = f"{float(scale):.2f}"
    return env


def applied_scale(measured: float, reference: float, inherited: str | None) -> float:
    """The larger of gate.time_scale and an inherited BELLA_TEST_TIME_SCALE, clamped to [1, 4]."""
    scale = gate.time_scale(measured, reference)
    if inherited:
        try:
            got = float(inherited)
        except ValueError:
            got = None
        if got is not None and got == got:
            scale = max(scale, got)
    return min(max(scale, 1.0), gate.TIME_SCALE_MAX)


def tmp_refused(path: Path) -> bool:
    text = os.path.abspath(path)
    return len(text) > TMP_MAX or len(os.path.realpath(path)) > TMP_MAX


def _fstype(path: Path) -> str:
    """The filesystem type of the longest /proc/mounts mount point holding `path`."""
    path = os.path.realpath(path)
    best, kind = "", ""
    try:
        lines = Path("/proc/mounts").read_text().splitlines()
    except OSError:
        return ""
    for line in lines:
        f = line.split()
        if len(f) < 3:
            continue
        mnt = f[1].replace("\\040", " ")
        if (path == mnt or path.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best):
            best, kind = mnt, f[2]
    return kind


def scratch_root() -> Path | None:
    """The first SCRATCH_ROOTS entry that is a writable tmpfs directory."""
    for root in SCRATCH_ROOTS:
        if root.is_dir() and os.access(root, os.W_OK | os.X_OK) and _fstype(root) == "tmpfs":
            return root
    return None


def _load() -> str:
    try:
        return Path("/proc/loadavg").read_text().split()[0]
    except OSError:
        return "unknown"


def _remove_scratch(scratch: Path) -> None:
    roots = {r.resolve() for r in SCRATCH_ROOTS if r.is_dir()}
    if scratch.resolve().parent not in roots or not scratch.name.startswith(SCRATCH_PREFIX):
        print(f"gate_shard: not removing {scratch} (not a scratch dir)", file=sys.stderr)
        return
    shutil.rmtree(scratch, ignore_errors=True)


def _relay(src, dst) -> None:
    try:
        for line in src:
            dst.write(line)
            dst.flush()
    finally:
        src.close()


def _result(k: int, n: int, skips: dict[str, int]) -> str:
    base = f"gate_shard: shard {k} of {n} passed"
    if not skips:
        return base
    return base + gate.passed_line(skips).split("passed", 1)[1]


def cover(n: int, bella: Path) -> int:
    if n < 1:
        print("gate_shard: N must be at least 1", file=sys.stderr)
        return 2
    bella = Path(bella).resolve()
    weights = load_weights()
    files = contract_files(bella)
    shards = pack(n, files, weights)
    flat = [f for s in shards for f in s]
    partition = sorted(flat) == files and len(flat) == len(set(flat))
    try:
        missing = sorted({t.split("::", 1)[0] for t in gate.required_tests(bella)} - set(flat))
    except OSError as e:
        print(f"gate_shard: required tests unreadable ({type(e).__name__})", file=sys.stderr)
        return 1
    for i, s in enumerate(shards, 1):
        secs = sum(weights.get(f, DEFAULT_S) for f in s)
        print(f"gate_shard: shard {i}/{n}: {len(s)} files, ~{secs:.0f} s: {' '.join(s)}")
    for f in sorted(set(files) - set(weights)):
        print(f"gate_shard: no weight, counted {DEFAULT_S:.0f} s: {f}")
    for f in missing:
        print(f"gate_shard: required file in no shard: {f}")
    ok = partition and not missing
    print("gate_shard: every contract file in exactly one shard" if ok else "gate_shard: NOT a partition")
    return 0 if ok else 1


def run(k: int, n: int, bella: Path) -> int:
    if n < 1 or not 1 <= k <= n:
        print(f"gate_shard: K must be 1..N (got {k} of {n})", file=sys.stderr)
        return 2
    bella = Path(bella).resolve()
    weights = load_weights()
    files = contract_files(bella)
    mine = pack(n, files, weights)[k - 1]
    if not mine:
        print(f"gate_shard: shard {k} of {n} is empty", file=sys.stderr)
        return 2
    root = scratch_root()
    if root is None:
        print(f"gate_shard: no writable tmpfs among {' '.join(map(str, SCRATCH_ROOTS))}", file=sys.stderr)
        return 2
    if root != SCRATCH_ROOTS[0]:
        print(f"gate_shard: {SCRATCH_ROOTS[0]} unusable; scratch on {root}, where bwrap tests cannot see "
              "their tmp_path", file=sys.stderr, flush=True)
    try:
        scratch = Path(tempfile.mkdtemp(prefix=SCRATCH_PREFIX, dir=root))
    except OSError as e:
        print(f"gate_shard: cannot create scratch on {root} ({type(e).__name__})", file=sys.stderr)
        return 2
    try:
        tmp = scratch / "tmp"
        if tmp_refused(tmp):
            print(f"gate_shard: TMPDIR is {max(len(os.path.abspath(tmp)), len(os.path.realpath(tmp)))} "
                  f"characters, over {TMP_MAX}", file=sys.stderr)
            return 2
        tmp.mkdir()
        os.chmod(tmp, 0o700)
        basetemp = scratch / "pytest"
        basetemp.mkdir()
        work = scratch / "work"
        work.mkdir()
        xml = scratch / "junit.xml"
        atexit.register(_remove_scratch, scratch)

        def _on_signal(signum, frame):
            _remove_scratch(scratch)
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, _on_signal)

        secs = sum(weights.get(f, DEFAULT_S) for f in mine)
        print(f"gate_shard: shard {k}/{n}: {len(mine)} files, ~{secs:.0f} s: {' '.join(mine)}", flush=True)
        print(f"gate_shard: scratch {scratch}", flush=True)
        inherited = os.environ.get(gate.TIME_SCALE_ENV)
        # Calibrate against the suite env, but do not let HF_HOME stick: the child gets suite_env only.
        measured, reference, note = gate.calibrate(suite_env(tmp, 1.0))
        scale = applied_scale(measured, reference, inherited)
        env = suite_env(tmp, scale)
        extra = f"; {note}" if note else ""
        if inherited:
            extra += f"; inherited {inherited}"
        print(f"gate_shard: time scale {scale:.2f} (calibration {measured:.2f} s, "
              f"reference {reference:.2f} s{extra})", flush=True)
        argv = pytest_argv(bella, xml, basetemp, [str((bella / f).resolve()) for f in mine])
        print(f"gate_shard: load start {_load()}", flush=True)
        t0 = time.monotonic()
        proc = subprocess.Popen(argv, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, bufsize=1, errors="replace")
        threads = [threading.Thread(target=_relay, args=(proc.stdout, sys.stdout)),
                   threading.Thread(target=_relay, args=(proc.stderr, sys.stderr))]
        for t in threads:
            t.start()
        rc = proc.wait()
        for t in threads:
            t.join()
        wall = time.monotonic() - t0
        required = {t for t in gate.required_tests(bella) if t.split("::", 1)[0] in set(mine)}
        problems = [f"pytest exit {rc}"] if rc else []
        problems += gate.junit_problems(xml, required)
        for kind, nid in gate.junit_unpassed(xml):
            print(f"gate_shard: {kind} {nid}", flush=True)
        for p in problems:
            print(f"gate_shard: FAIL {p}", file=sys.stderr, flush=True)
        print(f"gate_shard: load end {_load()}", flush=True)
        print(f"gate_shard: wall {wall:.1f} s", flush=True)
        if problems:
            print(f"gate_shard: shard {k} of {n} failed", flush=True)
            return 1
        print(_result(k, n, gate.junit_node_skips(xml)), flush=True)
        return 0
    finally:
        _remove_scratch(scratch)


def main(argv: list[str]) -> int:
    args = list(argv)
    bella = BELLA
    if "--bella" in args:
        i = args.index("--bella")
        if i + 1 >= len(args):
            print("gate_shard: --bella needs DIR", file=sys.stderr)
            return 2
        bella = Path(args[i + 1])
        del args[i:i + 2]
    if len(args) == 2 and args[0] == "cover":
        try:
            n = int(args[1])
        except ValueError:
            print("gate_shard: N must be an integer", file=sys.stderr)
            return 2
        return cover(n, bella)
    if len(args) == 3 and args[0] == "run":
        try:
            k, n = int(args[1]), int(args[2])
        except ValueError:
            print("gate_shard: K and N must be integers", file=sys.stderr)
            return 2
        return run(k, n, bella)
    print("usage: gate_shard.py [--bella DIR] cover N | run K N", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
