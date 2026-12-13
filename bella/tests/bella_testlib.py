"""Shared plumbing for the bella tests: throwaway keys on a private tmpfs dir, a scrubbed
environment for subprocesses, and helpers to run and read the dry-run jobs."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pyrage
from pyrage import x25519

BELLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BELLA))
import assistant  # noqa: E402
from crypto import Vault  # noqa: E402

# For a dry run whose test is not about the assistant check: the node's image holds
# jupyter_ai, so without the flag every such run refused (refuse:assistant). test_assistant.py tests detection itself,
# on a planted fake set.
ASSISTANT_OFF = "--assistant-disabled-confirmed"
SCRUB_PREFIX = ("BELLA_", "CLARA_", "SLURM_", "JUPYTER")
SCRUB = {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HOME", "PYLIB", "PIP_CACHE_DIR", "TRITON_CACHE_DIR"}
STEPS, CKPT_EVERY = 12, 4

# gate.py run measures the node before the suite and passes the factor (RUN_CONTRACT.md, "Time scale"). It only
# stretches the tests' hang guards; what a test asserts about time is never scaled.
TIME_SCALE_ENV = "BELLA_TEST_TIME_SCALE"
TIME_SCALE_MAX = 4.0


def time_scale() -> float:
    """BELLA_TEST_TIME_SCALE as a factor in [1, 4]: unset, unparsable, NaN or below 1 is 1; above 4 is 4."""
    try:
        x = float(os.environ.get(TIME_SCALE_ENV, ""))
    except ValueError:
        return 1.0
    if x != x or x < 1:
        return 1.0
    return min(x, TIME_SCALE_MAX)


def T(seconds: float) -> float:
    """A hang guard's timeout, stretched by the gate's time scale."""
    return seconds * time_scale()


def scrub(name: str) -> bool:
    """Whether a test drops NAME from what it inherits. Not BELLA_VENV_ROOT: this module sets it, at import, to a
    temp root of its own (below), so a test that names no root of its own never reaches /tmp/clara-<uid>, the live
    session's venv when the suite runs on the node. Nor TIME_SCALE_ENV: gate.py hands it to the suite for T, and it
    names no key or path."""
    if name in ("BELLA_VENV_ROOT", TIME_SCALE_ENV):
        return False
    return name.startswith(SCRUB_PREFIX) or name in SCRUB or bool(assistant.ENV_RE.search(name))


def new_shm() -> Path:
    return Path(tempfile.mkdtemp(prefix="bella-test-", dir="/dev/shm"))


def venv_root(base: Path) -> Path:
    """A test's BELLA_VENV_ROOT (the node's is /tmp): its own, so no test shares /tmp/clara-<uid> with another or with
    a real session."""
    root = base / "venvroot"
    root.mkdir(parents=True, exist_ok=True)
    return root


def session_venv(root: Path) -> Path:
    """env.sh's CLARA_VENV under ROOT: ROOT/clara-<uid>/venv, the clara-<uid> dir made 0700 as env.sh makes it."""
    d = root / f"clara-{os.getuid()}"
    if not d.exists():
        d.mkdir(mode=0o700, parents=True)
        d.chmod(0o700)
    return d / "venv"


# Nothing a test starts reaches the real /tmp/clara-<uid> when it forgets its own root: make_env and the fixtures set one
# per test; this one is per process.
os.environ["BELLA_VENV_ROOT"] = tempfile.mkdtemp(prefix="bella-venvroot-")


@dataclass
class Keys:
    root: Path  # persistent-disk stand-in for the run
    shm: Path  # BELLA_SHM_ROOT
    job_name: str
    operator: x25519.Identity  # the operator host side; only tests hold it on this box
    job: x25519.Identity
    recipient_file: Path

    @property
    def job_dir(self) -> Path:
        return self.shm / f"clara-{self.job_name}"

    @property
    def cache(self) -> Path:
        """CLARA_CACHE: env.sh fixes it to $HOME/.cache/clara."""
        return self.root / "home" / ".cache" / "clara"

    @property
    def venv_root(self) -> Path:
        """BELLA_VENV_ROOT: the session venv's local-disk root (/tmp on the node)."""
        return venv_root(self.root)

    @property
    def venv(self) -> Path:
        """CLARA_VENV as env.sh derives it on a real run: BELLA_VENV_ROOT/clara-<uid>/venv (clara-<uid> made 0700)."""
        return session_venv(self.venv_root)

    @property
    def real_out(self) -> Path:
        """CLARA_OUT of a real run, which never inherits it."""
        return self.cache / "out"

    @property
    def keyfile(self) -> Path:
        return self.job_dir / "job.key"

    def place_keyfile(self) -> Path:
        self.job_dir.mkdir(mode=0o700, exist_ok=True)
        if not self.keyfile.exists():
            fd = os.open(self.keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(str(self.job) + "\n")
        return self.keyfile

    def vault(self, out: Path) -> Vault:
        return Vault(out, job=self.job_name, identity=self.job,
                     recipients=[self.operator.to_public(), self.job.to_public()])

    def decrypt(self, path: Path, identity: x25519.Identity | None = None) -> bytes:
        buf = io.BytesIO()
        with open(path, "rb") as fh:
            pyrage.decrypt_io(fh, buf, [identity or self.job])
        return buf.getvalue()


def age_header() -> bytes:
    """The header of a real age file to two fresh X25519 recipients, up to and including the MAC line."""
    ct = pyrage.encrypt(b"", [x25519.Identity.generate().to_public(), x25519.Identity.generate().to_public()])
    return ct[: -32]  # an empty plaintext: a 16-byte nonce and one 16-byte tag follow the header


def age_sized(path: Path, size: int) -> Path:
    """A sparse file of `size` bytes with a real age header and a payload length age's chunking
    allows: what a large ciphertext looks like without its MAC or tags being checked."""
    from crypto import AGE_CHUNK_CT, AGE_NONCE, AGE_TAG

    for _ in range(100):
        head = age_header()
        full, last = divmod(size - len(head) - AGE_NONCE, AGE_CHUNK_CT)
        if last == 0 or last > AGE_TAG:
            break
    else:
        raise AssertionError(f"no header length fits {size} bytes")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(head)
    os.truncate(path, size)
    return path


def make_keys(root: Path, shm: Path, job: str = "t") -> Keys:
    root.mkdir(parents=True, exist_ok=True)
    operator, jid = x25519.Identity.generate(), x25519.Identity.generate()
    rf = root / "operator-recipient.txt"
    rf.write_text(f"# test recipient\n{operator.to_public()}\n")
    return Keys(root, shm, job, operator, jid, rf)


def make_env(keys: Keys, key_mode: str = "env", **extra: str) -> dict:
    """Environment for a bella subprocess: nothing inherited that bella reads, everything set here.
    key_mode 'env' passes the job identity in BELLA_AGE_KEY (survives run.sh's wipe), 'file'
    places it at <shm>/clara-<job>/job.key."""
    env = {k: v for k, v in os.environ.items() if not scrub(k)}
    home = keys.root / "home"
    home.mkdir(exist_ok=True)
    env.update(HOME=str(home), PYTHON=sys.executable, BELLA_SHM_ROOT=str(keys.shm), BELLA_JOB=keys.job_name,
               BELLA_VENV_ROOT=str(keys.venv_root),
               BELLA_RECIPIENT_FILE=str(keys.recipient_file), BELLA_DRY_RUN="1", CLARA_OUT=str(keys.root / "out"), CLARA_SYNC_ROOT=str(home), PYTHONHASHSEED="0")
    if key_mode == "env":
        env["BELLA_AGE_KEY"] = str(keys.job)
    else:
        keys.place_keyfile()
    env.update(extra)
    return env


def run_sh(env: dict, *args: str, timeout: float = 600, script: Path = BELLA / "run.sh",
           argv_log: list | None = None, env_log: list | None = None) -> subprocess.CompletedProcess:
    """run.sh to completion; with argv_log, the argv of every process it started is appended there,
    with env_log, (argv, environment) of each."""
    proc = subprocess.Popen(["bash", str(script), *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    watch = ProcWatch(proc.pid) if argv_log is not None or env_log is not None else None
    try:
        out, err = proc.communicate(timeout=T(timeout))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if watch is not None:
            argv = watch.stop()
            if argv_log is not None:
                argv_log += list(argv.values())
            if env_log is not None:
                env_log += [(argv[pid], watch.environ.get(pid, b"")) for pid in argv]
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def lora_cmd(out: Path, *extra: str, bella: Path = BELLA) -> list[str]:
    return [sys.executable, str(bella / "lora_smoke.py"), "--dry-run", "--out", str(out), "--steps", str(STEPS),
            "--ckpt-every", str(CKPT_EVERY), "--seed", "1234", *extra]


def run_lora(env: dict, out: Path, *extra: str, timeout: float = 300) -> subprocess.CompletedProcess:
    return subprocess.run(lora_cmd(out, *extra), env=env, capture_output=True, text=True, timeout=T(timeout))


def _children() -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat", "rb") as fh:
                stat = fh.read()
        except OSError:
            continue
        # comm may hold spaces and parens: ppid is the second field after the last ')'.
        ppid = int(stat.rsplit(b")", 1)[1].split()[1])
        kids.setdefault(ppid, []).append(int(d))
    return kids


class ProcWatch:
    """Records the argv of every process descended from `root` while it runs, by polling /proc. The first scan runs
    in the constructor, while root is known to exist: a run that refuses fast (run.sh's gpu-env check) could end
    before the polling thread's first scan under load, and the log came back empty (orchd harness, 2026-11-04,
    test_ld_library_path_only_system_gpu_dirs). A child that lives less than one poll can still be missed;
    the stages, filters and pytest run far longer."""

    def __init__(self, root: int, period: float = 0.02) -> None:
        self.root, self.period = root, period
        self.argv: dict[int, bytes] = {}
        self.environ: dict[int, bytes] = {}  # the environment of each process's last exec
        self._stop = threading.Event()
        self._scan()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _scan(self) -> None:
        kids, todo, seen = _children(), [self.root], set()
        while todo:
            pid = todo.pop()
            if pid in seen:
                continue
            seen.add(pid)
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as fh:
                    cmd = fh.read()
            except OSError:
                cmd = b""
            if cmd:
                self.argv[pid] = cmd
                try:
                    with open(f"/proc/{pid}/environ", "rb") as fh:
                        self.environ[pid] = fh.read()
                except OSError:
                    pass
            todo += kids.get(pid, [])

    def _run(self) -> None:
        while not self._stop.is_set():
            self._scan()
            self._stop.wait(self.period)

    def stop(self) -> dict[int, bytes]:
        self._stop.set()
        self._thread.join()
        return self.argv


class Live:
    """A subprocess whose merged output is read line by line with arrival times; with watch=True
    the argv of its descendants is recorded too (ProcWatch)."""

    def __init__(self, cmd: list[str], env: dict, cwd: Path | None = None, watch: bool = False) -> None:
        self.proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     bufsize=1, cwd=cwd)
        self.watch = ProcWatch(self.proc.pid) if watch else None
        self.lines: list[tuple[float, str]] = []

    def wait_for(self, pattern: str, timeout: float = 240) -> str:
        deadline = time.monotonic() + T(timeout)
        rx = re.compile(pattern)
        assert self.proc.stdout is not None
        while time.monotonic() < deadline:
            ln = self.proc.stdout.readline()
            if not ln:
                raise AssertionError(f"exited before {pattern!r}:\n{self.text()}")
            self.lines.append((time.monotonic(), ln.rstrip("\n")))
            if rx.search(ln):
                return ln
        raise AssertionError(f"timed out waiting for {pattern!r}:\n{self.text()}")

    def finish(self, timeout: float = 240) -> int:
        assert self.proc.stdout is not None
        try:
            for ln in self.proc.stdout:
                self.lines.append((time.monotonic(), ln.rstrip("\n")))
            return self.proc.wait(timeout=T(timeout))
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            if self.watch is not None:
                self.watch.stop()

    def text(self) -> str:
        return "\n".join(ln for _, ln in self.lines)


def ckpts(out: Path) -> list[Path]:
    return sorted((out / "ckpt").glob("step-*.age"))


def read_ckpt(keys: Keys, path: Path) -> dict:
    return keys.vault(path.parent).load_torch(path)


def read_log(keys: Keys, out: Path) -> list[dict]:
    return [json.loads(ln) for ln in keys.decrypt(out / "log.jsonl.age").decode().splitlines()]


def copy_bundle(dst: Path) -> Path:
    """The files manifest.py would bundle, as they would sit in the synced home on the node."""
    import manifest

    for e in manifest.entries(BELLA):
        p = dst / e.path
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BELLA / e.path, p)
    return dst


def record_bundle(bundle: Path, sha: str | None = None, home: Path | None = None) -> Path:
    """What the launcher cell writes before it extracts: the uploaded tarball's sha256, which launch.py requires on
    every start, in <home>/.cache/clara/bundle.sha256 where launch.py looks by default (without `home`, in
    <bundle>/../bundle.sha256, for a test that passes its record). Without a tarball, the sha256 of the bundle's
    BUNDLE.json stands in."""
    sha = sha or hashlib.sha256((bundle / "BUNDLE.json").read_bytes()).hexdigest()
    out = home / ".cache" / "clara" / "bundle.sha256" if home is not None else bundle.parent / "bundle.sha256"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(sha + "\n")
    return out


def shipped(src: Path = BELLA) -> bool:
    """src is an unpacked cut (the bundle on the node): every cut holds BUNDLE.json, a git checkout never tracks it."""
    return os.path.lexists(src / "BUNDLE.json")


def node_skip(key: str, why: str) -> None:
    """A test that cannot run here. In a cut, the bundle on the node, it skips with
    gate.NODE_SKIPS[key] word for word, the one kind of skip the gate admits, and counts it on its pass line; in a
    development checkout it fails with WHY, so a development host that lost the tool still goes red."""
    import gate
    import pytest

    if shipped(BELLA):
        pytest.skip(gate.NODE_SKIPS[key])
    pytest.fail(why)


def cut(src: Path, out: Path) -> dict:
    """The upload tarball of src. An unpacked cut is re-packed from its verified tree (manifest.write_shipped; no git:
    on the node it sits in an ignored dir of the home repo); a checkout is cut from git at HEAD, as the operator host cuts it.
    Either refuses rather than falls back: a shipped tree that differs from its BUNDLE.json, or a dirty checkout."""
    import manifest

    return manifest.write_shipped(src, out) if shipped(src) else manifest.write_bundle(src, out)


_CUT_BELLA: list[bytes] = []
_CUT_LOCK = threading.Lock()


def cut_bella(out: Path) -> Path:
    """cut(BELLA, out), cut for real once per process and copied after. A cut is reproducible (manifest.write_bundle:
    two cuts of one commit are byte-identical; write_shipped re-packs the shipped bytes) and no test changes BELLA, so
    each copy is the tarball a fresh cut would write, and the first call runs every check a cut runs. Each cut took
    about 14 s at load 110 (2026-11-15), and test_preflight alone made dozens through session_home."""
    with _CUT_LOCK:
        if not _CUT_BELLA:
            cut(BELLA, out)
            _CUT_BELLA.append(out.read_bytes())
            return out
    out.write_bytes(_CUT_BELLA[0])
    return out


def session_bundle(home: Path) -> Path:
    """Where session_home unpacks the bundle for `home`: venv_root(home.parent)/clara-<uid>/bella, as the launcher
    cell unpacks into BELLA_VENV_ROOT/clara-<uid>/bella on local disk."""
    return session_venv(venv_root(home.parent)).parent / "bella"


def session_home(home: Path, record: bool = False) -> Path:
    """The documented testbed layout (README.md): home is a git repo that ignores .cache/, the
    launcher notebook and JupyterLab's checkpoint of it sit in ~/proyectos/p, and the bundle is
    unpacked from bella.tar.gz into the local-disk dir beside the session venv,
    BELLA_VENV_ROOT/clara-<uid>/bella (here venv_root(home.parent), clara-<uid> 0700), and the tarball
    deleted. With `record`, the tarball's sha256 is recorded in ~/.cache/clara/bundle.sha256 first, as
    the launcher cell does (a launch needs it; a dry run does not). Returns the bundle."""
    import tarfile

    work = home / "proyectos" / "p"
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(home)], check=True)
    (home / ".gitignore").write_text(".cache/\n")
    tarball = work / "bella.tar.gz"
    cut_bella(tarball)
    (home / ".cache" / "clara").mkdir(parents=True, exist_ok=True)
    local = session_bundle(home).parent
    sha = hashlib.sha256(tarball.read_bytes()).hexdigest()
    with tarfile.open(tarball) as tar:
        tar.extractall(local, filter="data")
    tarball.unlink()
    if record:
        record_bundle(local / "bella", sha, home)
    for dst in (work / "bella-launcher.ipynb", work / ".ipynb_checkpoints" / "bella-launcher-checkpoint.ipynb"):
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(BELLA / "bella-launcher.ipynb", dst)
    return local / "bella"


def evalpack_record(src: Path) -> dict | None:
    """src's BUNDLE.json `evalpack` record, or None: a checkout has no BUNDLE.json, a test tree no pack."""
    try:
        info = json.loads((src / "BUNDLE.json").read_bytes())
    except (OSError, ValueError):
        return None
    return info.get("evalpack") if isinstance(info, dict) else None


def bundle_record(bundle: Path, source: Path = BELLA, evalpack: dict | None = None) -> dict:
    """BUNDLE.json for the bundle as it now is, as manifest.py bundle would write it. evalpack/ and its record travel
    together (gate.evalpack_problems refuses one without the other): a bundle holding evalpack/ gets `evalpack`, else
    the record its own BUNDLE.json carries, else that of `source`, the tree it was copied from (in a cut on the node,
    the shipped bundle); one without evalpack/ gets none. evalpack/ with no record to carry is a fixture bug."""
    import gate
    import manifest

    info = manifest.bundle_info(bundle, manifest.entries(bundle))
    if os.path.lexists(bundle / gate.EVALPACK):
        pack = evalpack or evalpack_record(bundle) or evalpack_record(source)
        if pack is None:
            raise AssertionError(f"{bundle}: {gate.EVALPACK}/ present but no evalpack record to carry")
        info["evalpack"] = pack
    return info


FIXED_SCALE_RE = re.compile(r"^CALIBRATION_FIXED_SCALE: float \| None = .*$", re.M)


def fix_calibration(bundle: Path) -> bool:
    """Set the copy's gate.py CALIBRATION_FIXED_SCALE to this suite's time_scale(), so a nested gate.py run takes it
    instead of measuring for 25 s. Never the tree the suite runs from, nor a symlink; a fresh inode, so a hard link
    to the source keeps the source as it is. Whether it changed the file."""
    g = bundle / "gate.py"
    if g.is_symlink() or not g.is_file() or g.resolve() == (BELLA / "gate.py").resolve():
        return False
    text = g.read_text()
    new = FIXED_SCALE_RE.sub(f"CALIBRATION_FIXED_SCALE: float | None = {time_scale()!r}", text, count=1)
    if new == text:
        return False
    tmp = g.with_name(g.name + ".fix")
    tmp.write_text(new)
    shutil.copymode(g, tmp)
    os.replace(tmp, g)
    return True


def stamp_bundle(bundle: Path, source: Path = BELLA, evalpack: dict | None = None) -> Path:
    """Write BUNDLE.json for the bundle as it now is (bundle_record), after fix_calibration."""
    fix_calibration(bundle)
    out = bundle / "BUNDLE.json"
    out.write_text(json.dumps(bundle_record(bundle, source, evalpack), indent=1) + "\n")
    return out


def plant_evalpack(bundle: Path) -> dict:
    """Give a copied bundle an evalpack/ as every real cut has one, and return its record: the shipped bundle's own
    (already copied, in a cut) or, in a checkout, a small synthetic pack built with manifest.evalpack_info, so the operator host
    exercises the same gate paths the node does. Stamp with stamp_bundle(bundle, evalpack=<the record>)."""
    import gate
    import manifest

    if os.path.lexists(bundle / gate.EVALPACK) and (pack := evalpack_record(BELLA)) is not None:
        return pack
    files = [("evals/agent/__init__.py", b'"""Synthetic evalpack source (bella_testlib.plant_evalpack)."""\n', False),
             ("training/sources/manifest.json", b'{"sources": []}\n', False)]
    for rel, data, _ in files:
        p = bundle / gate.EVALPACK / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return manifest.evalpack_info("0" * 40, files)


def running_session_venv() -> dict | None:
    """The record gate.py seal-venv wrote for the venv this interpreter runs from, when it is a session venv: the
    contract suite on the node runs from /tmp/clara-<uid>/venv. None on the operator host (uv's env is not one)."""
    import node_check

    rec = Path(sys.prefix) / node_check.VENV_RECORD
    if sys.prefix == sys.base_prefix or not rec.is_file() or rec.is_symlink():
        return None
    return json.loads(rec.read_text())


def image_python() -> str:
    """The image interpreter fixtures build venvs from, seal and pin in image.toml: the base of the one the running
    session venv was sealed from (on the node /usr/bin/python3.11: run.sh refuses a pinned interpreter under /tmp,
    where /tmp/venv-sesion/bin/python is), else this interpreter (the operator host, where uv's env stands in for the image)."""
    rec = running_session_venv()
    return os.path.realpath(rec["image_python"]["path"]) if rec is not None else sys.executable


def image_session_venv() -> str | None:
    """The image venv for image.toml's session_venv: the venv the running session venv's image interpreter runs from
    (/tmp/venv-sesion on the node), else image_venv()'s."""
    rec = running_session_venv()
    if rec is not None:
        venv = Path(rec["image_python"]["path"]).parent.parent
        if (venv / "pyvenv.cfg").is_file():
            return str(venv)
    return image_venv()


def image_sites() -> list[str]:
    """The image's site dirs, as session_setup.sh hands them to seal-venv: the running session venv's recorded ones
    (a testbed run: its own site-packages sits under /tmp, which seal-venv refuses as an image site),
    else this interpreter's."""
    rec = running_session_venv()
    if rec is not None:
        return list(rec["image_sites"])
    return [p for p in sys.path if p.endswith(("site-packages", "dist-packages"))]


_SESSION_LIB: list[Path] = []


def session_lib_copy() -> Path | None:
    """A read-only copy, once per process, of the running session venv's lib (the hash-locked wheels install.py put
    there; pyrage and pytest come from nowhere else on the node), on the temp dir's filesystem so that each fixture
    venv takes hard links to it. None off a session venv: there the image's sites hold everything."""
    import node_check

    if running_session_venv() is None:
        return None
    if not _SESSION_LIB:
        src = Path(sys.prefix) / node_check.SITE_REL
        dst = Path(tempfile.mkdtemp(prefix="bella-test-lib-")) / "site-packages"
        shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(node_check.IMAGE_PTH, "__pycache__"))
        for dirpath, _, filenames in os.walk(dst):
            for n in filenames:
                os.chmod(os.path.join(dirpath, n), 0o444)  # a test writing into a shared inode fails, never leaks
        _SESSION_LIB.append(dst)
    return _SESSION_LIB[0]


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_session_venv(venv: Path) -> Path:
    """A session venv as session_setup.sh builds it from the image: a venv of the image interpreter, the image's site
    dirs reached through _bella_image.pth, recorded by gate.py seal-venv, and in its lib the hash-locked wheels the
    running session venv holds (none on the operator host). Never this interpreter's own site-packages: on the node that is the
    live session venv's, under /tmp. Returns its site-packages (PYLIB)."""
    py = image_python()
    subprocess.run([py, "-I", "-m", "venv", "--without-pip", str(venv)], check=True, timeout=T(120))
    pylib = venv / "lib" / "python3.11" / "site-packages"
    if (wheels := session_lib_copy()) is not None:
        shutil.copytree(wheels, pylib, symlinks=True, dirs_exist_ok=True, copy_function=_link_or_copy)
    subprocess.run([str(venv / "bin" / "python"), "-I", "-S", "-B", str(BELLA / "gate.py"), "seal-venv",
                    "--image-python", py, str(venv), *image_sites()], check=True, timeout=T(120))
    return pylib


def image_venv(prefix: str = sys.prefix, torch_origin: str | None = None) -> str | None:
    """The venv that holds the image's packages, as image.toml's session_venv names it: the one torch is installed in.
    On the operator host that is the running venv (uv's, sys.prefix). On the node gate the suite runs from the session venv,
    /tmp/clara-<uid>/venv, which reaches the image venv /tmp/venv-sesion through _bella_image.pth: naming sys.prefix
    there made every real run refuse the image site dir as scratch. None: no venv."""
    if torch_origin is None:
        import importlib.util

        spec = importlib.util.find_spec("torch")
        torch_origin = spec.origin if spec is not None and spec.origin else None
    if torch_origin is not None:
        site = Path(torch_origin).parent.parent  # <venv>/lib/python3.X/site-packages/torch/__init__.py
        venv = site.parent.parent.parent
        if site.name == "site-packages" and (venv / "pyvenv.cfg").is_file():
            return str(venv)
    return prefix if (Path(prefix) / "pyvenv.cfg").is_file() else None


def pin_image(bundle: Path, python: str | None = None) -> None:
    """Fill image.toml with the interpreter the tests build venvs from, as Clara does from the
    first session, and name the image's own venv as session_venv (image_venv), which launch.py
    checks the layout of before a real run (venv_layout_problem) and run.sh takes the job
    interpreter from. The interpreter is image_python(), the one make_session_venv builds from."""
    python = python or image_python()
    text = re.sub(r'(?m)^python = ".*"$', f'python = "{python}"', (bundle / "image.toml").read_text())
    if (sv := image_session_venv()) is not None:
        text = re.sub(r'(?m)^session_venv = ".*"$', f'session_venv = "{sv}"', text)
    (bundle / "image.toml").write_text(text)


def real_run(keys: Keys, root: Path, recipient: bool = True) -> tuple[Path, dict, Path]:
    """A bundle copy and environment for a real (non-dry) run.sh: the test's operator recipient in the
    copy's keys/recipient.txt (unless recipient=False: the committed placeholder), a session venv,
    no BELLA_RECIPIENT_FILE or BELLA_DRY_RUN (run.sh drops everything but HOME and its short list,
    so outputs land in keys.real_out), and a BUNDLE.json for the copy (restamp it with
    stamp_bundle after changing a file). Returns (run.sh, env, bundle)."""
    bundle = copy_bundle(root / "bundle" / "bella")
    if recipient:
        (bundle / "keys" / "recipient.txt").write_text(f"{keys.operator.to_public()}\n")
    pin_image(bundle)
    # This host has no GPU, and tests no network: a launch.py run 1 of this copy runs a preflight that passes.
    with open(bundle / "a100_check.py", "a") as fh:
        fh.write(PREFLIGHT_STUB)
    stamp_bundle(bundle)
    record_bundle(bundle, home=keys.root / "home")
    # The documented layout: home is a git repo that ignores .cache/. run.sh derives the venv from
    # BELLA_VENV_ROOT on a real run; CLARA_VENV here is for the tests only.
    home = keys.root / "home"
    if not (home / ".git").exists():
        subprocess.run(["git", "init", "-q", str(home)], check=True)
        (home / ".gitignore").write_text(".cache/\n")
    venv = keys.venv
    if not (venv / "bin" / "python").exists():  # env.sh may have made the empty dir
        make_session_venv(venv)
    # A session that has just started: run 1's time check passes (the heuristic would read this box's oldest process).
    env = make_env(keys, CLARA_VENV=str(venv),
                   BELLA_SESSION_START_UTC=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    del env["BELLA_RECIPIENT_FILE"], env["BELLA_DRY_RUN"]
    return bundle / "run.sh", env, bundle


# Appended to a real_run copy's a100_check.py: preflight() passes and says it is a stand-in; the checks themselves are
# tests/test_a100_check.py's.
PREFLIGHT_STUB = """

def preflight(environ, config, dry, say, bundle=HERE, **_):  # bella_testlib.real_run: no GPU, no network
    say("launch: preflight stubbed by bella_testlib.real_run (no GPU, no network on the test host)")
    return None
"""


# A stand-in for huggingface_hub.HfApi backed by FAKE_HF_DIR, installed by sitecustomize in a
# subprocess, so hub.HfStore runs unchanged and really reads the token from the environment.
FAKE_HF_SITECUSTOMIZE = """
import os
if os.environ.get("FAKE_HF_DIR"):
    from pathlib import Path
    import types
    import huggingface_hub

    class FakeHfApi:
        def __init__(self, token=None):
            want = os.environ[os.environ.get("CLARA_HF_TOKEN_ENV") or "HF_TOKEN"]
            if token != want:
                raise SystemExit("fake hub: wrong token")
            self.root = Path(os.environ["FAKE_HF_DIR"])
            self.root.mkdir(parents=True, exist_ok=True)

        def repo_info(self, repo_id, repo_type=None):
            return types.SimpleNamespace(private=True)

        def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None):
            dst = self.root / path_in_repo
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(path_or_fileobj).read_bytes())

        def list_repo_files(self, repo_id, repo_type=None):
            return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())

        def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None, cache_dir=None):
            # Like the real one: cleartext metadata next to the file under local_dir.
            meta = Path(local_dir) / ".cache" / "huggingface" / "download" / (filename + ".metadata")
            meta.parent.mkdir(parents=True, exist_ok=True)
            meta.write_text("etag " + filename + "\\n")
            dst = Path(local_dir) / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((self.root / filename).read_bytes())
            return str(dst)

    huggingface_hub.HfApi = FakeHfApi
"""


def hf_drill(bella: Path, keys: Keys, root: Path, env: dict) -> dict:
    """lora_smoke.py from `bella` against the fake HF hub: a run killed at step 6 that pushes its
    checkpoints, then a fresh CLARA_OUT resuming with --resume-from hf. Output, argv of every
    process, and the run dirs."""
    site = root / "fake-hf-site"
    site.mkdir(parents=True, exist_ok=True)
    (site / "sitecustomize.py").write_text(FAKE_HF_SITECUSTOMIZE)
    env = {**env, "PYTHONPATH": str(site), "FAKE_HF_DIR": str(root / "fake-hf")}
    d = {"texts": [], "argv": [], "codes": [], "outs": [root / "hf-a", root / "hf-b"]}
    for out, extra in zip(d["outs"], (["--kill-at-step", "6"], ["--resume-from", "hf"])):
        live = Live(lora_cmd(out, "--hub", "org/repo", *extra, bella=bella), env, watch=True)
        d["codes"].append(live.finish(timeout=300))
        d["texts"].append(live.text())
        d["argv"] += list(live.watch.argv.values())
    d["hub"] = root / "fake-hf"
    return d


def leaks(secrets: list[str], texts: list[str], argv: list[bytes], files: list[Path], keys: Keys) -> list[str]:
    """Where any of `secrets` shows up: output, a process's argv, a file, or inside an age file the
    job key opens."""
    raw = [v.encode() for v in secrets]
    found = [f"output: {v[:6]!r}..." for v in raw for t in texts if v in t.encode()]
    found += [f"argv: {a[:80]!r}" for a in argv for v in raw if v in a]
    for p in files:
        data = p.read_bytes()
        if data.startswith(b"age-encryption.org/v1\n"):
            try:
                data = keys.decrypt(p)
            except (pyrage.DecryptError, OSError):
                pass
        found += [f"file: {p}" for v in raw if v in data]
    return found


# launch_panel.js's comm messages, built from launch.PANEL_MSG: the kernel test's second client sends these, and
# tests/test_launch_panel.py checks that the JS sends exactly these contents.
def panel_open_content(comm_id: str, target: str | None = None, data: dict | None = None) -> dict:
    import launch

    return {"comm_id": comm_id, "target_name": target or launch.PANEL_MSG["target"], "data": data or {}}


def panel_submit_content(comm_id: str, value: str) -> dict:
    import launch

    return {"comm_id": comm_id, "data": {launch.PANEL_MSG["blob"]: value}}


def node() -> str | None:
    """node on PATH, for the panel's JavaScript tests (skipped without it)."""
    return shutil.which("node")


# A stand-in for a run that holds a job's run lock (runlock.py), as an orphaned run.sh does: its own session, the
# record run.sh writes, and with ignore_term a SIGTERM it never answers (stop-job's SIGKILL path).
HOLD_LOCK = r"""
import fcntl, os, signal, sys, time
if sys.argv[2] == "ignore-term":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
fcntl.flock(fd, fcntl.LOCK_EX)
os.ftruncate(fd, 0)
os.pwrite(fd, f"pid {os.getpid()} pgid {os.getpgid(0)}\n".encode(), 0)
print("ready", flush=True)
time.sleep(600)
"""


def hold_lock(job_dir: Path, ignore_term: bool = False) -> subprocess.Popen:
    """A process holding <job_dir>/run.lock in a process group of its own (its pid), once it has printed ready."""
    job_dir.mkdir(mode=0o700, exist_ok=True)
    proc = subprocess.Popen([sys.executable, "-c", HOLD_LOCK, str(job_dir / "run.lock"),
                             "ignore-term" if ignore_term else "-"], stdout=subprocess.PIPE, text=True,
                            start_new_session=True)
    assert proc.stdout.readline().strip() == "ready"
    return proc
