"""The hub stack in the session lock: huggingface-hub and its HTTP client
are == and hash-locked at the test image's versions, installed in front of the image; node_check's hub smoke and
Requires-Dist guard refuse a broken stack before any key is read. Fake site dirs stand in for the node's image and
the session lib; their dist-info METADATA is the uv env's own, so the requirements are the real wheels'."""

import hashlib
import importlib.metadata as md
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

import bella_testlib as lib
import install
import node_check

# The hub stack as locked: huggingface-hub 2.4.0, its Requires-Dist the image cannot be relied on to hold, and its
# HTTP client's closure.
HUB_STACK = {"huggingface-hub": "2.4.0", "httpx2": "2.16.0", "httpcore2": "2.16.0", "truststore": "0.10.5",
             "hf-xet": "1.7.1", "click": "8.5.0", "anyio": "4.15.1", "idna": "3.20", "h11": "0.16.0",
             "typing-extensions": "4.16.0"}
IMAGE_TOML = tomllib.loads((lib.BELLA / "image.toml").read_text())


def uv_lock_versions() -> dict[str, str]:
    """bella/uv.lock: the resolution the test image installs as constraints."""
    lock = tomllib.loads((lib.BELLA / "uv.lock").read_text())
    return {install.norm(p["name"]): p["version"] for p in lock["package"] if "version" in p}


def copy_dist(name: str, site: Path, version: str | None = None) -> None:
    """name's dist-info METADATA from the uv env into site (a dist-info with no files), optionally at another version."""
    d = md.distribution(name)
    meta = d.read_text("METADATA")
    if version is not None:
        meta = re.sub(r"(?m)^Version: .*$", f"Version: {version}", meta, count=1)
    di = site / f"{install.norm(name).replace('-', '_')}-{version or d.version}.dist-info"
    di.mkdir(parents=True)
    (di / "METADATA").write_text(meta)


def fake_dist(site: Path, name: str, version: str, requires: list[str] = (), module: str | None = None,
              code: str = "") -> None:
    di = site / f"{name.replace('-', '_')}-{version}.dist-info"
    di.mkdir(parents=True)
    (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
                                 + "".join(f"Requires-Dist: {r}\n" for r in requires))
    if module:
        (site / module).mkdir(exist_ok=True)
        (site / module / "__init__.py").write_text(code or f"__version__ = {version!r}\n")


def lock_and_image(tmp_path: Path, drop=(), image_extra: dict | None = None) -> tuple[Path, Path, dict]:
    """A session lib holding every locked distribution but `drop` (the uv env's METADATA), and an image holding every
    other distribution of the uv env, plus image_extra {name: version} (an older copy of a locked one, as a node
    image might hold). Returns (target, image, lock)."""
    lock = {n: v for n, v in install.read_lock().items() if n not in drop}
    target, image = tmp_path / "pylib", tmp_path / "image-site"
    target.mkdir()
    image.mkdir()
    for name in lock:
        copy_dist(name, target)
    locked = set(install.read_lock())
    for d in md.distributions():
        n = install.norm(d.metadata["Name"] or "")
        if n and n not in locked and not list(image.glob(f"{n.replace('-', '_')}-*.dist-info")):
            copy_dist(n, image)
    for name, version in (image_extra or {}).items():
        copy_dist(name, image, version)
    return target, image, lock


@pytest.mark.contract
def test_the_hub_stack_is_locked_at_the_test_images_versions():
    """Every hub-stack entry is the version bella/uv.lock resolves, which the test image installs as its constraints:
    the node runs what was tested."""
    lock = install.read_lock()
    assert {n: lock[n][0] for n in HUB_STACK if n in lock} == HUB_STACK
    resolved = uv_lock_versions()
    assert {n: resolved[n] for n in HUB_STACK} == HUB_STACK
    for name in HUB_STACK:
        version, hashes = lock[name]
        assert len(hashes) == 1 and re.fullmatch(r"[0-9a-f]{64}", hashes[0]), name
        # The wheel hash is one bella/uv.lock records for that release: the very file the test image installs.
        assert hashes[0] in (lib.BELLA / "uv.lock").read_text(), name


@pytest.mark.contract
def test_the_hub_stack_left_the_image_and_is_never_protected():
    """No moved package is an image pin any more, and none is weakened: each is == with a hash in the lock. The image
    stack proper (torch, transformers, accelerate, datasets) stays the image's and PROTECTED."""
    pins = {install.norm(k) for k in IMAGE_TOML["packages"]}
    assert not pins & set(HUB_STACK), pins & set(HUB_STACK)
    assert not set(HUB_STACK) & install.PROTECTED
    assert {"torch", "transformers", "accelerate", "datasets"} <= install.PROTECTED & pins
    assert "huggingface_hub" not in node_check.PROTECTED_IMPORTS
    text = (lib.BELLA / "requirements-bella.txt").read_text()
    for name, version in HUB_STACK.items():
        assert re.search(rf"^{re.escape(name)}=={re.escape(version)} \\\n    --hash=sha256:[0-9a-f]{{64}}$", text, re.M)


@pytest.mark.contract
def test_the_hub_stacks_requirements_are_all_locked_or_image_pins():
    """Each Requires-Dist (linux, cp311, no extras) of the locked hub stack, as the uv env's wheels declare it, names a
    locked distribution or an image.toml [packages] entry: nothing the hub needs is left to chance."""
    from packaging.requirements import Requirement

    covered = set(install.read_lock()) | {install.norm(k) for k in IMAGE_TOML["packages"]}
    for name in HUB_STACK:
        for r in md.distribution(name).requires or []:
            req = Requirement(r)
            if req.marker and not req.marker.evaluate(install.NODE_MARKERS):
                continue
            assert install.norm(req.name) in covered, f"{name} needs {req}: neither locked nor an image pin"


@pytest.mark.contract
def test_the_attempt_6_image_gets_the_locked_hub_stack_in_front_and_passes_the_guard(tmp_path):
    """a testbed run's image: huggingface-hub at a 1.x release, h11, anyio and idna present, no httpx2, httpcore2 or
    truststore. The session install plan puts the whole locked hub stack in the target, every command hash-locked and
    --no-deps, and none refused as an image package; with that target first the Requires-Dist guard passes, and the
    hub an import gets is the lock's."""
    lock = install.read_lock()
    assert not set(lock) & install.PROTECTED  # cmd_install's refusal
    target, image, _ = lock_and_image(tmp_path, image_extra={"huggingface-hub": "1.4.1", "h11": "0.14.0",
                                                             "anyio": "4.9.0", "idna": "3.10"})
    req = tmp_path / "r.txt"
    for name in ("huggingface-hub", "httpx2", "httpcore2", "truststore"):
        version, hashes = lock[name]
        assert install.requirement_line(name, version, hashes) == f"{name}=={version} --hash=sha256:{hashes[0]}\n"
        cmd = install.install_cmd(req, tmp_path / name, target)
        assert {"--require-hashes", "--only-binary=:all:", "--no-deps", "--no-index"} <= set(cmd)
        assert cmd[cmd.index("--target") + 1] == str(target)
    assert node_check.requires_problems(lock, target, [str(image)]) == []
    first = install.find_dist("huggingface-hub", [str(target), str(image)])
    assert first.version == "2.4.0" and Path(str(first.locate_file(""))) == target


@pytest.mark.contract
@pytest.mark.parametrize("dropped", ["httpx2", "httpcore2", "truststore", "hf-xet", "click", "anyio", "h11", "idna"])
def test_a_lock_entry_the_hub_stack_needs_removed_is_refused_by_name(tmp_path, dropped):
    """Remove one hub-stack entry from the lock and the session lib (the image does not hold it either, as on CEDIA's
    node for httpx2): node_check's Requires-Dist guard names the package that needs it and the requirement, so the
    run refuses before key entry instead of failing at an import after decrypt."""
    target, image, lock = lock_and_image(tmp_path, drop=[dropped])
    problems = node_check.requires_problems(lock, target, [str(image)])
    assert problems and all(p.endswith(": not installed") for p in problems), problems
    assert all(re.match(rf"\S+ \S+ requires {re.escape(dropped)}\b", p, re.I) or
               re.match(rf"\S+ \S+ requires {re.escape(dropped.replace('-', '_'))}\b", p, re.I) for p in problems), \
        problems
    assert node_check.refuse_tag(problems) == "node-packages"


@pytest.mark.contract
@pytest.mark.parametrize("name, old, needs", [("anyio", "3.7.1", "anyio>=4.10"), ("h11", "0.14.0", "h11>=0.16"),
                                              ("idna", "3.10", "idna>=3.18")])
def test_a_too_old_image_copy_is_shadowed_by_the_lock_and_refused_without_it(tmp_path, name, old, needs):
    """The node's image holds anyio, h11 or idna at a release httpx2 or httpcore2 does not accept. With the lock's copy
    in the session lib, in front, the guard passes; without it the image's is what an import gets, and the guard
    refuses naming the requirement and the version it found."""
    target, image, lock = lock_and_image(tmp_path, image_extra={name: old})
    assert node_check.requires_problems(lock, target, [str(image)]) == []
    shutil.rmtree(next(target.glob(f"{name}-*.dist-info")))
    del lock[name]
    problems = node_check.requires_problems(lock, target, [str(image)])
    assert any(needs in p and p.endswith(f": {old} installed") for p in problems), problems


def test_the_guard_evaluates_markers_for_the_node_not_this_host(tmp_path):
    """A requirement for another platform or Python, or an extra, is skipped; one for linux cp311 is held."""
    target = tmp_path / "pylib"
    fake_dist(target, "fakepkg", "1.0", ["winonly; sys_platform == 'win32'", "oldpy; python_version < '3.10'",
                                         "extraonly; extra == 'cli'", "needed>=2; sys_platform == 'linux'"])
    problems = node_check.requires_problems({"fakepkg": ("1.0", [])}, target, [])
    assert problems == ["fakepkg 1.0 requires needed>=2; sys_platform == \"linux\": not installed"], problems


HUB_CODE = "__version__ = '{v}'\n"
HTTPX2_CODE = "OK = 1\n"


def fake_hub_lib(site: Path, version: str = "2.4.0") -> Path:
    fake_dist(site, "huggingface-hub", version, module="huggingface_hub", code=HUB_CODE.format(v=version))
    fake_dist(site, "httpx2", "2.16.0", module="httpx2", code=HTTPX2_CODE)
    return site


def test_the_hub_smoke_passes_with_the_locked_hub_in_the_session_lib(tmp_path):
    lib_dir = fake_hub_lib(tmp_path / "pylib")
    assert node_check.hub_smoke(lib_dir, modules=("huggingface_hub", "httpx2")) == []


def test_the_hub_smoke_refuses_a_stale_hub_dist_info_first(tmp_path):
    """A 1.x huggingface-hub dist-info first on sys.path (transformers reads the version from it): refused, naming
    both versions."""
    lib_dir = fake_hub_lib(tmp_path / "pylib", "1.4.1")
    problems = node_check.hub_smoke(lib_dir, modules=("huggingface_hub", "httpx2"))
    assert problems == ["hub import smoke: huggingface-hub 1.4.1 is the first on sys.path, 2.4.0 locked"], problems
    assert node_check.refuse_tag(problems) == "node-imports"


def test_the_hub_smoke_refuses_the_images_hub(tmp_path):
    """No hub in the session lib: the import falls through to the interpreter's own site-packages (here the uv env's,
    on the node the image's), and the smoke says the hub and its dist-info are not the lib's."""
    empty = tmp_path / "pylib"
    empty.mkdir()
    problems = node_check.hub_smoke(empty, modules=("huggingface_hub",))
    assert "hub import smoke: the first huggingface-hub dist-info is not in the session lib" in problems, problems
    assert "hub import smoke: huggingface_hub imported from outside the session lib" in problems, problems


def test_the_hub_smoke_refuses_a_failed_import_by_module(tmp_path):
    lib_dir = tmp_path / "pylib"
    fake_dist(lib_dir, "huggingface-hub", "2.4.0", module="huggingface_hub", code="import httpx2_absent_here\n")
    problems = node_check.hub_smoke(lib_dir, modules=("huggingface_hub",))
    assert "hub import smoke: import huggingface_hub failed (ModuleNotFoundError)" in problems, problems


def test_the_hub_smoke_imports_the_real_stack_offline():
    """The real huggingface_hub, httpx2 and transformers from the uv env's site-packages as the session lib: the locked
    hub, imported from it, offline."""
    site = Path(md.distribution("huggingface-hub").locate_file(""))
    assert node_check.hub_smoke(site) == []


def test_the_install_record_carries_seconds_and_wheel_bytes_per_package(tmp_path, monkeypatch):
    """install.py writes each package's install seconds and wheel bytes into .bella-install.json, with the wheel's
    sha256, so run telemetry carries them. pip is stubbed: it drops a wheel whose sha256 is then the locked one."""
    wheel_body = b"PK\x03\x04 fake wheel"
    sha = hashlib.sha256(wheel_body).hexdigest()
    reqs = tmp_path / "requirements-bella.txt"
    reqs.write_text(f"fakepkg==1.0 \\\n    --hash=sha256:{sha}\n")
    monkeypatch.setattr(install, "REQS", reqs)
    read_lock = install.read_lock
    monkeypatch.setattr(install, "read_lock", lambda path=reqs: read_lock(path))

    def run_pip(cmd, timeout):
        if "download" in cmd:
            d = Path(cmd[cmd.index("-d") + 1])
            d.mkdir(parents=True, exist_ok=True)
            (d / "fakepkg-1.0-py3-none-any.whl").write_bytes(wheel_body)
        else:
            t = Path(cmd[cmd.index("--target") + 1])
            fake_dist(t, "fakepkg", "1.0")

    monkeypatch.setattr(install, "run_pip", run_pip)
    target = tmp_path / "pylib"
    assert install.main(["--target", str(target), "--heartbeat-interval", "60"]) == 0
    rec = json.loads((target / install.RECORD_NAME).read_text())
    pkg = rec["packages"]["fakepkg"]
    assert pkg["wheel_bytes"] == len(wheel_body) and pkg["sha256"] == sha and pkg["seconds"] >= 0, pkg


# -- a stalled download (a testbed run: pluggy, 12/17, held the whole 900 s budget) -----------------------------------

FAKE_PIP = r'''
import json, os, pathlib, sys, time
args = sys.argv[1:]
state = pathlib.Path(os.environ["FAKE_PIP_STATE"])
req = pathlib.Path(args[args.index("-r") + 1])
name = req.read_text().split("==")[0]
if "download" in args:
    calls = json.loads((state / "calls.json").read_text()) if (state / "calls.json").exists() else {}
    calls[name] = calls.get(name, 0) + 1
    (state / "calls.json").write_text(json.dumps(calls))
    stall = json.loads((state / "stall.json").read_text())
    if stall.get(name, 0) < 0 or calls[name] <= stall.get(name, 0):
        time.sleep(60)  # the index accepted the connection and sends nothing
    d = pathlib.Path(args[args.index("-d") + 1])
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}-1.0-py3-none-any.whl").write_bytes(f"PK fake {name}".encode())
else:
    t = pathlib.Path(args[args.index("--target") + 1])
    di = t / f"{name}-1.0.dist-info"
    di.mkdir(parents=True, exist_ok=True)
    (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
'''


def fake_index(tmp_path, monkeypatch, stall: dict) -> Path:
    """A lock of three fake packages and a pip whose download of each package in `stall` hangs for its first N calls
    (-1: every call), with the real run_pip and its timeouts; install.py's per-download timeout at 1 s, no backoff."""
    names = ["fakea", "fakeb", "fakec"]
    reqs = tmp_path / "requirements-bella.txt"
    reqs.write_text("".join(f"{n}==1.0 \\\n    --hash=sha256:{hashlib.sha256(f'PK fake {n}'.encode()).hexdigest()}\n"
                            for n in names))
    monkeypatch.setattr(install, "REQS", reqs)
    read_lock = install.read_lock
    monkeypatch.setattr(install, "read_lock", lambda path=reqs: read_lock(path))
    pip = tmp_path / "fake_pip.py"
    pip.write_text(FAKE_PIP)
    state = tmp_path / "pip-state"
    state.mkdir()
    (state / "stall.json").write_text(json.dumps(stall))
    monkeypatch.setenv("FAKE_PIP_STATE", str(state))
    monkeypatch.setattr(install, "pip_base", lambda: [sys.executable, str(pip)])
    monkeypatch.setattr(install, "DOWNLOAD_TIMEOUT_S", 1.0)
    monkeypatch.setattr(install, "BACKOFF_S", (0.0, 0.0))
    return state


def calls(state: Path) -> dict:
    return json.loads((state / "calls.json").read_text())


def test_a_download_that_stalls_once_is_retried_and_all_install_within_the_budget(tmp_path, monkeypatch, capsys):
    state = fake_index(tmp_path, monkeypatch, {"fakeb": 1})
    target = tmp_path / "pylib"
    assert install.main(["--target", str(target), "--budget", "30", "--heartbeat-interval", "60"]) == 0
    assert calls(state) == {"fakea": 1, "fakeb": 2, "fakec": 1}
    rec = json.loads((target / install.RECORD_NAME).read_text())
    assert sorted(rec["packages"]) == ["fakea", "fakeb", "fakec"], rec
    err = capsys.readouterr().err
    assert "install: download of fakeb (2/3) did not finish in 1 s (try 1 of 3); retrying" in err, err


def test_a_download_that_always_stalls_ends_at_the_budget_naming_the_resume_command(tmp_path, monkeypatch, capsys):
    """The budget runs out during fakeb's tries: exit 4 and the command that resumes on the same target. The resume,
    the index answering again, skips fakea (installed, its wheel hash the lock's) and installs the rest."""
    state = fake_index(tmp_path, monkeypatch, {"fakeb": -1})
    target = tmp_path / "pylib"
    assert install.main(["--target", str(target), "--budget", "2.5", "--heartbeat-interval", "60"]) == 4
    err = capsys.readouterr().err
    resume = f"{sys.executable} {install.HERE / 'install.py'} --target {target} --budget 2.5"
    assert "install: budget of 2 s spent during download of fakeb (2/3)" in err and resume in err, err
    assert calls(state) == {"fakea": 1, "fakeb": 3}
    (state / "stall.json").write_text("{}")
    assert install.main(["--target", str(target), "--budget", "30", "--heartbeat-interval", "60"]) == 0
    out = capsys.readouterr().out
    assert f"install: fakea==1.0 already in {target}" in out and calls(state) == {"fakea": 1, "fakeb": 4, "fakec": 1}


def test_a_download_that_stalls_on_every_try_stops_before_the_budget(tmp_path, monkeypatch, capsys):
    state = fake_index(tmp_path, monkeypatch, {"fakea": -1})
    target = tmp_path / "pylib"
    assert install.main(["--target", str(target), "--budget", "60", "--heartbeat-interval", "60"]) == 4
    err = capsys.readouterr().err
    assert calls(state) == {"fakea": install.DOWNLOAD_TRIES}
    assert f"install: download of fakea (1/3) did not finish in 1 s, {install.DOWNLOAD_TRIES} tries" in err, err
    assert f"--target {target} --budget 60" in err, err


def test_a_recorded_package_whose_wheel_hash_is_not_the_locks_is_installed_again(tmp_path, monkeypatch):
    state = fake_index(tmp_path, monkeypatch, {})
    target = tmp_path / "pylib"
    assert install.main(["--target", str(target), "--heartbeat-interval", "60"]) == 0
    rec_path = target / install.RECORD_NAME
    rec = json.loads(rec_path.read_text())
    rec["packages"]["fakea"]["sha256"] = "0" * 64
    rec_path.write_text(json.dumps(rec))
    assert install.main(["--target", str(target), "--heartbeat-interval", "60"]) == 0
    assert calls(state) == {"fakea": 2, "fakeb": 1, "fakec": 1}


def test_the_default_budget_and_the_per_download_bounds():
    """900 s stays: a testbed launch's 17 packages took 56.2 s once nothing stalled; one package's worst case is 3 tries of
    120 s plus 20 s backoff."""
    assert install.BUDGET_S == 900.0 and install.DOWNLOAD_TIMEOUT_S == 120.0 and install.DOWNLOAD_TRIES == 3
    assert install.BACKOFF_S == (5.0, 15.0)
