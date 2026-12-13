"""tools/import_smoke.py and node_check's import pins: every distribution the job imports is in the
hash lock or image.toml [packages], with planted distributions for the refusals. The checks against
the real closure and its RECORD hashes are image_bound: they run on image.toml's session_venv (the
node, or the test image) and skip elsewhere, naming what is missing (conftest.py). Each smoke run imports torch and transformers (~20 s), so runs
whose inputs are byte-identical share one result (see Node.smoke)."""

import ast
import base64
import hashlib
import importlib.metadata as md
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import bella_testlib as lib
import install
import node_check

sys.path.insert(0, str(lib.BELLA / "tools"))
import import_smoke  # noqa: E402
import verify_image  # noqa: E402

SMOKE = lib.BELLA / "tools" / "import_smoke.py"
VERIFY = lib.BELLA / "tools" / "verify_image.py"
COMMITTED = tomllib.loads((lib.BELLA / "image.toml").read_text())
CUDA_ONLY = {verify_image.norm(n) for n in COMMITTED["cuda_only"]}
NEEDED = sorted({verify_image.norm(n) for n in COMMITTED["packages"]} - CUDA_ONLY)
LINE = re.compile(r"^import: (\S+) (\S+) (lock|image|unpinned) record_sha256 ([0-9a-f]{64}|None)$")
HEX64 = re.compile(r"[0-9a-f]{64}")
SMOKE_CACHE: dict[str, dict] = {}
RUN_SMOKE = node_check.run_smoke


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def smoke(*args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not lib.scrub(k)}
    return subprocess.run([sys.executable, "-I", str(SMOKE), *args], env=env, capture_output=True, text=True,
                          timeout=lib.T(420), cwd="/")


def toml_text(pins: dict | None = None, accepted=(), cuda_only=None, extra: dict | None = None,
              drop=()) -> str:
    """image.toml as committed, with these changes; the CPU env's torch build stands in for cu128."""
    pins = dict(COMMITTED["packages"] if pins is None else pins)
    pins["torch"] = md.version("torch")
    pins.update(extra or {})
    for n in drop:
        pins.pop(n)
    cuda = [n for n in (COMMITTED["cuda_only"] if cuda_only is None else cuda_only) if n in pins]
    return (f'version = "{COMMITTED["version"]}"\nsession_venv = "{COMMITTED["session_venv"]}"\n'
            f"accepted_sha256 = [{', '.join(repr(h) for h in accepted)}]\n"
            f"cuda_only = [{', '.join(repr(n) for n in cuda)}]\n[packages]\n"
            + "".join(f'"{k}" = "{v}"\n' for k, v in pins.items()))


def plant(site: Path, dist: str, module: str, code: str = "VALUE = 1\n", version: str = "1.0") -> Path:
    """A wheel-installed module: <module>.py plus a dist-info whose RECORD lists it with its hash."""
    site.mkdir(parents=True, exist_ok=True)
    body = code.encode()
    (site / f"{module}.py").write_bytes(body)
    di = site / f"{dist.replace('-', '_')}-{version}.dist-info"
    di.mkdir()
    meta = f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n".encode()
    (di / "METADATA").write_bytes(meta)
    (di / "RECORD").write_text(f"{module}.py,sha256={b64(body)},{len(body)}\n"
                               f"{di.name}/METADATA,sha256={b64(meta)},{len(meta)}\n{di.name}/RECORD,,\n")
    return di / "RECORD"


def bella_tree(root: Path, modules: list[str]) -> Path:
    """A bundle whose only job module imports these, besides stdlib and a local module."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "helper.py").write_text("X = 1\n")
    (root / "job.py").write_text("import json\nimport helper\n" + "".join(f"import {m}\n" for m in modules))
    return root


def fingerprint(*dirs: Path) -> str:
    h = hashlib.sha256()
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                h.update(p.relative_to(d).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


@pytest.fixture(scope="module")
def real_smoke():
    r = smoke("--offline")
    lines = r.stdout.splitlines()
    entries = [m.groups() for m in map(LINE.match, lines[:-1]) if m]
    return {"r": r, "lines": lines,
            "entries": [{"name": n, "version": v, "class": c, "record_sha256": s} for n, v, c, s in entries]}


def test_smoke_passes_offline_with_nothing_unpinned(real_smoke):
    r, lines = real_smoke["r"], real_smoke["lines"]
    assert r.returncode == 0, r.stdout + r.stderr
    n = len(real_smoke["entries"])
    assert n == len(lines) - 1 and n > 20, r.stdout
    assert lines[-1] == f"import smoke: {n} distributions, 0 unpinned"
    names = {e["name"] for e in real_smoke["entries"]}
    # The import set: what bella names at top level and what the job builds through.
    # bitsandbytes (the teacher's nf4 path) comes in under peft and trl; its torch.compile at import loads networkx.
    assert {"torch", "transformers", "peft", "trl", "accelerate", "datasets", "safetensors", "pyrage",
            "huggingface-hub", "numpy", "packaging", "bitsandbytes", "networkx"} <= names
    assert {e["class"] for e in real_smoke["entries"]} <= {"lock", "image"}
    lock = install.read_lock()
    for e in real_smoke["entries"]:
        assert e["class"] == ("lock" if e["name"] in lock else "image"), e
        assert e["record_sha256"] != "None", e
    # Names, versions, classes and hashes only: no path, no environment value.
    assert "/" not in r.stdout + r.stderr
    for k, v in os.environ.items():
        if len(v) >= 12:
            assert v not in r.stdout + r.stderr, k


HUB_STACK = ("huggingface-hub", "httpx2", "httpcore2", "truststore", "hf-xet", "click", "anyio", "idna", "h11",
             "typing-extensions")


def test_the_hub_stack_loaded_by_the_job_is_classed_lock(real_smoke):
    """The closure is the image plus the lock: the hub stack the smoke loads (huggingface_hub and its HTTP client under
    transformers and datasets) is the lock's, at the locked version, and none of it is an image.toml pin any more."""
    lock = install.read_lock()
    pins = {verify_image.norm(k) for k in COMMITTED["packages"]}
    loaded = {e["name"]: e for e in real_smoke["entries"]}
    assert {"huggingface-hub", "httpx2", "httpcore2", "h11", "anyio", "idna"} <= set(loaded), sorted(loaded)
    for name in HUB_STACK:
        assert name in lock and name not in pins, name
        if name in loaded:
            assert loaded[name]["class"] == "lock" and loaded[name]["version"] == lock[name][0], loaded[name]
    raw = [{"name": n, "version": lock[n][0], "record_sha256": None} for n in HUB_STACK]
    assert {e["class"] for e in import_smoke.classify(raw, lock, COMMITTED["packages"])} == {"lock"}
    # Out of the lock, nothing covers them: a dropped entry is unpinned, never an image package by default.
    dropped = {n: v for n, v in lock.items() if n not in HUB_STACK}
    assert {e["class"] for e in import_smoke.classify(raw, dropped, COMMITTED["packages"])} == {"unpinned"}


def test_job_modules_found_by_ast():
    mods = import_smoke.job_modules(lib.BELLA)
    assert {"torch", "transformers", "peft", "huggingface_hub", "numpy", "pyrage", "packaging"} <= set(mods)
    assert not set(mods) & (set(sys.stdlib_module_names) | {"crypto", "install", "verify_image", "hub", "lora"})


# Modules bella imports that the uv env does not install, so packages_distributions() cannot map them: module ->
# distribution, each with why it is imported. Empty while the uv env holds every one; a stale entry fails below.
NOT_IN_UV_ENV: dict[str, str] = {}


def bella_imports() -> dict[str, set[str]]:
    """{top-level module: {file}} for every import in bella/*.py and bella/jobs/*.py, function-local and guarded
    imports included; stdlib, __future__ and the bundle's own modules left out. Walked here, not by import_smoke."""
    local = {p.stem for d in (lib.BELLA, lib.BELLA / "jobs", lib.BELLA / "tools") for p in d.glob("*.py")}
    local |= {p.name for d in (lib.BELLA, lib.BELLA / "jobs", lib.BELLA / "tools") for p in d.iterdir() if p.is_dir()}
    local |= set(import_smoke.EVALPACK_MODULES)  # eval_job.py imports these from evalpack/
    out: dict[str, set[str]] = {}
    for p in sorted(lib.BELLA.glob("*.py")) + sorted(lib.BELLA.glob("jobs/*.py")):
        for node in ast.walk(ast.parse(p.read_bytes(), filename=p.name)):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for n in names:
                top = n.split(".")[0]
                if top not in sys.stdlib_module_names and top not in local and top != "__future__":
                    out.setdefault(top, set()).add(p.relative_to(lib.BELLA).as_posix())
    return out


def test_every_bella_import_is_a_pinned_distribution():
    """Off-image: the distribution each imported module comes from (this env's packages_distributions(), else
    NOT_IN_UV_ENV) is in the lock or image.toml [packages]. The import closure behind them is the smoke's
    (test_smoke_passes_offline_with_nothing_unpinned)."""
    imports = bella_imports()
    assert set(imports) == set(import_smoke.job_modules(lib.BELLA)), "the two AST walks disagree"
    assert not set(NOT_IN_UV_ENV) - set(imports), "NOT_IN_UV_ENV names a module bella no longer imports"
    dists = md.packages_distributions()
    assert not set(NOT_IN_UV_ENV) & set(dists), "NOT_IN_UV_ENV names a module the uv env installs"
    covered = set(install.read_lock()) | {verify_image.norm(n) for n in COMMITTED["packages"]}
    missing = []
    for mod, files in sorted(imports.items()):
        names = dists.get(mod) or ([NOT_IN_UV_ENV[mod]] if mod in NOT_IN_UV_ENV else [])
        if not names:
            missing.append(f"{mod} (imported by {', '.join(sorted(files))}): no distribution here and not in "
                           "NOT_IN_UV_ENV")
        for d in sorted({verify_image.norm(n) for n in names} - covered):
            missing.append(f"{d} (module {mod}, imported by {', '.join(sorted(files))})")
    assert not missing, "in neither requirements-bella.txt nor image.toml [packages]:\n" + "\n".join(missing)


@pytest.mark.image_bound
@pytest.mark.parametrize("name", NEEDED)
def test_every_packages_entry_is_needed(real_smoke, name):
    """Each non-CUDA [packages] entry is loaded by the smoke and removing it leaves it unpinned:
    the list cannot grow by exempting a name, nor carry one nothing imports."""
    raw = [{k: e[k] for k in ("name", "version", "record_sha256")} for e in real_smoke["entries"]]
    assert name in {e["name"] for e in raw}, f"{name}: in [packages] but the job does not import it"
    pins = {verify_image.norm(k): v for k, v in COMMITTED["packages"].items()}
    lock = install.read_lock()
    assert [e["name"] for e in import_smoke.classify(raw, lock, pins) if e["class"] == "unpinned"] == []
    del pins[name]
    assert [e["name"] for e in import_smoke.classify(raw, lock, pins) if e["class"] == "unpinned"] == [name]


def test_planted_distribution_refuses(tmp_path):
    site = tmp_path / "site"
    plant(site, "planted-one", "planted_one")
    tree = bella_tree(tmp_path / "bella", ["planted_one"])
    r = smoke("--offline", "--bella", str(tree), "--site", str(site))
    assert r.returncode == 5, r.stdout + r.stderr
    assert re.search(r"^import: planted-one 1\.0 unpinned record_sha256 [0-9a-f]{64}$", r.stdout, re.M), r.stdout
    assert re.search(r"^import smoke: \d+ distributions, 1 unpinned$", r.stdout, re.M), r.stdout
    assert "import smoke: FAIL unpinned planted-one 1.0" in r.stderr, r.stderr


def test_network_attempt_under_offline_refuses(tmp_path):
    site = tmp_path / "site"
    # Swallows the error, as a library probing for a hub would; the attempt still counts.
    plant(site, "net-probe", "net_probe", "import socket\ntry:\n"
          "    socket.create_connection(('127.0.0.1', 9), timeout=1)\nexcept OSError:\n    pass\n")
    tree = bella_tree(tmp_path / "bella", ["net_probe"])
    toml = tmp_path / "image.toml"
    toml.write_text(toml_text(extra={"net-probe": "1.0"}))
    r = smoke("--offline", "--bella", str(tree), "--site", str(site), "--image-toml", str(toml))
    assert r.returncode == 5, r.stdout + r.stderr
    assert re.search(r"^import smoke: \d+ distributions, 0 unpinned$", r.stdout, re.M), r.stdout
    assert "network attempt(s) while importing: create_connection" in r.stderr, r.stderr


class Node:
    """node_check.main on a non-dry run in this process: the lock half (check) is test_node_check's
    and is stubbed here; image_check and the import smoke run for real against `toml`, with the
    planted site on sys.path and the smoke importing the planted bella tree."""

    def __init__(self, tmp_path: Path, keys, monkeypatch, capsys):
        self.tmp, self.keys, self.mp, self.capsys = tmp_path, keys, monkeypatch, capsys
        self.site, self.tree = tmp_path / "site", tmp_path / "bella"
        self.site.mkdir()
        self.toml = tmp_path / "image.toml"
        self.out = tmp_path / "out"
        keys.place_keyfile()
        monkeypatch.setenv("CLARA_OUT", str(self.out))
        monkeypatch.setenv("BELLA_IMPORT_PINS", str(keys.job_dir))
        monkeypatch.setattr(node_check, "IMAGE_TOML", self.toml)
        monkeypatch.setattr(node_check, "check", lambda *a, **k: [])
        monkeypatch.setattr(node_check, "setup_determinism", lambda seed: {"seed": seed})
        monkeypatch.setattr(node_check, "run_smoke", self.smoke)
        monkeypatch.syspath_prepend(str(self.site))
        self.runs = 0

    def smoke(self, target, toml):
        # node_check classifies the raw result itself, so the toml is not part of the key.
        key = fingerprint(self.tree, self.site)
        if key not in SMOKE_CACHE:
            self.runs += 1
            SMOKE_CACHE[key] = RUN_SMOKE(target, toml, ("--bella", str(self.tree), "--site", str(self.site)))
        return json.loads(json.dumps(SMOKE_CACHE[key]))

    def run(self, toml: str) -> tuple[int, str, str]:
        self.toml.write_text(toml)
        md.FastPath.__new__.cache_clear()  # the planted site changes between runs
        rc = node_check.main([])
        cap = self.capsys.readouterr()
        return rc, cap.out, cap.err

    def record(self) -> dict:
        latest = sorted((self.out / "node").glob("run-record-*.json.age"), key=lambda p: p.stat().st_mtime_ns)[-1]
        return json.loads(self.keys.decrypt(latest))


@pytest.fixture
def node(tmp_path, keys, monkeypatch, capsys):
    return Node(tmp_path, keys, monkeypatch, capsys)


def accept(node: Node, rec: dict) -> list[str]:
    path = node.tmp / "record.json"
    path.write_text(json.dumps(rec))
    r = subprocess.run([sys.executable, "-I", str(VERIFY), "accept", "--from", str(path)], capture_output=True,
                       text=True, timeout=lib.T(60))
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def apply_accept(lines: list[str]) -> str:
    """The reviewed paste: accepted_sha256 as printed, the [packages] additions, and the entries
    the record says are not installed dropped."""
    acc = HEX64.findall("\n".join(ln for ln in lines if ln.startswith('    "')))
    start = next(i for i, ln in enumerate(lines) if ln.startswith("# [packages] additions:"))
    extra = {}
    for ln in lines[start + 1:]:
        if ln.startswith("#"):
            break
        k, _, v = ln.partition(" = ")
        extra[k] = v.strip('"')
    gone = next((ln.split(": ", 1)[1].split(", ") for ln in lines if ln.startswith("# or the next run refuses: ")),
                [])
    return toml_text(accepted=acc, extra=extra, drop=gone)


@pytest.mark.image_bound
def test_unpinned_reported_at_first_use_refused_once_accepted(node, real_smoke):
    rec_sha = hashlib.sha256(plant(node.site, "planted-one", "planted_one").read_bytes()).hexdigest()
    # The real job's imports too: launch.py's kernel stack is outside REQUIRED's closure.
    bella_tree(node.tree, import_smoke.job_modules(lib.BELLA) + ["planted_one"])
    rc, out, err = node.run(toml_text())
    assert rc == 0, out + err
    assert f"node: import planted-one 1.0 record_sha256 {rec_sha} unpinned (first use, heuristic)" in out, out
    assert re.search(r"^node: import pins: \d+ distributions, 3 lock, \d+ image, 1 unpinned$", out, re.M), out
    rec = node.record()
    assert rec["problems"] == [] and rec["image_python"]["sha256"]
    pins = {e["name"]: e for e in rec["import_pins"]}
    for e in real_smoke["entries"]:  # every distribution the smoke loads, with its observed RECORD hash
        assert pins[e["name"]]["record_sha256"] == e["record_sha256"], e
        assert pins[e["name"]]["label"] == ("pinned" if e["class"] == "lock" else "heuristic / TOFU"), e
    assert pins["planted-one"] == {"name": "planted-one", "version": "1.0", "record_sha256": rec_sha,
                                   "class": "unpinned", "label": "heuristic / TOFU"}
    assert set(pins) == {e["name"] for e in real_smoke["entries"]} | {"planted-one"}
    # The receipt's copy: names, versions, classes and labels; no hash, path or environment value.
    text = (node.keys.job_dir / node_check.IMPORT_PINS).read_text()
    doc = json.loads(text)
    assert [sorted(d) for d in doc["distributions"]] == [["class", "label", "name", "version"]] * len(pins)
    assert {d["name"] for d in doc["distributions"]} == set(pins)
    assert not HEX64.search(text)
    for d in doc["distributions"]:
        assert d["label"] in {"pinned", "heuristic / TOFU"} and d["class"] in import_smoke.CLASSES, d
        assert not any("/" in str(d[k]) for k in ("name", "version")), d
    for k, v in os.environ.items():
        if len(v) >= 12:
            assert v not in text, k
    # Same distribution, accepted_sha256 non-empty: refused, no code change.
    rc, out, err = node.run(toml_text(accepted=["a" * 64]))
    assert rc == 5 and "node: refusing to run (fail closed)" in err, out + err
    assert ("node: FAIL planted-one 1.0: imported by the job, in neither requirements-bella.txt nor image.toml "
            "[packages]") in err, err
    assert "unpinned (first use, heuristic)" not in out
    assert node.runs <= 1


@pytest.mark.image_bound
def test_accept_then_added_distribution_or_changed_record_refuses(node):
    rec_file = plant(node.site, "planted-one", "planted_one")
    bella_tree(node.tree, ["planted_one"])
    rc, out, err = node.run(toml_text())
    assert rc == 0, out + err
    lines = accept(node, node.record())
    assert any(re.fullmatch(r'    "[0-9a-f]{64}",  # interpreter .+', ln) for ln in lines), lines
    assert 'planted-one = "1.0"' in lines
    pinned = apply_accept(lines)
    # The accepted state is clean.
    rc, out, err = node.run(pinned)
    assert rc == 0, out + err
    assert "unpinned (first use, heuristic)" not in out and re.search(r", 0 unpinned$", out, re.M), out
    labels = {e["name"]: e["label"] for e in node.record()["import_pins"]}
    assert labels["planted-one"] == "heuristic / accepted" and labels["peft"] == "pinned", labels
    # One distribution added.
    plant(node.site, "planted-two", "planted_two")
    bella_tree(node.tree, ["planted_one", "planted_two"])
    rc, out, err = node.run(pinned)
    assert rc == 5 and "node: FAIL planted-two 1.0: imported by the job" in err, out + err
    # Back to the accepted tree, then one RECORD changed.
    shutil.rmtree(node.site / "planted_two-1.0.dist-info")
    (node.site / "planted_two.py").unlink()
    bella_tree(node.tree, ["planted_one"])
    rc, out, err = node.run(pinned)
    assert rc == 0, out + err
    rec_file.write_text(rec_file.read_text() + "planted_one_extra.py,,\n")
    rc, out, err = node.run(pinned)
    new = hashlib.sha256(rec_file.read_bytes()).hexdigest()
    assert rc == 5 and f"node: FAIL planted-one: RECORD sha256 {new} not in accepted_sha256" in err, out + err


@pytest.mark.image_bound
def test_tampered_pinned_hash_refuses(node):
    """The real job's closure accepted as observed, then one image package's pinned RECORD hash changed in
    accepted_sha256: the next run refuses on that package."""
    bella_tree(node.tree, import_smoke.job_modules(lib.BELLA))
    rc, out, err = node.run(toml_text())
    assert rc == 0, out + err
    pinned = apply_accept(accept(node, node.record()))
    rc, out, err = node.run(pinned)
    assert rc == 0 and re.search(r", 0 unpinned$", out, re.M), out + err
    pins = {e["name"]: e for e in node.record()["import_pins"]}
    assert pins["transformers"]["class"] == "image" and pins["transformers"]["label"] == "heuristic / accepted"
    real = pins["transformers"]["record_sha256"]
    assert pinned.count(real) == 1
    tampered = real[:-1] + ("1" if real[-1] == "0" else "0")
    rc, out, err = node.run(pinned.replace(real, tampered))
    assert rc == 5 and "node: refusing to run (fail closed)" in err, out + err
    assert f"node: FAIL transformers: RECORD sha256 {real} not in accepted_sha256" in err, err


def test_packages_version_mismatch_refuses(node):
    plant(node.site, "planted-one", "planted_one")
    bella_tree(node.tree, ["planted_one"])
    pins = {**COMMITTED["packages"], "transformers": "5.20.*"}
    rc, out, err = node.run(toml_text(pins=pins, extra={"planted-one": "1.0"}))
    assert rc == 5, out + err
    want = f"node: FAIL transformers: {md.version('transformers')} installed, image.toml pins 5.20.*"
    assert want in err, err
    rc, out, err = node.run(toml_text(extra={"planted-one": "1.1"}))
    assert rc == 5 and "node: FAIL planted-one: 1.0 installed, image.toml pins 1.1" in err, err


def test_cuda_only_missing_passes_first_use_only(tmp_path):
    pkgs = {"torch": {"version": "2.11.0+cu128", "record_sha256": "a" * 64},
            "triton": {"version": None, "record_sha256": None, "error": "not installed"}}
    pins = {"torch": "2.11.0+cu128", "triton": "*"}
    assert verify_image.package_problems(pkgs, pins, [], ["triton"]) == []
    assert verify_image.package_problems(pkgs, pins, [], []) == ["triton: not installed"]
    assert verify_image.package_problems(pkgs, pins, ["a" * 64], ["triton"]) == ["triton: not installed"]
    bad = tmp_path / "image.toml"
    bad.write_text(toml_text().replace("cuda_only = [", 'cuda_only = ["not-in-packages", '))
    with pytest.raises(verify_image.ConfigError, match="cuda_only must list names that are in"):
        verify_image.load(bad)


def test_optional_missing_passes_present_is_held_to_its_pin(tmp_path):
    pkgs = {"torch": {"version": "2.11.0+cu128", "record_sha256": "a" * 64},
            "scikit-learn": {"version": None, "record_sha256": None, "error": "not installed"}}
    pins = {"torch": "2.11.0+cu128", "scikit-learn": "*"}
    for accepted in ([], ["a" * 64]):
        assert verify_image.package_problems(pkgs, pins, accepted, [], ["scikit-learn"]) == []
        assert verify_image.package_problems(pkgs, pins, accepted, [], []) == ["scikit-learn: not installed"]
    pkgs["scikit-learn"] = {"version": "1.9.1", "record_sha256": "b" * 64}
    assert verify_image.package_problems(pkgs, {**pins, "scikit-learn": "1.8.*"}, [], [], ["scikit-learn"]) == [
        "scikit-learn: 1.9.1 installed, image.toml pins 1.8.*"]
    assert verify_image.package_problems(pkgs, pins, ["a" * 64], [], ["scikit-learn"]) == [
        f"scikit-learn: RECORD sha256 {'b' * 64} not in accepted_sha256"]
    assert set(verify_image.load(lib.BELLA / "image.toml")["optional"]) == {
        "scikit-learn", "scipy", "joblib", "threadpoolctl", "narwhals", "rich", "cloudpickle", "charset-normalizer"}
    bad = tmp_path / "image.toml"
    bad.write_text(toml_text().replace("cuda_only = [", 'optional = ["not-in-packages"]\ncuda_only = ['))
    with pytest.raises(verify_image.ConfigError, match="optional must list names that are in"):
        verify_image.load(bad)


def test_committed_cuda_only_is_torch_requires_dist():
    """The torch 2.11.0+cu128 wheel's Linux Requires-Dist outside its pure-Python deps, the
    cuda-toolkit extras it names and cuda-bindings' own dependency, as listed in image.toml."""
    toolkit = ["cublas", "cudart", "cufft", "cufile", "cupti", "curand", "cusolver", "cusparse", "nvjitlink",
               "nvrtc", "nvtx"]
    dist = {"cublas": "nvidia-cublas-cu12", "cudart": "nvidia-cuda-runtime-cu12", "cupti": "nvidia-cuda-cupti-cu12",
            "nvrtc": "nvidia-cuda-nvrtc-cu12"}
    want = {"triton", "cuda-toolkit", "cuda-bindings", "cuda-pathfinder", "nvidia-cudnn-cu12", "nvidia-cusparselt-cu12",
            "nvidia-nccl-cu12", "nvidia-nvshmem-cu12"} | {dist.get(x, f"nvidia-{x}-cu12") for x in toolkit}
    assert CUDA_ONLY == want
    assert all(COMMITTED["packages"][n] == "*" for n in CUDA_ONLY)


def test_accept_refuses_a_record_without_import_pins(tmp_path):
    p = tmp_path / "rec.json"
    p.write_text(json.dumps({"image_packages": {}}))
    r = subprocess.run([sys.executable, "-I", str(VERIFY), "accept", "--from", str(p)], capture_output=True,
                       text=True, timeout=lib.T(60))
    assert r.returncode == 5 and "no import_pins" in r.stderr, r.stderr


def test_the_evalpack_modules_are_the_packages_the_pack_carries():
    """import_smoke's EVALPACK_MODULES, left out of the import set as bundle-local, are exactly the top-level packages
    of manifest.py's EVALPACK_SOURCES: a name cannot be exempted from the pin check without being packed."""
    import manifest

    code = lambda p: p == "*.py" or (isinstance(p, tuple) and any(n.endswith(".py") for n in p))  # noqa: E731
    pkgs = {d.split("/")[1] for d, p in manifest.EVALPACK_SOURCES if code(p)}
    assert set(import_smoke.EVALPACK_MODULES) == pkgs
