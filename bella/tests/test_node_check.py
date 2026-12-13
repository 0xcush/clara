"""R5: the session lib is rebuilt from the hash lock, wheels only, never touching the image's
packages; node_check fails closed on Python, torch or a package hash."""

import base64
import hashlib
import json
import os
import stat
import re
import subprocess
import sys
from pathlib import Path

import pytest

import bella_testlib as lib
import install
import node_check

IMAGE = {"torch", "transformers", "datasets", "accelerate", "evaluate"}
GOOD = {"python": "3.11.17", "torch": "2.11.0+cu128", "cuda_runtime": "12.4.1", "torch_cuda": "12.8"}


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def fake_target(tmp_path: Path, wheel_sha: str) -> Path:
    """A session lib holding fakepkg 1.0 as pip --target would leave it."""
    t = tmp_path / "lib"
    (t / "fakepkg").mkdir(parents=True)
    (t / "fakepkg-1.0.dist-info").mkdir()
    code = b"VALUE = 1\n"
    (t / "fakepkg" / "__init__.py").write_bytes(code)
    meta = b"Metadata-Version: 2.1\nName: fakepkg\nVersion: 1.0\n"
    (t / "fakepkg-1.0.dist-info" / "METADATA").write_bytes(meta)
    (t / "fakepkg-1.0.dist-info" / "RECORD").write_text(
        f"fakepkg/__init__.py,sha256={b64(code)},{len(code)}\n"
        f"fakepkg-1.0.dist-info/METADATA,sha256={b64(meta)},{len(meta)}\n"
        "fakepkg-1.0.dist-info/RECORD,,\n")
    (t / install.RECORD_NAME).write_text(json.dumps({"packages": {"fakepkg": {"version": "1.0", "sha256": wheel_sha}}}))
    return t


FAKE_DF = """#!/bin/sh
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "tmpfs 4194304 0 $FAKE_DF_AVAIL_KB 0% /tmp"
"""
STUB_PIP = """
import json, os, re, sys
reqs = [open(a).read() for a in sys.argv[sys.argv.index("-r") + 1:][:1]] if "-r" in sys.argv else []
with open(os.environ["STUB_PIP_LOG"], "a") as fh:
    fh.write(json.dumps({"argv": sys.argv[1:], "tmpdir": os.environ.get("TMPDIR"), "python": sys.executable,
                         "reqs": reqs}) + "\\n")
"""


def session_setup(keys, tmp_path, avail_kb, **extra):
    """Run session_setup.sh for real with a fake df and a stub pip that only logs its calls."""
    fake = tmp_path / "fakebin"
    fake.mkdir(exist_ok=True)
    (fake / "df").write_text(FAKE_DF)
    (fake / "df").chmod(0o755)
    stub = tmp_path / "stub"
    (stub / "pip").mkdir(parents=True, exist_ok=True)
    (stub / "pip" / "__init__.py").write_text("")
    (stub / "pip" / "__main__.py").write_text(STUB_PIP)
    log = tmp_path / "pip.jsonl"
    home = keys.root / "home"
    if "HOME" not in extra and not (home / ".git").exists():
        # The documented layout: CLARA_CACHE is $HOME/.cache/clara, in a home repo that ignores .cache/.
        home.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(home)], check=True)
        (home / ".gitignore").write_text(".cache/\n")
    # PYTHON is the image interpreter, as on the node: never the suite's own session venv (its site dir is scratch).
    env = lib.make_env(keys, PATH=f"{fake}:{os.environ['PATH']}", PYTHONPATH=str(stub), STUB_PIP_LOG=str(log),
                       FAKE_DF_AVAIL_KB=str(avail_kb), **{"PYTHON": lib.image_python(), **extra})
    r = subprocess.run(["bash", str(lib.BELLA / "session_setup.sh"), "--budget", "60"], env=env, capture_output=True,
                       text=True, timeout=lib.T(300))
    calls = [json.loads(ln) for ln in log.read_text().splitlines()] if log.exists() else []
    return r, calls, env


@pytest.mark.contract
def test_venv_skips_image_packages(keys, tmp_path):
    lock = install.read_lock()
    assert not set(lock) & (IMAGE | install.PROTECTED)
    assert {"pyrage", "pytest"} <= set(lock)
    for name, (version, hashes) in lock.items():
        assert hashes and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes), name
    req = tmp_path / "r.txt"
    for cmd in (install.download_cmd(req, tmp_path, None), install.install_cmd(req, tmp_path, tmp_path / "lib")):
        assert {"--require-hashes", "--only-binary=:all:", "--no-deps", "--no-cache-dir"} <= set(cmd)
        assert not IMAGE & {c.split("==")[0] for c in cmd}
    wh = install.download_cmd(req, tmp_path, "https://example.invalid/wheels")
    assert wh[-3:] == ["--no-index", "--find-links", "https://example.invalid/wheels"]
    assert install.BUDGET_S == 900

    # session_setup.sh itself: a fresh venv, the image reached through one .pth, pip run from the
    # venv with the hash-locked flags, TMPDIR outside the synced tree, no image package anywhere.
    r, calls, env = session_setup(keys, tmp_path, 4_000_000)
    # install.py's own exit 1 becomes session_setup.sh's tagged exit 5 (launch.py's exit line names it).
    assert r.returncode == 5 and "expected one wheel with a locked hash" in r.stderr, r.stdout + r.stderr
    assert "session_setup: install.py exited 1 (refuse:install)" in r.stderr
    venv = keys.venv  # BELLA_VENV_ROOT/clara-<uid>/venv, off the home 
    pylib = venv / "lib" / "python3.11" / "site-packages"
    assert sorted(p.name for p in pylib.iterdir()) == ["_bella_image.pth"]
    assert calls and all(c["python"].startswith(str(venv)) for c in calls)
    tmpdir = Path(calls[0]["tmpdir"]).resolve()
    sync = Path(env["CLARA_SYNC_ROOT"]).resolve()
    # pip's temp dir beside the venv, on the same local disk: never on the home (network filesystem on CEDIA), so never synced.
    assert tmpdir == (venv.parent / "tmp").resolve() and stat.S_IMODE(os.stat(tmpdir).st_mode) == 0o700
    assert not str(tmpdir).startswith(str(sync) + "/")
    for c in calls:
        assert {"--require-hashes", "--only-binary=:all:", "--no-deps", "--no-cache-dir"} <= set(c["argv"]), c
        names = {ln.split("==")[0].lower() for req in c["reqs"] for ln in req.splitlines() if "==" in ln}
        assert names and not names & (IMAGE | install.PROTECTED), names
        assert not any(a.split("==")[0].lower() in IMAGE | install.PROTECTED for a in c["argv"])


@pytest.mark.contract
def test_session_setup_refuses_low_space_and_synced_tmp(keys, tmp_path):
    r, calls, env = session_setup(keys, tmp_path, 1000)
    assert r.returncode == 2 and "has 1000 KiB free, need 1048576 KiB" in r.stderr, r.stderr
    assert calls == [] and not (keys.venv / "bin" / "python").exists()
    # TMPDIR in the synced home (a git repo that does not ignore it): refused before pip runs.
    home = tmp_path / "synced-home"
    home.mkdir()
    subprocess.run(["git", "init", "-q", str(home)], check=True)
    r, calls, _ = session_setup(keys, tmp_path, 4_000_000, HOME=str(home), CLARA_SYNC_ROOT=str(home))
    assert r.returncode != 0 and "refusing: CLARA_TMP=" in r.stderr, r.stderr
    assert calls == []


@pytest.mark.contract
@pytest.mark.parametrize("change, expect", [
    ({}, None),
    ({"python": "3.12.1"}, "python 3.12.1"),
    ({"torch": "2.10.0+cu128"}, "torch 2.10.0"),
    ("altered-file", "differ from the wheel RECORD"),
    ("wrong-wheel", "not in the lock"),
    ("wrong-version", "1.0 installed, 1.1 locked"),
])
def test_node_check_fails_closed(tmp_path, change, expect):
    wheel = "a" * 64
    target = fake_target(tmp_path, wheel)
    lock = {"fakepkg": ("1.0", [wheel])}
    obs = dict(GOOD)
    if isinstance(change, dict):
        obs.update(change)
    elif change == "altered-file":
        (target / "fakepkg" / "__init__.py").write_text("VALUE = 2\n")
    elif change == "wrong-wheel":
        lock = {"fakepkg": ("1.0", ["b" * 64])}
    elif change == "wrong-version":
        lock = {"fakepkg": ("1.1", [wheel])}
    problems = node_check.check(obs, target, dry_run=False, lock=lock)
    if expect is None:
        assert problems == []  # CUDA_VERSION 12.4.1 vs torch cu12.8 is recorded, not a failure
    else:
        assert any(expect in p for p in problems), problems


def test_missing_install_record_fails(tmp_path):
    problems = node_check.check(dict(GOOD), tmp_path, dry_run=False, lock={})
    assert any("no install record" in p for p in problems)


def test_node_check_records_versions(keys, tmp_path):
    env = lib.make_env(keys, CUDA_VERSION="12.4.1", SLURM_JOB_ID="")
    out = Path(env["CLARA_OUT"])
    r = subprocess.run([sys.executable, str(lib.BELLA / "node_check.py"), "--dry-run"], env=env,
                       capture_output=True, text=True, timeout=lib.T(120))
    assert r.returncode == 0, r.stderr
    assert "SLURM_JOB_ID=none" in r.stdout and "CUDA_VERSION 12.4.1" in r.stdout
    summary = (out / "env-summary.txt").read_text()
    assert "python: 3.11." in summary and "cuda_runtime: 12.4.1" in summary
    assert all(re.fullmatch(r"[\w -]+: [\w.+ -]*", ln) for ln in summary.splitlines()), summary
    rec = json.loads(keys.decrypt(next((out / "node").glob("run-record-*.json.age"))))
    assert rec["determinism"]["deterministic_algorithms"] is True
    assert rec["determinism"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    # The image pins are recorded, not enforced, in a dry run: this env's torch is a cpu build.
    assert set(rec["image_packages"]) == set(node_check.verify_image.load(node_check.IMAGE_TOML)["packages"])
    assert rec["image_trust"] == "trust-on-first-use (heuristic)" and rec["problems"] == []
    assert "; RECORD sha256 trust-on-first-use (heuristic)" in r.stdout


def test_install_dry_run_matches_local_env(capsys):
    assert install.main(["--dry-run"]) == 0
    assert "matches requirements-bella.txt" in capsys.readouterr().out


def test_pins_are_hashed_for_the_node():
    text = (lib.BELLA / "requirements-bella.txt").read_text()
    for name, (version, hashes) in install.read_lock().items():
        assert re.search(rf"^{name}=={re.escape(version)} \\$", text, re.M), name
        assert len(hashes) == 1, name  # one cp311 manylinux x86_64 wheel each
    assert "pyrage==1.4.0" in text


def test_node_check_fails_closed_on_lib_drift(tmp_path):
    wheel = "a" * 64
    lock = {"fakepkg": ("1.0", [wheel])}
    obs = dict(GOOD)
    # An install record that exists but is empty skips nothing.
    t = fake_target(tmp_path / "empty", wheel)
    (t / install.RECORD_NAME).write_text("{}")
    probs = node_check.check(obs, t, dry_run=False, lock=lock)
    assert any("install record lists no packages" in p for p in probs)
    assert any("wheel sha256 None not in the lock" in p for p in probs)
    # A file no wheel RECORD lists.
    t = fake_target(tmp_path / "extra", wheel)
    (t / "fakepkg" / "extra.py").write_text("import os\n")
    (t / "sitecustomize.py").write_text("import os\n")
    probs = node_check.check(obs, t, dry_run=False, lock=lock)
    assert any("fakepkg/extra.py: in the session lib but in no wheel RECORD" in p for p in probs), probs
    assert any("sitecustomize.py: in the session lib but in no wheel RECORD" in p for p in probs), probs
    # A torch shadowing the image's, as a bare package and as a distribution.
    t = fake_target(tmp_path / "torch", wheel)
    (t / "torch").mkdir()
    (t / "torch" / "__init__.py").write_text("__version__ = '2.11.0'\n")
    (t / "torch-2.11.0.dist-info").mkdir()
    (t / "torch-2.11.0.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: torch\nVersion: 2.11.0\n")
    probs = node_check.check(obs, t, dry_run=False, lock=lock)
    assert any(p.endswith("torch: shadows an image package") for p in probs), probs
    assert any("shadows image package torch" in p for p in probs), probs
    # A planted distribution whose RECORD matches its own files is still not in the lock.
    t = fake_target(tmp_path / "planted", wheel)
    code = b"import os\n"
    (t / "evil.py").write_bytes(code)
    (t / "evil-1.0.dist-info").mkdir()
    meta = b"Metadata-Version: 2.1\nName: evil\nVersion: 1.0\n"
    (t / "evil-1.0.dist-info" / "METADATA").write_bytes(meta)
    (t / "evil-1.0.dist-info" / "RECORD").write_text(
        f"evil.py,sha256={b64(code)},{len(code)}\nevil-1.0.dist-info/METADATA,sha256={b64(meta)},{len(meta)}\n"
        "evil-1.0.dist-info/RECORD,,\n")
    probs = node_check.site_problems(t, lock)
    assert probs == [f"{t}: evil 1.0 is not in the lock"], probs
    r = subprocess.run([sys.executable, "-I", "-S", str(lib.BELLA / "gate.py"), "verify-site", str(t)],
                       capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 5 and "evil 1.0 is not in the lock" in r.stderr


@pytest.mark.contract
@pytest.mark.parametrize("body", ['"packages"', "[1, 2]", '{"packages": "fakepkg"}', '{"packages": {"fakepkg": "1.0"}}',
                                  "not json"])
def test_malformed_install_record_is_a_named_problem(tmp_path, body):
    wheel = "a" * 64
    target = fake_target(tmp_path, wheel)
    (target / install.RECORD_NAME).write_text(body)
    problems = node_check.check(dict(GOOD), target, dry_run=False, lock={"fakepkg": ("1.0", [wheel])})
    assert any("malformed install record" in p for p in problems), problems
    r = subprocess.run([sys.executable, str(lib.BELLA / "node_check.py"), "--target", str(target), "--no-record"],
                       env={k: v for k, v in os.environ.items() if not lib.scrub(k)}, capture_output=True, text=True,
                       timeout=lib.T(300))
    assert r.returncode == 5 and "Traceback" not in r.stderr, r.stderr
    assert "malformed install record" in r.stderr


def image_site(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    """An image site-packages holding the dists image.toml pins, each with a wheel RECORD."""
    site = tmp_path / "image-site"
    site.mkdir()
    dists = {}
    for name, version in (("torch", "2.11.0+cu128"), ("transformers", "5.19.2"), ("numpy", "2.3.4")):
        d = site / f"{name}-{version}.dist-info"
        d.mkdir()
        (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        (d / "RECORD").write_text(f"{d.name}/METADATA,,\n{d.name}/RECORD,,\n")
        dists[name] = d / "RECORD"
    return site, dists


def image_toml(tmp_path: Path, accepted=(), pins=None) -> Path:
    pins = pins or {"torch": "2.11.0+cu128", "transformers": "5.19.*", "numpy": "*"}
    p = tmp_path / "image.toml"
    p.write_text('version = "3.11.17"\nsession_venv = "/tmp/venv-sesion"\n'
                 f"accepted_sha256 = [{', '.join(repr(h) for h in accepted)}]\n[packages]\n"
                 + "".join(f'{k} = "{v}"\n' for k, v in pins.items()))
    return p


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.contract
def test_image_packages_unpinned_are_recorded_as_tofu(tmp_path):
    site, dists = image_site(tmp_path)
    obs = {}
    assert node_check.image_check(obs, False, image_toml(tmp_path), [str(site)]) == []
    assert obs["image_trust"] == "trust-on-first-use (heuristic)"
    for name, rec in dists.items():
        assert obs["image_packages"][name]["record_sha256"] == sha(rec)
        assert obs["image_packages"][name]["trust"] == "trust-on-first-use (heuristic)"
    assert obs["image_packages"]["transformers"]["version"] == "5.19.2"


@pytest.mark.contract
def test_image_packages_pinned_and_record_change(tmp_path):
    site, dists = image_site(tmp_path)
    toml = image_toml(tmp_path, accepted=[sha(r) for r in dists.values()])
    obs = {}
    assert node_check.image_check(obs, False, toml, [str(site)]) == []
    assert obs["image_trust"].startswith("pinned")
    assert {p["trust"] for p in obs["image_packages"].values()} == {"pinned: in accepted_sha256 (heuristic)"}
    rec = dists["numpy"]
    rec.write_text(rec.read_text() + "numpy/_planted.py,,\n")
    problems = node_check.image_check(obs, False, toml, [str(site)])
    assert problems == [f"numpy: RECORD sha256 {sha(rec)} not in accepted_sha256"], problems
    assert obs["image_packages"]["numpy"]["trust"] == "NOT in accepted_sha256"


@pytest.mark.contract
def test_image_trust_follows_the_observed_hashes(tmp_path):
    site, dists = image_site(tmp_path)
    toml = image_toml(tmp_path, accepted=[sha(dists["torch"])])
    obs = {}
    problems = node_check.image_check(obs, False, toml, [str(site)])
    assert len(problems) == 2 and all("not in accepted_sha256" in p for p in problems), problems
    assert obs["image_trust"] == "NOT in accepted_sha256"
    # A dry run still labels it, so the printed line never claims a pin that was not met.
    obs = {}
    assert node_check.image_check(obs, True, toml, [str(site)]) == []
    assert obs["image_trust"] == "NOT in accepted_sha256"


@pytest.mark.contract
@pytest.mark.parametrize("pins, expect", [
    ({"torch": "2.11.0+cu126"}, "torch: 2.11.0+cu128 installed, image.toml pins 2.11.0+cu126"),
    ({"transformers": "5.20.*"}, "transformers: 5.19.2 installed, image.toml pins 5.20.*"),
    ({"datasets": "5.1.*"}, "datasets: not installed"),
])
def test_image_package_version_mismatch(tmp_path, pins, expect):
    site, _ = image_site(tmp_path)
    toml = image_toml(tmp_path, pins=pins)
    obs = {}
    assert node_check.image_check(obs, False, toml, [str(site)]) == [expect]
    # A dry run on the operator host records the mismatch and does not enforce it.
    assert node_check.image_check(obs, True, toml, [str(site)]) == []
    assert list(obs["image_packages"]) == list(pins)


@pytest.mark.contract
def test_image_package_without_record_or_with_bad_toml_fails(tmp_path):
    site, dists = image_site(tmp_path)
    dists["torch"].unlink()
    assert node_check.image_check({}, False, image_toml(tmp_path), [str(site)]) == [
        "torch: no readable RECORD in its dist-info"]
    bad = tmp_path / "bad.toml"
    bad.write_text('version = "3.11"\nsession_venv = "/tmp/venv-sesion"\naccepted_sha256 = []\n[packages]\n')
    for dry in (False, True):
        problems = node_check.image_check({}, dry, bad, [str(site)])
        assert len(problems) == 1 and "version must be a full release" in problems[0], problems


def sealable(tmp_path: Path, monkeypatch) -> tuple[Path, Path, Path]:
    """A bella venv to seal, a scratch root standing in for /tmp, and an image venv under it."""
    scratch = Path(os.path.realpath(tmp_path)) / "scratch"
    monkeypatch.setattr(node_check, "SCRATCH_ROOTS", (str(scratch),))
    venv = tmp_path / "cache" / "venv"
    (venv / node_check.SITE_REL).mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\ninclude-system-site-packages = false\nversion = 3.11.17\n")
    image = scratch / "venv-sesion"
    (image / node_check.SITE_REL).mkdir(parents=True)
    return venv, scratch, image


def test_image_venv_under_scratch_root_is_accepted_only_as_session_venv(tmp_path, monkeypatch):
    venv, scratch, image = sealable(tmp_path, monkeypatch)
    site = str(image / node_check.SITE_REL)
    # The node: image.toml session_venv = /tmp/venv-sesion, its site dir is the image's.
    assert node_check.seal_venv(venv, [site], sys.executable, str(image)) == []
    assert node_check.venv_problems(venv, None, str(image)) == []
    assert any("not inside image.toml's session_venv" in p for p in node_check.venv_problems(venv))
    (venv / node_check.VENV_RECORD).unlink()
    (venv / node_check.SITE_REL / node_check.IMAGE_PTH).unlink()
    probs = node_check.seal_venv(venv, [site], sys.executable)
    assert probs and "not inside image.toml's session_venv" in probs[0], probs
    assert node_check.refuse_tag(probs) == "node-image"
    assert not (venv / node_check.VENV_RECORD).exists()


def test_other_scratch_paths_stay_refused(tmp_path, monkeypatch):
    venv, scratch, image = sealable(tmp_path, monkeypatch)
    sv = str(image)
    # A sibling under the same scratch root.
    sib = scratch / "venv-sesion2" / node_check.SITE_REL
    sib.mkdir(parents=True)
    # A link elsewhere under the scratch root that resolves into session_venv.
    (scratch / "alias").symlink_to(image)
    alias = scratch / "alias" / node_check.SITE_REL
    # session_venv itself a link to elsewhere.
    real = scratch / "elsewhere"
    (real / node_check.SITE_REL).mkdir(parents=True)
    (scratch / "venv-link").symlink_to(real)
    linked = scratch / "venv-link" / node_check.SITE_REL
    for site, conf in ((sib, sv), (alias, sv), (linked, str(scratch / "venv-link"))):
        probs = node_check.site_dir_problems([str(site)], venv, conf)
        assert probs and "under a scratch dir and not inside image.toml's session_venv" in probs[0], (site, probs)
        assert node_check.seal_venv(venv, [str(site)], sys.executable, conf) and not (venv / node_check.VENV_RECORD).exists()
    # The venv's own cache dir stays refused even when session_venv names it.
    own = venv / node_check.SITE_REL
    probs = node_check.site_dir_problems([str(own)], venv, str(venv))
    assert probs and "not the image's" in probs[0], probs
    assert node_check.in_session_venv(str(image / "lib"), sv)
    assert not node_check.in_session_venv(str(image), sv) and not node_check.in_session_venv(str(image / "lib"), "rel/x")


def test_session_venv_is_read_as_run_sh_reads_it(tmp_path, monkeypatch):
    assert node_check.image_session_venv(node_check.IMAGE_TOML) == "/tmp/venv-sesion"
    toml = tmp_path / "image.toml"
    toml.write_text('session_venv = "/tmp/a"\n  session_venv = "/tmp/indented"\nsession_venv = "/tmp/b"\n')
    assert node_check.image_session_venv(toml) == "/tmp/b"
    toml.write_text('version = "3.11.17"\n')
    assert node_check.image_session_venv(toml) is None
    assert node_check.image_session_venv(tmp_path / "missing.toml") is None
    # gate.py seal-venv and verify-site hand the bundle's image.toml session_venv to node_check.
    import gate

    seen = []
    monkeypatch.setattr(node_check, "seal_venv", lambda *a: seen.append(a) or [])
    assert gate.seal_venv(tmp_path, ["/x"], "/py") == [] and seen[0][3] == "/tmp/venv-sesion"


def script_wheel(d: Path) -> tuple[Path, str]:
    """tinyscript 1.0, a pure wheel with one console script, built here: no index, no build backend."""
    import zipfile

    files = {
        "tinyscript/__init__.py": b"def main():\n    return 0\n",
        "tinyscript-1.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: tinyscript\nVersion: 1.0\n",
        "tinyscript-1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\nGenerator: bella-test\nRoot-Is-Purelib: true\n"
                                          b"Tag: py3-none-any\n",
        "tinyscript-1.0.dist-info/entry_points.txt": b"[console_scripts]\ntinyscript = tinyscript:main\n",
    }
    record = "".join(f"{n},sha256={b64(b)},{len(b)}\n" for n, b in files.items()) + "tinyscript-1.0.dist-info/RECORD,,\n"
    files["tinyscript-1.0.dist-info/RECORD"] = record.encode()
    d.mkdir(parents=True)
    whl = d / "tinyscript-1.0-py3-none-any.whl"
    with zipfile.ZipFile(whl, "w") as z:
        for n, b in files.items():
            z.writestr(zipfile.ZipInfo(n, (2026, 1, 1, 0, 0, 0)), b)
    return whl, hashlib.sha256(whl.read_bytes()).hexdigest()


def fresh_script_install(tmp_path: Path, monkeypatch) -> tuple[Path, dict]:
    """install.py for real on a new empty --target: pip (the interpreter's bundled wheel) downloads the locked
    wheel from a local wheelhouse by hash and installs it with --target, as on the node."""
    import ensurepip

    pips = sorted((Path(ensurepip.__file__).parent / "_bundled").glob("pip-*.whl"))
    if not pips:
        pytest.skip("this interpreter bundles no pip wheel")
    whl, sha = script_wheel(tmp_path / "wheelhouse")
    req = tmp_path / "requirements-bella.txt"
    req.write_text(f"tinyscript==1.0 \\\n    --hash=sha256:{sha}\n")
    monkeypatch.setattr(install, "REQS", req)
    read_lock = install.read_lock
    monkeypatch.setattr(install, "read_lock", lambda path=req: read_lock(path))
    monkeypatch.setattr(install, "pip_base", lambda: [sys.executable, f"{pips[-1]}/pip", "--disable-pip-version-check",
                                                       "--no-cache-dir", "--no-input"])
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    target = tmp_path / "lib"
    assert not target.exists()
    assert install.main(["--target", str(target), "--wheelhouse", str(whl.parent), "--budget", "120",
                         "--heartbeat-interval", "60"]) == 0
    return target, {"tinyscript": ("1.0", [sha])}


def test_fresh_lib_with_a_console_script_passes(tmp_path, monkeypatch):
    target, lock = fresh_script_install(tmp_path, monkeypatch)
    rec = (target / "tinyscript-1.0.dist-info" / "RECORD").read_text()
    assert "../../bin/tinyscript," in rec  # pip --target's own entry for the script
    assert not (target / "bin").exists()  # install.py removed it
    assert node_check.check(dict(GOOD), target, dry_run=False, lock=lock) == []


def test_stray_file_in_target_bin_fails(tmp_path, monkeypatch):
    target, lock = fresh_script_install(tmp_path, monkeypatch)
    (target / "bin").mkdir()
    (target / "bin" / "tinyscript").write_text("#!/bin/sh\n")
    probs = node_check.check(dict(GOOD), target, dry_run=False, lock=lock)
    assert any(p.endswith("bin/tinyscript: in the session lib but in no wheel RECORD") for p in probs), probs


@pytest.mark.contract
def test_session_setup_runs_the_hub_smoke_and_the_guard_right_after_the_install():
    """session_setup.sh: install.py, then node_check.py on the lib it built, nothing between; launch.py runs the script
    before key entry (tests/test_launcher.py), so the smoke and the guard refuse with nothing decrypted."""
    lines = [ln.strip() for ln in (lib.BELLA / "session_setup.sh").read_text().splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    i = next(i for i, ln in enumerate(lines) if '"$here/install.py" --target "$PYLIB"' in ln)
    j = next(i for i, ln in enumerate(lines) if '"$here/node_check.py" --target "$PYLIB"' in ln)
    assert [ln.split()[0] for ln in lines[i + 1:j]] == ["if", "echo", "exit", "fi"], lines[i:j + 1]
    assert lines[j].startswith('"$venv_py"') and "--dry-run" not in lines[j], lines[j]


@pytest.mark.contract
def test_node_check_main_refuses_on_the_hub_smoke_and_the_guard_before_recording(tmp_path, monkeypatch, capsys):
    """A real (non-dry) node_check: after the lock and image checks, the hub smoke on the target and the Requires-Dist
    guard on the lock; each problem is a FAIL line and the run refuses with node_check's tag, nothing recorded."""
    seen = []
    monkeypatch.setattr(node_check, "check", lambda obs, target, dry, lock=None: [])
    monkeypatch.setattr(node_check, "image_check", lambda obs, dry, toml, path=None: obs.update(
        image_packages={}) or [])
    monkeypatch.setattr(node_check, "observe", lambda target: {
        **GOOD, "cudnn": None, "driver": None, "gpu": None, "slurm_job_id": "none", "locked": {}, "image": {},
        "image_python": {}})
    monkeypatch.setattr(node_check, "setup_determinism", lambda seed: {})
    monkeypatch.setattr(node_check, "hub_smoke", lambda target: seen.append(("smoke", target)) or [
        "hub import smoke: huggingface-hub 1.4.1 is the first on sys.path, 2.4.0 locked"])
    monkeypatch.setattr(node_check, "requires_problems", lambda lock, target: seen.append(("guard", target)) or [
        "huggingface-hub 2.4.0 requires httpx2<3,>=2.0.0: not installed"])
    monkeypatch.delenv("CLARA_OUT", raising=False)
    assert node_check.main(["--target", str(tmp_path), "--no-record"]) == 5
    assert seen == [("smoke", tmp_path), ("guard", tmp_path)], seen
    err = capsys.readouterr().err
    assert "node: FAIL hub import smoke: huggingface-hub 1.4.1 is the first on sys.path, 2.4.0 locked" in err
    assert "node: FAIL huggingface-hub 2.4.0 requires httpx2<3,>=2.0.0: not installed" in err
    assert err.rstrip().endswith("(refuse:node-imports)"), err
    seen.clear()
    assert node_check.main(["--dry-run", "--no-record"]) == 0 and seen == []


def test_the_locked_hub_in_the_session_lib_is_not_a_shadowed_image_package(tmp_path):
    """huggingface-hub sits in the session lib on purpose now: neither the dist nor its module is refused as shadowing
    the image (torch still is: test_node_check_fails_closed_on_lib_drift)."""
    wheel = "a" * 64
    t = fake_target(tmp_path, wheel)
    code = b"__version__ = '2.4.0'\n"
    (t / "huggingface_hub").mkdir()
    (t / "huggingface_hub" / "__init__.py").write_bytes(code)
    di = t / "huggingface_hub-2.4.0.dist-info"
    di.mkdir()
    meta = b"Metadata-Version: 2.1\nName: huggingface-hub\nVersion: 2.4.0\n"
    (di / "METADATA").write_bytes(meta)
    (di / "RECORD").write_text(f"huggingface_hub/__init__.py,sha256={b64(code)},{len(code)}\n"
                               f"{di.name}/METADATA,sha256={b64(meta)},{len(meta)}\n{di.name}/RECORD,,\n")
    lock = {"fakepkg": ("1.0", [wheel]), "huggingface-hub": ("2.4.0", ["b" * 64])}
    assert node_check.site_problems(t, lock) == []


@pytest.mark.contract
def test_the_hub_check_cli_refuses_with_its_tag_and_never_imports_torch(tmp_path, monkeypatch, capsys):
    """node_check.py --hub-check, launch.py's check before key entry: no session lib is refused with its own tag,
    hub-check, whatever the first problem's kind; a clean check prints its ok line and exits 0; neither path builds the
    full observation (torch, the run record)."""
    monkeypatch.setattr(node_check, "observe", lambda target: pytest.fail("observe (torch) on --hub-check"))
    assert node_check.main(["--hub-check", "--target", str(tmp_path / "nolib")]) == 5
    err = capsys.readouterr().err
    assert f"node: FAIL {tmp_path / 'nolib'}: no session lib; run session_setup.sh" in err
    assert err.rstrip().endswith("(refuse:hub-check)"), err
    seen = []
    monkeypatch.setattr(node_check, "hub_check", lambda target: seen.append(target) or [])
    assert node_check.main(["--hub-check", "--target", str(tmp_path)]) == 0 and seen == [tmp_path]
    assert capsys.readouterr().out.strip() == node_check.HUB_CHECK_OK


def test_the_hub_check_names_a_locked_dist_missing_or_shadowed_in_the_lib(tmp_path):
    """The lock held against the lib itself: a locked distribution absent from it, or a second dist-info of a locked
    name beside ours, is a named problem even when the image would satisfy the import."""
    wheel = "a" * 64
    t = fake_target(tmp_path, wheel)
    lock = {"fakepkg": ("1.0", [wheel]), "otherpkg": ("2.0", ["b" * 64])}
    problems = node_check.hub_check(t, lock)
    assert "otherpkg: not installed" in problems, problems
    stale = t / "fakepkg-0.9.dist-info"
    stale.mkdir()
    (stale / "METADATA").write_text("Metadata-Version: 2.1\nName: fakepkg\nVersion: 0.9\n")
    problems = node_check.hub_check(t, {"fakepkg": ("1.0", [wheel])})
    assert f"{t}: fakepkg 0.9 installed, 1.0 locked" in problems, problems


@pytest.mark.contract
@pytest.mark.parametrize("problem", ["httpx2: not installed", "hub import smoke: import httpx2 failed (ImportError)",
                                     "/lib/x.py: in the session lib but in no wheel RECORD"])
def test_a_hub_check_refusal_is_tagged_hub_check_and_the_full_check_keeps_its_kinds(tmp_path, monkeypatch, capsys,
                                                                                    problem):
    """6e: every --hub-check refusal prints (refuse:hub-check), a heartbeat.EXIT_REASONS row of its own, so the cell's
    exit line names this check; the same problem from the full node_check keeps refuse_tag's kind."""
    import heartbeat

    monkeypatch.setattr(node_check, "hub_check", lambda target: [problem])
    assert node_check.main(["--hub-check", "--target", str(tmp_path)]) == 5
    err = capsys.readouterr().err
    assert f"node: FAIL {problem}" in err and err.rstrip().endswith("(refuse:hub-check)"), err
    assert heartbeat.EXIT_REASONS["hub-check"][0] == 5
    assert node_check.refuse_tag([problem]) != "hub-check"
    assert node_check.fail_closed([problem]) == 5
    assert capsys.readouterr().err.rstrip().endswith(f"(refuse:{node_check.refuse_tag([problem])})")


def requires_lib(site: Path, requires: dict[str, list[str]]) -> Path:
    """A lib of metadata-only dists: {name: [Requires-Dist, ...]}, each at 1.0."""
    for name, reqs in requires.items():
        di = site / f"{name.replace('-', '_')}-1.0.dist-info"
        di.mkdir(parents=True)
        (di / "METADATA").write_text("Metadata-Version: 2.1\nName: " + name + "\nVersion: 1.0\n" +
                                     "".join(f"Requires-Dist: {r}\n" for r in reqs))
    return site


GENERIC = "Requires-Dist guard: {} not installed, nothing checked"
NAMED = "dep 1.0 requires {}: not installed (the Requires-Dist guard needs it)"


@pytest.mark.parametrize("req, named", [
    ('Packaging[x]>=20; python_version>="3"', True),
    ('packaging (>=20) ; python_version >= "3.8" and (sys_platform == "linux" or os_name == "nt")', True),
    ('packaging @ https://example.invalid/p;q.whl ; python_version ~= "3.9"', True),
    ('packaging==24.*; python_full_version == "3.11.*" and platform_machine not in "arm64 aarch64"', True),
    ('packaging; extra == "test"', False),
    ('packaging>=20; python_version < "3.10"', False),
    ('packaging; sys_platform == "win32" or (implementation_name != "cpython")', False),
    ("packaging-legacy>=1", False),
])
def test_the_guard_without_packaging_names_the_dependent_from_a_pep508_parse(tmp_path, monkeypatch, req, named):
    """packaging missing (the guard's own parser): the fallback names the locked dist whose Requires-Dist, parsed by
    name (extras, a URL, spacing) and with its marker held for linux cp311 with no extras, needs it; otherwise the
    generic line. Never []: the guard refuses either way. On 5162702 the extra-only and other-Python cases were named
    (a regex on the requirement's prefix)."""
    site = requires_lib(tmp_path / "pylib", {"dep": [req, "unrelated>=1"], "other": ["unrelated>=1"]})
    for mod in ("packaging", "packaging.requirements"):
        monkeypatch.setitem(sys.modules, mod, None)
    problems = node_check.requires_problems({"dep": ("1.0", []), "other": ("1.0", [])}, site, [])
    assert problems == [NAMED.format("packaging") if named else GENERIC.format("packaging")], problems


def test_the_guard_fallback_matches_the_missing_module_by_its_normalized_name(tmp_path, monkeypatch):
    """The ImportError gives a module name (typing_extensions); a Requires-Dist spells the dist (Typing-Extensions):
    PEP 503 names match. On 5162702 this was the generic line."""
    site = requires_lib(tmp_path / "pylib", {"dep": ["Typing-Extensions>=4; python_version >= '3.8'"]})

    def missing(*a, **k):
        raise ModuleNotFoundError("No module named 'typing_extensions'", name="typing_extensions")

    monkeypatch.setattr(install, "unmet_requires", missing)
    assert node_check.requires_problems({"dep": ("1.0", [])}, site, []) == [NAMED.format("typing_extensions")]
    assert node_check.requires_problems({"other": ("1.0", [])}, site, []) == [GENERIC.format("typing_extensions")]


@pytest.mark.parametrize("marker, holds", [
    ('python_version >= "3.11"', True), ('python_version > "3.11"', False), ('python_version ~= "3.9"', True),
    ('python_full_version ~= "3.10.0"', False), ('python_version == "3.*"', True),
    ('python_version != "3.11.*"', False),
    ("'linux' == sys_platform", True), ('"86" in platform_machine', True), ('platform_machine not in "x86_64"', False),
    ('extra == "cli"', False), ('(os_name == "nt" or os_name == "posix") and python_version < "4"', True),
])
def test_the_fallback_marker_evaluation_holds_the_node_values(marker, holds):
    assert node_check.marker_holds(marker, install.NODE_MARKERS) is holds


@pytest.mark.parametrize("req", ['packaging; python_version >>= "3"', "packaging; nosuchvar == '1'",
                                 'packaging; python_version >= "3" and', 'packaging; os_name < "posix"'])
def test_an_unreadable_marker_still_names_the_dependent(req):
    """A marker the fallback cannot read counts as holding: the refusal names a candidate rather than no one."""
    with pytest.raises(ValueError):
        node_check.marker_holds(req.split(";", 1)[1], install.NODE_MARKERS)
    assert node_check.requirement_needs(req, "packaging")


def copy_dist(name: str, site: Path) -> None:
    """One distribution of this env into `site` file by file as its RECORD lists them, so its hashes hold, as pip
    --target would have put the wheel there; console scripts outside the site dir are dropped (install.drop_scripts)."""
    import importlib.metadata as md

    d = md.distribution(name)
    for f in d.files or []:
        src = Path(d.locate_file(f))
        if str(f).startswith("..") or "__pycache__" in f.parts or not src.is_file():
            continue
        dst = site / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
        if f.name == "RECORD" and f.parent.name.endswith(".dist-info"):
            dst.write_text("".join(ln for ln in dst.read_text().splitlines(keepends=True) if not ln.startswith("../")))


def image_closure(lock: dict) -> set[str]:
    """What the image must hold for the lock: every Requires-Dist (node markers) of the locked packages and of the hub
    smoke's transformers, followed through, less the lock itself (filelock, fsspec, packaging, pyyaml, tqdm, ...)."""
    import importlib.metadata as md

    from packaging.requirements import Requirement

    locked, seen, todo = {install.norm(n) for n in lock}, set(), ["transformers", *lock]
    while todo:
        n = install.norm(todo.pop())
        if n in seen:
            continue
        seen.add(n)
        for r in md.distribution(n).requires or []:
            req = Requirement(r)
            if not req.marker or req.marker.evaluate(install.NODE_MARKERS):
                todo.append(req.name)
    return seen - locked


def real_session_venv(tmp_path: Path) -> tuple[Path, Path, Path]:
    """The session venv as session_setup.sh builds it: `-I -m venv --without-pip` from the uv CPython 3.11 (its own prefix,
    not this env's), the locked lib in its site-packages, and _bella_image.pth (seal_venv's lines)
    naming an image site dir. The image holds the lock's image-side requirements, linked from this env top-level entry by
    top-level entry, as the node's image holds them: none of them is in the lib."""
    import importlib.metadata as md

    venv = tmp_path / "venv-sesion"
    subprocess.run([sys._base_executable, "-I", "-m", "venv", "--without-pip", str(venv)], check=True)
    pylib = venv / node_check.SITE_REL
    # Its own prefix and site dir: nothing of this env's site-packages reaches it but through the .pth below.
    seen = json.loads(subprocess.run([str(venv / "bin" / "python"), "-I", "-c", "import json, sys; "
                                      "print(json.dumps([sys.prefix, sys.path]))"],
                                     capture_output=True, text=True, check=True).stdout)
    assert pylib.is_dir() and seen[0] == str(venv) and str(pylib) in seen[1], seen
    assert not any(os.path.realpath(p) == os.path.realpath(s) for p in seen[1] for s in sys.path if "site-packages" in s)
    lock = install.read_lock()
    for name in lock:
        copy_dist(name, pylib)
    image = tmp_path / "image" / "lib" / "python3.11" / "site-packages"
    image.mkdir(parents=True)
    for name in image_closure(lock):
        d = md.distribution(name)
        for top in {f.parts[0] for f in d.files or [] if not str(f).startswith("..")}:
            if not (image / top).exists():
                (image / top).symlink_to(Path(d.locate_file(top)))
    (pylib / node_check.IMAGE_PTH).write_text("".join(ln + "\n" for ln in node_check.pth_lines([str(image)])))
    return venv, pylib, image


def real_hub_check(venv: Path, pylib: Path) -> subprocess.CompletedProcess:
    """node_check.py --hub-check with launch.hub_check's argv, -I -B included, under the venv's interpreter."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYLIB")}
    return subprocess.run([str(venv / "bin" / "python"), "-I", "-B", str(lib.BELLA / "node_check.py"), "--hub-check",
                           "--target", str(pylib)], capture_output=True, text=True,
                           timeout=lib.T(400), env=env, cwd="/")


@pytest.mark.contract
def test_the_hub_check_under_the_real_venv_layout_sees_the_image_through_the_pth(tmp_path):
    """The review of 30eb413 held that the --hub-check guard, run under -I, cannot see the image. Under the real layout
    (a venv built from the base interpreter, the lock in its site-packages, _bella_image.pth naming the image) site
    still processes the .pth under -I, so the image's packages meet the lock's Requires-Dist: exit 0. Without the .pth
    the image is gone and the check refuses with its tag, naming an image-side requirement (hub needs filelock, ...);
    with the image's packaging at a release the hub does not accept it refuses naming that requirement."""
    venv, pylib, image = real_session_venv(tmp_path)
    r = real_hub_check(venv, pylib)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == node_check.HUB_CHECK_OK, r.stdout + r.stderr

    pth = pylib / node_check.IMAGE_PTH
    lines = pth.read_text()
    pth.unlink()
    r = real_hub_check(venv, pylib)
    assert r.returncode == 5, r.stdout + r.stderr
    assert r.stderr.rstrip().endswith("(refuse:hub-check)"), r.stderr
    image_side = sorted(install.norm(n) for n in ("filelock", "fsspec", "packaging", "pyyaml", "tqdm"))
    assert any(re.match(rf"node: FAIL huggingface-hub 2\.4\.0 requires {n}\b.*: not installed\b", ln, re.I)
               for ln in r.stderr.splitlines() for n in image_side), r.stderr

    pth.write_text(lines)
    real = next(image.glob("packaging-*.dist-info"))
    real.unlink()
    old = image / "packaging-1.0.dist-info"
    old.mkdir()
    (old / "METADATA").write_text("Metadata-Version: 2.1\nName: packaging\nVersion: 1.0\n")
    r = real_hub_check(venv, pylib)
    assert r.returncode == 5, r.stdout + r.stderr
    assert r.stderr.rstrip().endswith("(refuse:hub-check)"), r.stderr
    assert re.search(r"(?m)^node: FAIL huggingface-hub 2\.4\.0 requires packaging\S*: 1\.0 installed$", r.stderr), \
        r.stderr
