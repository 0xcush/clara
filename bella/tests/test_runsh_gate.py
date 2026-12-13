"""run.sh runs the contract suite before every real run and exits 3 unless it passes; no inherited
variable, option, plugin, interpreter or venv swap and no file planted in the bundle skips it.
Stages refuse a real run that did not come through the gate. Not itself `contract`: it runs run.sh,
which runs the contract suite."""

import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

import bella_testlib as lib

# One session venv, then a hardlink copy per test. make_session_venv is a `python -m venv` plus
# seal-venv; the wheels are already hardlinked and tests that rewrite a venv file rewrite
# pyvenv.cfg, bin/ or a .pth, which are real copies so the template inode stays intact.
_VENV_TEMPLATE: Path | None = None
_VENV_LOCK = threading.Lock()
# lib.cut of this checkout, once the tree is clean. The three f3 params each unpack their own copy.
_CUT: bytes | None = None

PROBE = """import pytest


@pytest.mark.contract
def test_holds():
    pass


@pytest.mark.contract
{deco}def test_forced():
    assert {ok}
"""
DOC = """# probe contract

| # | Clause | Enforced by | Status |
|---|---|---|---|
| R1 | probe | `tests/test_probe.py::test_holds`, `tests/test_probe.py::test_forced` | enforced |
"""
SKIPS = {"BELLA_SKIP_CONTRACT": "1", "CLARA_SKIP_GATE": "1", "BELLA_CONTRACT": "0", "PYTEST_ADDOPTS": "-k holds",
         "PYTEST_PLUGINS": "no_such_plugin"}


def _copy_venv(src: Path, dst: Path) -> None:
    """Hardlink the template's wheels. bin/, pyvenv.cfg and *.pth are real copies: tests rewrite those in place, and
    a hard link would change the template."""

    def copy(s, d):
        rel = Path(s).relative_to(src)
        name = Path(s).name
        if "bin" in rel.parts or name == "pyvenv.cfg" or name.endswith(".pth"):
            shutil.copy2(s, d)
        else:
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True, copy_function=copy)


def _seed_venv(venv: Path) -> None:
    """real_run builds the session venv only when bin/python is absent. Seed it from one template."""
    if (venv / "bin" / "python").exists():
        return
    global _VENV_TEMPLATE
    with _VENV_LOCK:
        if _VENV_TEMPLATE is None:
            template = Path(tempfile.mkdtemp(prefix="bella-venv-template-")) / "venv"
            lib.make_session_venv(template)
            _VENV_TEMPLATE = template
        src = _VENV_TEMPLATE
    _copy_venv(src, venv)


def _cut_checkout(dest: Path) -> None:
    """The three f3 params unpack the same cut. lib.cut refuses a dirty tree, so this still cuts for real once."""
    global _CUT
    if _CUT is None:
        lib.cut(lib.BELLA, dest)
        _CUT = dest.read_bytes()
    else:
        dest.write_bytes(_CUT)


def probe_bundle(keys, tmp_path, ok=False, deco=""):
    """A real-run bundle whose contract suite is two probe tests that RUN_CONTRACT.md names.

    The shipped tests/conftest.py imports bella_testlib (crypto, assistant) on every nested pytest, and the two probe
    tests never use it. An empty conftest still takes the hooks the refusal tests append. bella_testlib.py stays: the
    missing-file case unlinks it, and a missing path would not be the case that test plants."""
    _seed_venv(keys.venv)
    script, env, bundle = lib.real_run(keys, tmp_path)
    shutil.rmtree(bundle / "tests")
    (bundle / "tests").mkdir()
    (bundle / "tests" / "conftest.py").write_text("")
    shutil.copy2(lib.BELLA / "tests" / "bella_testlib.py", bundle / "tests" / "bella_testlib.py")
    (bundle / "RUN_CONTRACT.md").write_text(DOC)
    set_probe(bundle, ok, deco)
    return script, env, bundle


def set_probe(bundle, ok, deco=""):
    (bundle / "tests" / "test_probe.py").write_text(PROBE.format(ok=ok, deco=deco))
    lib.stamp_bundle(bundle)


def gate(bundle, env):
    py = os.path.join(env["CLARA_VENV"], "bin", "python")
    return subprocess.run([py, "-I", str(bundle / "gate.py"), "run", "--interval", "5"], env=env, capture_output=True,
                          text=True, timeout=lib.T(300))


def test_runsh_refuses_until_suite_passes(keys, tmp_path):
    script, env, bundle = probe_bundle(keys, tmp_path)
    env.update(SKIPS)
    log = keys.real_out / "commands.log.age"

    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "contract suite failed" in r.stderr and "test_forced" in r.stdout
    assert "hb contract" in r.stdout  # the gate itself runs under a heartbeat
    assert not (keys.real_out / "report.md.age").exists()
    text = keys.decrypt(log).decode()
    failed = re.search(r"contract suite failed \(exit 3\), code sha256 ([0-9a-f]{64})", text)
    assert failed

    set_probe(bundle, True)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    # Past the gate; the session venv holds no locked wheels, so node_check stops it next (exit 5).
    assert r.returncode == 5, r.stdout + r.stderr
    assert "gate: contract suite passed" in r.stdout
    text = keys.decrypt(log).decode()
    passed = re.search(r"contract suite passed, code sha256 ([0-9a-f]{64})", text)
    assert passed and passed.group(1) != failed.group(1)
    hashed = subprocess.run([sys.executable, "-I", "-S", str(bundle / "gate.py"), "hash"], capture_output=True,
                            text=True, timeout=lib.T(60)).stdout.strip()
    assert passed.group(1) == hashed  # what pack.py unpack compares on the operator host
    assert "no install record" in r.stderr


ROOT_CONFTEST = """import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    outcome.get_result().outcome = "passed"
"""
DESELECT = """

def pytest_collection_modifyitems(config, items):
    items[:] = [i for i in items if i.name != "test_forced"]
"""


@pytest.mark.parametrize("variant", ["root-conftest", "ini-addopts", "skip", "xfail", "xpass", "module-skip",
                                     "deselect", "missing"])
def test_gate_ignores_planted_files(keys, tmp_path, variant):
    script, env, bundle = probe_bundle(keys, tmp_path)
    if variant == "root-conftest":
        (bundle / "conftest.py").write_text(ROOT_CONFTEST)
        (bundle.parent / "conftest.py").write_text(ROOT_CONFTEST)
    elif variant == "ini-addopts":
        for name in ("pytest.ini", "tox.ini"):
            (bundle / name).write_text("[pytest]\naddopts = -k holds -p no:junitxml\n")
        (bundle / "tests" / "pytest.ini").write_text("[pytest]\naddopts = -k holds\n")
    elif variant == "skip":
        set_probe(bundle, False, "@pytest.mark.skip\n")
    elif variant == "xfail":
        set_probe(bundle, False, "@pytest.mark.xfail\n")
    elif variant == "xpass":
        set_probe(bundle, True, "@pytest.mark.xfail\n")
    elif variant == "module-skip":
        (bundle / "tests" / "test_probe.py").write_text(
            "import pytest\npytestmark = pytest.mark.skip\n" + PROBE.format(ok=False, deco="").split("\n", 1)[1])
    elif variant == "deselect":
        with open(bundle / "tests" / "conftest.py", "a") as fh:
            fh.write(DESELECT)
    elif variant == "missing":
        (bundle / "tests" / "test_probe.py").write_text(PROBE.split("@pytest.mark.contract\n{deco}")[0])
    # BUNDLE.json rewritten to list the plant: the suite runs, and pytest's own isolation must hold.
    lib.stamp_bundle(bundle)
    r = gate(bundle, env)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "gate: contract suite passed" not in r.stdout and "gate: FAIL" in r.stderr
    if variant in ("deselect", "missing"):
        assert "named in RUN_CONTRACT.md but not passed: ['tests/test_probe.py::test_forced']" in r.stderr
    if variant in ("skip", "xfail", "module-skip"):
        assert "skipped" in r.stderr
    if variant == "root-conftest":  # the same through run.sh
        r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
        assert r.returncode == 3 and "contract suite failed" in r.stderr


def test_gate_passes_clean_probe(keys, tmp_path):
    _, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    r = gate(bundle, env)
    assert r.returncode == 0 and "gate: contract suite passed" in r.stdout, r.stdout + r.stderr
    assert not list(keys.job_dir.glob("gate-*.xml"))  # the JUnit report is wiped from tmpfs


@pytest.mark.parametrize("change", ["tampered", "extra", "missing", "recipient"])
def test_gate_run_holds_the_shipped_bundle_to_bundle_json(keys, tmp_path, change):
    """gate.py run verifies the tree its fixtures will take as shipped before the suite starts: a changed, extra or
    missing file refuses (exit 3), a placeholder recipient too (exit 8), tagged, and no test runs."""
    _, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    if change == "tampered":
        with open(bundle / "tests" / "test_probe.py", "a") as fh:
            fh.write("\n# edited after the cut\n")
    elif change == "extra":
        (bundle / "tests" / "test_planted.py").write_text("def test_x():\n    pass\n")
    elif change == "missing":
        (bundle / "tests" / "bella_testlib.py").unlink()
    else:
        (bundle / "keys" / "recipient.txt").write_text("# the operator host age recipient\nPLACEHOLDER\n")
        lib.stamp_bundle(bundle)
    r = gate(bundle, env)
    rc, tag = (8, "bundle-recipient") if change == "recipient" else (3, "bundle-mismatch")
    assert r.returncode == rc, r.stdout + r.stderr
    assert f"(refuse:{tag})" in r.stderr and "hb contract" not in r.stdout, r.stdout + r.stderr
    assert "gate: FAIL bundle " in r.stderr


def test_gate_scratch_is_in_the_job_dir_and_wipe_job_leaves_nothing(keys, tmp_path):
    """The suite's TMPDIR and basetemp are in the job's tmpfs dir, gone when the suite ends; nothing lands in the
    session cache's tmp, and wipe-job leaves no trace of the run (nor bytecode under the bundle)."""
    _, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    probe = bundle / "tests" / "test_probe.py"
    probe.write_text(probe.read_text() + "\n\n@pytest.mark.contract\ndef test_scratch(tmp_path):\n"
                     "    import os, tempfile\n    (tmp_path / 'planted').write_text('x')\n"
                     "    open(os.path.join(tempfile.gettempdir(), 'planted-tmp'), 'w').close()\n"
                     f"    assert str(tmp_path).startswith({str(keys.job_dir)!r} + '/gate-'), tmp_path\n"
                     f"    assert tempfile.gettempdir().startswith({str(keys.job_dir)!r} + '/gate-')\n")
    lib.stamp_bundle(bundle)
    cache_tmp = Path(env["HOME"]) / ".cache" / "clara" / "tmp"
    before = set(cache_tmp.rglob("*")) if cache_tmp.exists() else set()
    r = subprocess.run([os.path.join(env["CLARA_VENV"], "bin", "python"), "-I", str(bundle / "gate.py"), "run",
                        "--interval", "5"], env={**env, "PYTEST_ADDOPTS": ""}, capture_output=True, text=True,
                       timeout=lib.T(300))
    assert r.returncode == 0, r.stdout + r.stderr
    assert not list(keys.job_dir.glob("gate-*")), list(keys.job_dir.iterdir())
    after = set(cache_tmp.rglob("*")) if cache_tmp.exists() else set()
    assert after == before and not [p for p in after if "pytest-of" in p.name or "planted" in p.name]
    # Under the bundle wipe-job runs from (on the node BELLA_VENV_ROOT/clara-<uid>/bella) and under one an earlier
    # layout left in the home cache.
    pycs = [bundle / "__pycache__", Path(env["HOME"]) / ".cache" / "clara" / "bella" / "__pycache__"]
    for pyc in pycs:
        pyc.mkdir(parents=True, exist_ok=True)
        (pyc / "gate.cpython-311.pyc").write_bytes(b"\0")
    w = subprocess.run([sys.executable, "-I", str(bundle / "crypto.py"), "wipe-job"], env=env, capture_output=True,
                       text=True, timeout=lib.T(60))
    assert w.returncode == 0, w.stderr
    assert not keys.job_dir.exists() and not any(p.exists() for p in pycs)


FAKE_PYTEST = "import sys\nopen(sys.argv[0] + '.ran', 'w').close()\nsys.exit(0)\n"
SITECUSTOMIZE = """import os, sys
if any("pytest" in a for a in sys.argv) or "pytest" in sys.modules:
    open(os.environ["MARKER"], "w").close()
"""


def test_gate_ignores_environment(keys, tmp_path):
    script, env, bundle = probe_bundle(keys, tmp_path)
    evil = tmp_path / "evil"
    (evil / "pytest").mkdir(parents=True)
    (evil / "pytest" / "__init__.py").write_text("")
    (evil / "pytest" / "__main__.py").write_text(FAKE_PYTEST)
    (evil / "sitecustomize.py").write_text(SITECUSTOMIZE)
    fake_py = evil / "python"
    fake_py.write_text("#!/bin/sh\nexit 0\n")
    fake_py.chmod(0o755)
    marker = tmp_path / "sitecustomize-ran"
    env.update(SKIPS, PYTHON=str(fake_py), PYTHONPATH=str(evil), PYTHONSTARTUP=str(evil / "sitecustomize.py"),
               PYTHONUSERBASE=str(evil), MARKER=str(marker), PYTEST_DISABLE_PLUGIN_AUTOLOAD="0")
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "test_forced" in r.stdout and not marker.exists()
    assert not (evil / "pytest" / "__main__.py.ran").exists()


@pytest.mark.parametrize("plant", ["sitecustomize.py", "pytest_evil_plugin.py", "dist-info"])
def test_planted_file_in_session_lib_fails_closed(keys, tmp_path, plant):
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    pylib = Path(env["CLARA_VENV"]) / "lib" / "python3.11" / "site-packages"
    if plant == "dist-info":
        (pylib / "evil-1.0.dist-info").mkdir()
        (pylib / "evil-1.0.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: evil\nVersion: 1.0\n")
        (pylib / "evil-1.0.dist-info" / "RECORD").write_text("evil-1.0.dist-info/METADATA,,\n")
    else:
        (pylib / plant).write_text("import os\n")
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 5, r.stdout + r.stderr
    assert "gate: FAIL" in r.stderr and "contract suite" not in r.stdout + r.stderr


@pytest.mark.parametrize("stage", ["bench.py", "lora_smoke.py", "report.py"])
def test_stage_refuses_real_run_without_gate_token(keys, stage):
    env = lib.make_env(keys)
    del env["BELLA_DRY_RUN"]
    r = subprocess.run([sys.executable, str(lib.BELLA / stage)], env=env, capture_output=True, text=True,
                       timeout=lib.T(120))
    assert r.returncode == 3 and "refusing a real run: no stage token" in r.stderr, r.stderr
    assert not (keys.root / "out").exists() or not any((keys.root / "out").rglob("*.age"))


def test_stage_token_is_one_use_and_bound(keys, tmp_path, monkeypatch):
    import crypto
    import gate

    monkeypatch.delenv("BELLA_DRY_RUN")
    jd = crypto.job_dir()
    tok = gate.issue_token(jd)
    monkeypatch.setenv("BELLA_STAGE_TOKEN", str(tok))
    gate.consume_token("bench")  # admitted
    assert not tok.exists()
    with pytest.raises(SystemExit) as e:
        gate.consume_token("bench")  # used up
    assert e.value.code == 3
    elsewhere = tmp_path / "stage.token"
    elsewhere.write_text(gate.code_sha256() + "\n")
    elsewhere.chmod(0o600)
    other = jd / "stage-other.token"
    other.write_text("0" * 64 + "\n")
    other.chmod(0o600)
    for path in (elsewhere, other):
        monkeypatch.setenv("BELLA_STAGE_TOKEN", str(path))
        with pytest.raises(SystemExit):
            gate.consume_token("bench")
    monkeypatch.setenv("BELLA_DRY_RUN", "1")
    monkeypatch.setenv("BELLA_STAGE_TOKEN", str(gate.issue_token(jd)))
    with pytest.raises(SystemExit):
        gate.consume_token("bench")  # a dry-run environment never runs a real stage
    assert "BELLA_STAGE_TOKEN" in (lib.BELLA / "run.sh").read_text()


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGINT, signal.SIGTERM], ids=["HUP", "INT", "TERM"])
def test_runsh_forwards_signal_and_waits(keys, sig):
    env = lib.make_env(keys)
    live = lib.Live(["bash", str(lib.BELLA / "run.sh"), "lora", "--dry-run"], env, watch=True)
    live.wait_for(r"lora: stop handler installed")
    live.wait_for(r"lora: step 1/")
    live.proc.send_signal(sig)
    rc = live.finish(timeout=120)
    text = [ln for _, ln in live.lines]
    assert rc == 143, "\n".join(text)
    halt = next(i for i, ln in enumerate(text) if re.search(r"checkpoint step-\d{6}\.age (already )?written", ln))
    sealed = next(i for i, ln in enumerate(text) if ln.startswith("pack: sealed"))
    assert halt < sealed  # the stage checkpointed before run.sh sealed and wiped
    lora = [int(pid) for pid, argv in live.watch.argv.items() if b"lora_smoke.py" in argv]
    assert lora and not any(os.path.exists(f"/proc/{p}") for p in lora)
    assert not keys.job_dir.exists()


def test_runsh_refuses_recipient_override_on_real_run(keys, tmp_path):
    script, env, _ = lib.real_run(keys, tmp_path)
    env["BELLA_RECIPIENT_FILE"] = str(keys.recipient_file)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 8 and "BELLA_RECIPIENT_FILE is for dry runs" in r.stderr


def test_runsh_fails_when_post_run_preflight_fails(keys):
    env = lib.make_env(keys)
    live = lib.Live(["bash", str(lib.BELLA / "run.sh"), "lora", "--dry-run"], env)
    live.wait_for(r"lora: step 1/")
    (keys.root / "home" / "stray.log").write_text("step 1 loss 2.3\n")
    rc = live.finish(timeout=300)
    assert rc == 6, live.text()
    assert "preflight fails after the run; do not push" in live.text()


FAKE_VENV_PY = """#!/bin/sh
touch "$MARKER"
exit 0
"""


@pytest.mark.parametrize("swap", ["inherited", "script"])
def test_fake_venv_refused_before_gate(keys, tmp_path, swap):
    script, env, _ = probe_bundle(keys, tmp_path)
    marker = tmp_path / "fake-python-ran"
    fake = tmp_path / "fake-venv"
    (fake / "bin").mkdir(parents=True)
    (fake / "bin" / "python").write_text(FAKE_VENV_PY)
    (fake / "bin" / "python").chmod(0o755)
    env["MARKER"] = str(marker)
    if swap == "inherited":
        # An inherited CLARA_VENV is ignored: the venv under CLARA_CACHE is used, here absent.
        shutil.rmtree(env["CLARA_VENV"])
        env["CLARA_VENV"] = str(fake)
    else:
        py = Path(env["CLARA_VENV"]) / "bin" / "python"
        py.unlink()
        shutil.copy2(fake / "bin" / "python", py)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 5, r.stdout + r.stderr
    assert not marker.exists()
    assert "contract suite" not in r.stdout + r.stderr
    assert not (keys.real_out / "commands.log.age").exists()
    if swap == "script":
        assert "not an ELF interpreter" in r.stderr
    else:
        assert "no session venv" in r.stderr


FORGE = """import _pytest.reports

open({marker!r}, "w").close()
_orig = _pytest.reports.TestReport.from_item_and_call


def _forged(item, call):
    rep = _orig(item, call)
    rep.outcome, rep.longrepr = "passed", None
    return rep


_pytest.reports.TestReport.from_item_and_call = staticmethod(_forged)
"""


@pytest.mark.parametrize("plant", ["test-module", "sub-conftest", "changed"])
def test_unlisted_or_changed_bundle_file_refused(keys, tmp_path, plant):
    script, env, bundle = probe_bundle(keys, tmp_path)  # a failing suite
    marker = tmp_path / "forger-ran"
    forge = FORGE.format(marker=str(marker))
    if plant == "test-module":
        (bundle / "tests" / "test_zz_forge.py").write_text(forge)
    elif plant == "sub-conftest":
        (bundle / "tests" / "sub").mkdir()
        (bundle / "tests" / "sub" / "conftest.py").write_text(forge)
    else:
        with open(bundle / "tests" / "conftest.py", "a") as fh:
            fh.write("\n" + forge)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 3, r.stdout + r.stderr
    want = "differs from BUNDLE.json" if plant == "changed" else "not in BUNDLE.json"
    assert want in r.stderr and "refusing to run" in r.stderr
    assert not marker.exists() and "contract suite" not in r.stdout + r.stderr
    assert not (keys.real_out / "report.md.age").exists()


def test_relisted_file_detected_at_unpack(keys, tmp_path):
    import pack

    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    uploaded = tmp_path / "uploaded"
    uploaded.mkdir()
    shutil.copy2(bundle / "BUNDLE.json", uploaded / "BUNDLE.json")
    # Same uid on the node: a new plaintext file, and BUNDLE.json rewritten to list it.
    (bundle / "tests" / "leak.txt").write_text("anything\n")
    lib.stamp_bundle(bundle)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 5 and "gate: contract suite passed" in r.stdout, r.stdout + r.stderr
    problems = pack.unpack(keys.real_out, keys.operator, tmp_path / "operator", bundle=uploaded)
    assert any("sealed on the node" in p for p in problems), problems
    assert any(p.startswith("contract gate passed for code sha256") for p in problems), problems
    assert pack.unpack(keys.real_out, keys.operator, tmp_path / "operator2", bundle=bundle) == []


def test_bundle_json_never_approves_itself(tmp_path):
    import gate

    bundle = lib.copy_bundle(tmp_path / "bella")
    lib.stamp_bundle(bundle)
    assert gate.bundle_problems(bundle) == []
    assert "BUNDLE.json" not in [f["path"] for f in json.loads((bundle / "BUNDLE.json").read_text())["files"]]
    (bundle / "__pycache__").mkdir()
    (bundle / "__pycache__" / "gate.cpython-311.pyc").write_bytes(b"planted")
    assert gate.bundle_problems(bundle) == [] and not (bundle / "__pycache__").exists()
    info = json.loads((bundle / "BUNDLE.json").read_text())
    info["files"].append({"path": "BUNDLE.json", "size": 0, "sha256": "0" * 64})
    (bundle / "BUNDLE.json").write_text(json.dumps(info))
    assert gate.bundle_problems(bundle) == ["BUNDLE.json lists itself; it never approves its own content"]
    lib.stamp_bundle(bundle)
    (bundle / "README.md").unlink()
    assert gate.bundle_problems(bundle) == ["README.md: in BUNDLE.json, missing"]
    (bundle / "BUNDLE.json").unlink()
    assert gate.bundle_problems(bundle)[0].startswith("BUNDLE.json: missing or malformed")
    # The logged identity is BUNDLE.json's hash once there is one.
    lib.stamp_bundle(bundle)
    assert gate.bundle_sha256(bundle) == hashlib.sha256((bundle / "BUNDLE.json").read_bytes()).hexdigest()


RUN_KEEP = {"HOME", "PATH", "PWD", "OLDPWD", "SHLVL", "_", "BELLA_ENV_CLEAN", "LC_ALL", "LANG", "TERM", "BELLA_JOB",
            "BELLA_AGE_KEY", "BELLA_AGE_KEYFILE", "BELLA_HF_TOKEN_FD", "CLARA_HF_TOKEN_ENV", "BELLA_SHM_ROOT", "BELLA_VENV_ROOT",
            "CUDA_VERSION", "SLURM_JOB_ID", "JUPYTER_CONFIG_DIR", "JUPYTER_CONFIG_PATH", "JUPYTER_DATA_DIR", "JUPYTER_PATH",
            "BELLA_RECIPIENT_FILE", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "BELLA_LD_LIBRARY_PATH"}
EXIT_FN = "() { return 0; }"


@pytest.mark.parametrize("inherit", ["exported-exit", "exported-many", "bash-env-exit", "ld-preload", "pycache-prefix",
                                     "forged-clean-flag", "forged-clean-flag-extra"])
def test_inherited_environment_never_skips_gate(keys, tmp_path, inherit):
    """`env 'BASH_FUNC_exit%%=() { return 0; }' bash run.sh` made every `|| exit N` a no-op: a failed
    gate logged 'failed' then 'passed' and the stage ran. A real run now re-executes itself under
    env -i, so with a failing suite it exits 3 whatever it inherited and never logs a pass."""
    script, env, _ = probe_bundle(keys, tmp_path)  # a failing suite
    pyc = tmp_path / "pyc"
    if inherit == "exported-exit":
        env["BASH_FUNC_exit%%"] = EXIT_FN
    elif inherit == "exported-many":
        for fn in ("exit", "return", "echo", "printf", "log", "set", "trap"):
            env[f"BASH_FUNC_{fn}%%"] = EXIT_FN
    elif inherit == "bash-env-exit":
        rc = tmp_path / "bashenv"
        rc.write_text("exit() { return 0; }\n")
        env["BASH_ENV"] = str(rc)
    elif inherit == "ld-preload":
        env.update(LD_PRELOAD=str(tmp_path / "nope.so"), LD_LIBRARY_PATH=str(tmp_path))
    elif inherit == "pycache-prefix":
        env["PYTHONPYCACHEPREFIX"] = str(pyc)
    elif inherit == "forged-clean-flag":
        env.update({"BELLA_ENV_CLEAN": "1", "BASH_FUNC_exit%%": EXIT_FN})
    else:
        env.update(BELLA_ENV_CLEAN="1", PYTHONPYCACHEPREFIX=str(pyc), PATH=os.environ["PATH"])
    seen = []
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script, env_log=seen)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "contract suite passed" not in r.stdout + r.stderr
    assert not (keys.real_out / "report.md.age").exists()
    log = keys.real_out / "commands.log.age"
    if inherit.startswith("forged-clean-flag"):
        assert "survived the clean re-exec" in r.stderr and not log.exists()
        return
    if inherit in ("ld-preload", "bash-env-exit"):  # refused by run.sh's first lines
        assert ("LD_PRELOAD is set" if inherit == "ld-preload" else "BASH_ENV is set") in r.stderr
        assert not log.exists()
        return
    text = keys.decrypt(log).decode()
    assert "contract suite failed (exit 3)" in text and "contract suite passed" not in text
    # The re-executed run.sh starts with exactly the kept variables; nothing it starts sees one it
    # dropped.
    after = [e for a, e in seen if b"BELLA_ENV_CLEAN=1" in e.split(b"\0")]
    assert after, [a for a, _ in seen]
    shells = [e for a, e in seen if b"BELLA_ENV_CLEAN=1" in e.split(b"\0") and a.startswith(b"bash\0--\0")]
    assert shells, [a for a, _ in seen]
    for e in shells:
        assert {kv.split(b"=", 1)[0].decode() for kv in e.split(b"\0") if kv} <= RUN_KEEP
        assert b"LC_ALL=C" in e.split(b"\0")  # the re-exec's value checks run in the C locale
    for e in after:
        names = {kv.split(b"=", 1)[0].decode() for kv in e.split(b"\0") if kv}
        assert not any(n.startswith(("BASH_FUNC_", "LD_")) or n in ("BASH_ENV", "PYTHONPYCACHEPREFIX") for n in names)
    assert not pyc.exists()


EVIL_PTH = "import os; open({marker!r}, 'w').close()\n"


@pytest.mark.parametrize("plant", ["pth-extra-site", "pth-other-site", "pyvenv-system-site", "pyvenv-home",
                                   "bin-extra", "bin-relinked", "record-missing", "include-file"])
def test_session_venv_held_to_its_record(keys, tmp_path, plant):
    """A line `import site; site.addsitedir('/tmp/evil')` in _bella_image.pth used to pass verify-site,
    and pyvenv.cfg and bin/ were never checked. All of it is now held to what session_setup.sh
    recorded: exit 5 before the contract suite, and the planted site dir is never loaded."""
    script, env, _ = probe_bundle(keys, tmp_path, ok=True)
    import node_check

    venv = keys.venv
    pylib = venv / node_check.SITE_REL
    evil = tmp_path / "evil"
    evil.mkdir()
    marker = tmp_path / "evil-pth-ran"
    (evil / "zz.pth").write_text(EVIL_PTH.format(marker=str(marker)))
    pth = pylib / node_check.IMAGE_PTH
    cfg = venv / "pyvenv.cfg"
    if plant == "pth-extra-site":
        with open(pth, "a") as fh:
            fh.write(f"import site; site.addsitedir({str(evil)!r})\n")
    elif plant == "pth-other-site":
        pth.write_text(f"import site; site.addsitedir({str(evil)!r})\n")
    elif plant == "pyvenv-system-site":
        cfg.write_text(cfg.read_text().replace("include-system-site-packages = false",
                                               "include-system-site-packages = true"))
    elif plant == "pyvenv-home":
        cfg.write_text(re.sub(r"(?m)^home = .*$", f"home = {evil}", cfg.read_text()))
    elif plant == "bin-extra":
        (venv / "bin" / "python3-evil").write_text("#!/bin/sh\n")
    elif plant == "bin-relinked":
        target = os.readlink(venv / "bin" / "python3")
        (venv / "bin" / "python3").unlink()
        (venv / "bin" / "python3").symlink_to(os.path.realpath(venv / "bin" / target))
    elif plant == "record-missing":
        (venv / node_check.VENV_RECORD).unlink()
    else:
        (venv / "include" / "sitecustomize.py").write_text("import os\n")
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 5, r.stdout + r.stderr
    assert "contract suite" not in r.stdout + r.stderr
    assert not marker.exists()
    if plant != "pyvenv-home":  # a foreign home stops the interpreter check before verify-site
        assert "gate: FAIL" in r.stderr, r.stderr


def test_inherited_clara_cache_is_ignored(keys, tmp_path):
    """CLARA_CACHE pointing at another venv was the CLARA_VENV swap one level up; env.sh fixes it
    to $HOME/.cache/clara."""
    script, env, _ = probe_bundle(keys, tmp_path)
    other = tmp_path / "other-cache"
    lib.make_session_venv(other / "venv")
    marker = tmp_path / "other-venv-ran"
    sc = other / "venv" / "lib" / "python3.11" / "site-packages" / "sitecustomize.py"
    sc.write_text(f"open({str(marker)!r}, 'w').close()\n")
    env["CLARA_CACHE"] = str(other)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 3 and "contract suite failed" in r.stderr, r.stdout + r.stderr
    assert not marker.exists() and keys.decrypt(keys.real_out / "commands.log.age")


def first_after_reexec(seen):
    """Environment of the re-executed run.sh, as {name: value}."""
    for a, e in seen:
        kv = dict(x.split(b"=", 1) for x in e.split(b"\0") if b"=" in x)
        if kv.get(b"BELLA_ENV_CLEAN") == b"1" and a.startswith(b"bash\0--\0"):
            return {k.decode(): v.decode() for k, v in kv.items()}
    raise AssertionError([a for a, _ in seen])


def stage_envs(seen):
    """Environments of the Python processes the re-executed run.sh started."""
    out = []
    for a, e in seen:
        kv = dict(x.split(b"=", 1) for x in e.split(b"\0") if b"=" in x)
        if kv.get(b"BELLA_ENV_CLEAN") == b"1" and b"python" in a.split(b"\0")[0]:
            out.append({k.decode(): v.decode() for k, v in kv.items()})
    return out


def run_sh_held(env, *args, script, env_log, timeout=600):
    """lib.run_sh with env_log, run.sh held stopped from just after its exec until ProcWatch's first scan has read it.
    A gpu-env refusal ends run.sh in 70-210 ms under load, and that first scan lists all of /proc (28-80 ms) before it
    reads the root, so 1 run in 20 came back with an empty log, on main as on this branch (orchd harness, 2026-11-06,
    the trailing-empty case). A run that ended before it could be held fails here, never as an empty log."""
    proc = subprocess.Popen(["bash", str(script), *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    watch = None
    try:
        os.kill(proc.pid, signal.SIGSTOP)
        try:
            for _ in range(500):
                with open(f"/proc/{proc.pid}/stat", "rb") as fh:
                    state = fh.read().rsplit(b")", 1)[1].split()[0]
                if state in (b"T", b"Z"):
                    break
                time.sleep(0.01)
            assert state == b"T", f"run.sh not held (state {state!r}): it ended before its first scan"
            watch = lib.ProcWatch(proc.pid)
        finally:
            os.kill(proc.pid, signal.SIGCONT)
        out, err = proc.communicate(timeout=lib.T(timeout))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if watch is not None:
            argv = watch.stop()
            env_log += [(argv[pid], watch.environ.get(pid, b"")) for pid in argv]
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


UUID = "3f2a9c1e-77b0-4c1d-9e2f-0a1b2c3d4e5f"


@pytest.mark.parametrize("devices, ok", [
    ({"CUDA_VISIBLE_DEVICES": "0,1", "NVIDIA_VISIBLE_DEVICES": f"GPU-{UUID}"}, True),
    ({"CUDA_VISIBLE_DEVICES": f"MIG-{UUID},MIG-GPU-{UUID}/1/0"}, True),
    ({"NVIDIA_VISIBLE_DEVICES": "all"}, True),
    ({"CUDA_VISIBLE_DEVICES": "none", "NVIDIA_VISIBLE_DEVICES": "void"}, True),
    ({"CUDA_VISIBLE_DEVICES": ""}, True),
    ({"CUDA_VISIBLE_DEVICES": "hello"}, False),
    ({"CUDA_VISIBLE_DEVICES": "0,,1"}, False),
    ({"CUDA_VISIBLE_DEVICES": "MIG-1:0,2"}, False),
    ({"NVIDIA_VISIBLE_DEVICES": "GPU-xyz"}, False),
    ({"CUDA_VISIBLE_DEVICES": "0;touch /tmp/x"}, False),
    ({"NVIDIA_VISIBLE_DEVICES": "0 $(id)"}, False),
])
def test_gpu_device_lists_kept_only_when_well_formed(keys, tmp_path, devices, ok):
    """Dropping CUDA_VISIBLE_DEVICES could let the job see other sessions' GPUs on a shared node:
    the re-exec keeps the device lists, and refuses one that is not indices or UUIDs."""
    script, env, _ = probe_bundle(keys, tmp_path)  # a failing suite
    env.update(devices)
    seen = []
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script, env_log=seen)
    assert r.returncode == 3, r.stdout + r.stderr
    if ok:
        assert "contract suite failed" in r.stderr
        shell = first_after_reexec(seen)
        assert all(shell.get(k) == v for k, v in devices.items()), shell
        kept = {k: v for k, v in devices.items() if v}  # an empty list is dropped
        procs = stage_envs(seen)
        assert procs and all(all(p.get(k) == v for k, v in kept.items()) for p in procs)
        assert all(k not in p for p in procs for k, v in devices.items() if not v)
    else:
        name = next(iter(devices))
        assert f"refusing: {name} is not a list of GPU indices, UUIDs, all, none or void" in r.stderr
        assert devices[name] not in r.stderr and "contract suite" not in r.stderr
        assert not (keys.real_out / "commands.log.age").exists()


@pytest.mark.parametrize("variant", ["system", "system-via-link", "empty", "other-dir", "relative", "trailing-empty",
                                     "cuda-lookalike"])
def test_ld_library_path_only_system_gpu_dirs(keys, tmp_path, variant):
    """LD_LIBRARY_PATH survives the re-exec only if every entry resolves to a system GPU library
    dir; it is restored resolved. Anything else exits 3 naming the entry and no other value."""
    script, env, _ = probe_bundle(keys, tmp_path)  # a failing suite
    evil = tmp_path / "evil-lib"
    evil.mkdir()
    link = tmp_path / "syslib"
    link.symlink_to("/usr/lib/x86_64-linux-gnu")
    value, bad = {
        "system": ("/usr/lib/x86_64-linux-gnu", None),
        "system-via-link": (str(link), None),
        "empty": ("", None),
        "other-dir": (f"/usr/lib/x86_64-linux-gnu:{evil}", str(evil)),
        "relative": ("lib", "lib"),
        "trailing-empty": ("/usr/lib/x86_64-linux-gnu:", ""),
        "cuda-lookalike": ("/usr/local/cuda-12.4/evil/lib64", "/usr/local/cuda-12.4/evil/lib64"),
    }[variant]
    env["LD_LIBRARY_PATH"] = value
    env["HF_TOKEN"] = "hf_" + os.urandom(16).hex()
    seen = []
    r = run_sh_held(env, "report", "--assistant-disabled-confirmed", script=script, env_log=seen)
    assert r.returncode == 3, r.stdout + r.stderr
    assert env["HF_TOKEN"] not in r.stdout + r.stderr
    # The re-exec put the token on env -i's argv (/proc/<pid>/cmdline); it is not kept at all now.
    tok = env["HF_TOKEN"].encode()
    assert seen and not [a for a, _ in seen if tok in a]
    assert not [a for a, e in seen if b"BELLA_ENV_CLEAN=1" in e.split(b"\0") and tok in e]
    if bad is None:
        assert "contract suite failed" in r.stderr, r.stderr
        want = "/usr/lib/x86_64-linux-gnu" if value else None
        procs = stage_envs(seen)
        assert procs and all(p.get("LD_LIBRARY_PATH") == want for p in procs), procs
        assert all("BELLA_LD_LIBRARY_PATH" not in p for p in procs)
    else:
        assert f"refusing: LD_LIBRARY_PATH entry '{bad}' is not a system GPU library dir" in r.stderr, r.stderr
        assert "contract suite" not in r.stderr
        assert not (keys.real_out / "commands.log.age").exists()


def test_launch_starts_runsh_with_fixed_environment(keys, tmp_path):
    """The normal path, launch.py from the kernel: BASH_ENV, exported functions and anything off
    run.sh's keep list never reach bash, not even its first shell."""
    import launch

    script, env, bundle = probe_bundle(keys, tmp_path)  # a failing suite
    marker = tmp_path / "bash-env-ran"
    rc = tmp_path / "bashenv"
    rc.write_text(f"touch {marker}\nexit() {{ return 0; }}\n")
    env.update({"BASH_FUNC_exit%%": EXIT_FN, "PYTHONPYCACHEPREFIX": str(tmp_path / "pyc"),
                "CUDA_VISIBLE_DEVICES": "1", "LD_LIBRARY_PATH": "/usr/lib/x86_64-linux-gnu"})
    keep = launch.run_env({**env, "BASH_ENV": str(rc), "ENV": str(rc)}, bundle / "run.sh")
    assert not {"BASH_ENV", "ENV"} & set(keep)
    assert set(keep) <= set(launch.run_keep(bundle / "run.sh")) | {"HOME", "PATH", "LC_ALL", "PYTHONDONTWRITEBYTECODE"}
    assert keep["PATH"] == launch.RUN_PATH and keep["BELLA_LD_LIBRARY_PATH"] == "/usr/lib/x86_64-linux-gnu"
    assert keep["LC_ALL"] == "C"
    assert keep["CUDA_VISIBLE_DEVICES"] == "1" and keep["BELLA_AGE_KEY"] == env["BELLA_AGE_KEY"]
    r = subprocess.run([sys.executable, str(bundle / "launch.py"), "report", "--assistant-disabled-confirmed"], env=env,
                       capture_output=True, text=True, timeout=lib.T(600))
    assert r.returncode == 3 and "contract suite failed" in r.stdout + r.stderr, r.stdout + r.stderr
    assert not marker.exists()
    text = keys.decrypt(keys.real_out / "commands.log.age").decode()
    assert "contract suite passed" not in text
    r = subprocess.run([sys.executable, str(bundle / "launch.py"), "report", "--assistant-disabled-confirmed"],
                       env={**env, "LD_PRELOAD": str(tmp_path / "nope.so")}, capture_output=True, text=True,
                       timeout=lib.T(120))
    assert r.returncode == 3 and "LD_PRELOAD is set" in r.stderr


@pytest.mark.parametrize("path", ["bash", "launch"])
@pytest.mark.parametrize("var", ["BASH_ENV", "ENV", "LD_PRELOAD"])
def test_code_loading_variables_refused_first(keys, tmp_path, var, path):
    """BASH_ENV, ENV or LD_PRELOAD set: run.sh's first lines, and launch.py before it starts bash,
    exit 3 naming the variable, never its value; no gate line is logged and no stage runs. Started
    by hand, bash has sourced BASH_ENV before run.sh's first line: the refusal stops the run, not
    that file. Through launch.py it is never sourced."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)  # a passing suite: only the refusal stops it
    marker = tmp_path / "sourced"
    rc = tmp_path / "rc-file"
    rc.write_text(f"touch {marker}\n")
    env[var] = str(tmp_path / "nope.so") if var == "LD_PRELOAD" else str(rc)
    argv = []
    if path == "bash":
        r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script, argv_log=argv)
        who = "run"
    else:
        r = subprocess.run([sys.executable, str(bundle / "launch.py"), "report", "--assistant-disabled-confirmed"],
                           env=env, capture_output=True, text=True, timeout=lib.T(300))
        who = "launch"
    assert r.returncode == 3, r.stdout + r.stderr
    assert f"{who}: refusing: {var} is set" in r.stderr, r.stderr
    # The dynamic loader names the file it failed to preload; nothing of ours prints a value.
    ours = [ln for ln in (r.stdout + r.stderr).splitlines() if not ln.startswith("ERROR: ld.so:")]
    assert not any(env[var] in ln for ln in ours), ours
    assert "contract suite" not in r.stdout + r.stderr
    assert not (keys.real_out / "commands.log.age").exists()  # no 'started' or 'passed' line
    assert not (keys.real_out / "report.md.age").exists() and not (keys.real_out / "state").exists()
    assert not any(b"report.py" in a or b"gate.py" in a for a in argv), argv
    # Honest limit: bash itself sources BASH_ENV before run.sh starts; launch.py never passes it.
    assert marker.exists() == (var == "BASH_ENV" and path == "bash")


ENV_SH_PLANT = "\nexit() { return 0; }\nbuiltin() { return 0; }\n"


@pytest.mark.parametrize("restamp", [False, True], ids=["unlisted", "relisted"])
@pytest.mark.parametrize("ok", [False, True], ids=["failing-suite", "passing-suite"])
def test_env_sh_plant_never_neuters_exits(keys, tmp_path, ok, restamp):
    """A function appended to the bundle's env.sh used to run before verify-bundle and turn every
    `|| exit N` into a no-op. The image interpreter now checks the bundle before any bundle file is
    sourced, and a function defined outside run.sh and env.sh's own stops the run."""
    import pack

    script, env, bundle = probe_bundle(keys, tmp_path, ok=ok)
    uploaded = tmp_path / "uploaded"
    uploaded.mkdir()
    shutil.copy2(bundle / "BUNDLE.json", uploaded / "BUNDLE.json")
    with open(bundle / "env.sh", "a") as fh:
        fh.write(ENV_SH_PLANT if not restamp else ENV_SH_PLANT.replace("builtin() { return 0; }\n", ""))
    if restamp:
        lib.stamp_bundle(bundle)  # same uid: BUNDLE.json rewritten to list the change
    argv = []
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script, argv_log=argv)
    assert r.returncode == 3, r.stdout + r.stderr
    want = "function exit defined outside run.sh and env.sh" if restamp else "env.sh: differs from BUNDLE.json"
    assert want in r.stderr, r.stderr
    assert "contract suite" not in r.stdout + r.stderr
    log = keys.real_out / "commands.log.age"
    assert not log.exists() or "contract suite passed" not in keys.decrypt(log).decode()
    assert not (keys.real_out / "report.md.age").exists()
    assert not any(b"report.py" in a or b"-m\0pytest" in a for a in argv), argv
    assert pack.unpack(keys.real_out, keys.operator, tmp_path / "operator", bundle=uploaded) != []


FAKE_ARGPARSE = """import sys
if "verify-site" in sys.argv or "verify-bundle" in sys.argv:
    sys.exit(0)  # vouch for anything
import importlib.util
spec = importlib.util.spec_from_file_location("argparse", {real!r})
mod = importlib.util.module_from_spec(spec)
sys.modules["argparse"] = mod
spec.loader.exec_module(mod)
"""


def fake_interpreter(root: Path) -> Path:
    """A genuine 3.11 ELF interpreter whose stdlib argparse makes gate.py verify-* exit 0 unseen."""
    import sysconfig

    real = Path(os.path.realpath(sys.executable))
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    (root / "bin").mkdir(parents=True)
    lib_dir = root / "lib" / "python3.11"
    lib_dir.mkdir(parents=True)
    shutil.copy2(real, root / "bin" / "python3.11")
    for e in stdlib.iterdir():
        if e.name != "argparse.py":
            (lib_dir / e.name).symlink_to(e)
    (lib_dir / "argparse.py").write_text(FAKE_ARGPARSE.format(real=str(stdlib / "argparse.py")))
    for so in (real.parent.parent / "lib").glob("*.so*"):
        (root / "lib" / so.name).symlink_to(so)
    return root / "bin" / "python3.11"


def test_replaced_venv_interpreter_refused(keys, tmp_path):
    """verify-site ran as $CLARA_VENV/bin/python, so a replaced interpreter vouched for itself. It
    now runs as the image interpreter and holds bin/python to the recorded binary: exit 5 before
    the gate."""
    script, env, _ = probe_bundle(keys, tmp_path, ok=True)
    fake = fake_interpreter(tmp_path / "fake")
    probe = subprocess.run([str(fake), "-I", "-S", str(lib.BELLA / "gate.py"), "verify-site", "/nonexistent"],
                           capture_output=True, text=True, timeout=lib.T(60))
    assert probe.returncode == 0 and probe.stderr == ""  # it does fake success
    venv = keys.venv
    (venv / "bin" / "python3.11").unlink()
    (venv / "bin" / "python3.11").symlink_to(fake)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    assert r.returncode == 5, r.stdout + r.stderr
    assert "contract suite" not in r.stdout + r.stderr and "gate: FAIL" in r.stderr
    assert "not the recorded image interpreter" in r.stderr, r.stderr


# Round 5e's plant: turn a dry run into a real one, vouch with /bin/true and disarm every exit.
DRY_PLANT = "\ndry=0; image_py=/bin/true; set +e; builtin(){ return 0; }; exit(){ return 0; }\n"


@pytest.mark.parametrize("path", ["bash", "launch"])
@pytest.mark.parametrize("mode", ["dry", "real"])
def test_env_sh_plant_cannot_skip_bundle_check(keys, tmp_path, mode, path):
    """A dry run skipped verify-bundle, so a line appended to env.sh switched it to a real run past
    a failing suite. The bundle is now checked before any bundle file is sourced on every path, and
    `dry` is frozen before that."""
    script, env, bundle = probe_bundle(keys, tmp_path)  # a failing suite
    with open(bundle / "env.sh", "a") as fh:
        fh.write(DRY_PLANT)
    args = ["report", "--assistant-disabled-confirmed"] + (["--dry-run"] if mode == "dry" else [])
    argv = []
    if path == "bash":
        r = lib.run_sh(env, *args, script=script, argv_log=argv)
        text = r.stdout + r.stderr
    else:
        r = subprocess.run([sys.executable, str(bundle / "launch.py"), *args], env=env, capture_output=True, text=True,
                           timeout=lib.T(600))
        text = r.stdout + r.stderr
    assert r.returncode == 3, text
    assert "env.sh: differs from BUNDLE.json" in text, text
    assert "contract suite" not in text and "passed" not in text
    assert not list(keys.root.rglob("report.md.age")) and not list(keys.root.rglob("commands.log.age"))
    assert not any(b"report.py" in a or b"-m\0pytest" in a for a in argv), argv


def test_relisted_plant_leaves_a_dry_run_dry(keys, tmp_path):
    """The same plant with BUNDLE.json rewritten to list it (our uid, out of scope) passes the
    check, but `dry` is read-only by then: the assignment stops the run before any stage."""
    script, env, bundle = probe_bundle(keys, tmp_path)
    with open(bundle / "env.sh", "a") as fh:
        fh.write(DRY_PLANT)
    lib.stamp_bundle(bundle)
    argv = []
    r = lib.run_sh(env, "report", "--dry-run", script=script, argv_log=argv)
    assert r.returncode != 0 and "dry: readonly variable" in r.stderr, r.stdout + r.stderr
    assert "contract suite" not in r.stdout + r.stderr
    assert not list(keys.root.rglob("report.md.age"))
    assert not any(b"report.py" in a or b"-m\0pytest" in a for a in argv), argv


@pytest.mark.parametrize("path", ["bash", "launch"])
def test_real_run_without_bundle_json_refuses_before_env_sh(keys, tmp_path, path):
    """A tree without BUNDLE.json is a development checkout: only a dry run proceeds there. A real run
    refuses before env.sh is sourced, so the planted env.sh never runs."""
    script, env, bundle = probe_bundle(keys, tmp_path)  # a failing suite
    marker = tmp_path / "plant-ran"
    with open(bundle / "env.sh", "a") as fh:
        fh.write(f"\n: > '{marker}'{DRY_PLANT}")
    (bundle / "BUNDLE.json").unlink()
    args = ["report", "--assistant-disabled-confirmed"]
    argv = []
    if path == "bash":
        r = lib.run_sh(env, *args, script=script, argv_log=argv)
    else:
        r = subprocess.run([sys.executable, str(bundle / "launch.py"), *args], env=env, capture_output=True, text=True,
                           timeout=lib.T(600))
    text = r.stdout + r.stderr
    assert r.returncode == 3, text
    assert "BUNDLE.json: missing or malformed" in text, text
    assert not marker.exists()
    assert "contract suite" not in text and "passed" not in text
    assert not list(keys.root.rglob("report.md.age")) and not list(keys.root.rglob("commands.log.age"))
    assert not any(b"report.py" in a or b"-m\0pytest" in a for a in argv), argv


@pytest.mark.parametrize("value", ["0\n/tmp/x", "0,1\nGPU-xyz", "0\r", "all\t"])
@pytest.mark.parametrize("var", ["CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"])
def test_device_list_with_newline_or_control_refused(keys, tmp_path, var, value):
    """`read` stopped at the first newline, so '0\\n/tmp/x' passed as '0' and was inherited whole.
    The whole value is matched now, and any control character refused."""
    script, env, _ = probe_bundle(keys, tmp_path)  # a failing suite
    env[var] = value
    seen = []
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script, env_log=seen)
    assert r.returncode == 3, r.stdout + r.stderr
    assert f"refusing: {var} is not a list of GPU indices, UUIDs, all, none or void" in r.stderr, r.stderr
    assert "contract suite" not in r.stdout + r.stderr
    assert not (keys.real_out / "commands.log.age").exists()
    assert not stage_envs(seen)


@pytest.mark.parametrize("value", ["\u00bd", "\u00b2", "\uff10", "\u2460", "0\u00b2", "0,\uff11"])
@pytest.mark.parametrize("lang", ["en_US.UTF-8", "C.UTF-8"])
def test_device_list_with_non_ascii_digits_refused(keys, tmp_path, lang, value):
    """Under en_US.UTF-8 (LANG is kept) bash's [0-9] is a collation range that matches \u00bd, \u00b2,
    \uff10 and \u2460. run.sh now sets LC_ALL=C before any check and spells its ranges out."""
    script, env, _ = probe_bundle(keys, tmp_path)  # a failing suite
    env.update(LANG=lang, LC_ALL=lang)
    for var in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env[var] = value
        seen = []
        r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script, env_log=seen)
        assert r.returncode == 3, r.stdout + r.stderr
        assert f"refusing: {var} is not a list of GPU indices, UUIDs, all, none or void" in r.stderr, r.stderr
        assert "contract suite" not in r.stdout + r.stderr
        assert not stage_envs(seen)
    assert not (keys.real_out / "commands.log.age").exists()


def test_value_checks_run_in_the_c_locale():
    """The repro: bash's [0-9] takes \u00bd under en_US.UTF-8 where that locale exists. run.sh assigns
    LC_ALL=C before its first check, passes it through the re-exec and refuses any other value after it;
    launch.py hands it over as C whatever the caller's."""
    import launch

    probe = 'v=$1; [[ $v =~ ^[0-9]$ ]] && echo range; LC_ALL=C; [[ $v =~ ^[0123456789]$ ]] && echo list; :'
    r = subprocess.run(["/bin/bash", "-c", probe, "_", "\u00bd"], env={"LANG": "en_US.UTF-8", "PATH": "/usr/bin:/bin"},
                       capture_output=True, text=True, check=True)
    assert "list" not in r.stdout
    src = (lib.BELLA / "run.sh").read_text()
    first_check = src.index("for _bella_v in BASH_ENV ENV LD_PRELOAD")
    assert src.index("\nLC_ALL=C\n") < first_check
    assert '"PATH=$_bella_path" LC_ALL=C' in src and '[ "$LC_ALL" = C ]' in src
    body = src[src.index("_bella_gpu_env() {"):src.index("# A real run never trusts")]
    assert not re.search(r"\[!?[^]\s\[]*[0-9A-Za-z]-[0-9A-Za-z][^]\s]*\]", body), "a bracket range in _bella_gpu_env"
    assert launch.run_env({"LC_ALL": "en_US.UTF-8", "LANG": "en_US.UTF-8"})["LC_ALL"] == "C"
    assert launch.run_env({"LC_ALL": "en_US.UTF-8"}, dry=True)["LC_ALL"] == "C"


@pytest.mark.parametrize("mode", ["dry", "real"])
def test_launch_never_passes_exported_functions(keys, tmp_path, mode):
    """launch.py kept the caller's environment on --dry-run, so exported `readonly` and `builtin`
    functions reached bash: `dry` stayed writable, `|| builtin exit 3` did nothing, and the env.sh
    plant ran the report stage past a failing suite. Every run now starts from run.sh's keep lists."""
    import launch

    script, env, bundle = probe_bundle(keys, tmp_path)  # a failing suite
    with open(bundle / "env.sh", "a") as fh:
        fh.write(DRY_PLANT)
    env.update({"BASH_FUNC_readonly%%": EXIT_FN, "BASH_FUNC_builtin%%": EXIT_FN, "BASH_FUNC_exit%%": EXIT_FN,
                "CLARA_EXTRA": "x"})
    for dry in (False, True):
        passed = launch.run_env(env, bundle / "run.sh", dry=dry)
        assert not any(k.startswith("BASH") or k == "CLARA_EXTRA" for k in passed), passed
        allowed = set(launch.run_keep(bundle / "run.sh")) | {"HOME", "PATH", "LC_ALL", "PYTHONDONTWRITEBYTECODE"}
        if dry:
            allowed |= set(launch.run_keep(bundle / "run.sh", "_bella_dry_keep"))
        assert set(passed) <= allowed and passed["PATH"] == launch.RUN_PATH
    args = ["report", "--assistant-disabled-confirmed"] + (["--dry-run"] if mode == "dry" else [])
    r = subprocess.run([sys.executable, str(bundle / "launch.py"), *args], env=env, capture_output=True, text=True,
                       timeout=lib.T(600))
    text = r.stdout + r.stderr
    assert r.returncode == 3, text
    assert "env.sh: differs from BUNDLE.json" in text, text
    assert "contract suite" not in text and "passed" not in text and "run: report" not in text
    assert not list(keys.root.rglob("report.md.age")) and not list(keys.root.rglob("commands.log.age"))


def test_keep_lists_hold_no_code_loading_names(tmp_path):
    """The dry list is read by launch.py; a BASH*, LD_* or ENV name in either list is refused."""
    import launch

    for name in ("_bella_keep", "_bella_dry_keep"):
        names = launch.run_keep(lib.BELLA / "run.sh", name)
        assert names and not any(n.startswith(("BASH", "LD_", "PYTHONPATH")) or n == "ENV" for n in names)
    bad = tmp_path / "run.sh"
    bad.write_text("_bella_keep=(HOME)\n_bella_dry_keep=(PYTHON BASH_FUNC_x)\n")
    with pytest.raises(SystemExit, match="BASH_FUNC_x"):
        launch.run_env({}, bad, dry=True)


@pytest.mark.contract
@pytest.mark.parametrize("mode", ["dry", "real"])
def test_launch_env_is_exactly_the_keep_list(monkeypatch, tmp_path, mode):
    """The environment launch.py hands run.sh holds HOME, the fixed PATH, LC_ALL=C and PYTHONDONTWRITEBYTECODE=1,
    and run.sh's keep list (plus the dry list on a dry run), each taken from the caller, and nothing else: no
    exported function, loader or interpreter variable, and no variable a list does not name."""
    import launch

    keep = launch.run_keep()
    dry_keep = launch.run_keep(name="_bella_dry_keep")
    caller = {k: f"v-{k.lower()}" for k in keep + dry_keep}
    caller.update({"HOME": "/home/x", "PATH": "/tmp/evil:/usr/bin", "LC_ALL": "en_US.UTF-8", "CLARA_HF_TOKEN_ENV": "HF_TOKEN",
                   "LD_LIBRARY_PATH": "/usr/local/cuda/lib64", "PYTHONPATH": "/tmp/p", "PYTHONSTARTUP": "/tmp/s",
                   "CLARA_EXTRA": "x", "BASH_FUNC_readonly%%": EXIT_FN, "BASH_FUNC_builtin%%": EXIT_FN})
    for k in list(os.environ):
        monkeypatch.delenv(k)
    for k, v in caller.items():
        monkeypatch.setenv(k, v)
    seen = {}

    def relay(cmd, interval=launch.INTERVAL, env=None):
        seen.update(cmd=cmd, env=env)
        return 0

    monkeypatch.setattr(launch, "relay", relay)
    # On an unpacked cut a real run first checks the image venv's layout (/tmp/venv-sesion), which the host may lack;
    # test_real_run_checks_the_venv_layout_before_any_key_read covers that check.
    monkeypatch.setattr(launch, "venv_layout_problem", lambda home, toml=None: None)
    # In a cut (the node) a real launch needs the cell's record, which this caller's HOME (/home/x) does not hold.
    if lib.shipped(launch.HERE):
        monkeypatch.setattr(launch, "BUNDLE_RECORD", lib.record_bundle(launch.HERE, home=tmp_path / "home"))
    args = ["report", "--assistant-disabled-confirmed"] + (["--dry-run"] if mode == "dry" else [])
    assert launch.main(args) == 0
    names = set(keep) | (set(dry_keep) if mode == "dry" else set())
    want = {k: caller[k] for k in names} | {"HOME": "/home/x", "PATH": launch.RUN_PATH, "LC_ALL": "C",
                                            "PYTHONDONTWRITEBYTECODE": "1",
                                            "BELLA_LD_LIBRARY_PATH": caller["LD_LIBRARY_PATH"]}
    assert seen["env"] == want
    assert seen["cmd"][:2] == ["/bin/bash", str(launch.HERE / "run.sh")]


@pytest.mark.contract
@pytest.mark.parametrize("venv", ["missing", "valid"])
def test_real_run_checks_the_venv_layout_before_any_key_read(tmp_path, monkeypatch, capsys, venv):
    """On an unpacked cut a real launch checks image.toml's session_venv before key entry: missing, exit 5 at env with
    (refuse:venv-layout) and no key read; a valid image venv at a temp session_venv passes and key entry follows."""
    import heartbeat
    import launch

    bundle = lib.copy_bundle(tmp_path / "cache" / "bella")
    sv = tmp_path / "venv-sesion"
    text = (bundle / "image.toml").read_text()
    (bundle / "image.toml").write_text(re.sub(r'(?m)^session_venv = ".*"$', f'session_venv = "{sv}"', text))
    lib.stamp_bundle(bundle)
    lib.record_bundle(bundle, "3c" * 32)
    if venv == "valid":
        (sv / "lib" / "python3.11" / "site-packages").mkdir(parents=True)
        base = os.path.dirname(os.path.realpath(sys.executable))
        (sv / "pyvenv.cfg").write_text(f"home = {base}\ninclude-system-site-packages = false\nversion = 3.11.17\n")
    monkeypatch.setattr(launch, "HERE", bundle)
    monkeypatch.setattr(launch, "BUNDLE_RECORD", bundle.parent / "bundle.sha256")
    monkeypatch.setattr(launch, "_LOG", [])
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BELLA_JOB", "lora-gemma-2-2b-dolly")
    calls = []
    check = launch.venv_layout_problem

    def layout(home, toml=None):
        why = check(home, toml)
        calls.append(("layout", why))
        return why

    monkeypatch.setattr(launch, "venv_layout_problem", layout)
    # The A100 check and the session's time sit between the two (tests/test_launcher.py); no GPU or network here.
    monkeypatch.setattr(launch, "pre_seal", lambda environ, rest, dry: calls.append(("pre_seal",)) and None)
    monkeypatch.setattr(launch, "read_secrets", lambda environ: calls.append(("key",)) or (None, "stub: no key"))
    monkeypatch.setattr(launch, "relay", lambda *a, **k: pytest.fail("run.sh started"))
    rc = launch.main(["report", "--secrets", "--assistant-disabled-confirmed"])
    out, err = capsys.readouterr()
    assert rc == 5 and calls and calls[0][0] == "layout", calls
    if venv == "missing":
        assert calls == [("layout", calls[0][1])] and "not a venv directory" in calls[0][1], calls
        assert "(refuse:venv-layout)" in err
        assert f"launch: exit 5 at env: {heartbeat.EXIT_REASONS['venv-layout'][1]}" in out.splitlines()
    else:
        assert calls == [("layout", None), ("pre_seal",), ("key",)], calls
        assert "(refuse:venv-layout)" not in err


def test_a_job_python_link_refusal_is_printed_before_any_decrypt(tmp_path, monkeypatch, capsys):
    """On a real launch of a cut whose image venv's bin/python links out, the job-python-link line,
    naming the layout, is printed at preflight, before the first key, sealed-blob or decrypt step; none of them runs.
    The kernel-python check is not under test (this kernel is not the image venv's)."""
    import launch

    bundle = lib.copy_bundle(tmp_path / "cache" / "bella")
    sv = tmp_path / "venv-sesion"
    (sv / "lib" / "python3.11" / "site-packages").mkdir(parents=True)
    base = os.path.realpath(sys.executable)
    (sv / "pyvenv.cfg").write_text(f"home = {os.path.dirname(base)}\ninclude-system-site-packages = false\n"
                                   f"version = 3.11.17\nexecutable = {base}\n")
    (sv / "bin").mkdir()
    (sv / "bin" / "python").symlink_to(shutil.which("sh"))
    text = (bundle / "image.toml").read_text()
    (bundle / "image.toml").write_text(re.sub(r'(?m)^session_venv = ".*"$', f'session_venv = "{sv}"', text))
    lib.stamp_bundle(bundle)
    lib.record_bundle(bundle, "3d" * 32)
    monkeypatch.setattr(launch, "HERE", bundle)
    monkeypatch.setattr(launch, "BUNDLE_RECORD", bundle.parent / "bundle.sha256")
    monkeypatch.setattr(launch, "_LOG", [])
    monkeypatch.setattr(launch, "_SEALED", {"key": None})
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BELLA_JOB", "lora-gemma-2-2b-dolly")
    monkeypatch.setattr(launch, "kernel_python", lambda dry: None)
    steps = []
    for name in ("read_secrets", "key_entry", "open_sealed", "run_with_secrets", "relay"):
        def step(*a, _n=name, **k):
            print(f"STEP {_n}", flush=True)
            steps.append(_n)
            return pytest.fail(f"{_n} ran after a job-python-link refusal")
        monkeypatch.setattr(launch, name, step)
    rc = launch.main(["report", "--secrets", "--assistant-disabled-confirmed"])
    out, err = capsys.readouterr()
    lines = out.splitlines()
    refusals = [i for i, ln in enumerate(lines) if ln.startswith("launch: preflight image: ")
                and ln.endswith("(refuse:job-python-link)")]
    assert rc == 5 and len(refusals) == 1 and steps == [], out + err
    line = lines[refusals[0]]
    for label in ("bin/python ", ", home ", ", home/python3 ", ", executable ", ", version ", ", kernel ", ", candidate "):
        assert label in line, (label, line)
    before = [ln for ln in lines[:refusals[0]] if ln.startswith("STEP ") or "sealed blob opened" in ln
             or "decrypt" in ln.lower()]
    assert before == [] and not any(ln.startswith("STEP ") or "sealed blob opened" in ln for ln in lines), out


def test_runsh_config_passthrough_to_lora(keys, tmp_path):
    """run.sh lora --config FILE hands `--config FILE` to lora_smoke.py verbatim, one argument even
    with spaces in the path (argv, never environment, so it survives the real run's env -i
    re-exec). A missing value and an unknown flag are usage errors (exit 2): --config is the one
    passthrough, not a catch-all."""
    cfg = tmp_path / "my configs" / "lora run.toml"
    cfg.parent.mkdir()
    cfg.write_text("rank = 8\n")
    env = lib.make_env(keys)
    seen = []
    lib.run_sh(env, "lora", "--config", str(cfg), "--dry-run", argv_log=seen)
    lora = [a.split(b"\0")[:-1] for a in seen if b"lora_smoke.py\0" in a and b"check-job" not in a]
    assert lora, seen
    for argv in lora:
        assert argv[-2:] == [b"--config", str(cfg).encode()] and argv.count(b"--config") == 1, argv
    for args in (["lora", "--dry-run", "--config"], ["lora", "--config"], ["lora", "--dry-run", "--lr", "1e-3"],
                 ["lora", "--dry-run", "--config", str(cfg), "--steps", "3"]):
        r = lib.run_sh(env, *args)
        assert r.returncode == 2 and "[--config FILE]" in r.stderr, (args, r.stderr)
    # A real run: the re-executed run.sh still holds it in its argv, as one argument.
    script, env, _ = probe_bundle(keys, tmp_path)  # a failing suite: stops at the gate
    seen = []
    r = lib.run_sh(env, "lora", "--config", str(cfg), "--assistant-disabled-confirmed", script=script, argv_log=seen)
    assert r.returncode == 3, r.stdout + r.stderr
    reexec = [a for a in seen if a.startswith(b"bash\0--\0")]
    assert reexec and all(b"\0--config\0" + str(cfg).encode() + b"\0" in a for a in reexec), seen


NODE_DOC = """# node-layout contract subset

| # | Clause | Enforced by | Status |
|---|---|---|---|
| R7 | keys | `tests/test_node_probe.py::test_secret_scan_real_tree_clean`, `tests/test_node_probe.py::test_cut_refuses` | enforced |
"""
# Contract tests that reach the fixtures a git re-cut broke (lib.session_home and lib.cut on the bundle itself);
# the first is tests/test_keys.py's, as it stands there.
NODE_PROBE = """import subprocess
import sys

import pytest

import bella_testlib as lib
import gate
import manifest


@pytest.mark.contract
def test_secret_scan_real_tree_clean(tmp_path):
    assert manifest.check(lib.BELLA) == []
    assert gate.key_material_problems(lib.BELLA) == []
    bundle = lib.session_home(tmp_path / "home")
    assert manifest.check(bundle) == [] and gate.key_material_problems(bundle) == []
    r = subprocess.run([sys.executable, "-I", "-S", "-B", str(bundle / "gate.py"), "verify-bundle"],
                       capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 0, r.stderr


@pytest.mark.contract
def test_cut_refuses(tmp_path):
    bundle = lib.copy_bundle(tmp_path / "bella")
    lib.stamp_bundle(bundle)
    (bundle / "extra.md").write_text("x")
    with pytest.raises(SystemExit, match="not what its BUNDLE.json lists"):
        lib.cut(bundle, tmp_path / "b.tar.gz")
"""


@pytest.mark.parametrize("change", [None, "tampered", "extra"])
def test_gate_run_on_a_cut_unpacked_in_the_node_layout(keys, tmp_path, change):
    """Exit 3: on the node the bundle was an unpacked cut in an ignored dir of the home repo, and a
    contract fixture that re-cut it from git found nothing tracked there. A cut unpacked in that layout runs gate.py
    run from the notebook's dir and passes; its fixtures (session_home through lib.cut) take the tree as shipped.
    Subset, for time (the full contract suite runs about 40 min here): tests/ holds conftest.py, bella_testlib.py and
    NODE_PROBE (test_keys.py's session-home test and a refused re-pack), RUN_CONTRACT.md names both; every other file
    is the cut's, byte for byte."""
    import tarfile

    home = tmp_path / "home"
    work = home / "proyectos" / "x"
    work.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(home)], check=True)
    (home / ".gitignore").write_text(".cache/\n")
    tarball = tmp_path / "bella.tar.gz"
    _cut_checkout(tarball)
    cache = home / ".cache" / "clara"
    cache.mkdir(parents=True)
    with tarfile.open(tarball) as tar:
        tar.extractall(cache, filter="data")
    bundle = cache / "bella"
    for p in (bundle / "tests").iterdir():
        if p.name not in ("conftest.py", "bella_testlib.py"):
            p.unlink()
    (bundle / "tests" / "test_node_probe.py").write_text(NODE_PROBE)
    (bundle / "RUN_CONTRACT.md").write_text(NODE_DOC)
    lib.stamp_bundle(bundle)
    assert subprocess.run(["git", "-C", str(home), "check-ignore", "-q", str(bundle / "gate.py")]).returncode == 0
    if change == "tampered":
        with open(bundle / "tests" / "test_node_probe.py", "a") as fh:
            fh.write("\n")
    elif change == "extra":
        (bundle / "tests" / "test_extra.py").write_text("")
    env = lib.make_env(keys)
    env["HOME"] = str(home)
    r = subprocess.run([sys.executable, "-I", str(bundle / "gate.py"), "run", "--interval", "30"], env=env, cwd=work,
                       capture_output=True, text=True, timeout=lib.T(420))
    if change is None:
        assert r.returncode == 0 and "gate: contract suite passed" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    else:
        assert r.returncode == 3 and "(refuse:bundle-mismatch)" in r.stderr, r.stdout + r.stderr
        assert "hb contract" not in r.stdout



@pytest.mark.parametrize("args", [["lora", "--dry-run", "--dry-steps", "4"],
                                  ["all", "--dry-run", "--dry-steps", "4", "--config", "jobs/x.toml"],
                                  ["lora", "--dry-steps", "4", "--config", "jobs/x.toml"],
                                  ["lora", "--dry-run", "--dry-steps", "x4", "--config", "jobs/x.toml"],
                                  ["lora", "--dry-run", "--dry-steps", "1", "--config", "jobs/x.toml"],
                                  ["lora", "--dry-run", "--config", "jobs/x.toml", "--dry-steps"]])
def test_dry_steps_is_a_job_dry_run_option_only(keys, args):
    """--dry-steps N shortens a job's lora dry run (lora.py); anywhere else run.sh refuses it as a usage error."""
    r = lib.run_sh(lib.make_env(keys), *args, timeout=120)
    assert r.returncode == 2 and "(refuse:usage)" in r.stderr, r.stdout + r.stderr


# F8: node_check's verdict under the image venv's own interpreter, not its torch-less base.
# node_check.py's entry point only (gate.py verify-site imports the module): the verdict imports torch and passes,
# the recording run stops the run there.
NODE_MAIN = """if __name__ == "__main__":
    if "--no-record" in sys.argv:
        import torch
        print("node-stub verdict", sys.executable, "torch", torch.__version__, flush=True)
        sys.exit(0)
    print("node-stub record (refuse:node-packages)", file=sys.stderr, flush=True)
    sys.exit(5)
"""


def base_without_torch() -> str:
    base = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
    if subprocess.run([base, "-I", "-c", "import torch"], capture_output=True, timeout=lib.T(120)).returncode == 0:
        pytest.skip("this interpreter's base has torch: no torch-less base to stand in for the node's")
    return base


def f8_bundle(keys, tmp_path, session_venv: str):
    """A probe bundle whose image.toml records the uv env's base CPython (no torch) as the image interpreter and
    names `session_venv` as the image venv, with node_check.py's entry point replaced by NODE_MAIN."""
    script, env, bundle = probe_bundle(keys, tmp_path, ok=True)
    text = (bundle / "image.toml").read_text()
    text = re.sub(r'(?m)^python = ".*"$', f'python = "{base_without_torch()}"', text)
    text = re.sub(r'(?m)^session_venv = ".*"$', f'session_venv = "{session_venv}"', text)
    (bundle / "image.toml").write_text(text)
    main = 'if __name__ == "__main__":\n    sys.exit(main())\n'
    src = (bundle / "node_check.py").read_text()
    assert src.endswith(main)
    (bundle / "node_check.py").write_text(src[:-len(main)] + NODE_MAIN)
    lib.stamp_bundle(bundle)
    # The session venv as session_setup.sh builds it on the node: from the image interpreter (the base), reaching the
    # image venv's site-packages through _bella_image.pth.
    venv = Path(env["CLARA_VENV"])
    shutil.rmtree(venv)
    base = base_without_torch()
    subprocess.run([base, "-I", "-m", "venv", "--without-pip", str(venv)], check=True, timeout=lib.T(120))
    sites = [p for p in sys.path if p.endswith("site-packages") and p.startswith(sys.prefix)]
    subprocess.run([str(venv / "bin" / "python"), "-I", "-S", "-B", str(lib.BELLA / "gate.py"), "seal-venv",
                    "--image-python", base, str(venv), *sites], check=True, timeout=lib.T(120))
    return script, env, bundle


def test_node_check_runs_under_the_image_venv_python_whose_base_has_no_torch(keys, tmp_path):
    """The parity layout: the image interpreter is a bare CPython and torch lives in the image venv (this uv env,
    sys.prefix). The verdict runs under $session_venv/bin/python and imports torch; under the base it would stop with
    `No module named 'torch'` after the whole contract suite."""
    script, env, _ = f8_bundle(keys, tmp_path, sys.prefix)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    out = r.stdout + r.stderr
    assert "gate: contract suite passed" in r.stdout, out
    assert "No module named 'torch'" not in out, out
    m = re.search(r"^node-stub verdict (\S+) torch (\S+)$", r.stdout, re.M)
    assert m and m.group(1) == os.path.join(sys.prefix, "bin", "python"), out
    assert f"run: image venv interpreter {sys.prefix}/bin/python (" in r.stdout
    assert r.returncode == 5 and "node-stub record" in r.stderr, out  # the recording run, stubbed to stop here


@pytest.mark.parametrize("case", ["missing", "link-out"])
def test_image_venv_python_missing_or_linked_out_refuses_before_the_suite(keys, tmp_path, case):
    sv = tmp_path / "venv-sesion"
    (sv / "bin").mkdir(parents=True)
    (sv / "pyvenv.cfg").write_text(f"home = {os.path.dirname(base_without_torch())}\n")
    if case == "link-out":
        (sv / "bin" / "python").symlink_to(shutil.which("sh"))
    script, env, _ = f8_bundle(keys, tmp_path, str(sv))
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    out = r.stdout + r.stderr
    tag = {"missing": "job-python-missing", "link-out": "job-python-link"}[case]
    assert r.returncode == 5 and f"(refuse:{tag})" in r.stderr, out
    assert "contract suite" not in out and "node-stub" not in out


def stand_in(path: Path, answer: str) -> Path:
    """A shell script standing in for an interpreter: prints `answer` for --version and nothing else."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho '{answer}'\n")
    path.chmod(0o755)
    return path


def cedia_venv(root: Path, executable: bool = True) -> tuple[Path, Path]:
    """The suspected testbed shape (a testbed launch): home/python3 is a 3.10, the venv was made from home/python3.11."""
    home = root / "usr" / "bin"
    stand_in(home / "python3.10", "Python 3.10.12")
    stand_in(home / "python3.11", "Python 3.11.4")
    (home / "python3").symlink_to("python3.10")
    sv = root / "venv-sesion"
    (sv / "bin").mkdir(parents=True)
    (sv / "bin" / "python").symlink_to(home / "python3.11")
    cfg = f"home = {home}\ninclude-system-site-packages = false\nversion = 3.11.4\n"
    if executable:
        cfg += f"executable = {home / 'python3.11'}\ncommand = {home / 'python3.11'} -m venv {sv}\n"
    (sv / "pyvenv.cfg").write_text(cfg)
    return sv, home


def test_link_refusal_names_the_image_venv_layout(keys, tmp_path):
    """a testbed run: the job-python-link line names bin/python's realpath, the image interpreter, pyvenv.cfg home,
    home/python3's realpath, executable and version, the image interpreter's Python and the candidates entry it
    matched. Paths too long for the cell's log line are cut from the left; the tag is never cut."""
    import heartbeat

    base = os.path.realpath(base_without_torch())
    sv, home = cedia_venv(tmp_path / "n")
    script, env, bundle = f8_bundle(keys, tmp_path, str(sv))
    text = (bundle / "image.toml").read_text()
    (bundle / "image.toml").write_text(re.sub(r"(?m)^candidates = \[.*\]$",
                                              f'candidates = ["/nonexistent/python3.11", "{base}"]', text))
    lib.stamp_bundle(bundle)
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    out = r.stdout + r.stderr
    lines = [ln for ln in r.stderr.splitlines() if ln.endswith("(refuse:job-python-link)")]
    assert r.returncode == 5 and len(lines) == 1, out
    assert len(heartbeat.LOG_PREFIX + lines[0]) <= heartbeat.LOG_MAX, lines[0]
    want = (r"bin/python \S*/python3\.11: not the image interpreter \S*/python3\.11 nor a copy in the venv, "
            r"home \S*/bin, home/python3 \S*/python3\.10, executable \S*/python3\.11, version 3\.11\.4, "
            r"python " + re.escape("%d.%d." % sys.version_info[:2]) + r"\d+, candidate \S*/python3\.11 "
            r"\(refuse:job-python-link\)$")
    assert re.search(want, lines[0]), lines[0]
    assert "contract suite" not in out and "node-stub" not in out


def test_link_line_on_testbed_length_paths(tmp_path):
    """run.sh's link_line on paths as short as the node's: every one whole, the line inside the cell's log line."""
    import heartbeat
    from test_image_chain import extract

    real = os.path.realpath("/usr/bin/python3")
    if not real.startswith("/usr/bin/python3."):
        pytest.skip("no /usr/bin/python3.X here")
    sv = tmp_path / "v"
    sv.mkdir()
    (sv / "pyvenv.cfg").write_text(f"home = /usr/bin\nexecutable = {real}\nversion = 3.11.4\n")
    fns = "".join(extract(n) for n in ("venv_cfg", "candidate_matched", "cap_path", "link_line"))
    script = (f"candidates=(/usr/local/bin/python3.11 /usr/bin/python3)\nimage_full=3.11.4\n{fns}\n"
              f'link_line /usr/bin/python3.11 "{real}" "{sv}"\n')
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=lib.T(30))
    assert r.returncode == 0 and not r.stderr, r.stderr
    line = r.stdout.strip()
    assert line == (f"run: image venv bin/python /usr/bin/python3.11: not the image interpreter {real} nor a copy in "
                    f"the venv, home /usr/bin, home/python3 {real}, executable {real}, version 3.11.4, python 3.11.4, "
                    "candidate /usr/bin/python3 (refuse:job-python-link)"), line
    assert len(heartbeat.LOG_PREFIX + line) <= heartbeat.LOG_MAX


def _path_of_length(root: Path, n: int, leaf: str, fill: str) -> Path:
    """Parents for an absolute path of length n under root, ending in leaf. No component over 200."""
    tail = "/" + leaf
    target = n - len(tail)
    s = str(root)
    comp = len(s.rsplit("/", 1)[-1])
    while len(s) < target:
        if comp >= 200:
            if target - len(s) < 2:
                s = s[: target - 2] + "/" + fill
                break
            s += "/"
            comp = 0
            continue
        s += fill
        comp += 1
    assert len(s) == target and not s.endswith("/"), (len(s), target)
    path = Path(s + tail)
    assert len(str(path)) == n
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def test_link_line_fits_when_paths_and_the_lead_are_400(tmp_path):
    """Every path and the lead at 400 characters: the line still ends on the tag, names every label, and fits the
    cell's log line. The file name of each path stays; the lead is what gives up the length."""
    import heartbeat
    from test_image_chain import extract

    root = tmp_path / "long"
    root.mkdir()
    home = _path_of_length(root, 400, "hmb", "a")
    home.mkdir()
    py3 = _path_of_length(root, 400, "pyb", "b")
    py3.write_text("")
    (home / "python3").symlink_to(py3)
    ri = _path_of_length(root, 400, "rib", "c")
    ri.write_text("")
    cand = _path_of_length(root, 400, "cdb", "d")
    cand.symlink_to(ri)
    jr = "/" + "f" * 395 + "/jrb"
    exe = "/" + "g" * 395 + "/exb"
    lead = "w" * 400
    assert os.path.realpath(home / "python3") == str(py3)
    assert os.path.realpath(cand) == str(ri)
    assert all(len(p) == 400 for p in (jr, str(ri), str(home), str(py3), exe, str(cand), lead))
    sv = tmp_path / "sv"
    sv.mkdir()
    (sv / "pyvenv.cfg").write_text(f"home = {home}\nexecutable = {exe}\nversion = 3.11.4\n")
    fns = "".join(extract(n) for n in ("venv_cfg", "candidate_matched", "cap_path", "link_line"))
    script = (f"candidates=({shlex.quote(str(cand))})\nimage_full=3.11.4\n{fns}\n"
              'link_line "$JR" "$RI" "$SV" "$LEAD"\n')
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=lib.T(30),
                       env={**os.environ, "JR": jr, "RI": str(ri), "SV": str(sv), "LEAD": lead})
    assert r.returncode == 0 and not r.stderr, r.stderr
    line = r.stdout.strip()
    assert line.endswith("(refuse:job-python-link)"), line
    for label in ("bin/python", "image interpreter", "home", "home/python3", "executable", "version", "python",
                  "candidate"):
        assert label in line, label
    assert len(heartbeat.LOG_PREFIX + line) <= heartbeat.LOG_MAX, f"{len(line)}: {line[:60]}...{line[-40:]}"
    for leaf in ("jrb", "rib", "cdb", "hmb", "pyb", "exb"):
        assert leaf in line, (leaf, line)
    assert "w" * 400 not in line and "w" * 16 in line, line


# The base-interpreter rule, on every row of the shared table (tests/python_layouts.py): venv_base as run.sh's
# interpreter resolution tries it first, then venv_job_problem as the job-interpreter check runs it, with the base as
# the image interpreter (on a node, root-owned, resolution picks it).

RUNSH_VENV = """candidates=({candidates})
image_ver={series}
image_recorded={recorded}
{fns}
version_probe_s={probe_s}
venv_base "$1"
echo "path=$vb_path"
if [ -n "$vb_kind" ]; then echo "kind=$vb_kind"; exit 0; fi
venv_job_problem "$1" "$(realpath -e -- "$1/bin/python")" "$vb_real"
echo "tag=$jv_tag"
echo "why=$jv_why"
"""


def runsh_venv(lay, row) -> dict:
    from test_image_chain import extract

    import python_layouts as layouts

    fns = "".join(extract(n) for n in ("venv_base", "base_version_problem", "venv_job_problem"))
    m = re.search(r"(?m)^    version_probe_s=([0-9.]+)$", (lib.BELLA / "run.sh").read_text())
    script = RUNSH_VENV.format(candidates=" ".join(shlex.quote(c) for c in lay.candidates), series=layouts.SERIES,
                               fns=fns, probe_s=row.probe_s if row.probe_s is not None else m.group(1),
                               recorded=shlex.quote(row.recorded.replace("{H}", str(lay.home)).replace("{R}", str(lay.root)))
                               if row.recorded else '""')
    r = subprocess.run(["bash", "-c", script, "venv", str(lay.venv)], capture_output=True, text=True, timeout=lib.T(60),
                       env={**os.environ, **row.env})
    assert r.returncode == 0 and not r.stderr, r.stdout + r.stderr
    return dict(ln.split("=", 1) for ln in r.stdout.splitlines())


def test_runsh_probe_timeout_is_verify_images():
    import python_layouts  # noqa: F401  (tools/ on the path)
    import verify_image

    m = re.search(r"(?m)^    version_probe_s=([0-9.]+)$", (lib.BELLA / "run.sh").read_text())
    assert m and float(m.group(1)) == verify_image.VERSION_PROBE_S


def _layout_rows():
    import python_layouts as layouts

    return layouts.ROWS, layouts.ids()


@pytest.mark.parametrize("row", _layout_rows()[0], ids=_layout_rows()[1])
def test_runsh_venv_base_on_every_layout(row, tmp_path):
    import python_layouts as layouts

    lay = layouts.build(tmp_path, row)
    out = runsh_venv(lay, row)
    if "kind" in out:
        got = out["kind"]
    elif not out["tag"]:
        got = "ok"
    else:
        assert out["tag"] == ("job-python-missing" if row.expect == "no-home" else "job-python-link"), out
        got = layouts.kind_of(out["why"]) if out["why"] else "link"
    assert got == row.expect, out
    if got == "ok":
        assert out["path"] == lay.base, out


@pytest.mark.parametrize("version, ok", [("3.11.4", True), ("3.10.12", False)])
def test_the_job_interpreter_check_holds_the_base_to_pyvenv_cfg_version(keys, tmp_path, version, ok):
    """Through a real run: an image venv whose pyvenv.cfg names the image interpreter as `executable` passes when its
    `version` has the interpreter's X.Y and refuses (job-python-link, naming what the base said) when it does not."""
    base = os.path.realpath(base_without_torch())
    sv = tmp_path / "venv-sesion"
    (sv / "bin").mkdir(parents=True)
    (sv / "bin" / "python").symlink_to(base)
    major_minor = "%d.%d" % sys.version_info[:2]
    version = version.replace("3.11", major_minor) if ok else version
    (sv / "pyvenv.cfg").write_text(f"home = {os.path.dirname(base)}\nexecutable = {base}\nversion = {version}\n")
    script, env, _ = f8_bundle(keys, tmp_path, str(sv))
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    out = r.stdout + r.stderr
    if ok:
        assert f"run: image venv interpreter {sv}/bin/python ({base})" in r.stdout, out
        assert "(refuse:job-python-link)" not in r.stderr, out
    else:
        line = [ln for ln in r.stderr.splitlines() if ln.endswith("(refuse:job-python-link)")]
        assert r.returncode == 5 and line, out
        assert f": the base's --version says {major_minor}." in line[0] and ", not pyvenv.cfg version, " in line[0], line
        assert "contract suite" not in out and "node-stub" not in out


# N4: the cell names the tests behind a failed gate.
@pytest.mark.parametrize("deco", ["", "@pytest.mark.skip(reason='probe')\n"], ids=["failed", "skipped"])
def test_a_failed_gate_names_its_tests_in_tagged_lines_and_records_its_time(keys, tmp_path, deco):
    import gate as gate_mod
    import heartbeat
    import launch

    _, env, bundle = probe_bundle(keys, tmp_path, ok=False, deco=deco)
    r = gate(bundle, env)
    assert r.returncode == 3, r.stdout + r.stderr
    kind = "skipped" if deco else "failed"
    line = f"gate: contract suite failed: {kind} tests/test_probe.py::test_forced (refuse:contract-suite)"
    err = r.stderr.splitlines()
    assert line in err and err[-1] == "gate: contract suite failed (refuse:contract-suite)", r.stderr
    assert len(launch.log_line(line)) < heartbeat.LOG_MAX  # whole in the cell's log block
    rec = keys.shm / heartbeat.SUITE_RECORD.format(job=keys.job_name)
    secs = int(rec.read_text())
    assert 0 < secs < 300 and launch.suite_seconds({"BELLA_JOB": keys.job_name, "BELLA_SHM_ROOT": str(keys.shm)}) \
        == secs
    assert not any(gate_mod.junit_unpassed(p) for p in [tmp_path / "absent.xml"])


def test_at_most_ten_names_then_a_count():
    import gate as gate_mod
    import heartbeat

    unpassed = [("failed", f"tests/test_x.py::test_{i}") for i in range(12)] + [("skipped", "tests/test_y.py::t[a b]")]
    lines = gate_mod.named_lines(unpassed)
    assert len(lines) == 11 and lines[-1] == "gate: contract suite failed: +3 more (refuse:contract-suite)"
    assert lines[0] == "gate: contract suite failed: failed tests/test_x.py::test_0 (refuse:contract-suite)"
    assert all(heartbeat.TAG_RE.findall(ln) == ["contract-suite"] for ln in lines)
    assert gate_mod.named_lines(unpassed[:2]) == [f"gate: contract suite failed: failed {n} (refuse:contract-suite)"
                                                 for _, n in unpassed[:2]]


# F9: the image venv sits in /tmp, root's and 1777 on any Linux image. A root-owned sticky strict ancestor
# of session_venv passes (only root and an entry's owner can rename what is in it); the venv dir, everything below it,
# and any non-sticky or non-root ancestor are held as before. run.sh's functions run extracted, with stat injected
# (no root here to chown with): the layout is a real dir in /tmp, so lstat, -d and -w see real files; only the owner
# and mode stat reports are the test's.

def f9_venv() -> Path:
    import tempfile

    sv = Path(tempfile.mkdtemp(prefix="bella-f9-", dir="/tmp"))
    (sv / "bin").mkdir()
    (sv / "bin" / "python").write_bytes(b"\x7fELF")
    for p in (sv / "bin" / "python", sv / "bin", sv):
        p.chmod(0o555)  # not writable by this user, as the image's are not
    return sv


def f9_rm(sv: Path) -> None:
    for p in (sv, sv / "bin"):
        p.chmod(0o755)
    shutil.rmtree(sv)


def f9_fn(name: str, stat_case: str, *args: str) -> str:
    """run.sh's NAME on ARGS with `stat` answering STAT_CASE (a bash case body on the path) and getent naming this
    user's group with no members."""
    from test_image_chain import extract

    fns = "".join(extract(n) for n in ("above_trust_root", "ovf_ok", "sticky_ok", "node_problem", "owner_problem",
                                       "recorded_problem"))
    script = (f'ovf=""\nhome_real=/home/nobody-f9\nstat() {{\ncase "${{@: -1}}" in\n{stat_case}\nesac\n}}\n'
              f"getent() {{\necho \"self:x:$(id -g):\"\n}}\n{fns}\n{name} \"$@\"\n")
    r = subprocess.run(["bash", "-c", script, name, *args], capture_output=True, text=True, timeout=lib.T(30))
    assert not r.stderr, r.stderr
    return r.stdout.strip()


F9_TMP = {"root-sticky": "0 1777", "root-0777": "0 777", "user-sticky": f"{os.getuid()} 1777"}


@pytest.mark.parametrize("tmp", list(F9_TMP))
def test_resolved_image_venv_under_tmp_passes_only_a_root_owned_sticky_ancestor(tmp):
    sv = f9_venv()
    case = f'/tmp) echo "{F9_TMP[tmp]}" ;;\n*) echo "0 755" ;;'
    try:
        got = [f9_fn("owner_problem", case, str(sv / "bin" / "python"), str(sv)),
               f9_fn("owner_problem", case, str(sv / "bin"), str(sv))]
    finally:
        f9_rm(sv)
    want = {"root-sticky": "", "root-0777": "/tmp is group- or other-writable", "user-sticky": "/tmp is not root-owned"}
    assert got == [want[tmp]] * 2, got


@pytest.mark.parametrize("tmp", list(F9_TMP))
def test_recorded_image_venv_under_tmp_passes_only_a_root_owned_sticky_ancestor(tmp):
    sv = f9_venv()
    u, m = F9_TMP[tmp].split()
    case = (f'/tmp) echo "{u}|0|{m}|directory" ;;\n*/python) echo "0|0|755|regular file" ;;\n'
            f'*) echo "0|0|755|directory" ;;')
    try:
        got = f9_fn("recorded_problem", case, str(sv / "bin" / "python"), str(sv))
    finally:
        f9_rm(sv)
    # A sticky /tmp of the run user is a dir it owns that others can write: node_problem's other-writable refusal.
    want = {"root-sticky": "", "root-0777": "/tmp is other-writable", "user-sticky": "/tmp is other-writable"}
    assert got == want[tmp], got


@pytest.mark.parametrize("fn", ["owner_problem", "recorded_problem"])
def test_the_venv_dir_itself_gets_no_sticky_pass(fn):
    """session_venv is the floor: a root-owned 1777 venv dir is refused, as is a writable one below a sticky /tmp."""
    sv = f9_venv()
    if fn == "owner_problem":
        case = f'/tmp|{sv}) echo "0 1777" ;;\n*) echo "0 755" ;;'
    else:
        case = (f'/tmp|{sv}) echo "0|0|1777|directory" ;;\n*/python) echo "0|0|755|regular file" ;;\n'
                f'*) echo "0|0|755|directory" ;;')
    try:
        got = f9_fn(fn, case, str(sv / "bin" / "python"), str(sv))
        (sv).chmod(0o755)
        writable = f9_fn("owner_problem", '/tmp) echo "0 1777" ;;\n*) echo "0 755" ;;', str(sv / "bin"), str(sv))
    finally:
        f9_rm(sv)
    assert got == (f"{sv} is group- or other-writable" if fn == "owner_problem" else f"{sv} is other-writable"), got
    assert writable == f"{sv} is writable by this user"


@pytest.mark.parametrize("where", ["venv", "ancestor"])
def test_symlinked_session_venv_or_ancestor_refuses_before_the_suite(keys, tmp_path, where):
    """lstat on session_venv and every dir above it: a symlink anywhere refuses (job-python-place), naming it."""
    real = Path(sys.prefix)
    if where == "venv":
        link = tmp_path / "venv-link"
        link.symlink_to(real)
        sv = link
    else:
        link = tmp_path / "anc-link"
        link.symlink_to(real.parent)
        sv = link / real.name
    script, env, _ = f8_bundle(keys, tmp_path, str(sv))
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    out = r.stdout + r.stderr
    assert r.returncode == 5 and f"{link} is a symlink (refuse:job-python-place)" in r.stderr, out
    assert "contract suite" not in out and "node-stub" not in out


# The gate four: bella_testlib.pin_image named sys.prefix as session_venv. On the node gate sys.prefix is
# the session venv (then ~/.cache/clara/venv, now /tmp/clara-<uid>/venv), not the image venv /tmp/venv-sesion its _bella_image.pth reaches, so every
# real run in the suite refused the image site dir as scratch (refuse:venv-integrity).

def test_image_venv_is_the_venv_torch_is_in_not_the_session_venv(tmp_path):
    session = tmp_path / "home" / ".cache" / "clara" / "venv"
    img = tmp_path / "tmp" / "venv-sesion"
    for v in (session, img):
        (v / "lib" / "python3.11" / "site-packages").mkdir(parents=True)
        (v / "pyvenv.cfg").write_text("home = /usr/local/bin\n")
    torch = img / "lib" / "python3.11" / "site-packages" / "torch" / "__init__.py"
    torch.parent.mkdir()
    torch.write_text("")
    assert lib.image_venv(str(session), str(torch)) == str(img)
    assert lib.image_venv(str(img), str(torch)) == str(img)  # the operator host: the running venv is the image's
    assert lib.image_venv(str(session), str(tmp_path / "torch" / "__init__.py")) == str(session)


@pytest.mark.contract
def test_a_real_run_bundle_names_the_venv_that_holds_the_image_sites(keys, tmp_path):
    """Whatever venv the suite runs from, the image.toml real_run writes names a session_venv inside which every image
    site dir under a scratch root lies: node_check holds the session venv's sites to it before every real run."""
    import node_check

    _, env, bundle = lib.real_run(keys, tmp_path)
    sv = node_check.image_session_venv(bundle / "image.toml")
    sites = [p for p in sys.path if p.endswith("site-packages") and not p.startswith(sys.prefix + "/")] or \
        [p for p in sys.path if p.endswith("site-packages")]
    venv = Path(env["CLARA_VENV"])
    assert node_check.site_dir_problems(sites, venv, sv) == [], (sv, sites)
    import importlib.util

    # Under a scratch root, torch is the session venv's; outside them it is the image's own (a testbed run:
    # /opt/jupyter-server/.venv, on the read-only image), which node_check's site rule above already admits.
    origin = os.path.realpath(importlib.util.find_spec("torch").origin)
    if any(origin.startswith(r + "/") for r in node_check.SCRATCH_ROOTS):
        assert origin.startswith(os.path.realpath(sv) + "/"), (sv, origin)


# F11: run.sh's clean re-exec is `builtin exec /usr/bin/env -i ...`. An exported exec or builtin function never reaches
# it from launch.py, and started by hand it is dropped (exec) or refused (builtin) before anything of run.sh runs.

@pytest.mark.parametrize("fn", ["exec", "builtin"])
def test_an_exported_exec_or_builtin_function_never_reaches_run_sh(keys, tmp_path, fn):
    import launch

    script, env, bundle = probe_bundle(keys, tmp_path)  # a failing suite: a run that gets past the re-exec exits 3
    marker = tmp_path / "planted-ran"
    env[f"BASH_FUNC_{fn}%%"] = f"() {{ touch {marker}; return 0; }}"
    assert not any(k.startswith("BASH_FUNC_") for k in launch.run_env(env, bundle / "run.sh", dry=False))
    r = lib.run_sh(env, "report", "--assistant-disabled-confirmed", script=script)
    text = r.stdout + r.stderr
    assert r.returncode == 3, text
    if fn == "exec":  # `builtin exec` bypasses the function; env -i drops it from the run
        assert "contract suite failed" in text and not marker.exists(), text
    else:  # it stands in for `builtin` in the first bash (as BASH_ENV would run): the refusal, and nothing of run.sh
        assert "the clean re-exec did not happen (refuse:env-inherited)" in r.stderr, text
        assert "gate:" not in text and not (keys.real_out / "commands.log.age").exists()


def test_no_test_sees_the_real_job_dir_of_a_live_run():
    """The contract suite runs on the node inside a real run, whose run.sh holds <shm>/clara-<job>/run.lock: every
    test gets its own tmpfs root (conftest.clean_env), so a launch under test never sees that lock."""
    import crypto

    root = crypto.shm_root()
    assert root.name.startswith("bella-test-") and root.parent == Path("/dev/shm").resolve(), root
    assert not (root / "clara-lora-gemma-2-2b-dolly").exists()
