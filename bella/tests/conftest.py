import os

# Before anything imports torch, and inherited by every job a test starts (bella_testlib.make_env keeps them): a dozen
# dry runs at 4 threads each on the operator host's 4 CPUs spent most of their CPU spinning. The node's suite gets env.sh's
# affinity count through gate.gate_env, which setdefault keeps. Dry runs only: torch_threads ignores it on a real run.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bella_testlib as lib  # noqa: E402
import gate  # noqa: E402


IMAGE_BOUND = ("image_bound: needs the BELLA II image (the node, or the test image), the installed set image.toml "
               "[packages] describes")
IMAGE_KEY = pytest.StashKey[tuple]()


def image_missing() -> str | None:
    """None when this interpreter runs on image.toml's session_venv, else what is missing. The import closure
    and the image's RECORD hashes exist only there; any other env (the operator host uv env) has a different set."""
    import importlib.metadata as md
    import tomllib

    venv = Path(tomllib.loads((lib.BELLA / "image.toml").read_text())["session_venv"])
    if not (venv / "pyvenv.cfg").is_file():
        return f"{venv}/pyvenv.cfg (image.toml session_venv) does not exist"
    try:
        torch = Path(os.path.realpath(md.distribution("torch").locate_file("")))
    except md.PackageNotFoundError:
        return "torch is not installed"
    if not torch.is_relative_to(os.path.realpath(venv)):
        return f"torch is not loaded from {venv} (image.toml session_venv)"
    return None


def pytest_configure(config):
    # Registered here, not in pyproject.toml: gate.py runs the suite with -c /dev/null.
    config.addinivalue_line("markers", IMAGE_BOUND)


def pytest_collection_modifyitems(config, items):
    bound = [i for i in items if i.get_closest_marker("image_bound")]
    missing = image_missing() if bound else None
    config.stash[IMAGE_KEY] = (len(bound), missing)
    if missing:
        skip = pytest.mark.skip(reason=f"image_bound, off-image: {missing}")
        for i in bound:
            i.add_marker(skip)


def pytest_report_header(config):
    return f"python: {sys.version} ({sys.executable})"


def pytest_terminal_summary(terminalreporter, config):
    # -q hides the header; the interpreter that ran the suite must still show up in the log.
    terminalreporter.write_line(f"python: {sys.version} ({sys.executable})")
    n, missing = config.stash.get(IMAGE_KEY, (0, None))
    if n:
        terminalreporter.write_line(f"image_bound: {n} test(s) " + (f"skipped off-image: {missing}" if missing
                                                                     else "ran in the image"))
    # The skips gate.py admits (lib.node_skip), each reason with its count, so the log says what did not run.
    reasons = [r.longrepr[2].removeprefix("Skipped: ") for r in terminalreporter.stats.get("skipped", [])
               if isinstance(r.longrepr, tuple) and len(r.longrepr) == 3]
    for why in sorted(set(reasons)):
        if why.startswith(gate.NODE_SKIP):
            terminalreporter.write_line(f"{why}: {reasons.count(why)} test(s)")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # The contract suite also runs on the node inside a real run: never act on its keys or paths. That includes the
    # tmpfs root: with BELLA_SHM_ROOT scrubbed, a test would fall back to /dev/shm and see the live run's job dir (its
    # run lock refused a test's launch with job-live in a 2026-11-03 run), so each test gets its own.
    for k in list(os.environ):
        if lib.scrub(k):
            monkeypatch.delenv(k)
    d = lib.new_shm()
    monkeypatch.setenv("BELLA_SHM_ROOT", str(d))
    yield
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def shm():
    d = lib.new_shm()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def subreaper():
    """Child subreaper for tests that call launch.relay directly (production holds it around every relay)."""
    import launch

    prev, before = launch.hold_subreaper()
    launch.set_subreaper(1)
    try:
        yield
    finally:
        launch.release_subreaper(prev, before)


@pytest.fixture
def keys(tmp_path, shm, monkeypatch) -> lib.Keys:
    k = lib.make_keys(tmp_path / "run", shm)
    monkeypatch.setenv("BELLA_SHM_ROOT", str(shm))
    monkeypatch.setenv("BELLA_JOB", k.job_name)
    monkeypatch.setenv("BELLA_RECIPIENT_FILE", str(k.recipient_file))
    # Throwaway recipients are honoured only on dry runs (crypto.operator_recipient).
    monkeypatch.setenv("BELLA_DRY_RUN", "1")
    return k


@pytest.fixture(scope="session")
def session_keys(tmp_path_factory):
    shm = lib.new_shm()
    yield lib.make_keys(tmp_path_factory.mktemp("session"), shm, "s")
    shutil.rmtree(shm, ignore_errors=True)


@pytest.fixture(scope="session")
def baseline(session_keys, tmp_path_factory):
    """An uninterrupted dry-run LoRA: per-step losses and the final adapter."""
    out = tmp_path_factory.mktemp("baseline") / "lora"
    r = lib.run_lora(lib.make_env(session_keys), out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "fresh start" in r.stdout
    final = lib.read_ckpt(session_keys, lib.ckpts(out)[-1])
    assert final["step"] == lib.STEPS
    return {"losses": [rec["loss"] for rec in lib.read_log(session_keys, out)], "adapter": final["adapter"]}


@pytest.fixture(scope="session")
def dry_session(tmp_path_factory):
    """One drill for R7 and the secrets test, in the documented session layout (README.md), with an
    HF token, the job identity and a stray age identity planted in the environment: run.sh all
    --dry-run pushing to the mock hub; run.sh lora SIGTERMed mid-run; the same through launch.py
    with the key in tmpfs; a fresh CLARA_OUT resuming with --resume-from hf. The argv of every
    process each run starts is recorded."""
    import dataclasses
    import secrets
    import signal

    from pyrage import x25519

    shm = lib.new_shm()
    root = tmp_path_factory.mktemp("drill")
    keys = lib.make_keys(root, shm, "scan")
    planted = {"HF_TOKEN": "hf_" + secrets.token_hex(20), "BELLA_AGE_KEY": str(keys.job),
               "CLARA_FAKE_IDENTITY": str(x25519.Identity.generate())}
    home = root / "home"
    bundle = lib.session_home(home)
    base = {**lib.make_env(keys), **planted}
    s = {"keys": keys, "planted": planted, "home": home, "bundle": bundle, "outs": [], "texts": [], "codes": [],
         "argv": []}

    hub1 = root / "hub1"
    r = lib.run_sh({**base, "CLARA_OUT": str(root / "out1")}, "all", "--dry-run", lib.ASSISTANT_OFF, "--hub", f"file://{hub1}",
                   script=bundle / "run.sh", argv_log=s["argv"])
    s["codes"].append(r.returncode)
    s["texts"] += [r.stdout, r.stderr]
    s["outs"].append(root / "out1")

    for name, cmd, env in (
        ("out2", ["bash", str(bundle / "run.sh"), "lora", "--dry-run", lib.ASSISTANT_OFF, "--hub", f"file://{root / 'hub2'}"],
         {**base, "CLARA_OUT": str(root / "out2")}),
        ("out3", [sys.executable, str(bundle / "launch.py"), "lora", "--dry-run", lib.ASSISTANT_OFF],
         {**lib.make_env(dataclasses.replace(keys, job_name="scan3"), key_mode="file"),
          "HF_TOKEN": planted["HF_TOKEN"], "CLARA_FAKE_IDENTITY": planted["CLARA_FAKE_IDENTITY"],
          "CLARA_OUT": str(root / "out3")}),
    ):
        live = lib.Live(cmd, env, watch=True)
        live.wait_for(r"lora: stop handler installed")
        live.wait_for(r"lora: step 1/")
        live.proc.send_signal(signal.SIGTERM)
        s["codes"].append(live.finish(timeout=300))
        s["texts"].append(live.text())
        s["argv"] += list(live.watch.argv.values())
        s["outs"].append(root / name)

    r = lib.run_sh({**base, "CLARA_OUT": str(root / "out4")}, "lora", "--dry-run", lib.ASSISTANT_OFF, "--hub", f"file://{hub1}",
                   "--resume-from", "hf", script=bundle / "run.sh", argv_log=s["argv"])
    s["codes"].append(r.returncode)
    s["texts"] += [r.stdout, r.stderr]
    s["outs"].append(root / "out4")
    s["hubs"] = [hub1, root / "hub2"]
    s["root"] = root
    yield s
    shutil.rmtree(shm, ignore_errors=True)
