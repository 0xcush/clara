"""Config-job (lora.py) resume against the run record: SIGKILL inside an optimizer step, the SIGTERM
drill, chunk ends, checkpoint integrity against the record, a SIGKILL with nothing local that resumes
from the checkpoint store, the image interpreter pin on that resume, and nondeterministic ops kept across
sessions. The lora_smoke drills are in test_lora_smoke_resume.py, the store-less long drills in
test_lora_drills.py, so this file runs inside one harness check.

The config-job helpers here (small_config, run_cfg, killed_at_12, the fake HF hub) are shared with
test_hub, test_token_scrub, test_heartbeat_content, test_precheck and test_lora_drills."""

import hashlib
import json
import re
import signal
import subprocess
import sys

import pytest

import bella_testlib as lib


# --- config jobs (lora.py, bella/jobs/*.toml) ----------------------------------------------------

SHIPPED = lib.BELLA / "jobs" / "lora-gemma-2-2b-dolly.toml"
SMALL_STEPS = 27  # 480 records: 48 held out, 432 // (4 x 4) steps


def small_config(dst, **subs):
    """The shipped config with a shorter drill: same model shape, LoRA, optimizer and schedule."""
    text = SHIPPED.read_text()
    for key, val in {"records": 480, "every_steps": 5, "interrupt_at_step": 12, **subs}.items():
        text, n = re.subn(rf"(?m)^{key} = .*$", f"{key} = {val}", text)
        assert n == 1, key
    dst.write_text(text)
    return dst


def cfg_cmd(cfg, out, *extra):
    return [sys.executable, str(lib.BELLA / "lora.py"), "--config", str(cfg), "--dry-run", "--out", str(out),
            "--upload-wait", "30", *extra]


def run_cfg(env, cfg, out, *extra, timeout=300):
    return subprocess.run(cfg_cmd(cfg, out, *extra), env=env, capture_output=True, text=True, timeout=lib.T(timeout))


def run_record(keys, out):
    return json.loads(keys.decrypt(out / "record.json.age"))


def losses(keys, out):
    return [r["loss"] for r in lib.read_log(keys, out)]


# A stand-in for huggingface_hub.HfApi, installed by sitecustomize in the job's process. It never
# stores the credential: it records whether the one it was given hashes to FAKE_HF_SHA, whether the
# process environment or a child's still holds it, and then fails as FAKE_HF_MODE says, quoting the
# credential in the exception text so a leak through that text would show.
FAKE_HF = '''
import os
if os.environ.get("FAKE_HF_ROOT"):
    import hashlib, json, subprocess, types
    from pathlib import Path
    import huggingface_hub

    ROOT = Path(os.environ["FAKE_HF_ROOT"])

    class FakeHttpError(Exception):
        def __init__(self, code, text):
            super().__init__(text)
            self.response = types.SimpleNamespace(status_code=code)

    class FakeHfApi:
        def __init__(self, token=None):
            self._t = token
            (ROOT / "files").mkdir(parents=True, exist_ok=True)

        def _call(self, what):
            t = self._t or ""
            child = subprocess.run(["env"], capture_output=True, text=True).stdout
            entry = {"what": what, "match": hashlib.sha256(t.encode()).hexdigest() == os.environ.get("FAKE_HF_SHA"),
                     "in_environ": bool(t) and any(t in v for v in os.environ.values()),
                     "in_child_env": bool(t) and t in child}
            with open(ROOT / "calls.jsonl", "a") as fh:
                fh.write(json.dumps(entry) + chr(10))
            mode = os.environ.get("FAKE_HF_MODE", "ok")
            if mode in ("401", "403", "404"):
                raise FakeHttpError(int(mode), "request with " + t + " refused")
            if mode == "network":
                raise ConnectionError("no route to hub for " + t)

        def repo_info(self, repo_id, repo_type=None):
            self._call("repo_info")
            return types.SimpleNamespace(private=True)

        def model_info(self, repo_id, revision=None, token=None, timeout=None):
            self._t = token
            self._call("model_info")
            return types.SimpleNamespace(sha=revision)

        def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None):
            self._call("upload_file")
            dst = ROOT / "files" / path_in_repo
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(path_or_fileobj).read_bytes())

        def list_repo_files(self, repo_id, repo_type=None):
            self._call("list_repo_files")
            files = ROOT / "files"
            return sorted(p.relative_to(files).as_posix() for p in files.rglob("*") if p.is_file())

        def get_hf_file_metadata(self, *, url, token=None, timeout=None):  # the precheck's live HEAD of config.json
            self._t = token or self._t
            self._call("precheck_file")
            return types.SimpleNamespace(commit_hash=url.split("/")[-2], location=url)

        def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None, cache_dir=None, revision=None,
                            token=None):
            if local_dir is None:
                raise AssertionError("an hf_hub_download through the HF cache")
            self._call("hf_hub_download")
            dst = Path(local_dir) / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((ROOT / "files" / filename).read_bytes())
            return str(dst)

    huggingface_hub.HfApi = FakeHfApi
'''


def fake_hf_env(env, root, mode="ok", secret=None):
    site = root / "fake-hf-site"
    site.mkdir(parents=True, exist_ok=True)
    (site / "sitecustomize.py").write_text(FAKE_HF)
    env = {**env, "PYTHONPATH": str(site), "FAKE_HF_ROOT": str(root / "fake-hf"), "FAKE_HF_MODE": mode}
    if secret:
        env["HF_TOKEN"] = secret
        env["FAKE_HF_SHA"] = hashlib.sha256(secret.encode()).hexdigest()
    return env


def fake_hf_calls(root):
    p = root / "fake-hf" / "calls.jsonl"
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def fake_hf_files(root):
    d = root / "fake-hf" / "files"
    return {p.relative_to(d).as_posix(): p for p in d.rglob("*") if p.is_file()} if d.exists() else {}


def small_baseline_losses(root):
    """An uninterrupted run of the small config: its per-step losses."""
    import shutil

    shm = lib.new_shm()
    try:
        keys = lib.make_keys(root, shm, "base")
        cfg = small_config(root / "small.toml")
        r = run_cfg(lib.make_env(keys), cfg, root / "out", "--drill-step", "0")
        assert r.returncode == 0, r.stdout + r.stderr
        assert "fresh start" in r.stdout and "resumed" not in r.stdout
        got = losses(keys, root / "out")
    finally:
        shutil.rmtree(shm, ignore_errors=True)
    assert len(got) == SMALL_STEPS
    return got


@pytest.fixture(scope="module")
def small_baseline(tmp_path_factory):
    return small_baseline_losses(tmp_path_factory.mktemp("small-baseline"))


@pytest.mark.contract
def test_resume_sigkill_inside_optimizer_step_is_bit_identical(keys, tmp_path, small_baseline):
    """SIGKILL lands inside step 13 (after its first micro-batch's backward, before the optimizer
    step); the rerun resumes from the step-10 checkpoint and the per-step losses equal the
    uninterrupted run's bit for bit."""
    cfg, out, env = small_config(tmp_path / "small.toml"), tmp_path / "out", lib.make_env(keys)
    live = lib.Live(cfg_cmd(cfg, out, "--drill-step", "0", "--pause-in-step", "13"), env)
    live.wait_for(r"lora: paused inside step 13")
    live.proc.send_signal(signal.SIGKILL)
    assert live.finish() == -signal.SIGKILL
    assert "checkpoint step-000010.age" in live.text() and "step-000013" not in live.text()
    assert not [p for p in out.rglob("*") if p.is_file() and p.suffix != ".age"]
    r = run_cfg(env, cfg, out, "--drill-step", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "resumed from step 10 " in r.stdout
    log = lib.read_log(keys, out)
    assert [rec["step"] for rec in log] == list(range(1, SMALL_STEPS + 1))
    assert losses(keys, out) == small_baseline


@pytest.mark.contract
def test_resume_sigterm_drill_is_bit_identical(keys, tmp_path, small_baseline):
    cfg, out = small_config(tmp_path / "small.toml"), tmp_path / "out"
    r = run_cfg(lib.make_env(keys), cfg, out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "checkpoint step-000012.age written" in r.stdout and "resumed from step 12 " in r.stdout
    assert losses(keys, out) == small_baseline
    rec = run_record(keys, out)
    assert [s["resumed_from"] for s in rec["sessions"]] == [None, 12]
    assert [s["exit"] for s in rec["sessions"]] == [143, 0]


@pytest.mark.contract
def test_resume_chunk_end_exits_75_then_continues(keys, tmp_path, small_baseline):
    cfg, out, env = small_config(tmp_path / "small.toml"), tmp_path / "out", lib.make_env(keys)
    r = run_cfg(env, cfg, out, "--drill-step", "0", "--max-minutes", "0")
    assert r.returncode == 75, r.stdout + r.stderr
    assert "checkpoint step-000001.age" in r.stdout and "chunk of 0 min done at step 1" in r.stdout
    r = run_cfg(env, cfg, out, "--drill-step", "0")
    assert r.returncode == 0 and "resumed from step 1 " in r.stdout, r.stdout + r.stderr
    assert losses(keys, out) == small_baseline


def killed_at_12(keys, tmp_path, *extra, env=None):
    cfg, out, env = small_config(tmp_path / "small.toml"), tmp_path / "out", env or lib.make_env(keys)
    r = run_cfg(env, cfg, out, "--drill-step", "0", "--kill-at-step", "12", *extra)
    assert r.returncode == 143, r.stdout + r.stderr
    assert sorted(p.name for p in (out / "ckpt").iterdir()) == ["step-000010.age", "step-000012.age"]
    return cfg, out, env


@pytest.mark.contract
def test_resume_skips_checkpoint_whose_sha256_mismatches(keys, tmp_path, small_baseline):
    cfg, out, env = killed_at_12(keys, tmp_path)
    p = out / "ckpt" / "step-000012.age"
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    r = run_cfg(env, cfg, out, "--drill-step", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "step-000012.age (local) refused: sha256 does not match the run record; not decrypted" in r.stdout
    assert "resumed from step 10 " in r.stdout
    assert losses(keys, out) == small_baseline


@pytest.mark.contract
@pytest.mark.parametrize("how", ["sha256 removed", "entry removed"])
def test_resume_refuses_checkpoint_without_recorded_sha256(keys, tmp_path, small_baseline, how):
    cfg, out, env = killed_at_12(keys, tmp_path)
    rec = run_record(keys, out)
    if how == "sha256 removed":
        del rec["checkpoints"]["step-000012.age"]["sha256"]
    else:
        del rec["checkpoints"]["step-000012.age"]
    keys.vault(out).write_text("record.json.age", json.dumps(rec))
    r = run_cfg(env, cfg, out, "--drill-step", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "step-000012.age (local) refused: no recorded sha256; not decrypted" in r.stdout
    assert "resumed from step 10 " in r.stdout
    assert losses(keys, out) == small_baseline


# --- SIGKILL with nothing local: resume from the hub ---------------------------------------------------------------
# the testbed, Nov 2026 (sft-gemma-4-12b-gov): session 1 reached step 177 and vanished with no SIGTERM, so finish() never
# ran; the hub held step-000023 ... step-000167 and no record.json.age, and session 2 started at step 1.

HUB_PREFIX = "runs/lora-gemma-2-2b-dolly/"

# lora.main with the file store wrapped: before each record upload lands, the store's step files and the record about
# to be written are copied to <snaps>/<n>/, so a test reads the hub as it was at every record upload.
RECORD_SNAPSHOT_DRIVER = r"""
import shutil, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import hub, lora
snaps, base = Path(sys.argv[2]), hub.DirStore.upload

def upload(self, path, path_in_repo):
    if path_in_repo.endswith("/" + lora.RECORD):
        d = snaps / str(len(list(snaps.glob("*"))) + 1 if snaps.exists() else 1)
        d.mkdir(parents=True)
        for p in (self.root / path_in_repo).parent.glob("step-*.age"):
            shutil.copyfile(p, d / p.name)
        shutil.copyfile(path, d / lora.RECORD)
    base(self, path, path_in_repo)

hub.DirStore.upload = upload
sys.exit(lora.main(sys.argv[3:]))
"""


def snapshot_cmd(tmp_path, snaps, cfg, out, *extra):
    driver = tmp_path / "snapshot_driver.py"
    driver.write_text(RECORD_SNAPSHOT_DRIVER)
    return [sys.executable, str(driver), str(lib.BELLA), str(snaps), *cfg_cmd(cfg, out, *extra)[2:]]


def check_snapshots(keys, snaps, altered=None):
    """Every record upload against the hub it landed on: each checkpoint it lists as uploaded is there with the
    recorded ciphertext, and before finish() it lists nothing else. `altered` maps a checkpoint whose store copy the
    test changed to the sha256 it was uploaded with: the record must still name that one. Returns the records in
    upload order."""
    altered = altered or {}
    recs = []
    for snap in sorted(snaps.iterdir(), key=lambda p: int(p.name)):
        rec = json.loads(keys.decrypt(snap / "record.json.age"))
        held = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in snap.glob("step-*.age")}
        held |= {n: sha for n, sha in altered.items() if n in held}
        uploaded = {n: e["sha256"] for n, e in rec["checkpoints"].items() if e["status"] == "uploaded"}
        assert uploaded == {n: held.get(n) for n in uploaded}, snap.name
        if rec["sessions"][-1]["exit"] is None:
            assert set(rec["checkpoints"]) == set(uploaded), snap.name
        recs.append(rec)
    return recs


def wipe_node(out, shm):
    """What a new session on another node has: no output dir and an empty tmpfs (the job's scratch, which a SIGKILL
    leaves behind, included)."""
    import shutil

    shutil.rmtree(out)
    for p in shm.iterdir():
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()


def test_sigkill_after_a_checkpoint_upload_resumes_from_the_hub_with_nothing_local(keys, tmp_path, small_baseline):
    """SIGKILL (no handler runs) once step 10's checkpoint and the record after it are on the hub. Every record upload
    lists only checkpoints already on the hub, with their ciphertext sha256. The output dir and the tmpfs are wiped;
    the rerun fetches the record from the hub and resumes at step 10 with the uninterrupted run's losses. From a copy
    of the hub with step 10's ciphertext altered, the record refuses it as before and the rerun resumes at step 5,
    on the uninterrupted run's loss for step 6."""
    import shutil

    cfg, out, env = small_config(tmp_path / "small.toml"), tmp_path / "out", lib.make_env(keys)
    hub_dir, snaps = tmp_path / "hub", tmp_path / "snaps"
    live = lib.Live(snapshot_cmd(tmp_path, snaps, cfg, out, "--drill-step", "0", "--throttle", "0.3",
                                 "--hub", f"file://{hub_dir}"), env)
    live.wait_for(r"hub: uploaded record\.json\.age \(newest step-000010\.age\)")
    live.proc.send_signal(signal.SIGKILL)
    assert live.finish() == -signal.SIGKILL
    text = live.text()
    print("\nSIGKILL run, hub lines:\n" + "\n".join(ln for ln in text.splitlines() if ln.startswith("hub:")))
    assert text.index("hub: uploaded step-000010.age") < text.index("(newest step-000010.age)")
    assert "lora: stopped" not in text and "step-000015" not in text
    recs = check_snapshots(keys, snaps)
    assert [max(r["checkpoints"]) for r in recs] == ["step-000005.age", "step-000010.age"]
    rec = json.loads(keys.decrypt(hub_dir / HUB_PREFIX / "record.json.age"))
    assert sorted(p.name for p in (hub_dir / HUB_PREFIX).glob("step-*.age")) == sorted(rec["checkpoints"])
    assert [s["exit"] for s in rec["sessions"]] == [None]  # killed: no finish()
    assert list(keys.shm.iterdir())  # the SIGKILL left the job's tmpfs dir behind

    tampered = tmp_path / "hub-tampered"
    shutil.copytree(hub_dir, tampered)
    bad = "step-000010.age"
    p = tampered / HUB_PREFIX / bad
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    # The tampered rerun only has to show the refusal and where it resumes: a 0-min chunk ends it one step later.
    runs = ((hub_dir, 10, (), 0, SMALL_STEPS), (tampered, 5, ("--max-minutes", "0"), 75, 6))
    for store, step, extra, rc, last in runs:
        wipe_node(out, keys.shm)
        shutil.rmtree(snaps)
        r = subprocess.run(snapshot_cmd(tmp_path, snaps, cfg, out, "--drill-step", "0", "--hub", f"file://{store}",
                                        *extra), env=env, capture_output=True, text=True, timeout=lib.T(300))
        assert r.returncode == rc, r.stdout + r.stderr
        print(f"rerun after SIGKILL and wipe ({store.name}):\n" + "\n".join(
            ln for ln in r.stdout.splitlines() if ln.startswith(("lora: run record", "lora: fetched", "lora: step-",
                                                                 "lora: resumed"))))
        assert "lora: run record fetched from the hub" in r.stdout
        if store == tampered:
            assert "step-000010.age (hub) refused: sha256 does not match the run record; not decrypted" in r.stdout
        assert f"lora: fetched step-{step:06d}.age from the hub" in r.stdout
        assert f"resumed from step {step} " in r.stdout
        assert [x["step"] for x in lib.read_log(keys, out)] == list(range(1, last + 1))
        assert losses(keys, out) == small_baseline[:last]
        # Ended at step 6, the tampered rerun never rewrites step 10: the record keeps its original entry.
        recs = check_snapshots(keys, snaps, {} if store == hub_dir else {bad: rec["checkpoints"][bad]["sha256"]})
        final = run_record(keys, out)
        assert [s["exit"] for s in final["sessions"]] == [None, rc]
        assert recs[-1]["sessions"][-1]["exit"] == rc and recs[-1]["checkpoints"] == final["checkpoints"]
        assert not [p for p in out.rglob("*") if p.is_file() and p.suffix != ".age"]


# --- the image interpreter pin on a hub-only resume --------------------------------------------------------------
# crypto.image_mismatch reads the node's commands.log, which a new node does not have: the run record, which the hub
# holds, names the image interpreter, and lora.load_record holds a resume to it (exit 9 before any checkpoint is
# decrypted).

IMAGE_ENV = {"BELLA_IMAGE_NAME": "/usr/bin/python3.11", "BELLA_IMAGE_REALPATH": "/usr/bin/python3.11",
             "BELLA_IMAGE_VERSION": "3.11.9", "BELLA_IMAGE_SHA256": hashlib.sha256(b"image python").hexdigest()}
IMAGE = {"name": "/usr/bin/python3.11", "realpath": "/usr/bin/python3.11", "version": "3.11.9",
         "sha256": IMAGE_ENV["BELLA_IMAGE_SHA256"]}

# lora.main with every checkpoint decryption printed, so a refusal can be shown to have decrypted none.
DECRYPT_WATCH_DRIVER = r"""
import sys
sys.path.insert(0, sys.argv[1])
import crypto, lora
base = crypto.Vault.load_torch

def load_torch(self, rel):
    print(f"test: decrypted {getattr(rel, 'name', rel)}", flush=True)
    return base(self, rel)

crypto.Vault.load_torch = load_torch
sys.exit(lora.main(sys.argv[2:]))
"""


@pytest.fixture(scope="module")
def image_hub(tmp_path_factory):
    """A run on IMAGE SIGKILLed once step 10's checkpoint and the record after it are on the hub: (keys, config, hub
    dir). Each test resumes from its own copy on a wiped node."""
    import shutil

    root = tmp_path_factory.mktemp("image-hub")
    shm = lib.new_shm()
    keys = lib.make_keys(root / "run", shm, "img")
    cfg, out, hub_dir = small_config(root / "small.toml"), root / "out", root / "hub"
    live = lib.Live(cfg_cmd(cfg, out, "--drill-step", "0", "--throttle", "0.3", "--hub", f"file://{hub_dir}"),
                    lib.make_env(keys, **IMAGE_ENV))
    try:
        live.wait_for(r"hub: uploaded record\.json\.age \(newest step-000010\.age\)")
        live.proc.send_signal(signal.SIGKILL)
        assert live.finish() == -signal.SIGKILL
        yield keys, cfg, hub_dir
    finally:
        shutil.rmtree(shm, ignore_errors=True)


def resume_from_hub(image_hub, tmp_path, env_over, edit_record=None):
    """A new node: nothing local, the hub copy only, the run's image env with `env_over` applied. Ends one step after
    the resume (a 0-min chunk)."""
    import shutil

    keys, cfg, hub_dir = image_hub
    store, out = tmp_path / "hub", tmp_path / "out"
    shutil.copytree(hub_dir, store)
    if edit_record is not None:
        rec = json.loads(keys.decrypt(store / HUB_PREFIX / "record.json.age"))
        edit_record(rec)
        keys.vault(store / HUB_PREFIX).write_text("record.json.age", json.dumps(rec))
    for p in keys.shm.iterdir():
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    driver = tmp_path / "decrypt_watch_driver.py"
    driver.write_text(DECRYPT_WATCH_DRIVER)
    env = lib.make_env(keys, **{**IMAGE_ENV, **env_over})
    r = subprocess.run([sys.executable, str(driver), str(lib.BELLA),
                        *cfg_cmd(cfg, out, "--drill-step", "0", "--max-minutes", "0", "--hub", f"file://{store}")[2:]],
                       env=env, capture_output=True, text=True, timeout=lib.T(300))
    print(f"resume ({env_over or 'same image'}): exit {r.returncode}\n" + "\n".join(
        ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith(("lora: ", "test: "))))
    return r, keys, out


def test_hub_resume_on_the_same_image_resumes(image_hub, tmp_path):
    keys, _, hub_dir = image_hub
    rec = json.loads(keys.decrypt(hub_dir / HUB_PREFIX / "record.json.age"))
    assert rec["image"] == IMAGE and "step-000010.age" in rec["checkpoints"]
    r, keys, out = resume_from_hub(image_hub, tmp_path, {})
    assert r.returncode == 75, r.stdout + r.stderr
    assert "lora: run record fetched from the hub" in r.stdout and "resumed from step 10 " in r.stdout
    assert "test: decrypted step-000010.age" in r.stdout and "refuse:resume-image" not in r.stdout + r.stderr
    assert run_record(keys, out)["image"] == IMAGE


@pytest.mark.parametrize("var,val", [("BELLA_IMAGE_SHA256", hashlib.sha256(b"another binary").hexdigest()),
                                     ("BELLA_IMAGE_VERSION", "3.11.10")])
def test_hub_resume_on_another_image_exits_9_before_any_decrypt(image_hub, tmp_path, var, val):
    r, keys, out = resume_from_hub(image_hub, tmp_path, {var: val})
    assert r.returncode == 9, r.stdout + r.stderr
    assert "lora: run record fetched from the hub" in r.stdout
    refusal = [ln for ln in r.stderr.splitlines() if "(refuse:resume-image)" in ln]
    assert len(refusal) == 1, r.stderr
    was, now = refusal[0].split("was ", 1)[1].split(", now ", 1)
    assert IMAGE_ENV[var] in was and val in now and val not in was
    assert "test: decrypted" not in r.stdout and "resumed from" not in r.stdout
    assert not list((out / "ckpt").glob("*step-*"))


def test_hub_resume_of_a_record_without_image_resumes_and_records_it(image_hub, tmp_path):
    r, keys, out = resume_from_hub(image_hub, tmp_path, {}, edit_record=lambda rec: rec.pop("image", None))
    assert r.returncode == 75, r.stdout + r.stderr
    assert ("lora: run record names no image interpreter (predates the image pin); resume not held to one"
            in r.stdout)
    assert "resumed from step 10 " in r.stdout and "test: decrypted step-000010.age" in r.stdout
    assert run_record(keys, out)["image"] == IMAGE

def test_resume_keeps_earlier_nondeterministic_ops_with_zero_steps(keys, tmp_path):
    """An op a CUDA session recorded stays in the run record after a later session, here one that
    resumes at the last step and trains none."""
    cfg, out, env = small_config(tmp_path / "small.toml"), tmp_path / "out", lib.make_env(keys)
    assert run_cfg(env, cfg, out, "--drill-step", "0").returncode == 0
    rec = run_record(keys, out)
    assert rec["determinism"]["nondeterministic_ops"] == []
    op = "index_add_cuda_ does not have a deterministic implementation"
    rec["determinism"]["nondeterministic_ops"] = [op]
    keys.vault(out).write_text("record.json.age", json.dumps(rec))
    r = run_cfg(env, cfg, out, "--drill-step", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"resumed from step {SMALL_STEPS} " in r.stdout and "lora: step " not in r.stdout
    rec = run_record(keys, out)
    assert len(rec["sessions"]) == 2 and len(lib.read_log(keys, out)) == SMALL_STEPS
    assert rec["determinism"]["nondeterministic_ops"] == [op] and not rec["determinism"]["warn_only"]
    assert "earlier session of this run recorded ops" in rec["determinism"]["label"]


# lora.main on a node that has a GPU: CUDA reads as present while lora decides its determinism mode (torch's own
# optimizer code would try a real device otherwise); the dry run trains on the CPU either way.
GPU_NODE_DRIVER = r"""
import sys
sys.path.insert(0, sys.argv[1])
import torch
import lora

def on_gpu_node(f):
    def g(*a, **k):
        avail, seed = torch.cuda.is_available, torch.cuda.manual_seed_all
        torch.cuda.is_available, torch.cuda.manual_seed_all = (lambda: True), (lambda s: None)
        try:
            return f(*a, **k)
        finally:
            torch.cuda.is_available, torch.cuda.manual_seed_all = avail, seed
    return g

for name in ("setup_determinism", "bind_determinism"):
    if hasattr(lora, name):
        setattr(lora, name, on_gpu_node(getattr(lora, name)))
sys.exit(lora.main(sys.argv[2:]))
"""


def test_dry_run_on_a_gpu_node_records_the_cpu_it_trained_on(keys, tmp_path):
    """warn_only and the label follow the device the run trains on, not torch.cuda.is_available()."""
    driver = tmp_path / "gpu_node_driver.py"
    driver.write_text(GPU_NODE_DRIVER)
    cfg, out, env = small_config(tmp_path / "small.toml"), tmp_path / "out", lib.make_env(keys)
    r = subprocess.run([sys.executable, str(driver), str(lib.BELLA), *cfg_cmd(cfg, out, "--drill-step", "0",
                                                                             "--max-minutes", "0")[2:]],
                       env=env, capture_output=True, text=True, timeout=lib.T(300))
    assert r.returncode == 75, r.stdout + r.stderr
    det = run_record(keys, out)["determinism"]
    assert det["deterministic_algorithms"] and not det["warn_only"], det
    assert det["label"] == "bitwise resume measured on CPU" and det["nondeterministic_ops"] == []
