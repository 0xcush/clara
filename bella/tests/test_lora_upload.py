"""lora.py's checkpoint uploads: bounded, retried attempts and the final checkpoint at exit (testbed, Nov 2026,
sft-qwen3-5-9b-gov-v3: 312 of 312 steps, exit 0, 25 of 26 checkpoints local-only, the final one among them, and the
adapter lost with the session).

The Uploader tests drive the class against an in-process fake store with the retry schedules shortened. The job
tests run lora.py's dry run against a file store wrapped by a driver that refuses chosen names with a 503."""

import json
import subprocess
import sys
import threading
import time
import types

import pytest

import bella_testlib as lib
import heartbeat
import hub
import lora

SHIPPED = lib.BELLA / "jobs" / "lora-gemma-2-2b-dolly.toml"
STEPS = 4  # 80 records: 8 held out, 72 // (4 x 4)
PREFIX = "runs/lora-gemma-2-2b-dolly/"


class Status(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"status {code}")
        self.response = types.SimpleNamespace(status_code=code, headers={})


class FakeStore:
    """Answers each upload from `script` (one entry per call, then the last one forever): "ok", "hang" (blocks until
    released), or an exception to raise. Records every call."""

    def __init__(self, script):
        self.script, self.calls, self.held = list(script), [], {}
        self.release = threading.Event()

    def upload(self, path, path_in_repo):
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        self.calls.append((path_in_repo, step if isinstance(step, str) else type(step).__name__))
        if step == "hang":
            self.release.wait(30)
            return
        if isinstance(step, BaseException):
            raise step
        self.held[path_in_repo] = path.read_bytes()


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(hub, "UPLOAD_RETRY", (0.05, 0.05, 0.05))
    monkeypatch.setattr(hub, "FINAL_RETRY", (0.05, 0.05))
    monkeypatch.setattr(hub, "ATTEMPT_FLOOR_S", 1.0)


def checkpoint(tmp_path, step: int):
    p = tmp_path / f"step-{step:06d}.age"
    p.write_bytes(b"x" * 64)
    return p, {"checkpoints": {p.name: {"step": step, "status": "local-only"}}}


@pytest.mark.contract
def test_retry_policy_is_the_eval_jobs():
    import eval_job

    assert (hub.UPLOAD_RETRY, hub.FINAL_RETRY) == (eval_job.UPLOAD_RETRY, eval_job.FINAL_RETRY)
    assert hub.retryable(hub.Stalled(5.0)) and hub.reason(hub.Stalled(5.0)) == "stalled, no answer in 5 s"
    assert round(hub.attempt_bound(482_000_000)) == 175 and hub.attempt_bound(4_096) < 61


@pytest.mark.contract
def test_a_stalled_upload_is_abandoned_after_its_bound_and_retried(tmp_path, fast, capsys):
    p, record = checkpoint(tmp_path, 10)
    store = FakeStore(["hang", "ok"])
    up = lora.Uploader(store, PREFIX, record)
    t0 = time.monotonic()
    up.put(p)
    assert up.drain(10)
    took = time.monotonic() - t0
    store.release.set()
    assert [c[1] for c in store.calls] == ["hang", "ok"]
    assert 1.0 <= took < 5, took
    assert record["checkpoints"][p.name]["status"] == "uploaded" and up.on_hub(p.name)
    out, err = capsys.readouterr()
    line = f"hub: upload of {p.name} failed (stalled, no answer in 1 s), attempt 1 of 4, next in 0.05 s"
    assert line in out and line in err
    assert f"hub: uploaded {p.name}" in out and f"hub: uploaded {p.name}" in err


@pytest.mark.contract
def test_a_store_that_fails_twice_then_accepts_leaves_the_checkpoint_uploaded(tmp_path, fast, capsys):
    p, record = checkpoint(tmp_path, 20)
    store = FakeStore([Status(503), ConnectionError("down"), "ok"])
    up = lora.Uploader(store, PREFIX, record)
    up.put(p)
    assert up.drain(10)
    assert [c[1] for c in store.calls] == ["Status", "ConnectionError", "ok"]
    assert record["checkpoints"][p.name]["status"] == "uploaded"
    assert store.held[PREFIX + p.name] == p.read_bytes()
    _, err = capsys.readouterr()
    assert f"hub: upload of {p.name} failed (503), attempt 1 of 4" in err
    assert f"hub: upload of {p.name} failed (network error, ConnectionError), attempt 2 of 4" in err
    assert "upload skipped" not in err


@pytest.mark.contract
def test_a_refusal_is_not_retried(tmp_path, fast, capsys):
    p, record = checkpoint(tmp_path, 30)
    store = FakeStore([Status(403), "ok"])
    up = lora.Uploader(store, PREFIX, record)
    up.put(p)
    assert up.drain(10)
    assert len(store.calls) == 1 and record["checkpoints"][p.name]["status"] == "local-only"
    assert f"hub: upload skipped (403) for {p.name}" in capsys.readouterr().err


class Full(Exception):
    """Hugging Face's refusal once the private repo is over its storage limit (testbed, Nov 2026: a 400)."""

    def __init__(self) -> None:
        super().__init__("400 Client Error: Private repository storage limit reached")
        self.response = types.SimpleNamespace(status_code=400, headers={}, text="Private repository storage limit "
                                              "reached, please upgrade your plan or free up space.")


FULL_LINE = "refused: repo storage full; checkpoints stay local-only until space is freed"


@pytest.mark.contract
def test_a_full_repo_is_said_once_and_no_upload_is_tried_after_it(tmp_path, fast, capsys):
    """One attempt for the first checkpoint, none for the next ones nor for the final one, which upload_now reports
    with the storage-full label (finish() then exits FINAL_UPLOAD_EXIT)."""
    p, record = checkpoint(tmp_path, 10)
    q, _ = checkpoint(tmp_path, 20)
    final, _ = checkpoint(tmp_path, 30)
    for c in (q, final):
        record["checkpoints"][c.name] = {"step": int(c.stem[5:]), "status": "local-only"}
    store = FakeStore([Full(), "ok"])
    up = lora.Uploader(store, PREFIX, record)
    up.put(p)
    up.put(q)
    assert up.drain(10)
    up.end(time.monotonic() + 10)
    assert up.upload_now(final) == "400 storage-full"
    assert store.calls == [(PREFIX + p.name, "Full")]
    assert {e["status"] for e in record["checkpoints"].values()} == {"local-only"}
    out, err = capsys.readouterr()
    line = f"hub: upload of {p.name} {FULL_LINE}"
    # stderr only: launch.py relays both streams, so the cell shows this progress line once.
    assert FULL_LINE not in out and err.count(FULL_LINE) == 1 and line in err.splitlines()
    assert heartbeat.PROGRESS_RE.fullmatch(line)
    assert f"hub: upload skipped (400 storage-full) for {q.name}" in err
    assert "attempt 1 of" not in err and "limit" not in out + err


@pytest.mark.contract
def test_the_eval_uploads_stop_at_a_full_repo_and_say_so_once(tmp_path, capsys):
    import eval_job

    p, record = checkpoint(tmp_path, 10)
    q, _ = checkpoint(tmp_path, 20)
    record["conditions"] = {}
    store = FakeStore([Full(), "ok"])
    up = eval_job.Uploads(store, PREFIX, record, retry=(0.05,))
    up.put(p)
    assert not up.drain(10)
    assert up.failed == f"{p.name} (400 storage-full)"
    assert not up.upload_now(q)
    assert store.calls == [(PREFIX + p.name, "Full")]
    err = capsys.readouterr().err
    assert err.count(FULL_LINE) == 1 and f"hub: upload of {p.name} {FULL_LINE}" in err.splitlines()
    assert heartbeat.PROGRESS_RE.fullmatch(f"hub: upload of {p.name} {FULL_LINE}")
    assert f"hub: upload of {q.name} failed (400 storage-full); left local-only" in err and "limit" not in err


@pytest.mark.contract
def test_the_end_of_a_run_cuts_a_wait_short_and_the_newest_goes_first(tmp_path, monkeypatch, capsys):
    """A background pass in its 300 s wait when the run ends: the wait is cut, the pass ends on FINAL_RETRY before the
    deadline, and an older queued checkpoint is dropped so the newest is tried next."""
    monkeypatch.setattr(hub, "UPLOAD_RETRY", (300.0,))
    monkeypatch.setattr(hub, "FINAL_RETRY", (0.05,))
    old, record = checkpoint(tmp_path, 10)
    mid, _ = checkpoint(tmp_path, 20)
    new, _ = checkpoint(tmp_path, 30)
    for p in (mid, new):
        record["checkpoints"][p.name] = {"step": int(p.stem[5:]), "status": "local-only"}
    store = FakeStore([Status(503), Status(503), Status(503), "ok"])
    up = lora.Uploader(store, PREFIX, record)
    for p in (old, mid, new):
        up.put(p)
    time.sleep(0.3)
    t0 = time.monotonic()
    up.end(time.monotonic() + 10)
    assert up.drain(10)
    assert time.monotonic() - t0 < 5
    # old: its first attempt, then, woken, one more attempt per FINAL_RETRY wait plus one; new: one attempt.
    assert [c[0] for c in store.calls] == [PREFIX + old.name] * 3 + [PREFIX + new.name]
    assert [record["checkpoints"][p.name]["status"] for p in (old, mid, new)] == ["local-only", "local-only", "uploaded"]
    err = capsys.readouterr().err
    assert f"hub: upload skipped (end of run, a newer checkpoint goes first) for {mid.name}; left local-only" in err


@pytest.mark.contract
def test_with_no_time_left_the_exit_line_keeps_the_last_failure(tmp_path, fast):
    p, record = checkpoint(tmp_path, 40)
    up = lora.Uploader(FakeStore([Status(503)]), PREFIX, record)
    deadline = time.monotonic() + 2.0  # room for three attempts and two waits, with the 1 s margin before each wait
    up.end(deadline)
    assert up.upload_now(p) == "503"
    time.sleep(max(0.0, deadline - time.monotonic()) + 0.1)
    assert up.upload_now(p) == "503; no time left before the exit"
    assert record["checkpoints"][p.name]["status"] == "local-only"


def small_config(dst):
    text = SHIPPED.read_text()
    for key, val in {"records": 80, "every_steps": 2, "interrupt_at_step": 2}.items():
        text = text.replace(next(ln for ln in text.splitlines() if ln.startswith(f"{key} = ")), f"{key} = {val}")
    dst.write_text(text)
    return dst


# lora.main with the file store refusing, with a 503, every upload whose name is in argv[2] (comma-separated; "*" for
# all), and short retry schedules. "full": the first checkpoint lands, then the repo is full (a 400 that says so) and
# every upload after it is refused; each refused attempt prints a `driver:` line on stderr.
DRIVER = r"""
import sys, types
sys.path.insert(0, sys.argv[1])
import hub, lora
hub.UPLOAD_RETRY, hub.FINAL_RETRY = (0.05, 0.05), (0.05, 0.05)
refuse, base = set(sys.argv[2].split(",")) - {""}, hub.DirStore.upload

class Unavailable(Exception):
    response = types.SimpleNamespace(status_code=503, headers={})

class Full(Exception):
    response = types.SimpleNamespace(status_code=400, headers={}, text="Private repository storage limit reached")

calls = []

def upload(self, path, path_in_repo):
    name = path_in_repo.rsplit("/", 1)[-1]
    calls.append(name)
    if "full" in refuse and len([c for c in calls if c.startswith("step-")]) > 1:
        print(f"driver: attempt {len(calls)} {name}", file=sys.stderr)
        raise Full("400")
    if "*" in refuse or name in refuse:
        raise Unavailable("503")
    base(self, path, path_in_repo)

hub.DirStore.upload = upload
sys.exit(lora.main(sys.argv[3:]))
"""


def run_job(keys, tmp_path, refuse: str, *extra):
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER)
    out, store = tmp_path / "out", tmp_path / "hub"
    cmd = [sys.executable, str(driver), str(lib.BELLA), refuse, "--config", str(small_config(tmp_path / "c.toml")),
           "--dry-run", "--out", str(out), "--hub", f"file://{store}", "--drill-step", "0", "--upload-wait", "30",
           *extra]
    r = subprocess.run(cmd, env=lib.make_env(keys), capture_output=True, text=True, timeout=lib.T(300))
    rec = json.loads(keys.decrypt(out / "record.json.age"))
    held = {p.name for p in (store / PREFIX).glob("step-*.age")} if (store / PREFIX).exists() else set()
    return r, rec, held


@pytest.mark.contract
def test_the_happy_path_ends_0_with_every_checkpoint_uploaded(keys, tmp_path):
    r, rec, held = run_job(keys, tmp_path, "")
    assert r.returncode == 0, r.stdout + r.stderr
    final = f"step-{STEPS:06d}.age"
    assert final in rec["checkpoints"] and len(rec["checkpoints"]) >= 2
    assert {e["status"] for e in rec["checkpoints"].values()} == {"uploaded"}
    assert held == set(rec["checkpoints"])
    assert f"hub: uploaded {final}" in r.stderr and "final checkpoint" not in r.stdout + r.stderr
    assert rec["sessions"][-1]["exit"] == 0


@pytest.mark.contract
def test_a_final_checkpoint_the_store_never_accepts_exits_14(keys, tmp_path):
    final = f"step-{STEPS:06d}.age"
    r, rec, held = run_job(keys, tmp_path, final)
    assert r.returncode == lora.FINAL_UPLOAD_EXIT == 14, r.stdout + r.stderr
    line = (f"hub: final checkpoint {final} is not on the hub (503); exit 14 instead of 0, its local copy stands "
            "until the session ends (refuse:lora-upload)")
    assert r.stderr.rstrip().splitlines()[-1] == line, r.stderr
    assert final not in held and rec["checkpoints"][final]["status"] == "local-only"
    others = set(rec["checkpoints"]) - {final}
    assert others and others <= held and {rec["checkpoints"][n]["status"] for n in others} == {"uploaded"}
    assert rec["sessions"][-1]["exit"] == 14
    # finish()'s own pass prints 2 retry lines; the background pass at least 2, more when end() wakes one of its
    # waits and its remaining waits become FINAL_RETRY (testbed, Nov 2026: 5 lines, the contract gate refused).
    assert r.stderr.count(f"hub: upload of {final} failed (503)") >= 4, r.stderr


@pytest.mark.contract
def test_a_chunk_end_whose_checkpoint_never_lands_exits_14_not_75(keys, tmp_path):
    r, rec, held = run_job(keys, tmp_path, "*", "--max-minutes", "0")
    assert r.returncode == 14, r.stdout + r.stderr
    assert "chunk of 0 min done at step 1" in r.stdout
    assert "hub: final checkpoint step-000001.age is not on the hub (503); exit 14 instead of 75" in r.stderr
    assert not held and rec["sessions"][-1]["exit"] == 14


@pytest.mark.contract
def test_a_job_whose_repo_fills_up_says_so_once_and_exits_14(keys, tmp_path):
    final = f"step-{STEPS:06d}.age"
    r, rec, held = run_job(keys, tmp_path, "full")
    assert r.returncode == lora.FINAL_UPLOAD_EXIT == 14, r.stdout + r.stderr
    assert r.stderr.count(FULL_LINE) == 1 and r.stderr.count("driver: attempt") == 1, r.stderr
    said = next(ln for ln in r.stderr.splitlines() if FULL_LINE in ln)
    assert FULL_LINE not in r.stdout and heartbeat.PROGRESS_RE.fullmatch(said), said
    line = (f"hub: final checkpoint {final} is not on the hub (400 storage-full); exit 14 instead of 0, its local copy "
            "stands until the session ends (refuse:lora-upload)")
    assert r.stderr.rstrip().splitlines()[-1] == line, r.stderr
    assert len(held) == 1 and final not in held
    assert rec["checkpoints"][final]["status"] == "local-only" and rec["sessions"][-1]["exit"] == 14
    assert "failed (400" not in r.stderr and "limit" not in r.stdout + r.stderr
