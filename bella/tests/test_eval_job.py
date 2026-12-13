"""The governance eval job (eval_job.py) on CPU: the tiny random Gemma-2 of lora.py's dry runs, training/'s fixture
snapshot and the six held-out items its build writes there (2 per split), offline.

Not contract tests: the dry run builds its items from training/tests/fixtures, which only a checkout holds. Paths
outside bella/ are resolved inside the tests, so collecting this file in a cut (the node's suite) imports nothing
that is not there."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
from pyrage import x25519

import bella_testlib as lib
import crypto
import eval_job
from crypto import Vault

BELLA = lib.BELLA
CONFIG = BELLA / "jobs" / "eval-gemma-4-e4b-gov.toml"
# The drills run under throwaway keys: the real job name is bound to its committed recipient (keys/jobs/), which
# crypto.Vault holds a job identity to, so they take a job name that has none.
JOB = "eval-drill"
HUB_JOB = "eval-gemma-4-e4b-gov"  # the config's [job] name: the store's runs/<job>/
CONDITIONS = ["closed-book-base", "tools-base", "tools-base-k9", "tools-lora"]
SPLITS = ["test-template", "test-country", "test-year"]


def checkout_only() -> None:
    if lib.shipped(BELLA) or not (BELLA.parent / "training" / "tests" / "fixtures").is_dir():
        pytest.skip("needs a checkout: the dry run builds its items from training/tests/fixtures")


# Each leg below is a fresh interpreter and eval_job sets sys.dont_write_bytecode, so without a cache every leg compiled
# torch, transformers and jsonschema from source (uv installs no .pyc): about a third of a leg. One warm-up process
# loads what a dry run loads (the heavy packages first, while bytecode may still be written; then the harness, the tiny
# model, its adapter and a generate) and caches the rest by hand, in a PYTHONPYCACHEPREFIX tree outside the repo that
# every leg reads. Bytecode only: nothing a leg writes, prints or returns depends on it, and a failed warm-up only
# leaves the legs slower.
WARM_DRIVER = r"""
import importlib.util, os, py_compile, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import torch, transformers, peft, jsonschema, huggingface_hub
import transformers.models.auto.modeling_auto, transformers.models.gemma2.modeling_gemma2, transformers.generation.utils
import eval_job
try:
    sft = eval_job.sft_config(eval_job.load_config(Path(sys.argv[2]), dry=True))
    eval_job.import_harness(*eval_job.harness_root(True))
    peft_model = eval_job.lora_wrap(eval_job.dry_base(sft), sft, True)
    with torch.no_grad():
        peft_model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=2, do_sample=False,
                            pad_token_id=eval_job.DryTokenizer.eos_token_id)
    eval_job.merge_adapter(peft_model)
finally:
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if isinstance(f, str) and f.endswith(".py") and not os.path.exists(importlib.util.cache_from_source(f)):
            try:
                py_compile.compile(f, cfile=importlib.util.cache_from_source(f), doraise=True)
            except (OSError, py_compile.PyCompileError):
                pass
"""
PYCACHE: dict[str, str] = {}


@pytest.fixture(scope="module")
def pycache(tmp_path_factory):
    checkout_only()
    tmp = tmp_path_factory.mktemp("pycache")
    shm = lib.new_shm()
    try:
        keys = lib.make_keys(tmp / "run", shm, job=JOB)
        env = lib.make_env(keys) | {"PYTHONPYCACHEPREFIX": str(tmp / "pyc")}
        subprocess.run([sys.executable, "-c", WARM_DRIVER, str(BELLA), str(CONFIG)], env=env, capture_output=True,
                       text=True, timeout=lib.T(600))
    finally:
        shutil.rmtree(shm, ignore_errors=True)
    PYCACHE["PYTHONPYCACHEPREFIX"] = str(tmp / "pyc")
    yield
    PYCACHE.clear()


def job_env(keys, **extra: str) -> dict:
    return lib.make_env(keys, **extra) | PYCACHE


@pytest.fixture
def keys(tmp_path):
    checkout_only()
    shm = lib.new_shm()
    try:
        yield lib.make_keys(tmp_path / "run", shm, job=JOB)
    finally:
        shutil.rmtree(shm, ignore_errors=True)


class Leg(NamedTuple):
    """One eval_job process; cmd, env and timeout are fixed on the main thread, so a pool thread only runs it."""

    cmd: list[str]
    env: dict
    timeout: float

    def run(self) -> subprocess.CompletedProcess:
        return subprocess.run(self.cmd, env=self.env, capture_output=True, text=True, timeout=self.timeout)


def eval_leg(keys, out: Path, *extra: str, config: Path = CONFIG, timeout: float = 600) -> Leg:
    cmd = [sys.executable, str(BELLA / "eval_job.py"), "--config", str(config), "--dry-run", "--out", str(out), *extra]
    return Leg(cmd, job_env(keys), lib.T(timeout))


# --- drills started ahead --------------------------------------------------------------------------------------------
# No drill depends on what another test does. The `ahead` fixture starts the legs of every drill collected in this run,
# in file order, on a small thread pool, each under a root and tmpfs of its own: a lone run, or a drill's legs with the
# checks its test made between them. The test takes the result and asserts on it; a leg that writes through a Vault
# (whose scratch follows os.environ, which node_env patches) stays in its test. A leg's directories belong to the one
# test that takes it, except full_run's and bare_killed's, which no test writes to.
AHEAD_WORKERS = 4  # beside the main thread: ~450 MB a leg, ~2.4 GB with pytest, under a 3G memory limit
AHEAD_THREAD = "eval-ahead"
AHEAD: list[tuple[tuple[str, ...], Callable]] = []


def ahead_of(*tests: str) -> Callable:
    """Registers a prep (run on the main thread) that starts the legs `tests` read with Ahead.start."""
    def register(prep: Callable) -> Callable:
        AHEAD.append((tests, prep))
        return prep
    return register


class Ahead:
    def __init__(self, base: Path) -> None:
        self.base, self.shms = base, []
        self.pool = ThreadPoolExecutor(AHEAD_WORKERS, thread_name_prefix=AHEAD_THREAD)
        self.legs: dict[str, tuple[dict, Future]] = {}
        self.lock, self._reference = threading.Lock(), None

    def keys(self, name: str):
        shm = lib.new_shm()
        self.shms.append(shm)
        return lib.make_keys(self.base / name / "run", shm, job=JOB)

    def start(self, name: str, keys, run: Callable, **info) -> None:
        """run() on the pool; take(name) is keys, out (keys.root / "out"), info and what run() returned: r, or the
        fields of the SimpleNamespace a drill returns. A drill runs only legs whose env was fixed on the main thread,
        and asserts as its test did between them: take() raises what it raised."""
        self.legs[name] = ({"keys": keys, "out": keys.root / "out", **info}, self.pool.submit(run))

    def take(self, name: str) -> SimpleNamespace:
        info, fut = self.legs[name]
        got = fut.result()
        return SimpleNamespace(**info, **(vars(got) if isinstance(got, SimpleNamespace) else {"r": got}))

    def reference(self) -> dict[str, list[dict]]:
        """The reference fixture's rows, for a drill: full-run is started before every drill that waits on it."""
        with self.lock:
            if self._reference is None:
                full = self.take("full-run")
                assert full.r.returncode == 0, full.r.stdout[-2000:] + full.r.stderr[-2000:]
                self._reference = transcripts(full.keys, full.out)
            return self._reference

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
        for shm in self.shms:
            shutil.rmtree(shm, ignore_errors=True)


@pytest.fixture(scope="module")
def ahead(request, tmp_path_factory, pycache):
    checkout_only()
    wanted = {getattr(it, "originalname", it.name) for it in request.session.items
              if getattr(it, "module", None) is request.module}
    a = Ahead(tmp_path_factory.mktemp("ahead"))
    try:
        for tests, prep in AHEAD:
            if wanted & set(tests):
                prep(a)
        yield a
    finally:
        a.close()


def rows_of(keys, path: Path) -> list[dict]:
    return [json.loads(ln) for ln in keys.decrypt(path).decode().splitlines() if ln.strip()]


def every_file(*roots: Path) -> list[Path]:
    return [p for r in roots for p in r.rglob("*") if p.is_file() and not p.is_symlink()]


def small_config(dst_dir: Path, every: int = 2) -> Path:
    """The shipped config with a part every `every` items. The SFT config is looked up beside eval_job, as in the
    bundle."""
    path = dst_dir / "eval-small.toml"
    path.write_text(CONFIG.read_text().replace("checkpoint_items = 25", f"checkpoint_items = {every}"))
    return path


def transcripts(keys, out: Path) -> dict[str, list[dict]]:
    return {c: rows_of(keys, out / f"transcript-{c}.jsonl.age")[1:] for c in CONDITIONS}


# full_run is read by these and by every test that asks for `reference`.
@ahead_of("test_dry_run_completes_all_four_conditions_and_every_output_is_age",
          "test_after_a_run_no_plaintext_adapter_is_left_anywhere",
          "test_shot_pool_rows_of_unscored_families_are_dropped_counted_and_change_no_shot",
          "test_a_kill_between_two_parts_resumes_to_the_rows_of_an_uninterrupted_run",
          "test_a_part_the_store_400s_three_times_lands_on_the_fourth_attempt_and_the_run_ends_0",
          "test_a_slow_store_does_not_hold_up_the_items",
          "test_a_part_the_store_refuses_forever_is_skipped_and_every_other_file_lands",
          "test_a_transcript_ciphertext_the_store_refuses_is_encrypted_again_and_lands",
          "test_a_kill_after_a_skipped_part_resumes_from_the_hub_with_nothing_local",
          "test_a_sigkill_after_a_part_upload_resumes_from_the_hub_with_nothing_local")
def _ahead_full_run(a: Ahead) -> None:
    keys = a.keys("full-run")
    a.start("full-run", keys, eval_leg(keys, keys.root / "out").run)


@pytest.fixture(scope="module")
def full_run(ahead):
    """One uninterrupted dry run with no store: keys, out and its CompletedProcess r. Shared by the tests that assert
    on it, so nothing writes under its root or tmpfs."""
    return ahead.take("full-run")


@pytest.fixture(scope="module")
def reference(ahead):
    """The transcript rows of one uninterrupted dry run with no store: what every interrupted run must end with."""
    return ahead.reference()


def bare_config(dst: Path) -> Path:
    """The shipped config under the drill's job name."""
    path = dst / "eval-bare.toml"
    path.write_text(CONFIG.read_text().replace('name = "eval-gemma-4-e4b-gov"', f'name = "{JOB}"', 1))
    return path


@ahead_of("test_resume_keeps_finished_work_when_a_later_condition_gains_sdpa",
          "test_changing_max_new_tokens_still_refuses_a_fingerprint_mismatch",
          "test_changing_snapshot_seed_still_refuses_a_fingerprint_mismatch")
def _ahead_bare_killed(a: Ahead) -> None:
    keys = a.keys("bare-killed")
    a.start("bare-killed", keys, eval_leg(keys, keys.root / "out", "--kill-after-items", "12",
                                          config=bare_config(keys.root)).run)


@pytest.fixture(scope="module")
def bare_killed(ahead):
    """bare_config SIGTERMed after item 12, closed-book-base and tools-base complete: the record and parts a later
    config resumes or is refused against. Read only; each test takes its own copy (bare_stopped)."""
    return ahead.take("bare-killed")


def bare_copy(killed, root: Path, shm: Path):
    """Keys with bare_killed's identities under a root and tmpfs of their own, with root / "eval-bare.toml"; the
    killed session's output dir goes to root / "out" once it is there (copy_killed)."""
    keys = dataclasses.replace(killed.keys, root=root, shm=shm)
    keys.root.mkdir(parents=True, exist_ok=True)
    bare_config(keys.root)
    return keys


def copy_killed(killed, keys) -> None:
    r = killed.r
    assert r.returncode == eval_job.SIGNAL_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
    shutil.copytree(killed.out, keys.root / "out")


@pytest.fixture
def bare_stopped(bare_killed, tmp_path):
    """bare_killed copied under a root and tmpfs of this test's own, with the same identities: keys.root / "out" as
    the killed session left it, keys.root / "eval-bare.toml"."""
    shm = lib.new_shm()
    try:
        keys = bare_copy(bare_killed, tmp_path / "run", shm)
        copy_killed(bare_killed, keys)
        yield keys
    finally:
        shutil.rmtree(shm, ignore_errors=True)


def start_on_bare_stopped(a: Ahead, name: str, config: Callable[[Path], Path]) -> None:
    """bare_stopped as a drill: once bare-killed is done, a run under config(root) on a copy of its output."""
    shm = lib.new_shm()
    a.shms.append(shm)
    killed_info, killed = a.legs["bare-killed"]
    keys = bare_copy(SimpleNamespace(**killed_info), a.base / name / "run", shm)
    leg = eval_leg(keys, keys.root / "out", config=config(keys.root))

    def drill() -> SimpleNamespace:
        copy_killed(SimpleNamespace(**killed_info, r=killed.result()), keys)
        return SimpleNamespace(r=leg.run())
    a.start(name, keys, drill)


# eval_job.main with lora.open_store handing it a DirStore at argv[2] that sleeps argv[3] s per upload and fails the
# file named argv[4] the first argv[6] times it is tried (-1: every time; -2: every time its bytes are the first
# ciphertext tried under that name, by sha256) with argv[5]: "network" (a ConnectionError) or an HTTP status, whose
# response carries X-Error-Code BadRequest. Every upload that lands is also copied to <argv[2]>-uploads/NNNN-<name>, in
# the order they landed. The retry waits pass at once (with EVAL_DRILL_REAL_PAUSE set, the waits a pass of a part or
# transcript makes before the end's drain are real); a slow store's are real.
STORE_DRIVER = r"""
import hashlib, os, shutil, sys, time, types
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import eval_job, hub, lora
root, delay, fail, mode, times = Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6])
seen = root.parent / (root.name + "-uploads")
seen.mkdir(parents=True, exist_ok=True)
tries, refused_sha = [0], []

class Status(Exception):
    def __init__(self, code):
        super().__init__(f"{code} detail that must not be logged")
        self.response = types.SimpleNamespace(status_code=code, headers={"X-Error-Code": "BadRequest"})

class Store(hub.DirStore):
    def upload(self, path, path_in_repo):
        name = Path(path_in_repo).name
        if fail and name == fail:
            tries[0] += 1
            if times == -2:
                sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                refused_sha[:] = refused_sha or [sha]
                refuse = sha == refused_sha[0]
            else:
                refuse = times < 0 or tries[0] <= times
            if refuse:
                raise ConnectionError("fake hub down") if mode == "network" else Status(int(mode))
        time.sleep(delay)
        super().upload(path, path_in_repo)
        shutil.copyfile(path, seen / f"{len(list(seen.iterdir())):04d}-{name}")

real_sleep = time.sleep
time.sleep = lambda s: None if s in (*eval_job.UPLOAD_RETRY, *eval_job.FINAL_RETRY) else real_sleep(s)
if not os.environ.get("EVAL_DRILL_REAL_PAUSE"):
    eval_job.pause = lambda wake, s: wake.is_set()
lora.open_store = lambda args, cfg, token: Store(root)
sys.exit(eval_job.main(sys.argv[7:]))
"""


def store_leg(keys, out: Path, store: Path, config: Path, *extra: str, delay: float = 0.0, fail: str = "",
              mode: str = "network", times: int = -1, timeout: float = 600, real_pause: bool = False) -> Leg:
    cmd = [sys.executable, "-c", STORE_DRIVER, str(BELLA), str(store), str(delay), fail, mode, str(times),
           "--config", str(config), "--dry-run", "--out", str(out), *extra]
    env = job_env(keys) | ({"EVAL_DRILL_REAL_PAUSE": "1"} if real_pause else {})
    return Leg(cmd, env, lib.T(timeout))


def run_store(keys, out: Path, store: Path, config: Path, *extra: str, **kw) -> subprocess.CompletedProcess:
    return store_leg(keys, out, store, config, *extra, **kw).run()


def upload_order(store: Path) -> list[Path]:
    return sorted((store.parent / (store.name + "-uploads")).iterdir())


# --- config ----------------------------------------------------------------------------------------------------------

ITEMS_REV = "500f2998db272d659fdbac34b64c387b94d047f5"
SPLIT_SHA = {"test-template": "76a941cc46cf732853a6aa57e320331e5c9f4ff88d46041ba56051696876352d",
             "test-country": "6362c3de235a7eb2126a44a5bbb72ded4b5aaeb1f969dbb55cb2113371ba859d",
             "test-year": "e2c0c4c9a3da730d9dd94c1f45676af90ab2ef322b7ba54de78334ec93faff1f"}
ADAPTER = (312, "84494af531d5357d5c117210ef5d7b3ce11da555d9f9ee35b78e7ba29eeb7cf6")
SHOTS = {"file": "data/gov-sft-v1/train.jsonl",
         "sha256": "0abf98806042ef50533f8c5f2d92e5ebce3f94e893c40993eb3745c917773385",
         "revision": "2c6de87b9250109dd49144d06219c81a3df089c1"}
TODO_KEYS = (["adapter.step", "adapter.sha256", "items.revision"]
             + [f"items.split.{s}.{f}" for s in SPLITS for f in ("file", "sha256")])


def unfilled(dst: Path) -> Path:
    """The shipped config with its maintainer values put back to TODO-maintainer, as it was before the upload."""
    text = CONFIG.read_text()
    pins = [f"step = {ADAPTER[0]}", f'sha256 = "{ADAPTER[1]}"', f'revision = "{ITEMS_REV}"'] + \
        [ln for s in SPLITS for ln in (f'file = "data/gov-sft-v1/{s}.jsonl"', f'sha256 = "{SPLIT_SHA[s]}"')]
    for pin in pins:
        key = pin.split(" = ", 1)[0]
        text, n = re.subn(rf"(?m)^{re.escape(pin)}$", f'{key} = "{eval_job.TODO}"', text)
        assert n == 1, pin
    dst.write_text(text)
    return dst


def test_shipped_config_validates_with_the_pinned_values():
    raw = tomllib.loads(CONFIG.read_text())
    assert eval_job.validate(raw) == [] and eval_job.validate(raw, dry=True) == []
    assert eval_job.TODO not in CONFIG.read_text()
    cfg = eval_job.load_config(CONFIG)
    assert (cfg["adapter"]["step"], cfg["adapter"]["sha256"]) == ADAPTER
    assert cfg["items"]["id"] == "futuros/clara" and cfg["items"]["revision"] == ITEMS_REV
    assert cfg["items"]["split"] == {s: {"file": f"data/gov-sft-v1/{s}.jsonl", "sha256": SPLIT_SHA[s]}
                                     for s in SPLITS}
    assert cfg["items"]["shots"] == SHOTS


def test_a_config_with_todo_fields_is_refused_by_name(tmp_path):
    path = unfilled(tmp_path / CONFIG.name)
    raw = tomllib.loads(path.read_text())
    assert set(eval_job.validate(raw)) == {f"{k} is {eval_job.TODO}: the maintainer fills it" for k in TODO_KEYS}
    assert eval_job.validate(raw, dry=True) == []
    with pytest.raises(eval_job.ConfigError, match="TODO-maintainer"):
        eval_job.load_config(path)


def test_shipped_config_runs_the_four_conditions_on_the_sft_base_and_held_out_splits():
    cfg = eval_job.load_config(CONFIG, dry=True)
    assert [(c["name"], c["tools"], c["adapter"], c.get("shots")) for c in cfg["eval"]["condition"]] == \
        [("closed-book-base", False, False, None), ("tools-base", True, False, None),
         ("tools-base-k9", True, False, 9), ("tools-lora", True, True, None)]
    assert list(cfg["items"]["split"]) == SPLITS and cfg["eval"]["max_turns"] == 6
    sft = eval_job.sft_config(cfg)
    assert sft["model"]["revision"] == cfg["model"]["revision"] and sft["job"]["name"] == cfg["adapter"]["run"]
    assert eval_job.is_eval_config(CONFIG) and not eval_job.is_eval_config(BELLA / "jobs" / cfg["adapter"]["config"])


CONFIG_12B = BELLA / "jobs" / "eval-gemma-4-12b-gov.toml"
ADAPTER_12B = (312, "da7c29f51ce1d4ec7f2de4651f6a3110f0a4bc664b2080d071f84a4084e64f97")
EVAL_CONFIGS = [CONFIG, CONFIG_12B]


@pytest.mark.parametrize("path", EVAL_CONFIGS, ids=lambda p: p.stem)
def test_every_eval_config_validates_and_names_its_own_sft_run_on_its_base(path):
    raw = tomllib.loads(path.read_text())
    assert eval_job.validate(raw) == [] and eval_job.validate(raw, dry=True) == []
    assert eval_job.TODO not in path.read_text() and eval_job.is_eval_config(path)
    cfg = eval_job.load_config(path)
    assert cfg["job"]["name"] == path.stem and cfg["job"]["allowed_models"] == [cfg["model"]["id"]]
    assert cfg["job"]["bound_recipient"] is True
    sft = eval_job.sft_config(cfg)
    assert sft["job"]["name"] == cfg["adapter"]["run"]
    assert (sft["model"]["id"], sft["model"]["revision"]) == (cfg["model"]["id"], cfg["model"]["revision"])


SNAP_REV = "3a6b8383157266602739d5be5bc6ec6c78ef80bf"
# [snapshot] transport only: omitted from the fingerprint (every restored file is held to the manifest sha256).
SNAP_TRANSPORT = ("source", "prefix", "revision")
# Both shipped configs restore the snapshot from the hub pin; the urls form is what they said before the WB outage.
REPO_LINES = f'\nsource = "repo"\nprefix = "gov-snapshot-v1"\nrevision = "{SNAP_REV}"\n'
URLS_LINE = '\nsource = "urls"\n'


def urls_form(raw: dict) -> dict:
    """raw with [snapshot] switched to source = urls (no prefix, no revision), in place."""
    raw["snapshot"] = {k: v for k, v in raw["snapshot"].items() if k not in SNAP_TRANSPORT} | {"source": "urls"}
    return raw


def test_the_12b_eval_is_the_e4b_eval_on_the_12b_and_its_adapter():
    """Both sizes score the same items: everything but the model, the adapter, the model's chat-template key and the
    12B k9's sdpa attention (CEDIA OOM under eager) is the E4B job's, so the paper's comparison varies the model. Both
    restore the snapshot from the same hub pin (World Bank API outage, 2026-11-12)."""
    e4b, b12 = (tomllib.loads(p.read_text()) for p in EVAL_CONFIGS)
    assert b12["job"]["name"] == "eval-gemma-4-12b-gov" and b12["job"]["allowed_models"] == ["google/gemma-4-12B-it"]
    assert b12["model"] == tomllib.loads((BELLA / "jobs" / "sft-gemma-4-12b-gov.toml").read_text())["model"]
    assert b12["model"]["revision"] == "43c9d014b231474fa7212dbb48a762566c2b255d"
    assert b12["adapter"] == {"config": "sft-gemma-4-12b-gov.toml", "run": "sft-gemma-4-12b-gov",
                              "step": ADAPTER_12B[0], "sha256": ADAPTER_12B[1]}
    assert b12["items"] == e4b["items"]  # the splits, the sample and the shot pool
    assert b12["items"]["shots"] == e4b["items"]["shots"] == SHOTS
    assert b12["items"]["split"] == e4b["items"]["split"]
    assert len(b12["eval"]["condition"]) == len(e4b["eval"]["condition"])
    for a, b in zip(e4b["eval"]["condition"], b12["eval"]["condition"]):
        if b.get("name") == "tools-base-k9":
            assert {k: v for k, v in b.items() if k != "attn_implementation"} == a
            assert b.get("attn_implementation") == "sdpa"
        else:
            assert a == b and "attn_implementation" not in b
    assert b12["eval"]["template_key"] == "gemma-4-12B-it"
    strip = lambda c: {k: v for k, v in c.items() if k != "attn_implementation"}  # noqa: E731
    assert {k: ([{**strip(c)} for c in v] if k == "condition" else v)
            for k, v in b12["eval"].items() if k != "template_key"} == \
        {k: v for k, v in e4b["eval"].items() if k != "template_key"}
    content = lambda s: {k: v for k, v in s.items() if k not in SNAP_TRANSPORT}  # noqa: E731
    assert content(b12["snapshot"]) == content(e4b["snapshot"])
    assert b12["snapshot"]["source"] == "repo" and b12["snapshot"]["prefix"] == "gov-snapshot-v1"
    assert b12["snapshot"]["revision"] == SNAP_REV
    assert e4b["snapshot"] == b12["snapshot"]
    for table in ("checkpoint", "memory", "dry_run"):
        assert b12[table] == e4b[table], table
    assert set(b12) == set(e4b)


def test_both_sft_runs_trained_on_the_build_whose_held_out_splits_are_evaluated():
    """The splits are held out for both sizes only if both adapters trained on the same gov-sft-v1 build."""
    data = [tomllib.loads((BELLA / "jobs" / f"sft-gemma-4-{s}-gov.toml").read_text())["data"] for s in ("e4b", "12b")]
    assert data[0] == data[1]
    assert (data[0]["revision"], data[0]["sha256"]) == ("77a450e39d85fc6cc49ba2602f0e850968530477",
                                                        "e7f125f71f4047381bb6180622a3625c83d84a50414ff9a39f915c980e8582ea")


def test_each_eval_jobs_recipient_is_its_sft_jobs_own_line():
    """The adapter ciphertext is addressed to the operator host and the SFT job's recipient: the eval job holds that identity,
    so it opens the checkpoint without re-addressing (TESTBED.md, "Eval job")."""
    keys = BELLA / "keys" / "jobs"
    for path in EVAL_CONFIGS:
        run = tomllib.loads(path.read_text())["adapter"]["run"]
        assert (keys / f"{path.stem}.recipient").read_bytes() == (keys / f"{run}.recipient").read_bytes(), path.stem
    assert (keys / "eval-gemma-4-12b-gov.recipient").read_bytes() == (keys / "sft-gemma-4-12b-gov.recipient").read_bytes()


@pytest.mark.parametrize("path", EVAL_CONFIGS, ids=lambda p: p.stem)
def test_each_eval_configs_template_key_is_pinned_for_its_model_at_its_revision(path):
    pins = BELLA.parent / "training" / "sources" / "gemma4_it.json"
    if not pins.is_file():
        pytest.skip("needs a checkout: training/sources/gemma4_it.json sits in the cut's evalpack/ only")
    cfg = tomllib.loads(path.read_text())
    models = {m["key"]: m for m in json.loads(pins.read_text())["models"]}
    pin = models[cfg["eval"]["template_key"]]
    assert (pin["repo"], pin["revision"]) == (cfg["model"]["id"], cfg["model"]["revision"])


def test_the_12b_eval_is_sized_as_inference_on_its_bf16_weights_under_the_a100():
    """a100_check sizes an eval job as its safetensors bytes plus EVAL_OVERHEAD_GIB: the 12B's must fit the 40 GB A100
    with the gate's headroom, as the 12B SFT (30.6 GB peak in bf16 training) did."""
    import a100_check as pf

    job = pf.job_from_config(CONFIG_12B)
    assert (job.model_id, job.revision, job.hub_repo) == ("google/gemma-4-12B-it",
                                                          "43c9d014b231474fa7212dbb48a762566c2b255d", "futuros/clara")
    assert job.estimate_gib == pf.MODEL_BYTES["google/gemma-4-12B-it"] / pf.GIB + pf.EVAL_OVERHEAD_GIB
    assert job.estimate_gib + job.headroom_gib < min(38.0, job.limit_gib) and job.in_bundle


@pytest.mark.parametrize("edit, why", [
    (lambda r: r["items"]["split"].update({"train": {"file": "a.jsonl", "sha256": "0" * 64}}), "held-out splits only"),
    (lambda r: r["eval"].update(extra=1), "unknown key eval.extra"),
    (lambda r: r["eval"]["condition"].append(dict(r["eval"]["condition"][0])), "each once"),
    (lambda r: r["model"].update(revision="main"), "40-hex"),
    (lambda r: urls_form(r)["snapshot"].update(source="repo"), "snapshot.prefix is required"),
    (lambda r: urls_form(r)["snapshot"].update(revision=SNAP_REV), "snapshot.revision is refused with source urls"),
    (lambda r: r["snapshot"].update(source="repo", prefix="gov-snapshot-v1", revision="main"),
     "snapshot.revision must be a 40-hex"),
    (lambda r: r["eval"]["condition"][3].update(shots=9), "shots with adapter = true is refused"),
    (lambda r: r["eval"]["condition"][2].update(shots=0), "shots must be a positive int"),
    (lambda r: r["eval"]["condition"][2].update(shots=True), "shots must be a positive int"),
    (lambda r: r["eval"]["condition"][2].update(extra=1), "optionally shots"),
    (lambda r: r["eval"]["condition"][2].update(attn_implementation="flash_attention_2"),
     "attn_implementation must be eager or sdpa"),
    (lambda r: r["eval"]["condition"][0].update(attn_implementation=True),
     "attn_implementation must be eager or sdpa"),
    (lambda r: r["model"].update(attn_implementation="flash"), "model.attn_implementation must be eager or sdpa"),
    (lambda r: r["items"].pop("shots"), "needs an [items.shots] pool"),
    (lambda r: r["items"]["shots"].pop("revision"), "exactly file, sha256 and revision"),
    (lambda r: r["items"]["shots"].update(revision="main"), "items.shots.revision must be a 40-hex"),
    (lambda r: r["items"]["shots"].update(sha256="0" * 63), "items.shots.sha256 must be"),
])
def test_config_refusals(edit, why):
    raw = tomllib.loads(CONFIG.read_text())
    edit(raw)
    assert any(why in p for p in eval_job.validate(raw, dry=True)), eval_job.validate(raw, dry=True)


def test_config_accepts_snapshot_revision_with_repo():
    raw = tomllib.loads(CONFIG.read_text())
    raw["snapshot"].update(source="repo", prefix="gov-snapshot-v1", revision=SNAP_REV)
    assert eval_job.validate(raw) == [] and eval_job.validate(raw, dry=True) == []
    raw["snapshot"].pop("revision")
    assert eval_job.validate(raw) == []  # revision is optional with repo; restore falls back to items.revision


def test_config_accepts_eager_and_sdpa_per_condition():
    raw = tomllib.loads(CONFIG.read_text())
    raw["eval"]["condition"][0]["attn_implementation"] = "eager"
    raw["eval"]["condition"][2]["attn_implementation"] = "sdpa"
    assert eval_job.validate(raw) == [] and eval_job.validate(raw, dry=True) == []
    assert eval_job.condition_attn(raw["eval"]["condition"][0], "eager") == "eager"
    assert eval_job.condition_attn(raw["eval"]["condition"][1], "eager") == "eager"
    assert eval_job.condition_attn(raw["eval"]["condition"][2], "eager") == "sdpa"


# --- items -----------------------------------------------------------------------------------------------------------

def item(split: str = "test-year", **kw) -> str:
    return json.dumps({"id": "x", "split": split, "licences": ["CC-BY-4.0"], **kw}) + "\n"


@pytest.mark.parametrize("value", [True, 1, "yes", None])
def test_a_row_flagged_private_refuses_the_file(tmp_path, value):
    f = tmp_path / "test-year.jsonl"
    f.write_text(item() + item(private=value))
    with pytest.raises(eval_job.PrivateItems):
        eval_job.check_rows(f, "test-year", {"CC-BY-4.0"})


def test_rows_must_be_their_held_out_split_with_allowed_licences(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text(item(private=False) + item())
    assert eval_job.check_rows(f, "test-year", {"CC-BY-4.0"}) == 2
    f.write_text(item(split="train"))
    with pytest.raises(eval_job.ConfigError, match="split 'train'"):
        eval_job.check_rows(f, "test-year", {"CC-BY-4.0"})
    f.write_text(item(licences=["proprietary"]))
    with pytest.raises(eval_job.ConfigError, match="licences"):
        eval_job.check_rows(f, "test-year", {"CC-BY-4.0"})


def test_rows_with_no_licences_are_refused_and_the_union_label_is_accepted(tmp_path):
    # The b267343e splits carried licences: [] and were refused on the node; the rebuilt splits label every item with both.
    f = tmp_path / "x.jsonl"
    f.write_text(item(licences=[]))
    with pytest.raises(eval_job.ConfigError, match="licences outside items.allowed_licences"):
        eval_job.check_rows(f, "test-year", {"CC-BY-4.0", "CC-BY-SA-4.0"})
    f.write_text(item(licences=["CC-BY-4.0", "CC-BY-SA-4.0"], item_licences=["CC-BY-SA-4.0"]))
    assert eval_job.check_rows(f, "test-year", {"CC-BY-4.0", "CC-BY-SA-4.0"}) == 1


@ahead_of("test_a_private_item_file_is_refused_by_the_job_before_any_model_loads")
def _ahead_private_item_file(a: Ahead) -> None:
    keys = a.keys("private-item-file")
    tmp_path = keys.root.parent
    cfg = eval_job.load_config(CONFIG, dry=True)
    eval_job.import_harness(*eval_job.harness_root(True))
    files = eval_job.dry_items(cfg, None, tmp_path / "build")[0]
    items = tmp_path / "items"
    items.mkdir()
    for split, f in files.items():
        shutil.copyfile(f, items / f.name)
    rows = [json.loads(ln) for ln in (items / "test-country.jsonl").read_text().splitlines()]
    rows[-1]["private"] = True
    (items / "test-country.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    a.start("private-item-file", keys, eval_leg(keys, keys.root / "out", "--dry-items", str(items)).run)


def test_a_private_item_file_is_refused_by_the_job_before_any_model_loads(ahead):
    leg = ahead.take("private-item-file")
    out, r = leg.out, leg.r
    assert r.returncode == eval_job.REFUSED, r.stderr
    assert "(refuse:eval-private)" in r.stderr and "items over" not in r.stdout
    assert not [p for p in out.glob("*") if p.name.startswith(("part-", "transcript-", "REPORT"))]


# --- the sample ------------------------------------------------------------------------------------------------------

# A split grouped by family, as build.py writes them: 40 lookup, 30 compute, 20 budget, 7 abstention, 3 clarify, each
# family's items es then en (24/16, 18/12, 12/8, 4/3, 2/1).
FIXTURE_STRATA = {"lookup/es": 24, "lookup/en": 16, "compute/es": 18, "compute/en": 12, "budget/es": 12,
                  "budget/en": 8, "abstention/es": 4, "abstention/en": 3, "clarify/es": 2, "clarify/en": 1}


def split_rows(strata: dict[str, int] = FIXTURE_STRATA) -> list[dict]:
    rows = []
    for k, n in strata.items():
        fam, lang = k.split("/")
        rows += [{"id": f"{fam}-{lang}-{i:03d}", "family": fam, "lang": lang} for i in range(n)]
    return rows


def counts(rows: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[f"{r['family']}/{r['lang']}"] = out.get(f"{r['family']}/{r['lang']}", 0) + 1
    return out


SEED = 20261109


def test_the_sample_takes_each_stratum_at_its_largest_remainder_share():
    # n = 20 of 100: shares 4.8, 3.2, 3.6, 2.4, 2.4, 1.6, .8, .6, .4, .2 (FIXTURE_STRATA order). Floors sum to 15; the
    # 5 left go to remainders .8 (abstention/es, lookup/es) and .6 (abstention/en, budget/en, compute/es). n >= 10
    # strata, so clarify/es (.4) and then clarify/en (.2) each take 1 from the stratum most over its share: budget/en
    # (2 vs 1.6; ties with compute/es go by name), then compute/es (4 vs 3.6).
    got = counts(eval_job.stratified_sample(split_rows(), 20, SEED, "test-template"))
    assert got == {"lookup/es": 5, "lookup/en": 3, "compute/es": 3, "compute/en": 2, "budget/es": 2, "budget/en": 1,
                   "abstention/es": 1, "abstention/en": 1, "clarify/es": 1, "clarify/en": 1}
    # n = 50: shares 12, 8, 9, 6, 6, 4, 2, 1.5, 1, .5; the one left goes to abstention/en (.5, before clarify/en by
    # name), which then gives it to clarify/en.
    got = counts(eval_job.stratified_sample(split_rows(), 50, SEED, "test-template"))
    assert got == {"lookup/es": 12, "lookup/en": 8, "compute/es": 9, "compute/en": 6, "budget/es": 6, "budget/en": 4,
                   "abstention/es": 2, "abstention/en": 1, "clarify/es": 1, "clarify/en": 1}


def test_the_sample_without_floor_adjustment_matches_largest_remainder():
    # n = 9 < 10 strata: pure largest remainder. Shares 2.16, 1.44, 1.62, 1.08, 1.08, .72, .36, .27, .18, .09; floors
    # 2+1+1+1+1 = 6, the 3 left to .72 (budget/en), .62 (compute/es), .44 (lookup/en).
    got = counts(eval_job.stratified_sample(split_rows(), 9, SEED, "test-template"))
    assert got == {"lookup/es": 2, "lookup/en": 2, "compute/es": 2, "compute/en": 1, "budget/es": 1, "budget/en": 1}


def test_every_stratum_appears_when_n_allows():
    rows = split_rows()
    for n in (10, 11, 20, 33, 99):
        got = counts(eval_job.stratified_sample(rows, n, SEED, "test-country"))
        assert set(got) == set(FIXTURE_STRATA) and sum(got.values()) == n, (n, got)
        assert all(got[k] <= FIXTURE_STRATA[k] for k in got)


def test_the_sample_is_deterministic_in_file_order_and_independent_of_row_order():
    rows = split_rows()
    a = eval_job.stratified_sample(rows, 20, SEED, "test-year")
    assert a == eval_job.stratified_sample(rows, 20, SEED, "test-year")
    order = {r["id"]: i for i, r in enumerate(rows)}
    assert [order[r["id"]] for r in a] == sorted(order[r["id"]] for r in a)
    shuffled = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    b = eval_job.stratified_sample(shuffled, 20, SEED, "test-year")
    assert {r["id"] for r in b} == {r["id"] for r in a}
    pos = {r["id"]: i for i, r in enumerate(shuffled)}
    assert [pos[r["id"]] for r in b] == sorted(pos[r["id"]] for r in b)


def test_within_a_stratum_the_smallest_seeded_hashes_are_taken():
    rows = split_rows()
    got = [r["id"] for r in eval_job.stratified_sample(rows, 50, SEED, "test-template") if r["family"] == "lookup"
           and r["lang"] == "es"]
    pool = [r["id"] for r in rows if r["family"] == "lookup" and r["lang"] == "es"]
    want = sorted(pool, key=lambda i: hashlib.sha256(f"{SEED}:test-template:{i}".encode()).hexdigest())[:12]
    assert sorted(got) == sorted(want)


def test_n_at_or_over_the_file_takes_the_whole_file():
    rows = split_rows()
    assert eval_job.stratified_sample(rows, 100, SEED, "test-year") == rows
    assert eval_job.stratified_sample(rows, 1000, SEED, "test-year") == rows


def test_another_seed_or_split_changes_the_selection():
    rows = split_rows()
    ids = lambda seed, split: [r["id"] for r in eval_job.stratified_sample(rows, 20, seed, split)]  # noqa: E731
    assert ids(SEED, "test-year") != ids(SEED + 1, "test-year")
    assert ids(SEED, "test-year") != ids(SEED, "test-country")
    assert counts(eval_job.stratified_sample(rows, 20, SEED + 1, "test-year")) == \
        counts(eval_job.stratified_sample(rows, 20, SEED, "test-year"))


def test_an_item_without_family_or_lang_is_refused():
    rows = split_rows()
    del rows[5]["lang"]
    with pytest.raises(eval_job.ConfigError, match="family and lang"):
        eval_job.stratified_sample(rows, 20, SEED, "test-year")


def test_the_fingerprint_and_record_change_with_the_sample():
    cfg = eval_job.load_config(CONFIG, dry=True)
    assert (cfg["items"]["sample"], cfg["items"]["sample_seed"], cfg["items"]["max_items_per_split"]) == \
        ("stratified", SEED, 100)
    rows = split_rows()

    def entry(seed):
        sel = eval_job.stratified_sample(rows, 20, seed, "test-year")
        c = dict(cfg, items=dict(cfg["items"], sample_seed=seed))
        return {"test-year": {"items_sha256": "0" * 64, "sample": eval_job.sample_record(sel, c)}}, c

    a, ca = entry(SEED)
    b, cb = entry(SEED + 1)
    rec = a["test-year"]["sample"]
    assert rec["method"] == "stratified" and rec["seed"] == SEED and len(rec["ids"]) == 20
    assert rec["ids_sha256"] == hashlib.sha256("\n".join(rec["ids"]).encode()).hexdigest()
    assert sum(rec["strata"].values()) == 20 and set(rec["strata"]) == set(FIXTURE_STRATA)
    pack = {"sha256": "1" * 64}
    assert eval_job.fingerprint(ca, True, pack, a) != eval_job.fingerprint(ca, True, pack, b)
    assert eval_job.fingerprint(ca, True, pack, a) != eval_job.fingerprint(cb, True, pack, a)
    assert eval_job.fingerprint(ca, True, pack, a) == eval_job.fingerprint(ca, True, pack, entry(SEED)[0])


@pytest.mark.parametrize("edit, why", [
    (lambda r: r["items"].update(sample="first"), "items.sample must be stratified"),
    (lambda r: r["items"].pop("sample"), "missing key items.sample"),
    (lambda r: r["items"].update(sample_seed="1"), "items.sample_seed has the wrong type"),
])
def test_the_schema_refuses_any_other_sample(edit, why):
    raw = tomllib.loads(CONFIG.read_text())
    edit(raw)
    assert any(why in p for p in eval_job.validate(raw, dry=True)), eval_job.validate(raw, dry=True)


# --- the run ---------------------------------------------------------------------------------------------------------

def test_dry_run_completes_all_four_conditions_and_every_output_is_age(full_run):
    keys, out, r = full_run.keys, full_run.out, full_run.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    names = {p.name for p in out.iterdir()}
    assert {f"transcript-{c}.jsonl.age" for c in CONDITIONS} | {"REPORT.md.age", "summary.json.age",
                                                                  "record.json.age", "log.jsonl.age"} <= names
    for p in every_file(out):
        assert p.suffix == ".age" and crypto.age_check(p) == (["X25519", "X25519"], None), p.name
        keys.decrypt(p, keys.operator)  # addressed to the operator recipient as well as the job's
    seen = {}
    for c in CONDITIONS:
        meta, *rows = rows_of(keys, out / f"transcript-{c}.jsonl.age")
        assert meta["kind"] == "meta" and meta["condition"] == c and meta["n_items"] == len(rows) == 6
        assert meta["closed_book"] is (c == "closed-book-base") and meta["max_turns"] == 6
        assert (meta["adapter_sha256"] is not None) is (c == "tools-lora")
        assert {r["split"] for r in rows} == set(SPLITS) and all(r["kind"] == "transcript" for r in rows)
        assert ("shots" in meta) is (c == "tools-base-k9") and all(("shots" in r) is ("shots" in meta) for r in rows)
        seen[c] = [r["id"] for r in rows]
    assert seen["closed-book-base"] == seen["tools-base"] == seen["tools-base-k9"] == seen["tools-lora"]
    report = keys.decrypt(out / "REPORT.md.age").decode()
    assert report.startswith("# Agent eval") and all(c in report for c in CONDITIONS)
    assert "tools-base-k9 (k=9)" in report and "tools-base (k=0)" in report
    rec = json.loads(keys.decrypt(out / "record.json.age"))
    meta, *rows = rows_of(keys, out / "transcript-tools-base-k9.jsonl.age")
    shots = meta["shots"]
    assert shots == rec["shots"]["conditions"]["tools-base-k9"] and shots["k"] == 9 and shots["seed"] == 0
    # The fixture's 10-item train pool holds 7 families clear of the six test items: 7 shots, one per family.
    assert len(shots["ids"]) == 7 and not set(shots["ids"]) & set(seen["tools-base"])
    assert all(r["shots"] == shots["by_lang"][r["lang"]] for r in rows)
    assert rec["shots"]["file"] == "train.jsonl" and rec["shots"]["rows_in_file"] == 10
    assert "eval: tools-base-k9 7 shots (k=9) from the train pool" in r.stdout
    assert all(rec["conditions"][c]["complete"] for c in CONDITIONS) and rec["adapter"]["step"] == 1
    assert rec["adapter"]["merged"] is True and "merged into the base weights" in r.stdout
    assert [s["exit"] for s in rec["sessions"]] == [0] and rec["evalpack"]["source"] == "checkout"
    assert {o["licence"] for o in rec["outputs"]} == {"CC-BY-SA-4.0"}
    for c in CONDITIONS:  # default [model] eager; each condition's attention is in the record and transcript meta
        assert rec["conditions"][c]["attn_implementation"] == "eager"
        assert rec["conditions"][c]["condition_sha256"] == eval_job.condition_sha("eager")
        meta = rows_of(keys, out / f"transcript-{c}.jsonl.age")[0]
        assert meta["attn_implementation"] == "eager" and meta["decoding"]["attn_implementation"] == "eager"
    assert '"attn_implementation": "eager"' in keys.decrypt(out / "REPORT.md.age").decode()
    for s in SPLITS:  # 2 items per split, under N: the whole file, recorded as the sample
        smp = rec["items"][s]["sample"]
        assert smp["method"] == "stratified" and smp["seed"] == 20261109 and len(smp["ids"]) == 2
        assert sum(smp["strata"].values()) == 2 and f"eval: {s} 2 of 2 items" in r.stdout
    assert "eval: tools-lora done, 6 items" in r.stdout
    # gov-sft-v1-style items hold no vertical family: no vertical tool is declared, the prompt is the one it was.
    assert rec["verticals"] == [] and "snapshot roots match; verticals none" in r.stdout
    assert all(rows_of(keys, out / f"transcript-{c}.jsonl.age")[0]["verticals"] == [] for c in CONDITIONS)


VERTICAL_TOOLS = {"appraisal": "appraise_projects", "fiscal": "fiscal_scenarios"}


@pytest.fixture(scope="module")
def vertical_items(tmp_path_factory):
    """(harness, dry config, held-out items, snapshot paths, templates): training/'s fixture build with both verticals,
    as gov-sft-v2 was built. n_held = 40 puts appraisal and fiscal items in every held-out split; 20 puts none."""
    checkout_only()
    cfg = eval_job.load_config(CONFIG, dry=True)
    h = eval_job.import_harness(*eval_job.harness_root(True))
    from clara_train.build import build
    from clara_train.tools import VERTICALS

    fx = BELLA.parent / "training" / "tests" / "fixtures"
    out = tmp_path_factory.mktemp("vertical-items")
    snap = (fx / "manifest.json", 7, fx / "vdem" / "manifest.json")
    build(snap[0], out, seed=snap[1], n_train=10, n_dev=4, n_held=40, vdem_manifest=snap[2], verticals=VERTICALS)
    items = [it for s in cfg["items"]["split"] for it in h.items.load(out / f"{s}.jsonl")[1]]
    assert set(VERTICAL_TOOLS) == set(VERTICALS) <= {it["family"] for it in items}
    return SimpleNamespace(h=h, cfg=cfg, items=items, snap=snap, templates=eval_job.dry_templates(cfg, fx))


def first_prompts(v: SimpleNamespace, items: list[dict]) -> tuple[object, dict, dict[str, str]]:
    """(env, meta, first-turn prompt per item id): eval_env on `items`, then a tools condition with the dry config's
    format, as eval_job runs it, on a scripted backend that keeps what the model would be shown."""
    from agent.backends import Scripted

    ev = v.cfg["eval"]
    env = eval_job.eval_env(v.h, *v.snap, items)
    fmt = v.h.run.make_format(ev["format"], env, v.templates, ev["template_key"], ev["enums"])
    backend = Scripted(lambda item, turn: "")
    meta, _ = v.h.run.run_condition("tools-base", items, env, backend, fmt, seed=ev["seed"], max_turns=ev["max_turns"])
    return env, meta, {k: p[0] for k, p in backend.prompts.items()}


@pytest.mark.parametrize("families", [("appraisal",), ("fiscal",), ("appraisal", "fiscal")], ids="+".join)
def test_an_eval_over_vertical_items_declares_their_tools_to_the_model(vertical_items, families):
    """The tools training rendered into every gov-sft-v2 row are declared to the model for the vertical families the
    evaluated items hold, and only those: the transcript meta lists them and every first-turn prompt names them."""
    v = vertical_items
    picked = [next(it for it in v.items if it["family"] == f) for f in families]
    picked.append(next(it for it in v.items if it["family"] not in VERTICAL_TOOLS))
    env, meta, prompts = first_prompts(v, picked)
    assert env.verticals == families and meta["verticals"] == list(families)
    names = {t["name"] for t in env.schemas}
    assert len(prompts) == len(picked)
    for fam, tool in VERTICAL_TOOLS.items():
        assert (tool in names) is (fam in families)
        assert all((tool in p) is (fam in families) for p in prompts.values()), tool
    if families == tuple(VERTICAL_TOOLS):
        # Both declared, as in the build: the system turn is the training row's own, byte for byte.
        assert all(it["messages"][0] == {"role": "system", "content": env.system} for it in picked)


def test_an_eval_over_items_of_no_vertical_family_declares_none_and_its_prompt_is_unchanged(vertical_items, tmp_path):
    """gov-sft-v1 items (the dry build, no verticals) and the non-vertical rows of a v2 build: no vertical tool, and the
    prompt the model sees is the one an environment built without the argument gives, v1's training system turn."""
    v = vertical_items
    v1 = [it for f in eval_job.dry_items(v.cfg, v.h, tmp_path)[0].values() for it in v.h.items.load(f)[1]]
    plain = v.h.Env.training(*v.snap)
    for items in (v1, [it for it in v.items if it["family"] not in VERTICAL_TOOLS][:6]):
        env, meta, prompts = first_prompts(v, items)
        assert env.verticals == () and meta["verticals"] == []
        assert env.system == plain.system and env.schemas == plain.schemas
        assert not any(tool in p for p in prompts.values() for tool in VERTICAL_TOOLS.values())
    assert all(it["messages"][0] == {"role": "system", "content": plain.system} for it in v1)


def attn_config(dst: Path, *, k9: str | None = "sdpa", max_new_tokens: int | None = None) -> Path:
    """Shipped E4B config with optional per-condition attn on tools-base-k9 and/or a different max_new_tokens."""
    raw = tomllib.loads(CONFIG.read_text())
    raw["job"]["name"] = JOB
    if k9 is not None:
        raw["eval"]["condition"][2]["attn_implementation"] = k9
    if max_new_tokens is not None:
        raw["eval"]["max_new_tokens"] = max_new_tokens
    path = dst / "eval-attn.toml"
    # tomllib has no dump; rewrite the few keys we need onto a copy of the shipped text.
    text = CONFIG.read_text().replace('name = "eval-gemma-4-e4b-gov"', f'name = "{JOB}"', 1)
    if k9 is not None:
        text = text.replace(
            'name = "tools-base-k9"\ntools = true\nadapter = false\nshots = 9',
            f'name = "tools-base-k9"\ntools = true\nadapter = false\nshots = 9\nattn_implementation = "{k9}"',
            1)
    if max_new_tokens is not None:
        text = text.replace("max_new_tokens = 1024", f"max_new_tokens = {max_new_tokens}", 1)
    path.write_text(text)
    assert tomllib.loads(path.read_text())["eval"]["condition"][2].get("attn_implementation") == k9
    return path


@ahead_of("test_a_condition_on_sdpa_is_recorded_and_generation_switches")
def _ahead_sdpa(a: Ahead) -> None:
    keys = a.keys("sdpa")
    cfg = attn_config(keys.root, k9="sdpa")
    a.start("sdpa", keys, eval_leg(keys, keys.root / "out", config=cfg).run, cfg=cfg)


def test_a_condition_on_sdpa_is_recorded_and_generation_switches(ahead):
    """One condition on sdpa: the record and transcript carry it, and set_attn_implementation runs on the tiny model."""
    leg = ahead.take("sdpa")
    keys, out, cfg, r = leg.keys, leg.out, leg.cfg, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "eval: tools-base-k9 attn_implementation=sdpa" in r.stdout
    rec = json.loads(keys.decrypt(out / "record.json.age"))
    assert rec["conditions"]["closed-book-base"]["attn_implementation"] == "eager"
    assert rec["conditions"]["tools-base"]["attn_implementation"] == "eager"
    assert rec["conditions"]["tools-base-k9"]["attn_implementation"] == "sdpa"
    assert rec["conditions"]["tools-lora"]["attn_implementation"] == "eager"
    meta = rows_of(keys, out / "transcript-tools-base-k9.jsonl.age")[0]
    assert meta["attn_implementation"] == "sdpa" and meta["decoding"]["attn_implementation"] == "sdpa"
    report = keys.decrypt(out / "REPORT.md.age").decode()
    assert '"attn_implementation": "sdpa"' in report
    # Global fingerprint ignores the per-condition key: same as a config without it.
    bare = tomllib.loads(CONFIG.read_text())
    bare["job"]["name"] = JOB
    with_sdpa = tomllib.loads(cfg.read_text())
    pack = {"sha256": "2" * 64}
    items = {s: {"items_sha256": "0" * 64, "sample": {"ids_sha256": "1" * 64, "strata": {}}} for s in SPLITS}
    assert eval_job.fingerprint(bare, True, pack, items) == eval_job.fingerprint(with_sdpa, True, pack, items)


def test_resume_keeps_finished_work_when_a_later_condition_gains_sdpa(bare_stopped):
    """A record and parts written under a config without the key, then sdpa added to tools-base-k9: finished
    conditions stay (same transcript bytes), the later one runs under sdpa."""
    keys = bare_stopped
    out = keys.root / "out"
    first = out / "transcript-closed-book-base.jsonl.age"
    second = out / "transcript-tools-base.jsonl.age"
    assert first.is_file() and second.is_file() and not list(out.glob("transcript-tools-base-k9*"))
    # Make the record and the finished transcripts what the hub holds from before the key: no attention anywhere.
    rec = json.loads(keys.decrypt(out / "record.json.age"))
    vault = keys.vault(out)
    for p in (first, second):
        meta, *rows = rows_of(keys, p)
        meta.pop("attn_implementation", None)
        meta["decoding"].pop("attn_implementation", None)
        path = vault.write_text(p.name, eval_job.dumps_rows([meta] + rows))
        rec["conditions"][meta["condition"]]["file_entry"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for st in rec["conditions"].values():
        st.pop("attn_implementation", None)
        st.pop("condition_sha256", None)
    vault.write_text("record.json.age", json.dumps(rec, indent=1, sort_keys=True) + "\n")
    vault.close()
    before = {p.name: p.read_bytes() for p in (first, second)}
    assert all("attn_implementation" not in json.dumps(rows_of(keys, p)[0]) for p in (first, second))
    cfg = attn_config(keys.root, k9="sdpa")
    r = subprocess.run([sys.executable, str(BELLA / "eval_job.py"), "--config", str(cfg), "--dry-run", "--out",
                        str(out)], env=job_env(keys), capture_output=True, text=True, timeout=lib.T(600))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "eval: closed-book-base already done (6 items), left as written" in r.stdout
    assert "eval: tools-base already done (6 items), left as written" in r.stdout
    assert "eval: tools-base-k9 attn_implementation=sdpa" in r.stdout
    assert first.read_bytes() == before[first.name] and second.read_bytes() == before[second.name]
    rec = json.loads(keys.decrypt(out / "record.json.age"))
    assert rec["conditions"]["closed-book-base"]["attn_implementation"] == "eager"
    assert rec["conditions"]["tools-base"]["attn_implementation"] == "eager"
    assert rec["conditions"]["tools-base-k9"]["attn_implementation"] == "sdpa"
    assert rows_of(keys, out / "transcript-tools-base-k9.jsonl.age")[0]["attn_implementation"] == "sdpa"
    # The report carries every condition's attention, the legacy transcripts' included.
    report = keys.decrypt(out / "REPORT.md.age").decode()
    sections = {s.split("\n", 1)[0].split(" (k=")[0]: s for s in report.split("\n## ")[1:]}
    want = {"closed-book-base": "eager", "tools-base": "eager", "tools-base-k9": "sdpa", "tools-lora": "eager"}
    for c, attn in want.items():
        assert f'"attn_implementation": "{attn}"' in sections[c], c
    summary = json.loads(keys.decrypt(out / "summary.json.age"))
    assert [s["meta"]["attn_implementation"] for s in summary] == list(want.values())


@ahead_of("test_changing_max_new_tokens_still_refuses_a_fingerprint_mismatch")
def _ahead_max_new_tokens(a: Ahead) -> None:
    start_on_bare_stopped(a, "max-new-tokens", lambda root: attn_config(root, k9=None, max_new_tokens=512))


def test_changing_max_new_tokens_still_refuses_a_fingerprint_mismatch(ahead):
    """A transcript-shaping field other than per-condition attn still changes the global fingerprint."""
    r = ahead.take("max-new-tokens").r
    assert r.returncode == eval_job.CONFIG_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
    assert "(refuse:eval-fingerprint)" in r.stderr


# --- a condition whose attention changed mid-run, and the OOM line (testbed, Nov 2026, Qwen tools-base) -------------

SDPA_TOOLS = ("tools-base", "tools-base-k9", "tools-lora")


def sdpa_tools_config(dst: Path) -> Path:
    """The shipped config under the drill's job name with the Qwen eval's attention: closed-book-base on [model] eager,
    the three tools conditions on sdpa."""
    text = CONFIG.read_text().replace('name = "eval-gemma-4-e4b-gov"', f'name = "{JOB}"', 1)
    for head in ('name = "tools-base"\ntools = true\nadapter = false\n',
                 'name = "tools-base-k9"\ntools = true\nadapter = false\nshots = 9\n',
                 'name = "tools-lora"\ntools = true\nadapter = true\n'):
        assert text.count(head) == 1, head
        text = text.replace(head, head + 'attn_implementation = "sdpa"\n', 1)
    path = dst / "eval-sdpa-tools.toml"
    path.write_text(text)
    conds = tomllib.loads(text)["eval"]["condition"]
    assert [c.get("attn_implementation") for c in conds] == [None, "sdpa", "sdpa", "sdpa"]
    return path


def attn_record(model_attn: str = "eager") -> dict:
    """A record shaped as the Qwen eval's hub record after its OOM: closed-book-base finished, tools-base at 224 of
    300 with nine parts, both under eager."""
    eager = eval_job.condition_sha(model_attn)
    parts = {f"part-tools-base-{e:06d}.age": {"condition": "tools-base", "items": [e - 25, e], "status": "uploaded"}
             for e in range(25, 226, 25)}
    parts["part-closed-book-base-000300.age"] = {"condition": "closed-book-base", "items": [275, 300],
                                                 "status": "uploaded"}
    return {"checkpoints": parts, "conditions": {
        "closed-book-base": {"n_done": 300, "complete": True, "attn_implementation": model_attn,
                             "condition_sha256": eager, "file_entry": {"sha256": "a" * 64}},
        "tools-base": {"n_done": 224, "complete": False, "attn_implementation": model_attn,
                       "condition_sha256": eager}}}


def sdpa_conditions() -> list[dict]:
    return [{"name": "closed-book-base", "tools": False, "adapter": False}] + \
        [{"name": n, "tools": True, "adapter": n == "tools-lora", "attn_implementation": "sdpa"} for n in SDPA_TOOLS]


def test_restart_changed_drops_only_the_in_progress_condition_whose_attention_changed():
    rec = attn_record()
    before = json.loads(json.dumps(rec))
    got = eval_job.restart_changed(rec, sdpa_conditions(), "eager")
    assert got == [{"condition": "tools-base", "n_done": 224, "parts": 9, "attn_implementation": "eager",
                    "condition_sha256": eval_job.condition_sha("eager")}]
    assert rec["conditions"]["tools-base"] == {"n_done": 0, "complete": False}
    assert rec["conditions"]["closed-book-base"] == before["conditions"]["closed-book-base"]
    assert list(rec["checkpoints"]) == ["part-closed-book-base-000300.age"]
    # Nothing else changes again.
    assert eval_job.restart_changed(rec, sdpa_conditions(), "eager") == []


def test_restart_changed_keeps_unchanged_conditions_and_leaves_finished_ones_to_the_refusal():
    unchanged = [{k: v for k, v in c.items() if k != "attn_implementation"} for c in sdpa_conditions()]
    rec = attn_record()
    assert eval_job.restart_changed(rec, unchanged, "eager") == [] and rec == attn_record()
    # A finished condition that changed is not restarted here: check_condition_attn refuses it as before.
    all_sdpa = [{**c, "attn_implementation": "sdpa"} for c in sdpa_conditions()]
    rec = attn_record()
    got = eval_job.restart_changed(rec, all_sdpa, "eager")
    assert [x["condition"] for x in got] == ["tools-base"] and rec["conditions"]["closed-book-base"]["complete"]
    assert eval_job.recorded_sha(rec["conditions"]["closed-book-base"], "eager") != eval_job.condition_sha("sdpa")


def test_restart_changed_reads_a_record_from_before_condition_sha256_as_the_model_default():
    rec = attn_record()
    for st in rec["conditions"].values():
        st.pop("attn_implementation")
        st.pop("condition_sha256")
    got = eval_job.restart_changed(rec, sdpa_conditions(), "eager")
    assert [(x["condition"], x["attn_implementation"]) for x in got] == [("tools-base", "eager")]
    # Parts in the record with n_done 0 count as rows written under the default too.
    rec = attn_record()
    rec["conditions"]["tools-base"] = {"n_done": 0, "complete": False}
    assert [x["parts"] for x in eval_job.restart_changed(rec, sdpa_conditions(), "eager")] == [9]
    # A condition with no rows and no parts has nothing to restart.
    rec = {"checkpoints": {}, "conditions": {"tools-base": {"n_done": 0, "complete": False}}}
    assert eval_job.restart_changed(rec, sdpa_conditions(), "eager") == []


def test_the_oom_line_is_numbers_only_and_cuda_peak_is_none_off_cuda():
    oom = {"condition": "tools-base", "item": 225, "turn": 3, "prompt_tokens": 7312, "max_memory_allocated": 4096}
    assert eval_job.oom_line(oom) == (" in tools-base item 225 turn 3, prompt 7312 tokens, max_memory_allocated "
                                      "4096 bytes")
    assert eval_job.oom_line({**oom, "max_memory_allocated": None}).endswith("max_memory_allocated n/a bytes")
    assert eval_job.cuda_peak(torch.device("cpu")) is None and eval_job.cuda_peak("cpu") is None
    assert eval_job.n_tokens(torch.zeros(1, 17)) == 17 == eval_job.n_tokens({"input_ids": torch.zeros(1, 17)})


@ahead_of("test_a_condition_whose_attention_changed_mid_run_restarts_alone")
def _ahead_attn_restart(a: Ahead) -> None:
    keys = a.keys("attn-restart")
    out = keys.root / "out"
    killed = eval_leg(keys, out, "--kill-after-items", "9", config=bare_config(keys.root))
    resumed = eval_leg(keys, out, config=sdpa_tools_config(keys.root))

    def drill() -> SimpleNamespace:
        r = killed.run()
        assert r.returncode == eval_job.SIGNAL_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
        first = out / "transcript-closed-book-base.jsonl.age"
        rec = json.loads(keys.decrypt(out / "record.json.age"))
        assert rec["conditions"]["closed-book-base"]["complete"] and rec["conditions"]["tools-base"]["n_done"] == 3
        assert rec["conditions"]["tools-base"]["condition_sha256"] == eval_job.condition_sha("eager")
        old = sorted(n for n, e in rec["checkpoints"].items() if e["condition"] == "tools-base")
        assert old
        return SimpleNamespace(first=first, before=first.read_bytes(), old=old, r=resumed.run())
    a.start("attn-restart", keys, drill)


def test_a_condition_whose_attention_changed_mid_run_restarts_alone(ahead):
    """The Qwen eval's case on the dry model: killed in tools-base under eager, resumed with the tools conditions on
    sdpa. closed-book-base is kept byte for byte; tools-base runs again from item 1 under sdpa; the fingerprint
    holds."""
    leg = ahead.take("attn-restart")
    keys, out, r = leg.keys, leg.out, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "eval: closed-book-base already done (6 items), left as written" in r.stdout
    assert ("eval: tools-base ran 3 items under another attn_implementation (eager); it restarts at item 1, "
            "finished conditions are kept") in r.stdout
    assert "eval: resuming at tools-base, item 1 of 6" in r.stdout
    assert "eval: tools-base attn_implementation=sdpa" in r.stdout and "closed-book-base item" not in r.stdout
    assert leg.first.read_bytes() == leg.before
    rec = json.loads(keys.decrypt(out / "record.json.age"))
    assert [s["exit"] for s in rec["sessions"]] == [143, 0]
    assert rec["sessions"][1]["restarted"] == [{"condition": "tools-base", "n_done": 3, "parts": len(leg.old),
                                                "attn_implementation": "eager",
                                                "condition_sha256": eval_job.condition_sha("eager")}]
    assert rec["sessions"][1]["resumed_at"] == {"condition": "tools-base", "item": 0}
    want = {"closed-book-base": "eager", **dict.fromkeys(SDPA_TOOLS, "sdpa")}
    for c, attn in want.items():
        st = rec["conditions"][c]
        assert st["complete"] and st["n_done"] == 6 and st["attn_implementation"] == attn, c
        assert st["condition_sha256"] == eval_job.condition_sha(attn), c
        assert rows_of(keys, out / f"transcript-{c}.jsonl.age")[0]["attn_implementation"] == attn, c
    # The run record's parts of tools-base are the sdpa run's, from item 0; none of the eager ones is listed.
    parts = sorted(e["items"] for e in rec["checkpoints"].values() if e["condition"] == "tools-base")
    assert parts[0][0] == 0 and parts[-1][1] == 6
    # Per-condition peak memory is in the record: null on the CPU dry run, set for the conditions this session ran.
    assert all(rec["conditions"][c]["max_memory_allocated"] is None for c in CONDITIONS)


# eval_job.main with the harness's HF.generate raising torch.OutOfMemoryError on its argv[2]-th call, after writing the
# turn and the prompt's token count it saw to argv[3]. The exception's message carries a marker that must not reach the
# log.
OOM_DRIVER = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import torch
import eval_job
at, seen, calls = int(sys.argv[2]), Path(sys.argv[3]), [0]
real_import = eval_job.import_harness

def import_harness(root, prov):
    h = real_import(root, prov)
    real_generate = h.HF.generate

    def generate(self, item, prompt, turn):
        calls[0] += 1
        if calls[0] == at:
            seen.write_text(json.dumps({"turn": turn, "prompt_tokens": eval_job.n_tokens(self._ids(prompt))}))
            raise torch.OutOfMemoryError("CUDA out of memory. ITEM-TEXT-MARKER")
        return real_generate(self, item, prompt, turn)
    h.HF.generate = generate
    return h
eval_job.import_harness = import_harness
sys.exit(eval_job.main(sys.argv[4:]))
"""


@ahead_of("test_an_oom_names_condition_item_turn_tokens_and_peak_in_one_line")
def _ahead_oom(a: Ahead) -> None:
    keys = a.keys("oom")
    out, seen = keys.root / "out", keys.root / "oom-seen.json"
    cmd = [sys.executable, "-c", OOM_DRIVER, str(BELLA), "9", str(seen), "--config", str(bare_config(keys.root)),
           "--dry-run", "--out", str(out)]
    a.start("oom", keys, Leg(cmd, job_env(keys), lib.T(600)).run, seen=seen)


def test_an_oom_names_condition_item_turn_tokens_and_peak_in_one_line(ahead):
    leg = ahead.take("oom")
    keys, out, r = leg.keys, leg.out, leg.r
    assert r.returncode == 1, r.stdout[-2000:] + r.stderr[-2000:]
    seen = json.loads(leg.seen.read_text())
    lines = [ln for ln in r.stderr.splitlines() if "eval: crashed" in ln]
    assert len(lines) == 1, r.stderr[-2000:]
    m = re.fullmatch(r"eval: crashed \(OutOfMemoryError\) in (?P<cond>[a-z0-9-]+) item (?P<item>\d+) turn "
                     r"(?P<turn>\d+), prompt (?P<tok>\d+) tokens, max_memory_allocated n/a bytes; traceback in "
                     r"crash\.txt\.age \(refuse:eval-crash\)", lines[0])
    assert m, lines[0]
    assert m["cond"] in CONDITIONS and 1 <= int(m["item"]) <= 6
    assert (int(m["turn"]), int(m["tok"])) == (seen["turn"], seen["prompt_tokens"]) and seen["prompt_tokens"] > 0
    assert "ITEM-TEXT-MARKER" not in r.stdout + r.stderr
    # The failing item is the one after the last logged: its condition's rows so far, plus one.
    done = [ln for ln in r.stdout.splitlines() if ln.startswith(f"eval: {m['cond']} item ")]
    assert all(int(re.match(r"eval: \S+ item (\d+)/", ln)[1]) < int(m["item"]) for ln in done)
    assert "ITEM-TEXT-MARKER" in keys.decrypt(out / "crash.txt.age").decode()


def _tiny_snapshot_pack(dst: Path) -> tuple[Path, dict[str, Path]]:
    """A harness root with one WB and one V-Dem snapshot file under the config's manifest paths, and the files'
    bytes keyed for a fake hf_hub_download."""
    files = {}
    for sub, name, rel, body in (
        ("wb", "manifest.json", "wb/x.json", b'{"ok":1}\n'),
        ("vdem", "vdem_manifest.json", "vdem/y.json", b'{"ok":2}\n'),
    ):
        snap = dst / "cache-src" / sub / "snapshot" / rel
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_bytes(body)
        files[f"data/gov-snapshot-v1/{sub}/snapshot/{rel}"] = snap
        man = {"snapshot_dir": "snapshot", "files": [
            {"path": rel, "sha256": hashlib.sha256(body).hexdigest(), "kind": "data"},
            *([{"path": "vdem/raw/skip.RData", "sha256": "0" * 64, "kind": "archive"}] if sub == "vdem" else []),
        ]}
        path = dst / "pack" / "training" / "sources" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(man) + "\n")
    return dst / "pack", files


@pytest.mark.parametrize("set_rev", [True, False], ids=["snapshot-revision", "items-revision"])
def test_repo_snapshot_downloads_at_snapshot_revision_when_set(tmp_path, monkeypatch, set_rev):
    """source = repo: hf_hub_download uses [snapshot] revision when set, else [items] revision."""
    checkout_only()
    import huggingface_hub

    eval_job.import_harness(*eval_job.harness_root(True))  # restore_snapshot imports clara_train at the top
    pack, files = _tiny_snapshot_pack(tmp_path)
    asked = []

    def download(repo, file, repo_type, revision, token):
        asked.append((file, revision))
        return str(files[file])

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    h = SimpleNamespace(root=pack)
    cfg = tomllib.loads(CONFIG.read_text())
    cfg["snapshot"].update(source="repo", prefix="gov-snapshot-v1",
                           manifest="training/sources/manifest.json",
                           vdem_manifest="training/sources/vdem_manifest.json")
    if set_rev:
        cfg["snapshot"]["revision"] = SNAP_REV
    else:
        cfg["snapshot"].pop("revision", None)
    want = SNAP_REV if set_rev else cfg["items"]["revision"]
    eval_job.restore_snapshot(cfg, h, None, tmp_path / "cache")
    assert asked and all(rev == want for _, rev in asked)
    assert {f for f, _ in asked} == set(files)


# eval_job.fingerprint as of 8b8bf8c, before the repo transport rule: the whole [snapshot] table, source = "urls"
# included, went into the hash. Hub records of eval-gemma-4-12b-gov were written with it; frozen here so a later edit
# to eval_job.fingerprint cannot move both sides of the resume test at once.
PRE_REPO_FINGERPRINT = r"""
def pre_repo_fingerprint(cfg, dry, pack, items, shots=None):
    import hashlib, json
    from eval_job import merges_adapter
    body = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "checkpoint"}
    ev = dict(body["eval"])
    ev["condition"] = [{k: v for k, v in c.items() if k != "attn_implementation"} for c in ev["condition"]]
    body["eval"] = ev
    body.update(dry=dry, evalpack=pack.get("sha256"), adapter_merged=merges_adapter(cfg["eval"]["condition"]),
                item_set={s: {"items_sha256": v["items_sha256"], "ids_sha256": v["sample"]["ids_sha256"],
                           "strata": v["sample"]["strata"]} for s, v in items.items()})
    if shots:
        body["shots"] = {"file_sha256": shots["file_sha256"],
                         "conditions": {c: {"ids": r["ids"], "by_lang": r["by_lang"], "sha256": r["sha256"]}
                                        for c, r in shots["conditions"].items()}}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
"""
exec(PRE_REPO_FINGERPRINT)

# eval_job.main with fingerprint swapped for the pre-rule one: argv[1] is bella/, the rest is main's argv.
PRE_REPO_DRIVER = r"""
import sys
sys.path.insert(0, sys.argv[1])
import eval_job
""" + PRE_REPO_FINGERPRINT + r"""
eval_job.fingerprint = pre_repo_fingerprint
sys.exit(eval_job.main(sys.argv[2:]))
"""


@pytest.mark.parametrize("path", EVAL_CONFIGS, ids=["e4b", "12b"])
def test_fingerprint_hashes_snapshot_transport_as_the_pre_repo_urls_form(path):
    """A urls config hashes as it did before the rule (records already on the hub match); switching to repo with a
    prefix and a revision keeps that hash; a seed change still moves it. Both sizes, as shipped on the repo pin."""
    cfg = tomllib.loads(path.read_text())
    pack = {"sha256": "2" * 64}
    items = {s: {"items_sha256": "0" * 64, "sample": {"ids_sha256": "1" * 64, "strata": {}}} for s in SPLITS}
    urls = {**cfg, "snapshot": {k: v for k, v in cfg["snapshot"].items() if k not in SNAP_TRANSPORT[1:]}
            | {"source": "urls"}}
    assert eval_job.validate(urls) == []
    old = pre_repo_fingerprint(urls, False, pack, items)  # noqa: F821 (defined by exec above)
    assert eval_job.fingerprint(urls, False, pack, items) == old
    assert cfg["snapshot"]["source"] == "repo" and eval_job.fingerprint(cfg, False, pack, items) == old
    no_rev = {**cfg, "snapshot": {k: v for k, v in cfg["snapshot"].items() if k != "revision"}}
    assert eval_job.fingerprint(no_rev, False, pack, items) == old
    seeded = {**urls, "snapshot": urls["snapshot"] | {"seed": urls["snapshot"]["seed"] + 1}}
    assert eval_job.fingerprint(seeded, False, pack, items) != old


@ahead_of("test_resume_keeps_finished_work_when_snapshot_transport_switches_to_repo")
def _ahead_snapshot_transport(a: Ahead) -> None:
    keys = a.keys("snapshot-transport")
    bare = keys.root / "eval-urls.toml"
    # The shipped config is on the repo pin; the urls run gets it back in the form its hub records were written under.
    shipped = CONFIG.read_text().replace('name = "eval-gemma-4-e4b-gov"', f'name = "{JOB}"', 1)
    assert shipped.count(REPO_LINES) == 1
    bare.write_text(shipped.replace(REPO_LINES, URLS_LINE))
    out, env = keys.root / "out", job_env(keys)
    repo = keys.root / "eval-repo.toml"
    urls_run = Leg([sys.executable, "-c", PRE_REPO_DRIVER, str(BELLA), "--config", str(bare), "--dry-run", "--out",
                    str(out), "--kill-after-items", "12"], env, lib.T(600))
    repo_run = Leg([sys.executable, str(BELLA / "eval_job.py"), "--config", str(repo), "--dry-run", "--out", str(out)],
                   env, lib.T(600))

    def drill() -> SimpleNamespace:
        r = urls_run.run()
        assert r.returncode == eval_job.SIGNAL_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
        first = out / "transcript-closed-book-base.jsonl.age"
        second = out / "transcript-tools-base.jsonl.age"
        assert first.is_file() and second.is_file()
        before = {p.name: p.read_bytes() for p in (first, second)}
        repo.write_text(bare.read_text().replace(URLS_LINE, REPO_LINES, 1))
        assert 'source = "repo"' in repo.read_text() and repo.read_text() == shipped
        return SimpleNamespace(first=first, second=second, before=before, r=repo_run.run())
    a.start("snapshot-transport", keys, drill)


def test_resume_keeps_finished_work_when_snapshot_transport_switches_to_repo(ahead):
    """A record and parts written under source = urls by the pre-rule fingerprint (what the hub holds), then the same
    config with source = repo, prefix and revision under today's code: finished conditions stay, same bytes."""
    leg = ahead.take("snapshot-transport")
    first, second, before, r = leg.first, leg.second, leg.before, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "eval: closed-book-base already done (6 items), left as written" in r.stdout
    assert "eval: tools-base already done (6 items), left as written" in r.stdout
    assert first.read_bytes() == before[first.name] and second.read_bytes() == before[second.name]


def seed_config(root: Path) -> Path:
    bare = root / "eval-bare.toml"
    other = root / "eval-seed.toml"
    other.write_text(bare.read_text().replace("seed = 20261107", "seed = 20261108", 1))
    return other


@ahead_of("test_changing_snapshot_seed_still_refuses_a_fingerprint_mismatch")
def _ahead_snapshot_seed(a: Ahead) -> None:
    start_on_bare_stopped(a, "snapshot-seed", seed_config)


def test_changing_snapshot_seed_still_refuses_a_fingerprint_mismatch(ahead):
    """A non-transport [snapshot] field still changes the fingerprint and refuses a resume."""
    r = ahead.take("snapshot-seed").r
    assert r.returncode == eval_job.CONFIG_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
    assert "(refuse:eval-fingerprint)" in r.stderr


def dry_files(tmp_path: Path) -> Path:
    """The dry run's item files and train pool, copied where a test may edit them (--dry-items)."""
    cfg = eval_job.load_config(CONFIG, dry=True)
    eval_job.import_harness(*eval_job.harness_root(True))
    files = eval_job.dry_items(cfg, None, tmp_path / "build")[0]
    items = tmp_path / "items"
    items.mkdir()
    for f in list(files.values()) + [next(iter(files.values())).parent / "train.jsonl"]:
        shutil.copyfile(f, items / f.name)
    return items


def edit_rows(path: Path, n: int, **kw) -> None:
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    rows[n].update(kw)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def start_on_items(a: Ahead, name: str, edit: Callable[[Path], None]) -> None:
    """A run on dry_files under the leg's own dir, after edit(items)."""
    keys = a.keys(name)
    items = dry_files(keys.root.parent)
    edit(items)
    a.start(name, keys, eval_leg(keys, keys.root / "out", "--dry-items", str(items)).run)


SHOT_POOL_ROWS = [
    ({"split": "test-year"}, eval_job.CONFIG_EXIT, "(refuse:eval-config)"),
    ({"private": True}, eval_job.REFUSED, "(refuse:eval-private)"),
    ({"licences": ["proprietary"]}, eval_job.CONFIG_EXIT, "(refuse:eval-config)"),
]


def shot_pool_leg(edit: dict) -> str:
    return "shot-pool-" + json.dumps(edit, sort_keys=True)


@ahead_of("test_a_shot_pool_with_a_test_private_or_unlicensed_row_refuses_before_any_model_loads")
def _ahead_shot_pool_rows(a: Ahead) -> None:
    for edit, _, _ in SHOT_POOL_ROWS:
        start_on_items(a, shot_pool_leg(edit), lambda items, edit=edit: edit_rows(items / "train.jsonl", 3, **edit))


@pytest.mark.parametrize("edit, rc, tag", SHOT_POOL_ROWS)
def test_a_shot_pool_with_a_test_private_or_unlicensed_row_refuses_before_any_model_loads(ahead, edit, rc, tag):
    leg = ahead.take(shot_pool_leg(edit))
    out, r = leg.out, leg.r
    assert r.returncode == rc, r.stdout[-2000:] + r.stderr[-2000:]
    assert tag in r.stderr and "train line 4" in r.stderr and "items over" not in r.stdout
    assert not [p for p in out.glob("*") if p.name.startswith(("part-", "transcript-", "REPORT", "dry-adapter"))]


@ahead_of("test_a_shot_pool_row_of_an_unscored_family_refuses_as_any_row_when_it_fails_a_row_check")
def _ahead_unscored_private(a: Ahead) -> None:
    start_on_items(a, "unscored-private",
                   lambda items: edit_rows(items / "train.jsonl", 3, family="health", private=True))


def test_a_shot_pool_row_of_an_unscored_family_refuses_as_any_row_when_it_fails_a_row_check(ahead):
    """Dropping a `health` row from the candidates happens after the row checks, so it cannot launder a private row."""
    r = ahead.take("unscored-private").r
    assert r.returncode == eval_job.REFUSED, r.stdout[-2000:] + r.stderr[-2000:]
    assert "(refuse:eval-private)" in r.stderr and "train line 4" in r.stderr and "items over" not in r.stdout


def add_pool_rows(path: Path, families: list[str]) -> None:
    """Rows of `families` (outside agent.shots.FAMILY_ORDER) appended to a train pool: copies of its first row under
    new ids, otherwise well-formed train rows that every row check passes."""
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    extra = [dict(rows[0], id=f"{fam}-extra-{i}", family=fam) for i, fam in enumerate(families)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows + extra))


@ahead_of("test_shot_pool_rows_of_unscored_families_are_dropped_counted_and_change_no_shot")
def _ahead_unscored_dropped(a: Ahead) -> None:
    start_on_items(a, "unscored-dropped",
                   lambda items: add_pool_rows(items / "train.jsonl", ["health", "health", "elections"]))


def test_shot_pool_rows_of_unscored_families_are_dropped_counted_and_change_no_shot(ahead, reference):
    """the testbed, Nov 2026: 8 `health` rows of gov-sft-v1's train split refused the whole k-shot job. Such rows are now
    not candidates: the run completes, the shots match a pool without them, and the record counts them."""
    leg = ahead.take("unscored-dropped")
    keys, out, r = leg.keys, leg.out, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    got = transcripts(keys, out)
    assert all(len(got[c]) == 6 for c in CONDITIONS)
    assert [x["shots"] for x in got["tools-base-k9"]] == [x["shots"] for x in reference["tools-base-k9"]]
    rec = json.loads(keys.decrypt(out / "record.json.age"))
    skipped = {"elections": 1, "health": 2}
    assert rec["shots"]["pool_skipped_families"] == skipped and rec["shots"]["rows_in_file"] == 13
    meta = rows_of(keys, out / "transcript-tools-base-k9.jsonl.age")[0]
    assert meta["shots"]["pool_skipped_families"] == skipped == rec["shots"]["conditions"]["tools-base-k9"][
        "pool_skipped_families"]
    assert not {i for i in meta["shots"]["ids"] if "-extra-" in i}
    assert "eval: shot pool rows of unscored families dropped: elections 1, health 2" in r.stdout
    assert all(rec["conditions"][c]["complete"] for c in CONDITIONS)


def test_pool_candidates_drop_only_a_named_family_outside_the_list():
    fams = ("lookup", "budget")
    pool = [{"id": "a", "family": "lookup"}, {"id": "b", "family": "health"}, {"id": "c", "family": "budget"},
            {"id": "d", "family": "health"}, {"id": "e"}, {"id": "f", "family": ""}, {"id": "g", "family": 3}]
    keep, skipped = eval_job.pool_candidates(pool, fams)
    assert [s["id"] for s in keep] == ["a", "c", "e", "f", "g"] and skipped == {"health": 2}
    assert eval_job.pool_candidates(pool[:1], fams) == (pool[:1], {})


def drop_family(path: Path, n: int) -> None:
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    del rows[n]["family"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@ahead_of("test_a_shot_pool_row_with_no_family_still_refuses_the_job")
def _ahead_pool_no_family(a: Ahead) -> None:
    start_on_items(a, "pool-no-family", lambda items: drop_family(items / "train.jsonl", 3))


def test_a_shot_pool_row_with_no_family_still_refuses_the_job(ahead):
    """Only a named, unscored family is dropped; a row without one is malformed and agent.shots refuses it."""
    leg = ahead.take("pool-no-family")
    out, r = leg.out, leg.r
    assert r.returncode == eval_job.CONFIG_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
    assert "items.shots:" in r.stderr and "is not in" in r.stderr and "(refuse:eval-config)" in r.stderr
    assert not [p for p in out.glob("*") if p.name.startswith(("part-", "transcript-", "REPORT", "dry-adapter"))]


@ahead_of("test_an_item_file_row_with_no_family_still_refuses_the_job")
def _ahead_item_no_family(a: Ahead) -> None:
    start_on_items(a, "item-no-family", lambda items: drop_family(items / "test-year.jsonl", 0))


def test_an_item_file_row_with_no_family_still_refuses_the_job(ahead):
    """The pool's drop is the pool's only: an item file's family check (stratum: a family and lang to sample by) is
    unchanged and refuses before any model loads."""
    leg = ahead.take("item-no-family")
    out, r = leg.out, leg.r
    assert r.returncode == eval_job.CONFIG_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
    assert "has no family and lang to sample by" in r.stderr and "(refuse:eval-config)" in r.stderr
    assert "items over" not in r.stdout
    assert not [p for p in out.glob("*") if p.name.startswith(("part-", "transcript-", "REPORT", "dry-adapter"))]


def test_a_shot_pool_with_another_sha256_refuses_the_real_job_before_any_model_loads(node_env, tmp_path, monkeypatch):
    """A real run's path, the hub and the model stubbed: the pool is fetched at its own revision, and a file that does
    not hash to [items.shots] sha256 refuses before the snapshot or the model is touched."""
    import huggingface_hub

    keys = node_env
    items = dry_files(tmp_path)
    cfg = eval_job.load_config(CONFIG)
    # The split files pass (their pins set to the fixture's bytes); the pool keeps the real pin, which they miss.
    for s, ent in cfg["items"]["split"].items():
        ent["sha256"] = hashlib.sha256((items / f"{s}.jsonl").read_bytes()).hexdigest()
    asked = []

    def download(repo, file, repo_type, revision, token):
        asked.append((repo, file, revision))
        return str(items / Path(file).name)

    def never(*a, **k):
        raise AssertionError("reached past the shot pool")

    real_root = eval_job.harness_root
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(eval_job, "harness_root", lambda dry: real_root(True))
    for name in ("restore_snapshot", "dry_base", "model_templates"):
        monkeypatch.setattr(eval_job, name, never)
    monkeypatch.setattr(eval_job.lora, "download_model", never)
    monkeypatch.setattr(eval_job.lora, "load_model", never)
    vault = keys.vault(keys.root / "out")
    hb = type("HB", (), {"update": lambda self, **kw: None})()
    args = argparse.Namespace(dry_run=False, dry_items=None, dry_shots=None)
    try:
        with pytest.raises(eval_job.ConfigError, match="items.shots: the downloaded file does not match its sha256"):
            eval_job.run_job(args, cfg, vault, None, None, hb, 0.0)
    finally:
        vault.close()
    assert asked == [("futuros/clara", f"data/gov-sft-v1/{s}.jsonl", ITEMS_REV) for s in SPLITS] + \
        [("futuros/clara", SHOTS["file"], SHOTS["revision"])]


def test_the_fingerprint_changes_with_the_shots():
    cfg = eval_job.load_config(CONFIG, dry=True)
    items = {"test-year": {"items_sha256": "0" * 64, "sample": {"ids_sha256": "1" * 64, "strata": {"a/es": 1}}}}
    pack = {"sha256": "2" * 64}
    rec = {"file_sha256": "3" * 64, "conditions": {"tools-base-k9": {"ids": ["a", "b"], "by_lang": {"es": ["a", "b"]},
                                                                      "sha256": "4" * 64, "k": 9, "seed": 0}}}
    other = json.loads(json.dumps(rec))
    other["conditions"]["tools-base-k9"]["ids"] = ["a", "c"]
    assert len({eval_job.fingerprint(cfg, True, pack, items, r) for r in (None, rec, other)}) == 3
    assert eval_job.fingerprint(cfg, True, pack, items, rec) == \
        eval_job.fingerprint(cfg, True, pack, items, json.loads(json.dumps(rec)))
    # The skip count is account, not identity: a pool with no unscored rows keeps the fingerprint runs started under.
    counted = json.loads(json.dumps(rec))
    counted["pool_skipped_families"] = {}
    counted["conditions"]["tools-base-k9"]["pool_skipped_families"] = {}
    assert eval_job.fingerprint(cfg, True, pack, items, counted) == eval_job.fingerprint(cfg, True, pack, items, rec)


@ahead_of("test_a_kill_after_condition_one_resumes_at_condition_two_and_leaves_it_untouched")
def _ahead_kill_after_condition_one(a: Ahead) -> None:
    keys = a.keys("kill-after-condition-one")
    out = keys.root / "out"
    killed, resumed = eval_leg(keys, out, "--kill-after-items", "6"), eval_leg(keys, out)

    def drill() -> SimpleNamespace:
        r = killed.run()
        assert r.returncode == eval_job.SIGNAL_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
        assert "(refuse:stopped)" in r.stderr
        first = out / "transcript-closed-book-base.jsonl.age"
        assert first.is_file() and not list(out.glob("transcript-tools-*")) and not list(out.glob("part-tools-*"))
        return SimpleNamespace(first=first, before=first.read_bytes(), r=resumed.run())
    a.start("kill-after-condition-one", keys, drill)


def test_a_kill_after_condition_one_resumes_at_condition_two_and_leaves_it_untouched(ahead):
    leg = ahead.take("kill-after-condition-one")
    keys, out, first, before, r = leg.keys, leg.out, leg.first, leg.before, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "eval: closed-book-base already done (6 items), left as written" in r.stdout
    assert "eval: resuming at tools-base, item 1 of 6" in r.stdout
    assert "closed-book-base item" not in r.stdout
    assert first.read_bytes() == before
    rec = json.loads(keys.decrypt(out / "record.json.age"))
    assert [s["exit"] for s in rec["sessions"]] == [143, 0]
    assert rec["sessions"][1]["resumed_at"] == {"condition": "tools-base", "item": 0}
    assert all(len(rows_of(keys, out / f"transcript-{c}.jsonl.age")) == 7 for c in CONDITIONS)


@ahead_of("test_a_kill_between_two_parts_resumes_to_the_rows_of_an_uninterrupted_run")
def _ahead_kill_between_two_parts(a: Ahead) -> None:
    keys = a.keys("kill-between-two-parts")
    out, small = keys.root / "out", small_config(keys.root)
    killed, resumed = eval_leg(keys, out, "--kill-after-items", "9", config=small), eval_leg(keys, out, config=small)

    def drill() -> SimpleNamespace:
        reference = a.reference()
        r = killed.run()
        assert r.returncode == eval_job.SIGNAL_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
        parts = sorted(p.name for p in out.glob("part-tools-base-*"))
        assert parts == ["part-tools-base-000002.age", "part-tools-base-000003.age"]
        # Each part holds only the rows since the one before it.
        assert [r["id"] for r in rows_of(keys, out / parts[0])] == [r["id"] for r in reference["tools-base"][:2]]
        assert rows_of(keys, out / parts[1]) == reference["tools-base"][2:3]
        return SimpleNamespace(r=resumed.run())
    a.start("kill-between-two-parts", keys, drill)


def test_a_kill_between_two_parts_resumes_to_the_rows_of_an_uninterrupted_run(ahead, reference):
    leg = ahead.take("kill-between-two-parts")
    keys, out, r = leg.keys, leg.out, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "eval: resuming at tools-base, item 4 of 6" in r.stdout
    assert transcripts(keys, out) == reference


# --- uploads ---------------------------------------------------------------------------------------------------------

RECORD_NAME = "record.json.age"


def start_on_store(a: Ahead, name: str, *extra: str, bad: str = "", every: int = 2, **kw) -> None:
    """A run under small_config(every) against a DirStore at keys.root / "hub" (run_store), failing `bad`."""
    keys = a.keys(name)
    out, store, small = keys.root / "out", keys.root / "hub", small_config(keys.root, every)
    a.start(name, keys, store_leg(keys, out, store, small, *extra, fail=bad, **kw).run, store=store, small=small,
            bad=bad)


@ahead_of("test_a_part_the_store_400s_three_times_lands_on_the_fourth_attempt_and_the_run_ends_0")
def _ahead_store_400_three_times(a: Ahead) -> None:
    start_on_store(a, "store-400-three-times", bad="part-closed-book-base-000004.age", mode="400", times=3)


def test_a_part_the_store_400s_three_times_lands_on_the_fourth_attempt_and_the_run_ends_0(ahead, reference):
    """The second part fails with 400 on three attempts and lands on the fourth: all four conditions complete, every
    part and the final record are on the store, the record lists them all as uploaded, no record reached the store
    before a file it names, and the job exits 0."""
    leg = ahead.take("store-400-three-times")
    keys, out, store, bad, r = leg.keys, leg.out, leg.store, leg.bad, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith(f"hub: upload of {bad}")]
    print("\n400 three times, hub lines:\n" + "\n".join(lines))
    assert lines == [f"hub: upload of {bad} failed (400 BadRequest), attempt {i} of 6, next in {s} s"
                     for i, s in ((1, 5), (2, 15), (3, 60))]
    assert "detail that must not be logged" not in r.stdout + r.stderr and "(refuse:" not in r.stderr
    assert "skipped after" not in r.stderr and "kept first in the queue" not in r.stderr
    prefix = store / "runs" / HUB_JOB
    rec = json.loads(keys.decrypt(out / RECORD_NAME))
    assert [s["exit"] for s in rec["sessions"]] == [0] and rec["sessions"][0]["upload_failed"] is None
    assert rec["sessions"][0]["upload_skipped"] == [] and not any("upload_skipped" in e
                                                                  for e in rec["checkpoints"].values())
    assert len(rec["checkpoints"]) == 3 * len(CONDITIONS) and all(rec["conditions"][c]["complete"] for c in CONDITIONS)
    assert all(e["status"] == "uploaded" for e in rec["checkpoints"].values())
    names = set(rec["checkpoints"]) | {f"transcript-{c}.jsonl.age" for c in CONDITIONS} | \
        {o["path"] for o in rec["outputs"]} | {RECORD_NAME}
    for n in names:
        assert (prefix / n).read_bytes() == (out / n).read_bytes(), n
    order = upload_order(store)
    assert order[-1].name.endswith(RECORD_NAME) and order[-1].read_bytes() == (out / RECORD_NAME).read_bytes()
    landed: set[str] = set()
    for p in order:
        name = p.name[5:]
        if name == RECORD_NAME:
            hub_rec = json.loads(keys.decrypt(p))
            named = set(hub_rec["checkpoints"]) | {o["path"] for o in hub_rec.get("outputs", [])} | \
                {f"transcript-{c}.jsonl.age" for c, st in hub_rec["conditions"].items() if st.get("complete")}
            assert named <= landed, (p.name, named - landed)
        landed.add(name)
    parts = [p.name[5:] for p in order if p.name[5:].startswith("part-")]
    assert parts == sorted(parts, key=lambda n: (CONDITIONS.index(eval_job.PART_RE.fullmatch(n)["cond"]), n))
    assert transcripts(keys, out) == reference

SLOW_STORE_DELAY = 1.5


@ahead_of("test_a_slow_store_does_not_hold_up_the_items")
def _ahead_slow_store(a: Ahead) -> None:
    start_on_store(a, "slow-store", "--heartbeat-interval", "0.5", every=1, delay=SLOW_STORE_DELAY)


def test_a_slow_store_does_not_hold_up_the_items(ahead, reference):
    """A part every item and a store that takes 1.5 s per upload: the generating thread pays only the local write
    (session.checkpoints, measured around write_part), the uploads run behind it, and the heartbeat's companion line
    shows the upload in flight."""
    import heartbeat

    leg = ahead.take("slow-store")
    keys, out, store, delay, r = leg.keys, leg.out, leg.store, SLOW_STORE_DELAY, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rec = json.loads(keys.decrypt(out / "record.json.age"))
    cp = rec["sessions"][-1]["checkpoints"]
    n_parts = 6 * len(CONDITIONS)  # a part every item: 6 fixture items per condition
    # below one upload, not "fast": an upload on this thread costs >= delay, and wall time swings with the operator host load
    assert cp["n"] == n_parts and cp["max_s"] < delay, cp
    print(f"\ncheckpoint cost to the generating thread, store at {delay} s per upload: {cp}")
    parts = {n for n in rec["checkpoints"]}
    assert len(parts) == n_parts and all(e["status"] == "uploaded" for e in rec["checkpoints"].values())
    prefix = store / "runs" / HUB_JOB
    for n in parts | {f"transcript-{c}.jsonl.age" for c in CONDITIONS} | {"REPORT.md.age", "summary.json.age",
                                                                           "record.json.age"}:
        assert (prefix / n).read_bytes() == (out / n).read_bytes(), n
    lines = r.stdout.splitlines()
    assert any(re.fullmatch(r"eval: upload uploading \d+s, \d+ waiting", ln) for ln in lines)
    assert any(re.fullmatch(r"eval: upload idle, 0 waiting", ln) for ln in lines)
    assert all(heartbeat.PROGRESS_RE.fullmatch(ln) for ln in lines if ln.startswith("hb "))
    assert transcripts(keys, out) == reference


def check_no_record_before_its_files(keys, store: Path) -> None:
    """No record reached the store before a file it names: a part marked uploaded, a complete condition's transcript or
    an output."""
    landed: set[str] = set()
    for p in upload_order(store):
        name = p.name[5:]
        if name == RECORD_NAME:
            hub_rec = json.loads(keys.decrypt(p))
            named = {n for n, e in hub_rec["checkpoints"].items() if e["status"] == "uploaded"} | \
                {o["path"] for o in hub_rec.get("outputs", [])} | \
                {f"transcript-{c}.jsonl.age" for c, st in hub_rec["conditions"].items() if st.get("complete")}
            assert named <= landed, (p.name, named - landed)
        landed.add(name)


@ahead_of("test_a_part_the_store_refuses_forever_is_skipped_and_every_other_file_lands")
def _ahead_store_refuses_forever(a: Ahead) -> None:
    start_on_store(a, "store-refuses-forever", bad="part-tools-base-000004.age", mode="400")


def test_a_part_the_store_refuses_forever_is_skipped_and_every_other_file_lands(ahead, reference):
    """A store that answers 400 to one mid-run part on every attempt, whatever its bytes (testbed, Nov 2026/11:
    part-tools-base-000256 over 17 passes in two processes): after its second failed pass the part leaves the queue,
    local-only in the record with upload_skipped, and every other part, the transcripts, the report, the summary and
    the record land; no record reaches the store before a file it names; exit 0. A rerun with every condition complete
    tries the skipped part once and leaves it, exit 0."""
    leg = ahead.take("store-refuses-forever")
    keys, out, store, small, bad, r = leg.keys, leg.out, leg.store, leg.small, leg.bad, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    skip = f"hub: {bad} skipped after 2 failed passes (400 BadRequest); later files go ahead"
    print("\nskip run, hub lines for the part:\n" + "\n".join(
        ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("hub:") and bad in ln))
    assert skip in r.stderr.splitlines()
    assert sum(f"hub: upload of {bad} failed (400 BadRequest), attempt" in ln for ln in r.stdout.splitlines()) == 12
    assert "(refuse:" not in r.stderr and "detail that must not be logged" not in r.stdout + r.stderr
    prefix = store / "runs" / HUB_JOB
    rec = json.loads(keys.decrypt(out / RECORD_NAME))
    assert [s["exit"] for s in rec["sessions"]] == [0]
    assert rec["sessions"][0]["upload_failed"] is None and rec["sessions"][0]["upload_skipped"] == [bad]
    assert rec["checkpoints"][bad]["status"] == "local-only"
    assert rec["checkpoints"][bad]["upload_skipped"] == "400 BadRequest"
    assert (out / bad).is_file() and not (prefix / bad).exists()
    others = {n for n in rec["checkpoints"] if n != bad}
    assert len(others) == 3 * len(CONDITIONS) - 1
    assert all(rec["checkpoints"][n]["status"] == "uploaded" for n in others)
    for n in others | {f"transcript-{c}.jsonl.age" for c in CONDITIONS} | {o["path"] for o in rec["outputs"]} | \
            {RECORD_NAME}:
        assert (prefix / n).read_bytes() == (out / n).read_bytes(), n
    order = [p.name[5:] for p in upload_order(store)]
    assert order.index("part-tools-base-000006.age") < order.index("transcript-tools-base.jsonl.age")
    check_no_record_before_its_files(keys, store)
    assert transcripts(keys, out) == reference

    r = run_store(keys, out, store, small, fail=bad, mode="400")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert f"hub: upload of {bad} failed (400 BadRequest), attempt 1 of 1" in r.stdout.splitlines()
    assert f"hub: {bad} skipped after 1 failed pass (400 BadRequest); later files go ahead" in r.stderr.splitlines()
    assert "tools-base item" not in r.stdout
    rec = json.loads(keys.decrypt(out / RECORD_NAME))
    assert [s["exit"] for s in rec["sessions"]] == [0, 0] and rec["checkpoints"][bad]["status"] == "local-only"
    assert (prefix / RECORD_NAME).read_bytes() == (out / RECORD_NAME).read_bytes()
    check_no_record_before_its_files(keys, store)

    # A record from a cut before the skip (bd2c06d): the part is local-only with no upload_skipped, so the rerun
    # queues it for a full pass of real waits (560 s) before the end's drain. drain() wakes that pass, which ends on
    # FINAL_RETRY, and the second pass skips the part well inside --upload-wait.
    del rec["checkpoints"][bad]["upload_skipped"]
    vault = keys.vault(out)
    vault.write_text(RECORD_NAME, json.dumps(rec, indent=1, sort_keys=True) + "\n")
    vault.close()
    r = run_store(keys, out, store, small, "--upload-wait", "60", fail=bad, mode="400", real_pause=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    lines = r.stdout.splitlines()
    print("\nrerun of a pre-skip record, real waits, hub lines for the part:\n" + "\n".join(
        ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("hub:") and bad in ln))
    assert f"hub: upload of {bad} failed (400 BadRequest), attempt 1 of 6, next in 5 s" in lines
    assert f"hub: end of run; {bad} gets 3 more attempt(s) in this pass" in lines
    assert f"hub: {bad} skipped after 2 failed passes (400 BadRequest); later files go ahead" in r.stderr.splitlines()
    assert "left local-only" not in r.stderr and "still pending" not in r.stdout
    rec = json.loads(keys.decrypt(out / RECORD_NAME))
    assert [s["exit"] for s in rec["sessions"]] == [0, 0, 0] and rec["sessions"][-1]["upload_skipped"] == [bad]
    assert rec["checkpoints"][bad]["upload_skipped"] == "400 BadRequest"
    assert (prefix / RECORD_NAME).read_bytes() == (out / RECORD_NAME).read_bytes()
    check_no_record_before_its_files(keys, store)


@ahead_of("test_a_transcript_ciphertext_the_store_refuses_is_encrypted_again_and_lands")
def _ahead_transcript_reencrypted(a: Ahead) -> None:
    start_on_store(a, "transcript-reencrypted", bad="transcript-tools-base.jsonl.age", mode="400", times=-2)


def test_a_transcript_ciphertext_the_store_refuses_is_encrypted_again_and_lands(ahead, reference):
    """A store that answers 400 to one transcript's first ciphertext on every attempt and takes any other bytes: after
    two failed passes the transcript leaves the queue (the next condition's parts go ahead), and at the end it is
    encrypted again, lands, and the record's sha256 for it is the stored bytes'; exit 0."""
    leg = ahead.take("transcript-reencrypted")
    keys, out, store, bad, r = leg.keys, leg.out, leg.store, leg.bad, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    lines = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("hub:") and bad in ln]
    print("\nre-encrypt run, hub lines for the transcript:\n" + "\n".join(lines))
    assert f"hub: {bad} left for the end of the run after 2 failed passes (400 BadRequest); later files go ahead" \
        in r.stderr.splitlines()
    m = re.search(rf"^hub: {re.escape(bad)} re-encrypted after 400 BadRequest; new sha256 ([0-9a-f]{{12}})$", r.stdout,
                  re.M)
    assert m, r.stdout[-3000:]
    assert "(refuse:" not in r.stderr
    prefix = store / "runs" / HUB_JOB
    rec = json.loads(keys.decrypt(out / RECORD_NAME))
    stored = hashlib.sha256((prefix / bad).read_bytes()).hexdigest()
    assert rec["conditions"]["tools-base"]["file_entry"]["sha256"] == stored and stored.startswith(m[1])
    assert (prefix / bad).read_bytes() == (out / bad).read_bytes()
    assert json.loads(keys.decrypt(prefix / RECORD_NAME)) == rec and [s["exit"] for s in rec["sessions"]] == [0]
    assert all(e["status"] == "uploaded" for e in rec["checkpoints"].values())
    order = [p.name[5:] for p in upload_order(store)]
    assert order.index("part-tools-base-k9-000002.age") < order.index(bad)
    check_no_record_before_its_files(keys, store)
    assert rows_of(keys, prefix / bad)[1:] == reference["tools-base"]
    assert transcripts(keys, out) == reference


@ahead_of("test_a_kill_after_a_skipped_part_resumes_from_the_hub_with_nothing_local")
def _ahead_kill_after_skipped_part(a: Ahead) -> None:
    keys = a.keys("kill-after-skipped-part")
    out, store, small = keys.root / "out", keys.root / "hub", small_config(keys.root)
    bad = "part-tools-base-000004.age"
    killed = store_leg(keys, out, store, small, "--kill-after-items", "11", fail=bad, mode="400")
    rerun = store_leg(keys, out, store, small, fail=bad, mode="400")

    def drill() -> SimpleNamespace:
        r = killed.run()
        assert r.returncode == eval_job.SIGNAL_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
        assert f"hub: {bad} skipped after 2 failed passes (400 BadRequest); later files go ahead" in \
            r.stderr.splitlines()
        prefix = store / "runs" / HUB_JOB
        hub_rec = json.loads(keys.decrypt(prefix / RECORD_NAME))
        assert hub_rec["checkpoints"][bad]["status"] == "local-only" and "upload_skipped" in hub_rec["checkpoints"][bad]
        assert (prefix / "part-tools-base-000005.age").is_file() and not (prefix / bad).exists()
        check_no_record_before_its_files(keys, store)

        wipe_node(out, keys.shm)
        return SimpleNamespace(bad=bad, r=rerun.run())
    a.start("kill-after-skipped-part", keys, drill)


def test_a_kill_after_a_skipped_part_resumes_from_the_hub_with_nothing_local(ahead, reference):
    """SIGTERM after tools-base's item 5, once its part 4 (refused with 400 whatever its bytes) is skipped and part 5
    queued; the output dir and the tmpfs are wiped. The rerun fetches the record from the hub, which lists the skipped
    part local-only, resumes after the last part on the hub (item 3) and ends with the rows of an uninterrupted run."""
    leg = ahead.take("kill-after-skipped-part")
    keys, out, bad, r = leg.keys, leg.out, leg.bad, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "lora: run record fetched from the hub" in r.stdout
    assert f"eval: {bad} missing or not matching the record; its items run again" in r.stdout
    assert "eval: resuming at tools-base, item 3 of 6" in r.stdout
    assert transcripts(keys, out) == reference


class Status(Exception):
    """An HTTP failure as huggingface_hub raises it: the status on .response, text that may echo a URL."""

    def __init__(self, code: int, headers=None) -> None:
        super().__init__(f"{code} detail that must not be logged")
        self.response = SimpleNamespace(status_code=code) if headers is None else \
            SimpleNamespace(status_code=code, headers=headers)


class BadHeaders:
    def get(self, key):
        raise RuntimeError("unreadable")


@pytest.mark.parametrize("exc, label", [
    (Status(400, {"X-Error-Code": "BadRequest"}), "400 BadRequest"),
    (Status(404, {"x-error-code": "RepoNotFound"}), "404 RepoNotFound"),
    (Status(400), "400"),
    (Status(400, {}), "400"),
    (Status(503, {"X-Error-Code": "Bad Request"}), "503"),
    (Status(403, {"X-Error-Code": "Gated-Repo"}), "403"),
    (Status(400, {"X-Error-Code": "a" * 41}), "400"),
    (Status(400, {"X-Error-Code": "a" * 40}), "400 " + "a" * 40),
    (Status(400, {"X-Error-Code": ""}), "400"),
    (Status(400, {"X-Error-Code": "BadRequest\n"}), "400"),
    (Status(400, {"X-Error-Code": "Señal"}), "400"),
    (Status(400, {"X-Error-Code": 7}), "400"),
    (Status(400, BadHeaders()), "400"),
    (ConnectionError("detail that must not be logged"), "network error, ConnectionError"),
    (eval_job.hub.HubError("detail that must not be logged"), "refused by hub.py"),
])
def test_hub_reason_adds_only_a_bare_word_x_error_code(exc, label):
    assert eval_job.hub.reason(exc) == label


@pytest.mark.parametrize("exc, retry", [
    *((Status(c), True) for c in (400, 408, 409, 425, 429, 500, 502, 503, 504, 599)),
    *((Status(c), False) for c in (401, 403, 404, 410, 413, 422)),
    (ConnectionError("x"), True), (TimeoutError("x"), True),
    (eval_job.hub.HubError("x"), False), (eval_job.hub.MalformedToken("x"), False),
])
def test_hub_retryable(exc, retry):
    assert eval_job.hub.retryable(exc) is retry


FOREVER = -1


class FlakyStore:
    """Fails `fail[name]` = (exception, n) the first n times that name is tried (FOREVER: every time)."""

    def __init__(self, **fail) -> None:
        self.fail, self.calls, self.landed = fail, [], []

    def upload(self, path: Path, path_in_repo: str) -> None:
        name = Path(path_in_repo).name
        self.calls.append(name)
        exc, n = self.fail.get(name.replace(".", "_"), (None, 0))
        if exc is not None and (n == FOREVER or self.calls.count(name) <= n):
            raise exc
        self.landed.append(name)


@pytest.fixture
def slept(monkeypatch):
    got: list[float] = []
    real = time.sleep

    def sleep(s: float) -> None:
        # time.sleep is process-wide: the ahead pool's subprocess waits keep the real one and are not recorded.
        real(s) if threading.current_thread().name.startswith(AHEAD_THREAD) else got.append(s)

    monkeypatch.setattr(eval_job.time, "sleep", sleep)
    monkeypatch.setattr(eval_job, "pause", lambda wake, s: got.append(s) or wake.is_set())
    return got


def uploads(store) -> eval_job.Uploads:
    return eval_job.Uploads(store, "runs/x/", {"checkpoints": {}, "conditions": {}})


def wait_until(cond, timeout: float = 10.0) -> None:
    """Poll without time.sleep, which `slept` replaces."""
    import threading
    import time

    end, tick = time.monotonic() + lib.T(timeout), threading.Event()
    while not cond():
        assert time.monotonic() < end, "timed out"
        tick.wait(0.01)


@pytest.mark.parametrize("exc", [Status(400, {"X-Error-Code": "BadRequest"}), Status(408), Status(409), Status(425),
                                 Status(429), Status(500), Status(503), ConnectionError("x")])
def test_a_transient_failure_is_retried_on_the_schedule_and_later_files_wait(tmp_path, slept, capsys, exc):
    store = FlakyStore(a_age=(exc, 3))
    up = uploads(store)
    up.put(tmp_path / "a.age")
    up.put(tmp_path / "b.age")
    assert up.drain(10) and up.failed is None and up.held is None
    assert store.landed == ["a.age", "b.age"] and store.calls == ["a.age"] * 4 + ["b.age"]
    assert slept == list(eval_job.UPLOAD_RETRY[:3])
    why = eval_job.hub.reason(exc)
    assert capsys.readouterr().out.splitlines()[:3] == [
        f"hub: upload of a.age failed ({why}), attempt {i} of 6, next in {s} s" for i, s in ((1, 5), (2, 15), (3, 60))]


@pytest.mark.parametrize("exc, why", [(Status(401), "401"), (Status(403), "403"), (Status(404), "404"),
                                      (Status(413), "413"), (eval_job.hub.HubError("x"), "refused by hub.py")])
def test_a_refusal_is_not_retried_and_stops_the_thread_as_before(tmp_path, slept, capsys, exc, why):
    store = FlakyStore(a_age=(exc, FOREVER))
    up = uploads(store)
    up.put(tmp_path / "a.age")
    up.put(tmp_path / "b.age")
    assert not up.drain(10)
    assert store.calls == ["a.age"] and not store.landed and not slept
    assert up.failed == f"a.age ({why})" and up.state()[0] == "failed"
    err = capsys.readouterr()
    assert f"hub: upload of a.age failed ({why}); it and later files stay local-only" in err.err
    assert "attempt" not in err.out


def test_a_file_that_fails_a_whole_pass_is_held_and_retried_when_the_next_file_is_put(tmp_path, slept, capsys):
    store = FlakyStore(a_age=(Status(400), 7))
    up = uploads(store)
    up.put(tmp_path / "a.age")
    wait_until(lambda: up.held is not None)
    assert up.held == "a.age (400)" and up.state() == ("retrying", 0.0, 1) and up.failed is None
    assert store.calls == ["a.age"] * 6 and slept == list(eval_job.UPLOAD_RETRY)
    up.put(tmp_path / "b.age")
    assert up.drain(10) and up.held is None
    assert store.landed == ["a.age", "b.age"] and store.calls == ["a.age"] * 8 + ["b.age"]
    out = capsys.readouterr()
    assert "hub: upload of a.age failed (400), attempt 6 of 6, next with the next file or at the end" in out.out
    assert "hub: upload of a.age failed (400); kept first in the queue, later files wait behind it" in out.err
    assert "hub: a.age uploaded after an earlier failed pass (a.age (400))" in out.out


def test_drain_tries_a_held_file_once_more_and_reports_it_still_local(tmp_path, slept, capsys):
    store = FlakyStore(a_age=(Status(400), FOREVER))
    up = uploads(store)
    up.put(tmp_path / "a.age")
    wait_until(lambda: up.held is not None)
    up.put(tmp_path / "b.age")
    assert not up.drain(10)
    up.close()
    assert not store.landed and set(store.calls) == {"a.age"} and len(store.calls) in (12, 18)
    assert up.held == "a.age (400)" and up.failed is None
    assert "hub: 2 upload(s) left local-only behind a.age (400)" in capsys.readouterr().err


PART_A, PART_B = "part-c-000002.age", "part-c-000004.age"


def part_uploads(store) -> eval_job.Uploads:
    return eval_job.Uploads(store, "runs/x/", {"checkpoints": {PART_A: {"status": "local-only"},
                                                               PART_B: {"status": "local-only"}}, "conditions": {}})


def test_a_part_whose_second_pass_fails_is_skipped_and_the_next_file_goes_ahead(tmp_path, slept, capsys):
    store = FlakyStore(**{PART_A.replace(".", "_"): (Status(400), FOREVER)})
    up = part_uploads(store)
    up.put(tmp_path / PART_A)
    wait_until(lambda: up.held is not None)
    assert up.held == f"{PART_A} (400)" and store.calls == [PART_A] * 6
    up.put(tmp_path / PART_B)
    wait_until(lambda: PART_B in store.landed)  # before drain(), which would shorten a pass that has not started
    assert up.drain(10) and up.held is None and up.failed is None
    assert store.calls == [PART_A] * 12 + [PART_B] and store.landed == [PART_B]
    assert up.skipped == [PART_A] and up.record["checkpoints"][PART_A] == {"status": "local-only",
                                                                         "upload_skipped": "400"}
    assert up.record["checkpoints"][PART_B]["status"] == "uploaded"
    out = capsys.readouterr()
    assert f"hub: upload of {PART_A} failed (400), attempt 6 of 6" in out.out.splitlines()
    assert f"hub: {PART_A} skipped after 2 failed passes (400); later files go ahead" in out.err.splitlines()


def test_a_quick_part_gets_one_attempt_and_a_transcript_is_handed_to_the_end(tmp_path, slept, capsys):
    t = "transcript-c.jsonl.age"
    store = FlakyStore(**{PART_A.replace(".", "_"): (Status(400), FOREVER), t.replace(".", "_"): (Status(503), FOREVER)})
    up = part_uploads(store)
    up.put(tmp_path / PART_A, quick=True)
    up.put(tmp_path / t, checkpoint=False, quick=True)
    up.put(tmp_path / PART_B)
    assert up.drain(10) and not slept
    assert store.calls == [PART_A, t, PART_B] and store.landed == [PART_B]
    assert up.skipped == [PART_A] and up.take_deferred() == [tmp_path / t] and up.take_deferred() == []
    err = capsys.readouterr().err.splitlines()
    assert f"hub: {PART_A} skipped after 1 failed pass (400); later files go ahead" in err
    assert f"hub: {t} left for the end of the run after 1 failed pass (503); later files go ahead" in err


def test_after_drain_a_held_part_gets_a_short_second_pass(tmp_path, slept):
    """The end's drain must settle a held part inside --upload-wait (300 s), not after another 560 s pass."""
    store = FlakyStore(**{PART_A.replace(".", "_"): (Status(400), FOREVER)})
    up = part_uploads(store)
    up.put(tmp_path / PART_A)
    wait_until(lambda: up.held is not None)
    assert up.drain(10) and up.skipped == [PART_A]
    assert slept == [*eval_job.UPLOAD_RETRY, *eval_job.FINAL_RETRY] and len(store.calls) == 6 + 3


def test_drain_wakes_a_part_pass_in_its_waits_and_ends_it_on_the_short_schedule(tmp_path, slept, monkeypatch, capsys):
    """A part's first pass is in its 60 s wait when the end's drain begins (a complete rerun queues a local-only part
    for a full 560 s pass seconds before drain): drain wakes it, the pass ends on FINAL_RETRY, the second pass skips
    the part and the file behind it lands, all inside drain's timeout."""
    import threading

    waiting = threading.Event()

    def pause(wake, s):
        slept.append(s)
        if s == eval_job.UPLOAD_RETRY[2]:
            waiting.set()
            return wake.wait(lib.T(60))
        return wake.is_set()

    monkeypatch.setattr(eval_job, "pause", pause)
    store = FlakyStore(**{PART_A.replace(".", "_"): (Status(400), FOREVER)})
    up = part_uploads(store)
    up.put(tmp_path / PART_A)
    up.put(tmp_path / PART_B)
    wait_until(waiting.is_set)
    assert store.calls == [PART_A] * 3 and up.held is None
    assert up.drain(10) and up.skipped == [PART_A] and up.held is None and up.failed is None
    assert store.calls == [PART_A] * (6 + 3) + [PART_B] and store.landed == [PART_B]
    assert slept == [*eval_job.UPLOAD_RETRY[:3], *eval_job.FINAL_RETRY, *eval_job.FINAL_RETRY]
    out = capsys.readouterr()
    assert f"hub: end of run; {PART_A} gets 3 more attempt(s) in this pass" in out.out.splitlines()
    assert f"hub: upload of {PART_A} failed (400), attempt 6 of 6, next with the next file or at the end" \
        in out.out.splitlines()
    assert f"hub: {PART_A} skipped after 2 failed passes (400); later files go ahead" in out.err.splitlines()


def test_drain_does_not_shorten_the_record_or_another_file(tmp_path, slept, monkeypatch):
    """Only parts and transcripts are woken: a held record or other file keeps its own schedule."""
    calls = []
    monkeypatch.setattr(eval_job, "pause", lambda wake, s: calls.append(s) or True)
    store = FlakyStore(a_age=(Status(400), 3))
    up = uploads(store)
    up.put(tmp_path / "a.age")
    assert up.drain(10) and store.landed == ["a.age"] and not calls
    assert slept == list(eval_job.UPLOAD_RETRY[:3])


@ahead_of("test_a_kill_inside_the_k_shot_condition_resumes_with_the_same_shots")
def _ahead_kill_inside_k_shot(a: Ahead) -> None:
    keys = a.keys("kill-inside-k-shot")
    out = keys.root / "out"
    small = keys.root / "eval-small.toml"
    small.write_text(CONFIG.read_text().replace("checkpoint_items = 25", "checkpoint_items = 2"))
    cmd = [sys.executable, str(BELLA / "eval_job.py"), "--config", str(small), "--dry-run", "--out", str(out)]
    env = job_env(keys)
    # 6 closed-book, 6 tools-base, then 3 of tools-base-k9: parts after its 2nd and 3rd items.
    killed, resumed = Leg(cmd + ["--kill-after-items", "15"], env, lib.T(600)), Leg(cmd, env, lib.T(600))

    def drill() -> SimpleNamespace:
        r = killed.run()
        assert r.returncode == eval_job.SIGNAL_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
        parts = sorted(p.name for p in out.glob("part-tools-base-k9-*"))
        assert parts == ["part-tools-base-k9-000002.age", "part-tools-base-k9-000003.age"]
        before = json.loads(keys.decrypt(out / "record.json.age"))["shots"]
        early = [row for p in parts for row in rows_of(keys, out / p)]
        return SimpleNamespace(before=before, early=early, r=resumed.run())
    a.start("kill-inside-k-shot", keys, drill)


def test_a_kill_inside_the_k_shot_condition_resumes_with_the_same_shots(ahead):
    leg = ahead.take("kill-inside-k-shot")
    keys, out, before, early, r = leg.keys, leg.out, leg.before, leg.early, leg.r
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "eval: resuming at tools-base-k9, item 4 of 6" in r.stdout
    rec = json.loads(keys.decrypt(out / "record.json.age"))
    assert rec["shots"] == before and [s["exit"] for s in rec["sessions"]] == [143, 0]
    meta, *rows = rows_of(keys, out / "transcript-tools-base-k9.jsonl.age")
    assert meta["shots"] == before["conditions"]["tools-base-k9"] and len(rows) == 6
    assert rows[:3] == early
    assert all(r["shots"] == meta["shots"]["by_lang"][r["lang"]] for r in rows)


# --- the adapter -----------------------------------------------------------------------------------------------------

@pytest.fixture
def node_env(keys, monkeypatch):
    for k, v in lib.make_env(keys).items():
        if k.startswith(("BELLA_", "CLARA_")):
            monkeypatch.setenv(k, v)
    return keys


def test_the_adapter_is_decrypted_only_into_the_job_tmpfs_dir_and_wiped(node_env, monkeypatch):
    keys = node_env
    out = keys.root / "out"
    vault = keys.vault(out)
    sft = eval_job.sft_config(eval_job.load_config(CONFIG, dry=True))
    ct = eval_job.write_dry_adapter(sft, vault, "dry-adapter.age")
    seen = []
    real = vault.decrypt_to_scratch

    def spy(rel, name):
        p = real(rel, name)
        seen.append((p, p.read_bytes()))
        return p

    monkeypatch.setattr(vault, "decrypt_to_scratch", spy)
    state, sha = eval_job.open_adapter(vault, ct)
    (plain_path, plain), = seen
    assert plain_path.parent.parent == keys.job_dir and plain_path.parent.name.startswith("scratch-")
    assert crypto.fs_type(plain_path.parent) in crypto.TMPFS and not plain_path.exists()
    assert hashlib.sha256(plain).hexdigest() == sha and state["adapter"]
    model = eval_job.apply_adapter(eval_job.dry_base(sft), state, sft, True, eval_job.torch.device("cpu"))
    assert set(eval_job.adapter_params(model)) == set(state["adapter"])
    vault.close()
    assert not list(keys.job_dir.iterdir())
    for p in every_file(keys.root, keys.shm):
        assert hashlib.sha256(p.read_bytes()).hexdigest() != sha, p


def test_after_a_run_no_plaintext_adapter_is_left_anywhere(full_run):
    keys, out, r = full_run.keys, full_run.out, full_run.r
    assert r.returncode == 0, r.stderr[-2000:]
    plain = hashlib.sha256(keys.decrypt(out / "dry-adapter.age")).hexdigest()
    assert not list(keys.job_dir.rglob("*"))
    for p in every_file(keys.root, keys.shm):
        assert hashlib.sha256(p.read_bytes()).hexdigest() != plain, p


def test_merged_and_unmerged_adapters_give_the_same_greedy_transcripts(node_env, tmp_path, request):
    """float32 on CPU, the fixture items, the dry adapter: the tools-lora condition's rows are the same with the PEFT
    wrapper and with the adapter merged into the base weights, whose logits sit far closer to each other than to the
    base's."""
    keys = node_env
    threads = eval_job.torch.get_num_threads()
    eval_job.torch.set_num_threads(min(4, os.cpu_count() or 1))  # as the dry run does
    request.addfinalizer(lambda: eval_job.torch.set_num_threads(threads))
    cfg = eval_job.load_config(CONFIG, dry=True)
    sft = eval_job.sft_config(cfg)
    h = eval_job.import_harness(*eval_job.harness_root(True))
    files, manifest_p, vdem_p, seed, templates = eval_job.dry_items(cfg, h, tmp_path)
    items = [it for s in cfg["items"]["split"] for it in h.items.load(files[s])[1]]
    env = h.Env.training(manifest_p, seed, vdem_p)
    ev, cpu = cfg["eval"], eval_job.torch.device("cpu")
    vault = keys.vault(keys.root / "out")
    state, sha = eval_job.open_adapter(vault, eval_job.write_dry_adapter(sft, vault, "a.age"))
    rec = {"run": "dry", "step": 1, "ciphertext_sha256": "0" * 64, "plaintext_sha256": sha}

    def run(net, adapter):
        net.generation_config.pad_token_id = eval_job.DryTokenizer.eos_token_id
        backend = eval_job.JobBackend(h, net, eval_job.DryTokenizer(), "dry", cfg["model"]["revision"],
                                      cfg["dry_run"]["max_new_tokens"], cpu, adapter)
        fmt = h.run.make_format(ev["format"], env, templates, ev["template_key"], ev["enums"])
        return h.run.run_condition("tools-lora", items, env, backend, fmt, seed=ev["seed"], max_turns=ev["max_turns"])

    probe = eval_job.torch.tensor([list(range(64))])
    peft = eval_job.apply_adapter(eval_job.dry_base(sft), state, sft, True, cpu)
    meta_u, unmerged = run(peft, rec)
    with eval_job.torch.no_grad():
        logits_u = peft(probe).logits
        with peft.disable_adapter():
            logits_b = peft(probe).logits
    merged_model = eval_job.merge_adapter(peft)
    assert not any("lora_" in n for n, _ in merged_model.named_parameters())
    assert type(merged_model).__module__.startswith("transformers.")
    meta_m, merged = run(merged_model, rec)
    with eval_job.torch.no_grad():
        logits_m = merged_model(probe).logits
    diff = (logits_m - logits_u).abs().max().item()
    print(f"\nmerged vs unmerged: {len(merged)} items, rows equal {merged == unmerged}, max |logit diff| {diff:.2e}")
    assert merged == unmerged and meta_m == meta_u and diff < 1e-4
    assert (logits_u - logits_b).abs().max().item() > 1e3 * diff  # the adapter does change the model
    vault.close()


def test_the_adapter_is_merged_only_when_no_later_condition_needs_the_base_and_the_fingerprint_says_so(monkeypatch):
    cond = lambda *a: [{"name": f"c{i}", "tools": True, "adapter": x} for i, x in enumerate(a)]  # noqa: E731
    assert eval_job.merges_adapter(cond(False, False, True)) and eval_job.merges_adapter(cond(True, True))
    assert not eval_job.merges_adapter(cond(False, True, False)) and not eval_job.merges_adapter(cond(False, False))
    cfg = eval_job.load_config(CONFIG, dry=True)
    assert eval_job.merges_adapter(cfg["eval"]["condition"])
    items = {"test-year": {"items_sha256": "0" * 64, "sample": {"ids_sha256": "1" * 64, "strata": {}}}}
    pack = {"sha256": "2" * 64}
    merged = eval_job.fingerprint(cfg, True, pack, items)
    monkeypatch.setattr(eval_job, "merges_adapter", lambda conditions: False)
    assert eval_job.fingerprint(cfg, True, pack, items) != merged


def test_an_adapter_for_another_key_or_config_is_refused(node_env):
    keys = node_env
    out = keys.root / "out"
    vault = keys.vault(out)
    cfg = eval_job.load_config(CONFIG, dry=True)
    sft = eval_job.sft_config(cfg)
    stranger = x25519.Identity.generate()
    other = Vault(out, job=keys.job_name, identity=stranger, recipients=[keys.operator.to_public(), stranger.to_public()])
    ct = eval_job.write_dry_adapter(sft, other, "other.age")
    with pytest.raises(eval_job.AdapterRefusal, match="does not open with this job's key"):
        eval_job.open_adapter(vault, ct)
    assert not list(vault.scratch.iterdir())  # nothing a failed decryption wrote is left
    state, _ = eval_job.open_adapter(vault, eval_job.write_dry_adapter(sft, vault, "mine.age"))
    state["fingerprint"] = "0" * 64
    with pytest.raises(eval_job.AdapterRefusal, match="another config"):
        eval_job.apply_adapter(eval_job.dry_base(sft), state, sft, True, eval_job.torch.device("cpu"))
    vault.close()
    other.close()


# --- the evalpack the job imports ------------------------------------------------------------------------------------

def test_a_checkout_imports_the_harness_from_the_repo_and_a_real_run_refuses_it(monkeypatch):
    checkout_only()
    root, prov = eval_job.harness_root(True)
    assert root == BELLA.parent and prov["source"] == "checkout" and len(prov["sha256"]) == 64
    with pytest.raises(eval_job.ConfigError, match="real run imports the harness from a cut"):
        eval_job.harness_root(False)


def test_the_cut_evalpack_holds_the_whole_harness_closure(tmp_path):
    """The real cut's evalpack/ alone imports the harness: every agent and clara_* module the job loads comes from
    it, with no repo tree on the path."""
    checkout_only()
    if subprocess.run(["git", "-C", str(BELLA.parent), "status", "--porcelain"], capture_output=True,
                      text=True).stdout.strip():
        pytest.skip("cuts need a clean tree (manifest.py); run on a committed checkout")
    import tarfile

    tarball = tmp_path / "bella.tar.gz"
    info = lib.cut(BELLA, tarball)
    with tarfile.open(tarball) as t:
        t.extractall(tmp_path / "u", filter="data")
    bundle = tmp_path / "u" / "bella"
    import gate

    assert info["evalpack"]["commit"] == info["commit"] and gate.bundle_problems(bundle) == []
    pack = bundle / "evalpack"
    code = ("import sys, json; root = sys.argv[1]\n"
            "for s in ('receipts', 'core', 'training', 'evals'): sys.path.insert(0, f'{root}/{s}')\n"
            "import agent.run, agent.report, agent.env, agent.backends, clara_train.gemma4, clara_train.fetch\n"
            "mods = {n: m.__file__ for n, m in sys.modules.items() if n.split('.')[0] in "
            "('agent', 'clara_evals', 'clara_train', 'clara_core', 'clara_receipts') and getattr(m, '__file__', None)}\n"
            "print(json.dumps(mods))\n")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(pack)], capture_output=True, text=True,
                       timeout=lib.T(300), cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    mods = json.loads(r.stdout)
    assert mods and all(Path(f).resolve().is_relative_to(pack.resolve()) for f in mods.values()), mods


# --- the evalpack alone runs an item ----------------------------------------------------------------------------------

# Run under `python -I` with the pack the only first-party code on sys.path and cwd outside the repo: the harness as
# eval_job imports it, the training Env and its tool schemas, then one scripted item through run_condition and the
# core's budget solver. An audit hook records every path opened, listed or executed from the first harness import on.
PACK_PROBE = r"""
import json, os, sys
sys.dont_write_bytecode = True  # as eval_job: nothing written beside the pack
pack, data, dirs, fmt_name, key, enums = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), *sys.argv[4:7]
seen = set()

def hook(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, type(None))):
        seen.add(os.path.abspath(os.fsdecode(args[0] if args[0] is not None else ".")))
    elif event in ("subprocess.Popen", "os.exec", "os.posix_spawn", "os.system"):
        seen.add("exec:" + repr(args[:2]))

for s in dirs:
    sys.path.insert(0, os.path.join(pack, s))
sys.addaudithook(hook)
from agent import items as it_mod
from agent import report, run
from agent.backends import Scripted
from agent.env import Env
from agent.systems import script

run.code_commit = lambda path=None: "0" * 40
fx = os.path.join(data, "fixtures")
_, items = it_mod.load(os.path.join(data, "train.jsonl"))
item = next(i for i in items if i["family"] == "budget")
env = Env.training(os.path.join(fx, "manifest.json"), 7, os.path.join(fx, "vdem", "manifest.json"))
fmt = run.make_format(fmt_name, env, os.path.join(fx, "gemma4-it"), key, enums)
backend = Scripted(script("oracle", [item], fmt, env), label="oracle")
meta, [row] = run.run_condition("probe", [item], env, backend, fmt, seed=0)
md = report.markdown([report.summary(meta, [row], n_boot=10, seed=0)])
mods = {n: m.__file__ for n, m in sys.modules.items() if n.split(".")[0] in
        ("agent", "clara_evals", "clara_train", "clara_core", "clara_receipts") and getattr(m, "__file__", None)}
tools = [json.loads(m["content"]) for m in row["messages"] if m["role"] == "tool"]
print(json.dumps({"seen": sorted(seen), "modules": mods, "schemas": env.schemas, "outcome": row["outcome"],
                  "accuracy": row["accuracy"], "tools": tools, "report": bool(md),
                  "roots": [os.path.realpath(p) for p in (pack, data, sys.prefix, sys.base_prefix, sys.exec_prefix)]}))
"""


SCHEMAS = ("bb_tree.schema.json", "budget_input.schema.json", "lp_result.schema.json", "milp_result.schema.json")


def pack_from_head(dst: Path) -> list[str]:
    """evalpack/ as manifest.py cuts it from this checkout's HEAD, written under dst; the packed repo paths."""
    import manifest

    commit = subprocess.run(["git", "-C", str(BELLA.parent), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    files = manifest.evalpack_files(BELLA, commit)
    assert files, "this checkout's HEAD holds no evalpack sources"
    for rel, data, _ in files:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        (dst / rel).write_bytes(data)
    return [rel for rel, _, _ in files]


def test_the_evalpack_alone_runs_a_budget_item_through_the_core(tmp_path):
    """the testbed, Nov 2026: the cut's harness opened core/schemas/budget_input.schema.json, which the pack did not carry.
    A pack built from HEAD runs one oracle item that calls solve_budget, isolated from the repo, and touches no file
    outside the pack, its inputs and the interpreter."""
    checkout_only()
    pack, data, cwd = tmp_path / "evalpack", tmp_path / "data", tmp_path / "cwd"
    cwd.mkdir()
    packed = pack_from_head(pack)
    shutil.copytree(BELLA.parent / "training" / "tests" / "fixtures", data / "fixtures")
    # The items are inputs, built by the repo's training/ as eval_job's dry run builds them.
    top = BELLA.parent
    build = ("import sys; from pathlib import Path\n"
             f"sys.path[:0] = {[str(top / s) for s in eval_job.HARNESS_DIRS]!r}\n"
             "from clara_train.build import build\n"
             "fx, out = Path(sys.argv[1]), Path(sys.argv[2])\n"
             "build(fx / 'manifest.json', out, seed=7, n_train=10, n_dev=4, n_held=2, "
             "vdem_manifest=fx / 'vdem' / 'manifest.json')\n")
    r = subprocess.run([sys.executable, "-c", build, str(data / "fixtures"), str(data)], capture_output=True,
                       text=True, timeout=lib.T(300), cwd=cwd)
    assert r.returncode == 0, r.stderr[-2000:]

    ev = tomllib.loads(CONFIG.read_text())["eval"]
    r = subprocess.run([sys.executable, "-I", "-c", PACK_PROBE, str(pack), str(data),
                        json.dumps(list(eval_job.HARNESS_DIRS)), ev["format"], ev["template_key"], ev["enums"]],
                       capture_output=True, text=True, timeout=lib.T(300), cwd=cwd, env={"PATH": os.environ["PATH"]})
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout)

    assert out["modules"] and all(Path(f).resolve().is_relative_to(pack.resolve()) for f in out["modules"].values())
    budget = next(s for s in out["schemas"] if s["name"] == "solve_budget")
    want = json.loads((top / "core" / "schemas" / "budget_input.schema.json").read_text())
    assert budget["parameters"]["properties"]["document"] == want
    solved = [t for t in out["tools"] if t.get("tool") == "solve_budget"]
    assert solved and all(t["status"] in ("optimal", "proven_optimal") for t in solved), out["tools"]
    assert out["outcome"] == "answer" and out["accuracy"] == 1 and out["report"], (out["outcome"], out["accuracy"])

    roots = [Path(p) for p in out["roots"]]
    outside = [p for p in out["seen"] if p.startswith("exec:")
               or not any(Path(os.path.realpath(p)).is_relative_to(r) for r in roots)]
    assert not outside, "the packed harness reached outside the pack, its inputs and the interpreter:\n" + \
        "\n".join(outside)
    inside_repo = [p for p in out["seen"] if Path(os.path.realpath(p)).is_relative_to(top.resolve())
                   and not Path(os.path.realpath(p)).is_relative_to(roots[2])]
    assert not inside_repo, inside_repo
    assert {f"core/schemas/{n}" for n in SCHEMAS} <= set(packed)
    assert not list(pack.rglob("__pycache__"))


# --- the session venv covers what the evalpack imports ---------------------------------------------------------------

FIRST_PARTY = ("agent", "clara_evals", "clara_train", "clara_core", "clara_receipts")
# What the job takes from outside the lock by decision: the image's torch and transformers, and numpy, highspy and
# peft (peft and highspy are locked anyway; the walk below checks only what is left).
ALLOWED = {"torch", "transformers", "peft", "numpy", "highspy"}
# Imported by the pack but by no code the job runs, and an image package install.PROTECTED keeps out of the lock (it
# would shadow transformers' own copy): clara_train's tokenizer helpers (gemma4.check_tokens, tokens.py) import it
# inside functions only.
IMAGE_ONLY = {"tokenizers": "transformers' own; install.PROTECTED, an image.toml pin"}


def evalpack_imports() -> dict[str, dict[str, set[str]]]:
    """{top-level module: {full module: files}} of every import statement, at any depth, in the files the pack takes."""
    import ast

    import manifest

    top, out = BELLA.parent, {}
    for d, pattern in manifest.EVALPACK_SOURCES:
        for f in sorted((top / d).rglob("*.py")):
            rel = f.relative_to(top / d).as_posix()
            if "__pycache__" in rel or not manifest.evalpack_takes(d, rel, pattern):
                continue
            for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                    [n.module] if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module else []
                for m in names:
                    out.setdefault(m.split(".")[0], {}).setdefault(m, set()).add(f"{d}/{rel}")
    return out


def test_every_import_of_the_evalpack_is_packed_locked_or_allowed():
    """Each module an evalpack file imports is the stdlib, a packed first-party module, ALLOWED, or a distribution
    requirements-bella.txt locks, and every Requires-Dist those locked distributions need on the node (install.py's
    NODE_MARKERS, no extras) is locked too or an image.toml pin: install.py installs the lock with --no-deps."""
    import importlib.metadata as md

    import install
    import manifest
    from packaging.requirements import Requirement

    checkout_only()
    imports = evalpack_imports()
    assert {"jsonschema", "jinja2", "highspy", "numpy"} <= set(imports), sorted(imports)
    top = BELLA.parent
    packed = {f"{d}/{f.relative_to(top / d).as_posix()}" for d, pattern in manifest.EVALPACK_SOURCES
              for f in (top / d).rglob("*.py") if manifest.evalpack_takes(d, f.relative_to(top / d).as_posix(), pattern)}
    roots = {"agent": "evals", "clara_evals": "evals", "clara_train": "training", "clara_core": "core",
             "clara_receipts": "receipts"}
    unresolved = []
    for top_name in FIRST_PARTY:
        for mod, files in imports.get(top_name, {}).items():
            base = "/".join([roots[top_name], *mod.split(".")])
            if not {f"{base}.py", f"{base}/__init__.py"} & packed:
                unresolved.append(f"{mod} (imported by {', '.join(sorted(files))})")
    assert not unresolved, "first-party imports the evalpack does not carry:\n" + "\n".join(unresolved)

    lock = install.read_lock()
    pins = {install.norm(k) for k in tomllib.loads((BELLA / "image.toml").read_text())["packages"]}
    dists = md.packages_distributions()
    for name, why in IMAGE_ONLY.items():
        assert install.norm(name) in install.PROTECTED and install.norm(name) in pins, (name, why)
    third = sorted(set(imports) - set(sys.stdlib_module_names) - set(FIRST_PARTY) - ALLOWED - set(IMAGE_ONLY))
    missing, need = [], []
    for mod in third:
        names = dists.get(mod)
        if not names:
            missing.append(f"{mod}: no distribution in this env")
        for d in sorted({install.norm(n) for n in names or []}):
            (need if d in lock else missing).append(d if d in lock else f"{d} (module {mod})")
    assert not missing, "evalpack imports requirements-bella.txt does not lock:\n" + "\n".join(missing)
    assert {"jsonschema", "jinja2"} <= set(need)

    seen, todo, unmet = set(), list(need), []
    while todo:
        d = todo.pop()
        if d in seen:
            continue
        seen.add(d)
        for r in md.requires(d) or []:
            req = Requirement(r)
            if req.marker and not req.marker.evaluate(install.NODE_MARKERS):
                continue
            dep = install.norm(req.name)
            if dep in lock:
                version = lock[dep][0]
                if req.specifier and not req.specifier.contains(version, prereleases=True):
                    unmet.append(f"{d} needs {req}, the lock has {dep}=={version}")
                todo.append(dep)
            elif dep not in pins:
                unmet.append(f"{d} needs {req}: in neither requirements-bella.txt nor image.toml")
    assert not unmet, "\n".join(unmet)
    assert {"attrs", "jsonschema-specifications", "referencing", "rpds-py", "markupsafe"} <= seen, sorted(seen)
    for d in seen:
        assert md.version(d) == lock[d][0], (d, md.version(d), lock[d][0])


# --- SIGKILL with nothing local: resume from the hub ----------------------------------------------------------------

def wipe_node(out: Path, shm: Path) -> None:
    """What a new session on another node has: no output dir and an empty tmpfs (the job's scratch, which a SIGKILL
    leaves behind, included)."""
    shutil.rmtree(out)
    for p in shm.iterdir():
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()


def sigkill_after_part_upload(cmd: list[str], env: dict) -> SimpleNamespace:
    """The throttled run, SIGKILLed once the record after tools-base's part 4 is on the hub: its exit and output."""
    live = lib.Live(cmd, env)
    try:
        live.wait_for(r"hub: uploaded record\.json\.age \(after part-tools-base-000004\.age\)", timeout=540)
        live.proc.send_signal(signal.SIGKILL)
        return SimpleNamespace(rc=live.finish(), text=live.text())
    finally:
        if live.proc.poll() is None:
            live.proc.kill()
            live.proc.wait()


@ahead_of("test_a_sigkill_after_a_part_upload_resumes_from_the_hub_with_nothing_local")
def _ahead_sigkill_after_part_upload(a: Ahead) -> None:
    keys = a.keys("sigkill-after-part-upload")
    out, hub_dir = keys.root / "out", keys.root / "hub"
    cmd = [sys.executable, str(BELLA / "eval_job.py"), "--config", str(small_config(keys.root)), "--dry-run",
           "--out", str(out)]
    env = job_env(keys)

    def drill() -> SimpleNamespace:
        notes: list[str] = []
        try:
            sigkill_drill(keys, out, hub_dir, cmd, env, a.reference(), notes)
        except BaseException as e:
            e.add_note("\n".join(notes))
            raise
        return SimpleNamespace(notes=notes)
    a.start("sigkill-after-part-upload", keys, drill)


def sigkill_drill(keys, out: Path, hub_dir: Path, cmd: list[str], env: dict, reference: dict, notes: list[str]) -> None:
    """The SIGKILL test's legs and checks, on the ahead pool; what it printed goes to `notes`."""
    killed = sigkill_after_part_upload(cmd + ["--hub", f"file://{hub_dir}", "--throttle", "0.5"], env)
    assert killed.rc == -signal.SIGKILL
    text = killed.text
    notes.append("\nSIGKILL run, hub lines:\n" + "\n".join(ln for ln in text.splitlines() if ln.startswith("hub:")))
    assert text.index("hub: uploaded part-tools-base-000004.age") < text.index("(after part-tools-base-000004.age)")
    assert "(refuse:stopped)" not in text and "part-tools-base-000006" not in text
    prefix = hub_dir / "runs" / HUB_JOB
    rec = json.loads(keys.decrypt(prefix / "record.json.age"))
    parts = sorted(p.name for p in prefix.glob("part-*.age"))
    assert parts == sorted(rec["checkpoints"]) == [*(f"part-closed-book-base-00000{i}.age" for i in (2, 4, 6)),
                                                   "part-tools-base-000002.age", "part-tools-base-000004.age"]
    for name, ent in rec["checkpoints"].items():
        assert ent["status"] == "uploaded"
        assert hashlib.sha256((prefix / name).read_bytes()).hexdigest() == ent["sha256"]
    assert rec["conditions"]["closed-book-base"]["complete"]
    assert (prefix / "transcript-closed-book-base.jsonl.age").is_file()
    assert rec["conditions"]["tools-base"]["n_done"] == 4 and not rec["conditions"]["tools-base"]["complete"]
    assert rec["conditions"]["tools-base"]["attn_implementation"] == "eager"
    assert [s["exit"] for s in rec["sessions"]] == [None]  # killed: no finish()
    assert list(keys.shm.iterdir())  # the SIGKILL left the job's tmpfs dir behind

    bad = "part-tools-base-000004.age"
    tampered = keys.root / "hub-tampered"
    shutil.copytree(hub_dir, tampered)
    data = bytearray((tampered / "runs" / HUB_JOB / bad).read_bytes())
    data[-1] ^= 1
    (tampered / "runs" / HUB_JOB / bad).write_bytes(bytes(data))
    # The tampered rerun only has to show the refusal and where it resumes: a 0-min chunk ends it after that item.
    for store, item, extra, rc in ((hub_dir, 5, (), 0), (tampered, 3, ("--max-minutes", "0"), 75)):
        wipe_node(out, keys.shm)
        r = subprocess.run(cmd + ["--hub", f"file://{store}", *extra], env=env, capture_output=True, text=True,
                           timeout=lib.T(600))
        assert r.returncode == rc, r.stdout[-2000:] + r.stderr[-2000:]
        notes.append(f"rerun after SIGKILL and wipe ({store.name}):\n" + "\n".join(
            ln for ln in r.stdout.splitlines()
            if ln.startswith(("lora: run record", "eval: closed-book-base already", f"eval: {bad}", "eval: resuming",
                              "eval: chunk of"))))
        assert "lora: run record fetched from the hub" in r.stdout
        assert "eval: closed-book-base already done (6 items), left as written" in r.stdout
        assert "closed-book-base item" not in r.stdout
        refused = f"eval: {bad} missing or not matching the record; its items run again" in r.stdout
        assert refused is (store == tampered)
        assert f"eval: resuming at tools-base, item {item} of 6" in r.stdout
        if store == tampered:
            assert "eval: chunk of 0 min done at tools-base item 3" in r.stdout
            assert rows_of(keys, out / "part-tools-base-000003.age") == reference["tools-base"][2:3]
        else:
            assert transcripts(keys, out) == reference
        assert [s["exit"] for s in json.loads(keys.decrypt(out / "record.json.age"))["sessions"]] == [None, rc]
        # finish()'s full record is the last to land on the hub.
        assert (store / "runs" / HUB_JOB / "record.json.age").read_bytes() == (out / "record.json.age").read_bytes()


def test_a_sigkill_after_a_part_upload_resumes_from_the_hub_with_nothing_local(ahead):
    """SIGKILL (no handler runs) once tools-base's second part and the record after it are on the hub: that record
    lists exactly the parts on the hub, with their ciphertext sha256. The output dir and the tmpfs are wiped; the rerun
    fetches the record from the hub, leaves closed-book-base as the hub holds it and resumes tools-base at item 5, to
    the transcript rows of an uninterrupted run. From a copy of the hub with that part's ciphertext altered, the record
    refuses it as before and the rerun resumes at item 3, to the uninterrupted run's row. Before this change only
    finish() uploaded the record, so a killed eval had none on the hub and restarted at item 1."""
    print("\n".join(ahead.take("sigkill-after-part-upload").notes))
