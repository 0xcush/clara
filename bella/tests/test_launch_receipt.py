"""The per-launch receipt (launch_receipt.py): encrypted to both recipients, every field present, its sha256 in the
one-line public summary; tampering is caught by the hash; the job identity or a key-shaped token in a field refuses
the write (exit 11) and writes nothing; a receipt left open by a killed session is sealed `unsealed: killed`."""

import hashlib
import json
import re

import pytest
from pyrage import x25519

import bella_testlib as lib

import crypto
import launch_receipt as lr

RECORD_NAME = lr.RECORD

IMAGE = {"path": "/usr/bin/python3", "realpath": "/usr/bin/python3.11", "version": "3.11.17", "source": "resolved"}
SHIPPED = lr.HERE / "jobs" / "lora-gemma-2-2b-dolly.toml"
RUN = lr.job_run(SHIPPED)
README_ROWS = "| exit | meaning | operator action |\n|---|---|---|\n| 0 | done | Finish |\n| 75 | chunk | rerun |\n| 143 | SIGTERM | stop |\n"


@pytest.fixture
def vault(keys, tmp_path):
    return crypto.Vault(tmp_path / "out", identity=keys.job, recipients=[keys.operator.to_public(), keys.job.to_public()])


def receipts(vault):
    return sorted((vault.out / lr.DIR).glob("*.json.age"))


def test_open_then_seal_decrypts_with_each_recipient_and_matches_its_summary(keys, vault, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(README_ROWS)
    lr.open_receipt(vault, IMAGE)
    path, line = lr.seal_receipt(vault, 75, readme)
    raw = path.read_bytes()
    assert raw.startswith(b"age-encryption.org/v1\n")
    for ident in (keys.operator, keys.job):
        r = json.loads(lr.crypto.Vault(vault.out, identity=ident, recipients=[ident.to_public()]).read_text(
            f"{lr.DIR}/{path.name}"))
        assert r["state"] == "sealed" and r["exit"] == 75 and r["exit_row"] == "| 75 | chunk | rerun |"
    assert set(r) >= {"schema", "bundle_sha256", "commit", "image", "job", "recipient", "recipient_key_id",
                      "started_utc", "stopped_utc", "hub", "checkpoints"}
    assert r["recipient"] == str(keys.job.to_public()) and str(keys.job) not in json.dumps(r)
    assert r["recipient_key_id"] == hashlib.sha256(r["recipient"].encode()).hexdigest()[:16]
    m = re.fullmatch(r"bella: receipt sha256 ([0-9a-f]{64}) key ([0-9a-f]{16}) exit 75 sealed\n", line)
    assert m and m.group(1) == hashlib.sha256(lr.canonical(r)).hexdigest()


def test_the_summary_hash_changes_when_the_receipt_changes(keys, vault):
    """What this shows: the summary line's sha256 binds the receipt's exact bytes. It is evidence against tampering only
    when the line has been copied off the node (the operator's own log); on the node alone both can be rewritten, so
    until an off-node anchor exists it covers accidents, not tampering (paper threat model)."""
    lr.open_receipt(vault, IMAGE)
    path, line = lr.seal_receipt(vault, 0)
    r = json.loads(vault.read_text(f"{lr.DIR}/{path.name}"))
    r["exit"] = 1
    vault.write_text(f"{lr.DIR}/{path.name}", lr.canonical(r).decode())
    tampered = json.loads(vault.read_text(f"{lr.DIR}/{path.name}"))
    assert lr.receipt_sha256(tampered) not in line


@pytest.mark.parametrize("leak", ["identity", "token"])
def test_a_secret_in_a_field_refuses_the_write_and_writes_nothing(keys, vault, leak):
    if leak == "identity":
        image = {**IMAGE, "path": str(keys.job)}
    else:
        image = {**IMAGE, "path": "hf_" + "Qz7" * 12}
    with pytest.raises(lr.Refused) as e:
        lr.open_receipt(vault, image)
    assert receipts(vault) == []
    assert str(keys.job) not in str(e.value) and "Qz7Qz7" not in str(e.value)


def test_the_cli_exits_11_on_a_refusal(keys, vault, monkeypatch, capsys):
    monkeypatch.setattr(lr.crypto, "Vault", lambda out: vault)
    rc = lr.main(["open", "--image", "hf_" + "Wq3" * 12, "--realpath", "/x", "--version", "3.11.17",
                  "--source", "resolved", "--out", str(vault.out)])
    assert rc == lr.REFUSED_EXIT == 11 and "not written" in capsys.readouterr().err


def test_a_receipt_left_open_by_a_kill_is_sealed_unsealed_killed_by_the_next_open(keys, vault):
    first = lr.open_receipt(vault, IMAGE)  # the session is SIGKILLed here: no seal
    lr.open_receipt(vault, IMAGE)
    old = json.loads(vault.read_text(f"{lr.DIR}/{first.name}"))
    assert old["state"] == "unsealed: killed" and old["exit"] is None and old["stopped_utc"] is None
    states = sorted(json.loads(vault.read_text(f"{lr.DIR}/{p.name}"))["state"] for p in receipts(vault))
    assert states == ["open", "unsealed: killed"]


def test_seal_records_the_readme_row_for_each_code(keys, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(README_ROWS)
    for code, row in ((0, "| 0 | done | Finish |"), (143, "| 143 | SIGTERM | stop |"), (99, None)):
        assert lr.exit_row(code, readme) == row


def test_seal_takes_the_newest_open_receipt_by_started_ns_not_by_name(keys, vault, monkeypatch):
    """Two opens in one UTC second, the newer one's name sorting first (its ns suffix wrapped round): the seal goes
    to the receipt with the larger started_ns."""
    # One rendered second; the second open's ns suffix (000000001) sorts before the first's (999000000).
    clock = iter([1_793_000_000_999_000_000, 1_793_000_001_000_000_001])
    monkeypatch.setattr(lr, "utc", lambda: "2026-11-01T04:55:00Z")
    monkeypatch.setattr(lr.time, "time_ns", lambda: next(clock))
    older = lr.open_receipt(vault, IMAGE)
    # The second open seals the first as killed; restore it as open to model two receipts left open.
    r = json.loads(vault.read_text(f"{lr.DIR}/{older.name}"))
    newer = lr.open_receipt(vault, IMAGE)
    vault.write_text(f"{lr.DIR}/{older.name}", lr.canonical(r).decode())
    assert newer.name < older.name  # the newer one's name sorts first
    path, _ = lr.seal_receipt(vault, 0)
    assert path.name == newer.name


def test_an_unreadable_old_receipt_is_skipped_by_name_and_the_launch_goes_on(keys, vault, capsys):
    (vault.out / lr.DIR).mkdir(parents=True, exist_ok=True)
    junk = vault.out / lr.DIR / "2026-10-31T000000Z-000000001.json.age"
    junk.write_bytes(b"age-encryption.org/v1\nnot a real file\n")
    path = lr.open_receipt(vault, IMAGE)
    err = capsys.readouterr().err
    assert path.exists() and f"skipped {junk.name}: unreadable" in err and "not a real file" not in err
    assert lr.seal_receipt(vault, 0)[0] == path


def test_checkpoint_order_ties_and_missing_steps(keys, vault):
    """Equal steps: the later file name is last. A stepless entry sorts first and is never chosen as last."""
    rec = {"checkpoints": {"step-000200-b.age": {"step": 200, "sha256": "b"}, "step-000200-a.age": {"step": 200,
           "sha256": "a"}, "odd.age": {"sha256": "x"}, "step-000100.age": {"step": 100, "sha256": "c"}}}
    vault.write_text(RUN["record"], json.dumps(rec))
    got = lr.checkpoint_fields(vault, RUN)["checkpoints"]
    assert [c["name"] for c in got] == ["odd.age", "step-000200-b.age"]


def test_the_summary_line_never_trips_the_secret_scan(keys, vault):
    """The line carries a 64-hex sha256 and a 16-hex key id. Pinned so that no future pattern makes every seal exit 11."""
    import gate
    import random

    rng = random.Random(5)
    for _ in range(200):
        r = {"state": "sealed", "exit": rng.choice([0, 75, 143, None]),
             "recipient_key_id": "".join(rng.choice("0123456789abcdef") for _ in range(16)), "x": rng.random()}
        line = lr.summary(r)
        assert gate.secret_findings(line) == [], line


def test_the_readme_exit_table_has_a_row_for_every_run_sh_exit_code():
    """Drift guard: every exit code run.sh documents has a row in jobs/README.md's exit table, 11 included."""
    for code in (0, 2, 3, 5, 6, 8, 9, 10, 11, 75, 143):
        assert lr.exit_row(code) is not None, code
    assert "receipt" in lr.exit_row(11)


def _fixture_run(vault, rows, chunks, sessions=None, **rec):
    vault.write_text(RUN["record"], json.dumps({"checkpoints": {}, "chunks": chunks,
                                                "sessions": sessions or [{"resumed_from": None}], **rec}))
    vault.write_text(RUN["log"], "".join(json.dumps(r) + "\n" for r in rows))


def _sealed(vault, code=0, run=RUN):
    lr.open_receipt(vault, IMAGE)
    path, _ = lr.seal_receipt(vault, code, run=run)
    return json.loads(vault.read_text(f"{lr.DIR}/{path.name}"))


def test_metrics_come_from_the_record_and_step_log(keys, vault, monkeypatch, tmp_path):
    """Known rows give known percentiles (step 1 left out), loss every 25 steps, the host and GPU peaks as the max over
    chunks, the estimate over the reserved peak, resume steps per session and setup seconds from install.py's record."""
    lib_dir = tmp_path / "pylib"
    lib_dir.mkdir()
    (lib_dir / lr.INSTALL_RECORD).write_text(json.dumps({"packages": {"peft": {"seconds": 2.5}, "trl": {"seconds": 1.25}}}))
    monkeypatch.setenv("PYLIB", str(lib_dir))
    rows = [{"step": s, "loss": 5.0 - s / 100, "tok_s": 9999.0 if s == 1 else float(1000 + 10 * s)} for s in range(1, 51)]
    chunks = [{"exit": 75, "first_step": 1, "last_step": 30, "mean_s_per_step": 2.0, "max_memory_allocated": 10 * lr.GIB,
               "max_memory_reserved": 12 * lr.GIB, "host_max_rss_bytes": 6 * lr.GIB},
              {"exit": 0, "first_step": 31, "last_step": 50, "mean_s_per_step": 2.2, "max_memory_allocated": 11 * lr.GIB,
               "max_memory_reserved": 13 * lr.GIB, "host_max_rss_bytes": 7 * lr.GIB}]
    _fixture_run(vault, rows, chunks, sessions=[{"resumed_from": None}, {"resumed_from": 30}],
                 memory_estimate_bytes={"total": 26 * lr.GIB}, eval_before=5.5, eval_after=4.6, final_loss=4.5,
                 train_seconds=100.0)
    m = _sealed(vault)["metrics"]
    rates = sorted(1000 + 10 * s for s in range(2, 51))
    assert m["metrics_source"] == "run record"
    assert m["tok_s_median"] == rates[24] and m["tok_s_p10"] == rates[4] and m["tok_s_p90"] == rates[44]
    assert 9999.0 not in (m["tok_s_median"], m["tok_s_p10"], m["tok_s_p90"])
    assert m["loss_every_25"] == [[25, 4.75], [50, 4.5]]
    assert m["gpu_peak_allocated_bytes"] == 11 * lr.GIB and m["gpu_peak_reserved_bytes"] == 13 * lr.GIB
    assert m["host_peak_rss_bytes"] == 7 * lr.GIB and m["chunks_run"] == 2
    assert m["memory_estimate_gib"] == 26.0 and m["estimate_over_measured"] == round(26 / 13, 4)
    assert m["resumed_from"] == [None, 30] and m["setup_seconds"] == 3.75
    assert (m["eval_before"], m["eval_after"], m["final_loss"], m["train_seconds"]) == (5.5, 4.6, 4.5, 100.0)
    assert m["loss_log_sha256"] == hashlib.sha256(vault.read_text(RUN["log"]).encode()).hexdigest()


def test_metrics_without_cuda_peaks_are_null_not_zero(keys, vault):
    _fixture_run(vault, [dict(step=2, loss=1.0, tok_s=5.0)],
                 [{"exit": 0, "mean_s_per_step": 1.0, "max_memory_allocated": None, "max_memory_reserved": None,
                   "host_max_rss_bytes": None}])
    m = _sealed(vault)["metrics"]
    assert m["gpu_peak_allocated_bytes"] is None and m["gpu_peak_reserved_bytes"] is None
    assert m["host_peak_rss_bytes"] is None and m["estimate_over_measured"] is None


def test_no_run_record_gives_a_null_metrics_block(keys, vault):
    for run in (RUN, None):
        r = _sealed(vault, 5, run)
        m = r["metrics"]
        assert m["metrics_source"] == "no run record" and r["checkpoints"] is None
        assert all(v is None for k, v in m.items() if k not in ("metrics_source", "provenance"))
        assert r["hub"] == (run and run["hub"])
        assert r["job_config"] == {"status": "none", "error": None}  # library call without a status: no config given


def test_the_run_record_is_read_from_loras_job_vault_with_the_shipped_config(keys, vault, monkeypatch, capsys):
    """lora.py writes its record and step log under $CLARA_OUT/lora/<job.name>/ (its --out default); run.sh passes the
    seal the same --config, so a real chunk's record fills the metrics, checkpoints and hub. A record at the old
    $CLARA_OUT/lora/ level is not this job's and is not read."""
    name = "lora-gemma-2-2b-dolly"
    rec = {"checkpoints": {"step-000150.age": {"step": 150, "sha256": "c" * 64}}, "chunks": [],
           "sessions": [{"resumed_from": None}]}
    vault.write_text(f"lora/{RECORD_NAME}", json.dumps(rec))
    lr.open_receipt(vault, IMAGE)
    monkeypatch.setattr(lr.crypto, "Vault", lambda out: vault)
    assert lr.main(["seal", "--exit", "75", "--out", str(vault.out), "--config", str(SHIPPED)]) == 0
    r = json.loads(vault.read_text(f"{lr.DIR}/{receipts(vault)[-1].name}"))
    assert r["metrics"]["metrics_source"] == "no run record" and r["checkpoints"] is None
    assert r["hub"] == {"repo": "futuros/clara", "prefix": f"runs/{name}/", "source": "checkpoint.hub_repo"}
    assert r["job_config"] == {"status": "read", "error": None}

    vault.write_text(f"lora/{name}/{RECORD_NAME}", json.dumps(rec))
    vault.write_text(f"lora/{name}/log.jsonl.age", json.dumps(dict(step=2, loss=1.0, tok_s=5.0)) + "\n")
    lr.open_receipt(vault, IMAGE)
    assert lr.main(["seal", "--exit", "75", "--out", str(vault.out), "--config", str(SHIPPED),
                    "--hub", "file:///tmp/store"]) == 0
    r = json.loads(vault.read_text(f"{lr.DIR}/{receipts(vault)[-1].name}"))
    assert r["metrics"]["metrics_source"] == "run record" and r["metrics"]["tok_s_median"] == 5.0
    assert r["checkpoints"] == [{"name": "step-000150.age", "step": 150, "sha256": "c" * 64}] * 2
    assert r["hub"] == {"repo": "file:///tmp/store", "prefix": f"runs/{name}/", "source": "--hub"}
    capsys.readouterr()


@pytest.mark.parametrize("body", ["not toml [", '[job]\nname = "../x"\n[checkpoint]\nhub_repo = "a/b"\n', "[job]\n"])
def test_a_bad_job_config_still_opens_and_seals_the_receipt_without_a_run(keys, vault, tmp_path, monkeypatch, capsys,
                                                                            body):
    """The config is lora's to refuse (run.sh check-job, exit 7). The receipt still opens and seals (exit 0), with no
    run record and no hub, and says why on stderr; it never turns a config problem into exit 11 or skips the gate."""
    bad = tmp_path / "bad.toml"
    bad.write_text(body)
    monkeypatch.setattr(lr.crypto, "Vault", lambda out: vault)
    for cmd in (["open", "--image", "/x", "--realpath", "/x", "--version", "3.11.17", "--source", "resolved"],
                ["seal", "--exit", "7"]):
        assert lr.main([*cmd, "--out", str(vault.out), "--config", str(bad)]) == 0
        assert "job config" in capsys.readouterr().err
    r = json.loads(vault.read_text(f"{lr.DIR}/{receipts(vault)[-1].name}"))
    assert r["state"] == "sealed" and r["hub"] is None and r["metrics"]["metrics_source"] == "no run record"
    want = {"not toml [": "TOMLDecodeError", "[job]\n": "KeyError"}.get(body, "JobNameNotPlain")
    assert r["job_config"] == {"status": "unreadable", "error": want}
    assert str(bad) not in json.dumps(r["job_config"])  # the class only, never the file's text or path


def test_import_pins_list_unpinned_and_tofu_entries_or_say_not_measured(keys, vault, monkeypatch, tmp_path):
    monkeypatch.delenv(lr.PINS_ENV, raising=False)
    assert _sealed(vault)["import_pins"] == "not measured"
    pins = tmp_path / lr.PINS_FILE
    pins.write_text(json.dumps({"distributions": [
        {"name": "peft", "version": "0.21.2", "class": "lock", "label": "pinned"},
        {"name": "torch", "version": "2.11.0+cu128", "class": "image", "label": "heuristic / TOFU"},
        {"name": "triton", "version": "3.5.0", "class": "unpinned", "label": "heuristic / TOFU"}]}))
    monkeypatch.setenv(lr.PINS_ENV, str(tmp_path))
    got = _sealed(vault)["import_pins"]
    assert [d["name"] for d in got] == ["torch", "triton"]
    assert all(d["label"] == "heuristic / TOFU" for d in got)


def test_every_metric_names_its_provenance_and_the_estimate_is_labelled_estimated(keys, vault):
    _fixture_run(vault, [], [], memory_estimate_bytes={"total": lr.GIB})
    m = _sealed(vault)["metrics"]
    fields = set(m) - {"metrics_source", "provenance"}
    assert set(m["provenance"]) == fields
    assert m["provenance"]["memory_estimate_gib"].startswith("estimated")
    assert all(v.startswith(("measured on node", "derived", "estimated")) for v in m["provenance"].values())
    assert [k for k, v in m["provenance"].items() if v.startswith("estimated")] == ["memory_estimate_gib"]


def test_a_resumed_launch_records_the_checkpoints_it_starts_from_and_the_session_chain(keys, vault):
    """Second launch of one job. The receipt never talks to the hub (it holds no token): at open it records the local
    run record's checkpoints, if the job vault survived the session; lora then loads the record (local first, else the
    hub copy under runs/<job.name>/) and appends its session, so the seal shows the prior checkpoint and the resume
    step. On a fresh node the open has no record and the seal still gets the chain from the record lora fetched."""
    ck150 = {"step-000150.age": {"step": 150, "sha256": "a" * 64}}
    first = {"checkpoints": ck150, "chunks": [], "sessions": [{"resumed_from": None}]}
    second = {"checkpoints": {**ck150, "step-000180.age": {"step": 180, "sha256": "b" * 64}}, "chunks": [],
              "sessions": [{"resumed_from": None}, {"resumed_from": 150}]}
    for survived in (True, False):
        if survived:
            vault.write_text(RUN["record"], json.dumps(first))
        else:
            vault.path(RUN["record"]).unlink()
        opened = lr.open_receipt(vault, IMAGE, run=RUN)
        at_open = json.loads(vault.read_text(f"{lr.DIR}/{opened.name}"))
        assert at_open["hub"] == RUN["hub"]
        assert at_open["checkpoints"] == ([{"name": "step-000150.age", "step": 150, "sha256": "a" * 64}] * 2
                                          if survived else None)
        vault.write_text(RUN["record"], json.dumps(second))  # lora's resumed session, local or fetched from the hub
        sealed = json.loads(vault.read_text(f"{lr.DIR}/{lr.seal_receipt(vault, 0, run=RUN)[0].name}"))
        assert [c["name"] for c in sealed["checkpoints"]] == ["step-000150.age", "step-000180.age"]
        assert sealed["metrics"]["resumed_from"] == [None, 150] and sealed["hub"]["prefix"] == "runs/lora-gemma-2-2b-dolly/"


@pytest.mark.parametrize("seen,want", [
    (("NVIDIA RTX 6000 Ada Generation", "8.9"), ("NVIDIA RTX 6000 Ada Generation", "8.9", "A100 substitute")),
    (("NVIDIA A100-SXM4-40GB", "8.0"), ("NVIDIA A100-SXM4-40GB", "8.0", "A100")),
    (("NVIDIA A100 80GB PCIe", "8.0"), ("NVIDIA A100 80GB PCIe", "8.0", "A100")),
    (("NVIDIA A800 80GB PCIe", "8.0"), ("NVIDIA A800 80GB PCIe", "8.0", "A100 substitute")),
    (None, (None, None, None)),
])
def test_the_receipt_records_the_device_its_capability_and_its_label(keys, vault, seen, want):
    """A substitute's tok/s and peaks must never read as A100 numbers. The device is read at
    open and survives the seal; nvidia-smi giving nothing records nulls, never a guess."""
    lr.open_receipt(vault, IMAGE, gpu=lr.gpu_fields(lambda: seen))
    path, _ = lr.seal_receipt(vault, 0)
    r = json.loads(vault.read_text(f"{lr.DIR}/{path.name}"))
    assert (r["gpu"], r["gpu_capability"], r["gpu_label"]) == want
    assert r["gpu_source"].startswith("measured on node" if seen else "not measured")


def test_nvidia_smi_gpu_parses_name_and_capability_and_refuses_anything_else(monkeypatch):
    import subprocess

    def fake(out, rc=0):
        return lambda *a, **k: subprocess.CompletedProcess(a, rc, out, "")

    monkeypatch.setattr(subprocess, "run", fake("NVIDIA RTX 6000 Ada Generation, 8.9\n"))
    assert lr.nvidia_smi_gpu() == ("NVIDIA RTX 6000 Ada Generation", "8.9")
    for out, rc in (("", 0), ("NVIDIA A100-SXM4-40GB, [N/A]\n", 0), ("Field \"compute_cap\" is not valid", 2)):
        monkeypatch.setattr(subprocess, "run", fake(out, rc))
        assert lr.nvidia_smi_gpu() is None, out

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing)
    assert lr.nvidia_smi_gpu() is None
