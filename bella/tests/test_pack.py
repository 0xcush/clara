"""pack.py seal/unpack, manifest.py check --staged, tools/new_job_key.py."""

import os
import shutil
import stat
import subprocess
import sys

import pyrage
import pytest
from pyrage import x25519

import bella_testlib as lib
import gate
import manifest
import pack


def staged_run(keys):
    keys.place_keyfile()
    out = keys.root / "out"
    v = keys.vault(out)
    v.write_text("lora/log.jsonl.age", '{"step": 1}\n')
    v.save_torch("lora/ckpt/step-000004.age", {"w": [1, 2, 3]})
    (out / "env-summary.txt").write_text("python: 3.11.17\n")
    return out, v


def test_seal_and_unpack_roundtrip(keys, tmp_path):
    out, v = staged_run(keys)
    index = pack.seal(out, v)
    assert {e["path"] for e in index["encrypted"]} == {"lora/log.jsonl.age", "lora/ckpt/step-000004.age"}
    assert index["cleartext"][0]["policy"].startswith("version strings")
    dest = tmp_path / "operator"
    assert pack.unpack(out, keys.operator, dest) == []
    assert (dest / "lora" / "log.jsonl").read_text() == '{"step": 1}\n'


def test_unpack_flags_tamper_unindexed_and_cleartext(keys, tmp_path):
    out, v = staged_run(keys)
    pack.seal(out, v)
    ck = out / "lora" / "ckpt" / "step-000004.age"
    raw = bytearray(ck.read_bytes())
    raw[-5] ^= 1
    ck.write_bytes(bytes(raw))
    v.write_text("late.age", "written after the seal")
    (out / "loss.log").write_text("1.0\n")
    problems = pack.unpack(out, keys.operator, tmp_path / "operator")
    assert any("step-000004.age: ciphertext differs" in p for p in problems)
    assert any("late.age: not in the index" in p for p in problems)
    assert any("loss.log: cleartext" in p for p in problems)
    with_late = pack.unpack(out, keys.operator, tmp_path / "operator2", allow_unindexed=True)
    assert not any("late.age" in p for p in with_late)


def test_unpack_with_wrong_identity_fails(keys, tmp_path):
    out, v = staged_run(keys)
    pack.seal(out, v)
    problems = pack.unpack(out, x25519.Identity.generate(), tmp_path / "operator")
    assert len(problems) == 1 and "does not decrypt" in problems[0]
    assert not (tmp_path / "operator").exists()


def test_manifest_check_staged(keys, tmp_path):
    out, _ = staged_run(keys)
    assert manifest.check_staged(out) == []
    idf = tmp_path / "operator.key"
    idf.write_text(f"# created: test\n{keys.operator}\n")
    assert manifest.check_staged(out, idf) == []
    other = tmp_path / "other.key"
    other.write_text(f"{x25519.Identity.generate()}\n")
    assert all("not addressed to the operator host" in p for p in manifest.check_staged(out, other))
    (out / "single.age").write_bytes(pyrage.encrypt(b"x", [keys.operator.to_public()]))
    (out / "train.log").write_text("step 1\n")
    probs = manifest.check_staged(out)
    assert any("single.age: age stanzas ['X25519']" in p for p in probs)
    assert any("train.log: cleartext" in p for p in probs)
    r = subprocess.run([sys.executable, str(lib.BELLA / "manifest.py"), "check", "--staged", str(out)],
                       capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 1


def test_new_job_key(keys, tmp_path):
    tool = lib.BELLA / "tools" / "new_job_key.py"
    ids, bundle = tmp_path / "ids", tmp_path / "keys"
    cmd = [sys.executable, str(tool), "job1", "--identity-dir", str(ids), "--bundle-dir", str(bundle)]
    placeholder = tmp_path / "placeholder.txt"
    placeholder.write_text("# the operator host age recipient\nPLACEHOLDER\n")
    r = subprocess.run(cmd + ["--recipient", str(placeholder)], capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 2 and "placeholder" in r.stderr and not ids.exists()
    r = subprocess.run(cmd + ["--recipient", str(keys.recipient_file)], capture_output=True, text=True,
                       timeout=lib.T(60))
    assert r.returncode == 0, r.stderr
    secret = (ids / "job1.key").read_text().strip()
    assert stat.S_IMODE(os.stat(ids / "job1.key").st_mode) == 0o600
    assert stat.S_IMODE(os.stat(ids).st_mode) == 0o700
    assert secret.startswith("AGE-SECRET-KEY-1") and secret not in r.stdout + r.stderr
    wrapped = bundle / "job-job1.key.age"
    assert pyrage.decrypt(wrapped.read_bytes(), [keys.operator]).decode().strip() == secret
    assert str(x25519.Identity.from_str(secret).to_public()) in r.stdout
    # The wrapped copy passes the bundle check; a plaintext identity anywhere fails it.
    root = tmp_path / "bundle"
    (root / "keys").mkdir(parents=True)
    (root / "keys" / "job-job1.key.age").write_bytes(wrapped.read_bytes())
    shutil.copyfile(lib.BELLA / "keys" / "recipient.txt", root / "keys" / "recipient.txt")
    assert manifest.check(root) == []
    (root / "keys" / "notes.md").write_text(secret + "\n")
    assert any("age identity" in p for p in manifest.check(root))
    assert subprocess.run(cmd + ["--recipient", str(keys.recipient_file)], capture_output=True).returncode == 2


def forge_index(keys, out, v, mutate):
    """Re-seal, then rewrite the index the way an attacker on the node could (any recipient holder
    can write a valid age file)."""
    import json

    index = pack.seal(out, v)
    mutate(index)
    v.write_text(out / pack.INDEX, json.dumps(index))
    return index


def test_unpack_refuses_paths_outside_dest(keys, tmp_path):
    out, v = staged_run(keys)
    victim = tmp_path / "victim"
    victim.mkdir()
    (keys.root / "escape.age").write_bytes(pyrage.encrypt(b"plaintext", [keys.operator.to_public(), keys.job.to_public()]))
    for bad in ("../escape.age", str(keys.root / "escape.age"), "lora/../../escape.age", "./escape.age", ""):
        def mutate(index, bad=bad):
            index["encrypted"].append({"path": bad, "ct_sha256": None})
        forge_index(keys, out, v, mutate)
        dest = victim / "dest"
        problems = pack.unpack(out, keys.operator, dest)
        assert any("absolute or '..', refused" in p for p in problems), (bad, problems)
        assert not (victim / "escape").exists() and not (keys.root / "escape").exists()
    # A symlinked parent inside DEST is refused too: nothing is written through it.
    forge_index(keys, out, v, lambda index: None)
    dest = tmp_path / "dest2"
    dest.mkdir()
    (dest / "lora").symlink_to(victim)
    problems = pack.unpack(out, keys.operator, dest)
    assert any("lora/log.jsonl.age: would land outside" in p for p in problems), problems
    assert any("lora/ckpt/step-000004.age: would land outside" in p for p in problems), problems
    assert not (victim / "log.jsonl").exists() and not (victim / "ckpt").exists()


def test_seal_records_foreign_files(keys, tmp_path):
    out, v = staged_run(keys)
    stranger = x25519.Identity.generate()
    (out / "lora" / "other.age").write_bytes(pyrage.encrypt(b"not ours", [stranger.to_public()]))
    index = pack.seal(out, v)  # does not raise
    assert [e["path"] for e in index["foreign"]] == ["lora/other.age"]
    assert index["foreign"][0]["ct_sha256"] == pack.preflight.sha256_file(out / "lora" / "other.age")
    assert (out / pack.INDEX).exists()
    problems = pack.unpack(out, keys.operator, tmp_path / "operator")
    assert problems == ["lora/other.age: foreign file (not written by this job)"]
    r = subprocess.run([sys.executable, str(lib.BELLA / "pack.py"), "seal", "--out", str(out)],
                       env=lib.make_env(keys), capture_output=True, text=True, timeout=lib.T(120))
    assert r.returncode == 0 and "1 foreign" in r.stdout, r.stderr


def test_unpack_verifies_and_delivers_cleartext(keys, tmp_path):
    out, v = staged_run(keys)
    pack.seal(out, v)
    assert pack.unpack(out, keys.operator, tmp_path / "ok") == []
    assert (tmp_path / "ok" / "env-summary.txt").read_text() == "python: 3.11.17\n"
    (out / "env-summary.txt").write_text("python: 3.11.18\n")
    assert pack.unpack(out, keys.operator, tmp_path / "bad") == ["env-summary.txt: file differs from the index"]
    assert not (tmp_path / "bad" / "env-summary.txt").exists()
    (out / "env-summary.txt").unlink()
    assert pack.unpack(out, keys.operator, tmp_path / "gone") == ["env-summary.txt: in the index, missing"]


def test_unpack_checks_bundle_code_hash(keys, tmp_path):
    out, v = staged_run(keys)
    pack.seal(out, v)
    bundle = lib.copy_bundle(tmp_path / "bella")
    assert pack.unpack(out, keys.operator, tmp_path / "a", bundle=bundle) == []
    v.append_text("commands.log.age", "2026-10-30T00:00:00Z\tcontract suite started, code sha256 " + "0" * 64 + "\n"
                  "2026-10-30T00:00:01Z\tcontract suite passed, code sha256 " + "0" * 64 + "\n")
    pack.seal(out, v)
    assert pack.unpack(out, keys.operator, tmp_path / "b", bundle=bundle) == [
        f"contract gate passed for code sha256 {'0' * 64}, {gate.code_sha256(bundle)} in {bundle}"]
    (bundle / "tests" / "conftest.py").write_text("# changed after the run\n")
    problems = pack.unpack(out, keys.operator, tmp_path / "c", bundle=bundle)
    assert any("sealed on the node" in p for p in problems)


GATE_LOGS = {
    # A failed gate, then a pass appended for the same code: what an exported `exit` function did.
    "failed-then-passed": ["contract suite started, code sha256 {h}", "contract suite failed (exit 3), code sha256 {h}",
                           "contract suite passed, code sha256 {h}"],
    "passed-without-start": ["assistant: operator confirmed disabled", "contract suite passed, code sha256 {h}"],
    "start-for-other-code": ["contract suite started, code sha256 {o}", "contract suite passed, code sha256 {h}"],
    "start-not-adjacent": ["contract suite started, code sha256 {h}", "bench python bench.py exit=0",
                           "contract suite passed, code sha256 {h}"],
    "embedded-pass": ["contract suite started, code sha256 {h}",
                      "bench python bench.py contract suite passed, code sha256 {h} exit=0"],
    # A failure in a field before a second tab: the old parser kept only the text after the first.
    "tab-split-failure": ["contract suite started, code sha256 {h}",
                          "contract suite failed (exit 3)\tcontract suite passed, code sha256 {h}"],
    # The re-attack's repro: the failure in the first field, the pass after a tab, no timestamp.
    "failed-field-first": ["contract suite started, code sha256 {h}",
                           "RAW:contract suite failed (exit 3)\tcontract suite passed, code sha256 {h}"],
    "blank-line-between": ["contract suite started, code sha256 {h}", "", "contract suite passed, code sha256 {h}"],
}


@pytest.mark.parametrize("variant", sorted(GATE_LOGS))
def test_unpack_refuses_gate_log_without_a_clean_pass(keys, tmp_path, variant):
    out, v = staged_run(keys)
    bundle = lib.copy_bundle(tmp_path / "bella")
    h = gate.bundle_sha256(bundle)
    good = [f"contract suite started, code sha256 {h}", f"contract suite passed, code sha256 {h}"]
    v.append_text("commands.log.age", "".join(f"2026-10-30T00:00:0{i}Z\t{m}\n" for i, m in enumerate(good)))
    pack.seal(out, v)
    assert pack.unpack(out, keys.operator, tmp_path / "ok", bundle=bundle) == []
    lines = [m.format(h=h, o="0" * 64) for m in GATE_LOGS[variant]]
    v.append_text("commands.log.age", "".join(m[4:] + "\n" if m.startswith("RAW:") else f"2026-10-30T00:01:0{i}Z\t{m}\n"
                                              for i, m in enumerate(lines)))
    pack.seal(out, v)
    problems = pack.unpack(out, keys.operator, tmp_path / "bad", bundle=bundle)
    assert any(p.startswith("commands.log line ") for p in problems), problems
    if variant in ("failed-then-passed", "tab-split-failure", "failed-field-first"):
        assert any("the contract gate failed in this run" in p for p in problems), problems
    assert pack.unpack(out, keys.operator, tmp_path / "nobundle", bundle=None) != []


def test_stale_temp_files(keys, tmp_path):
    out, v = staged_run(keys)
    dead = out / "lora" / "ckpt" / ".step-000008.age.tmp-999999999"
    live = out / "lora" / "ckpt" / f".step-000012.age.tmp-{os.getpid()}"
    for p in (dead, live):
        p.write_bytes(pyrage.encrypt(b"half", [keys.operator.to_public()])[:40])
    # preflight and the sweep share crypto.temp_is_stale: a live writer's temp is neither.
    assert pack.preflight.scan_out(out) == [f"{dead}: stale partial write"]
    index = pack.seal(out, v)
    assert sorted(e["path"] for e in index["stale"]) == sorted(str(p.relative_to(out)) for p in (dead, live))
    assert sum("interrupted write" in p for p in pack.unpack(out, keys.operator, tmp_path / "operator")) == 2
    keys.vault(out)  # a writer starting on the dir removes the dead writer's temp, not a live one's
    assert not dead.exists() and live.exists()


def test_unpack_refuses_symlinked_dir_in_run_dir(keys, tmp_path):
    out, v = staged_run(keys)
    pack.seal(out, v)
    elsewhere = tmp_path / "elsewhere"
    (out / "lora").rename(elsewhere)
    (out / "lora").symlink_to(elsewhere)
    dest = tmp_path / "operator"
    problems = pack.unpack(out, keys.operator, dest)
    assert "lora: symlink in the run dir, refused" in problems, problems
    for rel in ("lora/log.jsonl.age", "lora/ckpt/step-000004.age"):
        assert f"{rel}: resolves outside {out}, refused" in problems, problems
    assert not (dest / "lora").exists()
