"""No secret reaches an output: not the HF token, not the job identity, not a stray age identity,
in cleartext, inside the encrypted files, or on the argv of any process a run starts."""

import logging
import re
import secrets
import sys
import types

import pytest

import bella_testlib as lib
import hub
import redact
from test_hub import FakeApi, age_file


def files_under(root):
    return [p for p in root.rglob("*") if p.is_file()]


@pytest.mark.contract
def test_no_secrets_in_logs(dry_session, keys, tmp_path, monkeypatch, capsys, caplog):
    s = dry_session
    planted = list(s["planted"].values())
    assert s["codes"] == [0, 143, 143, 0], "\n".join(s["texts"])
    assert all(any((h / "lora" / "ckpt").iterdir()) for h in s["hubs"])  # uploads did happen
    assert "fetched step-000012.age from the hub" in s["texts"][-2]  # the --resume-from hf run
    assert any(b"lora_smoke.py" in a for a in s["argv"]) and any(b"redact.py" in a for a in s["argv"])
    files = files_under(s["root"])
    assert len(files) > 50
    assert lib.leaks(planted, s["texts"], s["argv"], files, s["keys"]) == []

    # The private-repo path in subprocesses: HfStore reads the token, pushes, and a fresh run
    # resumes from the newest checkpoint (fake HfApi, no network).
    token = s["planted"]["HF_TOKEN"]
    d = lib.hf_drill(lib.BELLA, keys, tmp_path, {**lib.make_env(keys), "HF_TOKEN": token})
    assert d["codes"] == [143, 0], "\n".join(d["texts"])
    assert "fetched step-000006.age from the hub" in d["texts"][1]
    assert sorted(p.name for p in (d["hub"] / "lora" / "ckpt").iterdir())[-1] == "step-000012.age"
    hf_files = [p for p in files_under(tmp_path) if "fake-hf-site" not in p.parts]
    assert lib.leaks([token, str(keys.job)], d["texts"], d["argv"], hf_files, keys) == []
    for out in d["outs"]:  # nothing but ciphertext lands in the run dir, the hub cache included
        assert all(p.read_bytes().startswith(b"age-encryption.org/v1\n") for p in files_under(out))

    # The same in process, with logging captured.
    monkeypatch.setenv("HF_TOKEN", token)
    made = []
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(HfApi=lambda token=None: made.append(FakeApi(token)) or made[-1]))
    caplog.set_level(logging.DEBUG)
    store = hub.open_store("hf")
    store.upload(age_file(tmp_path / "step-000001.age"), "lora/ckpt/step-000001.age")
    store.download(hub.newest(store.list(), "lora/ckpt/"), tmp_path / "back" / "step-000001.age", keys.shm)
    assert made[0].token == token
    seen = capsys.readouterr()
    assert lib.leaks(planted, [seen.out, seen.err, caplog.text], [], [], s["keys"]) == []

    # redact() masks each of them wherever they would be printed.
    for k, v in s["planted"].items():
        monkeypatch.setenv(k, v)
    line = " ".join(planted)
    assert not any(v in redact.redact(line) for v in planted)


MUTANTS = {
    "print in list": ("    def list(self) -> list[str]:\n        self._check_private()\n",
                      "    def list(self) -> list[str]:\n        self._check_private()\n        print(read_token())\n"),
    "print in download": ("        self._check_private()\n        work = scratch",
                          "        self._check_private()\n        print('token', read_token(), flush=True)\n"
                          "        work = scratch"),
    "token on a child's argv": (
        "        self._check_private()\n        self.api.upload_file(",
        "        self._check_private()\n        import subprocess\n"
        "        subprocess.run([sys.executable, '-c', 'import time; time.sleep(0.5)', read_token()])\n"
        "        self.api.upload_file("),
}


@pytest.mark.parametrize("mutant", sorted(MUTANTS))
def test_secret_checks_catch_mutants(keys, tmp_path, mutant):
    """The leak check above fails on a hub.py that prints the token in list/download or passes it
    on a child's command line."""
    bundle = lib.copy_bundle(tmp_path / "bella")
    src = (bundle / "hub.py").read_text()
    old, new = MUTANTS[mutant]
    assert src.count(old) == 1, mutant
    (bundle / "hub.py").write_text(src.replace(old, new))
    token = "hf_" + secrets.token_hex(20)
    d = lib.hf_drill(bundle, keys, tmp_path, {**lib.make_env(keys), "HF_TOKEN": token})
    found = lib.leaks([token], d["texts"], d["argv"], [], keys)
    kind = "argv" if "argv" in mutant else "output"
    assert any(f.startswith(kind) for f in found), (mutant, found, d["texts"])


def test_run_sh_output_redacted_and_lowercase_identity(keys, tmp_path):
    # A lowercase identity (bech32 is case-insensitive) from a key file, never exported.
    lower = str(keys.job).lower()
    assert redact.redact(f"key {lower} end") == "key [REDACTED] end"
    assert redact.redact(f"key {keys.job} end") == "key [REDACTED] end"
    # run.sh run directly: whatever any step prints passes through redact.py. A job name that is
    # refused gets echoed in the error; it carries the secrets here.
    token = "hf_" + secrets.token_hex(20)
    for job, secret in ((token + "/x", token), (lower + "/x", lower)):
        env = lib.make_env(keys, key_mode="file", HF_TOKEN=token, BELLA_JOB=job)
        argv = []
        r = lib.run_sh(env, "bench", "--dry-run", argv_log=argv)
        assert r.returncode != 0 and "bad job name" in r.stderr, r.stderr
        assert secret not in r.stdout + r.stderr and "[REDACTED]" in r.stderr
        assert any(re.search(rb"redact\.py", a) for a in argv)
