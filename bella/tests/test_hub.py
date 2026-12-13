"""hub.py (R4): age files only, token from the environment
only and never logged, private repo only, resume from the newest checkpoint. A fake hub, no network."""

import logging
import secrets
import sys
import types

import pytest

import bella_testlib as lib
import hub
from preflight import AGE_MAGIC


class FakeApi:
    def __init__(self, token=None, private=True):
        self.token, self.private, self.files, self.calls = token, private, {}, []

    def repo_info(self, repo_id, repo_type=None):
        self.calls.append(("repo_info", repo_id))
        return types.SimpleNamespace(private=self.private)

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None):
        self.calls.append(("upload_file", path_in_repo))
        with open(path_or_fileobj, "rb") as fh:
            self.files[path_in_repo] = fh.read()

    def list_repo_files(self, repo_id, repo_type=None):
        return sorted(self.files)

    def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None, cache_dir=None):
        from pathlib import Path

        self.calls.append(("hf_hub_download", local_dir, cache_dir))
        # Like the real client: cleartext metadata under local_dir, blobs and refs under cache_dir.
        meta = Path(local_dir) / ".cache" / "huggingface" / "download" / f"{filename}.metadata"
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(f"etag {filename}\n")
        if cache_dir:
            (Path(cache_dir) / "models--org--repo" / "refs").mkdir(parents=True, exist_ok=True)
            (Path(cache_dir) / "models--org--repo" / "refs" / "main").write_text("commit\n")
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.files[filename])
        return str(p)


def age_file(path):
    path.write_bytes(lib.age_header() + secrets.token_bytes(48))
    return path


@pytest.fixture
def fake_hfapi(monkeypatch):
    made = []

    def factory(token=None):
        made.append(FakeApi(token))
        return made[-1]

    mod = types.ModuleType("huggingface_hub")
    mod.HfApi = factory
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)
    return made


@pytest.mark.contract
@pytest.mark.parametrize("env_name", [None, "CEDIA_HF_SECRET"])
def test_hf_upload_token_from_env_not_logged(tmp_path, monkeypatch, capsys, caplog, fake_hfapi, env_name):
    token = "hf_" + secrets.token_hex(20)
    if env_name:
        monkeypatch.setenv("CLARA_HF_TOKEN_ENV", env_name)
    monkeypatch.setenv(env_name or "HF_TOKEN", token)
    caplog.set_level(logging.DEBUG)
    store = hub.open_store("hf")
    assert store.repo_id == hub.DEFAULT_REPO == "futuros/clara"
    assert fake_hfapi[0].token == token  # in memory, from the environment
    store.upload(age_file(tmp_path / "step-000004.age"), "lora/ckpt/step-000004.age")
    assert fake_hfapi[0].calls == [("repo_info", hub.DEFAULT_REPO), ("upload_file", "lora/ckpt/step-000004.age")]
    seen = capsys.readouterr()
    assert token not in seen.out + seen.err + caplog.text
    for f in tmp_path.rglob("*"):
        assert token.encode() not in f.read_bytes()


def test_missing_token_names_the_variable_only(monkeypatch, fake_hfapi):
    monkeypatch.setenv("CLARA_HF_TOKEN_ENV", "CEDIA_HF_SECRET")
    with pytest.raises(hub.HubError, match="CEDIA_HF_SECRET is not set"):
        hub.open_store("org/repo")


@pytest.mark.contract
@pytest.mark.parametrize("name, content, in_repo", [
    ("state.pt", b"PK\x03\x04", "lora/ckpt/state.pt"),
    ("log.jsonl", b'{"loss": 1}\n', "log.jsonl.age"),
    ("fake.age", b"PK\x03\x04 not age", "lora/ckpt/fake.age"),
    ("real.age", None, "lora/ckpt/real.pt"),
])
def test_hub_uploads_age_files_only(tmp_path, name, content, in_repo):
    p = tmp_path / name
    age_file(p) if content is None else p.write_bytes(content)
    api = FakeApi()
    for store in (hub.HfStore("org/repo", api=api), hub.DirStore(tmp_path / "dirhub")):
        with pytest.raises(hub.HubError, match="refusing"):
            store.upload(p, in_repo)
    assert api.calls == [] and not list((tmp_path / "dirhub").rglob("*"))


def test_hub_refuses_a_public_repo(tmp_path):
    with pytest.raises(hub.HubError, match="not private"):
        hub.HfStore("org/repo", api=FakeApi(private=False)).upload(age_file(tmp_path / "a.age"), "a.age")


def test_newest_checkpoint():
    names = ["lora/ckpt/step-000004.age", "lora/ckpt/step-000012.age", "lora/ckpt/step-000008.age", "x.age"]
    assert hub.newest(names, "lora/ckpt/") == "lora/ckpt/step-000012.age"
    assert hub.newest([], "lora/ckpt/") is None


@pytest.mark.contract
def test_hub_resume_from_newest_checkpoint(keys, tmp_path, baseline):
    store = f"file://{tmp_path / 'hub'}"
    env = lib.make_env(keys)
    first = lib.run_lora(env, tmp_path / "a", "--hub", store, "--kill-at-step", "6")
    assert first.returncode == 143, first.stdout + first.stderr
    pushed = sorted(p.name for p in (tmp_path / "hub" / "lora" / "ckpt").iterdir())
    assert pushed == ["step-000004.age", "step-000006.age"]
    # A fresh session: empty CLARA_OUT, resume from the store.
    second = lib.run_lora(env, tmp_path / "b", "--hub", store, "--resume-from", "hf")
    assert second.returncode == 0, second.stdout + second.stderr
    assert "fetched step-000006.age" in second.stdout and "resumed from step 6 " in second.stdout
    assert [r["loss"] for r in lib.read_log(keys, tmp_path / "b")] == baseline["losses"]


def test_download_leaves_only_age_in_clara_out(tmp_path, shm):
    api = FakeApi()
    api.files["lora/ckpt/step-000008.age"] = age_file(tmp_path / "src.age").read_bytes()
    api.files["lora/ckpt/notes.txt"] = b"plain\n"
    store = hub.HfStore("org/repo", api=api)
    out = tmp_path / "clara-out"
    scratch = shm / "clara-t" / "scratch"
    scratch.mkdir(parents=True)
    got = store.download("lora/ckpt/step-000008.age", out / "lora" / "ckpt" / "step-000008.age", scratch)
    assert got.read_bytes() == api.files["lora/ckpt/step-000008.age"]
    _, local_dir, cache_dir = api.calls[-1]
    assert local_dir.startswith(str(scratch)) and cache_dir.startswith(str(scratch))  # tmpfs, not CLARA_OUT
    assert [p for p in out.rglob("*") if p.is_file()] == [got]
    assert not list(scratch.iterdir())  # the download dir, metadata and cache are removed
    with pytest.raises(hub.HubError, match="refusing"):
        store.download("lora/ckpt/notes.txt", out / "notes.txt", scratch)
    assert [p for p in out.rglob("*") if p.is_file()] == [got] and not list(scratch.iterdir())


@pytest.mark.contract
def test_hub_refuses_magic_only_and_bad_length(tmp_path, shm):
    from crypto import AGE_CHUNK_CT, AGE_MAGIC, AGE_NONCE

    magic = tmp_path / "step-000001.age"
    magic.write_bytes(AGE_MAGIC + b'{"loss": 2.3}\n')
    bad_len = tmp_path / "step-000002.age"
    bad_len.write_bytes(lib.age_header() + bytes(AGE_NONCE + 2 * AGE_CHUNK_CT + 3))
    api = FakeApi()
    for p in (magic, bad_len):
        for store in (hub.HfStore("org/repo", api=api), hub.DirStore(tmp_path / "dirhub")):
            with pytest.raises(hub.HubError, match="refusing to upload"):
                store.upload(p, f"lora/ckpt/{p.name}")
        # Nor does a download that is not well-formed age land in CLARA_OUT.
        with pytest.raises(hub.HubError, match="refusing"):
            hub.place(p, tmp_path / "out" / p.name)
    assert api.calls == [] and not list((tmp_path / "dirhub").rglob("*"))
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())
    ok = age_file(tmp_path / "step-000003.age")
    hub.DirStore(tmp_path / "dirhub").upload(ok, "lora/ckpt/step-000003.age")


# --- config jobs (lora.py): local first, the hub second, never waited on -------------------------

import hashlib  # noqa: E402

from test_lora_resume import (  # noqa: E402
    fake_hf_calls, fake_hf_env, fake_hf_files, killed_at_12, losses, run_cfg, run_record, small_baseline, small_config,
)

assert small_baseline  # a module fixture, used below
PREFIX = "runs/lora-gemma-2-2b-dolly/"
REPO = ["--hub", "futuros/clara"]


def hf_secret():
    return "hf_" + secrets.token_hex(20)


@pytest.mark.contract
def test_hub_config_job_uploads_ciphertext_and_records_sha256(keys, tmp_path, small_baseline):
    s = hf_secret()
    env = fake_hf_env(lib.make_env(keys), tmp_path, "ok", secret=s)
    out = tmp_path / "out"
    r = run_cfg(env, small_config(tmp_path / "c.toml"), out, *REPO)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "hub: upload skipped" not in r.stdout
    files = fake_hf_files(tmp_path)
    rec = run_record(keys, out)
    assert set(files) == {PREFIX + n for n in rec["checkpoints"]} | {PREFIX + "record.json.age"}
    for name, ent in rec["checkpoints"].items():
        assert ent["status"] == "uploaded"
        assert hashlib.sha256(files[PREFIX + name].read_bytes()).hexdigest() == ent["sha256"]
        assert files[PREFIX + name].read_bytes().startswith(AGE_MAGIC)
    calls = fake_hf_calls(tmp_path)
    assert calls and all(c["match"] and not c["in_environ"] and not c["in_child_env"] for c in calls)
    assert losses(keys, out) == small_baseline


@pytest.mark.contract
@pytest.mark.parametrize("mode, label", [("401", "401"), ("403", "403"), ("network", "network error, ConnectionError"),
                                         (None, "no token")])
def test_hub_failure_logs_skip_keeps_training_local_only(keys, tmp_path, small_baseline, mode, label):
    env = fake_hf_env(lib.make_env(keys), tmp_path, mode or "ok", secret=hf_secret() if mode else None)
    out = tmp_path / "out"
    r = run_cfg(env, small_config(tmp_path / "c.toml"), out, *REPO)
    # A store that was opened and never took the final checkpoint: exit 14 (lora.FINAL_UPLOAD_EXIT); no store, 0.
    assert r.returncode == (14 if mode else 0), r.stdout + r.stderr
    assert f"hub: upload skipped ({label})" in r.stdout
    assert {e["status"] for e in run_record(keys, out)["checkpoints"].values()} == {"local-only"}
    assert not fake_hf_files(tmp_path)
    assert losses(keys, out) == small_baseline


@pytest.mark.contract
def test_hub_pending_local_only_uploaded_first_after_sha256_check(keys, tmp_path):
    cfg, out, _ = killed_at_12(keys, tmp_path)  # no credential: both checkpoints local-only
    assert {e["status"] for e in run_record(keys, out)["checkpoints"].values()} == {"local-only"}
    p = out / "ckpt" / "step-000010.age"
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    env = fake_hf_env(lib.make_env(keys), tmp_path, "ok", secret=hf_secret())
    r = run_cfg(env, cfg, out, "--drill-step", "0", *REPO)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "lora: step-000010.age not uploaded: sha256 does not match the run record" in r.stdout
    first, resumed = r.stdout.index("hub: uploading 1 local-only checkpoint(s)"), r.stdout.index("resumed from step 12 ")
    assert first < r.stdout.index("hub: uploaded step-000012.age") < resumed
    rec = run_record(keys, out)
    assert rec["checkpoints"]["step-000012.age"]["status"] == "uploaded"
    got = fake_hf_files(tmp_path)[PREFIX + "step-000012.age"].read_bytes()
    assert hashlib.sha256(got).hexdigest() == rec["checkpoints"]["step-000012.age"]["sha256"]
    assert PREFIX + "step-000010.age" not in fake_hf_files(tmp_path)


@pytest.mark.contract
def test_hub_resume_fetches_newest_verified_when_local_missing(keys, tmp_path, small_baseline):
    env = fake_hf_env(lib.make_env(keys), tmp_path, "ok", secret=hf_secret())
    cfg, _, _ = killed_at_12(keys, tmp_path, *REPO, env=env)
    # Tamper with the hub copy of step 12: the next session must skip it and take step 10.
    files = fake_hf_files(tmp_path)
    data = bytearray(files[PREFIX + "step-000012.age"].read_bytes())
    data[-1] ^= 1
    files[PREFIX + "step-000012.age"].write_bytes(bytes(data))
    fresh = tmp_path / "fresh"  # a new session: nothing local
    r = run_cfg(env, cfg, fresh, "--drill-step", "0", *REPO)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "lora: run record fetched from the hub" in r.stdout
    assert "step-000012.age (hub) refused: sha256 does not match the run record; not decrypted" in r.stdout
    assert "lora: fetched step-000010.age from the hub" in r.stdout and "resumed from step 10 " in r.stdout
    assert losses(keys, fresh) == small_baseline
    assert not [p for p in fresh.rglob("*") if p.is_file() and p.suffix != ".age"]


class _Body:
    """A response with a JSON body. Headers are absent unless given; the request is never a source for reason()."""

    def __init__(self, code, payload, headers=None):
        self.status_code = code
        self._payload = payload
        if headers is not None:
            self.headers = headers

    def json(self):
        return self._payload


def _exc(code, error, headers=None):
    exc = Exception("detail that must not be logged")
    exc.response = _Body(code, {"error": error} if not isinstance(error, dict) else error, headers)
    return exc


def test_reason_appends_a_plain_json_error():
    """HF's error string is kept when it is a plain sentence, including after whitespace is collapsed, and cut at 160."""
    assert hub.reason(_exc(400, "The part was rejected.")) == "400 - The part was rejected."
    assert hub.reason(_exc(400, "  The   part\nwas\trejected.  ", {"X-Error-Code": "BadRequest"})) == \
        "400 BadRequest - The part was rejected."
    got = hub.reason(_exc(400, "x" * 180))
    assert got == "400 - " + "x" * 160 and "detail that must not be logged" not in got


@pytest.mark.parametrize("error", [
    "rejected hf_" + "a" * 24 + " token",  # token-shaped: redact's hf_ pattern, and the hf_ substring
    "see https://example.com/repo for the file",  # a URL; colon and slash are in the allowlist
    "\n" * 40 + "{blob}\n" * 40,  # a newline-heavy blob, not a sentence
    "AGE-SECRET-KEY-1" + "Q" * 24,  # redact's age-identity pattern; charset would otherwise allow it
    "mail user@example.com",
])
def test_reason_drops_an_unsafe_json_error(error):
    assert hub.reason(_exc(400, error, {"X-Error-Code": "BadRequest"})) == "400 BadRequest"


def test_reason_drops_an_error_that_contains_an_env_secret(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "s3cretXYZ")
    assert hub.reason(_exc(400, "code s3cretXYZ here")) == "400"


def test_reason_ignores_a_body_that_is_not_a_string_error():
    assert hub.reason(_exc(400, {"error": {"message": "nested"}})) == "400"
    exc = Exception("detail that must not be logged")
    exc.response = _Body(400, ["not", "an", "object"])
    assert hub.reason(exc) == "400"

    class Broken:
        status_code = 400

        def json(self):
            raise ValueError("html")

    exc = Exception("detail that must not be logged")
    exc.response = Broken()
    assert hub.reason(exc) == "400"


def test_reason_does_not_read_the_request_or_other_headers():
    token = "hf_" + "b" * 24
    exc = _exc(400, "The part was rejected.", {"X-Error-Code": "BadRequest", "Authorization": token})
    exc.request = token
    exc.response.request = token
    got = hub.reason(exc)
    assert got == "400 BadRequest - The part was rejected." and token not in got


# --- a full repo (testbed, Nov 2026: futuros/clara over its private storage limit, a 400 retried for hours) ------

FULL = "Private repository storage limit reached, please upgrade your plan or free up space."


class _Text:
    def __init__(self, code, text):
        self.status_code, self.text, self.headers = code, text, {"X-Error-Code": "BadRequest"}


def _text_exc(code, text, message="detail that must not be logged"):
    exc = Exception(message)
    exc.response = _Text(code, text)
    return exc


@pytest.mark.contract
@pytest.mark.parametrize("make", [
    lambda code: _text_exc(code, FULL),  # response text
    lambda code: _exc(code, FULL),  # JSON error
    lambda code: _text_exc(code, "", f"{code} Client Error: {FULL.upper()}"),  # exception message, any case
])
@pytest.mark.parametrize("code", [400, 403, 413])
def test_a_full_repo_is_storage_full_not_retried_and_labelled(make, code):
    exc = make(code)
    assert hub.storage_full(exc) and not hub.retryable(exc)
    assert hub.reason(exc) == f"{code} storage-full"


@pytest.mark.contract
def test_storage_full_needs_a_4xx_and_both_words():
    assert not hub.storage_full(_text_exc(400, "The part was rejected."))
    assert hub.retryable(_text_exc(400, "The part was rejected."))
    assert not hub.storage_full(_text_exc(401, "Invalid credentials"))
    assert not hub.storage_full(_text_exc(400, "storage backend busy"))  # no "limit"
    assert not hub.storage_full(_text_exc(503, FULL)) and hub.retryable(_text_exc(503, FULL))
    assert not hub.storage_full(ConnectionError(FULL))  # no response: a network error, retried

    class Raises:
        status_code = 400

        @property
        def text(self):
            raise RuntimeError("stream consumed")

        def json(self):
            raise ValueError("html")

    exc = Exception("detail that must not be logged")
    exc.response = Raises()
    assert not hub.storage_full(exc) and hub.reason(exc) == "400"


@pytest.mark.contract
def test_a_full_repo_through_hfstore_is_labelled_without_its_text(tmp_path):
    class FullApi(FakeApi):
        def upload_file(self, **kw):
            self.calls.append(("upload_file", kw["path_in_repo"]))
            raise _text_exc(400, FULL)

    api = FullApi()
    with pytest.raises(Exception) as got:
        hub.HfStore("org/repo", api=api).upload(age_file(tmp_path / "a.age"), "a.age")
    label = hub.reason(got.value)
    assert hub.storage_full(got.value) and label == "400 storage-full"
    assert "limit" not in label and "detail" not in label
