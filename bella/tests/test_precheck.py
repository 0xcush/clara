"""Gated-model precheck (jobs/precheck.py) against a fake hub: accepted, 401, 403, 404 and a network
error. 401 and 403 fail closed with the licence message, every refusal exits 5, and no message or
output echoes the credential, even when the hub's exception text quotes it."""

import secrets
import subprocess
import sys
import types

import pytest

import bella_testlib as lib
import hub
import lora
from test_lora_resume import SHIPPED, fake_hf_calls, fake_hf_env

sys.path.insert(0, str(lib.BELLA / "jobs"))
import precheck  # noqa: E402

LICENCE_MSG = ("gemma-2-2b is gated: the token's account must accept the Gemma licence at "
               "https://huggingface.co/google/gemma-2-2b, and a fine-grained token also needs read access to "
               "public gated repos")


class HttpError(Exception):
    def __init__(self, code, text):
        super().__init__(text)
        self.response = types.SimpleNamespace(status_code=code)


class FakeApi:
    def __init__(self, outcome, sha=None, file_outcome="ok"):
        self.outcome, self.sha, self.file_outcome, self.calls, self.files = outcome, sha, file_outcome, [], []
        self.file_commit = self.file_location = None  # None: as the hub answers, the pin and the url itself

    def model_info(self, repo_id, revision=None, token=None, timeout=None):
        self.calls.append((repo_id, revision, token))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return types.SimpleNamespace(sha=self.sha or revision)

    def get_hf_file_metadata(self, *, url, token=None, timeout=None):
        self.files.append((url, token))
        if isinstance(self.file_outcome, BaseException):
            raise self.file_outcome
        return types.SimpleNamespace(commit_hash=self.file_commit or url.split("/")[-2],
                                     location=self.file_location or url)

    def hf_hub_download(self, *a, **k):
        raise AssertionError("precheck read a file through the HF cache (hf_hub_download)")


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    """The retry backoff, recorded instead of slept."""
    slept = []
    monkeypatch.setattr(precheck, "_sleep", slept.append, raising=False)
    return slept


def secret_value():
    return "hf_" + secrets.token_hex(20)


@pytest.fixture
def model():
    return lora.load_config(SHIPPED)["model"]


@pytest.mark.contract
def test_precheck_accepted(model):
    s = secret_value()
    api = FakeApi("ok")
    rc, msg = precheck.check(model, s, api=api)
    assert rc == 0 and "readable" in msg and s not in msg
    assert api.calls == [(model["id"], model["revision"], s)]


@pytest.mark.contract
@pytest.mark.parametrize("code", [401, 403])
def test_precheck_401_403_fail_closed_with_licence_message(model, code):
    s = secret_value()
    rc, msg = precheck.check(model, s, api=FakeApi(HttpError(code, f"Authorization: Bearer {s} refused")))
    assert rc == 5 and msg == f"precheck: refused ({code}): {LICENCE_MSG} (refuse:gated-{code})"
    assert s not in msg


@pytest.mark.contract
@pytest.mark.parametrize("outcome, rc, want, calls", [
    (HttpError(404, "no such revision for {s}"), 5, "refused (404)", 1),
    (HttpError(503, "busy for {s}"), 12, "hub not reachable (503) after 3 attempts", 3),
    (HttpError(429, "slow down {s}"), 12, "hub not reachable (429) after 3 attempts", 3),
    (ConnectionError("unreachable with {s}"), 12, "hub not reachable (network error, ConnectionError) after 3", 3),
    (TimeoutError("timed out with {s}"), 12, "hub not reachable (network error, TimeoutError) after 3", 3),
])
def test_precheck_404_refuses_and_an_unreachable_hub_is_12_after_3_attempts(model, outcome, rc, want, calls,
                                                                           no_retry_sleep):
    s = secret_value()
    outcome.args = (outcome.args[0].format(s=s),)
    api = FakeApi(outcome)
    got, msg = precheck.check(model, s, api=api)
    assert got == rc and want in msg and s not in msg, msg
    assert len(api.calls) == calls and no_retry_sleep == list(precheck.RETRY_SLEEP_S)[:calls - 1]
    assert msg.endswith("(refuse:hub-unreachable)") is (rc == 12)


@pytest.mark.contract
@pytest.mark.parametrize("file_outcome, location, commit, rc, tail, files", [
    (HttpError(502, "bad gateway {s}"), None, None, 12, "(refuse:hub-unreachable)", 3),
    (HttpError(404, "no file {s}"), None, None, 5, "(refuse:gated-404)", 1),
    ("ok", "https://huggingface.co/google/gemma-2-2b-moved/resolve/x/config.json", None, 5,
     "(refuse:access-redirect)", 1),
    ("ok", None, "0" * 40, 5, "(refuse:revision-mismatch)", 1),
])
def test_precheck_file_check_refuses_a_redirect_or_another_sha_and_retries_only_unreachable(
        model, file_outcome, location, commit, rc, tail, files):
    s = secret_value()
    if isinstance(file_outcome, BaseException):
        file_outcome.args = (file_outcome.args[0].format(s=s),)
    api = FakeApi("ok", file_outcome=file_outcome)
    api.file_location, api.file_commit = location, commit
    got, msg = precheck.check(model, s, api=api)
    assert (got, msg.endswith(tail)) == (rc, True), msg
    assert len(api.files) == files and s not in msg and "gemma-2-2b-moved" not in msg


@pytest.mark.contract
def test_precheck_refuses_other_resolved_revision_and_missing_secret(model):
    rc, msg = precheck.check(model, secret_value(), api=FakeApi("ok", sha="0" * 40))
    assert rc == 5 and "resolved revision" in msg
    rc, msg = precheck.check(model, None, api=FakeApi("ok"))
    assert rc == 5 and "HF_TOKEN is not set" in msg and LICENCE_MSG in msg


@pytest.mark.contract
@pytest.mark.parametrize("mode, rc", [("ok", 0), ("401", 5), ("403", 5), ("404", 5), ("network", 12)])
def test_precheck_cli_exit_codes_and_no_echo(keys, tmp_path, mode, rc):
    s = secret_value()
    env = fake_hf_env(lib.make_env(keys), tmp_path, mode, secret=s)
    r = subprocess.run([sys.executable, str(lib.BELLA / "jobs" / "precheck.py"), "--config", str(SHIPPED)],
                           env=env, capture_output=True, text=True, timeout=lib.T(120))
    assert r.returncode == rc, r.stdout + r.stderr
    assert s not in r.stdout + r.stderr and "Traceback" not in r.stderr
    if mode in ("401", "403"):
        assert LICENCE_MSG in r.stderr
    calls = fake_hf_calls(tmp_path)
    # Only an accepted model_info goes on to read config.json at the pinned sha; only the unreachable class retries.
    want = {"ok": ["model_info", "precheck_file"], "network": ["model_info"] * 3}.get(mode, ["model_info"])
    assert [c["what"] for c in calls] == want
    assert all(c["match"] and not c["in_environ"] and not c["in_child_env"] for c in calls)


@pytest.mark.contract
@pytest.mark.parametrize("value", ["hf_has a space inside", "hf_line\nbreak0000", "short"])
def test_precheck_malformed_secret_exits_5(keys, tmp_path, value):
    env = {**lib.make_env(keys), "HF_TOKEN": value}
    r = subprocess.run([sys.executable, str(lib.BELLA / "jobs" / "precheck.py"), "--config", str(SHIPPED)],
                           env=env, capture_output=True, text=True, timeout=lib.T(120))
    assert r.returncode == 5 and "HF_TOKEN is malformed" in r.stderr, r.stdout + r.stderr
    assert value not in r.stdout + r.stderr


@pytest.mark.contract
@pytest.mark.parametrize("code", [401, 403])
def test_precheck_runs_before_any_download_on_a_real_run(monkeypatch, capsys, code):
    """lora.py on a real run: the stage token, then the precheck; a 401/403 exits 5 before the
    model config, tokenizer, weights or data are fetched."""
    s = secret_value()
    monkeypatch.setenv("HF_TOKEN", s)
    monkeypatch.setattr(lora.gate, "consume_token", lambda stage: None)
    monkeypatch.setattr(lora, "quiet_libraries", lambda: None)
    monkeypatch.setattr(lora.STOP, "install", lambda: lora.STOP)
    seen = []
    fake = types.ModuleType("huggingface_hub")

    def make_api(token=None):
        seen.append("HfApi")
        return FakeApi(HttpError(code, f"denied {s}"))

    def forbidden(*a, **k):
        raise AssertionError("downloaded before the precheck passed")

    fake.HfApi, fake.hf_hub_download = make_api, forbidden
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.setattr(lora, "run_job", forbidden)
    monkeypatch.setattr(lora, "Vault", forbidden)
    assert lora.main(["--config", str(SHIPPED)]) == 5
    out = capsys.readouterr()
    assert LICENCE_MSG in out.err and s not in out.out + out.err
    assert seen == ["HfApi"] and "HF_TOKEN" not in lora.os.environ
    lora._SECRETS.clear()


def test_precheck_reason_labels_carry_no_text():
    s = secret_value()
    assert hub.reason(HttpError(403, s)) == "403"
    assert hub.reason(OSError(s)) == "network error, OSError"


@pytest.mark.contract
@pytest.mark.parametrize("code", [401, 403])
def test_precheck_model_info_ok_but_file_refused(model, code):
    """model_info answers 200 on a gated repo whose terms the account has not accepted; reading
    config.json at the pinned sha is what proves access, and its 401/403 refuses with exit 5."""
    s = secret_value()
    api = FakeApi("ok", file_outcome=HttpError(code, f"denied for token {s}"))
    rc, msg = precheck.check(model, s, api=api)
    assert rc == precheck.REFUSED and f"refused ({code}) reading config.json" in msg and LICENCE_MSG in msg
    assert s not in msg
    assert api.files == [(f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/config.json", s)]


@pytest.mark.contract
def test_precheck_sha_mismatch_refuses_before_any_file(model):
    api = FakeApi("ok", sha="0" * 40)
    rc, msg = precheck.check(model, secret_value(), api=api)
    assert rc == precheck.REFUSED and f"resolved revision {model['revision']} to {'0' * 40}" in msg
    assert api.files == []


def test_precheck_reports_the_full_revision(model):
    rc, msg = precheck.check(model, secret_value(), api=FakeApi("ok"))
    assert rc == 0 and model["revision"] in msg and len(model["revision"]) == 40


REPO = "futuros/clara"


def _who(role, global_=(), scoped=()):
    return {"auth": {"accessToken": {"role": role, "fineGrained": {"global": list(global_), "scoped": list(scoped)}}}}


def _scoped(kind, name, *perms):
    return {"entity": {"type": kind, "name": name}, "permissions": list(perms)}


class WhoamiApi(FakeApi):
    def __init__(self, who):
        super().__init__("ok", sha=None)
        self.who = who

    def whoami(self, token=None):
        if isinstance(self.who, Exception):
            raise self.who
        return self.who


@pytest.mark.parametrize("who, refused", [
    (_who("fineGrained", scoped=[_scoped("model", REPO, "repo.content.read", "repo.write"),
                                 _scoped("model", "google/gemma-2-2b", "repo.content.read")]), None),
    (_who("fineGrained", scoped=[_scoped("model", REPO, "repo.write"), _scoped("model", "someone/other", "repo.write")]),
     "write on model someone/other"),
    (_who("fineGrained", scoped=[_scoped("org", "futuros", "repo.write")]), "whole org futuros"),
    (_who("fineGrained", global_=["repo.write"]), "global write"),
    (_who("write"), "classic write token"),
])
def test_token_scope_refuses_any_write_beyond_the_checkpoint_repo(model, who, refused):
    api = WhoamiApi(who)
    api.sha = model["revision"]
    rc, msg = precheck.check(model, secret_value(), api=api, write_repo=REPO)
    if refused:
        assert rc == precheck.REFUSED and refused in msg, msg
    else:
        assert rc == 0 and f"write only on {REPO} (heuristic" in msg, msg
    assert secret_value() not in msg


# The node token from 2026-11-08: write on the checkpoint repo, which also holds the governance SFT data, and nothing
# else.
NODE_TOKEN = [_scoped("model", REPO, "repo.content.read", "repo.write")]


@pytest.mark.parametrize("who, refused", [
    (_who("fineGrained", scoped=NODE_TOKEN), None),
    (_who("fineGrained", scoped=[_scoped("user", "futuros", "repo.content.read", "repo.write")]),
     "whole user futuros"),
    (_who("fineGrained", scoped=NODE_TOKEN + [_scoped("user", "futuros", "repo.write")]), "whole user futuros"),
])
def test_token_scope_node_token_shapes(model, who, refused):
    api = WhoamiApi(who)
    api.sha = model["revision"]
    rc, msg = precheck.check(model, secret_value(), api=api, write_repo=REPO)
    if refused:
        assert rc == precheck.REFUSED and refused in msg, msg
    else:
        assert rc == 0 and f"write only on {REPO} (heuristic" in msg, msg
    assert secret_value() not in msg


@pytest.mark.parametrize("who", [{}, {"auth": {}}, _who("fineGrained") | {"auth": {"accessToken": {"role": "fineGrained"}}},
                                 RuntimeError("no network")])
def test_token_scope_not_reported_is_labelled_heuristic_not_refused(model, who):
    api = WhoamiApi(who)
    api.sha = model["revision"]
    rc, msg = precheck.check(model, secret_value(), api=api, write_repo=REPO)
    assert rc == 0 and "token scope: not checked (heuristic)" in msg, msg


def test_token_scope_skipped_without_a_repo(model):
    api = WhoamiApi(RuntimeError("must not be called"))
    api.sha = model["revision"]
    rc, msg = precheck.check(model, secret_value(), api=api)
    assert rc == 0 and "token scope" not in msg


# -- the HF cache never answers for the hub ---------------------------------------------------

CONFIG_BYTES = b'{"model_type": "gemma2"}'
REV = "c5ebcd40d208330abc697524c919956e692655cf"


@pytest.fixture
def mock_hub(tmp_path, monkeypatch):
    """The real HfApi over an httpx2 MockTransport (no network) with an HF cache of its own: model_info is 200 in
    every mode, as on the hub; in mode 403 every resolve answers 403 GatedRepo, HEAD and GET alike."""
    import hashlib

    import httpx2
    import huggingface_hub
    from huggingface_hub import constants
    from huggingface_hub.utils import _http

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    state = {"mode": "ok", "log": []}

    def handler(req):
        state["log"].append((state["mode"], req.method, req.url.path, "authorization" in req.headers))
        if req.url.path.startswith("/api/models/"):
            return httpx2.Response(200, json={"id": "google/gemma-2-2b", "sha": req.url.path.rsplit("/", 1)[-1],
                                              "siblings": [{"rfilename": "config.json"}]})
        if state["mode"] == "403":
            msg = "Access to model is restricted: accept the conditions"
            return httpx2.Response(403, headers={"X-Error-Code": "GatedRepo", "X-Error-Message": msg})
        rev = req.url.path.split("/")[4]
        h = {"X-Repo-Commit": rev, "ETag": f'"{hashlib.sha256(CONFIG_BYTES).hexdigest()}"',
             "Content-Length": str(len(CONFIG_BYTES))}
        return httpx2.Response(200, headers=h, content=b"" if req.method == "HEAD" else CONFIG_BYTES)

    huggingface_hub.set_client_factory(lambda: httpx2.Client(transport=httpx2.MockTransport(handler)))
    try:
        yield huggingface_hub.HfApi(), state
    finally:
        huggingface_hub.set_client_factory(_http.default_client_factory)


def test_precheck_never_answers_from_the_hf_cache(model, mock_hub):
    """The sequence: a licensed run caches config.json at the pinned sha (the idle-cull case, mode ok), then
    a token whose account has not accepted the licence (mode 403). hf_hub_download at a commit sha returns the cached
    file without a request; precheck must still ask the hub and refuse with exit 5, gated-403."""
    api, state = mock_hub
    s = secret_value()
    cached = api.hf_hub_download(model["id"], "config.json", revision=model["revision"], token=s)
    state["mode"] = "403"
    # The cache shortcut itself, as huggingface_hub ships it: no request at all in mode 403.
    n = len(state["log"])
    assert api.hf_hub_download(model["id"], "config.json", revision=model["revision"], token=s) == cached
    assert state["log"][n:] == []
    rc, msg = precheck.check(model, s, api=api)
    assert rc == precheck.REFUSED, msg
    assert msg == f"precheck: refused (403) reading config.json: {LICENCE_MSG} (refuse:gated-403)"
    assert ("403", "HEAD", f"/{model['id']}/resolve/{model['revision']}/config.json", True) in state["log"][n:]
    assert s not in msg


def test_precheck_passes_live_in_mode_ok_with_an_empty_cache(model, mock_hub, tmp_path):
    api, state = mock_hub
    rc, msg = precheck.check(model, secret_value(), api=api)
    assert rc == 0 and "readable" in msg, msg
    assert [e[1] for e in state["log"]] == ["GET", "HEAD"]
    assert not (tmp_path / "hf" / "hub").exists() or not list((tmp_path / "hf" / "hub").rglob("config.json"))


class _Resp:
    def __init__(self, status, headers):
        self.status, self.headers = status, headers

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class LiveOpener:
    """urllib's opener as live_access calls it: records (method, url, timeout, Authorization is the token) and answers
    `status` with `headers` (an HTTPError from 300 up, as with redirects not followed), or raises `exc`."""

    def __init__(self, status=200, headers=None, exc=None, token=None):
        self.status, self.headers, self.exc, self.token, self.log = status, headers or {}, exc, token, []

    def open(self, req, timeout=None):
        import email.message
        import urllib.error

        self.log.append((req.get_method(), req.full_url, timeout,
                         req.get_header("Authorization") == f"Bearer {self.token}"))
        if self.exc is not None:
            raise self.exc
        hdrs = email.message.Message()
        for k, v in self.headers.items():
            hdrs[k] = v
        if self.status >= 300:
            raise urllib.error.HTTPError(req.full_url, self.status, f"denied {self.token}", hdrs, None)
        return _Resp(self.status, hdrs)


HEAD_ONE = ("HEAD", f"https://huggingface.co/google/gemma-2-2b/resolve/{REV}/config.json", 20.0, True)


@pytest.mark.contract
@pytest.mark.parametrize("status, headers, rc, tail, attempts", [
    (200, {"X-Repo-Commit": REV}, 0, "readable with this token (live, uncached)", 1),
    (200, {}, 5, "(refuse:revision-mismatch)", 1),
    (200, {"X-Repo-Commit": "0" * 40}, 5, "(refuse:revision-mismatch)", 1),
    (302, {"X-Repo-Commit": REV, "Location": "https://cdn.example/x"}, 5, "(refuse:access-redirect)", 1),
    (307, {"X-Repo-Commit": REV, "Location": "/google/gemma-2-2b-moved/resolve/x/config.json"}, 5,
     "(refuse:access-redirect)", 1),
    (301, {"Location": "https://huggingface.co/x"}, 5, "(refuse:access-redirect)", 1),
    (401, {"X-Error-Code": "GatedRepo"}, 5, "(refuse:gated-401)", 1),
    (403, {"X-Error-Code": "GatedRepo"}, 5, "(refuse:gated-403)", 1),
    (404, {"X-Error-Code": "RevisionNotFound"}, 5, "(refuse:gated-404)", 1),
    (400, {}, 5, "(refuse:config-unreadable)", 1),
    (204, {"X-Repo-Commit": REV}, 5, "(refuse:config-unreadable)", 1),
    (429, {}, 12, "(refuse:hub-unreachable)", 3),
    (500, {}, 12, "(refuse:hub-unreachable)", 3),
    (503, {}, 12, "(refuse:hub-unreachable)", 3),
])
def test_live_access_accepts_only_a_200_at_the_pin_and_retries_only_the_unreachable(model, status, headers, rc,
                                                                                   tail, attempts, no_retry_sleep):
    s = secret_value()
    op = LiveOpener(status, headers, token=s)
    got, msg = precheck.live_access(model, s, opener=op, who="launch: access")
    assert (got, msg.endswith(tail), msg.startswith("launch: access: ")) == (rc, True, True), msg
    assert op.log == [HEAD_ONE] * attempts and HEAD_ONE[2] == precheck.LIVE_TIMEOUT_S
    assert no_retry_sleep == list(precheck.RETRY_SLEEP_S)[:attempts - 1]
    assert s not in msg and "cdn.example" not in msg
    if status in (401, 403):
        assert LICENCE_MSG in msg


@pytest.mark.contract
def test_live_access_network_failure_missing_token_and_bad_config_refuse(model):
    import urllib.error

    s = secret_value()
    import socket

    for exc in (urllib.error.URLError(f"no route {s}"), urllib.error.URLError(socket.gaierror(-2, f"Name {s}")),
                urllib.error.URLError(ConnectionRefusedError(111, f"refused {s}")), TimeoutError(f"timed out {s}")):
        op = LiveOpener(exc=exc, token=s)
        rc, msg = precheck.live_access(model, s, opener=op)
        assert rc == 12 and msg.endswith("after 3 attempts; nothing downloaded, nothing refused: retry later "
                                         "(refuse:hub-unreachable)"), msg
        assert f"(network error, {type(exc).__name__})" in msg and s not in msg and len(op.log) == 3
    op = LiveOpener()
    assert precheck.live_access(model, None, opener=op)[1].endswith("(refuse:token-missing)") and op.log == []
    for bad in ({"revision": "main"}, {"id": "../x"}, {"revision": "C5EBCD40D208330ABC697524C919956E692655CF"}):
        rc, msg = precheck.live_access({**model, **bad}, s, opener=op)
        assert (rc, msg.endswith("(refuse:config-invalid)")) == (2, True) and op.log == []


def test_the_default_opener_follows_no_redirect():
    import urllib.request

    h = precheck._NoRedirect()
    req = urllib.request.Request("https://huggingface.co/x", headers={"Authorization": "Bearer t"})
    assert h.redirect_request(req, None, 302, "Found", {}, "https://cdn.example/x") is None


# -- nothing in the environment skips or redirects the hub check ------------------------------------------------------

@pytest.mark.contract
@pytest.mark.parametrize("var, value", [("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"),
                                        ("HF_DATASETS_OFFLINE", "1"), ("HF_ENDPOINT", "https://hub.example")])
def test_precheck_refuses_an_offline_or_endpoint_variable_before_any_request(model, monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    api = FakeApi("ok")
    rc, msg = precheck.check(model, secret_value(), api=api)
    assert rc == 5 and msg == (f"precheck: {var} set: the hub check is never skipped or sent elsewhere; unset it "
                               "(refuse:hub-env)"), msg
    assert api.calls == [] and api.files == [] and value not in msg


@pytest.mark.contract
@pytest.mark.parametrize("var", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_ENDPOINT"])
def test_a_real_run_never_carries_an_offline_or_endpoint_variable(var, tmp_path):
    """From the kernel: launch.run_env keeps run.sh's keep lists only (none names an HF_* but HF_HOME on a dry run);
    env.sh sets none of them."""
    import launch

    assert not any(n.startswith(("HF_", "TRANSFORMERS_")) for n in launch.run_keep())
    assert [n for n in launch.run_keep(name="_bella_dry_keep") if n.startswith("HF_")] == ["HF_HOME"]
    environ = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", var: "https://hub.example" if var == "HF_ENDPOINT"
               else "1"}
    for dry in (False, True):
        assert var not in launch.run_env(environ, dry=dry)
    r = subprocess.run(["/usr/bin/env", "-i", f"HOME={tmp_path}", "PATH=/usr/bin:/bin", "/bin/bash", "-c",
                        f'source "{lib.BELLA}/env.sh" && env'], capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 0, r.stderr
    assert not any(ln.split("=", 1)[0] in precheck.HUB_ENV_VARS for ln in r.stdout.splitlines()), r.stdout


@pytest.mark.contract
@pytest.mark.parametrize("extra", ['[env]\nHF_HUB_OFFLINE = "1"\n', '[env]\nHF_ENDPOINT = "https://hub.example"\n'])
def test_the_job_config_has_no_place_for_them(tmp_path, extra):
    cfg = tmp_path / "job.toml"
    cfg.write_text(SHIPPED.read_text() + "\n" + extra)
    with pytest.raises(lora.ConfigError, match=r"unknown section \[env\]"):
        lora.load_config(cfg)
    text = SHIPPED.read_text().replace("[model]\n", '[model]\nendpoint = "https://hub.example"\n', 1)
    cfg.write_text(text)
    with pytest.raises(lora.ConfigError, match="unknown key model.endpoint"):
        lora.load_config(cfg)


# -- the hub's resolve-cache redirect (testbed, Nov 2026) -------------------------------------------------

G4 = "google/gemma-4-12B"
G4_REV = "1a2c7729392586f5ecddae8807ee2ef741eabb9a"
# The Location huggingface.co gave from the operator host on 2026-11-08 for HEAD /google/gemma-4-12B/resolve/<pin>/config.json.
CACHE = (f"/api/resolve-cache/models/{G4}/{G4_REV}/config.json?%2F{G4.replace('/', '%2F')}%2Fresolve%2F{G4_REV}"
         "%2Fconfig.json=&etag=%226d3994fd0b98fd5eaaaadbf918bd826d778ce5ea%22")
OTHER = "0" * 40


@pytest.fixture
def g4():
    return lora.load_config(lib.BELLA / "jobs" / "lora-gemma-4-12b-dolly.toml")["model"]


REDIRECT_CASES = [
    # (Location, X-Repo-Commit, admitted)
    (CACHE, G4_REV, True),
    (f"/api/resolve-cache/models/{G4}/{G4_REV}/config.json", G4_REV, True),
    (f"https://huggingface.co{CACHE}", G4_REV, True),
    (CACHE, None, False),
    (CACHE, OTHER, False),
    (CACHE.replace(G4, "google/gemma-4-27B", 1), G4_REV, False),
    (CACHE.replace(G4, "google/gemma-4-12b", 1), G4_REV, False),
    (CACHE.replace(G4_REV, OTHER, 1), G4_REV, False),
    (CACHE.replace("config.json?", "model.safetensors?", 1), G4_REV, False),
    (CACHE.replace("config.json?", "config.json/x?", 1), G4_REV, False),
    (CACHE.replace("/api/resolve-cache/models/", "/api/resolve-cache/datasets/", 1), G4_REV, False),
    (CACHE.replace(G4, G4.replace("/", "%2F"), 1), G4_REV, False),
    (f"https://cdn.example{CACHE}", G4_REV, False),
    (f"http://huggingface.co{CACHE}", G4_REV, False),
    (f"https://huggingface.co:8443{CACHE}", G4_REV, False),
    (f"https://user@huggingface.co{CACHE}", G4_REV, False),
    (f"//cdn.example{CACHE}", G4_REV, False),
    (f"{CACHE}#frag", G4_REV, False),
    (f"/{G4}-moved/resolve/{G4_REV}/config.json", G4_REV, False),
    (None, G4_REV, False),
]


@pytest.mark.contract
@pytest.mark.parametrize("location, commit, admitted", REDIRECT_CASES)
@pytest.mark.parametrize("status", [307, 302])
def test_live_access_admits_only_the_resolve_cache_redirect_of_this_file_at_the_pin(g4, location, commit, admitted,
                                                                                   status):
    s = secret_value()
    headers = {k: v for k, v in (("Location", location), ("X-Repo-Commit", commit)) if v is not None}
    op = LiveOpener(status, headers, token=s)
    rc, msg = precheck.live_access(g4, s, opener=op, who="launch: access")
    assert op.log == [("HEAD", f"https://huggingface.co/{G4}/resolve/{G4_REV}/config.json", 20.0, True)]
    if admitted:
        assert (rc, msg) == (0, f"launch: access: {G4}@{G4_REV} readable with this token (live, uncached; hub "
                                f"resolve-cache {status})")
    else:
        assert rc == 5 and msg.endswith("(refuse:access-redirect)"), msg
    assert s not in msg and "cdn.example" not in msg and "resolve-cache/models" not in msg


@pytest.mark.contract
def test_live_access_refuses_the_case_renamed_redirect():
    """google/gemma-4-12b (lower case) 307s to /google/gemma-4-12B/resolve/...: a renamed repo, refused, not followed;
    and the resolve-cache of the upper-case repo is not this id's either."""
    low = {**lora.load_config(lib.BELLA / "jobs" / "lora-gemma-4-12b-dolly.toml")["model"], "id": "google/gemma-4-12b"}
    s = secret_value()
    for location in (f"/{G4}/resolve/{G4_REV}/config.json", CACHE):
        op = LiveOpener(307, {"Location": location, "X-Repo-Commit": G4_REV}, token=s)
        rc, msg = precheck.live_access(low, s, opener=op)
        assert rc == 5 and msg.endswith("(refuse:access-redirect)") and len(op.log) == 1, msg


@pytest.mark.contract
@pytest.mark.parametrize("location, commit, admitted", REDIRECT_CASES)
def test_precheck_file_check_admits_only_the_resolve_cache_location_at_the_pin(g4, location, commit, admitted):
    """get_hf_file_metadata follows a same-host redirect itself and reports where it ended (location) and that
    answer's X-Repo-Commit (commit_hash): the same rule as live_access."""
    s = secret_value()
    api = FakeApi("ok")
    url = f"https://huggingface.co/{G4}/resolve/{G4_REV}/config.json"

    def meta(*, url, token=None, timeout=None):
        api.files.append((url, token))
        return types.SimpleNamespace(commit_hash=commit, location=url if location is None else
                                     urllib.parse.urljoin(url, location))

    import urllib.parse

    api.get_hf_file_metadata = meta
    rc, msg = precheck.check(g4, s, api=api)
    assert api.files == [(url, s)]
    if admitted:
        assert (rc, msg) == (0, f"precheck: {G4}@{G4_REV} readable with this token")
    elif location is None:
        assert rc == 0  # no redirect: the url itself, the pin
    elif precheck.resolve_cache_redirect(urllib.parse.urljoin(url, location), G4, G4_REV):
        assert rc == 5 and msg.endswith("(refuse:revision-mismatch)"), msg
    else:
        assert rc == 5 and msg.endswith("(refuse:access-redirect)"), msg
    assert s not in msg and "cdn.example" not in msg


@pytest.mark.contract
def test_the_resolve_cache_match_is_exact_about_host_path_and_shape():
    m = precheck.resolve_cache_redirect
    assert m(CACHE, G4, G4_REV) and m(f"https://huggingface.co{CACHE}", G4, G4_REV)
    assert not m(CACHE, "google/gemma-2-2b", G4_REV) and not m(CACHE, G4, OTHER)
    for bad in (None, 3, "", "https://[::1", "https://huggingface.co.evil.example" + CACHE):
        assert not m(bad, G4, G4_REV)
