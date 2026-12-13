"""Gated-model access check, before any download.

    python bella/jobs/precheck.py --config bella/jobs/lora-gemma-2-2b-dolly.toml

Asks the hub for model_info at the pinned revision with the token from the variable the config
names, compares the sha it resolves to the pin, then asks the hub for config.json at that sha with the token, a live
HEAD (model_info answers 200 on a gated repo even when the terms are not accepted). Never hf_hub_download: for a
commit sha it returns a cached snapshot file without asking the hub, so a cache an earlier licensed run left in
HF_HOME would pass a token whose account never accepted the licence. launch.py runs the
same live check (live_access, stdlib only) right after the sealed blob opens. Exit 0 when the token can read
that revision; exit 5 otherwise, with one line and no stack
trace: 401 and 403 both mean the account has not accepted the licence or the token lacks gated
read, and say so. lora.py runs check() itself on every real run before it loads anything. Messages
carry the status code or the exception class only, never the exception text or the token.

Token scope (heuristic, not proven): with the checkpoint repo given, check() then asks the hub's whoami for
the token's own scopes and refuses (exit 5) a token that reports write anywhere but that repo: a classic write
token, a global or org/user-level write, or a write scope on another repo. It trusts the hub's report of the
token, so it is a heuristic; when whoami gives no scopes it says "token scope: not checked (heuristic)" and the
run goes on.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Before any bella import: no bytecode next to the unpacked bundle.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hub  # noqa: E402

REFUSED = 5
# The hub could not be asked (5xx, 429, timeout, connection or DNS failure): not a refusal of the token, so not 5.
UNREACHABLE = 12
HUB = "https://huggingface.co"
LIVE_TIMEOUT_S = 20.0        # per attempt
ATTEMPTS = 3                 # the unreachable class only; 401/403/404 and any other answer are final at once
RETRY_SLEEP_S = (2.0, 4.0)
_sleep = time.sleep
REPO_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}", re.ASCII)
SHA_RE = re.compile(r"[0-9a-f]{40}", re.ASCII)


def tag(name: str) -> str:
    """A refusal tag for launch.py's exit line (heartbeat.EXIT_REASONS); lora.py prints the message as it is."""
    return f" (refuse:{name})"


def gated_message(model: dict) -> str:
    name = model["id"].rsplit("/", 1)[-1]
    return (f"{name} is gated: the token's account must accept the {model['licence_name']} licence at "
            f"{model['url']}, and a fine-grained token also needs read access to public gated repos")


WRITE_WORDS = ("write", "manage", "admin", "delete")


def _writes(perms) -> bool:
    return any(w in str(p).lower() for p in perms or [] for w in WRITE_WORDS)


def scope_problem(who, write_repo: str) -> tuple[str | None, str]:
    """(refusal or None, label) from a whoami answer: the token may write `write_repo` and nothing else.
    Only names and permission words go into the message, never the token."""
    try:
        tok = who["auth"]["accessToken"]
        role = tok.get("role")
    except (KeyError, TypeError, AttributeError):
        return None, "token scope: not checked (heuristic): the hub reported no token scopes"
    if role == "write":
        return "token scope: refused: a classic write token can write every repo of its account", ""
    if role == "read":
        return None, "token scope: read-only token (heuristic: as reported by the hub)"
    fg = tok.get("fineGrained") if role == "fineGrained" else None
    if not isinstance(fg, dict):
        return None, f"token scope: not checked (heuristic): role {role!r} without scopes"
    if _writes(fg.get("global")):
        return "token scope: refused: the token has a global write permission", ""
    for s in fg.get("scoped") or []:
        ent = (s or {}).get("entity") or {}
        kind, name = ent.get("type"), ent.get("name")
        if not _writes((s or {}).get("permissions")):
            continue
        if kind in ("org", "user"):
            return f"token scope: refused: write on the whole {kind} {name}", ""
        if name != write_repo:
            return f"token scope: refused: write on {kind} {name}, not only {write_repo}", ""
    return None, f"token scope: write only on {write_repo} (heuristic: as reported by the hub)"


# huggingface_hub reads these: offline mode answers from the cache without asking, HF_ENDPOINT sends every request
# (the token with it) to another host. Neither may decide the access check. A real run cannot have them (run.sh's
# clean re-exec keeps none, env.sh sets none, the job config's schema has no place for them); a direct lora.py or
# precheck.py run is refused here before any request.
HUB_ENV_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_ENDPOINT")


def environment_problem(environ=None) -> str | None:
    import os

    environ = os.environ if environ is None else environ
    found = [v for v in HUB_ENV_VARS if v in environ]
    return ", ".join(found) if found else None


def check(model: dict, token: str | None, api=None, write_repo: str | None = None) -> tuple[int, str]:
    """(exit code, message) for the [model] table of a validated config; with write_repo, also the
    token-scope heuristic (scope_problem)."""
    if found := environment_problem():
        return REFUSED, (f"precheck: {found} set: the hub check is never skipped or sent elsewhere; unset it"
                         f"{tag('hub-env')}")
    if not token:
        return REFUSED, f"precheck: {model['token_env']} is not set; {gated_message(model)}{tag('token-missing')}"
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    try:
        info = _retrying(lambda: api.model_info(model["id"], revision=model["revision"], token=token,
                                                timeout=LIVE_TIMEOUT_S))
    except Exception as e:  # noqa: BLE001 - every failure is a refusal; the text is never shown
        code = hub.status_code(e)
        if code in (401, 403):
            gated = tag("gated-401" if code == 401 else "gated-403")
            return REFUSED, f"precheck: refused ({code}): {gated_message(model)}{gated}"
        if code == 404:
            return REFUSED, (f"precheck: refused (404): {model['id']} at revision {model['revision']} not found; "
                             f"check the pinned revision{tag('gated-404')}")
        if unreachable(code):
            return UNREACHABLE, unreachable_message("precheck", hub.reason(e), tag("hub-unreachable"))
        return REFUSED, f"precheck: model_info answered {code}; nothing downloaded{tag('config-unreadable')}"
    sha = getattr(info, "sha", None)
    if sha != model["revision"]:
        return REFUSED, (f"precheck: refused: the hub resolved revision {model['revision']} to {sha}"
                         f"{tag('revision-mismatch')}")
    # model_info answers 200 on a gated repo whose terms the account has not accepted: only the hub's answer for a
    # file proves access. A HEAD (get_hf_file_metadata) always asks the hub; hf_hub_download at a commit sha answers
    # from the HF cache first and proves nothing.
    # get_hf_file_metadata follows a same-host redirect itself: its location is then where it ended. Only the hub's
    # resolve-cache of this very file (resolve_cache_redirect) is admitted; a renamed repo or any other target refuses,
    # as in live_access.
    url = config_url(model["id"], model["revision"])
    try:
        meta = _retrying(lambda: api.get_hf_file_metadata(url=url, token=token, timeout=LIVE_TIMEOUT_S))
    except Exception as e:  # noqa: BLE001
        code = hub.status_code(e)
        if code in (401, 403):
            gated = tag("gated-401" if code == 401 else "gated-403")
            return REFUSED, f"precheck: refused ({code}) reading config.json: {gated_message(model)}{gated}"
        if code == 404:
            return REFUSED, (f"precheck: refused (404): config.json of {model['id']} at revision {model['revision']} "
                             f"not found; check the pinned revision{tag('gated-404')}")
        if unreachable(code):
            return UNREACHABLE, unreachable_message("precheck", hub.reason(e), tag("hub-unreachable"))
        return REFUSED, (f"precheck: config.json at {model['revision']} not readable ({hub.reason(e)}); nothing "
                         f"downloaded{tag('config-unreadable')}")
    location = getattr(meta, "location", url)
    if location != url and not resolve_cache_redirect(location, model["id"], model["revision"]):
        return REFUSED, redirect_message("precheck", model["id"], model["revision"], "redirected",
                                         tag("access-redirect"))
    commit = getattr(meta, "commit_hash", None)
    if commit != model["revision"]:
        return REFUSED, mismatch_message("precheck", commit, model["revision"], tag("revision-mismatch"))
    msg = f"precheck: {model['id']}@{model['revision']} readable with this token"
    if write_repo is None:
        return 0, msg
    try:
        who = api.whoami(token=token)
    except Exception as e:  # noqa: BLE001 - the scope check is a heuristic: unreachable is "not checked"
        return 0, f"{msg}\nprecheck: token scope: not checked (heuristic): whoami {hub.reason(e)}"
    why, label = scope_problem(who, write_repo)
    if why:
        return REFUSED, f"precheck: {why}{tag('token-scope')}"
    return 0, f"{msg}\nprecheck: {label}"


def config_url(rid: str, rev: str) -> str:
    """Always huggingface.co: HF_ENDPOINT never moves the check (check() refuses it besides)."""
    return f"{HUB}/{rid}/resolve/{rev}/config.json"


def resolve_cache_redirect(location, rid: str, rev: str) -> bool:
    """The one redirect admitted: since 2026-11-08 the hub answers resolve/<sha>/config.json of some repos (measured on
    the 12B job's model; the first job's still answers 200) with a 307 to its own
    /api/resolve-cache/models/<id>/<sha>/config.json?... cache, X-Repo-Commit the pin. Same host over https, exactly
    that path for this id and pin (case and encoding as given), any query; a fragment, credentials, a port, another
    host, id, revision or file is refused."""
    if not isinstance(location, str):
        return False
    try:
        u = urllib.parse.urlsplit(urllib.parse.urljoin(config_url(rid, rev), location))
    except ValueError:
        return False
    return (u.scheme == "https" and u.netloc == urllib.parse.urlsplit(HUB).netloc and not u.fragment
            and u.path == f"/api/resolve-cache/models/{rid}/{rev}/config.json")


def unreachable(code: int | None) -> bool:
    """The class retried and reported as UNREACHABLE: no HTTP answer at all, 429 or 5xx."""
    return code is None or code == 429 or code >= 500


def _retrying(call):
    """call(), retried ATTEMPTS times in all on the unreachable class only; the last failure is raised."""
    for i in range(ATTEMPTS):
        try:
            return call()
        except Exception as e:  # noqa: BLE001
            if i == ATTEMPTS - 1 or not unreachable(hub.status_code(e)):
                raise
            _sleep(RETRY_SLEEP_S[i])
    raise AssertionError("unreachable")


# Each takes its tag from the caller, so the tag sits next to the exit it explains (tests/test_exit_reasons.py).
def unreachable_message(who: str, label: str, t: str) -> str:
    return (f"{who}: hub not reachable ({label}) after {ATTEMPTS} attempts; nothing downloaded, nothing refused: "
            f"retry later{t}")


def redirect_message(who: str, rid: str, rev: str, how: str, t: str) -> str:
    return (f"{who}: refused ({how}): the hub does not serve config.json of {rid} at {rev} itself (a renamed or "
            f"moved repo, or not a plain file); pin the repo id the hub serves{t}")


def mismatch_message(who: str, commit, rev: str, t: str) -> str:
    shown = commit if isinstance(commit, str) and SHA_RE.fullmatch(commit) else "no commit sha"
    return f"{who}: refused: the hub served config.json of {shown}, not {rev}{t}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A 3xx comes back as an HTTPError: the Authorization header never follows a redirect, and live_access refuses
    the 3xx itself."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _head(opener, req, timeout) -> tuple[int | None, str | None, str, str | None]:
    """(status or None, X-Repo-Commit, label, Location): one attempt. An HTTP error status is returned; a failure
    without one is (None, None, its class name, None)."""
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.status, r.headers.get("X-Repo-Commit"), str(r.status), None
    except urllib.error.HTTPError as e:
        commit = e.headers.get("X-Repo-Commit") if e.headers is not None else None
        location = e.headers.get("Location") if e.headers is not None else None
        e.close()
        return e.code, commit, str(e.code), location
    except Exception as e:  # noqa: BLE001 - URLError (DNS, refused), TimeoutError, ssl and socket errors: the class
        return None, None, f"network error, {type(e).__name__}", None


def live_access(model: dict, token: str | None, opener=None, timeout: float = LIVE_TIMEOUT_S,
                who: str = "precheck") -> tuple[int, str]:
    """(exit code, message): HEAD resolve/<revision>/config.json on huggingface.co with the token, stdlib only, over
    the network every time (no HF cache is read or written, no HF_* variable is consulted).

    Accepted: 200 with X-Repo-Commit equal to the pin, or a 3xx to the hub's own resolve-cache of this file
    (resolve_cache_redirect) whose X-Repo-Commit is the pin, not followed: the hub resolved the pin for this token
    before redirecting. Any other 3xx (a renamed or moved repo, another host, id, revision or file, or that redirect
    without the pin's X-Repo-Commit) refuses (access-redirect, 5) and is never followed; on a 200, X-Repo-Commit
    missing or another sha refuses (revision-mismatch, 5);
    401/403 (gated) and 404 refuse at once (5). 429, 5xx and no answer (timeout, refused connection, DNS) are retried,
    ATTEMPTS in all, then UNREACHABLE (12, hub-unreachable). Any other status refuses (config-unreadable, 5). Messages
    carry the status or the exception class, never its text, a header value but a 40-hex sha, or the token."""
    if not token:
        return REFUSED, f"{who}: {model['token_env']} is not set; {gated_message(model)}{tag('token-missing')}"
    rid, rev = model.get("id"), model.get("revision")
    if not (isinstance(rid, str) and REPO_ID_RE.fullmatch(rid) and isinstance(rev, str) and SHA_RE.fullmatch(rev)):
        return 2, f"{who}: the job config's [model] id or revision is malformed{tag('config-invalid')}"
    opener = opener or urllib.request.build_opener(_NoRedirect)
    for i in range(ATTEMPTS):
        req = urllib.request.Request(config_url(rid, rev), method="HEAD",
                                     headers={"User-Agent": "bella-precheck", "Accept-Encoding": "identity",
                                              "Authorization": f"Bearer {token}"})
        code, commit, label, location = _head(opener, req, timeout)
        if not unreachable(code) or i == ATTEMPTS - 1:
            break
        _sleep(RETRY_SLEEP_S[i])
    req = None  # noqa: F841 - the Authorization header goes with it
    if unreachable(code):
        return UNREACHABLE, unreachable_message(who, label, tag("hub-unreachable"))
    if code in (401, 403):
        return REFUSED, (f"{who}: refused ({code}) reading config.json: {gated_message(model)}"
                         f"{tag('gated-401' if code == 401 else 'gated-403')}")
    if code == 404:
        return REFUSED, (f"{who}: refused (404): {rid} at revision {rev} not found; check the pinned revision"
                         f"{tag('gated-404')}")
    if 300 <= code < 400:
        if resolve_cache_redirect(location, rid, rev) and commit == rev:
            return 0, f"{who}: {rid}@{rev} readable with this token (live, uncached; hub resolve-cache {code})"
        return REFUSED, redirect_message(who, rid, rev, str(code), tag("access-redirect"))
    if code != 200:
        return REFUSED, (f"{who}: config.json at {rev} not readable ({code}); nothing downloaded"
                         f"{tag('config-unreadable')}")
    if commit != rev:
        return REFUSED, mismatch_message(who, commit, rev, tag("revision-mismatch"))
    return 0, f"{who}: {rid}@{rev} readable with this token (live, uncached)"


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import lora

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        cfg = lora.load_config(args.config)
    except lora.ConfigError as e:
        print(f"precheck: {e}{tag('config-invalid')}", file=sys.stderr)
        return 2
    try:
        token = hub.take_token(cfg["model"]["token_env"])
    except hub.MalformedToken as e:
        print(f"precheck: {e}{tag('token-malformed')}", file=sys.stderr)
        return REFUSED
    rc, msg = check(cfg["model"], token, write_repo=cfg["checkpoint"]["hub_repo"])
    print(msg, file=sys.stderr if rc else sys.stdout, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
