"""Checkpoint store off remote store (R4, C4): age files only, to a private Hugging Face repo.

remote store drops files over 100 MB and saves only at session start and stop, so encrypted checkpoints
go to a private HF model repo and a fresh session can resume from the newest one. Whether that
repo and its token exist is the maintainer's decision; until then nothing calls this with a real repo.

- Only files that end in .age and are well-formed age v1 (crypto.age_check: full header, payload
  length consistent with age's chunking) are uploaded; anything else is refused here, before any
  network call.
- The token is read from the environment variable named by CLARA_HF_TOKEN_ENV (default HF_TOKEN),
  set by the platform's injected secret. It is passed in memory to HfApi and never logged, printed,
  written or put on a command line.
- The repo must exist and be private; the upload is refused otherwise.
- Downloads land in the job's tmpfs scratch (hf_hub_download's local_dir and cache, with their
  cleartext metadata) and only the verified .age file is copied into CLARA_OUT.

A spec of the form file:///DIR selects a directory-backed store with the same interface, used by
the tests as the mock hub.

Config jobs (lora.py) hold the token differently: take_token() reads it once, removes it from
os.environ and overwrites it in this process's initial environment block (/proc/self/environ), and
the store gets it in memory. reason() turns a hub failure into a short label (401, 403, 404, network
error) that never carries the exception text, which may echo a URL, a header or the token. From the response it adds
only X-Error-Code, when that header is a bare word, and a JSON `error` string when the text is a short plain sentence
(no token, URL or address). retryable() says which failures are worth another attempt.

storage_full() names one refusal by its text: a 4xx whose message or body says the repo hit its storage limit
(testbed, Nov 2026, futuros/clara: a 400 on every checkpoint after step 10, retried for hours). It never clears on
retry, so it is not retryable and reason() labels it `<code> storage-full`; only that fixed label is logged, never the
matched text.

upload_within() bounds one attempt in time: the store's upload runs on its own thread and an attempt with no answer
after attempt_bound(size) seconds is a failed, retryable attempt (Stalled); the caller moves on and the abandoned
call is left to finish or fail on its own. UPLOAD_RETRY and FINAL_RETRY are the eval job's schedules (eval_job.py), here so that lora.py retries on the same policy.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shutil
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import redact  # noqa: E402
from crypto import age_check, hf_token_var  # noqa: E402

DEFAULT_REPO = "futuros/clara"
STEP_RE = re.compile(r"step-(\d{6,})\.age", re.ASCII)


class HubError(Exception):
    pass


class MalformedToken(HubError):
    pass


# Hugging Face tokens are short printable ASCII; anything else (a pasted newline, a blob that was
# not decoded) is refused before it reaches a request header.
TOKEN_RE = re.compile(r"[\x21-\x7e]{8,512}", re.ASCII)
TOKEN_NAMES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _scrub_initial_environ(name: str, value: str) -> bool:
    """Overwrite NAME=value in the environment block the kernel set up at exec, which
    /proc/<pid>/environ keeps showing after os.environ forgets it. Best effort: False if the block
    could not be found or written."""
    try:
        with open("/proc/self/stat", "rb") as fh:
            fields = fh.read().rsplit(b")", 1)[1].split()
        # proc(5): env_start and env_end are fields 50 and 51; fields[0] here is field 3.
        start, end = int(fields[47]), int(fields[48])
        with open("/proc/self/environ", "rb") as fh:
            block = fh.read()
    except (OSError, IndexError, ValueError):
        return False
    needle = f"{name}=".encode() + value.encode()
    pos, done = 0, False
    while (i := block.find(needle, pos)) >= 0:
        if (i == 0 or block[i - 1] == 0) and start + i + len(needle) <= end:
            ctypes.memset(start + i + len(name) + 1, ord("x"), len(value.encode()))
            done = True
        pos = i + 1
    return done


def take_token(name: str = "HF_TOKEN") -> str | None:
    """Read the token once, drop it and its aliases from os.environ and from the initial
    environment block, and return it. None if unset or empty; MalformedToken (exit 5 for callers)
    if it is not a plausible token. Messages name the variable, never the value."""
    raw = os.environ.get(name)
    names = {name, *TOKEN_NAMES}
    values = {n: os.environ.pop(n) for n in names if n in os.environ}
    for n, v in values.items():
        if v:
            _scrub_initial_environ(n, v)
    if not raw:
        return None
    if not TOKEN_RE.fullmatch(raw):
        raise MalformedToken(f"{name} is malformed (not 8-512 printable ASCII characters without spaces)")
    return raw


def status_code(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    return code if isinstance(code, int) else None


# Hugging Face names a refusal in X-Error-Code (GatedRepo, RepoNotFound, ...). A bare word of letters is all that is
# logged from a response: anything else in it may echo a URL, a header or the token.
ERROR_CODE_RE = re.compile(r"[A-Za-z]{1,40}", re.ASCII)
# Statuses an upload retries: a 400 from the hub has been transient (testbed, Nov 2026: one eval part refused, the
# record upload right after it accepted), as are timeouts, conflicts between concurrent commits and rate limits. 401,
# 403, 404 and other 4xx do not change on retry, nor does a 400 that says the repo is full (storage_full).
RETRY_STATUS = frozenset({400, 408, 409, 425, 429})
STORAGE_FULL = "storage-full"  # reason()'s label for storage_full


# Seconds between attempts: a background pass (six attempts, 560 s of waits) and the end of a run (three attempts),
# the values eval_job.py's UPLOAD_RETRY and FINAL_RETRY hold (tests/test_lora_upload.py keeps them equal).
UPLOAD_RETRY = (5.0, 15.0, 60.0, 180.0, 300.0)
FINAL_RETRY = (5.0, 15.0)
# One attempt's bound: a 482 MB checkpoint has uploaded from the testbed in under 60 s, 8 MB/s or more. The bound
# assumes half that rate plus a minute for the commit: 60 s + 482 MB at 4 MiB/s = 175 s, about three times the
# measured time; the run record (KBs) gets 60 s.
ATTEMPT_FLOOR_S = 60.0
ATTEMPT_RATE = 4 << 20  # bytes per second


class Stalled(Exception):
    """An upload attempt with no answer within its bound: retryable, like a network error."""

    def __init__(self, seconds: float) -> None:
        super().__init__(f"no answer in {seconds:.0f} s")
        self.seconds = seconds


def attempt_bound(nbytes: int) -> float:
    return ATTEMPT_FLOOR_S + nbytes / ATTEMPT_RATE


def upload_within(store, path: Path, path_in_repo: str, seconds: float) -> None:
    """store.upload(path, path_in_repo), or Stalled after `seconds`. The call runs on a daemon thread that is
    abandoned on a stall: Python cannot cancel it, and a late success only puts on the hub a file no record names."""
    box: list[BaseException] = []

    def run() -> None:
        try:
            store.upload(path, path_in_repo)
        except BaseException as e:  # noqa: BLE001 - handed to the caller
            box.append(e)

    t = threading.Thread(target=run, name="bella-upload-attempt", daemon=True)
    t.start()
    t.join(max(0.0, seconds))
    if t.is_alive():
        raise Stalled(seconds)
    if box:
        raise box[0]


def error_code(exc: BaseException) -> str | None:
    """The response's X-Error-Code when it is a bare word, else None."""
    try:
        headers = getattr(getattr(exc, "response", None), "headers", None)
        if headers is None:
            return None
        value = headers.get("X-Error-Code")
        if value is None and isinstance(headers, dict):
            value = next((v for k, v in headers.items() if isinstance(k, str) and k.lower() == "x-error-code"), None)
    except Exception:  # noqa: BLE001 - a header we cannot read is a header we do not log
        return None
    return value if isinstance(value, str) and ERROR_CODE_RE.fullmatch(value) else None


def _texts(exc: BaseException) -> list[str]:
    """The exception's message, the response text and its JSON `error`, whichever read as strings. Only matched
    against fixed words (storage_full), never logged."""
    out: list[str] = []
    try:
        out.append(str(exc))
    except Exception:  # noqa: BLE001 - a message we cannot render is a message we do not match
        pass
    resp = getattr(exc, "response", None)
    try:
        text = getattr(resp, "text", None)
        if isinstance(text, str):
            out.append(text)
    except Exception:  # noqa: BLE001 - a property that raises is a body we do not read
        pass
    parse = getattr(resp, "json", None)
    if callable(parse):
        try:
            data = parse()
            err = data.get("error") if isinstance(data, dict) else None
            if isinstance(err, str):
                out.append(err)
        except Exception:  # noqa: BLE001
            pass
    return out


def storage_full(exc: BaseException) -> bool:
    """True for a 4xx that says the repo hit its storage limit (HF: "Private repository storage limit reached"; seen
    as 400, may come as 403 or 413). Deleting files is the only thing that clears it."""
    code = status_code(exc)
    if code is None or not 400 <= code <= 499:
        return False
    return any("storage" in t and "limit" in t for t in (t.lower() for t in _texts(exc)))


def retryable(exc: BaseException) -> bool:
    """True for a failure another attempt may clear: a status in RETRY_STATUS, a 5xx, or no response at all (network
    error). A refusal by this module (HubError) and a full repo (storage_full) are never retried."""
    if isinstance(exc, HubError) or storage_full(exc):
        return False
    code = status_code(exc)
    return code is None or code in RETRY_STATUS or 500 <= code <= 599


# HF's JSON `error` is logged only as a short plain sentence. A URL, a token or a blob stays off the line: the status
# and X-Error-Code already name the refusal. Checked after whitespace is collapsed and the text is cut to 160.
_HUB_MSG_RE = re.compile(r"[A-Za-z0-9 .,:;()'/_-]+", re.ASCII)


def _response_error(exc: BaseException) -> str | None:
    """The response body's JSON `error` string when it is safe to log, else None.

    Does not read the request, nor any header (X-Error-Code is read only in error_code)."""
    resp = getattr(exc, "response", None)
    parse = getattr(resp, "json", None)
    if not callable(parse):
        return None
    try:
        data = parse()
    except Exception:  # noqa: BLE001 - a body we cannot read is a body we do not log
        return None
    if not isinstance(data, dict):
        return None
    err = data.get("error")
    if not isinstance(err, str):
        return None
    msg = " ".join(err.split())[:160]
    if not _HUB_MSG_RE.fullmatch(msg):
        return None
    if any(p.search(msg) for p in redact.PATTERNS):
        return None
    if "hf_" in msg or "http" in msg or "@" in msg:
        return None
    if any(v in msg for v in redact.secret_values()):
        return None
    return msg


def reason(exc: BaseException) -> str:
    """A short, secret-free label for a hub failure: the HTTP status, X-Error-Code when it is a bare word, and HF's
    JSON error when it is a plain sentence, `<code> storage-full` for a full repo; otherwise the exception class."""
    code = status_code(exc)
    if code is not None and storage_full(exc):
        return f"{code} {STORAGE_FULL}"
    if code is not None:
        err = error_code(exc)
        label = f"{code} {err}" if err else str(code)
        msg = _response_error(exc)
        return f"{label} - {msg}" if msg else label
    if isinstance(exc, HubError):
        return "refused by hub.py"
    if isinstance(exc, Stalled):
        return f"stalled, {exc}"
    return f"network error, {type(exc).__name__}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def token_env_name() -> str:
    return hf_token_var()


def read_token() -> str:
    name = token_env_name()
    tok = os.environ.get(name)
    if not tok:
        raise HubError(f"no Hugging Face token: {name} is not set")
    return tok


def require_age(path: Path) -> None:
    path = Path(path)
    if path.suffix != ".age" or path.is_symlink() or not path.is_file():
        raise HubError(f"refusing to upload {path.name}: only regular .age files leave the node")
    stanzas, malformed = age_check(path)
    if stanzas is None:
        raise HubError(f"refusing to upload {path.name}: {malformed or 'no age header'}")


def place(src: Path, dest: Path) -> Path:
    """Copy a downloaded file into CLARA_OUT only if it is an age file; nothing else lands there."""
    require_age(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp-{os.getpid()}")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest)
    return dest


def newest(names: list[str], prefix: str) -> str | None:
    steps = []
    for n in names:
        if n.startswith(prefix) and (m := STEP_RE.fullmatch(n[len(prefix):])):
            steps.append((int(m.group(1)), n))
    return max(steps)[1] if steps else None


class HfStore:
    def __init__(self, repo_id: str, api=None, token: str | None = None) -> None:
        if not repo_id or "/" not in repo_id:
            raise HubError(f"bad repo id {repo_id!r}")
        self.repo_id = repo_id
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token or read_token())
        self.api = api
        self._checked = False

    def _check_private(self) -> None:
        if self._checked:
            return
        info = self.api.repo_info(self.repo_id, repo_type="model")
        if not getattr(info, "private", False):
            raise HubError(f"{self.repo_id} is not private; refusing to use it")
        self._checked = True

    def upload(self, path: Path, path_in_repo: str) -> None:
        require_age(path)
        if not path_in_repo.endswith(".age"):
            raise HubError(f"refusing to upload as {path_in_repo}: names in the repo end in .age")
        self._check_private()
        self.api.upload_file(path_or_fileobj=str(path), path_in_repo=path_in_repo, repo_id=self.repo_id,
                             repo_type="model", commit_message=f"bella: {Path(path_in_repo).name}")

    def list(self) -> list[str]:
        self._check_private()
        return list(self.api.list_repo_files(self.repo_id, repo_type="model"))

    def download(self, name: str, dest: Path, scratch: Path) -> Path:
        self._check_private()
        work = scratch / "hub-download"
        work.mkdir(mode=0o700, exist_ok=True)
        try:
            got = Path(self.api.hf_hub_download(self.repo_id, name, repo_type="model", local_dir=str(work / "files"),
                                                cache_dir=str(work / "cache")))
            return place(got, dest)
        finally:
            shutil.rmtree(work, ignore_errors=True)


class DirStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def upload(self, path: Path, path_in_repo: str) -> None:
        require_age(path)
        if not path_in_repo.endswith(".age"):
            raise HubError(f"refusing to upload as {path_in_repo}: names in the repo end in .age")
        dst = self.root / path_in_repo
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst)

    def list(self) -> list[str]:
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())

    def download(self, name: str, dest: Path, scratch: Path) -> Path:
        return place(self.root / name, dest)


def open_store(spec: str | None, api=None, token: str | None = None):
    if spec in (None, "", "none"):
        return None
    if spec.startswith("file://"):
        return DirStore(Path(spec[len("file://"):]))
    if spec == "hf":
        spec = DEFAULT_REPO
    return HfStore(spec, api=api, token=token)
