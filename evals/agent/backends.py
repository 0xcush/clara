"""Model backends behind one interface.

A text backend (`scripted`, `hf`, `sub`) turns the format's prompt into raw text, which the format parses. A chat
backend (`openai`) takes the neutral messages and the JSON tool schemas and returns a parsed Reply. Every backend
states what it is (`record`) and may refuse an item (`admit`) before any request is made. `sub` talks to
`claude`, `cursor-agent` or `orch llm`; those replies are evaluation outputs only and are never training data.
"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

from clara_evals.canonical import dumps
from clara_train.render import ANSWER_TAGS, model_view, tool_call_line

from . import fetch
from .fetch import is_local
from .formats import Reply

SHA_RE = re.compile(r"[0-9a-f]{40}")


class PrivacyError(Exception):
    """A private item would leave the machine."""


def dir_sha256(path) -> str:
    """sha256 over `relative path NUL file sha256 LF` for every file under `path`, sorted by path."""
    root = Path(path)
    lines = []
    for p in sorted(q for q in root.rglob("*") if q.is_file()):
        lines.append(f"{p.relative_to(root).as_posix()}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n")
    if not lines:
        raise ValueError(f"{root}: no files")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


class Backend:
    kind = "text"
    name = "base"

    def admit(self, item: dict) -> None:
        return None

    def record(self) -> dict:
        raise NotImplementedError


class Scripted(Backend):
    """Replays given turns. `script` maps item id to a list of raw turns, or is `f(item, turn_index) -> str`.

    A turn past the end of a list is empty text. Prompts are kept in `prompts` so tests can compare them with the
    training renderings."""

    name = "scripted"

    def __init__(self, script, label: str = "scripted"):
        self.script = script
        self.label = label
        self.prompts: dict[str, list] = {}

    def generate(self, item: dict, prompt, turn: int) -> str:
        self.prompts.setdefault(item["id"], []).append(prompt)
        if callable(self.script):
            return self.script(item, turn)
        turns = self.script.get(item["id"], [])
        return turns[turn] if turn < len(turns) else ""

    def record(self) -> dict:
        return {"backend": self.name, "model_id": self.label, "model_revision": None, "adapter_sha256": None,
                "decoding": {}}


class HF(Backend):
    """Local transformers, greedy, bf16 on CUDA. Weights load on first use, so construction needs no torch."""

    name = "hf"

    def __init__(self, model_id: str, revision: str, adapter: Path | None = None, max_new_tokens: int = 1024,
                 device: str | None = None, stop_tokens: tuple[str, ...] | None = None):
        if not SHA_RE.fullmatch(revision or ""):
            raise ValueError(f"revision must be a 40-hex commit, not {revision!r}")
        self.model_id = model_id
        self.revision = revision
        self.adapter = None if adapter is None else Path(adapter)
        self.adapter_sha256 = None if adapter is None else dir_sha256(adapter)
        self.max_new_tokens = max_new_tokens
        self.device = device
        # Qwen's generation_config eos is <|endoftext|>; the template stops on a different token.
        self.stop_tokens = tuple(stop_tokens or ())
        self._stop_ids: list[int] | None = None
        self._model = self._tok = None

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cuda = torch.cuda.is_available()
        self.device = self.device or ("cuda" if cuda else "cpu")
        self._tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        model = AutoModelForCausalLM.from_pretrained(self.model_id, revision=self.revision,
                                                     dtype=torch.bfloat16 if cuda else torch.float32)
        if self.adapter is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(self.adapter))
        self._model = model.to(self.device).eval()

    def _ids(self, prompt):
        if isinstance(prompt, str):
            # gemma4-it and qwen35-it: the pinned template already wrote its special tokens, as in training.
            return self._tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        # json-tools/1 on a model with its own template: tool results go in as user turns (self-describing lines).
        msgs = [dict(m, role="user") if m["role"] == "tool" else m for m in prompt]
        return self._tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")

    def _eos_with_stops(self) -> list[int]:
        """generation_config eos ids plus each stop token. A stop the tokenizer maps to unk is refused."""
        unk = getattr(self._tok, "unk_token_id", None)
        stop_ids = []
        for token in self.stop_tokens:
            i = self._tok.convert_tokens_to_ids(token)
            if not isinstance(i, int) or isinstance(i, bool) or (unk is not None and i == unk):
                raise ValueError(f"stop token {token!r} maps to unk ({i})")
            stop_ids.append(i)
        self._stop_ids = stop_ids
        raw = getattr(getattr(self._model, "generation_config", None), "eos_token_id", None)
        if raw is None:
            eos: list[int] = []
        elif isinstance(raw, int) and not isinstance(raw, bool):
            eos = [raw]
        else:
            eos = [int(x) for x in raw]
        for i in stop_ids:
            if i not in eos:
                eos.append(i)
        return eos

    def generate(self, item: dict, prompt, turn: int) -> str:
        import torch
        if self._model is None:
            self._load()
        ids = self._ids(prompt).to(self.device)
        with torch.no_grad():
            if self.stop_tokens:
                out = self._model.generate(ids, do_sample=False, max_new_tokens=self.max_new_tokens,
                                           eos_token_id=self._eos_with_stops())
            else:
                out = self._model.generate(ids, do_sample=False, max_new_tokens=self.max_new_tokens)
        return self._tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)

    def record(self) -> dict:
        decoding = {"do_sample": False, "max_new_tokens": self.max_new_tokens, "dtype": "bfloat16 on cuda"}
        if self._stop_ids is not None:
            decoding["stop_ids"] = list(self._stop_ids)
        return {"backend": self.name, "model_id": self.model_id, "model_revision": self.revision,
                "adapter_sha256": self.adapter_sha256, "decoding": decoding}


class OpenAI(Backend):
    """An OpenAI-compatible chat endpoint with native tools. Base URL and key come from the environment by default;
    the key is read at request time and never recorded."""

    kind = "chat"
    name = "openai"

    def __init__(self, model_id: str, base_url: str | None = None, key_env: str = "OPENAI_API_KEY",
                 max_tokens: int = 1024, seed: int = 0, timeout: float = 120.0):
        self.model_id = model_id
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
        if not self.base_url:
            raise ValueError("no base URL: pass --base-url or set OPENAI_BASE_URL")
        self.key_env = key_env
        self.max_tokens = max_tokens
        self.seed = seed
        self.timeout = timeout

    def admit(self, item: dict) -> None:
        if item.get("private") and not is_local(self.base_url):
            raise PrivacyError(f"{item['id']}: private item refused for non-local endpoint {self.base_url}")

    @staticmethod
    def tools(tool_schemas: list[dict]) -> list[dict]:
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["parameters"]}} for t in tool_schemas]

    @staticmethod
    def messages(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": dumps(c["arguments"])}} for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"],
                            "content": dumps(model_view(json.loads(m["content"])))})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def request(self, body: dict) -> dict:
        key = os.environ.get(self.key_env, "")
        return fetch.post_json(f"{self.base_url}/chat/completions", body,
                         {"Authorization": f"Bearer {key}"} if key else {}, self.timeout)

    def body(self, messages: list[dict], tool_schemas: list[dict] | None) -> dict:
        body = {"model": self.model_id, "messages": self.messages(messages), "temperature": 0, "seed": self.seed,
                "max_tokens": self.max_tokens}
        if tool_schemas:
            body["tools"] = self.tools(tool_schemas)
        return body

    def chat(self, item: dict, messages: list[dict], tool_schemas: list[dict] | None) -> Reply:
        self.admit(item)
        resp = self.request(self.body(messages, tool_schemas))
        return self.parse(resp)

    @staticmethod
    def parse(resp: dict) -> Reply:
        msg = resp["choices"][0]["message"]
        calls, errors, lines = [], [], []
        for c in msg.get("tool_calls") or []:
            f = c.get("function") or {}
            try:
                args = json.loads(f.get("arguments") or "{}")
                if not isinstance(args, dict) or not isinstance(f.get("name"), str):
                    raise ValueError("not a name and an argument object")
            except ValueError as e:
                errors.append(f"tool call {c.get('id')}: {e}")
                lines.append("#" + json.dumps(f, ensure_ascii=False))
                continue
            calls.append((f["name"], args))
            lines.append(tool_call_line(f["name"], args))
        text = (msg.get("content") or "").strip("\n")
        answer = None
        if text:
            if text.startswith(ANSWER_TAGS):
                answer = text
                lines.append(text)
            else:
                errors.append("content without an answer tag")
                lines.extend("#" + ln for ln in text.split("\n") if ln.strip())
        return Reply(resp, calls, answer, errors, "\n".join(lines))

    def record(self) -> dict:
        return {"backend": self.name, "model_id": self.model_id, "model_revision": None, "adapter_sha256": None,
                "base_url": self.base_url,
                "decoding": {"temperature": 0, "seed": self.seed, "max_tokens": self.max_tokens}}


# What a child process may see. A key in the parent environment is not a credential we may forward.
ENV_ALLOW = ("PATH", "HOME", "CLAUDE_CONFIG_DIR")
_ROLE = {"user": "USER", "assistant": "ASSISTANT", "tool": "TOOL RESULT"}
# A native tool API states the call syntax and the wait for results; a text CLI only sees the system turn, which
# lists signatures. Appended to json-tools/1 system turns. Protocol only: nothing about tasks, data or answers.
PROTOCOL_NOTE = (
    "Tool protocol:\n"
    "To call tools, reply with only tool call lines, one per call, each exactly "
    '{"tool_call":{"name":"<tool>","arguments":{...}}}\n'
    "Then stop. The results come back in the next message as TOOL RESULT.\n"
    "Never write a tool result yourself.\n"
    "Put the status tag alone on the first line of the final answer, then the text on the next line.\n"
    "When you are done, give the final answer as described above."
)
PROTOCOL_NOTE_SHA256 = hashlib.sha256(PROTOCOL_NOTE.encode()).hexdigest()


class _NoReply(Exception):
    """stdout was not a JSON object with a usable result string."""


def transcript(prompt) -> tuple[str, str]:
    """`(system, body)` for a text backend. A string prompt is already rendered (gemma4-it, qwen35-it) and has no
    system turn.

    Message prompts: the system turn is separated so a CLI can take it as a system prompt. Every other turn is a
    plain block with a role header, in order, and the body ends with `ASSISTANT:` so the model continues."""
    if isinstance(prompt, str):
        return "", prompt
    systems, blocks = [], []
    for m in prompt:
        content = m.get("content") or ""
        if m["role"] == "system":
            systems.append(content)
            continue
        blocks.append(f"{_ROLE.get(m['role'], str(m['role']).upper())}:\n{content}")
    blocks.append("ASSISTANT:")
    return "\n\n".join(systems), "\n\n".join(blocks)


def _result_text(stdout: str) -> str:
    try:
        obj = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise _NoReply(str(e)) from e
    # is_error is the CLI's own failure flag (both print JSON this way). The result string is otherwise untouched.
    if not isinstance(obj, dict) or not isinstance(obj.get("result"), str) or obj.get("is_error") is True:
        raise _NoReply("no result string")
    return obj["result"]


class Subscription(Backend):
    """A text CLI (`claude`, `cursor-agent`, or `orch llm`) as a text backend. No API key is read or forwarded.

    One rendered conversation is sent and the CLI's final text is returned for `fmt.parse`. Outputs are for
    evaluation only and are never training data (the project rule that subscription-model output is never training data). Any private item is refused before a
    process starts: these CLIs are not a local endpoint.

    `claude` takes the system turn as `--system-prompt` and the transcript on stdin. `cursor-agent` has no system
    flag, so the system turn is a `SYSTEM:` block in front of the same transcript, also on stdin (it reads stdin
    when the positional prompt is omitted and stdin is not a terminal). `orch llm` (`cli="orchllm"`) takes the
    system turn as `-s` and the transcript on stdin: the argv is `orch llm -m MODEL -s SYSTEM --max-tokens N -`,
    and `-` is the stdin prompt. stdout is the reply. `orch llm` adds one newline in `print`; that newline is
    not model text and is removed. `--raw` is not set, because a non-zero exit is already the error.

    All three run in a fresh empty directory, so none opens this repo; that is why cursor's `--trust` is safe
    (with `--mode ask`). The child environment is `PATH`, `HOME` and, for claude, `CLAUDE_CONFIG_DIR` only.
    `orch llm` gets `PATH` and `HOME` and nothing else: it finds its own config from `HOME`.

    With `protocol_note` (the default) a message-list prompt (json-tools/1) gets `PROTOCOL_NOTE` after its system
    turn. A string prompt is a rendered template and is sent unchanged.

    `retries` is how many further attempts follow the first. A non-zero exit, a timeout or, for claude and
    cursor, unparsable JSON (no string `result`, or `is_error`) is one failed attempt. `orch llm` replies in
    plain text, so an exit 0 is the reply even when the text is not JSON. When none succeed the reply is empty,
    which the format scores as no action, and `record()["failures"]` counts that call once."""

    kind = "text"
    name = "sub"

    def __init__(self, cli: str, model: str, timeout: float = 300, retries: int = 2,
                 config_dir: str | None = None, protocol_note: bool = True, max_tokens: int = 1024):
        if cli not in ("claude", "cursor", "orchllm"):
            raise ValueError(f"cli must be 'claude', 'cursor' or 'orchllm', not {cli!r}")
        if not model:
            raise ValueError("model is required")
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, not {timeout}")
        if retries < 0:
            raise ValueError(f"retries must be >= 0, not {retries}")
        if config_dir and cli != "claude":
            raise ValueError("config_dir is only for the claude CLI")
        if cli == "orchllm" and max_tokens <= 0:
            raise ValueError(f"max_tokens must be > 0, not {max_tokens}")
        self.cli = cli
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.config_dir = config_dir
        self.protocol_note = protocol_note
        self.max_tokens = max_tokens
        self.failures = 0
        self._version: str | None = None
        self._lock = threading.Lock()

    @property
    def executable(self) -> str:
        return {"claude": "claude", "cursor": "cursor-agent", "orchllm": "orch"}[self.cli]

    def admit(self, item: dict) -> None:
        if item.get("private"):
            raise PrivacyError(f"{item['id']}: private item refused by the subscription CLI")

    def _env(self) -> dict[str, str]:
        env = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
        if self.cli == "claude" and self.config_dir:
            env["CLAUDE_CONFIG_DIR"] = str(self.config_dir)
        return env

    def _spawn(self, argv: list[str], prompt: str | None) -> subprocess.CompletedProcess:
        kw = {"capture_output": True, "text": True, "encoding": "utf-8", "timeout": self.timeout,
              "env": self._env(), "check": False}
        if prompt is None:
            kw["stdin"] = subprocess.DEVNULL
        else:
            kw["input"] = prompt
        # A cwd inside this repo would let the CLI read it. The directory is removed with the process.
        with tempfile.TemporaryDirectory(prefix="clara-sub-") as cwd:
            return subprocess.run(argv, cwd=cwd, **kw)

    def _version_text(self) -> str:
        if self.cli == "orchllm":
            # `orch llm` has no version flag. Probing `orch --version` is an unknown command, and a model call
            # must not be the probe.
            return ""
        if self._version is not None:
            return self._version
        try:
            proc = self._spawn([self.executable, "--version"], None)
            text = (proc.stdout or "").rstrip("\r\n")
        except (OSError, subprocess.TimeoutExpired, UnicodeError):
            text = ""
        with self._lock:
            if self._version is None:
                self._version = text
            return self._version

    def _argv(self, system: str) -> list[str]:
        if self.cli == "claude":
            return ["claude", "-p", "--model", self.model, "--system-prompt", system, "--tools", "",
                    "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
                    "--output-format", "json"]
        if self.cli == "orchllm":
            # `-` is stdin. Plain text: a non-zero exit is the error, so `--raw` is not needed.
            return ["orch", "llm", "-m", self.model, "-s", system, "--max-tokens", str(self.max_tokens), "-"]
        return ["cursor-agent", "-p", "--model", self.model, "--output-format", "json", "--mode", "ask", "--trust"]

    def _prompt(self, system: str, body: str) -> str:
        if self.cli == "cursor" and system:
            return f"SYSTEM:\n{system}\n\n{body}"
        return body

    def generate(self, item: dict, prompt, turn: int) -> str:
        self.admit(item)
        system, body = transcript(prompt)
        if self.protocol_note and not isinstance(prompt, str):
            system = f"{system}\n\n{PROTOCOL_NOTE}" if system else PROTOCOL_NOTE
        argv = self._argv(system)
        text = self._prompt(system, body)
        for _ in range(self.retries + 1):
            try:
                proc = self._spawn(argv, text)
            except (OSError, subprocess.TimeoutExpired, UnicodeError):
                continue
            if proc.returncode != 0:
                continue
            if self.cli == "orchllm":
                # Exit 0 is the reply, JSON-looking or not. `print` adds one newline that is not model text.
                return (proc.stdout or "").removesuffix("\n")
            try:
                return _result_text(proc.stdout or "")
            except _NoReply:
                continue
        with self._lock:
            self.failures += 1
        return ""

    def record(self) -> dict:
        with self._lock:
            failures = self.failures
        rec = {"backend": self.name, "cli": self.cli, "model": self.model, "version": self._version_text(),
               "timeout": self.timeout, "retries": self.retries, "failures": failures,
               "protocol_note": self.protocol_note,
               "protocol_note_sha256": PROTOCOL_NOTE_SHA256 if self.protocol_note else None}
        if self.cli == "orchllm":
            rec["max_tokens"] = self.max_tokens
        return rec
