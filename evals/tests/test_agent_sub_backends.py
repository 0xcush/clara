"""Subscription CLIs: argv, the child environment, privacy, retries, parallel order. No real CLI is started."""

import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import pytest
from clara_train.render import TOOLS_HEAD, tool_call_line

from agent import run as run_mod
from agent.backends import ENV_ALLOW, PROTOCOL_NOTE, PrivacyError, Subscription
from agent.formats import JsonTools
from agent.run import run_condition

REPO = Path(__file__).resolve().parents[2]
CALL = '{"tool_call":{"name":"get_indicator","arguments":{"country":"BRA"}}}'
RESULT = '{"tool_result":{"name":"get_indicator","result":{"value":"1"}}}'
SYSTEM = "Be a careful reader."
NOTED = f"{SYSTEM}\n\n{PROTOCOL_NOTE}"
QUESTION = "Population of Brazil in 2019?"
TRANSCRIPT = (
    "USER:\n"
    "Population of Brazil in 2019?\n"
    "\n"
    "ASSISTANT:\n"
    f"{CALL}\n"
    "\n"
    "TOOL RESULT:\n"
    f"{RESULT}\n"
    "\n"
    "ASSISTANT:"
)
MESSAGES = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": QUESTION},
    {"role": "assistant", "content": CALL},
    {"role": "tool", "content": RESULT},
]
ITEM = {"id": "item-1", "private": False}


def _ok(argv, text='{"result": "[answer]\\nOK"}'):
    return subprocess.CompletedProcess(argv, 0, stdout=text, stderr="")


def _install(monkeypatch, fake):
    """Replace the CLI spawn. `code_commit` also calls `subprocess.run`; leave every other argv alone."""
    real = subprocess.run

    def wrapped(argv, *args, **kw):
        cmd = argv[0] if isinstance(argv, (list, tuple)) and argv else ""
        if cmd not in ("claude", "cursor-agent", "orch"):
            return real(argv, *args, **kw)
        return fake(argv, *args, **kw)

    monkeypatch.setattr(subprocess, "run", wrapped)


def _version(argv):
    name = "claude 2.1.325" if argv[0] == "claude" else "cursor-agent 2026.11.13"
    return _ok(argv, name + "\n")


def test_claude_and_cursor_argv_and_stdin(monkeypatch):
    seen = []

    def fake(argv, input=None, cwd=None, **kw):
        if "--version" in argv:
            return _version(argv)
        empty = None
        if cwd is not None:
            path = Path(cwd).resolve()
            # The directory is removed when the call returns, so record it now.
            empty = path.is_dir() and not any(path.iterdir()) and REPO not in path.parents and path != REPO
        seen.append({"argv": argv, "input": input, "cwd": cwd, "empty": empty})
        return _ok(argv, json.dumps({"result": "  [answer]\nOK\n"}))

    _install(monkeypatch, fake)
    claude = Subscription("claude", "claude-sonnet", timeout=12, retries=0, config_dir="/tmp/claude-cfg")
    cursor = Subscription("cursor", "grok-4.7-high", timeout=12, retries=0)
    assert claude.generate(ITEM, MESSAGES, 0) == "  [answer]\nOK\n"
    assert cursor.generate(ITEM, MESSAGES, 0) == "  [answer]\nOK\n"
    c, u = seen
    assert c["argv"] == ["claude", "-p", "--model", "claude-sonnet", "--system-prompt", NOTED, "--tools", "",
                         "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
                         "--output-format", "json"]
    assert c["input"] == TRANSCRIPT and SYSTEM not in c["input"] and PROTOCOL_NOTE not in c["input"]
    assert u["argv"] == ["cursor-agent", "-p", "--model", "grok-4.7-high", "--output-format", "json", "--mode", "ask",
                         "--trust"]
    # --trust is safe only because the cwd is a fresh empty directory and the mode is ask.
    assert u["argv"][u["argv"].index("--mode") + 1] == "ask" and "--trust" in u["argv"]
    assert u["input"] == f"SYSTEM:\n{NOTED}\n\n{TRANSCRIPT}"
    assert TRANSCRIPT not in u["argv"] and SYSTEM not in u["argv"] and u["empty"] is True


def _sent(monkeypatch, backend, prompt):
    seen = {}

    def fake(argv, input=None, **kw):
        if "--version" in argv:
            return _version(argv)
        seen["argv"], seen["input"] = argv, input
        return _ok(argv)

    _install(monkeypatch, fake)
    backend.generate(ITEM, prompt, 0)
    if backend.cli == "claude":
        return seen["argv"][seen["argv"].index("--system-prompt") + 1], seen["input"]
    return "", seen["input"]


def test_protocol_note_once_in_the_system_turn(monkeypatch):
    system, body = _sent(monkeypatch, Subscription("claude", "m", retries=0), MESSAGES)
    assert system.count(PROTOCOL_NOTE) == 1 and system == NOTED and PROTOCOL_NOTE not in body
    _, text = _sent(monkeypatch, Subscription("cursor", "m", retries=0), MESSAGES)
    head, rest = text.split("\n\nUSER:\n", 1)
    assert head == f"SYSTEM:\n{NOTED}" and text.count(PROTOCOL_NOTE) == 1 and PROTOCOL_NOTE not in rest
    # Several turns in, the note is still sent once.
    system, body = _sent(monkeypatch, Subscription("claude", "m", retries=0), MESSAGES + [
        {"role": "assistant", "content": CALL}, {"role": "tool", "content": RESULT}])
    assert system.count(PROTOCOL_NOTE) == 1 and PROTOCOL_NOTE not in body


def test_protocol_note_is_short_and_states_the_protocol():
    lines = PROTOCOL_NOTE.split("\n")
    assert len(lines) <= 6
    # A call written in the note's key order parses like the canonical tool_call_line.
    reply = JsonTools([]).parse('{"tool_call":{"name":"t","arguments":{"a":1}}}\n' + tool_call_line("t", {"a": 1}))
    assert reply.calls == [("t", {"a": 1}), ("t", {"a": 1})] and reply.answer is None
    assert '{"tool_call":{"name":"<tool>","arguments":{...}}}' in PROTOCOL_NOTE
    assert "TOOL RESULT" in PROTOCOL_NOTE and "Never write a tool result" in PROTOCOL_NOTE
    # reward.answer_tag needs the tag alone on the first line; models wrote "[answer] <text>" without this line.
    assert lines[-2] == "Put the status tag alone on the first line of the final answer, then the text on the next line."


def test_protocol_note_off_and_for_string_prompts(monkeypatch):
    for cli in ("claude", "cursor"):
        system, text = _sent(monkeypatch, Subscription(cli, "m", retries=0, protocol_note=False), MESSAGES)
        assert PROTOCOL_NOTE not in system and PROTOCOL_NOTE not in text
        system, text = _sent(monkeypatch, Subscription(cli, "m", retries=0), "<|turn|>model\n")
        assert system == "" and text == "<|turn|>model\n"


def test_record_carries_the_protocol_note(monkeypatch):
    _install(monkeypatch, lambda argv, **kw: _version(argv))
    on = Subscription("claude", "m").record()
    assert on["protocol_note"] is True
    assert on["protocol_note_sha256"] == hashlib.sha256(PROTOCOL_NOTE.encode()).hexdigest()
    off = Subscription("claude", "m", protocol_note=False).record()
    assert off["protocol_note"] is False and off["protocol_note_sha256"] is None


def test_no_protocol_note_flag(monkeypatch, capsys):
    made = {}

    class Stop(Exception):
        pass

    def fake_sub(*a, **kw):
        made.update(kw)
        raise Stop

    monkeypatch.setattr(run_mod, "Subscription", fake_sub)
    monkeypatch.setattr(run_mod, "make_format", lambda *a, **k: None)
    monkeypatch.setattr(run_mod.it_mod, "load", lambda *a, **k: (None, []))
    monkeypatch.setattr(run_mod.Env, "bench", staticmethod(lambda *a, **k: type("E", (), {"system": None})()))
    base = ["--items", "x", "--bench-manifest", "m", "--backend", "sub", "--cli", "claude", "--model", "m",
            "--condition", "c"]
    for extra, want in (([], True), (["--no-protocol-note"], False)):
        made.clear()
        with pytest.raises(Stop):
            run_mod.main(base + extra)
        assert made["protocol_note"] is want
    with pytest.raises(SystemExit) as exc:
        run_mod.main(["--items", "x", "--backend", "scripted", "--no-protocol-note", "--condition", "c"])
    assert exc.value.code == 2 and "protocol-note" in capsys.readouterr().err


def test_both_clis_run_in_a_temp_dir_outside_the_repo(monkeypatch):
    temp = Path(tempfile.gettempdir()).resolve()
    seen = []

    def fake(argv, input=None, cwd=None, **kw):
        if "--version" in argv:
            return _version(argv)
        path = Path(cwd).resolve()
        seen.append(path)
        assert path.is_dir() and not any(path.iterdir())
        assert path != REPO and REPO not in path.parents
        assert path == temp or temp in path.parents
        return _ok(argv, json.dumps({"result": "[answer]\nOK"}))

    _install(monkeypatch, fake)
    for cli in ("claude", "cursor"):
        assert Subscription(cli, "m", retries=0).generate(ITEM, MESSAGES, 0) == "[answer]\nOK"
    assert len(seen) == 2 and seen[0] != seen[1]


def test_child_env_is_the_allowlist(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("XAI_API_KEY", "sk-test-xai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-anthropic")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/tmp/parent-config-must-not-pass")
    envs = []

    def fake(argv, input=None, **kw):
        if "--version" not in argv:
            envs.append(kw["env"])
        return _ok(argv, json.dumps({"result": "[answer]\nOK"}))

    _install(monkeypatch, fake)
    cfg = "/tmp/explicit-claude-config"
    Subscription("claude", "m", retries=0, config_dir=cfg).generate(ITEM, MESSAGES, 0)
    Subscription("cursor", "m", retries=0).generate(ITEM, MESSAGES, 0)
    claude, cursor = envs
    assert set(claude) <= set(ENV_ALLOW)
    assert set(cursor) <= {"PATH", "HOME"}
    for env in (claude, cursor):
        assert "OPENAI_API_KEY" not in env and "XAI_API_KEY" not in env and "ANTHROPIC_API_KEY" not in env
        for key in ("PATH", "HOME"):
            if key in os.environ:
                assert env[key] == os.environ[key]
    assert claude["CLAUDE_CONFIG_DIR"] == cfg
    assert "CLAUDE_CONFIG_DIR" not in cursor
    rec = Subscription("claude", "m", retries=0, config_dir=cfg, timeout=15)
    # record() must not carry the config path. Version is read under the same allowlist.
    seen = {}

    def version_fake(argv, input=None, **kw):
        seen["env"] = kw["env"]
        return _version(argv)

    _install(monkeypatch, version_fake)
    blob = json.dumps(rec.record())
    assert cfg not in blob and "sk-test" not in blob and "/tmp/" not in blob
    assert rec.record()["version"] == "claude 2.1.325"
    assert set(seen["env"]) <= set(ENV_ALLOW) and seen["env"]["CLAUDE_CONFIG_DIR"] == cfg


def test_private_item_is_refused(monkeypatch):
    def fake(*a, **k):
        raise AssertionError("a CLI was started")

    _install(monkeypatch, fake)
    item = {"id": "secret-1", "private": True}
    for cli in ("claude", "cursor", "orchllm"):
        b = Subscription(cli, "m")
        with pytest.raises(PrivacyError, match="secret-1"):
            b.admit(item)
        with pytest.raises(PrivacyError, match="secret-1"):
            b.generate(item, MESSAGES, 0)
    Subscription("claude", "m").admit({"id": "public"})


def test_retry_then_empty_reply(monkeypatch):
    def install(mode):
        calls = {"n": 0}

        def inner(argv, input=None, timeout=None, **kw):
            if "--version" in argv:
                return _version(argv)
            calls["n"] += 1
            calls["timeout"] = timeout
            if mode == "timeout":
                raise subprocess.TimeoutExpired(argv, timeout)
            if mode == "json":
                return subprocess.CompletedProcess(argv, 0, stdout="not-json", stderr="")
            if mode == "error":
                return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"is_error": True, "result": "x"}),
                                                   stderr="")
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no")

        _install(monkeypatch, inner)
        return calls

    for mode in ("exit", "timeout", "json", "error"):
        calls = install(mode)
        b = Subscription("cursor", "grok-4.7-high", timeout=7, retries=2)
        assert b.generate(ITEM, MESSAGES, 0) == ""
        assert calls["n"] == 3 and calls["timeout"] == 7
        assert b.record()["failures"] == 1
        assert b.record()["cli"] == "cursor" and b.record()["model"] == "grok-4.7-high"
        assert b.record()["retries"] == 2 and b.record()["timeout"] == 7

    n = {"n": 0}

    def then_ok(argv, input=None, **kw):
        if "--version" in argv:
            return _version(argv)
        n["n"] += 1
        if n["n"] == 1:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")
        return _ok(argv, json.dumps({"result": "[answer]\nx"}))

    _install(monkeypatch, then_ok)
    b = Subscription("claude", "m", retries=2)
    assert b.generate(ITEM, MESSAGES, 0) == "[answer]\nx"
    assert n["n"] == 2 and b.record()["failures"] == 0

    def empty_result(argv, input=None, **kw):
        if "--version" in argv:
            return _version(argv)
        return _ok(argv, json.dumps({"result": ""}))

    _install(monkeypatch, empty_result)
    b = Subscription("claude", "m", retries=0)
    assert b.generate(ITEM, MESSAGES, 0) == "" and b.record()["failures"] == 0


def test_string_prompt_is_sent_unchanged(monkeypatch):
    seen = {}

    def fake(argv, input=None, **kw):
        seen["argv"] = argv
        seen["input"] = input
        return _ok(argv)

    _install(monkeypatch, fake)
    text = "<|turn|>model\n"
    assert Subscription("claude", "m", retries=0).generate(ITEM, text, 0) == "[answer]\nOK"
    assert seen["input"] == text
    assert seen["argv"][seen["argv"].index("--system-prompt") + 1] == ""


def test_orchllm_argv_protocol_note_and_stdin(monkeypatch):
    seen = []

    def fake(argv, input=None, cwd=None, **kw):
        path = Path(cwd).resolve()
        empty = path.is_dir() and not any(path.iterdir()) and REPO not in path.parents and path != REPO
        seen.append({"argv": argv, "input": input, "empty": empty, "env": kw["env"]})
        return _ok(argv, "[answer]\nOK\n")

    _install(monkeypatch, fake)
    b = Subscription("orchllm", "deepseek", timeout=12, retries=0, max_tokens=1024)
    assert b.generate(ITEM, MESSAGES, 0) == "[answer]\nOK"
    call = seen[0]
    assert call["argv"] == ["orch", "llm", "-m", "deepseek", "-s", NOTED, "--max-tokens", "1024", "-"]
    assert "--raw" not in call["argv"]
    assert call["input"] == TRANSCRIPT and PROTOCOL_NOTE not in call["input"] and SYSTEM not in call["input"]
    system = call["argv"][call["argv"].index("-s") + 1]
    assert system.count(PROTOCOL_NOTE) == 1 and system == NOTED
    assert call["empty"] is True
    # A string prompt is a rendered template: no protocol note, system stays empty, body is stdin.
    assert Subscription("orchllm", "qwen", retries=0, max_tokens=256).generate(ITEM, "<|turn|>model\n", 0) == "[answer]\nOK"
    assert seen[1]["argv"] == ["orch", "llm", "-m", "qwen", "-s", "", "--max-tokens", "256", "-"]
    assert seen[1]["input"] == "<|turn|>model\n"
    assert all(PROTOCOL_NOTE not in arg for arg in seen[1]["argv"])


def test_orchllm_child_env_is_path_and_home(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-openrouter")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/tmp/parent-config-must-not-pass")
    envs = []

    def fake(argv, input=None, **kw):
        envs.append(kw["env"])
        return _ok(argv, "ok\n")

    _install(monkeypatch, fake)
    assert Subscription("orchllm", "glm", retries=0).generate(ITEM, MESSAGES, 0) == "ok"
    env = envs[0]
    assert set(env) <= {"PATH", "HOME"}
    assert "OPENAI_API_KEY" not in env and "OPENROUTER_API_KEY" not in env and "CLAUDE_CONFIG_DIR" not in env
    for key in ("PATH", "HOME"):
        if key in os.environ:
            assert env[key] == os.environ[key]


def test_orchllm_nonzero_exit_retries_then_empty(monkeypatch):
    calls = {"n": 0}

    def fail(argv, input=None, timeout=None, **kw):
        calls["n"] += 1
        calls["timeout"] = timeout
        # stdout that would be a reply is still a failure when the process exits non-zero.
        return subprocess.CompletedProcess(argv, 1, stdout="[answer]\nOK\n", stderr="orch llm: HTTP 404")

    _install(monkeypatch, fail)
    b = Subscription("orchllm", "kimi", timeout=9, retries=2, max_tokens=128)
    assert b.generate(ITEM, MESSAGES, 0) == ""
    assert calls["n"] == 3 and calls["timeout"] == 9
    assert b.record()["failures"] == 1 and b.record()["max_tokens"] == 128

    n = {"n": 0}

    def then_ok(argv, input=None, **kw):
        n["n"] += 1
        if n["n"] == 1:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no")
        # Exit 0 is the reply, including text that claude would reject as an error envelope.
        return _ok(argv, '{"is_error": true, "result": "x"}\n')

    _install(monkeypatch, then_ok)
    b = Subscription("orchllm", "kimi", retries=2)
    assert b.generate(ITEM, MESSAGES, 0) == '{"is_error": true, "result": "x"}'
    assert n["n"] == 2 and b.record()["failures"] == 0


def test_orchllm_max_tokens_comes_from_max_new_tokens(monkeypatch):
    made = {}

    class Stop(Exception):
        pass

    def fake_sub(*a, **kw):
        made["args"] = a
        made["kw"] = kw
        raise Stop

    monkeypatch.setattr(run_mod, "Subscription", fake_sub)
    monkeypatch.setattr(run_mod, "make_format", lambda *a, **k: None)
    monkeypatch.setattr(run_mod.it_mod, "load", lambda *a, **k: (None, []))
    monkeypatch.setattr(run_mod.Env, "bench", staticmethod(lambda *a, **k: type("E", (), {"system": None})()))
    base = ["--items", "x", "--bench-manifest", "m", "--backend", "sub", "--cli", "orchllm", "--model", "kimi",
            "--condition", "c"]
    with pytest.raises(Stop):
        run_mod.main(base)
    assert made["args"][:2] == ("orchllm", "kimi") and made["kw"]["max_tokens"] == 1024
    with pytest.raises(Stop):
        run_mod.main(base + ["--max-new-tokens", "512"])
    assert made["kw"]["max_tokens"] == 512


def test_help_lists_the_sub_flags(capsys):
    with pytest.raises(SystemExit) as exc:
        run_mod.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--cli" in out and "--config-dir" in out and "--parallel" in out and "sub" in out
    assert "--no-protocol-note" in out and "orchllm" in out


def test_parallel_flag_does_not_apply_to_other_backends(capsys):
    with pytest.raises(SystemExit) as exc:
        run_mod.main(["--items", "x", "--backend", "scripted", "--parallel", "3", "--condition", "c"])
    assert exc.value.code == 2 and "parallel" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        run_mod.main(["--items", "x", "--backend", "sub", "--model", "m", "--condition", "c"])
    assert exc.value.code == 2 and "--cli" in capsys.readouterr().err


def test_defaults_and_rejected_construction():
    b = Subscription("claude", "m")
    assert b.kind == "text" and b.name == "sub" and b.timeout == 300 and b.retries == 2
    o = Subscription("orchllm", "deepseek")
    assert o.cli == "orchllm" and o.max_tokens == 1024 and o.record()["max_tokens"] == 1024
    assert o.record()["version"] == ""
    with pytest.raises(ValueError):
        Subscription("openai", "m")
    with pytest.raises(ValueError):
        Subscription("cursor", "m", config_dir="/tmp/x")
    with pytest.raises(ValueError):
        Subscription("orchllm", "m", config_dir="/tmp/x")
    with pytest.raises(ValueError):
        Subscription("orchllm", "m", max_tokens=0)


def test_private_run_sends_nothing(gov_items, gov_env, monkeypatch):
    def fake(*a, **k):
        raise AssertionError("a CLI was started")

    _install(monkeypatch, fake)
    items = [dict(gov_items["dev"][0], private=True)]
    b = Subscription("claude", "m")
    with pytest.raises(PrivacyError, match=items[0]["id"]):
        run_condition("sub", items, gov_env, b, JsonTools(gov_env.schemas), seed=0)


def test_parallel_keeps_order_and_the_meta_line(gov_items, gov_env, monkeypatch):
    items = gov_items["dev"][:3]

    def fake(argv, input=None, **kw):
        if "--version" in argv:
            return _version(argv)
        time.sleep(0.02 * (len(input) % 3))
        return _ok(argv, json.dumps({"result": f"[answer]\n{len(input)}"}))

    _install(monkeypatch, fake)
    fmt = JsonTools(gov_env.schemas)
    one = Subscription("cursor", "grok-4.7-high", retries=0)
    many = Subscription("cursor", "grok-4.7-high", retries=0)
    meta1, rows1 = run_condition("p", items, gov_env, one, fmt, seed=0, parallel=1)
    meta3, rows3 = run_condition("p", items, gov_env, many, fmt, seed=0, parallel=3)
    assert [r["id"] for r in rows1] == [it["id"] for it in items]
    assert rows1 == rows3 and meta1 == meta3
    assert meta1["backend"] == "sub" and meta1["failures"] == 0 and meta1["model"] == "grok-4.7-high"

    def fail(argv, input=None, **kw):
        if "--version" in argv:
            return _version(argv)
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no")

    _install(monkeypatch, fail)
    failed = Subscription("cursor", "grok-4.7-high", retries=0)
    meta, rows = run_condition("p", items, gov_env, failed, fmt, seed=0, parallel=3)
    assert meta["failures"] == 3
    assert [r["id"] for r in rows] == [it["id"] for it in items]
    assert all(r["outcome"] == "no_action" for r in rows)


def test_one_item_through_json_tools(gov_items, gov_env, monkeypatch):
    it = next(i for i in gov_items["dev"] if i["family"] == "lookup")
    call = tool_call_line(it["plan"][0]["name"], it["plan"][0]["arguments"])
    prompts = []

    def fake(argv, input=None, cwd=None, **kw):
        if "--version" in argv:
            return _version(argv)
        prompts.append({"argv": list(argv), "input": input})
        if "TOOL RESULT:" in input:
            return _ok(argv, json.dumps({"result": "[answer]\n42"}))
        return _ok(argv, json.dumps({"result": call}))

    _install(monkeypatch, fake)
    fmt = JsonTools(gov_env.schemas)
    b = Subscription("claude", "claude-sonnet", retries=0, config_dir="/tmp/claude-cfg")
    meta, (row,) = run_condition("sub", [it], gov_env, b, fmt, seed=0)
    assert meta["failures"] == 0 and meta["cli"] == "claude" and meta["format"] == "json-tools/1"
    assert row["n_turns"] == 2 and row["outcome"] == "answer"
    assert row["turns"][0]["raw"] == call and row["turns"][0]["calls"]
    assert row["turns"][1]["raw"] == "[answer]\n42" and row["turns"][1]["answer"] == "[answer]\n42"
    first, second = prompts
    assert first["argv"] == ["claude", "-p", "--model", "claude-sonnet", "--system-prompt",
                             first["argv"][first["argv"].index("--system-prompt") + 1], "--tools", "",
                             "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
                             "--output-format", "json"]
    system = first["argv"][first["argv"].index("--system-prompt") + 1]
    assert TOOLS_HEAD in system and TOOLS_HEAD not in first["input"]
    assert system.count(PROTOCOL_NOTE) == 1 and system.endswith(PROTOCOL_NOTE)
    assert meta["protocol_note"] is True and len(meta["protocol_note_sha256"]) == 64
    assert first["input"].startswith("USER:\n") and first["input"].endswith("\n\nASSISTANT:")
    assert "TOOL RESULT:" not in first["input"] and "TOOL RESULT:" in second["input"]
    assert it["plan"][0]["name"] in second["input"] and second["input"].endswith("\n\nASSISTANT:")
    assert "OPENAI_API_KEY" not in json.dumps(meta) and "/tmp/claude-cfg" not in json.dumps(meta)
