"""Backends: privacy refusal, construction of hf and openai, parsing of endpoint replies. No network."""

import json

import pytest

from agent import run as run_mod
from agent.backends import HF, OpenAI, PrivacyError, dir_sha256, is_local
from agent.formats import JsonTools
from agent.run import run_condition



class NoRequest(OpenAI):
    def request(self, body):
        raise AssertionError("no request may be sent")


def test_private_items_are_refused_by_a_remote_openai_backend(gov_items, gov_env):
    items = [dict(it, private=True) if k == 3 else it for k, it in enumerate(gov_items["dev"])]
    b = NoRequest("some-model", base_url="https://api.example.com/v1")
    with pytest.raises(PrivacyError, match=items[3]["id"]):
        run_condition("x", items, gov_env, b, JsonTools(gov_env.schemas), seed=0)
    for url in ("https://localhost.example.com/v1", "http://127.0.0.1.nip.io/v1", "http://10.0.0.5:8000/v1"):
        with pytest.raises(PrivacyError):
            OpenAI("m", base_url=url).admit(items[3])
    OpenAI("m", base_url="https://api.example.com/v1").admit(items[0])


@pytest.mark.parametrize("url", ["http://localhost:8000/v1", "http://127.0.0.1:8000/v1", "http://[::1]:8000/v1"])
def test_private_items_are_admitted_by_a_local_endpoint(url, gov_items):
    assert is_local(url)
    OpenAI("m", base_url=url).admit(dict(gov_items["dev"][0], private=True))


def test_cli_refuses_a_private_file_before_any_request(gov_out, gov_paths, tmp_path, monkeypatch, capsys):
    g = gov_paths
    monkeypatch.setattr(OpenAI, "request", NoRequest.request)
    rc = run_mod.main(["--items", str(gov_out / "dev.jsonl"), "--private", "--manifest", str(g["manifest"]),
                       "--vdem-manifest", str(g["vdem"]), "--snapshot-seed", str(g["seed"]),
                       "--backend", "openai", "--model", "m", "--base-url", "https://api.example.com/v1",
                       "--condition", "remote", "--out", str(tmp_path)])
    assert rc == 2 and "refused" in capsys.readouterr().err
    assert not (tmp_path / "remote.jsonl").exists()


def test_openai_request_body_uses_training_schemas(gov_env, gov_items):
    b = OpenAI("m", base_url="http://localhost:1/v1", seed=5)
    it = gov_items["dev"][0]
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_0", "name": "resolve_metric", "arguments": {"query": "gdp"}}]},
            {"role": "tool", "tool_call_id": "call_0", "name": "resolve_metric",
             "content": json.dumps({"tool": "resolve_metric", "cite": [{"id": "x", "leaf_hash": "h"}]})}]
    body = b.body(msgs, gov_env.schemas)
    assert [t["function"]["parameters"] for t in body["tools"]] == [t["parameters"] for t in gov_env.schemas]
    assert body["temperature"] == 0 and body["seed"] == 5
    assert "leaf_hash" not in body["messages"][3]["content"]
    assert "tools" not in b.body(msgs, None)
    assert b.record()["model_id"] == "m" and it


def test_openai_reply_parses_into_the_completion_convention():
    resp = {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "get_indicator",
                                                     "arguments": '{"country":"BRA","series":"SP.POP.TOTL","year":2019}'}},
        {"id": "b", "type": "function", "function": {"name": "compare", "arguments": "{not json"}}]}}]}
    r = OpenAI.parse(resp)
    assert r.calls == [("get_indicator", {"country": "BRA", "series": "SP.POP.TOTL", "year": 2019})]
    assert r.answer is None and len(r.errors) == 1
    assert r.segment.split("\n")[0].startswith('{"tool_call"') and r.segment.split("\n")[1].startswith("#")
    r = OpenAI.parse({"choices": [{"message": {"content": "[answer]\nDone."}}]})
    assert r.answer == "[answer]\nDone." and r.calls == [] and not r.errors


def test_hf_backend_constructs_without_loading(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"\0" * 8)
    b = HF("google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", tmp_path)
    rec = b.record()
    assert rec["adapter_sha256"] == dir_sha256(tmp_path) and len(rec["adapter_sha256"]) == 64
    assert rec["model_revision"] == "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c" and rec["decoding"]["do_sample"] is False
    assert b._model is None
    assert HF("m", "0" * 40).record()["adapter_sha256"] is None
    with pytest.raises(ValueError, match="40-hex"):
        HF("m", "main")
    (tmp_path / "adapter_config.json").write_text('{"r": 8}')
    assert dir_sha256(tmp_path) != rec["adapter_sha256"]
