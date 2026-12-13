"""Distillation keeps only train-split trajectories an allowlisted open-weight teacher got right."""

import hashlib
import json
from pathlib import Path

import pytest

from clara_evals.canonical import dumps, sha256_file, sha256_hex
from clara_train import distill
from clara_train.leak import BenchGuard

CALL = {"tool_call": {"name": "get_indicator", "arguments": {"country": "CHL", "series": "NY.GDP.PCAP.CD", "year": 2019}}}
ANSWER = "[answer]\n9"
HELD_OUT = "wb:wdi:NY.GDP.PCAP.CD:CHL:2019"
FRAGMENT = "BENCH TEMPLATE SENTENCE XX"


def _meta(cli="orchllm", model="deepseek", backend="sub", **extra):
    rec = {"kind": "meta", "backend": backend, "cli": cli, "model": model, "version": ""}
    rec.update(extra)
    return rec


def _line(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def _write_transcript(path: Path, meta: dict, rows: list[dict]) -> None:
    lines = [_line(meta)] + [_line(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _item(iid="item-a", family="lookup", split="train"):
    return {
        "id": iid, "split": split, "family": family, "subtype": "lookup", "style": "precise", "lang": "en",
        "expect": "answer", "answerable": True, "abstain_reason": None, "clarify": None,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "What is the figure?"},
            {"role": "assistant", "content": "[answer]\ngold"},
        ],
        "plan": [], "params": {"cells": []}, "params_sha256": "0" * 64,
        "sources": ["wb"], "licences": ["CC-BY-4.0"], "licence": "CC-BY-4.0", "item_licences": ["CC-BY-4.0"],
    }


def _messages(answer=ANSWER):
    return [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "What is the figure?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_0", "name": "get_indicator", "arguments": CALL["tool_call"]["arguments"]}]},
        {"role": "tool", "tool_call_id": "call_0", "name": "get_indicator", "content": '{"value":"9"}'},
        {"role": "assistant", "content": answer},
    ]


def _turns(raws):
    return [{"raw": raw, "calls": [], "errors": [], "answer": None} for raw in raws]


def _row(iid="item-a", family="lookup", split="train", accuracy=1, components=None, messages=None, turns=None,
         answer=ANSWER):
    if components is None:
        components = {"format": 1.0, "grounding": 1.0, "citation_precision": 1.0, "fetched": 1.0}
    if turns is None:
        turns = _turns([_line(CALL), answer])
    return {
        "kind": "transcript", "id": iid, "source": "train", "split": split, "family": family,
        "accuracy": accuracy, "components": components, "messages": messages or _messages(answer), "turns": turns,
    }


def _items(path: Path, *items) -> None:
    path.write_text("".join(_line(it) + "\n" for it in items), encoding="utf-8")


def _guard(cells=(), fragments=()):
    guard = BenchGuard([])
    guard.cells = frozenset(cells)
    if fragments:
        guard.fragments = list(fragments)
    return guard


def _license(monkeypatch, *aliases):
    teachers = {key: dict(value) for key, value in distill.TEACHERS.items()}
    for alias in aliases:
        teachers[alias] = dict(teachers[alias], licence="test-licence", terms_url="https://example.invalid/" + alias)
    monkeypatch.setattr(distill, "TEACHERS", teachers)
    return teachers


def _run(tmp_path, meta, rows, items, guard=None, name="t.jsonl"):
    transcripts = tmp_path / name
    _write_transcript(transcripts, meta, rows)
    item_path = tmp_path / "items.jsonl"
    _items(item_path, *items)
    out, report = tmp_path / "out.jsonl", tmp_path / "report.json"
    got = distill.distill([transcripts], item_path, out, report, guard=guard or _guard())
    kept = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    return got, kept, transcripts


def _cli(tmp_path, capsys, meta, rows=(None,), items_path=None):
    transcripts = tmp_path / "t.jsonl"
    body = _line(meta) + "\n"
    if rows == (None,):
        body += "NOT JSON{{{{\n"
    else:
        body += "".join(_line(row) + "\n" for row in rows)
    transcripts.write_text(body, encoding="utf-8")
    rc = distill.main(["--transcripts", str(transcripts), "--items", str(items_path or (tmp_path / "missing.jsonl")),
                       "--out", str(tmp_path / "out.jsonl"), "--report", str(tmp_path / "report.json")])
    err = capsys.readouterr().err
    return rc, err


def test_claude_meta_is_refused(tmp_path, capsys):
    rc, err = _cli(tmp_path, capsys, _meta(cli="claude", model="claude-sonnet"))
    assert rc == 2 and "subscription-output rule" in err and "claude" in err and "JSON" not in err
    assert not (tmp_path / "out.jsonl").exists()


def test_cursor_meta_is_refused(tmp_path, capsys):
    rc, err = _cli(tmp_path, capsys, _meta(cli="cursor", model="grok-4"))
    assert rc == 2 and "subscription-output rule" in err and "cursor" in err
    assert not (tmp_path / "out.jsonl").exists()


def test_subscription_marker_is_refused(tmp_path, capsys):
    rc, err = _cli(tmp_path, capsys, _meta(model="grok-4.7"))
    assert rc == 2 and "subscription-output rule" in err and "grok" in err
    rc, err = _cli(tmp_path, capsys, _meta(backend="subscription", model="deepseek"))
    assert rc == 2 and "subscription-output rule" in err and "subscription" in err


def test_todo_licence_teacher_is_refused(tmp_path, capsys):
    rc, err = _cli(tmp_path, capsys, _meta(model="deepseek"))
    assert rc == 2 and "TODO" in err and "deepseek" in err and "subscription-output rule" not in err
    assert not (tmp_path / "out.jsonl").exists()


def test_alias_outside_the_allowlist_is_refused(tmp_path, capsys):
    rc, err = _cli(tmp_path, capsys, _meta(model="deepseek-flash"))
    assert rc == 2 and "allowlisted" in err and "subscription-output rule" not in err


def test_non_orchllm_meta_is_refused(tmp_path, capsys):
    rc, err = _cli(tmp_path, capsys, _meta(backend="hf", cli=None, model="google/gemma-4-E4B-it"))
    assert rc == 2 and "orch llm" in err and "subscription-output rule" not in err


def test_test_split_item_is_refused(tmp_path, capsys, monkeypatch):
    _license(monkeypatch, "deepseek")
    items = tmp_path / "items.jsonl"
    _items(items, _item(split="test-template"))
    rc, err = _cli(tmp_path, capsys, _meta(), items_path=items)
    assert rc == 2 and "test-template" in err and "train" in err and "JSON" not in err
    assert not (tmp_path / "out.jsonl").exists()

    train = tmp_path / "train.jsonl"
    _items(train, _item())
    transcripts = tmp_path / "rows.jsonl"
    _write_transcript(transcripts, _meta(), [_row(split="test-country")])
    with pytest.raises(distill.DistillError, match="test-country"):
        distill.distill([transcripts], train, tmp_path / "out2.jsonl", tmp_path / "report2.json", guard=_guard())
    assert not (tmp_path / "out2.jsonl").exists()


def test_unknown_item_id_is_refused(tmp_path, monkeypatch):
    _license(monkeypatch, "deepseek")
    items = tmp_path / "items.jsonl"
    _items(items, _item())
    transcripts = tmp_path / "t.jsonl"
    _write_transcript(transcripts, _meta(), [_row(iid="not-in-the-file")])
    with pytest.raises(distill.DistillError, match="not in --items"):
        distill.distill([transcripts], items, tmp_path / "out.jsonl", tmp_path / "report.json", guard=_guard())
    assert not (tmp_path / "out.jsonl").exists()


def test_model_written_tool_result_is_dropped(tmp_path, monkeypatch):
    _license(monkeypatch, "deepseek")
    handoff = _row(iid="item-a", turns=_turns(["<|tool_call>get_indicator<tool_call|><|tool_response>"]))
    written = _row(iid="item-b", turns=_turns(['{"tool_result":{"name":"get_indicator","result":{"value":"1"}}}']))
    gemma = _row(iid="item-c", turns=_turns(['response:get_indicator{"value":"1"}<tool_response|>']))
    report, kept, _ = _run(
        tmp_path, _meta(), [written, handoff, gemma],
        [_item("item-a"), _item("item-b"), _item("item-c")])
    assert [it["id"] for it in kept] == ["item-a"]
    dropped = report["teachers"]["deepseek"]["dropped"]
    assert dropped["model_tool_result"] == 2
    assert report["teachers"]["deepseek"]["kept"] == 1
    assert all(dropped[reason] == 0 for reason in dropped if reason != "model_tool_result")


def test_score_filters_drop_the_row(tmp_path, monkeypatch):
    _license(monkeypatch, "deepseek")
    full = {"format": 1.0, "grounding": 1.0, "citation_precision": 1.0, "fetched": 1.0}
    rows = [
        _row(iid="ok-fetched-absent", components={"format": 1, "grounding": 1, "citation_precision": 1}),
        _row(iid="bad-accuracy", accuracy=0),
        _row(iid="bad-format", components=dict(full, format=0)),
        _row(iid="bad-grounding", components=dict(full, grounding=0)),
        _row(iid="bad-precision", components=dict(full, citation_precision=0)),
        _row(iid="bad-fetched", components=dict(full, fetched=0)),
    ]
    report, kept, _ = _run(tmp_path, _meta(), rows, [_item(row["id"]) for row in rows])
    assert [it["id"] for it in kept] == ["ok-fetched-absent"]
    dropped = report["teachers"]["deepseek"]["dropped"]
    assert dropped["accuracy"] == 1 and dropped["format"] == 1
    assert dropped["grounding"] == 1 and dropped["citation_precision"] == 1 and dropped["fetched"] == 1
    assert report["teachers"]["deepseek"]["seen"] == 6 and report["teachers"]["deepseek"]["kept"] == 1


def test_leak_template_and_held_out_cell_are_dropped(tmp_path, monkeypatch):
    _license(monkeypatch, "deepseek")
    clean = _row(iid="item-a")
    templ = _row(iid="item-b", answer=f"[answer]\n{FRAGMENT}")
    cell = _row(iid="item-c", answer=f"[answer]\n9 [{HELD_OUT}]")
    report, kept, _ = _run(
        tmp_path, _meta(), [cell, clean, templ],
        [_item("item-a"), _item("item-b"), _item("item-c")],
        guard=_guard(cells=[HELD_OUT], fragments=[FRAGMENT]))
    assert [it["id"] for it in kept] == ["item-a"]
    dropped = report["families"]["lookup"]["dropped"]
    assert dropped["leak_template"] == 1 and dropped["leak_cell"] == 1


def test_correct_row_is_kept_with_provenance(tmp_path, monkeypatch):
    teachers = _license(monkeypatch, "deepseek")
    messages = _messages()
    report, kept, transcripts = _run(tmp_path, _meta(), [_row(messages=messages)], [_item()])
    assert len(kept) == 1
    item = kept[0]
    assert item["source"] == "train" and item["id"] == "item-a" and item["family"] == "lookup"
    assert item["messages"] == messages
    assert item["messages"] != _item()["messages"]
    assert item["plan"] == [{"name": "get_indicator", "arguments": CALL["tool_call"]["arguments"]}]
    meta_line = transcripts.read_text(encoding="utf-8").splitlines()[0]
    prov = item["provenance"]
    assert prov == {
        "teacher": "deepseek",
        "model_id": teachers["deepseek"]["model_id"],
        "licence": "test-licence",
        "terms_url": "https://example.invalid/deepseek",
        "transcript_sha256": sha256_file(transcripts),
        "meta_sha256": sha256_hex(meta_line.encode()),
        "item_id": "item-a",
    }
    assert report["teachers"]["deepseek"]["seen"] == 1 and report["teachers"]["deepseek"]["kept"] == 1
    assert report["families"]["lookup"]["kept"] == 1


def test_output_is_deterministic(tmp_path, monkeypatch):
    _license(monkeypatch, "deepseek", "qwen")
    items = [_item("item-b", family="change"), _item("item-a", family="lookup")]
    first = (_meta(model="qwen"), [_row(iid="item-b", family="change"), _row(iid="item-a")])
    second = (_meta(), [_row(iid="item-a"), _row(iid="item-b", family="change")])

    def once(order, dest: Path):
        dest.mkdir(parents=True)
        paths = []
        for i, (meta, rows) in enumerate(order):
            path = dest / f"{i}.jsonl"
            _write_transcript(path, meta, rows)
            paths.append(path)
        item_path = dest / "items.jsonl"
        _items(item_path, *items)
        distill.distill(paths, item_path, dest / "out.jsonl", dest / "report.json", guard=_guard())
        return (dest / "out.jsonl").read_bytes(), (dest / "report.json").read_bytes()

    forward = once([first, second], tmp_path / "a")
    reverse = once([second, first], tmp_path / "b")
    assert forward == reverse
    ids = [(it["id"], it["provenance"]["teacher"])
           for it in (json.loads(line) for line in forward[0].decode().splitlines())]
    assert ids == [("item-a", "deepseek"), ("item-a", "qwen"), ("item-b", "deepseek"), ("item-b", "qwen")]
    again = once([first, second], tmp_path / "c")
    assert again == forward


def test_meta_sha_covers_the_line_not_the_file(tmp_path, monkeypatch):
    _license(monkeypatch, "deepseek")
    _, kept, transcripts = _run(tmp_path, _meta(), [_row()], [_item()])
    raw = transcripts.read_bytes()
    assert kept[0]["provenance"]["transcript_sha256"] == hashlib.sha256(raw).hexdigest()
    assert kept[0]["provenance"]["meta_sha256"] != kept[0]["provenance"]["transcript_sha256"]
    assert dumps(kept[0])  # canonical, so a second run's bytes do not depend on key order
