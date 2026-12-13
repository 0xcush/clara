"""Repeat table on synthetic transcripts."""

import json

from tables.repeat import main


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def meta(**kw):
    row = {"kind": "meta", "condition": "adapter", "code_commit": "c0ffee", "model_revision": "rev",
           "format": "gemma4-it", "template_sha256": "t" * 64, "attn_implementation": "sdpa"}
    row.update(kw)
    return row


def row(iid, question="Q?", answer="A", completion="A", accuracy=1, tail=None):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": question},
            {"role": "assistant", "content": answer}]
    if tail:
        msgs.append({"role": "tool", "content": tail})
    return {"kind": "transcript", "id": iid, "messages": msgs, "completion": completion, "accuracy": accuracy}


def run(tmp, a, b, label="P"):
    out, js = tmp / "r.md", tmp / "r.json"
    rc = main(["--pair", label, str(a), str(b), "--out", str(out), "--json", str(js)])
    return rc, out.read_text() if rc == 0 else "", json.loads(js.read_text())["pairs"][0] if rc == 0 else None


def files(tmp, ma, rows_a, mb, rows_b):
    a, b = tmp / "a.jsonl", tmp / "b.jsonl"
    write_jsonl(a, [ma, *rows_a])
    write_jsonl(b, [mb, *rows_b])
    return a, b


def test_identical_runs(tmp_path):
    rows = [row("x"), row("y")]
    a, b = files(tmp_path, meta(job="1"), rows, meta(job="2"), rows)
    rc, text, p = run(tmp_path, a, b)
    assert rc == 0
    assert (p["paired"], p["identical_messages"], p["identical_completion"], p["same_accuracy"]) == (2, 2, 2, 2)
    assert p["confounded"] == [] and p["evidence"] and p["first_divergence"] == {}
    assert [d["key"] for d in p["meta_differences"]] == ["job"]


def test_divergence_at_assistant_message(tmp_path):
    a, b = files(tmp_path, meta(), [row("x"), row("y")], meta(), [row("x", answer="B", completion="B", accuracy=0), row("y")])
    rc, text, p = run(tmp_path, a, b)
    assert p["paired"] == 2 and p["identical_messages"] == 1 and p["identical_completion"] == 1
    assert p["same_accuracy"] == 1 and p["first_divergence"] == {"msg 2 assistant": 1}
    assert "msg 2 assistant: 1" in text


def test_id_reused_with_different_question(tmp_path):
    a, b = files(tmp_path, meta(), [row("x"), row("y")], meta(), [row("x", question="Other?"), row("y")])
    rc, _, p = run(tmp_path, a, b)
    assert p["paired"] == 1 and p["id_only"] == 1


def test_byte_identical_copy_is_refused(tmp_path):
    a, b = files(tmp_path, meta(), [row("x")], meta(), [row("x")])
    rc, text, p = run(tmp_path, a, b)
    assert p["same_file"] and not p["evidence"]
    assert "same file" in text


def test_code_commit_difference_is_confounded(tmp_path):
    a, b = files(tmp_path, meta(), [row("x")], meta(code_commit="beef" * 10), [row("x")])
    rc, text, p = run(tmp_path, a, b)
    assert p["confounded"] == ["code_commit"]
    assert p["meta_differences"][0]["b"] == "beef" * 10
    assert "code_commit" in text
