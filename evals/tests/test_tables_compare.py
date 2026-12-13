"""Operator-side comparison of decrypted governance runs. Synthetic items only."""

import ast
import json
from pathlib import Path

from agent.formats import CHANNEL_CLOSE, CHANNEL_OPEN, THOUGHT
from agent.rescore import _stat
from tables.compare import SHA_PREFIX, main

CORRECT = "[abstain: missing]"
WRONG = "[answer]\nno"
QUESTION = "What is the figure?"


def train_item(iid, gold, expect="abstain", question=QUESTION, **kw):
    item = {
        "id": iid, "source": "train", "split": "dev", "family": "budget", "style": "precise", "lang": "en",
        "expect": expect, "answerable": expect == "answer",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": question},
            {"role": "assistant", "content": gold},
        ],
    }
    item.update(kw)
    return item


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def meta(condition, items_sha256, fmt="gemma4-it", n_items=2, adapter=None):
    row = {
        "kind": "meta", "condition": condition, "items_sha256": items_sha256, "model_id": "google/gemma-4-E4B-it",
        "model_revision": "rev", "format": fmt, "template_sha256": "t" * 64, "code_commit": "c0ffee",
        "n_items": n_items,
    }
    if adapter is not None:
        row["adapter_sha256"] = adapter
    return row


def transcript(iid, condition, completion, family="budget", node=None, outcome=None, raw=None, fmt_score=1.0):
    if node is None:
        node = 1 if completion == CORRECT else 0
    if outcome is None:
        outcome = "abstain" if completion == CORRECT else "answer"
    return {
        "kind": "transcript", "id": iid, "condition": condition, "split": "dev", "family": family,
        "outcome": outcome, "accuracy": node, "completion": completion,
        "components": {"format": fmt_score},
        "turns": [{"raw": completion if raw is None else raw}],
    }


def run(tmp, *specs):
    out, js = tmp / "T5.md", tmp / "T5.json"
    argv = []
    for label, directory, items in specs:
        argv += ["--run", label, str(directory), *[str(p) for p in items]]
    argv += ["--out", str(out), "--json", str(js)]
    rc = main(argv)
    report = json.loads(js.read_text(encoding="utf-8")) if rc == 0 else None
    text = out.read_text(encoding="utf-8") if rc == 0 else ""
    return rc, text, report


def test_identical_items_pair_on_the_per_item_difference(tmp_path):
    # E4B scores 1, 0 and 12B scores 0, 0. The column is 12B - E4B: -1 and 0.
    items = [train_item("a", CORRECT), train_item("b", CORRECT)]
    for name, scores, nodes, adapter in (
        ("E4B", (CORRECT, WRONG), (0, 0), "ad" * 32),
        ("12B", (WRONG, WRONG), (0, 0), None),
    ):
        directory = tmp_path / name
        directory.mkdir()
        write_jsonl(directory / "items.jsonl", items)
        write_jsonl(directory / "transcript-adapter.jsonl", [
            meta("adapter", "ab" * 32, n_items=2, adapter=adapter),
            transcript("a", "adapter", scores[0], node=nodes[0], fmt_score=1.0),
            transcript("b", "adapter", scores[1], node=nodes[1], fmt_score=0.0),
        ])
    rc, text, report = run(tmp_path, ("E4B", tmp_path / "E4B", [tmp_path / "E4B" / "items.jsonl"]),
                           ("12B", tmp_path / "12B", [tmp_path / "12B" / "items.jsonl"]))
    assert rc == 0
    pair = report["accuracy"][0]["pairs"][0]
    assert pair["status"] == "paired" and pair["k"] == 2 and pair["n"] == 2
    assert pair["a"] == "E4B" and pair["b"] == "12B"
    assert pair["difference"] == _stat([-1.0, 0.0])
    assert "12B - E4B" in text and "-0.500" in text
    assert "paired on" not in text and "not paired" not in text
    assert " paired" in text
    e4b = report["runs"][0]
    assert e4b["model_id"] == "google/gemma-4-E4B-it"
    assert e4b["adapter_sha256"] == "ad" * 32
    assert e4b["disagreement_count"] == 1
    assert e4b["disagreement_ids"] == [{"condition": "adapter", "id": "a", "node": 0, "recomputed": 1}]
    assert report["runs"][1]["adapter_sha256"] is None
    assert report["runs"][1]["disagreement_count"] == 0
    section = text.split("## 12B", 1)[1].split("## ", 1)[0]
    assert "adapter_sha256" not in section
    cell = report["accuracy"][0]["runs"]["E4B"]
    assert cell["strict"]["mean"] == 0.5
    assert cell["core"]["mean"] == cell["strict"]["mean"]
    assert cell["node_accuracy"] == 0.0
    assert cell["disagreement_count"] == 1
    shared = report["families"][0]["shared"][0]
    assert shared["label"] == "paired" and shared["families"] == ["budget"]
    assert shared["difference"] == pair["difference"]
    assert "unpaired, shared families" not in text
    fmt = report["format"][0]["runs"]["E4B"]
    assert fmt["outcomes"]["abstain"] == 1 and fmt["outcomes"]["answer"] == 1
    assert fmt["format_mean"] == 0.5 and fmt["closed_reasoning"] == 0


def test_partial_overlap_names_k(tmp_path):
    shared = [train_item("a", CORRECT), train_item("b", CORRECT)]
    v1 = shared + [train_item("c", CORRECT), train_item("d", CORRECT)]
    v2 = shared + [train_item("e", WRONG), train_item("f", WRONG)]
    # Paired diffs are v2 - v1 on {a, b} only: a is 1 - 0, b is 1 - 1.
    specs = (
        ("v1", v1, {"a": WRONG, "b": CORRECT, "c": WRONG, "d": CORRECT}),
        ("v2", v2, {"a": CORRECT, "b": CORRECT, "e": CORRECT, "f": CORRECT}),
    )
    runs = []
    for label, items, scores in specs:
        directory = tmp_path / label
        directory.mkdir()
        write_jsonl(directory / "items.jsonl", items)
        write_jsonl(directory / "transcript-adapter.jsonl", [
            meta("adapter", label * 32, n_items=len(items)),
            *[transcript(iid, "adapter", completion) for iid, completion in scores.items()],
        ])
        runs.append((label, directory, [directory / "items.jsonl"]))
    rc, text, report = run(tmp_path, *runs)
    assert rc == 0
    pair = report["accuracy"][0]["pairs"][0]
    assert pair["k"] == 2 and pair["n"] == 4 and pair["status"] == "partial"
    assert pair["difference"]["mean"] == _stat([1.0, 0.0])["mean"]
    assert "paired on 2 of 4 items" in text
    assert report["families"][0]["shared"][0]["label"] == "unpaired, shared families"


def test_same_id_with_a_different_gold_does_not_pair(tmp_path):
    sha_a, sha_b = "a" * 64, "b" * 64
    for label, gold, digest in (("v1", CORRECT, sha_a), ("v2", "[abstain: after_snapshot]", sha_b)):
        directory = tmp_path / label
        directory.mkdir()
        items = [train_item("a", gold), train_item("b", gold)]
        write_jsonl(directory / "items.jsonl", items)
        write_jsonl(directory / "transcript-adapter.jsonl", [
            meta("adapter", digest, n_items=2),
            transcript("a", "adapter", CORRECT),
            transcript("b", "adapter", CORRECT),
        ])
    rc, text, report = run(tmp_path, ("v1", tmp_path / "v1", [tmp_path / "v1" / "items.jsonl"]),
                           ("v2", tmp_path / "v2", [tmp_path / "v2" / "items.jsonl"]))
    assert rc == 0
    pair = report["accuracy"][0]["pairs"][0]
    assert pair["status"] == "none" and pair["k"] == 0 and pair["difference"] is None
    line = next(ln for ln in text.splitlines() if "not paired: no shared items" in ln)
    assert sha_a[:SHA_PREFIX] in line and sha_b[:SHA_PREFIX] in line
    assert sha_a not in line and sha_b not in line


def test_reasoning_blocks_follow_the_format(tmp_path):
    think = "<think>\nsecret\n</think>\n" + WRONG
    thought = CHANNEL_OPEN + THOUGHT + "\nsecret\n" + CHANNEL_CLOSE + WRONG
    cases = (
        ("Qwen", "qwen35-it", think, 1),
        ("Gemma", "gemma4-it", thought, 1),
        ("Json", "json-tools/1", think, 0),
    )
    specs = []
    for label, fmt, raw, _count in cases:
        directory = tmp_path / label
        directory.mkdir()
        write_jsonl(directory / "items.jsonl", [train_item("a", CORRECT, family=label.lower())])
        write_jsonl(directory / "transcript-adapter.jsonl", [
            meta("adapter", label * 32, fmt=fmt, n_items=1),
            # The completion is the abstention. The raw answer tag would score 0.
            transcript("a", "adapter", CORRECT, family=label.lower(), raw=raw),
        ])
        specs.append((label, directory, [directory / "items.jsonl"]))
    rc, _text, report = run(tmp_path, *specs)
    assert rc == 0
    by_cond = {block["condition"]: block for block in report["format"]}
    acc = {block["condition"]: block for block in report["accuracy"]}
    for label, _fmt, _raw, count in cases:
        assert by_cond["adapter"]["runs"][label]["closed_reasoning"] == count
        assert acc["adapter"]["runs"][label]["strict"]["mean"] == 1.0


def test_items_sha256_disagreement_names_the_conditions(tmp_path, capsys):
    directory = tmp_path / "run"
    directory.mkdir()
    write_jsonl(directory / "items.jsonl", [train_item("a", CORRECT)])
    write_jsonl(directory / "transcript-alpha.jsonl", [
        meta("alpha", "a" * 64, n_items=1), transcript("a", "alpha", CORRECT),
    ])
    write_jsonl(directory / "transcript-beta.jsonl", [
        meta("beta", "b" * 64, n_items=1), transcript("a", "beta", CORRECT),
    ])
    rc = main(["--run", "E4B", str(directory), str(directory / "items.jsonl"),
               "--out", str(tmp_path / "T5.md"), "--json", str(tmp_path / "T5.json")])
    err = capsys.readouterr().err
    assert rc == 1
    assert "alpha" in err and "beta" in err and "items_sha256" in err
    assert not (tmp_path / "T5.md").exists()


def test_a_family_only_one_run_has_stays_out_of_the_shared_line(tmp_path):
    e4b = [train_item("e-budget", CORRECT, family="budget"), train_item("e-memo", CORRECT, family="memo")]
    qwen = [train_item("q-budget", CORRECT, family="budget"),
            train_item("q-appraisal", CORRECT, family="appraisal")]
    specs = []
    for label, items, scores in (
        ("E4B", e4b, {"e-budget": CORRECT, "e-memo": WRONG}),
        ("Qwen", qwen, {"q-budget": WRONG, "q-appraisal": CORRECT}),
    ):
        directory = tmp_path / label
        directory.mkdir()
        write_jsonl(directory / "items.jsonl", items)
        write_jsonl(directory / "transcript-adapter.jsonl", [
            meta("adapter", label * 32, n_items=2),
            *[transcript(iid, "adapter", completion, family=next(it["family"] for it in items if it["id"] == iid))
              for iid, completion in scores.items()],
        ])
        specs.append((label, directory, [directory / "items.jsonl"]))
    rc, text, report = run(tmp_path, *specs)
    assert rc == 0
    rows = {row["family"]: row["runs"] for row in report["families"][0]["rows"]}
    assert rows["memo"]["Qwen"] is None and rows["appraisal"]["E4B"] is None
    assert rows["budget"]["E4B"] == {"accuracy": 1.0, "n": 1}
    assert rows["budget"]["Qwen"] == {"accuracy": 0.0, "n": 1}
    shared = report["families"][0]["shared"][0]
    assert shared["families"] == ["budget"] and shared["label"] == "unpaired, shared families"
    assert shared["runs"]["E4B"]["n"] == 1 and shared["runs"]["E4B"]["mean"] == 1.0
    assert shared["runs"]["Qwen"]["n"] == 1 and shared["runs"]["Qwen"]["mean"] == 0.0
    assert "memo" not in shared["families"] and "appraisal" not in shared["families"]
    line = next(ln for ln in text.splitlines() if "unpaired, shared families" in ln)
    assert "1.000" in line and "0.000" in line and "(n 1)" in line

    def cells(family):
        return [c.strip() for c in next(ln for ln in text.splitlines() if ln.startswith(f"| {family} ")).split("|")[1:-1]]

    assert cells("memo")[2] == "-"
    assert cells("appraisal")[1] == "-"


def test_duplicate_id_and_a_missing_item_exit_1(tmp_path, capsys):
    directory = tmp_path / "run"
    directory.mkdir()
    write_jsonl(directory / "items.jsonl", [train_item("a", CORRECT), train_item("a", CORRECT)])
    write_jsonl(directory / "transcript-adapter.jsonl", [
        meta("adapter", "a" * 64, n_items=1), transcript("a", "adapter", CORRECT),
    ])
    argv = ["--run", "E4B", str(directory), str(directory / "items.jsonl"),
            "--out", str(tmp_path / "T5.md"), "--json", str(tmp_path / "T5.json")]
    assert main(argv) == 1
    assert "duplicate" in capsys.readouterr().err

    write_jsonl(directory / "items.jsonl", [train_item("a", CORRECT)])
    write_jsonl(directory / "transcript-adapter.jsonl", [
        meta("adapter", "a" * 64, n_items=1), transcript("missing", "adapter", CORRECT),
    ])
    assert main(argv) == 1
    assert "no matching item" in capsys.readouterr().err


def test_tables_is_outside_the_evalpack():
    path = Path(__file__).resolve().parents[2] / "bella" / "manifest.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    sources = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "EVALPACK_SOURCES":
            sources = ast.literal_eval(node.value)
        elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "EVALPACK_SOURCES" for t in node.targets):
            sources = ast.literal_eval(node.value)
    assert sources, "EVALPACK_SOURCES not found"
    child = "evals/tables"
    for directory, _pattern in sources:
        folded = directory.strip("/")
        assert folded not in ("", ".")
        assert folded != child
        assert not child.startswith(folded + "/")


def _cross_runs(tmp_path, b_question="What is the figure?"):
    items_a = [train_item("a", CORRECT), train_item("b", CORRECT)]
    items_b = [train_item("a", CORRECT), train_item("b", CORRECT, question=b_question)]
    specs = []
    for label, items, cond, scores in (
        ("Q", items_a, "tools-lora", (WRONG, WRONG)),
        ("C", items_b, "claude-tools", (CORRECT, WRONG)),
    ):
        directory = tmp_path / label
        directory.mkdir()
        write_jsonl(directory / "items.jsonl", items)
        write_jsonl(directory / f"transcript-{cond}.jsonl", [
            meta(cond, label * 32, n_items=2),
            transcript("a", cond, scores[0]), transcript("b", cond, scores[1]),
        ])
        specs.append((label, directory, [directory / "items.jsonl"]))
    return specs


def _run_cross(tmp_path, specs, *cross):
    argv = []
    for label, directory, items in specs:
        argv += ["--run", label, str(directory), *[str(p) for p in items]]
    for a, b in cross:
        argv += ["--cross", a, b]
    js = tmp_path / "T.json"
    rc = main(argv + ["--out", str(tmp_path / "T.md"), "--json", str(js)])
    return rc, (json.loads(js.read_text(encoding="utf-8")) if rc == 0 else None), \
        (tmp_path / "T.md").read_text(encoding="utf-8") if rc == 0 else ""


def test_cross_pair_across_condition_names(tmp_path):
    specs = _cross_runs(tmp_path)
    rc, report, text = _run_cross(tmp_path, specs, ("Q:tools-lora", "C:claude-tools"))
    assert rc == 0
    pair = report["cross"][0]
    assert pair["status"] == "paired" and pair["k"] == 2 and pair["n"] == 2
    assert pair["condition_a"] == "tools-lora" and pair["condition_b"] == "claude-tools"
    assert pair["a"] == "Q" and pair["b"] == "C"
    # C - Q per item: 1 - 0 and 0 - 0, so the mean is 0.5.
    assert pair["difference"]["mean"] == 0.5
    assert pair["difference"] == _stat([1.0, 0.0])
    assert "## Cross-condition pairs" in text and "Q tools-lora" in text and "C claude-tools" in text
    assert "2 of 2" in text


def test_cross_partial_when_a_question_differs(tmp_path):
    specs = _cross_runs(tmp_path, b_question="A different question?")
    rc, report, text = _run_cross(tmp_path, specs, ("Q:tools-lora", "C:claude-tools"))
    assert rc == 0
    pair = report["cross"][0]
    assert pair["status"] == "partial" and pair["k"] == 1 and pair["n"] == 2
    assert pair["difference"]["mean"] == 1.0
    assert "1 of 2" in text and "partial" in text


def test_cross_without_flag_has_no_section(tmp_path):
    rc, report, text = _run_cross(tmp_path, _cross_runs(tmp_path))
    assert rc == 0 and "cross" not in report and "Cross-condition" not in text


def test_cross_unknown_label_and_condition_exit_1(tmp_path, capsys):
    specs = _cross_runs(tmp_path)
    rc, _r, _t = _run_cross(tmp_path, specs, ("Q:tools-lora", "Z:claude-tools"))
    assert rc == 1 and "Z" in capsys.readouterr().err
    rc, _r, _t = _run_cross(tmp_path, specs, ("Q:tools-lora", "C:nope"))
    assert rc == 1 and "nope" in capsys.readouterr().err
