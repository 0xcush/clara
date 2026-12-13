"""`--format qwen35-it` on the fixture snapshot: rows, spans, licences, and unchanged sibling outputs."""

import json
from pathlib import Path

import pytest

from clara_train import gemma4 as g4
from clara_train import qwen35 as q
from clara_train.build import SPLITS, BuildError, build, qwen_report_lines

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = FIXTURES / "manifest.json"
VDEM_MANIFEST = FIXTURES / "vdem" / "manifest.json"
GEMMA = FIXTURES / "gemma4-it"
QWEN = FIXTURES / "qwen35"
SEED, N_TRAIN, N_DEV = 11, 40, 8
KEY = "qwen3.5-9b"


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def built_pair(guard, tmp_path_factory):
    kw = dict(seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, guard=guard, vdem_manifest=VDEM_MANIFEST,
              templates_dir=GEMMA, qwen_templates_dir=QWEN)
    base = tmp_path_factory.mktemp("qwen-base")
    both = tmp_path_factory.mktemp("qwen-both")
    build(MANIFEST, base, formats=("json-tools/1", g4.FORMAT), **kw)
    res = build(MANIFEST, both, formats=("json-tools/1", g4.FORMAT, q.FORMAT), **kw)
    return base, both, res


def test_format_writes_rows_whose_spans_ids_and_licences_match(built_pair):
    _, both, res = built_pair
    assert res["qwen_refusals"] == []
    sha = q.pinned(KEY, "chat_template.jinja")["sha256"]
    assert q.load_tokenizer(QWEN, KEY) is None
    assert any("not measured" in line and "tokenizer" in line for line in qwen_report_lines(res["qwen_tokens"]))
    for name in SPLITS:
        neutral = _read(both / f"{name}.jsonl")
        rows = _read(both / f"{name}.{q.FORMAT}.jsonl")
        assert [r["id"] for r in rows] == [it["id"] for it in neutral]
        assert [r["licences"] for r in rows] == [it["licences"] for it in neutral]
        for it, r in zip(neutral, rows):
            assert r["format"] == q.FORMAT and r["split"] == it.get("split", name)
            assert r["family"] == it["family"] and r["style"] == it["style"] and r["lang"] == it["lang"]
            assert r["expect"] == it["expect"] and r["item_sources"] == it["sources"]
            text = r["text"]
            assert r["assistant_spans"]
            for a, b in r["assistant_spans"]:
                assert text[a:b].endswith("<|im_end|>")
                before = text[:a]
                assert before.endswith(q.EMPTY_THINK) or before.rstrip("\n").endswith("</tool_response>")
            assert "tokens" not in r
        prov = json.loads((both / f"{name}.{q.FORMAT}.jsonl.provenance.json").read_text(encoding="utf-8"))
        assert prov["generator_render"] == "training/clara_train/qwen35.py"
        assert prov["templates"][KEY]["files"]["chat_template.jinja"] == sha
        assert rows[0]["template_sha256"][KEY] == sha
    assert res["qwen_tokens"][KEY] is None


def test_json_tools_and_gemma_outputs_stay_byte_identical(built_pair):
    base, both, _ = built_pair
    names = sorted(p.name for p in base.iterdir())
    assert names and not any(q.FORMAT in n for n in names)
    for name in names:
        assert (base / name).read_bytes() == (both / name).read_bytes(), name


def test_missing_pinned_files_are_refused(guard, tmp_path):
    with pytest.raises(BuildError, match="make templates"):
        build(MANIFEST, tmp_path / "o", seed=SEED, n_train=4, n_dev=2, guard=guard,
              formats=(q.FORMAT,), qwen_templates_dir=tmp_path / "none")


class _Ids:
    """One id per character, the shape `encode` / `encode_batch` return."""

    def __init__(self, text: str):
        self.ids = list(range(len(text)))
        self.offsets = [(i, i + 1) for i in self.ids]


class _CharTok:
    def encode(self, text, add_special_tokens=False):
        return _Ids(text)

    def encode_batch(self, texts, add_special_tokens=False):
        return [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]


def test_token_report_runs_without_the_tokenizer_file(guard, tmp_path, monkeypatch):
    monkeypatch.setattr("clara_train.build.q35.load_tokenizer", lambda directory, key: _CharTok())
    out = tmp_path / "o"
    res = build(MANIFEST, out, seed=SEED, n_train=6, n_dev=2, guard=guard, vdem_manifest=VDEM_MANIFEST,
                formats=("json-tools/1", q.FORMAT), qwen_templates_dir=QWEN)
    rep = res["qwen_tokens"][KEY]
    assert rep is not None and rep["splits"]["train"]["items"] > 0
    assert set(rep["system_and_tools"]) == {"signature/scope", "signature/full", "schema/scope", "schema/full"}
    assert all(n > 0 for n in rep["system_and_tools"].values())
    lines = qwen_report_lines(res["qwen_tokens"])
    assert any(line.startswith(f"{KEY}:") and "tokens" in line for line in lines)
    assert all("not measured" not in line for line in lines)
    assert (out / f"train.{q.FORMAT}.jsonl").is_file()


def test_a_template_refusal_is_counted_and_listed(guard, tmp_path, monkeypatch):
    real = q.render
    hit = []

    def wrapped(item, *a, **k):
        if not hit:
            hit.append(item["id"])
            raise q.TemplateRefusal(f"{item['id']}: lost")
        return real(item, *a, **k)

    monkeypatch.setattr(q, "render", wrapped)
    out = tmp_path / "o"
    with pytest.raises(BuildError, match="1 refusal") as ei:
        build(MANIFEST, out, seed=SEED, n_train=6, n_dev=2, guard=guard, vdem_manifest=VDEM_MANIFEST,
              formats=("json-tools/1", q.FORMAT), qwen_templates_dir=QWEN)
    assert hit[0] in str(ei.value)
    assert not (out / f"train.{q.FORMAT}.jsonl").exists()
