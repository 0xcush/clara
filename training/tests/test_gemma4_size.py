"""The gemma4-it rows the governance SFT jobs read: labels carried from the neutral item, the signature
declarations, the system turn's size and the share of items over the jobs' max_seq_len."""

import json
from pathlib import Path

import pytest

from clara_train import build as build_mod
from clara_train import gates, vdem
from clara_train import gemma4 as g4
from clara_train.build import NATIVE_LABELS, NATIVE_MAX_SEQ, SPLITS, BuildError, build, native_labels, system_prompt
from clara_train.data import SOURCE_SPDX
from clara_train.tools import schemas

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST, VDEM_MANIFEST = FIXTURES / "manifest.json", FIXTURES / "vdem" / "manifest.json"
TEMPLATES = FIXTURES / "gemma4-it"
OUT_TEMPLATES = Path(__file__).resolve().parent.parent / "out" / "gemma4-it"
SCOPE = json.loads((Path(__file__).parent.parent / "sources" / "scope_gov_v0.json").read_text(encoding="utf-8"))
KEYS = g4.model_keys()
E4B = "gemma-4-E4B-it"
MAX_SYSTEM_TOKENS = 1000
MAX_OVER_SHARE = 0.01


def _tokenizer(key):
    p = OUT_TEMPLATES / key / "tokenizer.json"
    if not p.is_file():
        pytest.skip(f"Gemma 4 instruct tokenizer absent: {p} (run `make templates`)")
    tk = g4.load_tokenizer(OUT_TEMPLATES, key)
    if tk is None:
        pytest.skip("the tokenizers package is not installed")
    return tk


@pytest.fixture(scope="module")
def templates():
    return {t.key: t for t in g4.load_templates(TEMPLATES)}


def _read(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def native(guard, tmp_path_factory):
    out = tmp_path_factory.mktemp("native-size")
    build(MANIFEST, out, seed=11, n_train=120, n_dev=20, guard=guard, vdem_manifest=VDEM_MANIFEST,
          formats=("json-tools/1", g4.FORMAT), templates_dir=TEMPLATES)
    return {n: (_read(out / f"{n}.jsonl"), _read(out / f"{n}.{g4.FORMAT}.jsonl")) for n in SPLITS}, out


@pytest.fixture(scope="module")
def native_wb(guard, tmp_path_factory):
    out = tmp_path_factory.mktemp("native-size-wb")
    build(MANIFEST, out, seed=11, n_train=60, n_dev=10, guard=guard, sources=("wb",),
          formats=("json-tools/1", g4.FORMAT), templates_dir=TEMPLATES)
    return out


def test_every_native_row_carries_its_items_labels(native):
    """family, style, lang and expect as the item has them; item_sources the item's own; sources and licences
    widened by what the system turn names."""
    splits, _ = native
    for name, (neutral, rows) in splits.items():
        assert [r["id"] for r in rows] == [it["id"] for it in neutral]
        for it, r in zip(neutral, rows):
            assert {k: r[k] for k in ("family", "style", "lang", "expect")} == \
                {k: it[k] for k in ("family", "style", "lang", "expect")}, r["id"]
            assert r["item_sources"] == it["sources"], r["id"]
            assert r["sources"] == ["wb", "vdem"] and set(it["sources"]) <= set(r["sources"]), r["id"]
            assert r["licences"] == ["CC-BY-4.0", "CC-BY-SA-4.0"] == it["licences"], r["id"]
            assert set(it["item_licences"]) <= set(r["licences"]), r["id"]


def test_no_native_row_has_empty_licences(native, native_wb):
    rows = [r for _, (_, rs) in native[0].items() for r in rs]
    rows += [r for n in SPLITS for r in _read(native_wb / f"{n}.{g4.FORMAT}.jsonl")]
    assert rows and all(r["licences"] and r["sources"] for r in rows)


def test_no_neutral_item_has_empty_licences(native, native_wb):
    items = [it for _, (neutral, _) in native[0].items() for it in neutral]
    wb = [it for n in SPLITS for it in _read(native_wb / f"{n}.jsonl")]
    assert items and wb
    assert all(it["licences"] == ["CC-BY-4.0", "CC-BY-SA-4.0"] for it in items)
    assert all(it["licences"] == ["CC-BY-4.0"] for it in wb)
    # The fixture must hold items that cite no cell, or the test proves nothing about them.
    assert any(not it["item_licences"] for it in items) and any(not it["item_licences"] for it in wb)


def test_item_licences_are_the_items_own(native):
    """item_licences is what licences was before the system turn's sources joined it: the SPDX ids of the sources
    of the item's own cells and calls."""
    items = [it for _, (neutral, _) in native[0].items() for it in neutral]
    citing = [it for it in items if gates.item_cells(it)]
    assert citing
    for it in items:
        own = [SOURCE_SPDX[x] for x in gates.item_sources(it)]
        assert it["item_licences"] == own and it["sources"] == gates.item_sources(it), it["id"]
    assert all(it["item_licences"] for it in citing)
    assert {tuple(it["item_licences"]) for it in citing} >= {("CC-BY-4.0",), ("CC-BY-SA-4.0",)}


def test_empty_licences_stop_the_build(guard, tmp_path, monkeypatch):
    monkeypatch.setattr(build_mod, "text_licences", lambda *a: [])
    with pytest.raises(BuildError, match="no licence"):
        build(MANIFEST, tmp_path, seed=11, n_train=20, n_dev=10, guard=guard, sources=("wb",))


def _old_labels(item):
    """Builder.item as it labelled items before `licences` took the system turn's sources: the item's own."""
    def wrapped(self, *a, **k):
        it = item(self, *a, **k)
        if it is not None:
            it["licences"] = it.pop("item_licences")
        return it
    return wrapped


@pytest.mark.parametrize("sources", [("wb",), ("wb", "vdem")])
def test_native_rows_are_byte_identical_to_the_own_licence_labels(guard, tmp_path, monkeypatch, sources):
    kw = dict(seed=11, n_train=60, n_dev=10, guard=guard, sources=sources, formats=("json-tools/1", g4.FORMAT),
              templates_dir=TEMPLATES, vdem_manifest=VDEM_MANIFEST if "vdem" in sources else None)
    build(MANIFEST, tmp_path / "new", **kw)
    with monkeypatch.context() as m:
        m.setattr(build_mod.Builder, "item", _old_labels(build_mod.Builder.item))
        build(MANIFEST, tmp_path / "old", **kw)
    old = [it for n in SPLITS for it in _read(tmp_path / "old" / f"{n}.jsonl")]
    assert any(not it["licences"] for it in old) and all("item_licences" not in it for it in old)
    for n in SPLITS:
        f = f"{n}.{g4.FORMAT}.jsonl"
        assert (tmp_path / "new" / f).read_bytes() == (tmp_path / "old" / f).read_bytes(), n


def test_wb_build_carries_no_share_alike_licence(native_wb):
    for n in SPLITS:
        data = (native_wb / f"{n}.{g4.FORMAT}.jsonl").read_text(encoding="utf-8")
        assert "CC-BY-SA" not in data and "vdem" not in data, n
        for r in _read(native_wb / f"{n}.{g4.FORMAT}.jsonl"):
            assert r["licences"] == ["CC-BY-4.0"] and r["sources"] == ["wb"], r["id"]
        prov = json.loads((native_wb / f"{n}.{g4.FORMAT}.jsonl.provenance.json").read_text(encoding="utf-8"))
        assert prov["share_alike"] is None and "CC-BY-SA" not in json.dumps(prov), n


def test_clarify_item_and_row_carry_the_system_turns_licences(native, native_wb):
    splits, _ = native
    rows = [(it, r) for _, (neutral, rs) in splits.items() for it, r in zip(neutral, rs) if it["family"] == "clarify"]
    assert rows
    for it, r in rows:
        assert it["item_licences"] == [] and it["sources"] == [] and r["item_sources"] == []
        assert it["licences"] == r["licences"] == ["CC-BY-4.0", "CC-BY-SA-4.0"] and r["sources"] == ["wb", "vdem"]
        assert "V-Dem" in r["text"] and "World Bank" in r["text"]
    wb = [it for n in SPLITS for it in _read(native_wb / f"{n}.jsonl") if it["family"] == "clarify"]
    assert wb and all(it["licences"] == ["CC-BY-4.0"] and it["item_licences"] == [] for it in wb)


def test_build_writes_signature_declarations_by_default(native):
    splits, out = native
    prov = json.loads((out / f"train.{g4.FORMAT}.jsonl.provenance.json").read_text(encoding="utf-8"))
    assert prov["tool_decls"] == "signature" and prov["tool_enums"] == "scope"
    text = splits["train"][1][0]["text"]
    assert "parameters:{" not in text and "\n" + g4.NOTE_HEAD in text


@pytest.mark.parametrize("missing", NATIVE_LABELS)
def test_item_without_a_label_is_refused(native, missing):
    it = dict(native[0]["train"][0][0])
    del it[missing]
    with pytest.raises(BuildError, match=missing):
        native_labels(it, it["messages"][0]["content"], ("wb", "vdem"))


def test_item_with_another_system_turn_is_refused(native):
    it = native[0]["train"][0][0]
    with pytest.raises(BuildError, match="system turn"):
        native_labels(it, "S.", ("wb", "vdem"))


def _keys(schema):
    for k, v in (schema.get("properties") or {}).items():
        yield k
        yield from _keys(v)
    if isinstance(schema.get("items"), dict):
        yield from _keys(schema["items"])
    for alt in schema.get("oneOf") or ():
        yield from _keys(alt)


@pytest.mark.parametrize("enums", g4.ENUMS)
def test_signatures_name_every_argument_and_keep_the_tool_set(tool_schemas, snap, enums):
    decls = g4.tool_list(tool_schemas, enums, "signature")
    assert [d["function"]["name"] for d in decls] == [t["name"] for t in tool_schemas]
    for d, t in zip(decls, tool_schemas):
        desc = d["function"]["description"]
        assert "parameters" not in d["function"] and "\n" not in desc
        assert desc.endswith("): " + t["description"])
        for k in set(_keys(t["parameters"])) - {"comment"}:
            assert any(desc.count(k + c) for c in (":", "?", ",", ")", "[")), (t["name"], k)
    code = snap.countries[0]
    assert (f"{code}|" in json.dumps(decls)) == (enums == "full")
    assert ("codes above" in decls.note) == (enums == "scope") and "decimal string" in decls.note


def test_signature_and_schema_renders_differ_only_in_the_system_turn(items, tool_schemas, templates):
    """The declarations live in the system turn; every call, response and answer after it, and so every span's
    text, is the same under both styles."""
    sig, sch = g4.tool_list(tool_schemas, decls="signature"), g4.tool_list(tool_schemas, decls="schema")
    for it in items[::3]:
        a, b = (g4.render(it, tool_schemas, templates[E4B], d) for d in (sig, sch))
        ea, eb = a["text"].index("<turn|>") + 7, b["text"].index("<turn|>") + 7
        assert a["text"][ea:] == b["text"][eb:], it["id"]
        assert [a["text"][x:y] for x, y in a["assistant_spans"]] == [b["text"][x:y] for x, y in b["assistant_spans"]]
        assert g4.generation_drift(it, tool_schemas, templates[E4B], decls="signature") == []


@pytest.mark.parametrize("sources", ["wb", "wb,vdem"])
def test_shipped_system_turn_is_at_most_1000_e4b_tokens(templates, sources):
    tk = _tokenizer(E4B)
    series = list(SCOPE["series"]) + (list(vdem.SERIES_ORDER) if "vdem" in sources else [])
    sch = schemas(SCOPE["countries"], series)
    head = g4.system_and_tools(system_prompt(SCOPE["countries"], series, SCOPE["years"]), sch, templates[E4B],
                               "scope", "signature")
    n = len(tk.encode(head, add_special_tokens=False).ids)
    assert n <= MAX_SYSTEM_TOKENS, n


@pytest.mark.parametrize("key", KEYS)
def test_at_most_one_percent_of_train_and_dev_exceed_max_seq(native, key):
    tk = _tokenizer(key)
    for name in ("train", "dev"):
        rows = native[0][name][1]
        over = sum(c["total"] > NATIVE_MAX_SEQ for c in g4.token_counts(tk, rows))
        assert over <= MAX_OVER_SHARE * len(rows), (name, over, len(rows))
