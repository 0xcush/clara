import json
from pathlib import Path

import pytest

from clara_train import tokens as tok
from clara_train import vdem
from clara_train.build import system_prompt
from clara_train.render import PROMPT_OMIT, model_view, render_item, system_text
from clara_train.tools import schemas

SCOPE = json.loads((Path(__file__).parent.parent / "sources" / "scope_gov_v0.json").read_text(encoding="utf-8"))
# 598 tokens with four tools; the Futuros tools and the clarify and default rules add about 250, the V-Dem indices
# about 110 (817 for --sources wb, 931 for wb,vdem on 2026-11-08, E4B-it tokenizer).
MAX_PROMPT_TOKENS = 1000


@pytest.fixture(scope="module", params=["wb", "wb,vdem"])
def shipped(request):
    """System prompt plus tools for the shipped scope (33 countries, 15 or 22 series, 2000-2023)."""
    series = list(SCOPE["series"]) + (list(vdem.SERIES_ORDER) if "vdem" in request.param else [])
    sch = schemas(SCOPE["countries"], series)
    return system_text(system_prompt(SCOPE["countries"], series, SCOPE["years"]), sch), sch, series


def _keys(schema, path=""):
    """Every property name in a JSON schema, nested objects and array items included, with its path."""
    for k, v in (schema.get("properties") or {}).items():
        yield f"{path}{k}", k
        yield from _keys(v, f"{path}{k}.")
    if isinstance(schema.get("items"), dict):
        yield from _keys(schema["items"], path)
    for alt in schema.get("oneOf") or ():
        yield from _keys(alt, path)


def test_prompt_names_every_tool_argument_country_and_series(shipped):
    text, sch, series = shipped
    lines = text.split("\n")
    for t in sch:
        line = next((x for x in lines if x.startswith(t["name"] + "(")), None)
        assert line is not None, t["name"]
        for path, key in _keys(t["parameters"]):
            if key in PROMPT_OMIT:
                continue
            assert f"{key}:" in line or f"{key}?:" in line or f"{key}," in line or f"{key})" in line, (t["name"],
                                                                                                         path)
    for c in SCOPE["countries"]:
        assert f" {c}" in text, c
    for s in series:
        assert f"{s} " in text, s
    assert "TOOLS:" not in text and '"parameters"' not in text
    assert ("V-Dem" in text) == any(vdem.is_vdem(s) for s in series)


def test_prompt_is_at_most_1000_gemma4_tokens(shipped):
    reason = tok.absent_reason()
    if reason:
        pytest.skip(f"Gemma 4 tokenizer unavailable: {reason}")
    n = tok.count(tok.load(), shipped[0])
    assert n <= MAX_PROMPT_TOKENS, n


def test_rendered_items_carry_the_compact_prompt(items, tool_schemas, snap):
    want = system_text(system_prompt(snap.countries, snap.series, snap.years, snap.sources), tool_schemas)
    for it in items[::11]:
        r = render_item(it, tool_schemas)
        assert r["format"] == "clara.train.json-tools/1"
        assert r["messages"][0]["content"] == want


def test_model_view_keeps_every_cited_id_and_value(items):
    def ids(o):
        if isinstance(o, dict):
            got = [c["id"] for c in o.get("cite") or []]
            return got + [i for v in o.values() for i in ids(v)]
        return [i for v in o for i in ids(v)] if isinstance(o, list) else []

    def values(o, drop):
        if isinstance(o, dict):
            return [x for k, v in sorted(o.items()) if k not in drop for x in values(v, drop)]
        return [x for v in o for x in values(v, drop)] if isinstance(o, list) else [o]

    dropped = {"chunk", "span", "leaf_hash", "certificate_sha256", "input_sha256", "output_sha256"}
    seen = 0
    for it in items:
        for m in it["messages"]:
            if m["role"] != "tool":
                continue
            raw = json.loads(m["content"])
            view = model_view(raw)
            assert ids(view) == ids(raw)
            assert values(view, set()) == values(raw, dropped)
            assert not dropped & set(json.dumps(view).replace('"', " ").split())
            seen += 1
    assert seen > 100
