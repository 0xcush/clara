"""Re-form an existing build's `appraise_projects` and `fiscal_scenarios` calls and re-render its outputs.

    python -m clara_train.reform --in <build dir> --out <dir> [--appraisal-form flows|lists]
        [--fiscal-form units|core] [render flags]

gov-sft-v3 is gov-sft-v2 with only the appraisal tool calls and the `appraise_projects` declaration changed, so a
model trained on it pairs item for item with the v2 results. A fresh build cannot give that: the builder has gained
families since v2 that change the item draw. This reads the build's json splits, rewrites every `appraise_projects`
document into the requested form (APPRAISAL.md) and writes what the build writes for those items: the json splits,
`tools.json`, `registry.json` (copied), `*.rendered.jsonl`, `*.gemma4-it*.jsonl`, `*.qwen35-it*.jsonl` and a
provenance note per file. Rendering is build.py's own (render_item, native_rows, qwen_rows); nothing else in an item
changes: the core runs the expanded document, which is the same in either form, so tool results and certificates
stay byte for byte.

lists -> flows reads each per-year project as capital years, then one constant benefit and cost to the last year,
and refuses a project of any other shape. flows -> lists is `tools.expand_appraisal`. Either way every rewritten call
must expand to exactly the document it replaced.

gov-sft-v4 is gov-sft-v3 with the `fiscal_scenarios` calls and declaration in the unit-named form (FISCAL.md).
core -> units renames each field to its unit-named key, multiplying a rate by 100 exactly; units -> core is
`tools.expand_fiscal`. Each form defaults to the input's, so a call of the other tool is left as it is.
"""

import argparse
import json
import shlex
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from clara_evals.canonical import sha256_hex

from . import build as B
from . import gemma4 as g4
from . import qwen35 as q35
from .render import render_item
from clara_core.canonical import fraction_str

from .tools import (APPRAISAL_FORMS, FISCAL_FORMS, FISCAL_UNIT_KEYS, VERTICAL_TOOL, ToolError, expand_appraisal,
                    expand_fiscal, schemas, validate)

TOOL = "appraise_projects"
FISCAL_TOOL = "fiscal_scenarios"
GENERATOR = "training/clara_train/reform.py"


class ReformError(Exception):
    pass


# --- one project, one document -------------------------------------------------------------------------------------


def _is_zero(v) -> bool:
    try:
        return Fraction(v) == 0
    except (TypeError, ValueError, ZeroDivisionError):
        return False


def to_flows(p: dict, where: str) -> dict:
    """A per-year project in the flows form: capital is every cost before the first year with a nonzero benefit,
    then one benefit and one cost from that year to the last. Anything else is refused, and the result must
    expand back to `p` string for string."""
    if isinstance(p, dict) and set(p) == {"id", "capital", "annual"}:
        return p
    if not isinstance(p, dict) or set(p) != {"id", "benefits", "costs"}:
        got = sorted(p) if isinstance(p, dict) else type(p).__name__
        raise ReformError(f"{where}: expected id, benefits and costs, got {got}")
    b, c = p["benefits"], p["costs"]
    if not isinstance(b, list) or not isinstance(c, list) or not b or len(b) != len(c):
        raise ReformError(f"{where}: benefits and costs must be non-empty lists of one length")
    start = next((y for y, v in enumerate(b) if not _is_zero(v)), None)
    if start is None:
        raise ReformError(f"{where}: no year with a nonzero benefit")
    if start == 0:
        raise ReformError(f"{where}: a benefit in year 0 leaves no capital year")
    ben, cost = b[start], c[start]
    for y in range(start, len(b)):
        if b[y] != ben or c[y] != cost:
            raise ReformError(f"{where}: year {y} has benefit {b[y]!r} and cost {c[y]!r}, not the constant "
                              f"{ben!r} and {cost!r} from year {start}")
    flows = {"id": p["id"], "capital": list(c[:start]),
             "annual": {"from": start, "to": len(b) - 1, "benefit": ben, "cost": cost}}
    try:
        back = expand_appraisal({"projects": [flows]})["projects"][0]
    except ToolError as e:
        raise ReformError(f"{where}: {e}") from None
    if back != p:
        raise ReformError(f"{where}: the flows form expands to {back}, not the per-year lists it replaces")
    return flows


def reform_document(doc: dict, form: str, where: str) -> dict:
    """The call document in `form`; every key but the projects unchanged. The result expands to what `doc`
    expands to."""
    if form not in APPRAISAL_FORMS:
        raise ReformError(f"unknown appraisal form {form!r}; known: {', '.join(APPRAISAL_FORMS)}")
    if not isinstance(doc, dict) or not isinstance(doc.get("projects"), list):
        raise ReformError(f"{where}: no projects list")
    try:
        before = expand_appraisal(doc)
    except ToolError as e:
        raise ReformError(f"{where}: {e}") from None
    if form == "lists":
        out = before
    else:
        out = dict(doc, projects=[to_flows(p, f"{where}.projects[{i}]") for i, p in enumerate(doc["projects"])])
    if expand_appraisal(out) != before:
        raise ReformError(f"{where}: the rewritten document does not expand to the original")
    return out


def to_units(doc: dict, where: str) -> dict:
    """A core-form fiscal document in the unit-named form: each key renamed in place, a rate times 100 exactly,
    a percent-of-GDP value kept as given. The result must expand back to `doc` string for string."""
    if not isinstance(doc, dict):
        raise ReformError(f"{where}: expected a document object")
    out = dict(doc)
    for kind, units in FISCAL_UNIT_KEYS.items():
        back = {c: (k, div) for k, (c, div) in units.items()}

        def conv(obj, at):
            if not isinstance(obj, dict):
                raise ReformError(f"{at}: expected an object")
            row = {}
            for key, v in obj.items():
                if key not in back:
                    row[key] = v
                    continue
                name, div = back[key]
                try:
                    q = Fraction(v)
                except (TypeError, ValueError, ZeroDivisionError):
                    raise ReformError(f"{at}.{key}: expected a decimal or p/q string, got {v!r}") from None
                row[name] = v if div == 1 else fraction_str(q * div)
            return row

        if kind == "years":
            if not isinstance(doc.get("years"), list):
                raise ReformError(f"{where}: no years list")
            out["years"] = [conv(r, f"{where}.years[{i}]") for i, r in enumerate(doc["years"])]
        else:
            out[kind] = conv(doc.get(kind), f"{where}.{kind}")
    try:
        again = expand_fiscal(out)
    except ToolError as e:
        raise ReformError(f"{where}: {e}") from None
    if again != doc:
        raise ReformError(f"{where}: the unit-named form expands to {again}, not the document it replaces")
    return out


def reform_fiscal(doc: dict, form: str, where: str) -> dict:
    """The `fiscal_scenarios` document in `form`; it expands to what `doc` expands to."""
    if form not in FISCAL_FORMS:
        raise ReformError(f"unknown fiscal form {form!r}; known: {', '.join(FISCAL_FORMS)}")
    try:
        before = expand_fiscal(doc)
    except ToolError as e:
        raise ReformError(f"{where}: {e}") from None
    out = before if form == "core" else to_units(before, where)
    if expand_fiscal(out) != before:
        raise ReformError(f"{where}: the rewritten document does not expand to the original")
    return out


def _calls(calls: list, rewrite: dict, where: str, decl: list, seen: dict) -> list:
    """`calls` with each call of a tool in `rewrite` ({tool: document -> document}) rewritten and validated."""
    out = []
    for k, call in enumerate(calls):
        name = call.get("name")
        if name not in rewrite:
            out.append(call)
            continue
        args = call["arguments"]
        if set(args) != {"document"}:
            raise ReformError(f"{where}[{k}]: arguments {sorted(args)}, expected document only")
        new = dict(call, arguments=dict(args, document=rewrite[name](args["document"], f"{where}[{k}]")))
        try:
            validate(decl, name, new["arguments"])
        except ToolError as e:
            raise ReformError(f"{where}[{k}]: {e}") from None
        seen.setdefault(name, []).append(new["arguments"])
        out.append(new)
    return out


def reform_item(it: dict, form: str | None, decl: list, fiscal_form: str | None = None) -> tuple[dict, dict]:
    """The item with each `appraise_projects` call (when `form` is given) and each `fiscal_scenarios` call (when
    `fiscal_form` is) in `plan` and in the assistant turns rewritten and checked against the declaration `decl`;
    the number of calls rewritten per tool. Errors name the item."""
    iid = it.get("id", "?")
    rewrite = {}
    if form is not None:
        rewrite[TOOL] = lambda doc, at: reform_document(doc, form, at)
    if fiscal_form is not None:
        rewrite[FISCAL_TOOL] = lambda doc, at: reform_fiscal(doc, fiscal_form, at)
    in_plan, in_msgs = {}, {}
    plan = _calls(it.get("plan") or [], rewrite, f"{iid}: plan", decl, in_plan)
    msgs = []
    for j, m in enumerate(it["messages"]):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            m = dict(m, tool_calls=_calls(m["tool_calls"], rewrite, f"{iid}: messages[{j}].tool_calls", decl,
                                          in_msgs))
        msgs.append(m)
    for tool in rewrite:
        if in_plan.get(tool, []) != in_msgs.get(tool, []):
            raise ReformError(f"{iid}: plan and messages disagree on the {tool} calls")
    out = dict(it, messages=msgs)
    if "plan" in it:
        out["plan"] = plan
    return out, {tool: len(in_msgs.get(tool, [])) for tool in rewrite}


# --- the input build -----------------------------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _prov(path: Path) -> dict:
    p = path.with_name(path.name + ".provenance.json")
    if not p.exists():
        raise ReformError(f"{p}: missing; the build writes one per file")
    return json.loads(p.read_text(encoding="utf-8"))


def _tools_bytes(tool_schemas: list) -> bytes:
    # build.py writes tools.json this way
    return (json.dumps(tool_schemas, sort_keys=True, ensure_ascii=False, indent=1) + "\n").encode()


def _enum(tools: list, prop: str) -> list:
    t = next((t for t in tools if t["name"] == "get_indicator"), None)
    if t is None:
        raise ReformError("tools.json: no get_indicator, so the scope's countries and series are unknown")
    return t["parameters"]["properties"][prop]["enum"]


def read_build(src: Path) -> dict:
    """Splits, provenance, verticals, forms, scope and system turn of a build directory, each checked against the
    others: the verticals in every split's provenance agree with each other and with tools.json, and tools.json is
    what this code declares for that scope in the build's appraisal and fiscal forms."""
    splits, provs = {}, {}
    for name in B.SPLITS:
        path = src / f"{name}.jsonl"
        if not path.exists():
            raise ReformError(f"{path}: missing")
        splits[name] = _read_jsonl(path)
        provs[name] = _prov(path)
    tools_path = src / "tools.json"
    if not tools_path.exists():
        raise ReformError(f"{tools_path}: missing")
    tools_raw = tools_path.read_bytes()
    tools = json.loads(tools_raw)
    from_tools = B._ordered(v for v, t in VERTICAL_TOOL.items() if any(x["name"] == t for x in tools))
    named = {tuple(p.get("verticals", ())) for p in provs.values()}
    if len(named) != 1:
        raise ReformError(f"{src}: the splits' provenance name different verticals {sorted(named)}")
    verticals = B._ordered(named.pop())
    if verticals != from_tools:
        raise ReformError(f"{src}: provenance names verticals {list(verticals)}, tools.json declares "
                          f"{list(from_tools)}; the verticals cannot be determined")
    if not {"appraisal", "fiscal"} & set(verticals):
        raise ReformError(f"{src}: built without the appraisal and fiscal verticals (verticals {list(verticals)}), "
                          "nothing to reform")
    forms = {p.get("appraisal_form", "lists") for p in provs.values()}
    if len(forms) != 1:
        raise ReformError(f"{src}: the splits' provenance name different appraisal forms {sorted(forms)}")
    in_form = forms.pop()
    fiscal_forms = {p.get("fiscal_form", "core") for p in provs.values()}
    if len(fiscal_forms) != 1:
        raise ReformError(f"{src}: the splits' provenance name different fiscal forms {sorted(fiscal_forms)}")
    in_fiscal = fiscal_forms.pop()
    sources = {tuple(p["sources"]) for p in provs.values()}
    if len(sources) != 1:
        raise ReformError(f"{src}: the splits' provenance name different sources {sorted(sources)}")
    countries, series = _enum(tools, "country"), _enum(tools, "series")
    if _tools_bytes(schemas(countries, series, verticals, in_form, in_fiscal)) != tools_raw:
        raise ReformError(f"{tools_path}: not what tools.schemas declares for this scope, verticals "
                          f"{list(verticals)}, form {in_form} and fiscal form {in_fiscal}; the tool code has moved "
                          "since the build")
    heads = [it["messages"][0] if it.get("messages") else None for rows in splits.values() for it in rows]
    systems = {h["content"] for h in heads if h and h.get("role") == "system"}
    if len(systems) != 1 or not all(h and h.get("role") == "system" for h in heads):
        raise ReformError(f"{src}: the items do not share one system turn")
    return {"splits": splits, "provenance": provs, "verticals": verticals, "form": in_form,
            "fiscal_form": in_fiscal,
            "countries": countries, "series": series, "sources": sources.pop(), "system": systems.pop(),
            "tools_raw": tools_raw}


def _formats_in(src: Path) -> tuple:
    found = ["json-tools/1"]
    for f in (g4.FORMAT, q35.FORMAT):
        if any(src.glob(f"train.{f}*.jsonl")):
            found.append(f)
    return tuple(found)


def _native_flags(src: Path) -> tuple[str | None, str | None]:
    """tool_enums and tool_decls of the input's native rows, if it has any and they agree."""
    seen = set()
    for f in (g4.FORMAT, q35.FORMAT):
        for p in src.glob(f"*.{f}*.jsonl.provenance.json"):
            d = json.loads(p.read_text(encoding="utf-8"))
            seen.add((d.get("tool_enums"), d.get("tool_decls")))
    if len(seen) > 1:
        raise ReformError(f"{src}: native rows were rendered with different declarations {sorted(seen)}")
    return seen.pop() if seen else (None, None)


def input_hashes(src: Path) -> dict:
    return {p.name: sha256_hex(p.read_bytes()) for p in sorted(src.iterdir()) if p.is_file()}


# --- argument key order ------------------------------------------------------------------------------------------
# The json splits are written with sorted keys, but qwen35-it rows print each call's arguments in the builder's
# insertion order, nested documents included. That order survives only in the input's own qwen35-it text, so it is
# read back from there (qwen35.parse_call) before anything is rendered.


def _native_files(src: Path, fmt: str, name: str) -> dict:
    """{model key or None (one file shared by every model): path} of `fmt` rows for split `name`."""
    out = {}
    shared = src / f"{name}.{fmt}.jsonl"
    if shared.exists():
        out[None] = shared
    for p in sorted(src.glob(f"{name}.{fmt}.*.jsonl")):
        out[p.name[len(f"{name}.{fmt}."):-len(".jsonl")]] = p
    return out


def _ordered_like(value, shape, where: str):
    """`value` with every mapping's keys in `shape`'s order; anything else in `shape` must equal `value`."""
    if isinstance(value, dict):
        if not isinstance(shape, dict) or set(shape) != set(value):
            raise ReformError(f"{where}: qwen35-it row has {shape!r}, the json split {value!r}")
        return {k: _ordered_like(value[k], shape[k], f"{where}.{k}") for k in shape}
    if isinstance(value, list):
        if not isinstance(shape, list) or len(shape) != len(value):
            raise ReformError(f"{where}: qwen35-it row has {shape!r}, the json split {value!r}")
        return [_ordered_like(v, x, f"{where}[{i}]") for i, (v, x) in enumerate(zip(value, shape))]
    return value


def with_call_order(it: dict, row: dict) -> dict:
    """The item with each assistant call's arguments in the key order its qwen35-it row prints them."""
    iid = it["id"]
    if row.get("id") != iid:
        raise ReformError(f"{iid}: qwen35-it row is {row.get('id')!r}")
    turns = [m for m in it["messages"] if m["role"] == "assistant"]
    spans = row["assistant_spans"]
    if len(turns) != len(spans):
        raise ReformError(f"{iid}: {len(turns)} assistant turns, {len(spans)} qwen35-it spans")
    order = {}
    for m, (start, _) in zip(turns, spans):
        j = start
        for c in m.get("tool_calls") or []:
            try:
                name, args, j = q35.parse_call(row["text"], j)
            except ValueError as e:
                raise ReformError(f"{iid}: call {c['id']} does not parse from its qwen35-it row ({e})") from None
            if name != c["name"]:
                raise ReformError(f"{iid}: call {c['id']} is {c['name']}, its qwen35-it row has {name}")
            order[c["id"]] = _ordered_like(c["arguments"], args, f"{iid}: call {c['id']}")
    msgs = [dict(m, tool_calls=[dict(c, arguments=order[c["id"]]) for c in m["tool_calls"]])
            if m["role"] == "assistant" and m.get("tool_calls") else m for m in it["messages"]]
    by_call = [order[c["id"]] for m in it["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    plan = it.get("plan")
    if plan is not None:
        if [p["arguments"] for p in plan] != by_call:
            raise ReformError(f"{iid}: plan and messages disagree on the call arguments")
        plan = [dict(p, arguments=a) for p, a in zip(plan, by_call)]
        return dict(it, messages=msgs, plan=plan)
    return dict(it, messages=msgs)


def call_order(src: Path, splits: dict) -> dict | None:
    """The splits with argument key order read from the input's qwen35-it rows, or None without such rows."""
    out = {}
    for name in B.SPLITS:
        files = _native_files(src, q35.FORMAT, name)
        if not files:
            return None
        rows = _read_jsonl(next(iter(files.values())))
        if [r["id"] for r in rows] != [it["id"] for it in splits[name]]:
            raise ReformError(f"{src}: {name} qwen35-it rows are not the json split's items in order")
        out[name] = [with_call_order(it, r) for it, r in zip(splits[name], rows)]
    return out


def _check_native(src: Path, fmt: str, per: dict, same: bool) -> None:
    """Input rows of `fmt` against this code's rendering of the input items in the input's form: text and spans."""
    for name in B.SPLITS:
        for key, path in _native_files(src, fmt, name).items():
            if (key is None) != same or key is not None and key not in per[name]:
                raise ReformError(f"{path}: the templates given do not render the files the build wrote")
            got = per[name][key if key is not None else next(iter(per[name]))]
            want = _read_jsonl(path)
            if [(r["id"], r["text"], r["assistant_spans"]) for r in want] != \
                    [(r["id"], r["text"], r["assistant_spans"]) for r in got]:
                raise ReformError(f"{path}: {fmt} rendering of the input no longer gives the build's rows")


# --- writing -------------------------------------------------------------------------------------------------------


def _file_prov(base: dict, name: str, data: bytes, n: int, form: str, fiscal_form: str = "core") -> dict:
    """build.provenance() for this file: the split's note with this file's name, hash and count, and the forms
    recorded the way the build records the appraisal form (only when not the default, lists and core). The reform
    note is added on top."""
    p = {k: v for k, v in base.items() if k not in ("appraisal_form", "fiscal_form", "reform")}
    p.update(file=name, sha256=sha256_hex(data), items=n)
    if form != "lists":
        p["appraisal_form"] = form
    if fiscal_form != "core":
        p["fiscal_form"] = fiscal_form
    return p


def _write(out: Path, name: str, data: bytes, written: dict, prov: dict | None, note: dict) -> None:
    (out / name).write_bytes(data)
    written[name] = sha256_hex(data)
    if prov is not None:
        prov = dict(prov, reform=note)
        (out / f"{name}.provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n",
                                                     encoding="utf-8")


def reform(src: Path, out: Path, form: str | None = None, *, fiscal_form: str | None = None, formats=None,
           templates_dir: Path | None = None, qwen_templates_dir: Path | None = None,
           native_enums: str | None = None, native_decls: str | None = None, command: str | None = None) -> dict:
    """Write `src`'s items with their appraisal calls in `form` and their fiscal calls in `fiscal_form` to `out`,
    rendered as the build renders them. Each form defaults to the input's, and a tool whose form is not given keeps
    its calls as they are. `formats` defaults to the formats `src` holds, `native_enums` and `native_decls` to those
    of its native rows (else the build's defaults)."""
    if form is not None and form not in APPRAISAL_FORMS:
        raise ReformError(f"unknown appraisal form {form!r}; known: {', '.join(APPRAISAL_FORMS)}")
    if fiscal_form is not None and fiscal_form not in FISCAL_FORMS:
        raise ReformError(f"unknown fiscal form {fiscal_form!r}; known: {', '.join(FISCAL_FORMS)}")
    src, out = Path(src), Path(out)
    if out.resolve() == src.resolve():
        raise ReformError("--out is the input directory")
    formats = tuple(formats) if formats else _formats_in(src)
    if set(formats) - set(B.FORMATS):
        raise ReformError(f"unknown format(s) {sorted(set(formats) - set(B.FORMATS))}; "
                          f"known: {', '.join(B.FORMATS)}")
    in_enums, in_decls = _native_flags(src)
    enums = native_enums or in_enums or "scope"
    decls = native_decls or in_decls or "signature"
    templates = qwen_templates = None
    if g4.FORMAT in formats:
        templates_dir = Path(templates_dir or g4.DEFAULT_DIR)
        if (reason := g4.absent_reason(templates_dir)) is not None:
            raise ReformError(f"--format {g4.FORMAT}: {reason}")
        templates = g4.load_templates(templates_dir)
    if q35.FORMAT in formats:
        qwen_templates_dir = Path(qwen_templates_dir or q35.DEFAULT_DIR)
        if (reason := q35.absent_reason(qwen_templates_dir)) is not None:
            raise ReformError(f"--format {q35.FORMAT}: {reason}")
        qwen_templates = q35.load_templates(qwen_templates_dir)

    bld = read_build(src)
    items = call_order(src, bld["splits"])
    if items is None:
        if qwen_templates is not None:
            raise ReformError(f"{src}: no {q35.FORMAT} rows, and only they hold the order in which the build "
                              f"wrote each call's arguments, which {q35.FORMAT} text prints")
        items = bld["splits"]
    in_schemas = schemas(bld["countries"], bld["series"], bld["verticals"], bld["form"], bld["fiscal_form"])
    # What build.native_rows and qwen_rows read from a Builder: its tool_schemas and system prompt, and its
    # snapshot's sources. The system turn is the build's own (every item opens with it) and does not depend on form.
    in_scope = SimpleNamespace(tool_schemas=in_schemas, system=bld["system"],
                               snap=SimpleNamespace(sources=bld["sources"]))
    # The input's own rendering must come back from this code, or the output would differ in more than the form.
    for name in B.SPLITS:
        path = src / f"{name}.rendered.jsonl"
        if path.exists() and B.jsonl(render_item(it, in_schemas) for it in items[name]) != path.read_bytes():
            raise ReformError(f"{path}: render_item no longer gives the build's rendering")
    if templates is not None and in_enums is not None and any(_native_files(src, g4.FORMAT, "train")):
        per, same = B.native_rows(items, in_scope, templates, in_enums, in_decls)
        _check_native(src, g4.FORMAT, per, same)
        del per
    if qwen_templates is not None:
        per, same, refused = B.qwen_rows(items, in_scope, qwen_templates, in_enums, in_decls)
        if refused:
            raise ReformError(f"{src}: {q35.FORMAT} refuses input items:\n" + "\n".join(refused))
        _check_native(src, q35.FORMAT, per, same)
        del per

    given_form, given_fiscal = form, fiscal_form
    form = form or bld["form"]
    fiscal_form = fiscal_form or bld["fiscal_form"]
    tool_schemas = schemas(bld["countries"], bld["series"], bld["verticals"], form, fiscal_form)
    scope = SimpleNamespace(tool_schemas=tool_schemas, system=bld["system"],
                            snap=SimpleNamespace(sources=bld["sources"]))
    splits, calls = {}, {TOOL: 0, FISCAL_TOOL: 0}
    for name in B.SPLITS:
        rows = []
        for it in items[name]:
            new, k = reform_item(it, given_form, tool_schemas, given_fiscal)
            rows.append(new)
            for tool, n in k.items():
                calls[tool] += n
        splits[name] = rows

    note = {"generator": GENERATOR, "generator_commit": B.git_commit(), "input_dir": str(src),
            "input_files": input_hashes(src), "from_form": bld["form"], "appraisal_form": form,
            "appraisal_calls": calls[TOOL], "from_fiscal_form": bld["fiscal_form"], "fiscal_form": fiscal_form,
            "fiscal_calls": calls[FISCAL_TOOL], "formats": list(formats), "command": command,
            # the input's own reform note, when it was itself reformed (gov-sft-v4 from v3 from v2)
            "input_reform": bld["provenance"]["train"].get("reform")}
    out.mkdir(parents=True, exist_ok=True)
    written: dict = {}
    _write(out, "tools.json", _tools_bytes(tool_schemas), written, None, note)
    if (src / "registry.json").exists():
        _write(out, "registry.json", (src / "registry.json").read_bytes(), written, None, note)
    for name in B.SPLITS:
        rows, base = splits[name], bld["provenance"][name]
        for suffix, data in ((".jsonl", B.jsonl(rows)),
                             (".rendered.jsonl", B.jsonl(render_item(it, tool_schemas) for it in rows))):
            fname = name + suffix
            _write(out, fname, data, written, _file_prov(base, fname, data, len(rows), form, fiscal_form), note)
    seed = bld["provenance"]["train"]["seed"]
    native = qwen_rep = None
    if templates is not None:
        per, same = B.native_rows(splits, scope, templates, enums, decls)
        native = B.native_tokens(per, templates, templates_dir, splits["train"], seed, scope, (), enums, decls)
        keys = [t.key for t in templates][:1] if same else [t.key for t in templates]
        for name in B.SPLITS:
            for k in keys:
                fname = f"{name}.{g4.FORMAT}.jsonl" if same else f"{name}.{g4.FORMAT}.{k}.jsonl"
                data = B.jsonl(per[name][k])
                prov = _file_prov(bld["provenance"][name], fname, data, len(per[name][k]), form,
                                  fiscal_form)
                prov = B.native_provenance(prov, [t.key for t in templates] if same else [k], enums, decls)
                _write(out, fname, data, written, prov, note)
        del per
    if qwen_templates is not None:
        per, q_same, refused = B.qwen_rows(splits, scope, qwen_templates, enums, decls)
        if refused:
            raise ReformError(f"--format {q35.FORMAT}: {len(refused)} refusal(s):\n" + "\n".join(refused))
        qwen_rep = B.qwen_tokens(per, qwen_templates, qwen_templates_dir, splits["train"], seed, scope, (), enums,
                                 decls)
        keys = [t.key for t in qwen_templates][:1] if q_same else [t.key for t in qwen_templates]
        for name in B.SPLITS:
            for k in keys:
                fname = f"{name}.{q35.FORMAT}.jsonl" if q_same else f"{name}.{q35.FORMAT}.{k}.jsonl"
                data = B.jsonl(per[name][k])
                prov = _file_prov(bld["provenance"][name], fname, data, len(per[name][k]), form,
                                  fiscal_form)
                prov = B.qwen_provenance(prov, [t.key for t in qwen_templates] if q_same else [k], enums, decls)
                _write(out, fname, data, written, prov, note)
        del per
    return {"files": written, "from_form": bld["form"], "appraisal_form": form, "appraisal_calls": calls[TOOL],
            "from_fiscal_form": bld["fiscal_form"], "fiscal_form": fiscal_form, "fiscal_calls": calls[FISCAL_TOOL],
            "verticals": list(bld["verticals"]), "items": {n: len(r) for n, r in splits.items()},
            "native_tokens": native, "qwen_tokens": qwen_rep}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", type=Path, required=True, help="the build directory to reform")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--appraisal-form", choices=APPRAISAL_FORMS, help="default: the input's")
    ap.add_argument("--fiscal-form", choices=FISCAL_FORMS, help="default: the input's")
    ap.add_argument("--format", help=f"comma list of {', '.join(B.FORMATS)} (default: the formats the input holds)")
    ap.add_argument("--templates", type=Path, default=g4.DEFAULT_DIR,
                    help="directory of the pinned gemma4-it files, one subdirectory per model")
    ap.add_argument("--qwen-templates", type=Path, default=q35.DEFAULT_DIR,
                    help="directory of the pinned qwen35-it files, one subdirectory per model")
    ap.add_argument("--native-enums", choices=g4.ENUMS, help="default: as the input's native rows, else scope")
    ap.add_argument("--native-decls", choices=g4.DECLS, help="default: as the input's native rows, else signature")
    args = ap.parse_args(argv)
    formats = tuple(f for f in args.format.split(",") if f) if args.format else None
    try:
        res = reform(args.src, args.out, args.appraisal_form, fiscal_form=args.fiscal_form, formats=formats,
                     templates_dir=args.templates, qwen_templates_dir=args.qwen_templates,
                     native_enums=args.native_enums,
                     native_decls=args.native_decls,
                     command=shlex.join(["python", "-m", "clara_train.reform", *argv]))
    except (ReformError, B.BuildError, g4.TemplateFileError, q35.TemplateFileError) as e:
        print(f"reform error: {e}", file=sys.stderr)
        return 4
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
