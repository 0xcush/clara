"""Typed tools: a JSON schema and a pure executor each, over the snapshot view, the metric registry or `clara_core`.

Results are canonical-JSON-ready dicts whose numbers are strings. Every value a model may quote sits in a record
carrying `cite`: snapshot cells as `{id, chunk, span, leaf_hash}` (the chunk's Merkle leaf in the masked tree of the
cell's source), core results as `{id: "core:<certificate_sha256>", certificate_sha256}` (the vertical tools:
`{id: "core:<output_sha256>", output_sha256}`). A V-Dem value's record also
carries V-Dem's interval as `interval: {low, high}`, so the interval is a cited figure like the value. Same
arguments, same bytes.

The second group mirrors the tools Futuros's chat uses (`server/chat/tools.ts`, `compute.ts`,
`tools-semantic.ts`), with their names and argument names where the concept is the same; README.md, Tools, has the
mapping. `year` omitted means the latest year with data, and the result says which year that was.

The vertical tools (`appraise_projects`, `fiscal_scenarios`, `simulate_policy`, and the fiscal-episode pair
`fiscal_env_reset` / `fiscal_env_step`) are declared only in builds that ask for them. The first three run a
`clara_core` module and that module's verifier, and return figures only from a result that verifies. The episode
pair keeps one `Env` per trajectory: the reward and the builder pass a fresh state dict, so two items never share
a step.
"""

import json
import re
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import clara_core
import jsonschema
from clara_core import canonical as core_canonical
from clara_core.canonical import fraction_str
from clara_core.appraisal import appraise, verify_appraisal
from clara_core.fiscal import fiscal, verify_fiscal
from clara_core.microsim import microsim, verify_microsim
from clara_core.lp.solve import solve_document
from clara_core.simenv import (
    DEFAULT_INVESTMENT_MULTIPLIER,
    DEFAULT_PRIMARY_BALANCE_MULTIPLIER,
    INPUT_SCHEMA_VERSION,
    Env,
    InputError,
    verify_episode,
)
from clara_evals.canonical import dec_str

from .cells import cell_id
from .numerals import display, to_fraction
from .series import SERIES

CORE_SCHEMA_PATH = Path(clara_core.__file__).resolve().parent.parent / "schemas" / "budget_input.schema.json"
CAGR_PLACES = 12
COMPARE_MIN, COMPARE_MAX = 2, 5
PEERS_MIN, PEERS_MAX = 2, 8
COMPUTE_OPS = ("change", "cagr", "rank", "gap_to_frontier")
LANGS = ("en", "es", "pt")
# Decision verticals beyond budget allocation, each a certified core tool; declared only when a build asks for it.
# `policy` and `planning` stay out of `VERTICALS`: schemas(VERTICALS) is the appraisal and fiscal tool list the
# suite locks, and a build that passes that tuple stays that build. Later names are accepted by `known_verticals`
# and declared after fiscal, in the order below.
VERTICALS = ("appraisal", "fiscal")
POLICY = "policy"
PLANNING = "planning"
VERTICAL_TOOL = {"appraisal": "appraise_projects", "fiscal": "fiscal_scenarios", "policy": "simulate_policy",
                 "planning": "fiscal_env_reset"}
# Episode tools need the caller's trajectory state. A missing state is a programming error, not a model error.
STATEFUL = frozenset({"fiscal_env_reset", "fiscal_env_step"})


def known_verticals() -> tuple:
    """Declaration order: appraisal, fiscal, policy, then planning."""
    return tuple(dict.fromkeys((*VERTICALS, POLICY, PLANNING)))
INTEGER_REF, NUMBER_REF = "#/$defs/integer", "#/$defs/number"


@lru_cache(maxsize=1)
def core_budget_schema() -> dict:
    return json.loads(CORE_SCHEMA_PATH.read_text(encoding="utf-8"))


def _prompt_ready(schema, version: str):
    """A core input schema the json-tools/1 and gemma4-it signatures can print, validating the same documents.

    `schema_version` is a `const`, which neither renderer reads; it becomes a one-value `enum`. The
    `integer` year ref becomes the number ref: the signature has no form for it, and the core still refuses a
    fractional year.
    """
    if isinstance(schema, list):
        return [_prompt_ready(v, version) for v in schema]
    if not isinstance(schema, dict):
        return schema
    if schema.get("$ref") == INTEGER_REF:
        return dict({k: v for k, v in schema.items() if k != "$ref"}, **{"$ref": NUMBER_REF})
    out = {}
    for k, v in schema.items():
        if k == "schema_version" and isinstance(v, dict) and v.get("const") == version:
            out[k] = {"enum": [version]}
        elif k == "$defs":
            out[k] = {d: x for d, x in v.items() if d != "integer"}
        else:
            out[k] = _prompt_ready(v, version)
    return out


def _inline_objects(schema: dict) -> dict:
    """Replace `$ref`s to object definitions with those objects. Number and integer refs stay, so the prompt-ready
    pass can rewrite them. The microsim schema refers to household, policy, bracket and transfer; a Gemma 4
    declaration refuses an unresolved `$ref`."""
    defs = schema.get("$defs") or {}

    def walk(node):
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            target = defs.get(ref.rsplit("/", 1)[-1])
            if isinstance(target, dict) and target.get("type") == "object":
                merged = dict(target)
                merged.update({k: v for k, v in node.items() if k != "$ref"})
                return walk(merged)
        return {k: walk(v) for k, v in node.items()}

    out = walk(schema)
    if isinstance(out, dict) and "$defs" in out:
        out["$defs"] = {k: v for k, v in out["$defs"].items() if not (isinstance(v, dict) and v.get("type") == "object")}
    return out


@lru_cache(maxsize=8)
def core_vertical_schema(vertical: str) -> dict:
    name = {"appraisal": "appraisal_input", "fiscal": "fiscal_input", "policy": "microsim_input",
            "planning": "simenv_config"}[vertical]
    raw = json.loads((CORE_SCHEMA_PATH.parent / f"{name}.schema.json").read_text(encoding="utf-8"))
    body = _inline_objects(raw)
    if vertical == "planning":
        # series is an array $ref. Gemma's declaration accepts a number $ref and an inlined array, and refuses
        # any other $ref, so the array def is inlined here and nowhere else.
        body = _inline_named(body, keep=("number", "integer"))
    return _prompt_ready(body, raw["$id"])


def _inline_named(schema: dict, keep: tuple) -> dict:
    """Inline every local ``$ref`` whose target is not in ``keep``."""
    defs = schema.get("$defs") or {}

    def walk(node):
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref.rsplit("/", 1)[-1]
            target = defs.get(name)
            if name not in keep and isinstance(target, dict):
                merged = dict(target)
                merged.update({k: v for k, v in node.items() if k != "$ref"})
                return walk(merged)
        return {k: walk(v) for k, v in node.items()}

    out = walk(schema)
    if isinstance(out, dict) and "$defs" in out:
        out["$defs"] = {k: v for k, v in out["$defs"].items() if k in keep}
    return out


_ACTION_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["primary_balance", "shares"],
    "properties": {
        "primary_balance": {"type": "string"},
        "shares": {"type": "object", "additionalProperties": False,
                   "required": ["investment", "social", "other"],
                   "properties": {name: {"type": "string"} for name in ("investment", "social", "other")}},
    },
}


# How `appraise_projects` declares a project. `flows` states the flows the way an appraisal sheet and the question
# do (capital by year, then a constant benefit and operating cost over a span of years) and the tool layer expands
# them to the core's per-year lists; `lists` is the core's own per-year form, the only one gov-sft-v2 declared.
# The executor accepts both forms whichever is declared. The library default is `lists`, so a caller that names no
# form (evals/agent/env.py) keeps declaring what gov-sft-v2 was trained on; the build's command line defaults to
# `flows`.
APPRAISAL_FORMS = ("flows", "lists")
_APPRAISAL_DESC = ("Certified NPV, BCR, IRR, payback per project; sensitivity rows if asked; with select, the NPV-best "
                   "set within budget. USD million; rates as fractions.")
_APPRAISAL_FLOWS_DESC = (" Per project: capital[i] is the capital cost in year i, from year 0; annual is a constant "
                         "benefit and operating cost each year from..to inclusive. Per-year benefits and costs "
                         "lists, from year 0, are also accepted.")
FLOWS_KEYS, LISTS_KEYS = frozenset({"capital", "annual"}), frozenset({"benefits", "costs"})
ANNUAL_KEYS = ("from", "to", "benefit", "cost")


@lru_cache(maxsize=2)
def appraisal_schema(form: str = "lists") -> dict:
    """The `document` schema `appraise_projects` declares. `lists` is the prompt-ready core schema; `flows` is the
    same with each project offering capital and annual first and the per-year lists as the alternative."""
    if form not in APPRAISAL_FORMS:
        raise ValueError(f"appraisal form must be one of {APPRAISAL_FORMS}, not {form!r}")
    core = core_vertical_schema("appraisal")
    if form == "lists":
        return core
    items = core["properties"]["projects"]["items"]
    num = {"$ref": NUMBER_REF}
    year = {"type": "integer"}
    flows_items = {
        "type": "object", "additionalProperties": False, "required": ["id"],
        "anyOf": [{"required": ["capital", "annual"]}, {"required": ["benefits", "costs"]}],
        "properties": {
            "id": items["properties"]["id"],
            "capital": {"type": "array", "minItems": 1, "items": num},
            "annual": {"type": "object", "additionalProperties": False, "required": list(ANNUAL_KEYS),
                       "properties": {"from": year, "to": year, "benefit": num, "cost": num}},
            "benefits": items["properties"]["benefits"],
            "costs": items["properties"]["costs"],
        },
    }
    projects = dict(core["properties"]["projects"], items=flows_items)
    return dict(core, properties=dict(core["properties"], projects=projects))


# How `fiscal_scenarios` declares its document. `units` names each field's unit (`growth_pct` is percent,
# `primary_balance_pct_gdp` percent of GDP) and the tool layer expands it to the core's document, where rates are
# fractions and balances percent of GDP, so no field's unit has to be read off its neighbours; `core` is the core's
# own form, the only one gov-sft-v2 and v3 declared. The executor accepts both forms whichever is declared, one form
# per document. The library default is `core` (FISCAL.md).
FISCAL_FORMS = ("units", "core")
_FISCAL_DESC = "Certified debt path, debt-stabilising primary balance, shock scenarios."
_FISCAL_CORE_DESC = " debt, primary_balance, sfa in % of GDP; interest, inflation, growth as fractions."
_FISCAL_UNITS_DESC = (" Each field's unit is in its name: _pct is percent (2.5 for 2.5%), _pct_gdp is percent of GDP; "
                      "a shock is a change in its field's unit. The core form (debt, primary_balance, sfa in % of "
                      "GDP; interest, inflation, growth as fractions) is also accepted, not mixed with this one.")
# Per section of the document: unit-named key -> (core key, divisor). Percent becomes a fraction; percent of GDP is
# the core's unit already and keeps its string.
FISCAL_UNIT_KEYS = {
    "initial": {"debt_pct_gdp": ("debt", 1)},
    "years": {"interest_pct": ("interest", 100), "inflation_pct": ("inflation", 100), "growth_pct": ("growth", 100),
              "primary_balance_pct_gdp": ("primary_balance", 1), "sfa_pct_gdp": ("sfa", 1)},
    "shocks": {"growth_pct": ("growth", 100), "interest_pct": ("interest", 100),
               "primary_balance_pct_gdp": ("primary_balance", 1)},
}


@lru_cache(maxsize=2)
def fiscal_schema(form: str = "core") -> dict:
    """The `document` schema `fiscal_scenarios` declares. `core` is the prompt-ready core schema; `units` offers in
    each of initial, every year and shocks the unit-named fields first and the core's as the alternative."""
    if form not in FISCAL_FORMS:
        raise ValueError(f"fiscal form must be one of {FISCAL_FORMS}, not {form!r}")
    core = core_vertical_schema("fiscal")
    if form == "core":
        return core

    def section(obj: dict, units: dict) -> dict:
        props = obj["properties"]
        head = ["year"] if "year" in props else []
        return {"type": "object", "additionalProperties": False, "required": head,
                "anyOf": [{"required": list(units)}, {"required": [c for c, _ in units.values()]}],
                "properties": {**{k: props[k] for k in head}, **{k: {"$ref": NUMBER_REF} for k in units},
                               **{c: props[c] for c, _ in units.values()}}}

    props = core["properties"]
    years = dict(props["years"], items=section(props["years"]["items"], FISCAL_UNIT_KEYS["years"]))
    return dict(core, properties=dict(props, initial=section(props["initial"], FISCAL_UNIT_KEYS["initial"]),
                                      years=years, shocks=section(props["shocks"], FISCAL_UNIT_KEYS["shocks"])))


def vertical_schemas(verticals=(), appraisal_form: str = "lists", fiscal_form: str = "core") -> list[dict]:
    unknown = set(verticals) - set(known_verticals())
    if unknown:
        raise ValueError(f"unknown vertical(s) {sorted(unknown)}; known: {', '.join(known_verticals())}")
    out = []
    if "appraisal" in verticals:
        desc = _APPRAISAL_DESC + (_APPRAISAL_FLOWS_DESC if appraisal_form == "flows" else "")
        out.append({"name": "appraise_projects",
                    "description": desc,
                    "parameters": {"type": "object", "additionalProperties": False, "required": ["document"],
                                   "properties": {"document": appraisal_schema(appraisal_form)}}})
    if "fiscal" in verticals:
        desc = _FISCAL_DESC + (_FISCAL_UNITS_DESC if fiscal_form == "units" else _FISCAL_CORE_DESC)
        out.append({"name": "fiscal_scenarios",
                    "description": desc,
                    "parameters": {"type": "object", "additionalProperties": False, "required": ["document"],
                                   "properties": {"document": fiscal_schema(fiscal_form)}}})
    if "policy" in verticals:
        # The microsim schema has no population_unit (core-microsim-persons-v0 has not landed); documents omit it.
        out.append({"name": "simulate_policy",
                    "description": "Certified static tax-transfer microsimulation. Fiscal cost, Gini, FGT0, FGT1 "
                                   "and decile gains, reform minus baseline. No behavioural response. Incomes in the "
                                   "sample's currency units; rates as fractions.",
                    "parameters": {"type": "object", "additionalProperties": False, "required": ["document"],
                                   "properties": {"document": core_vertical_schema("policy")}}})
    if "planning" in verticals:
        # The prompt carries one sentence per field. The transition formulas stay in clara_core.simenv's
        # docstring. A full clara.core.simenv/0 document is still accepted by the executor; the schema the
        # model sees is the short config, so the declaration is not the inlined core schema.
        out.append({"name": "fiscal_env_reset",
                    "description": "config names the opening year and the ratios debt, growth, inflation, interest, "
                                   "primary_balance and revenue, the shares investment, social and other (they sum "
                                   "to 1), the shock half-width, the violation tests debt_ceiling, "
                                   "minimum_social_share and maximum_annual_consolidation, the horizon and the seed, "
                                   "or episode replays that config, and the result is the new id plus, once, the "
                                   "opening state and the bounds.",
                    "parameters": {"type": "object", "additionalProperties": False,
                                   "properties": {"config": {"type": "object"},
                                                  "seed": {"type": "integer"},
                                                  "episode": {"type": "string", "minLength": 1}},
                                   "anyOf": [{"required": ["config", "seed"]}, {"required": ["episode"]}]}})
        out.append({"name": "fiscal_env_step",
                    "description": "Advance one year of episode: action.primary_balance is the target ratio and "
                                   "the shares investment, social and other sum to 1, and the result is that year's "
                                   "realised debt, growth, inflation, interest, primary balance and real output, "
                                   "the running reward, done and the cite id.",
                    "parameters": {"type": "object", "additionalProperties": False,
                                   "required": ["episode", "action"],
                                   "properties": {"episode": {"type": "string", "minLength": 1},
                                                  "action": _ACTION_SCHEMA}}})
    return out


def schemas(countries: list[str], series: list[str], verticals=(), appraisal_form: str = "lists",
            fiscal_form: str = "core") -> list[dict]:
    """Tool schemas for a scope: country and series are enums, so an out-of-scope code is a format error. The
    vertical tools follow the base set, in VERTICALS order, only for the verticals asked for; `appraisal_form`
    picks how `appraise_projects` declares a project (APPRAISAL_FORMS; default `lists`, gov-sft-v2's) and
    `fiscal_form` how `fiscal_scenarios` declares its document (FISCAL_FORMS; default `core`, gov-sft-v3's)."""
    c = {"type": "string", "enum": list(countries)}
    s = {"type": "string", "enum": list(series)}
    y = {"type": "integer"}
    return [
        {"name": "get_indicator",
         "description": "One snapshot value.",
         "parameters": {"type": "object", "additionalProperties": False, "required": ["country", "series", "year"],
                        "properties": {"country": c, "series": s, "year": y}}},
        {"name": "compare",
         "description": "Countries ranked, highest first.",
         "parameters": {"type": "object", "additionalProperties": False, "required": ["series", "year", "countries"],
                        "properties": {"series": s, "year": y,
                                       "countries": {"type": "array", "items": c, "uniqueItems": True,
                                                     "minItems": COMPARE_MIN, "maxItems": COMPARE_MAX}}}},
        {"name": "change",
         "description": "Absolute, percent and CAGR change.",
         "parameters": {"type": "object", "additionalProperties": False,
                        "required": ["country", "series", "from_year", "to_year"],
                        "properties": {"country": c, "series": s, "from_year": y, "to_year": y}}},
        {"name": "solve_budget",
         "description": "Certified LP/MILP allocation, shadow prices, trade-off table.",
         "parameters": {"type": "object", "additionalProperties": False, "required": ["document"],
                        "properties": {"document": core_budget_schema()}}},
        {"name": "resolve_metric",
         "description": "Words to series ids; several if ambiguous.",
         "parameters": {"type": "object", "additionalProperties": False, "required": ["query"],
                        "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 200},
                                       "lang": {"type": "string", "enum": list(LANGS)}}}},
        {"name": "compute",
         "description": "change|cagr: country, from_year, to_year; rank: countries, order; gap_to_frontier: "
                        "country, countries, frontier.",
         "parameters": {"type": "object", "additionalProperties": False, "required": ["op", "series"],
                        "properties": {"op": {"type": "string", "enum": list(COMPUTE_OPS)}, "series": s,
                                       "country": c,
                                       "countries": {"type": "array", "items": c, "uniqueItems": True,
                                                     "minItems": 1, "maxItems": PEERS_MAX},
                                       "from_year": y, "to_year": y, "year": y,
                                       "order": {"type": "string", "enum": ["desc", "asc"]},
                                       "frontier": {"type": "string", "enum": ["max", "min"]}}}},
        {"name": "compare_countries",
         "description": "Values in request order.",
         "parameters": {"type": "object", "additionalProperties": False, "required": ["series", "countries"],
                        "properties": {"series": s,
                                       "countries": {"type": "array", "items": c, "uniqueItems": True,
                                                     "minItems": PEERS_MIN, "maxItems": PEERS_MAX},
                                       "year": y}}},
        {"name": "get_data_health",
         "description": "Coverage, gaps, latest year and value; no country: per-country coverage.",
         "parameters": {"type": "object", "additionalProperties": False, "required": ["series"],
                        "properties": {"series": s, "country": c}}},
    ] + vertical_schemas(verticals, appraisal_form, fiscal_form)


class ToolError(Exception):
    pass


def validate(schema_list: list[dict], name: str, args) -> None:
    by = {t["name"]: t for t in schema_list}
    if name not in by:
        raise ToolError(f"unknown tool {name!r}")
    try:
        jsonschema.validate(args, by[name]["parameters"])
    except jsonschema.ValidationError as e:
        raise ToolError(f"{name}: {e.message}") from None


def _in_range(snap, year: int) -> bool:
    y0, y1 = snap.years
    return y0 <= year <= y1


def _interval(snap, cid: str) -> dict:
    iv = snap.interval(cid)
    return {} if iv is None else {"interval": {"low": iv[0], "high": iv[1]}}


def _point(snap, s: str, c: str, y: int, /, **extra) -> dict | None:
    """A cited record for one present cell: value, interval when V-Dem gives one, citation."""
    cid = cell_id(s, c, y)
    v = snap.cell(cid)
    if v is None:
        return None
    return dict(extra, value=dec_str(v), **_interval(snap, cid), cite=[snap.cite(cid)])


def _latest(snap, series: str, country: str) -> int | None:
    years = [y for y, v in snap.series_cells(series, country) if v is not None]
    return max(years) if years else None


def get_indicator(snap, country: str, series: str, year: int) -> dict:
    base = {"tool": "get_indicator", "country": country, "series": series, "year": year}
    if not _in_range(snap, year):
        return dict(base, status="out_of_range", coverage=list(snap.years))
    cid = cell_id(series, country, year)
    v = snap.cell(cid)
    if v is None:
        return dict(base, status="missing")
    return dict(base, status="ok", value=dec_str(v), unit=SERIES[series].unit, **_interval(snap, cid),
                cite=[snap.cite(cid)])


def compare(snap, series: str, year: int, countries: list[str]) -> dict:
    base = {"tool": "compare", "series": series, "year": year, "countries": list(countries)}
    if not _in_range(snap, year):
        return dict(base, status="out_of_range", coverage=list(snap.years))
    present, missing = [], []
    for c in countries:
        v = snap.cell(cell_id(series, c, year))
        (missing.append(c) if v is None else present.append((v, c)))
    present.sort(key=lambda t: (-t[0], t[1]))
    rows, rank = [], 0
    for i, (v, c) in enumerate(present):
        if i == 0 or v != present[i - 1][0]:
            rank = i + 1
        rows.append(_point(snap, series, c, year, country=c, rank=rank))
    status = "ok" if not missing else ("partial" if rows else "missing")
    return dict(base, status=status, unit=SERIES[series].unit, rows=rows, missing=missing)


def _iroot(n: int, k: int) -> int:
    """floor(n ** (1/k)) for n >= 0, in integers."""
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + k - 1) // k)
    while True:
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            break
        x = y
    while x ** k > n:
        x -= 1
    while (x + 1) ** k <= n:
        x += 1
    return x


def cagr_percent(v1: Fraction, v2: Fraction, years: int) -> Fraction | None:
    """100 * ((v2/v1)^(1/years) - 1), the root floored at 10^-12 in exact integers; None unless both are positive."""
    if years <= 0 or v1 <= 0 or v2 <= 0:
        return None
    r = v2 / v1
    scale = 10 ** CAGR_PLACES
    root = _iroot(r.numerator * scale ** years // r.denominator, years)
    return (Fraction(root, scale) - 1) * 100


def change(snap, country: str, series: str, from_year: int, to_year: int) -> dict:
    base = {"tool": "change", "country": country, "series": series, "from_year": from_year, "to_year": to_year}
    if from_year >= to_year:
        return dict(base, status="invalid_arguments", reason="from_year must be before to_year")
    out_of_range = [y for y in (from_year, to_year) if not _in_range(snap, y)]
    if out_of_range:
        return dict(base, status="out_of_range", coverage=list(snap.years), years_out_of_range=out_of_range)
    vals = {y: snap.cell(cell_id(series, country, y)) for y in (from_year, to_year)}
    missing = [y for y, v in vals.items() if v is None]
    if missing:
        available = [_point(snap, series, country, y, year=y) for y, v in vals.items() if v is not None]
        return dict(base, status="missing", missing_years=missing, available=available)
    v1, v2 = to_fraction(vals[from_year]), to_fraction(vals[to_year])
    pct = None if v1 == 0 else (v2 - v1) / v1 * 100
    cagr = cagr_percent(v1, v2, to_year - from_year)
    c1, c2 = cell_id(series, country, from_year), cell_id(series, country, to_year)
    extra = {}
    if snap.interval(c1) and snap.interval(c2):
        extra = {"intervals": [dict(year=y, low=snap.interval(c)[0], high=snap.interval(c)[1])
                               for y, c in ((from_year, c1), (to_year, c2))],
                 "intervals_overlap": _overlap(snap.interval(c1), snap.interval(c2))}
    return dict(base, status="ok", unit=SERIES[series].unit,
                from_value=dec_str(vals[from_year]), to_value=dec_str(vals[to_year]),
                absolute=display(v2 - v1), percent=None if pct is None else display(pct),
                cagr_percent=None if cagr is None else display(cagr), years=to_year - from_year, **extra,
                cite=[snap.cite(c1), snap.cite(c2)])


def _overlap(a: tuple[str, str], b: tuple[str, str]) -> bool:
    return to_fraction(a[0]) <= to_fraction(b[1]) and to_fraction(b[0]) <= to_fraction(a[1])


def core_cite(sha: str, field: str = "certificate_sha256") -> dict:
    return {"id": f"core:{sha}", field: sha}


def core_solve(doc: dict) -> dict:
    """The core result as canonical JSON values (every number a string)."""
    return json.loads(core_canonical.dumps(solve_document(doc)))


def _limits(doc: dict) -> dict[str, Fraction]:
    out = {"budget": to_fraction(doc["budget"])}
    for g in doc.get("groups") or []:
        if "cap" in g:
            out[f"cap:{g['id']}"] = to_fraction(g["cap"])
        if "floor" in g:
            out[f"floor:{g['id']}"] = to_fraction(g["floor"])
    return out


def _activities(doc: dict, x: list[Fraction]) -> dict[str, Fraction]:
    spend = {p["id"]: to_fraction(p["cost"]) * xi for p, xi in zip(doc["programs"], x)}
    out = {"budget": sum(spend.values(), Fraction(0))}
    for g in doc.get("groups") or []:
        a = sum((spend[p] for p in g["programs"]), Fraction(0))
        if "cap" in g:
            out[f"cap:{g['id']}"] = a
        if "floor" in g:
            out[f"floor:{g['id']}"] = a
    return out


def _exact_x(r: dict) -> list[Fraction] | None:
    if r["problem_class"] == "milp":
        xs = r.get("x_exact")
    else:
        ex = (r.get("certificate") or {}).get("exact") or {}
        xs = ex.get("x") or r.get("x")
    return None if xs is None else [to_fraction(v) for v in xs]


FEASIBLE = ("optimal", "proven_optimal")
INFEASIBLE = ("infeasible", "infeasible_certified")


def summarise(doc: dict, r: dict) -> dict:
    """What the model sees of a core result: status, allocation, rows with shadow prices, trade-off rows, hashes."""
    out = {"tool": "solve_budget", "status": r["status"], "problem_class": r["problem_class"],
           "verified": bool((r.get("certificate") or {}).get("verified")),
           "input_sha256": r["input_sha256"], "certificate_sha256": r["certificate_sha256"],
           "output_sha256": r["output_sha256"], "cite": [core_cite(r["certificate_sha256"])]}
    limits = _limits(doc)
    if r["status"] in FEASIBLE:
        x = _exact_x(r)
        obj = r.get("objective_exact") if r["problem_class"] == "lp" else r.get("incumbent_value")
        acts = _activities(doc, x)
        prices = (r.get("sensitivity") or {}).get("shadow_prices") or [None] * len(r["rows"])
        out["objective"] = display(to_fraction(obj))
        out["allocation"] = [
            {"program": p["id"], "kind": p.get("kind", "continuous"), "units": display(xi),
             "spend": display(to_fraction(p["cost"]) * xi)}
            for p, xi in zip(doc["programs"], x)]
        out["constraints"] = [
            {"row": row, "limit": display(limits[row]), "activity": display(acts[row]),
             "binding": acts[row] == limits[row],
             "shadow_price": None if sp is None else display(to_fraction(sp))}
            for row, sp in zip(r["rows"], prices)]
    elif r["status"] in INFEASIBLE:
        ray = r.get("farkas_ray") or ((r.get("relaxation_report") or {}).get("farkas_ray"))
        rows = r["rows"]
        out["conflicting_constraints"] = [] if ray is None else [
            {"row": row, "limit": display(limits[row])} for row, y in zip(rows, ray) if to_fraction(y) != 0]
    trade = r.get("tradeoff") or {}
    if trade.get("points"):
        out["tradeoff"] = [
            {"budget": display(to_fraction(p["budget"])), "status": p["status"],
             "value": None if p.get("value") is None else display(to_fraction(p["value"])),
             "marginal_value": None if p.get("marginal_value") is None else display(to_fraction(p["marginal_value"])),
             "cite": [core_cite(p["certificate_sha256"])]}
            for p in trade["points"]]
    return out


def solve_budget(snap, document: dict) -> dict:
    return summarise(document, core_solve(document))


# --- decision verticals ---------------------------------------------------------------------------------------
# Each runs the core, then the core's own verifier on the canonical result, and returns numbers only from a result
# that verifies. The summary record cites `core:<output_sha256>`: the appraisal and fiscal certificates do not
# carry their input, so their sha256 is one value per module, while the output hash identifies the result.


def _canonical(r: dict) -> dict:
    return json.loads(core_canonical.dumps(r))


def _flows_error(where: str, msg: str) -> ToolError:
    return ToolError(f"appraise_projects: {where}: {msg}")


def _year_arg(annual: dict, key: str, where: str) -> int:
    v = annual[key]
    if not isinstance(v, int) or isinstance(v, bool):
        raise _flows_error(f"{where}.annual.{key}", f"expected an integer year, got {v!r}")
    return v


# The core's number grammar (`$defs/number`). Fraction alone would also take "1e3" and " 3", and a summed year would
# then carry a string the core never saw.
_NUMBER = re.compile(r"-?[0-9]+((\.[0-9]+)|(/[0-9]+))?")


def _num_arg(v, where: str) -> Fraction:
    if isinstance(v, str) and _NUMBER.fullmatch(v):
        try:
            return Fraction(v)
        except ZeroDivisionError:
            pass
    raise _flows_error(where, f"expected a decimal or p/q string, got {v!r}")


def _expand_project(p, i: int):
    """One project in the core's per-year form. A flows project becomes benefits and costs over years 0..to:
    cost = capital[y] + annual cost where both fall, benefit = annual benefit in from..to, "0" elsewhere. A value
    that is not a sum keeps its string, so a sheet with no overlap expands to the lists one writes by hand."""
    if not isinstance(p, dict):
        return p
    keys = set(p) - {"id"}
    where = f"projects[{i}]"
    if not keys & (FLOWS_KEYS | LISTS_KEYS):
        raise _flows_error(where, "give capital and annual, or benefits and costs")
    if not keys & FLOWS_KEYS:
        return p
    if keys & LISTS_KEYS:
        raise _flows_error(where, "give capital and annual, or benefits and costs, not both")
    if keys - FLOWS_KEYS:
        raise _flows_error(where, f"unknown {sorted(keys - FLOWS_KEYS)}")
    if FLOWS_KEYS - keys:
        raise _flows_error(where, f"missing {sorted(FLOWS_KEYS - keys)}")
    capital, annual = p["capital"], p["annual"]
    if not isinstance(capital, list) or not capital:
        raise _flows_error(f"{where}.capital", "expected a non-empty list")
    if not isinstance(annual, dict):
        raise _flows_error(f"{where}.annual", "expected an object")
    if set(annual) - set(ANNUAL_KEYS):
        raise _flows_error(f"{where}.annual", f"unknown {sorted(set(annual) - set(ANNUAL_KEYS))}")
    if absent := [k for k in ANNUAL_KEYS if k not in annual]:
        raise _flows_error(f"{where}.annual", f"missing {absent}")
    y1, y2 = _year_arg(annual, "from", where), _year_arg(annual, "to", where)
    if y1 < 0:
        raise _flows_error(f"{where}.annual.from", f"must be >= 0, got {y1}")
    if y2 < y1:
        raise _flows_error(f"{where}.annual.to", f"must be >= annual.from ({y1}), got {y2}")
    if len(capital) > y2 + 1:
        raise _flows_error(f"{where}.capital", f"{len(capital)} years run past annual.to ({y2})")
    cap = [_num_arg(c, f"{where}.capital[{j}]") for j, c in enumerate(capital)]
    b, om = annual["benefit"], annual["cost"]
    _num_arg(b, f"{where}.annual.benefit")
    om_q = _num_arg(om, f"{where}.annual.cost")
    benefits, costs = [], []
    for y in range(y2 + 1):
        live = y >= y1
        benefits.append(b if live else "0")
        if y < len(capital):
            costs.append(fraction_str(cap[y] + om_q) if live else capital[y])
        else:
            costs.append(om if live else "0")
    head = {"id": p["id"]} if "id" in p else {}
    return {**head, "benefits": benefits, "costs": costs}


def expand_appraisal(doc: dict) -> dict:
    """The core's document for an `appraise_projects` call: each flows project expanded to per-year lists, every
    per-year project and every other key unchanged. Forms may mix across projects."""
    if not isinstance(doc, dict) or not isinstance(doc.get("projects"), list):
        return doc
    return dict(doc, projects=[_expand_project(p, i) for i, p in enumerate(doc["projects"])])


def core_appraise(doc: dict) -> dict:
    return _canonical(appraise(expand_appraisal(doc)))


def _fiscal_error(where: str, msg: str) -> ToolError:
    return ToolError(f"fiscal_scenarios: {where}: {msg}")


def _fiscal_sections(doc: dict) -> list[tuple[str, str, object]]:
    """(FISCAL_UNIT_KEYS section, where, object) for initial, each year and shocks, in document order."""
    out = [("initial", "initial", doc.get("initial"))]
    years = doc.get("years")
    if isinstance(years, list):
        out += [("years", f"years[{i}]", r) for i, r in enumerate(years)]
    return out + [("shocks", "shocks", doc.get("shocks"))]


def _fiscal_pct(v, where: str, div: int) -> str:
    if isinstance(v, str) and _NUMBER.fullmatch(v):
        try:
            q = Fraction(v)
        except ZeroDivisionError:
            pass
        else:
            return v if div == 1 else fraction_str(q / div)
    raise _fiscal_error(where, f"expected a decimal or p/q string, got {v!r}")


def expand_fiscal(doc: dict) -> dict:
    """The core's document for a `fiscal_scenarios` call. A document with no unit-named field is returned as it is.
    One with any is in the unit-named form throughout: each `_pct` value divided by 100 exactly (canonical string),
    each `_pct_gdp` value kept as given, keys renamed in place. Refused, naming the field: a key that is neither
    form's, both names of one quantity, a core-form name in a unit-named document, a missing unit-named field, and
    a unit-named value that is not a decimal or p/q string. Every other key, and the core's own checks, are the
    core's."""
    if not isinstance(doc, dict):
        return doc
    sections = [(kind, where, obj) for kind, where, obj in _fiscal_sections(doc) if isinstance(obj, dict)]
    first = None
    for kind, where, obj in sections:
        units = FISCAL_UNIT_KEYS[kind]
        core = {c: k for k, (c, _) in units.items()}
        head = [] if kind == "shocks" else ["year"]
        known = set(head) | set(units) | set(core)
        for key in obj:
            if key not in known:
                raise _fiscal_error(f"{where}.{key}", f"unknown; give {', '.join(head + list(units))} "
                                                      f"(or the core form's {', '.join(core)})")
            if key in core and core[key] in obj:
                raise _fiscal_error(f"{where}.{key}", f"{key} and {core[key]} name one quantity; give {core[key]}")
            if first is None and key in units:
                first = f"{where}.{key}"
    if first is None:
        return doc
    out = dict(doc)
    if isinstance(doc.get("years"), list):
        out["years"] = list(doc["years"])
    for kind, where, obj in sections:
        units = FISCAL_UNIT_KEYS[kind]
        core = {c: k for k, (c, _) in units.items()}
        if mixed := [k for k in obj if k in core]:
            raise _fiscal_error(f"{where}.{mixed[0]}", f"core-form name in a unit-named document ({first}); "
                                                       f"give {core[mixed[0]]}")
        if absent := [k for k in units if k not in obj]:
            raise _fiscal_error(where, f"missing {absent}")
        row = {}
        for k, v in obj.items():
            if k in units:
                c, div = units[k]
                row[c] = _fiscal_pct(v, f"{where}.{k}", div)
            else:
                row[k] = v
        if kind == "years":
            out["years"][int(where[len("years["):-1])] = row
        else:
            out[kind] = row
    return out


def core_fiscal(doc: dict) -> dict:
    return _canonical(fiscal(expand_fiscal(doc)))


def _hashes(r: dict) -> dict:
    return {k: r[k] for k in ("input_sha256", "certificate_sha256", "output_sha256")}


def _unverified(tool: str, v: dict) -> dict:
    return {"tool": tool, "status": "unverified", "verified": False, "reason": v["reason"],
            "input_sha256": v["input_sha256"]}


def _pct(q) -> str:
    return display(to_fraction(q) * 100)


def _opt(q):
    return None if q is None else display(to_fraction(q))


def _ranks(values: list[Fraction]) -> list[int]:
    """Competition ranks, highest first."""
    order = sorted(values, reverse=True)
    return [order.index(v) + 1 for v in values]


def summarise_appraisal(doc: dict, r: dict) -> dict:
    """Per project: NPV, its rank, whether it is positive, BCR, IRR (exact, or its certified bracket), simple and
    discounted payback in years. Sensitivity rows only when the document has a `sensitivity` object; the selection
    when it has `select`."""
    npvs = [to_fraction(p["npv"]) for p in r["projects"]]
    rows = []
    for p, rank in zip(r["projects"], _ranks(npvs)):
        row = {"id": p["id"], "npv": display(to_fraction(p["npv"])), "npv_rank": rank,
               "npv_positive": to_fraction(p["npv"]) > 0, "bcr": _opt(p["bcr"]), "irr_verdict": p["irr_verdict"]}
        if p["irr"] is not None:
            row.update(irr_percent=_pct(p["irr"]), irr_exact=True)
        elif p["irr_bracket"] is not None:
            lo, hi = _pct(p["irr_bracket"]["lo"]), _pct(p["irr_bracket"]["hi"])
            # The certified bracket is at most 1e-7 percentage points wide, so at 6 places it is almost always one
            # number; when the rounding splits it, both ends are given.
            row.update({"irr_percent": lo} if lo == hi else {"irr_percent_bracket": {"low": lo, "high": hi}},
                       irr_exact=False)
        row["simple_payback_year"] = p["simple_payback"]
        row["discounted_payback_year"] = p["discounted_payback"]
        rows.append(row)
    out = {"tool": "appraise_projects", "status": "ok", "verified": True, "problem_class": r["problem_class"],
           **_hashes(r), "discount_rate_percent": _pct(r["discount_rate"]), "projects": rows}
    if "sensitivity" in doc:
        out["sensitivity"] = [
            {"id": x["id"],
             "rate": [{"rate_percent": _pct(y["rate"]), "npv": _opt(y["npv"])} for y in x["rate"]],
             "benefits": [{"scale": display(to_fraction(y["scale"])), "npv": _opt(y["npv"])} for y in x["benefits"]],
             "costs": [{"scale": display(to_fraction(y["scale"])), "npv": _opt(y["npv"])} for y in x["costs"]]}
            for x in r["sensitivity"]]
    sel = r.get("selection")
    if sel is not None:
        ids = [p["id"] for p in r["projects"]]
        out["selection"] = {"budget": display(to_fraction(sel["budget"])), "status": sel["status"],
                            "selected": list(sel["selected"]),
                            "not_selected": [i for i in ids if i not in sel["selected"]],
                            "spent": _opt(sel["spent"]), "total_npv": _opt(sel["objective"])}
    out["cite"] = [core_cite(r["output_sha256"], "output_sha256")]
    return out


def appraise_projects(snap, document: dict) -> dict:
    document = expand_appraisal(document)
    r = core_appraise(document)
    v = verify_appraisal(document, r)
    if not v["verified"]:
        return _unverified("appraise_projects", v)
    return summarise_appraisal(document, r)


def _year(q) -> int:
    f = to_fraction(q)
    if f.denominator != 1:
        raise ValueError(f"fractional year {q}")
    return int(f)


def summarise_fiscal(doc: dict, r: dict) -> dict:
    """The baseline path year by year (debt, change, the five contributions, the primary balance that would hold
    debt at the previous year's level), its peak, and per scenario the shocks applied, the debt at the last year
    and the peak. Debt and balances in the document's units (% of GDP here)."""
    def point(p):
        return {"year": _year(p["year"]), "debt": display(to_fraction(p["debt"]))}

    base = [{"year": _year(y["year"]), "debt": display(to_fraction(y["debt"])),
             "change": display(to_fraction(y["change"])),
             "stabilising_primary_balance": display(to_fraction(y["stabilising_primary_balance"])),
             "contributions": {k: display(to_fraction(v)) for k, v in y["contributions"].items()}}
            for y in r["years"]]
    scen = [{"name": s["name"], "shocks": {k: display(to_fraction(v)) for k, v in s["shocks"].items()},
             "end_year": _year(s["path"][-1]["year"]), "end_debt": display(to_fraction(s["path"][-1]["debt"])),
             "peak": point(s["peak"])}
            for s in r["scenarios"]]
    ends = [to_fraction(s["path"][-1]["debt"]) for s in r["scenarios"]]
    for s, rank in zip(scen, _ranks(ends)):
        s["end_debt_rank"] = rank
    return {"tool": "fiscal_scenarios", "status": "ok", "verified": True, "problem_class": r["problem_class"],
            **_hashes(r), "initial": point(r["initial"]), "baseline": base, "peak": point(r["peak"]),
            "scenarios": scen, "cite": [core_cite(r["output_sha256"], "output_sha256")]}


def fiscal_scenarios(snap, document: dict) -> dict:
    document = expand_fiscal(document)
    r = core_fiscal(document)
    v = verify_fiscal(document, r)
    if not v["verified"]:
        return _unverified("fiscal_scenarios", v)
    return summarise_fiscal(document, r)


def core_microsim(doc: dict) -> dict:
    return _canonical(microsim(doc))


def summarise_policy(doc: dict, r: dict) -> dict:
    """The reform-minus-baseline account: the change in net revenue, the Gini, FGT0 and FGT1, and each decile's
    mean gain and share of the total gain. Decile 1 is the poorest tenth of baseline per-capita disposable income.
    The certificate text is one value per module, so the citation is the output hash."""
    diff = r["difference"]

    def num(q):
        return None if q is None else display(to_fraction(q))

    deciles = [{"decile": _year(row["decile"]), "mean_gain": num(row["mean_gain"]), "share": num(row["share"])}
               for row in diff["deciles"]]
    return {"tool": "simulate_policy", "status": "ok", "verified": True, "problem_class": r["problem_class"],
            **_hashes(r), "fiscal_cost_change": num(diff["fiscal_cost"]), "gini_change": num(diff["gini"]),
            "fgt0_change": num(diff["fgt0"]), "fgt1_change": num(diff["fgt1"]), "deciles": deciles,
            "cite": [core_cite(r["output_sha256"], "output_sha256")]}


def simulate_policy(snap, document: dict) -> dict:
    r = core_microsim(document)
    v = verify_microsim(document, r)
    if not v["verified"]:
        return _unverified("simulate_policy", v)
    return summarise_policy(document, r)


# --- seeded fiscal episode ------------------------------------------------------------------------------------
# The public step() tuple has no weighted reward. The episode records it, and verify_episode checks that record,
# so the tool reads the same field the verifier rebuilds. State lives in the caller's dict, one episode book
# per trajectory: the builder and the reward each start from an empty dict.


def _book(state: dict) -> dict:
    state.setdefault("n", 0)
    state.setdefault("episodes", {})
    return state


def _rejected(tool: str, reason: str, **extra) -> dict:
    return {"tool": tool, "status": "rejected", "verified": False, "reason": reason, **extra}


def _show(q) -> str:
    """Six-place decimal, the same rendering the other tools use. Exact p/q stays in the episode, not the prompt."""
    return display(q if isinstance(q, Fraction) else Fraction(str(q)))


def _opening_state(view: dict) -> dict:
    """The opening ratios, once. Later years come back from the steps, not from this object."""
    return {"year": int(view["year"]), "debt": _show(view["debt"]), "growth": _show(view["growth"]),
            "inflation": _show(view["inflation"]), "interest": _show(view["interest"]),
            "primary_balance": _show(view["primary_balance"]), "revenue": _show(view["revenue"]),
            "shares": {name: _show(view["shares"][name]) for name in ("investment", "social", "other")},
            "real_output": _show(view["real_output"])}


def _show_bounds(config: dict) -> dict:
    """`[lo, hi]`. Share bounds that are the same interval are one pair, not three copies."""
    bounds = config["bounds"]
    pb = bounds["primary_balance"]
    shares = bounds["shares"]
    los = {_show(shares[name]["lo"]) for name in ("investment", "social", "other")}
    his = {_show(shares[name]["hi"]) for name in ("investment", "social", "other")}
    if len(los) == 1 and len(his) == 1:
        share_bounds = [los.pop(), his.pop()]
    else:
        share_bounds = {name: [_show(shares[name]["lo"]), _show(shares[name]["hi"])]
                        for name in ("investment", "social", "other")}
    return {"primary_balance": [_show(pb["lo"]), _show(pb["hi"])], "shares": share_bounds}


def _show_components(comps: dict) -> dict:
    return {key: _show(comps[key])
            for key in ("violations", "terminal_debt", "cumulative_real_output", "smoothness")}


def expand_config(config: dict) -> dict:
    """A full clara.core.simenv/0 document.

    A document that already has a baseline is returned unchanged. The short config the model sends names the
    opening year and the ratios once; growth, inflation, interest and revenue are held flat, the stock-flow
    adjustment is 0, the multipliers are the module defaults, and the four weights are 1.
    """
    if not isinstance(config, dict):
        raise InputError("config: expected an object")
    if "baseline" in config and config.get("schema_version") == INPUT_SCHEMA_VERSION:
        return config
    need = ("year", "horizon", "debt", "growth", "inflation", "interest", "primary_balance", "revenue",
            "shares", "shock", "debt_ceiling", "minimum_social_share", "maximum_annual_consolidation")
    missing = [key for key in need if key not in config]
    if missing:
        raise InputError(f"config: missing {missing}")
    horizon = int(str(config["horizon"]))
    if horizon < 1:
        raise InputError("config.horizon: expected a positive integer")

    def flat(value) -> list:
        return [str(value)] * horizon

    shares = config["shares"]
    shock = str(config["shock"])
    return {
        "schema_version": INPUT_SCHEMA_VERSION,
        "horizon": str(horizon),
        "initial": {
            "year": str(config["year"]), "debt": str(config["debt"]), "growth": str(config["growth"]),
            "inflation": str(config["inflation"]), "interest": str(config["interest"]),
            "primary_balance": str(config["primary_balance"]), "revenue": str(config["revenue"]),
            "shares": {"investment": str(shares["investment"]), "social": str(shares["social"]),
                       "other": str(shares["other"])},
        },
        "baseline": {"growth": flat(config["growth"]), "inflation": flat(config["inflation"]),
                     "interest": flat(config["interest"]), "revenue": flat(config["revenue"]),
                     "sfa": flat("0")},
        "multipliers": {"investment": core_canonical.fraction_str(DEFAULT_INVESTMENT_MULTIPLIER),
                        "primary_balance": core_canonical.fraction_str(DEFAULT_PRIMARY_BALANCE_MULTIPLIER)},
        "interest_response": {"threshold": str(config["debt"]), "slope": "0"},
        "shocks": {name: shock for name in ("growth", "inflation", "interest", "primary_balance")},
        "constraints": {"debt_ceiling": str(config["debt_ceiling"]),
                        "minimum_social_share": str(config["minimum_social_share"]),
                        "maximum_annual_consolidation": str(config["maximum_annual_consolidation"])},
        "bounds": {"primary_balance": {"lo": "-0.1", "hi": "0.1"},
                   "shares": {name: {"lo": "0", "hi": "1"} for name in ("investment", "social", "other")}},
        "weights": {name: "1" for name in ("violations", "terminal_debt", "cumulative_real_output", "smoothness")},
    }


def _realised(view: dict) -> dict:
    """This year's outcomes. The year is the step's place in the episode, not a second copy of it. The action,
    the config and earlier years are not echoed."""
    return {"debt": _show(view["debt"]), "growth": _show(view["growth"]),
            "inflation": _show(view["inflation"]), "interest": _show(view["interest"]),
            "primary_balance": _show(view["primary_balance"]), "real_output": _show(view["real_output"])}


def fiscal_env_reset(snap, state: dict, config: dict | None = None, seed: int | None = None,
                     episode: str | None = None) -> dict:
    """Open an episode. The id is the trajectory's reset count, so a replay of the same calls returns the same id.

    `episode` opens another run of that episode's config and seed. The opening state and the bounds are returned
    on the first reset of the trajectory only: a later reset is the same economy.
    """
    book = _book(state)
    if episode is not None and config is None:
        prev = book["episodes"].get(episode)
        if prev is None:
            return {"tool": "fiscal_env_reset", "status": "unknown_episode", "episode": episode}
        config, seed = prev["config"], prev["seed"]
    elif config is None or seed is None:
        return _rejected("fiscal_env_reset", "config and seed, or episode")
    else:
        try:
            config = expand_config(config)
        except (InputError, KeyError, TypeError, ValueError) as e:
            return _rejected("fiscal_env_reset", str(e))
    env = Env()
    try:
        view = env.reset(config, seed)
    except InputError as e:
        return _rejected("fiscal_env_reset", str(e))
    book["n"] += 1
    eid = f"ep-{book['n']}"
    first = book["n"] == 1
    book["episodes"][eid] = {"env": env, "config": config, "seed": seed, "actions": []}
    out = {"tool": "fiscal_env_reset", "status": "ok", "episode": eid}
    if first:
        out["state"] = _opening_state(view)
        out["bounds"] = _show_bounds(config)
    return out


def _step_cite(view: dict, comps: dict, weighted: Fraction) -> str:
    """Content id of an unfinished year. The finished year cites verify_episode's trajectory hash instead."""
    return core_canonical.sha256({"state": view, "reward_components": comps, "weighted": weighted, "done": False})


def fiscal_env_step(snap, state: dict, episode: str, action: dict) -> dict:
    """One year. A bad action leaves the generator where it was. The last year carries verify_episode's hash.

    Every year returns this year's realised ratios, the running reward and done, as short decimals, plus a cite
    id. The finished year's cite is the trajectory hash; an earlier year cites that year's own record.
    verify_episode remains the check; this dict is presentation.
    """
    book = _book(state)
    slot = book["episodes"].get(episode)
    if slot is None:
        return {"tool": "fiscal_env_step", "status": "unknown_episode", "verified": False, "episode": episode}
    env = slot["env"]
    try:
        view, comps, done = env.step(action)
    except InputError as e:
        return _rejected("fiscal_env_step", str(e), episode=episode)
    slot["actions"].append(json.loads(json.dumps(action)))
    w = slot["config"]["weights"]
    weighted = (
        -Fraction(w["violations"]) * comps["violations"]
        - Fraction(w["terminal_debt"]) * comps["terminal_debt"]
        + Fraction(w["cumulative_real_output"]) * comps["cumulative_real_output"]
        - Fraction(w["smoothness"]) * comps["smoothness"]
    )
    body = {**_realised(view), "done": done, "reward_components": _show_components(comps),
            "weighted": _show(weighted)}
    if not done:
        return {**body, "cite": [core_cite(_step_cite(view, comps, weighted), "output_sha256")]}
    claimed = json.loads(core_canonical.dumps(env.episode()))
    checked = verify_episode(slot["config"], slot["seed"], slot["actions"], claimed)
    if not checked["verified"]:
        return _rejected("fiscal_env_step", checked["reason"], episode=episode)
    return {**body, "verified": True, "cite": [core_cite(checked["trajectory_sha256"], "output_sha256")]}


# --- tools in Futuros's vocabulary ----------------------------------------------------------------------------


def resolve_metric(snap, query: str, lang: str = "en") -> dict:
    """Ranked series for words; `not_tracked` when nothing in the registry matches. No figures."""
    found = snap.registry.resolve(query)
    base = {"tool": "resolve_metric", "query": query}
    if not found:
        return dict(base, status="not_tracked", matches=[])
    return dict(base, status="ok", ambiguous=len(found) > 1, matches=[
        {"id": s, "label": SERIES[s].label[lang], "unit": SERIES[s].unit,
         "good_direction": snap.registry.good_direction(s), "source": SERIES[s].source} for s in found])


def compare_countries(snap, series: str, countries: list[str], year: int | None = None) -> dict:
    base = {"tool": "compare_countries", "series": series, "countries": list(countries), "year": year}
    if year is not None and not _in_range(snap, year):
        return dict(base, status="out_of_range", coverage=list(snap.years))
    rows, missing = [], []
    for c in countries:
        y = year if year is not None else _latest(snap, series, c)
        rec = None if y is None else _point(snap, series, c, y, country=c, year=y)
        (missing.append({"country": c, "year": year}) if rec is None else rows.append(rec))
    status = "ok" if not missing else ("partial" if rows else "missing")
    return dict(base, status=status, unit=SERIES[series].unit, rows=rows, missing=missing)


def get_data_health(snap, series: str, country: str | None = None) -> dict:
    """Coverage of one series from the snapshot view: years with a value, interior gaps, the latest value."""
    base = {"tool": "get_data_health", "series": series, "coverage": list(snap.years)}
    if country is None:
        rows, not_covered = [], []
        for c in snap.countries:
            cells = snap.series_cells(series, c)
            if not cells:
                not_covered.append(c)
                continue
            have = [y for y, v in cells if v is not None]
            rows.append({"country": c, "years_with_data": len(have), "latest_year": max(have) if have else None})
        return dict(base, status="ok", countries=rows, not_covered=not_covered)
    base["country"] = country
    cells = snap.series_cells(series, country)
    if not cells:
        return dict(base, status="not_covered")
    have = [y for y, v in cells if v is not None]
    if not have:
        return dict(base, status="no_data", years_with_data=0)
    first, last = min(have), max(have)
    gaps = [y for y in range(first, last + 1) if y not in set(have)]
    latest = _point(snap, series, country, last, year=last, unit=SERIES[series].unit)
    return dict(base, status="ok", years_in_scope=snap.years[1] - snap.years[0] + 1, years_with_data=len(have),
                first_year=first, latest_year=last, gaps=gaps, latest=latest)


def _default_year(snap, series: str, countries: list[str], need: str | None = None) -> int | None:
    """Latest scope year in which at least two of `countries` (and `need`, when given) have a value."""
    for y in range(snap.years[1], snap.years[0] - 1, -1):
        have = [c for c in countries if snap.cell(cell_id(series, c, y)) is not None]
        if len(have) >= 2 and (need is None or need in have):
            return y
    return None


def _invalid(base: dict, reason: str) -> dict:
    return dict(base, status="invalid_arguments", reason=reason)


def compute(snap, op: str, series: str, country: str | None = None, countries: list[str] | None = None,
            from_year: int | None = None, to_year: int | None = None, year: int | None = None,
            order: str | None = None, frontier: str | None = None) -> dict:
    base = {"tool": "compute", "op": op, "series": series}
    unit = SERIES[series].unit
    if op in ("change", "cagr"):
        if country is None or from_year is None or to_year is None:
            return _invalid(base, f"{op} needs country, from_year and to_year")
        base.update(country=country, from_year=from_year, to_year=to_year)
        if from_year >= to_year:
            return _invalid(base, "from_year must be before to_year")
        out = [y for y in (from_year, to_year) if not _in_range(snap, y)]
        if out:
            return dict(base, status="out_of_range", coverage=list(snap.years), years_out_of_range=out)
        pts = {y: _point(snap, series, country, y, year=y) for y in (from_year, to_year)}
        missing = [y for y, p in pts.items() if p is None]
        inputs = [p for p in pts.values() if p is not None]
        if missing:
            return dict(base, status="missing", missing_years=missing, inputs=inputs)
        v1, v2 = (to_fraction(pts[y]["value"]) for y in (from_year, to_year))
        cite = [snap.cite(cell_id(series, country, y)) for y in (from_year, to_year)]
        if op == "change":
            res = {"abs_change": display(v2 - v1), "pct_change": None if v1 <= 0 else display((v2 - v1) / v1 * 100)}
            iv = [snap.interval(cell_id(series, country, y)) for y in (from_year, to_year)]
            if all(iv):
                res["intervals_overlap"] = _overlap(*iv)
        else:
            g = cagr_percent(v1, v2, to_year - from_year)
            res = {"cagr_percent": None if g is None else display(g), "years": to_year - from_year}
        return dict(base, status="ok", unit=unit, inputs=inputs, result=dict(res, cite=cite))
    if op == "rank":
        cs = list(countries or [])
        if len(cs) < PEERS_MIN:
            return _invalid(base, "rank needs at least two countries")
        order = order or "desc"
        base.update(countries=cs, order=order)
        if year is not None and not _in_range(snap, year):
            return dict(base, status="out_of_range", coverage=list(snap.years))
        y = year if year is not None else _default_year(snap, series, cs)
        if y is None:
            return dict(base, status="missing", year=None, rows=[], missing=cs)
        vals = [(snap.cell(cell_id(series, c, y)), c) for c in cs]
        present = [(v, c) for v, c in vals if v is not None]
        missing = [c for v, c in vals if v is None]
        sign = -1 if order == "desc" else 1
        present.sort(key=lambda t: (sign * t[0], t[1]))
        rows, rank = [], 0
        for i, (v, c) in enumerate(present):
            if i == 0 or v != present[i - 1][0]:
                rank = i + 1
            rows.append(_point(snap, series, c, y, country=c, rank=rank))
        status = "ok" if len(present) >= 2 and not missing else ("partial" if len(present) >= 2 else "missing")
        return dict(base, status=status, year=y, year_rule="given" if year is not None else "latest", unit=unit,
                    rows=rows, missing=missing)
    if op == "gap_to_frontier":
        if country is None or not countries:
            return _invalid(base, "gap_to_frontier needs country and countries")
        peers = list(countries) if country in countries else list(countries) + [country]
        if len(peers) < 2:
            return _invalid(base, "gap_to_frontier needs at least one peer")
        frontier = frontier or ("min" if snap.registry.good_direction(series) == "down" else "max")
        base.update(country=country, countries=peers, frontier_direction=frontier)
        if year is not None and not _in_range(snap, year):
            return dict(base, status="out_of_range", coverage=list(snap.years))
        y = year if year is not None else _default_year(snap, series, peers, need=country)
        subject = None if y is None else _point(snap, series, country, y, country=country)
        if subject is None:
            return dict(base, status="missing", year=y, missing=[country])
        inputs = [p for p in (_point(snap, series, c, y, country=c) for c in peers) if p is not None]
        missing = [c for c in peers if snap.cell(cell_id(series, c, y)) is None]
        if len(inputs) < 2:
            return dict(base, status="missing", year=y, inputs=inputs, missing=missing)
        vals = {p["country"]: to_fraction(p["value"]) for p in inputs}
        best = max(vals.values()) if frontier == "max" else min(vals.values())
        leaders = sorted(c for c, v in vals.items() if v == best)
        sv = vals[country]
        res = {"frontier_value": next(p["value"] for p in inputs if p["country"] == leaders[0]),
               "frontier_countries": leaders, "gap_abs": display(sv - best),
               "gap_pct": None if best <= 0 else display((sv - best) / best * 100),
               "at_frontier": country in leaders,
               "cite": [snap.cite(cell_id(series, c, y)) for c in [country] + [x for x in leaders if x != country]]}
        return dict(base, status="ok" if not missing else "partial", year=y,
                    year_rule="given" if year is not None else "latest", unit=unit, inputs=inputs, missing=missing,
                    result=res)
    return _invalid(base, f"unknown op {op!r}")


EXECUTORS = {"get_indicator": get_indicator, "compare": compare, "change": change, "solve_budget": solve_budget,
             "resolve_metric": resolve_metric, "compute": compute, "compare_countries": compare_countries,
             "get_data_health": get_data_health, "appraise_projects": appraise_projects,
             "fiscal_scenarios": fiscal_scenarios, "simulate_policy": simulate_policy,
             "fiscal_env_reset": fiscal_env_reset, "fiscal_env_step": fiscal_env_step}


def execute(snap, name: str, args: dict, state: dict | None = None) -> dict:
    """Run one tool. `state` is the trajectory's episode book; only the fiscal-episode tools read it."""
    if name in STATEFUL:
        if state is None:
            raise ToolError(f"{name}: episode state is per trajectory")
        return EXECUTORS[name](snap, state, **args)
    return EXECUTORS[name](snap, **args)
