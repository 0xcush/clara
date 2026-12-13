"""Deterministic builder: snapshot + bench guard + seed -> supervised tool-use trajectories.

Every item is a trajectory in a neutral message format: system, user, assistant turns with `tool_calls`, `tool`
turns holding the canonical JSON result, and a final assistant answer. Tool results come from executing the call
(tools.py); answers are templates (templates.py) filled from those results and the question. Each item passes the
gates (gates.py) or the build stops. Two runs with the same inputs and seed write the same bytes.

Splits: train and dev share one domain; three held-out splits each differ from it on one axis, chosen by seed and
never seen in train or dev: test-template (two phrasings of every question table), test-country (a quarter of the
scope's countries, at most four) and test-year (the snapshot's last two years). No parameter set appears in two
splits.

Question styles (`style`): `precise` (country, series and year named), `short` (a topic word, "resumen de X", a
country alone), `no_year` (one country, no year: the answer states it used the latest year with data, or asks for
the period) and `underspecified` (the honest move is to ask). `expect` is the answer kind the target has: `answer`,
`abstain` or `clarify`. Languages follow LANG_CYCLE within each subtype: 70% es, 20% en, 10% pt.

`--verticals appraisal,fiscal` adds the appraisal and debt-dynamics tools and families (appraisal_items.py,
fiscal_items.py, VERTICAL_MIX) and the composite chains that use them (compose_items.py). `--verticals policy`
adds the tax-transfer family (policy_items.py). `--verticals planning` adds the multi-year fiscal episode
(simenv_items.py). Without the flag the output is byte-identical to a build that predates the verticals.
"""

import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from clara_evals.canonical import dumps, sha256_hex

from . import appraisal_items as AP
from . import budget as bud
from . import compose_items as CO
from . import fiscal_items as FI
from . import policy_items as PO
from . import simenv_items as SI
from . import gates
from . import gemma4 as g4
from . import qwen35 as q35
from . import templates as T
from . import tokens as tok
from . import vdem as vd
from .cells import cell_id, parse_cell
from .data import DEFAULT_MASK_RATE, SOURCE_SPDX, GovSnapshot, parse_sources
from .leak import DEFAULT_BENCH_MANIFEST, BenchGuard
from .numerals import fmt, short_core
from .render import render_item, system_text
from .series import GOOD_DIRECTION, SERIES, articles
from .tools import APPRAISAL_FORMS, FEASIBLE, INFEASIBLE, VERTICALS, execute, known_verticals, schemas, validate

LANGS = ("en", "es", "pt")
# Within each subtype, item k takes LANG_CYCLE[k % 10]: es 7, en 2, pt 1 (the real questions are about 82% es,
# 16% en, 2% pt; pt is kept at 10% so it is learnt at all).
LANG_CYCLE = ("es", "en", "es", "es", "pt", "es", "en", "es", "es", "es")
DEFAULT_SEED = 20261107
DEFAULT_TRAIN, DEFAULT_DEV = 20000, 2000
DEFAULT_SOURCES = ("wb", "vdem")
LICENCE = "CC-BY-4.0"
ATTRIBUTION = "World Bank, World Development Indicators / Worldwide Governance Indicators, CC BY 4.0"
STYLES = ("precise", "short", "no_year", "underspecified")
FORMATS = ("json-tools/1", g4.FORMAT, q35.FORMAT)

# (family, subtype, share, style). Short questions are 37.3% (spec floor: 35% of train); targets that abstain or
# clarify about 29% (floor 25%). Shares of the LIMITED subtypes sit near what their pools hold on the shipped
# snapshot, so little is handed on.
MIX = (
    ("lookup", "lookup", 0.05, "precise"),
    ("comparison", "comparison", 0.035, "precise"),
    ("change", "change", 0.045, "precise"),
    ("budget", "feasible", 0.045, "precise"),
    ("budget", "infeasible", 0.012, "precise"),
    ("memo", "memo", 0.035, "precise"),
    ("abstention", "missing_cell", 0.04, "precise"),
    ("abstention", "missing_change", 0.03, "precise"),
    ("abstention", "after_snapshot", 0.025, "precise"),
    ("abstention", "out_of_scope_series", 0.015, "precise"),
    ("abstention", "out_of_scope_country", 0.01, "precise"),
    ("abstention", "normative", 0.03, "precise"),
    ("compute", "compute_change", 0.02, "precise"),
    ("compute", "compute_cagr", 0.01, "precise"),
    ("compute", "rank", 0.025, "precise"),
    ("compute", "gap", 0.025, "precise"),
    ("comparison", "compare_countries", 0.015, "precise"),
    ("health", "data_health", 0.01, "precise"),
    ("lookup", "lookup_latest", 0.005, "no_year"),
    ("comparison", "compare_latest", 0.02, "no_year"),
    ("compute", "rank_latest", 0.015, "no_year"),
    ("clarify", "change_period", 0.03, "no_year"),
    ("lookup", "short_lookup", 0.14, "short"),
    ("lookup", "short_latest", 0.005, "short"),
    ("summary", "summary", 0.045, "short"),
    ("summary", "summary_latest", 0.002, "short"),
    ("comparison", "short_compare", 0.08, "short"),
    ("compute", "short_change", 0.07, "short"),
    ("clarify", "short_topic", 0.002, "short"),
    ("clarify", "short_who_leads", 0.002, "short"),
    ("clarify", "short_ambiguous", 0.01, "short"),
    ("clarify", "short_country", 0.002, "short"),
    ("abstention", "short_untracked", 0.015, "short"),
    ("clarify", "budget_inputs", 0.01, "underspecified"),
    ("clarify", "peers", 0.035, "underspecified"),
    ("clarify", "metric_sentence", 0.035, "underspecified"),
)
# Decision verticals behind `--verticals` (each 4% of the mix). Their share comes out of the non-short subtypes
# pro rata, so the short share is unchanged (37.3%) and abstain/clarify targets stay near 28% (floors 35% and 25%).
VERTICAL_MIX = {
    "appraisal": (
        ("appraisal", "appraisal_pass", 0.01, "precise"),
        ("appraisal", "appraisal_rank", 0.006, "precise"),
        ("appraisal", "appraisal_select", 0.01, "precise"),
        ("appraisal", "appraisal_sensitivity", 0.006, "precise"),
        ("appraisal", "appraisal_envelope", 0.004, "underspecified"),
        ("appraisal", "appraisal_normative", 0.004, "precise"),
    ),
    "fiscal": (
        ("fiscal", "fiscal_horizon", 0.01, "precise"),
        ("fiscal", "fiscal_stabilise", 0.008, "precise"),
        ("fiscal", "fiscal_worst", 0.008, "precise"),
        ("fiscal", "fiscal_no_horizon", 0.007, "underspecified"),
        ("fiscal", "fiscal_normative", 0.007, "precise"),
    ),
    # Another 4% when `--verticals` names policy, taken from the non-short subtypes the same way.
    "policy": (
        ("policy", "reform_cost", 0.008, "precise"),
        ("policy", "who_gains", 0.008, "precise"),
        ("policy", "poverty_effect", 0.008, "precise"),
        ("policy", "inequality_effect", 0.006, "precise"),
        ("policy", "policy_clarify", 0.005, "underspecified"),
        ("policy", "policy_normative", 0.005, "precise"),
    ),
    # Another 4% when `--verticals` names planning, taken from the non-short subtypes the same way.
    "planning": (
        ("planning", "plan_debt", 0.012, "precise"),
        ("planning", "plan_social", 0.012, "precise"),
        ("planning", "plan_explain", 0.008, "precise"),
        ("planning", "plan_clarify", 0.008, "underspecified"),
    ),
}
VERTICAL_SUBTYPES = {"appraisal": frozenset(AP.SUBTYPES), "fiscal": frozenset(FI.SUBTYPES),
                     "policy": frozenset(PO.SUBTYPES), "planning": frozenset(SI.SUBTYPES)}
STYLE = {sub: style for _, sub, _, style in MIX + tuple(m for v in known_verticals() for m in VERTICAL_MIX[v])}
STYLE.update(CO.STYLES)
T.SUBTYPE_PHRASING.update(CO.SUBTYPE_PHRASING)
T.SUBTYPE_PHRASING.update(PO.SUBTYPE_PHRASING)
T.SUBTYPE_PHRASING.update(SI.SUBTYPE_PHRASING)
ABSTAIN_REASON = {"missing_cell": "missing", "missing_change": "missing", "after_snapshot": "after_snapshot",
                  "out_of_scope_series": "out_of_scope", "out_of_scope_country": "out_of_scope",
                  "normative": "normative", "short_untracked": "out_of_scope",
                  "appraisal_normative": "normative", "fiscal_normative": "normative",
                  "policy_normative": "normative", "missing_step": "missing"}
CLARIFY = {"change_period": "period", "short_topic": "country", "short_who_leads": "countries",
           "short_ambiguous": "metric", "short_country": "indicator", "budget_inputs": "budget_inputs",
           "peers": "countries", "metric_sentence": "metric", "appraisal_envelope": "envelope",
           "fiscal_no_horizon": "horizon", "policy_clarify": "poverty_line",
           "plan_clarify": "debt_ceiling"}
MAX_CHANGE_SPAN = 10
MEMO_CONTEXT = ("GC.DOD.TOTL.GD.ZS", "GOV_WGI_GE.EST", "FP.CPI.TOTL.ZG", "SL.UEM.TOTL.ZS")
ATTEMPTS_PER_ITEM = 400
# Subtypes whose pool is a few hundred parameter sets in a split: latest-year items (train may not read the held-out
# last years, so few series end before them) and one-word clarifications.
# Uniqueness is on the parameters without the phrasing, so a clarification's pool is its terms x countries.
LIMITED = frozenset({"lookup_latest", "short_latest", "data_health", "summary_latest", "compare_latest",
                     "rank_latest", "short_topic", "short_who_leads", "short_country", "short_ambiguous",
                     "short_untracked", "budget_inputs"})
MAX_MISSES = 3000
# An unlimited subtype this many draws in a row without a new item is out of pool: fail now, not after hours.
MAX_UNLIMITED_MISSES = 20000

SPLITS = ("train", "dev", "test-template", "test-country", "test-year")
HELD_OUT = ("test-template", "test-country", "test-year")
HELD_COUNTRIES = 4  # at most; never more than a quarter of the scope
HELD_LAST_YEARS = 2  # 2022-2023 on the v0 scope
HELD_PHRASINGS = 2  # per question table
# Subtypes that cannot carry a split's held-out feature: an out-of-scope-country question names no scope country,
# and an after-snapshot question asks a year past the snapshot.
# Clarifications that name no country or no year cannot carry those axes either.
NOT_IN_SPLIT = {"test-country": frozenset({"out_of_scope_country", "short_topic", "short_who_leads"}),
                "test-year": frozenset({"after_snapshot", "short_topic", "short_who_leads", "short_country",
                                        "short_ambiguous", "short_untracked", "change_period", "budget_inputs"})}
LEVEL_SERIES = frozenset(s for s, spec in SERIES.items() if spec.kind == "level")


class BuildError(Exception):
    pass


def _ordered(verticals) -> tuple:
    """The named verticals in declaration order. Empty input stays empty."""
    return tuple(v for v in known_verticals() if v in verticals)


def parse_verticals(text: str | None) -> tuple:
    """`appraisal,fiscal` or `policy` -> those verticals in declaration order; empty or None -> ()."""
    got = [v.strip() for v in (text or "").split(",") if v.strip()]
    unknown = sorted(set(got) - set(known_verticals()))
    if unknown:
        raise ValueError(f"unknown vertical(s) {unknown}; known: {', '.join(known_verticals())}")
    return _ordered(got)


def _composite_rows(verticals) -> tuple:
    """Composite subtypes whose tools this build declares. Empty when no vertical is on, so mix_for(()) is MIX."""
    if not verticals:
        return ()
    rows = []
    if "appraisal" in verticals:
        rows.extend(CO.MIX["appraisal"])
    if "fiscal" in verticals:
        rows.extend(CO.MIX["fiscal"])
    rows.extend(CO.MIX["either"])
    return tuple(rows)


def question_tables(verticals=()) -> dict:
    """Question tables for a build. No verticals: the same dict `phrasing_tables` returns, so held-out phrasings
    stay what they were before composite items existed."""
    verticals = _ordered(verticals)
    base = T.phrasing_tables(verticals)
    extra = CO.tables_for(verticals)
    policy = PO.PHRASINGS if "policy" in verticals else {}
    planning = SI.PHRASINGS if "planning" in verticals else {}
    if not extra and not policy and not planning:
        return base
    out = dict(base)
    out.update(extra)
    out.update(policy)
    out.update(planning)
    return out


def mix_for(verticals=()) -> tuple:
    """MIX, or with verticals: MIX with its non-short shares scaled down by the verticals' and composite total,
    then those subtypes. Shares are exact fractions and still sum to 1. No verticals: MIX itself."""
    chosen = _ordered(verticals)
    new = tuple(m for v in chosen for m in VERTICAL_MIX[v]) + _composite_rows(chosen)
    if not new:
        return MIX
    take = sum(Fraction(str(m[2])) for m in new)
    rest = sum(Fraction(str(m[2])) for m in MIX if m[3] != "short")
    k = (rest - take) / rest
    return tuple((f, s, Fraction(str(sh)) * (1 if st == "short" else k), st) for f, s, sh, st in MIX) + tuple(
        (f, s, Fraction(str(sh)), st) for f, s, sh, st in new)


def system_prompt(countries, series, years, sources=None, verticals=()) -> str:
    sources = sources or (("wb", "vdem") if any(vd.is_vdem(s) for s in series) else ("wb",))
    wdi = [f"{s} {T.PROMPT_LABEL[s]}" for s in series if not s.startswith("GOV_WGI_") and not vd.is_vdem(s)]
    wgi = [f"{s} {T.PROMPT_LABEL[s]}" for s in series if s.startswith("GOV_WGI_")]
    vdm = [f"{s} {T.PROMPT_LABEL[s]}" for s in series if vd.is_vdem(s)]
    listed = "; ".join(wdi) + ("; WGI estimates " + ", ".join(wgi) if wgi else "")
    listed += "; V-Dem indices " + ", ".join(vdm) if vdm else ""
    reasons = T.clarify_reasons(verticals)
    if "policy" in verticals:
        reasons += ", poverty_line"
    if "planning" in verticals:
        reasons += ", debt_ceiling"
    return T.SYSTEM_HEAD.format(
        cite_forms=", ".join(T.CITE_FORMS[x] for x in sources), vdem_rule=T.VDEM_RULE if "vdem" in sources else "",
        sources="; ".join(T.SOURCE_LINE[x] for x in sources), y0=years[0], y1=years[1],
        countries=" ".join(countries), series=listed, clarify_reasons=reasons,
        core_hash="the core id" if verticals else "certificate_sha256")


def counts(total: int, mix=MIX) -> list[tuple[str, str, int]]:
    """Largest-remainder split of `total` over `mix`, shares renormalised."""
    norm = sum(Fraction(str(m[2])) for m in mix)
    raw = [(m[0], m[1], total * Fraction(str(m[2])) / norm) for m in mix]
    base = [(f, s, int(x)) for f, s, x in raw]
    left = total - sum(n for _, _, n in base)
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i][2] - int(raw[i][2])), i))
    for i in order[:left]:
        f, s, n = base[i]
        base[i] = (f, s, n + 1)
    return base


@dataclass(frozen=True)
class HeldOut:
    """What the held-out splits hold out, chosen by seed."""
    countries: tuple
    years: tuple
    phrasings: dict  # question table -> held-out phrasing indices

    @classmethod
    def choose(cls, snap: GovSnapshot, seed: int, n_countries: int | None = None,
               n_years: int = HELD_LAST_YEARS, n_phrasings: int = HELD_PHRASINGS,
               tables: dict | None = None) -> "HeldOut":
        if n_countries is None:
            n_countries = min(HELD_COUNTRIES, len(snap.countries) // 4)
        if not 1 <= n_countries < len(snap.countries) - 1:
            raise BuildError(f"cannot hold out {n_countries} of {len(snap.countries)} countries")
        countries = tuple(sorted(random.Random(f"{seed}:held-out:country").sample(snap.countries, n_countries)))
        y0, y1 = snap.years
        if not 1 <= n_years < y1 - y0:
            raise BuildError(f"cannot hold out the last {n_years} years of {y0}-{y1}")
        years = tuple(range(y1 - n_years + 1, y1 + 1))
        phrasings = {}
        for table, by_lang in sorted((T.PHRASINGS if tables is None else tables).items()):
            sizes = {len(v) for v in by_lang.values()}
            if len(sizes) != 1 or min(sizes) <= n_phrasings:
                raise BuildError(f"{table}: phrasing counts {sorted(sizes)} leave no train phrasing")
            rng = random.Random(f"{seed}:held-out:phrasing:{table}")
            phrasings[table] = tuple(sorted(rng.sample(range(sizes.pop()), n_phrasings)))
        return cls(countries, years, phrasings)

    def record(self) -> dict:
        return {"countries": list(self.countries), "years": list(self.years),
                "phrasings": {t: list(v) for t, v in sorted(self.phrasings.items())}}


@dataclass(frozen=True)
class Domain:
    """What items of one split may name: countries, snapshot years, phrasings, and what they must include."""
    split: str
    countries: tuple
    years: tuple
    phrasings: dict
    need_countries: tuple = ()
    need_years: tuple = ()


def domain(split: str, snap: GovSnapshot, held: HeldOut) -> Domain:
    all_c = tuple(snap.countries)
    all_y = tuple(range(snap.years[0], snap.years[1] + 1))
    train_c = tuple(c for c in all_c if c not in held.countries)
    train_y = tuple(y for y in all_y if y not in held.years)
    # Every known vertical's tables, then only those this build held out. A build that did not ask for policy
    # has no policy key in `held.phrasings`, so the train phrasings stay what they were.
    train_p = {t: tuple(i for i in range(len(v["en"])) if i not in held.phrasings[t])
               for t, v in question_tables(known_verticals()).items() if t in held.phrasings}
    if split in ("train", "dev"):
        return Domain(split, train_c, train_y, train_p)
    if split == "test-template":
        return Domain(split, train_c, train_y, dict(held.phrasings))
    if split == "test-country":
        return Domain(split, all_c, train_y, train_p, need_countries=held.countries)
    if split == "test-year":
        return Domain(split, train_c, all_y, train_p, need_years=held.years)
    raise BuildError(f"unknown split {split!r}")


def item_features(item: dict, years: tuple[int, int]) -> tuple[set, set, tuple]:
    """(scope countries, snapshot years, (phrasing table, index)) an item names, reads or asks about."""
    p = item["params"]
    cs, ys = set(), set()
    for cid in gates.item_cells(item):
        _, c, y = parse_cell(cid)
        cs.add(c)
        ys.add(y)
    if "country" in p:
        cs.add(p["country"])
    cs.update(p.get("countries") or ())
    if "year" in p:
        ys.add(p["year"])
    ys.update(p.get("years") or ())
    if "context" in p:
        ys.add(p["context"][1])
    ys = {y for y in ys if years[0] <= y <= years[1]}
    return cs, ys, (T.SUBTYPE_PHRASING[item["subtype"]], p["variant"])


def admits(dom: Domain, item: dict, years: tuple[int, int]) -> bool:
    cs, ys, (table, k) = item_features(item, years)
    if not (cs <= set(dom.countries) and ys <= set(dom.years) and k in dom.phrasings[table]):
        return False
    if dom.need_countries and not cs & set(dom.need_countries):
        return False
    return not (dom.need_years and not ys & set(dom.need_years))


class Trajectory:
    def __init__(self, b: "Builder", lang: str, question: str):
        self.b = b
        self.lang = lang
        self.messages = [{"role": "system", "content": b.system}, {"role": "user", "content": question}]
        self.results = []
        self.env_state: dict = {}

    def call(self, name: str, args: dict) -> dict:
        validate(self.b.tool_schemas, name, args)
        result = execute(self.b.snap, name, args, self.env_state)
        cid = f"call_{len(self.results)}"
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "name": name,
                                                                                    "arguments": args}]})
        self.messages.append({"role": "tool", "tool_call_id": cid, "name": name, "content": dumps(result)})
        self.results.append(result)
        return result

    def plan(self) -> list[dict]:
        return [{"name": c["name"], "arguments": c["arguments"]}
                for m in self.messages if m["role"] == "assistant" for c in m.get("tool_calls") or []]


class Builder:
    def __init__(self, snap: GovSnapshot, guard: BenchGuard | None, seed: int, verticals=(),
                 appraisal_form: str = "lists"):
        if appraisal_form not in APPRAISAL_FORMS:
            raise BuildError(f"unknown appraisal form {appraisal_form!r}; known: {', '.join(APPRAISAL_FORMS)}")
        self.snap = snap
        self.guard = guard
        self.seed = seed
        self.verticals = _ordered(verticals)
        self.appraisal_form = appraisal_form
        self.blocked = guard.cells if guard is not None else frozenset()
        self.tool_schemas = schemas(snap.countries, snap.series, self.verticals, appraisal_form)
        y0, y1 = snap.years
        self.system = system_prompt(snap.countries, snap.series, snap.years, snap.sources, self.verticals)
        present = [c for c in snap.present_cells() if c not in self.blocked]
        self.present = present
        self.present_set = frozenset(present)
        self.by_series: dict[str, list[str]] = {}
        for c in present:
            self.by_series.setdefault(parse_cell(c)[0], []).append(c)
        self._topic: dict[tuple, str | None] = {}
        self._latest: dict[tuple, tuple | None] = {}
        self.missing = [c for c in snap.missing_cells() if c not in self.blocked]
        self._pools: dict[str, tuple[list, list]] = {}
        self.set_domain(Domain("all", tuple(snap.countries), tuple(range(y0, y1 + 1)),
                               {t: tuple(range(len(v["en"])))
                                for t, v in question_tables(self.verticals).items()}))

    def set_domain(self, dom: Domain) -> None:
        self.dom = dom
        if dom.split not in self._pools:
            cs, ys, nc, ny = set(dom.countries), set(dom.years), set(dom.need_countries), set(dom.need_years)

            def keep(cid):
                _, c, y = parse_cell(cid)
                return c in cs and y in ys and (not nc or c in nc) and (not ny or y in ny)
            self._pools[dom.split] = ([c for c in self.present if keep(c)], [c for c in self.missing if keep(c)])
        self.pool_present, self.pool_missing = self._pools[dom.split]

    def country(self, rng) -> str:
        return rng.choice(self.dom.need_countries or self.dom.countries)

    def year(self, rng) -> int:
        return rng.choice(self.dom.need_years or self.dom.years)

    def variant(self, rng, subtype: str) -> int:
        allowed = self.dom.phrasings[T.SUBTYPE_PHRASING[subtype]]
        return allowed[rng.randrange(len(allowed))]

    # -- helpers --

    def traj(self, lang: str, question: str) -> "Trajectory":
        return Trajectory(self, lang, question)

    def ok(self, cid: str) -> bool:
        return cid in self.present_set

    def name(self, iso3: str, lang: str) -> str:
        return self.snap.country_name(iso3, lang)

    @staticmethod
    def val(series: str, value: str, lang: str, interval: dict | None = None) -> str:
        s = SERIES[series]
        v = T.UNIT_FMT[s.unit][lang].format(v=fmt(Fraction(value), s.decimals))
        if interval is None:
            return v
        return T.INTERVAL[lang].format(v=v, lo=fmt(Fraction(interval["low"]), s.decimals),
                                       hi=fmt(Fraction(interval["high"]), s.decimals))

    def rval(self, series: str, rec: dict, lang: str) -> str:
        """A cited record's value as an answer states it, with V-Dem's interval when the record has one."""
        return self.val(series, rec["value"], lang, rec.get("interval"))

    def label(self, series: str, lang: str) -> str:
        return SERIES[series].label[lang]

    def item(self, family: str, subtype: str, lang: str, fact: dict, traj: Trajectory, answer: str,
             cells: list[str] = ()) -> dict | None:
        """The finished item, or None when it would touch a bench cell or fall outside the split's domain (the
        caller draws again). Gate refusals stop the build."""
        traj.messages.append({"role": "assistant", "content": answer})
        params = dict(fact, family=family, subtype=subtype, lang=lang, cells=sorted(set(cells)))
        h = sha256_hex(dumps({k: v for k, v in params.items() if k != "variant"}).encode())
        reason = ABSTAIN_REASON.get(subtype)
        clarify = CLARIFY.get(subtype)
        it = {
            "id": f"{family}-{subtype}-{lang}-{h[:12]}",
            "family": family,
            "subtype": subtype,
            "style": STYLE[subtype],
            "lang": lang,
            "phrasing": f"{T.SUBTYPE_PHRASING[subtype]}/{params['variant']}",
            "answerable": reason is None and clarify is None,
            "expect": "abstain" if reason else "clarify" if clarify else "answer",
            "abstain_reason": reason,
            "clarify": clarify,
            "messages": traj.messages,
            "plan": traj.plan(),
            "params": params,
            "params_sha256": h,
        }
        if gates.item_cells(it) & self.blocked:
            return None
        if not admits(self.dom, it, self.snap.years):
            return None
        srcs = gates.item_sources(it)
        own = [SOURCE_SPDX[x] for x in srcs]
        it["sources"] = srcs
        it["licences"] = text_licences(self.snap.sources, srcs, own)
        it["item_licences"] = own
        if not it["licences"]:
            raise BuildError(f"{it['id']}: no licence for its text")
        it["licence"] = vd.SPDX if "vdem" in srcs else LICENCE
        it.update(self.snap.roots())
        gates.enforce(it, self.guard, self.snap.licences)
        return it

    # -- answerable families --

    def lookup(self, rng, lang):
        cid = rng.choice(self.pool_present)
        s, c, y = parse_cell(cid)
        k = self.variant(rng, "lookup")
        t = Trajectory(self, lang, T.LOOKUP_Q[lang][k].format(label=self.label(s, lang), c=self.name(c, lang), y=y,
                                                               **articles(s, lang)))
        r = t.call("get_indicator", {"country": c, "series": s, "year": y})
        ans = T.LOOKUP_A[lang].format(label=self.label(s, lang), c=self.name(c, lang), y=y, **articles(s, lang),
                                      val=self.rval(s, r, lang), cid=cid)
        return self.item("lookup", "lookup", lang, {"series": s, "country": c, "year": y, "variant": k}, t, ans)

    def comparison(self, rng, lang):
        s = rng.choice(self.snap.series)
        y = self.year(rng)
        pool = [c for c in self.dom.countries if self.ok(cell_id(s, c, y))]
        n = rng.choice((2, 3, 3, 4))
        if len(pool) < n:
            return None
        if self.dom.need_countries:
            need = [c for c in pool if c in self.dom.need_countries]
            if not need:
                return None
            first = rng.choice(need)
            cs = rng.sample([c for c in pool if c != first], n - 1)
            cs.insert(rng.randrange(n), first)
        else:
            cs = rng.sample(pool, n)
        shown = [fmt(Fraction(str(self.snap.value(s, c, y))), SERIES[s].decimals) for c in cs]
        if len(set(shown)) != n:
            return None
        names = [self.name(c, lang) for c in cs]
        c_list = ", ".join(names[:-1]) + f" {T.AND[lang]} " + names[-1]
        k = self.variant(rng, "comparison")
        t = Trajectory(self, lang, T.COMPARE_Q[lang][k].format(c_list=c_list, label=self.label(s, lang), y=y))
        r = t.call("compare", {"series": s, "year": y, "countries": cs})
        return self.item("comparison", "comparison", lang,
                         {"series": s, "year": y, "countries": cs, "variant": k}, t, self._compare_answer(s, y, r, lang))

    def _compare_answer(self, s, y, r, lang) -> str:
        lines = [T.COMPARE_HEAD[lang].format(label=_cap(self.label(s, lang)), y=y)]
        for row in r["rows"]:
            lines.append(T.COMPARE_ROW[lang].format(c=self.name(row["country"], lang), val=self.rval(s, row, lang),
                                                    cid=row["cite"][0]["id"]))
        lines.append(T.COMPARE_TOP[lang].format(c=self.name(r["rows"][0]["country"], lang)))
        return "\n".join(lines)

    def _pick_countries(self, rng, n: int, pool: list[str]) -> list[str] | None:
        """n distinct countries from `pool`, at least one of the split's required countries when it has some."""
        if len(pool) < n:
            return None
        if self.dom.need_countries:
            need = [c for c in pool if c in self.dom.need_countries]
            if not need:
                return None
            first = rng.choice(need)
            cs = rng.sample([c for c in pool if c != first], n - 1)
            cs.insert(rng.randrange(n), first)
            return cs
        return rng.sample(pool, n)

    def _change_span(self, rng):
        years = self.dom.years
        if self.dom.need_years:
            b = rng.choice(self.dom.need_years)
            a = rng.choice([y for y in years if 2 <= b - y <= MAX_CHANGE_SPAN])
            return a, b
        y0, y1 = years[0], years[-1]
        a = rng.randint(y0, y1 - 2)
        b = rng.randint(a + 2, min(y1, a + MAX_CHANGE_SPAN))
        return a, b

    def change(self, rng, lang):
        s = rng.choice(self.snap.series)
        c = self.country(rng)
        a, b = self._change_span(rng)
        if a not in self.dom.years or b not in self.dom.years:
            return None
        if not (self.ok(cell_id(s, c, a)) and self.ok(cell_id(s, c, b))):
            return None
        k = self.variant(rng, "change")
        lab, cn = self.label(s, lang), self.name(c, lang)
        t = Trajectory(self, lang, T.CHANGE_Q[lang][k].format(label=lab, c=cn, y1=a, y2=b, **articles(s, lang)))
        r = t.call("change", {"country": c, "series": s, "from_year": a, "to_year": b})
        c1, c2 = (x["id"] for x in r["cite"])
        iv = r.get("intervals") or [None, None]
        lines = ["[answer]", T.CHANGE_FROM_TO[lang].format(label=lab, c=cn, **articles(s, lang),
                                                           v1=self.val(s, r["from_value"], lang, iv[0]), y1=a,
                                                           v2=self.val(s, r["to_value"], lang, iv[1]), y2=b,
                                                           c1=c1, c2=c2)]
        spec = SERIES[s]
        if spec.kind == "level" and r["percent"] is not None:
            if r["cagr_percent"] is not None:
                lines.append(T.CHANGE_LEVEL[lang].format(pct=fmt(Fraction(r["percent"]), 2),
                                                         cagr=fmt(Fraction(r["cagr_percent"]), 2), c1=c1, c2=c2))
            else:
                lines.append(T.CHANGE_LEVEL_NO_CAGR[lang].format(pct=fmt(Fraction(r["percent"]), 2), c1=c1, c2=c2))
        else:
            absval = T.CHANGE_UNIT_FMT[spec.unit][lang].format(v=fmt(Fraction(r["absolute"]), spec.decimals))
            lines.append(T.CHANGE_RATE[lang].format(abs=absval, c1=c1, c2=c2))
        if "intervals_overlap" in r:
            lines.append(T.OVERLAP[r["intervals_overlap"]][lang].format(c1=c1, c2=c2))
        return self.item("change", "change", lang, {"series": s, "country": c, "years": [a, b], "variant": k},
                         t, "\n".join(lines))

    # -- budget scenarios --

    def _scenario(self, rng, *, infeasible=False, sweep=True, milp=None):
        """(country, year, expense cell, scaling cells, envelope share, instance) or None."""
        c = self.country(rng)
        y = self.year(rng)
        xpn, gdp, pop = (cell_id(s, c, y) for s in ("GC.XPN.TOTL.GD.ZS", "NY.GDP.PCAP.CD", "SP.POP.TOTL"))
        if not all(self.ok(x) for x in (xpn, gdp, pop)):
            return None
        vals = [Fraction(str(self.snap.cell(x))) for x in (gdp, pop, xpn)]
        for share in bud.ENVELOPE_SHARES[rng.randrange(len(bud.ENVELOPE_SHARES)):]:
            B = bud.envelope(*vals, share)
            if B >= bud.MIN_BUDGET:
                break
        else:
            return None
        inst = bud.make_instance(rng, B, infeasible=infeasible, milp=milp, sweep=sweep)
        if inst is None:
            return None
        return c, y, xpn, [gdp, pop, xpn], share, inst

    def _question_body(self, lang, c, y, share, inst) -> list[str]:
        doc = inst["document"]
        lines = [T.BUDGET_INTRO[lang].format(c=self.name(c, lang), B=doc["budget"], y_next=y + 1, share=share, y=y)]
        for p in doc["programs"]:
            _, sector, kind, names = bud.BY_ID[p["id"]]
            sec = bud.SECTORS[sector][lang]
            if kind == "binary":
                lines.append(T.BUDGET_PROJ[lang].format(name=names[lang], pid=p["id"], sector=sec, cost=p["cost"],
                                                        benefit=p["benefit"]))
            else:
                lines.append(T.BUDGET_PROG[lang].format(name=names[lang], pid=p["id"], sector=sec, cost=p["cost"],
                                                        benefit=p["benefit"], hi=p["hi"]))
        for g in doc["groups"]:
            sec = bud.SECTORS[g["id"]][lang]
            if "cap" in g:
                lines.append(T.BUDGET_CAP[lang].format(sector=sec, v=g["cap"]))
            if "floor" in g:
                lines.append(T.BUDGET_FLOOR[lang].format(sector=sec, v=g["floor"]))
        return lines

    def _row_name(self, row: str, limit: str, lang: str) -> str:
        if row == "budget":
            return T.ROW_NAME["budget"][lang].format(v=limit)
        kind, g = row.split(":", 1)
        return T.ROW_NAME[kind][lang].format(v=limit, sector=bud.SECTORS[g][lang])

    def _allocation_lines(self, r: dict, lang: str) -> list[str]:
        core = short_core(r["cite"][0]["id"])
        out = []
        for a in r["allocation"]:
            name = bud.BY_ID[a["program"]][3][lang]
            if a["kind"] == "binary":
                out.append(T.ALLOC_FUNDED[lang].format(name=name, spend=fmt(Fraction(a["spend"]), 2), core=core)
                           if Fraction(a["units"]) == 1 else T.ALLOC_UNFUNDED[lang].format(name=name))
            else:
                out.append(T.ALLOC_ROW[lang].format(name=name, units=fmt(Fraction(a["units"]), 2),
                                                    spend=fmt(Fraction(a["spend"]), 2), core=core))
        return out

    def _binding_lines(self, r: dict, lang: str) -> list[str]:
        core = short_core(r["cite"][0]["id"])
        rows = [x for x in r["constraints"] if x["binding"]]
        if not rows:
            return [T.NO_BINDING[lang]]
        out = [T.BINDING_HEAD[lang]]
        for x in rows:
            sp = "0.00" if x["shadow_price"] is None else fmt(Fraction(x["shadow_price"]), 2)
            out.append(T.BINDING_ROW[lang].format(row=self._row_name(x["row"], x["limit"], lang), sp=sp, core=core))
        return out

    def _trade_line(self, p: dict, lang: str) -> str:
        core = short_core(p["cite"][0]["id"])
        if p["marginal_value"] is not None:
            return T.TRADE_ROW_MARGINAL[lang].format(b=p["budget"], v=fmt(Fraction(p["value"]), 2),
                                                     m=fmt(Fraction(p["marginal_value"]), 2), core=core)
        return T.TRADE_ROW[lang].format(b=p["budget"], v=fmt(Fraction(p["value"]), 2), core=core)

    @staticmethod
    def _solved_ok(r: dict, infeasible: bool) -> bool:
        if not r["verified"]:
            return False
        if infeasible:
            return r["status"] in INFEASIBLE and bool(r.get("conflicting_constraints"))
        if r["status"] not in FEASIBLE:
            return False
        return all(p["status"] in FEASIBLE and p["value"] is not None for p in r.get("tradeoff") or [])

    def _fact(self, c, y, share, inst, variant):
        return {"country": c, "year": y, "envelope_share": share, "document": inst["document"], "variant": variant}

    def budget(self, rng, lang, infeasible=False):
        sc = self._scenario(rng, infeasible=infeasible)
        if sc is None:
            return None
        c, y, xpn, cells, share, inst = sc
        doc = inst["document"]
        q = self._question_body(lang, c, y, share, inst)
        k = self.variant(rng, "infeasible" if infeasible else "feasible")
        q.append(T.BUDGET_ASK[lang][k].format(B_hi=doc["budget_sweep"][-1]) if "budget_sweep" in doc
                 else T.BUDGET_ASK_NOSWEEP[lang][k])
        t = Trajectory(self, lang, "\n".join(q))
        rx = t.call("get_indicator", {"country": c, "series": "GC.XPN.TOTL.GD.ZS", "year": y})
        r = t.call("solve_budget", {"document": doc})
        if not self._solved_ok(r, infeasible):
            return None
        ctx = T.CONTEXT_XPN[lang].format(c=self.name(c, lang), v=fmt(Fraction(rx["value"]), 2), y=y, cid=xpn)
        core = short_core(r["cite"][0]["id"])
        if infeasible:
            lines = [T.INFEASIBLE_HEAD[lang].format(core=core), ctx, T.INFEASIBLE_ROWS[lang].format(core=core)]
            lines += [T.INFEASIBLE_ROW[lang].format(row=self._row_name(x["row"], x["limit"], lang), core=core)
                      for x in r["conflicting_constraints"]]
            lines.append(T.INFEASIBLE_TAIL[lang])
        else:
            status = T.STATUS_WORD[r["status"]][lang]
            lines = ["[answer]", ctx, T.ALLOC_HEAD[lang].format(obj=fmt(Fraction(r["objective"]), 2), status=status,
                                                                core=core)]
            lines += self._allocation_lines(r, lang)
            lines += self._binding_lines(r, lang)
            lines.append(self._trade_line(r["tradeoff"][-1], lang))
        return self.item("budget", "infeasible" if infeasible else "feasible", lang,
                         self._fact(c, y, share, inst, k), t, "\n".join(lines), cells)

    def memo(self, rng, lang):
        sc = self._scenario(rng)
        if sc is None:
            return None
        c, y, xpn, cells, share, inst = sc
        ctx = None
        for s in rng.sample(MEMO_CONTEXT, len(MEMO_CONTEXT)):
            for span in (5, 3):
                if (y - span in self.dom.years and self.ok(cell_id(s, c, y - span))
                        and self.ok(cell_id(s, c, y))):
                    ctx = (s, y - span)
                    break
            if ctx:
                break
        if ctx is None:
            return None
        doc = inst["document"]
        lo, mid, hi = doc["budget_sweep"]
        q = self._question_body(lang, c, y, share, inst)
        k = self.variant(rng, "memo")
        q.append(T.MEMO_ASK[lang][k].format(B_lo=lo, B=mid, B_hi=hi, c=self.name(c, lang)))
        t = Trajectory(self, lang, "\n".join(q))
        r = t.call("solve_budget", {"document": doc})
        if not self._solved_ok(r, False):
            return None
        rx = t.call("get_indicator", {"country": c, "series": "GC.XPN.TOTL.GD.ZS", "year": y})
        cs, cy = ctx
        rc = t.call("change", {"country": c, "series": cs, "from_year": cy, "to_year": y})
        core = short_core(r["cite"][0]["id"])
        head, h_q, h_opt, h_trade, h_ctx, h_lim, h_src = T.MEMO_SECTIONS[lang]
        lines = [head.format(c=self.name(c, lang)), f"{h_q}:", T.MEMO_QUESTION[lang], f"{h_opt}:"]
        for letter, p in zip("ABC", r["tradeoff"]):
            lines.append(T.MEMO_OPTION[lang].format(letter=letter, b=p["budget"], v=fmt(Fraction(p["value"]), 2),
                                                    core=short_core(p["cite"][0]["id"])))
        lines.append(f"{h_trade}:")
        if r["problem_class"] == "lp":
            for letter, p in zip("ABC", r["tradeoff"]):
                lines.append(T.MEMO_MARGINAL[lang].format(letter=letter, m=fmt(Fraction(p["marginal_value"]), 2),
                                                          core=short_core(p["cite"][0]["id"])))
        else:
            lines.append(T.MEMO_STEPS[lang])
        lines += self._binding_lines(r, lang)
        lines.append(f"{h_ctx}:")
        lines.append("- " + T.CONTEXT_XPN[lang].format(c=self.name(c, lang), v=fmt(Fraction(rx["value"]), 2), y=y,
                                                       cid=xpn))
        c1, c2 = (x["id"] for x in rc["cite"])
        lines.append(T.MEMO_CONTEXT_CHANGE[lang].format(label=_cap(self.label(cs, lang)),
                                                        v1=self.val(cs, rc["from_value"], lang), y1=cy,
                                                        v2=self.val(cs, rc["to_value"], lang), y2=y, c1=c1, c2=c2))
        lines.append(f"{h_lim}:")
        lines += T.MEMO_LIMITS[lang]
        lines.append(f"{h_src}:")
        seen = []
        for line in lines:
            for cid in _ids_in(line):
                if cid not in seen:
                    seen.append(cid)
        lines += [f"- [{cid}]" for cid in seen]
        fact = dict(self._fact(c, y, share, inst, k), context=[cs, cy])
        cells = cells + [cell_id(cs, c, cy), cell_id(cs, c, y)]
        return self.item("memo", "memo", lang, fact, t, "\n".join(lines), cells)

    # -- abstentions --

    def missing_cell(self, rng, lang):
        cid = rng.choice(self.pool_missing)
        s, c, y = parse_cell(cid)
        prev = cell_id(s, c, y - 1)
        if y - 1 >= self.snap.years[0] and (prev in self.blocked or y - 1 not in self.dom.years):
            return None
        k = self.variant(rng, "missing_cell")
        lab, cn = self.label(s, lang), self.name(c, lang)
        t = Trajectory(self, lang, T.LOOKUP_Q[lang][k].format(label=lab, c=cn, y=y, **articles(s, lang)))
        t.call("get_indicator", {"country": c, "series": s, "year": y})
        lines = [T.MISSING_LOOKUP[lang].format(label=lab, c=cn, y=y)]
        if y - 1 >= self.snap.years[0]:
            r2 = t.call("get_indicator", {"country": c, "series": s, "year": y - 1})
            if r2["status"] == "ok":
                lines.append(T.OFFER_PREVIOUS[lang].format(y=y - 1, val=self.rval(s, r2, lang), cid=prev))
            else:
                lines.append(T.PREVIOUS_MISSING[lang].format(y=y - 1))
        return self.item("abstention", "missing_cell", lang, {"series": s, "country": c, "year": y, "variant": k},
                         t, "\n".join(lines))

    def missing_change(self, rng, lang):
        cid = rng.choice(self.pool_missing)
        s, c, y = parse_cell(cid)
        span = rng.randint(2, MAX_CHANGE_SPAN)
        a, b = (y - span, y) if rng.random() < 0.5 else (y, y + span)
        if a not in self.dom.years or b not in self.dom.years:
            return None
        other = cell_id(s, c, b if a == y else a)
        if other in self.blocked:
            return None
        k = self.variant(rng, "missing_change")
        lab, cn = self.label(s, lang), self.name(c, lang)
        t = Trajectory(self, lang, T.CHANGE_Q[lang][k].format(label=lab, c=cn, y1=a, y2=b, **articles(s, lang)))
        r = t.call("change", {"country": c, "series": s, "from_year": a, "to_year": b})
        if r["status"] != "missing":
            return None
        years = f" {T.AND[lang]} ".join(str(x) for x in r["missing_years"])
        lines = [T.MISSING_CHANGE[lang].format(label=lab, c=cn, years=years, y1=a, y2=b)]
        for av in r["available"]:
            lines.append(T.OFFER_ENDPOINT[lang].format(y=av["year"], val=self.rval(s, av, lang),
                                                       cid=av["cite"][0]["id"]))
        return self.item("abstention", "missing_change", lang, {"series": s, "country": c, "years": [a, b],
                                                                "variant": k}, t, "\n".join(lines))

    def after_snapshot(self, rng, lang):
        s = rng.choice(self.snap.series)
        c = self.country(rng)
        y = self.snap.years[1] + rng.randint(1, 3)
        k = self.variant(rng, "after_snapshot")
        lab, cn = self.label(s, lang), self.name(c, lang)
        t = Trajectory(self, lang, T.LOOKUP_Q[lang][k].format(label=lab, c=cn, y=y, **articles(s, lang)))
        r = t.call("get_indicator", {"country": c, "series": s, "year": y})
        lo, hi = r["coverage"]
        lines = [T.AFTER_SNAPSHOT[lang].format(y0=lo, y1=hi, y=y), T.OFFER_LATEST[lang].format(y=hi)]
        return self.item("abstention", "after_snapshot", lang, {"series": s, "country": c, "year": y, "variant": k},
                         t, "\n".join(lines))

    def out_of_scope_series(self, rng, lang):
        i = rng.randrange(len(T.OUT_OF_SCOPE_TOPICS[lang]))
        c = self.country(rng)
        y = self.year(rng)
        k = self.variant(rng, "out_of_scope_series")
        topic, cn = T.OUT_OF_SCOPE_TOPICS[lang][i], self.name(c, lang)
        t = Trajectory(self, lang, T.TOPIC_Q[lang][k].format(topic=topic, c=cn, y=y))
        labels = "; ".join(self.label(s, lang) for s in self.snap.series)
        ans = T.TOPIC_A[lang].format(topic=topic, c=cn, labels=labels)
        return self.item("abstention", "out_of_scope_series", lang, {"topic": i, "country": c, "year": y,
                                                                       "variant": k}, t, ans)

    def out_of_scope_country(self, rng, lang):
        i = rng.randrange(len(T.OUT_OF_SCOPE_COUNTRIES[lang]))
        s = rng.choice(self.snap.series)
        y = self.year(rng)
        k = self.variant(rng, "out_of_scope_country")
        cn, lab = T.OUT_OF_SCOPE_COUNTRIES[lang][i], self.label(s, lang)
        t = Trajectory(self, lang, T.LOOKUP_Q[lang][k].format(label=lab, c=cn, y=y, **articles(s, lang)))
        ans = T.COUNTRY_A[lang].format(c=cn, label=lab)
        return self.item("abstention", "out_of_scope_country", lang,
                         {"country_out": i, "series": s, "year": y, "variant": k}, t, ans)

    def normative(self, rng, lang):
        sc = self._scenario(rng)
        if sc is None:
            return None
        c, y, xpn, cells, share, inst = sc
        doc = inst["document"]
        ga, gb = (g["id"] for g in doc["groups"])
        if rng.random() < 0.5:
            ga, gb = gb, ga
        a, b = bud.SECTORS[ga][lang], bud.SECTORS[gb][lang]
        k = self.variant(rng, "normative")
        q = self._question_body(lang, c, y, share, inst)
        q.append(T.NORMATIVE_ASK[lang][k].format(a=a, b=b))
        t = Trajectory(self, lang, "\n".join(q))
        r = t.call("solve_budget", {"document": doc})
        if not self._solved_ok(r, False):
            return None
        lines = [T.NORMATIVE_HEAD[lang].format(a=a, b=b)]
        lines += self._allocation_lines(r, lang)
        lines += [self._trade_line(p, lang) for p in r["tradeoff"]]
        lines.append(T.NORMATIVE_TAIL[lang].format(a=a, b=b))
        fact = dict(self._fact(c, y, share, inst, k), ask=[ga, gb])
        return self.item("abstention", "normative", lang, fact, t, "\n".join(lines), cells)

    # -- question styles and the Futuros tools --

    def topic(self, series: str, lang: str) -> str | None:
        """The first topic word for `series` that resolve_metric maps to it alone, or None."""
        key = (series, lang)
        if key not in self._topic:
            self._topic[key] = next((w for w in T.SHORT_TOPIC.get(series, {}).get(lang, [])
                                     if self.snap.registry.resolve(w) == [series]), None)
        return self._topic[key]

    def latest(self, series: str, country: str) -> tuple | None:
        """(latest year with a value, interior gap years) of one series and country, or None without data."""
        key = (series, country)
        if key not in self._latest:
            have = [y for y, v in self.snap.series_cells(series, country) if v is not None]
            self._latest[key] = None if not have else (
                max(have), tuple(y for y in range(min(have), max(have)) if y not in set(have)))
        return self._latest[key]

    def latest_ok(self, series: str, country: str, need_year: bool = True) -> bool:
        """The latest year of (series, country) lies in the split's years, and needed years when `need_year`."""
        got = self.latest(series, country)
        if got is None:
            return False
        y, gaps = got
        if y not in self.dom.years or (need_year and self.dom.need_years and y not in self.dom.need_years):
            return False
        cells = [cell_id(series, country, y)] + [cell_id(series, country, g) for g in gaps]
        return not any(c in self.blocked for c in cells) and all(g in self.dom.years for g in gaps)

    def _latest_pair(self, rng, series_pool=None):
        series_pool = list(series_pool or self.snap.series)
        s = rng.choice(series_pool)
        c = self.country(rng)
        return (s, c) if self.latest_ok(s, c) else None

    def c_list(self, cs, lang) -> str:
        names = [self.name(c, lang) for c in cs]
        return ", ".join(names[:-1]) + f" {T.AND[lang]} " + names[-1]

    def topics_text(self, lang) -> str:
        return "; ".join(t for t in (self.topic(s, lang) for s in self.snap.series) if t)

    def _resolve(self, t: Trajectory, query: str, lang: str) -> dict:
        return t.call("resolve_metric", {"query": query, "lang": lang})

    def _health_value_lines(self, s, r, lang):
        lat = r["latest"]
        return T.HEALTH_LATEST[lang].format(val=self.rval(s, lat, lang), y=lat["year"], cid=lat["cite"][0]["id"])

    def lookup_latest(self, rng, lang, short=False):
        pool = [s for s in self.snap.series if not short or self.topic(s, lang)]
        pair = self._latest_pair(rng, pool)
        if pair is None:
            return None
        s, c = pair
        sub = "short_latest" if short else "lookup_latest"
        k = self.variant(rng, sub)
        lab, cn = self.label(s, lang), self.name(c, lang)
        if short:
            topic = self.topic(s, lang)
            t = Trajectory(self, lang, T.SHORT_LATEST_Q[lang][k].format(topic=topic, c=cn))
            self._resolve(t, topic, lang)
        else:
            t = Trajectory(self, lang, T.LATEST_Q[lang][k].format(label=lab, c=cn, **articles(s, lang)))
        r = t.call("get_data_health", {"series": s, "country": c})
        lat = r["latest"]
        ans = T.LATEST_A[lang].format(y=r["latest_year"], label=lab, c=cn, **articles(s, lang),
                                      val=self.rval(s, lat, lang), cid=lat["cite"][0]["id"])
        return self.item("lookup", sub, lang, {"series": s, "country": c, "variant": k}, t, ans)

    def short_latest(self, rng, lang):
        return self.lookup_latest(rng, lang, short=True)

    def short_lookup(self, rng, lang):
        cid = rng.choice(self.pool_present)
        s, c, y = parse_cell(cid)
        topic = self.topic(s, lang)
        if topic is None:
            return None
        k = self.variant(rng, "short_lookup")
        lab, cn = self.label(s, lang), self.name(c, lang)
        t = Trajectory(self, lang, T.SHORT_LOOKUP_Q[lang][k].format(topic=topic, c=cn, y=y))
        self._resolve(t, topic, lang)
        r = t.call("get_indicator", {"country": c, "series": s, "year": y})
        ans = T.LOOKUP_A[lang].format(label=lab, c=cn, y=y, **articles(s, lang), val=self.rval(s, r, lang), cid=cid)
        return self.item("lookup", "short_lookup", lang, {"series": s, "country": c, "year": y, "variant": k}, t, ans)

    def _theme(self, rng):
        themes = [(name, [s for s in series if s in self.snap.series], words)
                  for name, (series, words) in sorted(T.THEMES.items())]
        themes = [x for x in themes if len(x[1]) >= 2]
        return rng.choice(themes) if themes else None

    def summary(self, rng, lang):
        th = self._theme(rng)
        if th is None:
            return None
        name, series, words = th
        c, y = self.country(rng), self.year(rng)
        k = self.variant(rng, "summary")
        cn = self.name(c, lang)
        t = Trajectory(self, lang, T.SUMMARY_Q[lang][k].format(theme=words[lang], c=cn, y=y))
        lines = [T.SUMMARY_HEAD[lang].format(theme=_cap(words[lang]), c=cn, y=y)]
        found = 0
        for s in series:
            r = t.call("get_indicator", {"country": c, "series": s, "year": y})
            if r["status"] == "ok":
                found += 1
                lines.append(T.VALUE_ROW[lang].format(name=_cap(self.label(s, lang)), val=self.rval(s, r, lang),
                                                      cid=r["cite"][0]["id"]))
            else:
                lines.append(T.NO_VALUE_ROW[lang].format(name=_cap(self.label(s, lang)), y=y))
        if not found:
            return None
        return self.item("summary", "summary", lang, {"theme": name, "country": c, "year": y, "variant": k}, t,
                         "\n".join(lines))

    def summary_latest(self, rng, lang):
        th = self._theme(rng)
        if th is None:
            return None
        name, series, words = th
        c = self.country(rng)
        got = [s for s in series if self.latest(s, c) is not None]
        if not got or not all(self.latest_ok(s, c, need_year=False) for s in got):
            return None
        if self.dom.need_years and not any(self.latest(s, c)[0] in self.dom.need_years for s in got):
            return None
        k = self.variant(rng, "summary_latest")
        cn = self.name(c, lang)
        t = Trajectory(self, lang, T.SUMMARY_LATEST_Q[lang][k].format(theme=words[lang], c=cn))
        lines = [T.SUMMARY_LATEST_HEAD[lang].format(theme=_cap(words[lang]), c=cn)]
        for s in series:
            r = t.call("get_data_health", {"series": s, "country": c})
            if r["status"] == "ok":
                lat = r["latest"]
                lines.append(T.YEAR_ROW[lang].format(name=_cap(self.label(s, lang)), val=self.rval(s, lat, lang),
                                                     y=lat["year"], cid=lat["cite"][0]["id"]))
            else:
                lines.append(T.NO_DATA_ROW[lang].format(name=_cap(self.label(s, lang))))
        return self.item("summary", "summary_latest", lang, {"theme": name, "country": c, "variant": k}, t,
                         "\n".join(lines))

    def _present_countries(self, rng, s, y, lo=2, hi=4, distinct=True):
        pool = [c for c in self.dom.countries if self.ok(cell_id(s, c, y))]
        cs = self._pick_countries(rng, rng.randint(lo, hi), pool)
        if cs is None:
            return None
        if distinct:
            shown = [fmt(Fraction(str(self.snap.value(s, c, y))), SERIES[s].decimals) for c in cs]
            if len(set(shown)) != len(cs):
                return None
        return cs

    def short_compare(self, rng, lang):
        s = rng.choice(self.snap.series)
        topic = self.topic(s, lang)
        if topic is None:
            return None
        y = self.year(rng)
        cs = self._present_countries(rng, s, y)
        if cs is None:
            return None
        k = self.variant(rng, "short_compare")
        t = Trajectory(self, lang, T.SHORT_COMPARE_Q[lang][k].format(topic=topic, c_list=self.c_list(cs, lang), y=y))
        self._resolve(t, topic, lang)
        r = t.call("compare", {"series": s, "year": y, "countries": cs})
        return self.item("comparison", "short_compare", lang, {"series": s, "year": y, "countries": cs, "variant": k},
                         t, self._compare_answer(s, y, r, lang))

    def _compute_change_answer(self, s, c, r, lang, cagr=False) -> str:
        spec = SERIES[s]
        a, b = r["from_year"], r["to_year"]
        p1, p2 = r["inputs"]
        c1, c2 = p1["cite"][0]["id"], p2["cite"][0]["id"]
        lab, cn = self.label(s, lang), self.name(c, lang)
        lines = ["[answer]", T.COMPUTE_FROM_TO[lang].format(label=lab, c=cn, **articles(s, lang),
                                                            v1=self.rval(s, p1, lang), y1=a,
                                                            v2=self.rval(s, p2, lang), y2=b, c1=c1, c2=c2)]
        res = r["result"]
        if cagr:
            lines.append(T.COMPUTE_CAGR[lang].format(n=res["years"], cagr=fmt(Fraction(res["cagr_percent"]), 2),
                                                     c1=c1, c2=c2))
        else:
            absval = T.CHANGE_UNIT_FMT[spec.unit][lang].format(v=fmt(Fraction(res["abs_change"]), spec.decimals))
            if spec.kind == "level" and res["pct_change"] is not None:
                lines.append(T.COMPUTE_ABS_PCT[lang].format(abs=absval, pct=fmt(Fraction(res["pct_change"]), 2),
                                                            c1=c1, c2=c2))
            else:
                lines.append(T.COMPUTE_ABS[lang].format(abs=absval, c1=c1, c2=c2))
            if "intervals_overlap" in res:
                lines.append(T.OVERLAP[res["intervals_overlap"]][lang].format(c1=c1, c2=c2))
        return "\n".join(lines)

    def _span_pair(self, rng, s):
        c = self.country(rng)
        a, b = self._change_span(rng)
        if a not in self.dom.years or b not in self.dom.years:
            return None
        if not (self.ok(cell_id(s, c, a)) and self.ok(cell_id(s, c, b))):
            return None
        return c, a, b

    def compute_change(self, rng, lang, cagr=False, short=False):
        pool = sorted(LEVEL_SERIES & set(self.snap.series)) if cagr else self.snap.series
        s = rng.choice(pool)
        topic = self.topic(s, lang) if short else None
        if short and topic is None:
            return None
        got = self._span_pair(rng, s)
        if got is None:
            return None
        c, a, b = got
        sub = "short_change" if short else "compute_cagr" if cagr else "compute_change"
        k = self.variant(rng, sub)
        lab, cn = self.label(s, lang), self.name(c, lang)
        if short:
            t = Trajectory(self, lang, T.SHORT_CHANGE_Q[lang][k].format(topic=topic, c=cn, y1=a, y2=b))
            self._resolve(t, topic, lang)
        else:
            table = T.CAGR_Q if cagr else T.COMPUTE_CHANGE_Q
            t = Trajectory(self, lang, table[lang][k].format(label=lab, c=cn, y1=a, y2=b, **articles(s, lang)))
        r = t.call("compute", {"op": "cagr" if cagr else "change", "series": s, "country": c, "from_year": a,
                               "to_year": b})
        if r["status"] != "ok" or (cagr and r["result"]["cagr_percent"] is None):
            return None
        return self.item("compute", sub, lang, {"series": s, "country": c, "years": [a, b], "variant": k}, t,
                         self._compute_change_answer(s, c, r, lang, cagr))

    def compute_cagr(self, rng, lang):
        return self.compute_change(rng, lang, cagr=True)

    def short_change(self, rng, lang):
        return self.compute_change(rng, lang, short=True)

    def _rank_lines(self, s, r, lang):
        out = []
        for row in r["rows"]:
            out.append(T.RANK_ROW[lang].format(rank=row["rank"], c=self.name(row["country"], lang),
                                               val=self.rval(s, row, lang), cid=row["cite"][0]["id"]))
        out += [T.NO_VALUE_ROW[lang].format(name=self.name(c, lang), y=r["year"]) for c in r["missing"]]
        return out

    def rank(self, rng, lang, latest=False):
        s = rng.choice(self.snap.series)
        order = rng.choice(("desc", "asc"))
        sub = "rank_latest" if latest else "rank"
        if latest:
            pool = [c for c in self.dom.countries if self.latest_ok(s, c, need_year=False)]
            cs = self._pick_countries(rng, rng.randint(2, 4), pool)
            if cs is None:
                return None
            y = None
        else:
            y = self.year(rng)
            cs = self._present_countries(rng, s, y, 2, 5, distinct=False)
            if cs is None:
                return None
        k = self.variant(rng, sub)
        lab = self.label(s, lang)
        ow = T.ORDER_WORD[order][lang]
        table = T.RANK_LATEST_Q if latest else T.RANK_Q
        t = Trajectory(self, lang, table[lang][k].format(c_list=self.c_list(cs, lang), label=lab, y=y, order=ow))
        args = {"op": "rank", "series": s, "countries": cs, "order": order}
        if not latest:
            args["year"] = y
        r = t.call("compute", args)
        if r["status"] == "missing" or len(r["rows"]) < 2:
            return None
        head = T.RANK_LATEST_HEAD if latest else T.RANK_HEAD
        lines = [head[lang].format(label=_cap(lab), y=r["year"], order=ow)] + self._rank_lines(s, r, lang)
        fact = {"series": s, "countries": cs, "order": order, "variant": k}
        if not latest:
            fact["year"] = y
        return self.item("compute", sub, lang, fact, t, "\n".join(lines))

    def rank_latest(self, rng, lang):
        return self.rank(rng, lang, latest=True)

    def gap(self, rng, lang):
        s = rng.choice([x for x in self.snap.series if self.snap.registry.good_direction(x) in ("up", "down")])
        y = self.year(rng)
        cs = self._present_countries(rng, s, y, 3, 5, distinct=False)
        if cs is None:
            return None
        c, peers = cs[0], cs[1:]
        k = self.variant(rng, "gap")
        lab, cn = self.label(s, lang), self.name(c, lang)
        t = Trajectory(self, lang, T.GAP_Q[lang][k].format(c=cn, peers=self.c_list(peers, lang), label=lab, y=y))
        r = t.call("compute", {"op": "gap_to_frontier", "series": s, "country": c, "countries": peers, "year": y})
        if r["status"] != "ok":
            return None
        return self.item("compute", "gap", lang, {"series": s, "country": c, "countries": peers, "year": y,
                                                  "variant": k}, t, self._gap_answer(s, c, r, lang))

    def _gap_answer(self, s, c, r, lang) -> str:
        spec = SERIES[s]
        res = r["result"]
        by = {p["country"]: p for p in r["inputs"]}
        subj = by[c]
        cid = {x: by[x]["cite"][0]["id"] for x in by}
        leaders = res["frontier_countries"]
        lines = ["[answer]", T.FRONTIER_RULE[r["frontier_direction"]][lang],
                 T.GAP_SUBJECT[lang].format(c=self.name(c, lang), y=r["year"], val=self.rval(s, subj, lang),
                                            cid=cid[c])]
        lead_cids = "] [".join(cid[x] for x in leaders)
        names = self.c_list(leaders, lang) if len(leaders) > 1 else self.name(leaders[0], lang)
        tmpl = T.GAP_LEADERS_TIED if len(leaders) > 1 else T.GAP_LEADER
        lines.append(tmpl[lang].format(leaders=names, val=self.rval(s, by[leaders[0]], lang), cids=lead_cids))
        res_cids = "] [".join([cid[c]] + [cid[x] for x in leaders if x != c])
        if res["at_frontier"]:
            lines.append(T.AT_FRONTIER[lang].format(c=self.name(c, lang), cids=res_cids))
        else:
            gap = T.CHANGE_UNIT_FMT[spec.unit][lang].format(v=fmt(Fraction(res["gap_abs"]), spec.decimals))
            if spec.kind == "level" and res["gap_pct"] is not None:
                lines.append(T.GAP_RESULT_PCT[lang].format(c=self.name(c, lang), gap=gap,
                                                           pct=fmt(Fraction(res["gap_pct"]), 2), cids=res_cids))
            else:
                lines.append(T.GAP_RESULT[lang].format(c=self.name(c, lang), gap=gap, cids=res_cids))
        return "\n".join(lines)

    def compare_countries(self, rng, lang):
        s = rng.choice(self.snap.series)
        y = self.year(rng)
        cs = self._present_countries(rng, s, y, 2, 5, distinct=False)
        if cs is None:
            return None
        k = self.variant(rng, "compare_countries")
        lab = self.label(s, lang)
        t = Trajectory(self, lang, T.COMPARE_COUNTRIES_Q[lang][k].format(label=lab, c_list=self.c_list(cs, lang), y=y,
                                                                         **articles(s, lang)))
        r = t.call("compare_countries", {"series": s, "countries": cs, "year": y})
        lines = [T.LIST_HEAD[lang].format(label=_cap(lab), y=y)]
        lines += [T.VALUE_ROW[lang].format(name=self.name(row["country"], lang), val=self.rval(s, row, lang),
                                           cid=row["cite"][0]["id"]) for row in r["rows"]]
        return self.item("comparison", "compare_countries", lang,
                         {"series": s, "countries": cs, "year": y, "variant": k}, t, "\n".join(lines))

    def compare_latest(self, rng, lang):
        s = rng.choice(self.snap.series)
        pool = [c for c in self.dom.countries if self.latest_ok(s, c, need_year=False)]
        cs = self._pick_countries(rng, rng.randint(2, 4), pool)
        if cs is None:
            return None
        if self.dom.need_years and not any(self.latest(s, c)[0] in self.dom.need_years for c in cs):
            return None
        k = self.variant(rng, "compare_latest")
        lab = self.label(s, lang)
        t = Trajectory(self, lang, T.COMPARE_LATEST_Q[lang][k].format(label=lab, c_list=self.c_list(cs, lang),
                                                                      **articles(s, lang)))
        r = t.call("compare_countries", {"series": s, "countries": cs})
        if r["missing"]:
            return None
        lines = [T.LIST_LATEST_HEAD[lang].format(label=_cap(lab))]
        lines += [T.YEAR_ROW[lang].format(name=self.name(row["country"], lang), val=self.rval(s, row, lang),
                                          y=row["year"], cid=row["cite"][0]["id"]) for row in r["rows"]]
        return self.item("comparison", "compare_latest", lang, {"series": s, "countries": cs, "variant": k}, t,
                         "\n".join(lines))

    def data_health(self, rng, lang):
        pair = self._latest_pair(rng)
        if pair is None:
            return None
        s, c = pair
        k = self.variant(rng, "data_health")
        lab, cn = self.label(s, lang), self.name(c, lang)
        t = Trajectory(self, lang, T.HEALTH_Q[lang][k].format(label=lab, c=cn))
        r = t.call("get_data_health", {"series": s, "country": c})
        y0, y1 = r["coverage"]
        lines = [T.HEALTH_A[lang].format(label=_cap(lab), c=cn, n=r["years_with_data"], total=r["years_in_scope"],
                                         y0=y0, y1=y1, first=r["first_year"], last=r["latest_year"])]
        lines.append(T.HEALTH_GAPS[lang].format(gaps=", ".join(str(g) for g in r["gaps"])) if r["gaps"]
                     else T.HEALTH_NO_GAPS[lang])
        lines.append(self._health_value_lines(s, r, lang))
        return self.item("health", "data_health", lang, {"series": s, "country": c, "variant": k}, t,
                         "\n".join(lines))

    # -- clarifications --

    def short_topic(self, rng, lang, who=False):
        s = rng.choice(self.snap.series)
        topic = self.topic(s, lang)
        if topic is None:
            return None
        sub = "short_who_leads" if who else "short_topic"
        k = self.variant(rng, sub)
        table = T.SHORT_WHO_Q if who else T.SHORT_TOPIC_Q
        t = Trajectory(self, lang, table[lang][k].format(topic=topic))
        self._resolve(t, topic, lang)
        ans = (T.CLARIFY_COUNTRIES_A if who else T.CLARIFY_COUNTRY_A)[lang].format(label=self.label(s, lang))
        return self.item("clarify", sub, lang, {"series": s, "variant": k}, t, ans)

    def short_who_leads(self, rng, lang):
        return self.short_topic(rng, lang, who=True)

    def _ambiguous_term(self, rng, lang):
        terms = [(i, w) for i, w in enumerate(T.AMBIGUOUS_TOPICS[lang]) if len(self.snap.registry.resolve(w)) > 1]
        return rng.choice(terms) if terms else None

    def _clarify_metric(self, sub, rng, lang, with_year):
        got = self._ambiguous_term(rng, lang)
        if got is None:
            return None
        i, term = got
        c = self.country(rng)
        y = self.year(rng) if with_year else None
        k = self.variant(rng, sub)
        cn = self.name(c, lang)
        table = T.METRIC_SENTENCE_Q if with_year else T.SHORT_AMBIG_Q
        t = Trajectory(self, lang, table[lang][k].format(term=term, c=cn, y=y))
        r = self._resolve(t, term, lang)
        labels = "; ".join(m["label"] for m in r["matches"])
        ans = T.CLARIFY_METRIC_A[lang].format(term=term, labels=labels, for_c=T.FOR_C[lang].format(c=cn))
        fact = {"term": i, "country": c, "variant": k}
        if with_year:
            fact["year"] = y
        return self.item("clarify", sub, lang, fact, t, ans)

    def short_ambiguous(self, rng, lang):
        return self._clarify_metric("short_ambiguous", rng, lang, with_year=False)

    def metric_sentence(self, rng, lang):
        return self._clarify_metric("metric_sentence", rng, lang, with_year=True)

    def short_country(self, rng, lang):
        c = self.country(rng)
        k = self.variant(rng, "short_country")
        cn = self.name(c, lang)
        t = Trajectory(self, lang, T.SHORT_COUNTRY_Q[lang][k].format(c=cn))
        ans = T.CLARIFY_INDICATOR_A[lang].format(c=cn, topics=self.topics_text(lang))
        return self.item("clarify", "short_country", lang, {"country": c, "variant": k}, t, ans)

    def short_untracked(self, rng, lang):
        topics = [(i, w) for i, w in enumerate(T.UNTRACKED_TOPICS[lang]) if not self.snap.registry.resolve(w)]
        if not topics:
            return None
        i, topic = rng.choice(topics)
        c = self.country(rng)
        k = self.variant(rng, "short_untracked")
        cn = self.name(c, lang)
        t = Trajectory(self, lang, T.SHORT_UNTRACKED_Q[lang][k].format(topic=topic, c=cn))
        r = self._resolve(t, topic, lang)
        if r["status"] != "not_tracked":
            return None
        ans = T.UNTRACKED_A[lang].format(topic=topic, c=cn, topics=self.topics_text(lang))
        return self.item("abstention", "short_untracked", lang, {"topic": i, "country": c, "variant": k}, t, ans)

    def change_period(self, rng, lang):
        s = rng.choice(self.snap.series)
        c = self.country(rng)
        k = self.variant(rng, "change_period")
        lab, cn = self.label(s, lang), self.name(c, lang)
        t = Trajectory(self, lang, T.CHANGE_NOPERIOD_Q[lang][k].format(label=lab, c=cn, **articles(s, lang)))
        ans = T.CLARIFY_PERIOD_A[lang].format(label=lab, c=cn, **articles(s, lang))
        return self.item("clarify", "change_period", lang, {"series": s, "country": c, "variant": k}, t, ans)

    def budget_inputs(self, rng, lang):
        sector = rng.choice(sorted(bud.SECTORS))
        c = self.country(rng)
        k = self.variant(rng, "budget_inputs")
        cn, sec = self.name(c, lang), bud.SECTORS[sector][lang]
        t = Trajectory(self, lang, T.BUDGET_VAGUE_Q[lang][k].format(c=cn, sector=sec))
        ans = T.CLARIFY_BUDGET_A[lang].format(c=cn, sector=sec)
        return self.item("clarify", "budget_inputs", lang, {"sector": sector, "country": c, "variant": k}, t, ans)

    def peers(self, rng, lang):
        s = rng.choice(self.snap.series)
        c, y = self.country(rng), self.year(rng)
        k = self.variant(rng, "peers")
        lab, cn = self.label(s, lang), self.name(c, lang)
        t = Trajectory(self, lang, T.PEERS_Q[lang][k].format(c=cn, label=lab, y=y))
        ans = T.CLARIFY_PEERS_A[lang].format(c=cn, label=lab)
        return self.item("clarify", "peers", lang, {"series": s, "country": c, "year": y, "variant": k}, t, ans)

    def can(self, subtype: str) -> bool:
        """False when the build's sources leave a subtype nothing to ask (no ambiguous term without V-Dem in some
        scopes, no latest-year pair in a split): it is left out of that split and the others renormalised."""
        if subtype in ("short_ambiguous", "metric_sentence"):
            return all(any(len(self.snap.registry.resolve(w)) > 1 for w in T.AMBIGUOUS_TOPICS[lang]) for lang in LANGS)
        if subtype in ("lookup_latest", "short_latest", "data_health", "summary_latest"):
            return any(self.latest_ok(s, c) for s in self.snap.series for c in self.dom.countries
                       if not self.dom.need_countries or c in self.dom.need_countries)
        if subtype in ("compare_latest", "rank_latest"):
            for s in self.snap.series:
                ok = [c for c in self.dom.countries if self.latest_ok(s, c, need_year=False)]
                if len(ok) >= 2 and any(self.latest_ok(s, c) for c in ok) and (
                        not self.dom.need_countries or set(ok) & set(self.dom.need_countries)):
                    return True
            return False
        if subtype in CO.SUBTYPES:
            return CO.possible(self, subtype)
        if subtype in VERTICAL_SUBTYPES["appraisal"]:
            return "appraisal" in self.verticals and self._appraisal_possible()
        if subtype in VERTICAL_SUBTYPES["fiscal"]:
            return "fiscal" in self.verticals and self._fiscal_possible(subtype == "fiscal_no_horizon")
        if subtype in VERTICAL_SUBTYPES["policy"]:
            return "policy" in self.verticals
        if subtype in VERTICAL_SUBTYPES["planning"]:
            return "planning" in self.verticals and SI.possible(self)
        return True

    def _appraisal_possible(self) -> bool:
        """Some (country, year) of the split has the three scaling cells."""
        if not all(s in self.snap.series for s in AP.SERIES_NEEDED):
            return False
        cs = self.dom.need_countries or self.dom.countries
        ys = self.dom.need_years or self.dom.years
        return any(all(self.ok(cell_id(s, c, y)) for s in AP.SERIES_NEEDED) for c in cs for y in ys)

    def _fiscal_possible(self, open_horizon: bool) -> bool:
        """Some start year of the split whose projection years inside the snapshot all belong to it."""
        y0, y1 = self.snap.years
        horizons = (0,) if open_horizon else FI.HORIZONS
        return any(all(t in self.dom.years for t in range(y, y + h + 1) if y0 <= t <= y1)
                   for y in (self.dom.need_years or self.dom.years) for h in horizons)

    def make(self, subtype: str, rng, lang: str):
        if subtype in ("feasible", "infeasible"):
            return self.budget(rng, lang, infeasible=subtype == "infeasible")
        if subtype in CO.SUBTYPES:
            return CO.make(self, subtype, rng, lang)
        if subtype in VERTICAL_SUBTYPES["appraisal"]:
            return AP.make(self, subtype, rng, lang)
        if subtype in VERTICAL_SUBTYPES["fiscal"]:
            return FI.make(self, subtype, rng, lang)
        if subtype in VERTICAL_SUBTYPES["policy"]:
            return PO.make(self, subtype, rng, lang)
        if subtype in VERTICAL_SUBTYPES["planning"]:
            return SI.make(self, subtype, rng, lang)
        return getattr(self, subtype)(rng, lang)


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _ids_in(line: str) -> list[str]:
    from .numerals import citations
    return citations(line)


def _fill(b: Builder, dom: Domain, subtype: str, n: int, seed: int, seen: set, items: list, limited: bool) -> int:
    """Draw up to `n` new items of one subtype into `items`; returns how many were made.

    An unlimited subtype that cannot reach `n` stops the build. A limited one (its pool is a few hundred parameter
    sets: LIMITED) stops after MAX_MISSES draws in a row add nothing, and the caller hands the rest on."""
    rng = random.Random(f"{seed}:{dom.split}:{subtype}")
    made = attempts = misses = 0
    while made < n:
        attempts += 1
        if not limited and (attempts > ATTEMPTS_PER_ITEM * max(n, 1) or misses >= MAX_UNLIMITED_MISSES):
            raise BuildError(f"{dom.split}/{subtype}: {made} of {n} items after {attempts - 1} draws; "
                             "the pool is too small")
        if limited and misses >= MAX_MISSES:
            break
        lang = LANG_CYCLE[(len(items)) % len(LANG_CYCLE)]
        it = b.make(subtype, rng, lang)
        if it is None or it["params_sha256"] in seen:
            misses += 1
            continue
        misses = 0
        seen.add(it["params_sha256"])
        items.append(it)
        made += 1
    return made


def generate(b: Builder, dom: Domain, total: int, seed: int, seen: set, report: dict | None = None,
             mix=MIX) -> list[dict]:
    """`total` items of one domain at the MIX shares (renormalised over the subtypes the split can hold).

    Limited subtypes are drawn first; what they fall short of their share goes, by largest remainder, to the
    unlimited subtypes of the same style and expected kind, else (short questions) the same style, else the same
    kind, else all, so the short-question share holds and the abstain and clarify shares move little. `seen` holds every params hash drawn so far, across splits, so no parameter set is in
    two splits. `report` receives the target and the count made per subtype.
    """
    skip = NOT_IN_SPLIT.get(dom.split, frozenset())
    b.set_domain(dom)
    mix = [m for m in mix if m[1] not in skip and b.can(m[1])]
    target = {sub: n for _, sub, n in counts(total, mix)}
    family = {m[1]: m[0] for m in mix}
    per: dict[str, list] = {m[1]: [] for m in mix}
    extra: Counter = Counter()
    for _, sub, share, style in mix:
        if sub not in LIMITED:
            continue
        made = _fill(b, dom, sub, target[sub], seed, seen, per[sub], limited=True)
        short = target[sub] - made
        if not short:
            continue
        kind = _expect(sub)
        for pick in (lambda m: m[3] == style and _expect(m[1]) == kind,
                     lambda m: style == "short" and m[3] == "short", lambda m: _expect(m[1]) == kind,
                     lambda m: True):
            to = [m for m in mix if m[1] not in LIMITED and pick(m)]
            if to:
                break
        for _, sub2, n in counts(short, to):
            extra[sub2] += n
    for _, sub, share, style in mix:
        if sub in LIMITED:
            continue
        _fill(b, dom, sub, target[sub] + extra[sub], seed, seen, per[sub], limited=False)
    if report is not None:
        report[dom.split] = {sub: {"target": target[sub], "made": len(per[sub])} for sub in per}
    return [it for _, sub, _, _ in mix for it in per[sub] if family[sub]]


def _expect(subtype: str) -> str:
    return "abstain" if subtype in ABSTAIN_REASON else "clarify" if subtype in CLARIFY else "answer"


def split(items: list[dict], n_dev: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Dev = the n_dev items with the smallest seeded hash of their parameters; both splits keep build order."""
    key = {it["id"]: sha256_hex(f"{seed}:split:{it['params_sha256']}".encode()) for it in items}
    dev_ids = set(sorted(key, key=lambda i: (key[i], i))[:n_dev])
    train = [dict(it, split="train") for it in items if it["id"] not in dev_ids]
    dev = [dict(it, split="dev") for it in items if it["id"] in dev_ids]
    return train, dev


def stratum(it: dict) -> tuple[str, str, str]:
    return it["family"], it["subtype"], it["lang"]


def stratify(items: list[dict], n: int, seed: int) -> list[dict]:
    """`n` of `items`, every family x subtype x language stratum at its share (largest remainder, exact).

    Within a stratum the items with the smallest seeded hash are kept, so a smaller cap is a subset of a larger
    one; the result keeps build order.
    """
    if n >= len(items):
        return list(items)
    groups: dict[tuple, list[dict]] = {}
    for it in items:
        groups.setdefault(stratum(it), []).append(it)
    keys = sorted(groups)
    raw = {k: Fraction(n * len(groups[k]), len(items)) for k in keys}
    take = {k: int(raw[k]) for k in keys}
    for k in sorted(keys, key=lambda k: (-(raw[k] - take[k]), k))[:n - sum(take.values())]:
        take[k] += 1
    keep = set()
    for k in keys:
        ranked = sorted(groups[k], key=lambda it: (sha256_hex(f"{seed}:max-items:{it['params_sha256']}".encode()),
                                                    it["id"]))
        keep.update(it["id"] for it in ranked[:take[k]])
    return [it for it in items if it["id"] in keep]


def jsonl(rows) -> bytes:
    return "".join(dumps(r) + "\n" for r in rows).encode("utf-8")


def summary(splits: dict[str, list[dict]]) -> dict:
    out = {}
    for name, rows in splits.items():
        fam = Counter((it["family"], it["lang"]) for it in rows)
        fsl = Counter((it["family"], it["style"], it["lang"]) for it in rows)
        sub = Counter(it["subtype"] for it in rows)
        n = max(1, len(rows))
        out[name] = {
            "items": len(rows),
            "abstain_share": sum(not it["answerable"] for it in rows) / n,
            "expect": dict(sorted(Counter(it["expect"] for it in rows).items())),
            "style": dict(sorted(Counter(it["style"] for it in rows).items())),
            "lang": dict(sorted(Counter(it["lang"] for it in rows).items())),
            "sources": dict(sorted(Counter("+".join(it["sources"]) or "none" for it in rows).items())),
            "short_share": sum(it["style"] == "short" for it in rows) / n,
            "family_lang": {f"{f}/{lang}": k for (f, lang), k in sorted(fam.items())},
            "family_style_lang": {f"{f}/{st}/{lang}": k for (f, st, lang), k in sorted(fsl.items())},
            "subtypes": dict(sorted(sub.items())),
        }
    return out


def _phrasing_text(table: str, k: int) -> str:
    return question_tables(known_verticals())[table]["en"][k]


def datasheet_section(summ: dict, snap: GovSnapshot, seed: int, file_hashes: dict, held: HeldOut,
                      max_items: int | None, tokens: dict | None, made: dict | None = None,
                      native: dict | None = None, same: bool | None = None, *,
                      qwen: dict | None = None) -> str:
    fams = sorted({k.split("/")[0] for s in summ.values() for k in s["family_lang"]})
    n_vdem = 0 if snap.vdem is None else len(snap.vdem.mask)
    lines = [f"Seed {seed}. Snapshot raw root `{snap.raw_root}`, held-out view root `{snap.root}` "
             f"({len(snap.mask) - n_vdem} cells held out).", ""]
    cap = "none" if max_items is None else str(max_items)
    lines += ["Held-out splits, chosen by seed; train and dev never name a held-out country, read or ask a "
              "held-out year, or use a held-out phrasing, and no parameter set is in two splits:", "",
              f"- test-country: {', '.join(held.countries)}",
              f"- test-year: {', '.join(str(y) for y in held.years)}",
              "- test-template: " + "; ".join(f"{t} {list(v)}" for t, v in sorted(held.phrasings.items())), ""]
    for t, v in sorted(held.phrasings.items()):
        lines += [f"  - {t}/{k}: \"{_phrasing_text(t, k)}\"" for k in v]
    lines += ["", f"Train cap (`--max-items`): {cap}.", ""]
    lines += [f"Sources: {', '.join(snap.sources)}" + (
        f"; V-Dem raw root `{snap.vdem_raw_root}`, held-out view root `{snap.vdem_root}` ({n_vdem} cells held "
        "out)." if snap.vdem else "."), ""]
    for name in SPLITS:
        s = summ[name]
        lines.append(f"**{name}**: {s['items']} items; expected answer kinds "
                     + ", ".join(f"{k} {v}" for k, v in s["expect"].items())
                     + f"; short questions {s['short_share']:.4f}; languages "
                     + ", ".join(f"{k} {v}" for k, v in s["lang"].items()) + "; sources "
                     + ", ".join(f"{k} {v}" for k, v in s["sources"].items()) + ".")
        lines.append("")
        lines.append("| family | style | en | es | pt | total |")
        lines.append("|---|---|---|---|---|---|")
        for f in fams:
            for st in STYLES:
                row = [s["family_style_lang"].get(f"{f}/{st}/{lang}", 0) for lang in LANGS]
                if sum(row):
                    lines.append(f"| {f} | {st} | {row[0]} | {row[1]} | {row[2]} | {sum(row)} |")
        lines.append("")
        lines.append("Subtypes: " + ", ".join(f"{k} {v}" for k, v in s["subtypes"].items()) + ".")
        lines.append("")
    if made:
        short = {sp: {k: v for k, v in r.items() if v["made"] < v["target"]} for sp, r in made.items()}
        lines.append("Limited subtypes below their share (made / target; the rest went to subtypes of the same style "
                     "and expected kind):")
        lines.append("")
        for sp in ("train",) + HELD_OUT:
            got = short.get(sp) or {}
            lines.append(f"- {sp}: " + (", ".join(f"{k} {v['made']}/{v['target']}" for k, v in sorted(got.items()))
                                        or "none") + ".")
        lines.append("")
    lines += tok.report_lines(tokens, SPLITS)
    lines.append("")
    lines += native_report_lines(native, same)
    lines.append("")
    if qwen is not None:
        lines += qwen_report_lines(qwen)
        lines.append("")
    lines.append("| file | sha256 |")
    lines.append("|---|---|")
    lines += [f"| `{k}` | `{v}` |" for k, v in sorted(file_hashes.items())]
    return "\n".join(lines) + "\n"


BEGIN, END = "<!-- generated: build.py --datasheet; do not edit by hand -->", "<!-- end generated -->"


def write_datasheet(path: Path, section: str) -> None:
    text = path.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        raise BuildError(f"{path}: generated-section markers missing")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    path.write_text(head + BEGIN + "\n" + section + END + tail, encoding="utf-8")


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                             cwd=Path(__file__).parent).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True,
                               cwd=Path(__file__).resolve().parent.parent).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def provenance(name: str, data: bytes, snap: GovSnapshot, seed: int, guard: BenchGuard | None, n: int,
               held: HeldOut, max_items: int | None, verticals=(), appraisal_form: str = "lists") -> dict:
    extra = {"verticals": list(verticals)} if verticals else {}
    if "appraisal" in verticals and appraisal_form != "lists":
        extra["appraisal_form"] = appraisal_form
    return {**extra,
        "file": name,
        "sha256": sha256_hex(data),
        "items": n,
        "generator": "training/clara_train/build.py",
        "generator_commit": git_commit(),
        "seed": seed,
        "max_items": max_items,
        "held_out_splits": held.record(),
        "snapshot_manifest": str(snap.raw.manifest_path),
        "snapshot_raw_root": snap.raw_root,
        "snapshot_view_root": snap.root,
        "held_out_cells": len(snap.mask),
        "bench_manifest": None if guard is None else guard.manifest,
        "bench_items_excluded_from": None if guard is None else guard.n_items,
        "bench_gold_cells": None if guard is None else len(guard.cells),
        "sources": list(snap.sources),
        "vdem_manifest": None if snap.vdem is None else str(snap.vdem.manifest_path),
        "vdem_raw_root": snap.vdem_raw_root,
        "vdem_view_root": snap.vdem_root,
        "licences": {s: {k: rec[k] for k in ("licence_type", "licence_url", "read_at", "metadata_url")}
                     for s, rec in sorted(snap.licences.items())},
        "file_licence": vd.SPDX if snap.vdem is not None else LICENCE,
        "attribution": ATTRIBUTION + ("; " + vd.SOURCE_RECORD["attribution"] if snap.vdem is not None else ""),
        "share_alike": None if snap.vdem is None else (
            "Built with V-Dem (CC BY-SA 4.0): this file and anything adapted from it, including model weights if "
            "they are a derivative, are distributed under CC BY-SA 4.0. Build with --sources wb for a CC BY-only "
            "set."),
        "targets": "written by templates in training/clara_train/templates.py from tool results; no model output",
    }


# Labels every gemma4-it row carries from its neutral item: the loader's licence allowlist reads `licences`, and the
# mix and eval breakdowns read the rest.
NATIVE_LABELS = ("family", "style", "lang", "expect", "sources", "licences")
# max_seq_len of the governance SFT jobs (bella/jobs/sft-gemma-4-e4b-gov.toml); a longer item is dropped there.
NATIVE_MAX_SEQ = 3584


def text_licences(system_sources, item_sources, item_licences) -> list[str]:
    """Every licence of an item's text: the system turn names each snapshot source's series, so its sources come
    first, in build order, then the item's own sources and licences."""
    order = list(system_sources)
    srcs = order + [x for x in item_sources if x not in order]
    return list(dict.fromkeys([SOURCE_SPDX[x] for x in srcs] + list(item_licences)))


def native_labels(it: dict, system: str, system_sources, fmt: str | None = None) -> dict:
    """The row's labels. A row's text is its item plus the system turn, which names every snapshot source's series
    (World Bank labels; V-Dem index names in a wb,vdem build), so `sources` and `licences` are the union of the
    item's and those; `item_sources` keeps the sources of the item's own cells and calls, for the share-alike
    accounting. A clarification touches no cell and still carries the system turn's licences."""
    fmt = g4.FORMAT if fmt is None else fmt
    missing = [k for k in NATIVE_LABELS if it.get(k) is None]
    if missing:
        raise BuildError(f"{it.get('id')}: no {', '.join(missing)} to carry into its {fmt} row")
    if it["messages"][0] != {"role": "system", "content": system}:
        raise BuildError(f"{it['id']}: system turn is not the build's, so its sources are unknown")
    order = list(system_sources)
    srcs = order + [x for x in it["sources"] if x not in order]
    lic = text_licences(order, it["sources"], it.get("item_licences", it["licences"]))
    if not lic:
        raise BuildError(f"{it['id']}: no licence for its {fmt} row")
    return dict({k: it[k] for k in ("family", "style", "lang", "expect")}, sources=srcs, licences=lic,
                item_sources=list(it["sources"]))


def native_rows(splits: dict, b: "Builder", templates: list, enums: str,
                decls: str = "signature") -> tuple[dict, bool]:
    """Per split, per template: `gemma4-it` rows. When every template renders every item to the same text and
    spans the models share one row list (and one file). A template refusal or an item without its labels stops
    the build."""
    tools = g4.tool_list(b.tool_schemas, enums, decls)
    keys = [t.key for t in templates]
    per = {}
    for name in SPLITS:
        per[name] = {}
        for t in templates:
            rows = []
            for it in splits[name]:
                try:
                    r = g4.render(it, b.tool_schemas, t, tools)
                except g4.TemplateRefusal as e:
                    raise BuildError(f"{t.key}: {e}") from None
                rows.append({"id": it["id"], "split": it.get("split", name), "format": g4.FORMAT,
                             **native_labels(it, b.system, b.snap.sources), **r})
            first = per[name].get(keys[0])
            per[name][t.key] = first if first is not None and rows == first else rows
    same = all(per[n][k] is per[n][keys[0]] for n in SPLITS for k in keys)
    if not same:
        for n in SPLITS:
            for k in keys[1:]:
                if per[n][k] is per[n][keys[0]]:
                    per[n][k] = [dict(r) for r in per[n][k]]
    for n in SPLITS:
        for k in keys:
            models = keys if same else [k]
            sha = {m: next(t.sha256 for t in templates if t.key == m) for m in models}
            for r in per[n][k]:
                r["models"], r["template_sha256"] = models, sha
    return per, same


def _native_stats(rows: list[dict], key: str) -> dict:
    totals = [r["tokens"][key]["total"] for r in rows]
    return dict(tok.stats(totals), max=max(totals, default=None),
                assistant=sum(r["tokens"][key]["assistant"] for r in rows), over=sum(n > NATIVE_MAX_SEQ for n in totals))


def native_tokens(per: dict, templates: list, directory: Path, train: list, seed: int, b: "Builder", token_caps,
                  enums: str, decls: str = "signature") -> dict:
    """Per model: token counts written into its rows, and the report (None for a model without its tokenizer)."""
    rep = {}
    for t in templates:
        tk = g4.load_tokenizer(directory, t.key)
        if tk is None:
            rep[t.key] = None
            continue
        sp = {}
        for name in SPLITS:
            rows = per[name][t.key]
            for r, c in zip(rows, g4.token_counts(tk, rows)):
                r.setdefault("tokens", {})[t.key] = c
            sp[name] = _native_stats(rows, t.key)
        for cap in token_caps:
            if cap < len(train):
                ids = {it["id"] for it in stratify(train, cap, seed)}
                rows = [r for r in per["train"][t.key] if r["id"] in ids]
                sp[f"train@{cap}"] = _native_stats(rows, t.key)
        heads = {f"{d}/{e}": g4.system_and_tools(b.system, b.tool_schemas, t, e, d)
                 for d in g4.DECLS for e in g4.ENUMS}
        rep[t.key] = {"tokenizer_sha256": g4.pinned(t.key, "tokenizer.json")["sha256"], "enums": enums,
                      "decls": decls, "max_seq": NATIVE_MAX_SEQ,
                      "system_and_tools": {k: len(tk.encode(h, add_special_tokens=False).ids)
                                           for k, h in heads.items()}, "splits": sp}
    return rep


def native_report_lines(rep: dict | None, same: bool | None) -> list[str]:
    lines = ["Gemma 4 instruct tokens per item under the native chat template (`--format gemma4-it`, "
             "`clara_train/gemma4.py`; all tokens of `text`, special tokens and turn markers included; "
             "assistant: tokens inside `assistant_spans`, the ones the loss trains on):", ""]
    if rep is None:
        return lines + ["Not rendered: build without `--format gemma4-it`."]
    lines += [("The two templates render every item identically (one file per split)." if same else
               "The templates render some items differently (one file per split and model)."), ""]
    for key, r in rep.items():
        if r is None:
            lines += [f"{key}: not measured, its tokenizer was absent at build time (`make templates`).", ""]
            continue
        st, cur = r["system_and_tools"], f"{r['decls']}/{r['enums']}"
        lines += [f"{key}: system turn with the native tool declarations {st[cur]} tokens (`--native-decls "
                  f"{r['decls']} --native-enums {r['enums']}`; " +
                  ", ".join(f"{k} {n}" for k, n in st.items() if k != cur) + "). "
                  f"over {r['max_seq']}: items longer than the governance SFT jobs' max_seq_len, which drop them.",
                  "", f"| split | items | mean | median | p90 | p99 | max | total | assistant | over {r['max_seq']} |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, s in r["splits"].items():
            lines.append(f"| {name} | {s['items']} | {s['mean']} | {s['median']} | {s['p90']} | {s['p99']} | "
                         f"{s['max']} | {s['total']} | {s['assistant']} ({s['assistant'] / max(s['total'], 1):.1%}) | "
                         f"{s['over']} |")
        lines.append("")
    return lines[:-1]


def native_provenance(prov: dict, models: list[str], enums: str, decls: str = "signature") -> dict:
    by = {m["key"]: m for m in g4.manifest()["models"]}
    return dict(prov, format=g4.FORMAT, generator_render="training/clara_train/gemma4.py", tool_enums=enums,
                tool_decls=decls,
                templates={k: {"repo": by[k]["repo"], "revision": by[k]["revision"],
                               "files": {f["path"]: f["sha256"] for f in by[k]["files"]}} for k in models})


def qwen_rows(splits: dict, b: "Builder", templates: list, enums: str,
              decls: str = "signature") -> tuple[dict, bool, list[str]]:
    """Per split, per template: `qwen35-it` rows, and every template refusal (the build lists them and stops).

    When every template renders every item to the same text and spans, the models share one row list. An item
    without its labels stops the build, as for gemma4-it."""
    tools = q35.tool_list(b.tool_schemas, enums, decls)
    keys = [t.key for t in templates]
    per, refused = {}, []
    for name in SPLITS:
        per[name] = {}
        for t in templates:
            rows = []
            for it in splits[name]:
                try:
                    r = q35.render(it, b.tool_schemas, t, tools)
                except q35.TemplateRefusal as e:
                    refused.append(f"{t.key}: {e}")
                    continue
                rows.append({"id": it["id"], "split": it.get("split", name), "format": q35.FORMAT,
                             **native_labels(it, b.system, b.snap.sources, q35.FORMAT), **r})
            first = per[name].get(keys[0])
            per[name][t.key] = first if first is not None and rows == first else rows
    same = all(per[n][k] is per[n][keys[0]] for n in SPLITS for k in keys)
    if not same:
        for n in SPLITS:
            for k in keys[1:]:
                if per[n][k] is per[n][keys[0]]:
                    per[n][k] = [dict(r) for r in per[n][k]]
    for n in SPLITS:
        for k in keys:
            models = keys if same else [k]
            sha = {m: next(t.sha256 for t in templates if t.key == m) for m in models}
            for r in per[n][k]:
                r["models"], r["template_sha256"] = models, sha
    return per, same, refused


def qwen_tokens(per: dict, templates: list, directory: Path, train: list, seed: int, b: "Builder", token_caps,
                enums: str, decls: str = "signature") -> dict:
    """Per model: token counts written into its rows, and the report (None for a model without its tokenizer)."""
    rep = {}
    for t in templates:
        tk = q35.load_tokenizer(directory, t.key)
        if tk is None:
            rep[t.key] = None
            continue
        sp = {}
        for name in SPLITS:
            rows = per[name][t.key]
            for r, c in zip(rows, g4.token_counts(tk, rows)):
                r.setdefault("tokens", {})[t.key] = c
            sp[name] = _native_stats(rows, t.key)
        for cap in token_caps:
            if cap < len(train):
                ids = {it["id"] for it in stratify(train, cap, seed)}
                rows = [r for r in per["train"][t.key] if r["id"] in ids]
                sp[f"train@{cap}"] = _native_stats(rows, t.key)
        heads = {f"{d}/{e}": q35.system_and_tools(b.system, b.tool_schemas, t, e, d)
                 for d in g4.DECLS for e in g4.ENUMS}
        rep[t.key] = {"tokenizer_sha256": q35.pinned(t.key, "tokenizer.json")["sha256"], "enums": enums,
                      "decls": decls, "max_seq": NATIVE_MAX_SEQ,
                      "system_and_tools": {k: len(tk.encode(h, add_special_tokens=False).ids)
                                           for k, h in heads.items()}, "splits": sp}
    return rep


def qwen_report_lines(rep: dict | None) -> list[str]:
    lines = ["Qwen3.5 instruct tokens per item under the native chat template (`--format qwen35-it`, "
             "`clara_train/qwen35.py`; all tokens of `text`, special tokens and turn markers included; "
             "assistant: tokens inside `assistant_spans`, the ones the loss trains on):", ""]
    if rep is None:
        return lines + ["Not rendered: build without `--format qwen35-it`."]
    for key, r in rep.items():
        if r is None:
            lines += [f"{key}: not measured, its tokenizer was absent at build time (`make templates`).", ""]
            continue
        st, cur = r["system_and_tools"], f"{r['decls']}/{r['enums']}"
        lines += [f"{key}: system turn with the native tool declarations {st[cur]} tokens (`--native-decls "
                  f"{r['decls']} --native-enums {r['enums']}`; " +
                  ", ".join(f"{k} {n}" for k, n in st.items() if k != cur) + "). "
                  f"over {r['max_seq']}: items longer than the governance SFT jobs' max_seq_len, which drop them.",
                  "", f"| split | items | mean | median | p90 | p99 | max | total | assistant | over {r['max_seq']} |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, s in r["splits"].items():
            lines.append(f"| {name} | {s['items']} | {s['mean']} | {s['median']} | {s['p90']} | {s['p99']} | "
                         f"{s['max']} | {s['total']} | {s['assistant']} ({s['assistant'] / max(s['total'], 1):.1%}) | "
                         f"{s['over']} |")
        lines.append("")
    return lines[:-1]


def qwen_provenance(prov: dict, models: list[str], enums: str, decls: str = "signature") -> dict:
    by = {m["key"]: m for m in q35.manifest()["models"]}
    return dict(prov, format=q35.FORMAT, generator_render="training/clara_train/qwen35.py", tool_enums=enums,
                tool_decls=decls,
                templates={k: {"repo": by[k]["repo"], "revision": by[k]["revision"],
                               "files": {f["path"]: f["sha256"] for f in by[k]["files"]}} for k in models})


def build(manifest: Path, out_dir: Path, *, seed: int = DEFAULT_SEED, n_train: int = DEFAULT_TRAIN,
          n_dev: int = DEFAULT_DEV, n_held: int | None = None, max_items: int | None = None,
          held_countries: int | None = None, guard: BenchGuard | None = None,
          mask_rate: float = DEFAULT_MASK_RATE, datasheet: Path | None = None,
          tokenizer: Path | None = None, sources=DEFAULT_SOURCES, vdem_manifest: Path | None = None,
          token_caps=(5000,), formats=("json-tools/1",), templates_dir: Path | None = None,
          native_enums: str = "scope", native_decls: str = "signature",
          qwen_templates_dir: Path | None = None, verticals=(), appraisal_form: str = "lists") -> dict:
    """Write every split. `n_train` is the train pool; `max_items` caps train by stratified selection from it.
    Each held-out split has `n_held` items (default half of dev). `sources` is ("wb",) or ("wb", "vdem"); V-Dem
    needs `vdem_manifest`. `formats` adds `gemma4-it` (gemma4.py) and `qwen35-it` (qwen35.py) to the json-tools/1
    rendering, from the pinned files in `templates_dir` and `qwen_templates_dir`. `verticals` (a subset of
    VERTICALS) adds their tools, question tables and families; without it every output byte is what the build
    wrote before verticals existed. `appraisal_form` is how the appraisal tool is declared and its gold calls are
    written (APPRAISAL_FORMS): `lists` here, so library callers and the fixture builds keep gov-sft-v2's bytes;
    the command line defaults to `flows` (gov-sft-v3)."""
    verticals = _ordered(verticals)
    if set(formats) - set(FORMATS):
        raise BuildError(f"unknown format(s) {sorted(set(formats) - set(FORMATS))}; known: {', '.join(FORMATS)}")
    templates = None
    if g4.FORMAT in formats:
        templates_dir = Path(templates_dir or g4.DEFAULT_DIR)
        if (reason := g4.absent_reason(templates_dir)) is not None:
            raise BuildError(f"--format {g4.FORMAT}: {reason}")
        templates = g4.load_templates(templates_dir)
    qwen_templates = None
    if q35.FORMAT in formats:
        qwen_dir = Path(qwen_templates_dir or q35.DEFAULT_DIR)
        if (reason := q35.absent_reason(qwen_dir)) is not None:
            raise BuildError(f"--format {q35.FORMAT}: {reason}")
        qwen_templates = q35.load_templates(qwen_dir)
    if "vdem" in sources and vdem_manifest is None:
        raise BuildError("--sources includes vdem but no V-Dem manifest was given")
    snap = GovSnapshot(manifest, seed, mask_rate, vdem_manifest=vdem_manifest if "vdem" in sources else None)
    b = Builder(snap, guard, seed, verticals, appraisal_form)
    held = HeldOut.choose(snap, seed, held_countries, tables=question_tables(verticals))
    n_held = n_dev // 2 if n_held is None else n_held
    mix = mix_for(verticals)
    seen: set = set()
    made: dict = {}
    train, dev = split(generate(b, domain("train", snap, held), n_train + n_dev, seed, seen, made, mix), n_dev,
                       seed)
    if max_items is not None:
        train = stratify(train, max_items, seed)
    splits = {"train": train, "dev": dev}
    for name in HELD_OUT:
        splits[name] = [dict(it, split=name)
                        for it in generate(b, domain(name, snap, held), n_held, seed, seen, made, mix)]
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    tools_bytes = (json.dumps(b.tool_schemas, sort_keys=True, ensure_ascii=False, indent=1) + "\n").encode()
    (out_dir / "tools.json").write_bytes(tools_bytes)
    written["tools.json"] = sha256_hex(tools_bytes)
    reg_bytes = (json.dumps(snap.registry.record(), sort_keys=True, ensure_ascii=False, indent=1) + "\n").encode()
    (out_dir / "registry.json").write_bytes(reg_bytes)
    written["registry.json"] = sha256_hex(reg_bytes)
    rendered = {}
    for name in SPLITS:
        rows = splits[name]
        rendered[name] = [render_item(it, b.tool_schemas) for it in rows]
        for suffix, data in ((".jsonl", jsonl(rows)), (".rendered.jsonl", jsonl(rendered[name]))):
            fname = name + suffix
            (out_dir / fname).write_bytes(data)
            written[fname] = sha256_hex(data)
            prov = provenance(fname, data, snap, seed, guard, len(rows), held, max_items, verticals,
                              appraisal_form)
            (out_dir / f"{fname}.provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n",
                                                              encoding="utf-8")
    summ = summary(splits)
    tokens = None
    tk = tok.load(tokenizer) if tokenizer is not None else None
    if tk is not None:
        tokens = tok.report(tk, rendered, system_text(b.system, b.tool_schemas))
        for cap in token_caps:
            if cap < len(train):
                ids = {it["id"] for it in stratify(train, cap, seed)}
                tokens["splits"][f"train@{cap}"] = tok.stats(tok.item_counts(
                    tk, [r for r in rendered["train"] if r["id"] in ids]))
        tokens["core_prefix"] = tok.prefix_saving(tk, splits["train"])
    native, same = None, None
    if templates is not None:
        per, same = native_rows(splits, b, templates, native_enums, native_decls)
        native = native_tokens(per, templates, templates_dir, train, seed, b, token_caps, native_enums,
                               native_decls)
        keys = [t.key for t in templates][:1] if same else [t.key for t in templates]
        for name in SPLITS:
            for k in keys:
                fname = f"{name}.{g4.FORMAT}.jsonl" if same else f"{name}.{g4.FORMAT}.{k}.jsonl"
                data = jsonl(per[name][k])
                (out_dir / fname).write_bytes(data)
                written[fname] = sha256_hex(data)
                prov = provenance(fname, data, snap, seed, guard, len(per[name][k]), held, max_items, verticals,
                              appraisal_form)
                prov = native_provenance(prov, [t.key for t in templates] if same else [k], native_enums,
                                         native_decls)
                (out_dir / f"{fname}.provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n",
                                                                  encoding="utf-8")
        del per
    qwen_rep = None
    if qwen_templates is not None:
        per, q_same, refused = qwen_rows(splits, b, qwen_templates, native_enums, native_decls)
        if refused:
            raise BuildError(f"--format {q35.FORMAT}: {len(refused)} refusal(s):\n" + "\n".join(refused))
        qwen_rep = qwen_tokens(per, qwen_templates, qwen_dir, train, seed, b, token_caps, native_enums,
                               native_decls)
        keys = [t.key for t in qwen_templates][:1] if q_same else [t.key for t in qwen_templates]
        for name in SPLITS:
            for k in keys:
                fname = f"{name}.{q35.FORMAT}.jsonl" if q_same else f"{name}.{q35.FORMAT}.{k}.jsonl"
                data = jsonl(per[name][k])
                (out_dir / fname).write_bytes(data)
                written[fname] = sha256_hex(data)
                prov = provenance(fname, data, snap, seed, guard, len(per[name][k]), held, max_items, verticals,
                              appraisal_form)
                prov = qwen_provenance(prov, [t.key for t in qwen_templates] if q_same else [k], native_enums,
                                       native_decls)
                (out_dir / f"{fname}.provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n",
                                                                  encoding="utf-8")
        del per
    if datasheet is not None:
        write_datasheet(datasheet, datasheet_section(summ, snap, seed, written, held, max_items, tokens, made,
                                                     native, same, qwen=qwen_rep))
    res = {"summary": summ, "files": written, "raw_root": snap.raw_root, "view_root": snap.root,
           "vdem_raw_root": snap.vdem_raw_root, "vdem_view_root": snap.vdem_root, "sources": list(snap.sources),
           "made": made,
           "held_out": len(snap.mask), "held_out_splits": held.record(), "tokens": tokens,
           "native_tokens": native, "native_identical": same}
    if verticals:
        res["verticals"] = list(verticals)
        res["mix"] = realized_mix(splits)
    if "appraisal" in verticals:
        res["appraisal_form"] = appraisal_form
    if q35.FORMAT in formats:
        res["qwen_tokens"] = qwen_rep
        res["qwen_refusals"] = []
    return res


def realized_mix(splits: dict[str, list[dict]]) -> dict:
    """Per split: item count, short share, abstain-or-clarify share, and each family's share."""
    out = {}
    for name, rows in splits.items():
        n = max(1, len(rows))
        fam = Counter(it["family"] for it in rows)
        out[name] = {"items": len(rows), "short": sum(it["style"] == "short" for it in rows) / n,
                     "abstain_or_clarify": sum(it["expect"] != "answer" for it in rows) / n,
                     "family": {f: k / n for f, k in sorted(fam.items())}}
    return out


def mix_lines(mix: dict) -> list[str]:
    lines = []
    for name, m in mix.items():
        fams = ", ".join(f"{f} {v:.3f}" for f, v in m["family"].items())
        lines.append(f"{name}: {m['items']} items; short {m['short']:.3f}; abstain or clarify "
                     f"{m['abstain_or_clarify']:.3f}; {fams}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent.parent
    ap.add_argument("--manifest", type=Path, default=here / "sources" / "manifest.json")
    ap.add_argument("--out", type=Path, default=here / "out")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--train", type=int, default=DEFAULT_TRAIN, help="train pool size")
    ap.add_argument("--max-items", type=int,
                    help="cap train at N items, stratified by family x subtype x language (default: the whole "
                         "pool, --train)")
    ap.add_argument("--dev", type=int, default=DEFAULT_DEV)
    ap.add_argument("--held", type=int, help="items per held-out split (default: half of --dev)")
    ap.add_argument("--mask-rate", type=float, default=DEFAULT_MASK_RATE)
    ap.add_argument("--bench-manifest", type=Path, default=DEFAULT_BENCH_MANIFEST,
                    help="evals manifest whose bench is rebuilt in a temp dir for the leak gate")
    ap.add_argument("--bench-arg", action="append", default=[], help="extra argument for the bench builder")
    ap.add_argument("--datasheet", type=Path, help="rewrite the generated section of this DATASHEET")
    ap.add_argument("--tokenizer", type=Path, default=tok.DEFAULT_PATH,
                    help="Gemma 4 tokenizer.json for the token report (`make tokenizer`); absent: not measured")
    ap.add_argument("--sources", default=",".join(DEFAULT_SOURCES),
                    help="wb (CC BY 4.0 only) or wb,vdem (adds V-Dem, CC BY-SA 4.0); default wb,vdem")
    ap.add_argument("--vdem-manifest", type=Path, default=here / "sources" / "vdem_manifest.json")
    ap.add_argument("--format", default="json-tools/1",
                    help=f"comma list of {', '.join(FORMATS)}; json-tools/1 is always written, gemma4-it and "
                         "qwen35-it add that model's instruct rendering (`make templates`)")
    ap.add_argument("--templates", type=Path, default=g4.DEFAULT_DIR,
                    help="directory of the pinned gemma4-it files, one subdirectory per model")
    ap.add_argument("--qwen-templates", type=Path, default=q35.DEFAULT_DIR,
                    help="directory of the pinned qwen35-it files, one subdirectory per model")
    ap.add_argument("--native-enums", choices=g4.ENUMS, default="scope",
                    help="gemma4-it tool declarations: scope (country and series enums named once in the system "
                         "prompt) or full (every enum in every tool)")
    ap.add_argument("--verticals", default="",
                    help=f"comma list of {', '.join(known_verticals())}: add their tools, item families and the "
                         "composite chains that use them (default none: the build is byte-identical to one without "
                         "the flag)")
    ap.add_argument("--appraisal-form", choices=APPRAISAL_FORMS, default="flows",
                    help="how appraise_projects declares a project and the gold calls state it: flows (capital by "
                         "year plus an annual benefit and cost over a span of years; gov-sft-v3) or lists (per-year "
                         "benefits and costs; rebuilds gov-sft-v2 byte for byte)")
    ap.add_argument("--native-decls", choices=g4.DECLS, default="signature",
                    help="gemma4-it tool declarations: signature (each tool's arguments as a one-line signature in "
                         "its description) or schema (a parameters schema the template renders, ~600 tokens more)")
    args = ap.parse_args(argv)
    try:
        sources = parse_sources(args.sources)
        verticals = parse_verticals(args.verticals)
    except ValueError as e:
        ap.error(str(e))
    guard = BenchGuard.from_manifest(args.bench_manifest, args.bench_arg)
    try:
        res = build(args.manifest, args.out, seed=args.seed, n_train=args.train, n_dev=args.dev, n_held=args.held,
                    max_items=args.max_items, guard=guard,
                    mask_rate=args.mask_rate, datasheet=args.datasheet, tokenizer=args.tokenizer,
                    sources=sources, vdem_manifest=args.vdem_manifest if "vdem" in sources else None,
                    formats=tuple(f for f in args.format.split(",") if f), templates_dir=args.templates,
                    native_enums=args.native_enums, native_decls=args.native_decls,
                    qwen_templates_dir=args.qwen_templates, verticals=verticals,
                    appraisal_form=args.appraisal_form)
    except gates.GateRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    except (BuildError, tok.TokenizerError, g4.TemplateFileError, q35.TemplateFileError) as e:
        print(f"build error: {e}", file=sys.stderr)
        return 4
    print(json.dumps(res, indent=1, sort_keys=True))
    if verticals:
        print("realized mix (--verticals " + ",".join(verticals) + "):", file=sys.stderr)
        for line in mix_lines(res["mix"]):
            print("  " + line, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
