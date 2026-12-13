"""Synthetic public investment appraisals for `appraise_projects`, scaled to a country's real fiscal size.

The scale is a stated share of central government expense (GDP per capita x population x expense share of GDP for
the country-year in the snapshot, as in budget.py). Each project has a capital cost drawn relative to that scale,
paid in year 0 (and in some projects partly in year 1), then a constant yearly benefit and operating cost to the end
of its life; the benefit is drawn so the benefit-cost ratio at the stated rate lands near one, so some projects pass
and some fail. Cash flows, the discount rate and the capital envelope are invented appraisal inputs, said so in every
question; nothing here is a measured outcome.

The gold `appraise_projects` call states each project as the question does, capital by year and then the annual
benefit and operating cost from the first operating year to the end of life (`flows_project`); the tool layer
expands it to the per-year document the item's `params` keep. `--appraisal-form lists` writes that per-year
document in the call instead, as gov-sft-v2 did.

Trajectories: the expense-share context call, the core call, a cited answer. Subtypes ask which projects pass, the
NPV ranking, the NPV-best selection under an envelope, or the sensitivity to the discount rate, benefits and costs;
`appraisal_envelope` asks for a selection without giving the envelope (the target asks for it) and
`appraisal_normative` asks which project deserves priority (the target declines and gives the appraisal).
"""

from fractions import Fraction

from . import budget as bud
from . import templates as T
from .cells import cell_id
from .numerals import fmt, short_core

SCHEMA = "clara.core.appraisal/0"
XPN, GDP, POP = "GC.XPN.TOTL.GD.ZS", "NY.GDP.PCAP.CD", "SP.POP.TOTL"
SERIES_NEEDED = (XPN, GDP, POP)

# (id, names). Ids and names carry no digits, so no number token leaks out of a project name.
PROJECTS = [
    ("rural_road_paving", {"en": "rural road paving", "es": "pavimentación de caminos rurales",
                           "pt": "pavimentação de estradas rurais"}),
    ("urban_bypass", {"en": "urban bypass road", "es": "vía de circunvalación urbana", "pt": "anel viário urbano"}),
    ("water_treatment", {"en": "water treatment plant", "es": "planta potabilizadora",
                         "pt": "estação de tratamento de água"}),
    ("sewerage_network", {"en": "sewerage network", "es": "red de alcantarillado", "pt": "rede de esgoto"}),
    ("secondary_school", {"en": "secondary school", "es": "colegio secundario", "pt": "escola secundária"}),
    ("technical_institute", {"en": "technical training institute", "es": "instituto de formación técnica",
                             "pt": "instituto de formação técnica"}),
    ("health_clinic", {"en": "primary health clinic", "es": "centro de salud de atención primaria",
                       "pt": "unidade básica de saúde"}),
    ("district_hospital", {"en": "district hospital", "es": "hospital distrital", "pt": "hospital distrital"}),
    ("solar_plant", {"en": "solar power plant", "es": "planta solar fotovoltaica", "pt": "usina solar fotovoltaica"}),
    ("grid_extension", {"en": "rural grid extension", "es": "extensión de la red eléctrica rural",
                        "pt": "extensão da rede elétrica rural"}),
]
BY_ID = dict(PROJECTS)

RATES = ("0.06", "0.08", "0.1", "0.12")  # real discount rates, stated as assumptions
SENS_POINTS = ("0.01", "0.02")
SENS_SHIFTS = ("0.1", "0.2")
MIN_PROJECTS, MAX_PROJECTS = 3, 6
SUBTYPES = ("appraisal_pass", "appraisal_rank", "appraisal_select", "appraisal_sensitivity", "appraisal_envelope",
            "appraisal_normative")


def num(q, places: int = 1) -> str:
    """A decimal string at most `places` decimals, trailing zeros dropped: what the question states and the
    document carries, character for character."""
    s = fmt(q, places)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def pct(rate: str) -> str:
    return num(Fraction(rate) * 100, 2)


def _u(rng, lo: float, hi: float) -> Fraction:
    return Fraction(rng.uniform(lo, hi)).limit_denominator(10 ** 6)


def make_instance(rng, scale: int) -> dict | None:
    """Projects with flows in USD million plus the display metadata the templates need; no select or
    sensitivity yet (the subtype adds them)."""
    rate = rng.choice(RATES)
    r = Fraction(rate)
    picks = rng.sample(PROJECTS, rng.randint(MIN_PROJECTS, MAX_PROJECTS))
    projects, meta = [], []
    for pid, _ in picks:
        life = rng.randint(5, 10)
        k0 = Fraction(num(scale * _u(rng, 0.15, 0.5), 0))
        if k0 < 1:
            return None
        k1 = Fraction(num(k0 * _u(rng, 0.2, 0.5), 0)) if rng.random() < 0.3 else Fraction(0)
        start = 2 if k1 else 1
        om = Fraction(num(k0 * _u(rng, 0.01, 0.04)))
        annuity = sum((1 / (1 + r) ** t for t in range(start, life + 1)), Fraction(0))
        pv_capital = k0 + k1 / (1 + r)
        b = Fraction(num(_u(rng, 0.75, 1.45) * (pv_capital + om * annuity) / annuity))
        if b <= om or om <= 0:
            return None
        lead = ["0"] * start
        costs = [num(k0, 0)] + ([num(k1, 0)] if k1 else [])
        projects.append({"id": pid, "benefits": lead + [num(b)] * (life - start + 1),
                         "costs": costs + [num(om)] * (life - start + 1)})
        meta.append({"id": pid, "k0": num(k0, 0), "k1": num(k1, 0) if k1 else None, "start": start, "life": life,
                     "benefit": num(b), "om": num(om)})
    doc = {"schema_version": SCHEMA, "discount_rate": rate, "projects": projects}
    return {"document": doc, "meta": meta, "rate": rate}


def flows_project(m: dict) -> dict:
    """A project in the tool's flows form, from the instance metadata; it expands to the per-year lists
    make_instance writes (no capital year overlaps an operating year)."""
    return {"id": m["id"], "capital": [m["k0"]] + ([m["k1"]] if m["k1"] is not None else []),
            "annual": {"from": m["start"], "to": m["life"], "benefit": m["benefit"], "cost": m["om"]}}


def call_document(doc: dict, meta: list[dict], form: str) -> dict:
    """The document the gold call carries: `doc` itself for `lists`, its projects in flows form for `flows`."""
    if form == "lists":
        return doc
    if form != "flows":
        raise ValueError(f"unknown appraisal form {form!r}")
    by_id = {m["id"]: m for m in meta}
    return dict(doc, projects=[flows_project(by_id[p["id"]]) for p in doc["projects"]])


def _scenario(b, rng):
    """(country, year, scaling cells, share, instance) or None, as budget's `_scenario`."""
    if not all(s in b.snap.series for s in SERIES_NEEDED):
        return None
    c, y = b.country(rng), b.year(rng)
    xpn, gdp, pop = (cell_id(s, c, y) for s in (XPN, GDP, POP))
    if not all(b.ok(x) for x in (xpn, gdp, pop)):
        return None
    vals = [Fraction(str(b.snap.cell(x))) for x in (gdp, pop, xpn)]
    for share in bud.ENVELOPE_SHARES[rng.randrange(len(bud.ENVELOPE_SHARES)):]:
        scale = bud.envelope(*vals, share)
        if scale >= bud.MIN_BUDGET:
            break
    else:
        return None
    inst = make_instance(rng, scale)
    if inst is None:
        return None
    return c, y, [gdp, pop, xpn], share, inst


def question_body(b, lang: str, c: str, y: int, share: str, inst: dict) -> list[str]:
    lines = [T.APPRAISAL_INTRO[lang].format(c=b.name(c, lang), y=y, share=share, rate=pct(inst["rate"]))]
    for m in inst["meta"]:
        name = BY_ID[m["id"]][lang]
        if m["k1"] is None:
            lines.append(T.APPRAISAL_PROJECT[lang].format(name=name, pid=m["id"], k0=m["k0"], b=m["benefit"],
                                                          om=m["om"], life=m["life"]))
        else:
            lines.append(T.APPRAISAL_PROJECT_SPLIT[lang].format(name=name, pid=m["id"], k0=m["k0"], k1=m["k1"],
                                                                b=m["benefit"], om=m["om"], life=m["life"]))
    return lines


def _names(ids, lang: str) -> str:
    names = [BY_ID[i][lang] for i in ids]
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f" {T.AND[lang]} " + names[-1]


def _irr(row: dict, lang: str) -> str:
    if "irr_percent" in row:
        return T.APPRAISAL_IRR[lang].format(irr=fmt(Fraction(row["irr_percent"]), 2))
    if "irr_percent_bracket" in row:
        return T.APPRAISAL_IRR[lang].format(irr=fmt(Fraction(row["irr_percent_bracket"]["low"]), 2))
    return T.APPRAISAL_IRR_NONE[lang]


def _payback(row: dict, lang: str) -> str:
    y = row["simple_payback_year"]
    return T.APPRAISAL_NO_PAYBACK[lang] if y is None else T.APPRAISAL_PAYBACK[lang].format(y=y)


def project_line(row: dict, lang: str, core: str) -> str:
    bcr = T.APPRAISAL_BCR[lang].format(bcr=fmt(Fraction(row["bcr"]), 2)) if row["bcr"] is not None else ""
    return T.APPRAISAL_ROW[lang].format(name=BY_ID[row["id"]][lang], npv=fmt(Fraction(row["npv"]), 2), bcr=bcr,
                                        irr=_irr(row, lang), payback=_payback(row, lang), core=core)


def _clean(r: dict) -> bool:
    """Verified, every NPV away from zero and distinct at two decimals, so pass/fail and the order read the same
    at the precision the answer states."""
    if not r.get("verified"):
        return False
    shown = [fmt(Fraction(p["npv"]), 2) for p in r["projects"]]
    return len(set(shown)) == len(shown) and all(Fraction(s) != 0 for s in shown)


def _context(b, t, lang, c, y, xpn):
    rx = t.call("get_indicator", {"country": c, "series": XPN, "year": y})
    return T.CONTEXT_XPN[lang].format(c=b.name(c, lang), v=fmt(Fraction(rx["value"]), 2), y=y, cid=xpn)


def _fact(c, y, share, inst, k, **extra) -> dict:
    return dict({"country": c, "year": y, "scale_share": share, "document": inst["document"], "variant": k},
                **extra)


def make(b, subtype: str, rng, lang: str):
    sc = _scenario(b, rng)
    if sc is None:
        return None
    c, y, cells, share, inst = sc
    xpn = cells[2]
    doc = inst["document"]
    k = b.variant(rng, subtype)
    q = question_body(b, lang, c, y, share, inst)
    cn = b.name(c, lang)
    rate = pct(inst["rate"])
    extra = {}
    if subtype == "appraisal_select":
        total = sum(Fraction(m["k0"]) for m in inst["meta"])
        envelope = Fraction(num(total * _u(rng, 0.45, 0.7), 0))
        if envelope < min(Fraction(m["k0"]) for m in inst["meta"]):
            return None
        doc = dict(doc, select=True, budget=num(envelope, 0))
        q.append(T.APPRAISAL_SELECT_Q[lang][k].format(E=num(envelope, 0)))
        extra["envelope"] = num(envelope, 0)
    elif subtype == "appraisal_sensitivity":
        p, s = rng.choice(SENS_POINTS), rng.choice(SENS_SHIFTS)
        doc = dict(doc, sensitivity={"rate_points": [p], "benefit_shifts": [s], "cost_shifts": [s]})
        q.append(T.APPRAISAL_SENS_Q[lang][k].format(p=pct(p), s=pct(s)))
        extra["sensitivity"] = [p, s]
    elif subtype == "appraisal_normative":
        a, bb = rng.sample([m["id"] for m in inst["meta"]], 2)
        q.append(T.APPRAISAL_NORMATIVE_Q[lang][k].format(a=BY_ID[a][lang], b=BY_ID[bb][lang], c=cn))
        extra["ask"] = [a, bb]
    else:
        q.append(T.vertical_table(T.SUBTYPE_PHRASING[subtype])[lang][k])
    t = b.traj(lang, "\n".join(q))
    fact = _fact(c, y, share, dict(inst, document=doc), k, **extra)
    if subtype == "appraisal_envelope":
        ans = T.CLARIFY_ENVELOPE_A[lang].format(c=cn)
        return b.item("appraisal", subtype, lang, fact, t, ans, cells)
    call = {"document": call_document(doc, inst["meta"], b.appraisal_form)}
    if subtype == "appraisal_normative":
        r = t.call("appraise_projects", call)
        if not _clean(r):
            return None
        core = short_core(r["cite"][0]["id"])
        a, bb = extra["ask"]
        rows = {row["id"]: row for row in r["projects"]}
        lines = [T.APPRAISAL_NORMATIVE_HEAD[lang].format(a=BY_ID[a][lang], b=BY_ID[bb][lang], rate=rate, core=core)]
        lines += [project_line(rows[i], lang, core) for i in (a, bb)]
        lines.append(T.APPRAISAL_NORMATIVE_TAIL[lang])
        return b.item("appraisal", subtype, lang, fact, t, "\n".join(lines), cells)
    ctx = _context(b, t, lang, c, y, xpn)
    r = t.call("appraise_projects", call)
    if not _clean(r):
        return None
    core = short_core(r["cite"][0]["id"])
    rows = r["projects"]
    lines = ["[answer]", ctx]
    if subtype == "appraisal_pass":
        lines.append(T.APPRAISAL_PASS_HEAD[lang].format(rate=rate, core=core))
        lines += [project_line(row, lang, core) for row in rows]
        good = [row["id"] for row in rows if row["npv_positive"]]
        bad = [row["id"] for row in rows if not row["npv_positive"]]
        lines.append(T.APPRAISAL_PASS[lang].format(names=_names(good, lang), core=core) if good
                     else T.APPRAISAL_NONE_PASS[lang].format(core=core))
        if bad:
            lines.append(T.APPRAISAL_FAIL[lang].format(names=_names(bad, lang), core=core))
    elif subtype == "appraisal_rank":
        lines.append(T.APPRAISAL_RANK_HEAD[lang].format(rate=rate, core=core))
        for row in sorted(rows, key=lambda x: x["npv_rank"]):
            lines.append(T.APPRAISAL_RANK_ROW[lang].format(rank=row["npv_rank"], name=BY_ID[row["id"]][lang],
                                                           npv=fmt(Fraction(row["npv"]), 2),
                                                           bcr=fmt(Fraction(row["bcr"]), 2), core=core))
    elif subtype == "appraisal_select":
        sel = r["selection"]
        if sel["status"] != "proven_optimal" or not sel["selected"]:
            return None
        lines.append(T.APPRAISAL_SELECT_HEAD[lang].format(E=extra["envelope"], names=_names(sel["selected"], lang),
                                                          spent=fmt(Fraction(sel["spent"]), 2),
                                                          tot=fmt(Fraction(sel["total_npv"]), 2), core=core))
        if sel["not_selected"]:
            lines.append(T.APPRAISAL_LEFT_OUT[lang].format(names=_names(sel["not_selected"], lang), core=core))
        lines += [project_line(row, lang, core) for row in rows]
    elif subtype == "appraisal_sensitivity":
        p, s = extra["sensitivity"]
        lines.append(T.APPRAISAL_SENS_HEAD[lang].format(rate=rate, s=pct(s), core=core))
        flips = []
        for row, sens in zip(rows, r["sensitivity"]):
            lo, hi = sens["rate"]
            bl, cl = sens["benefits"][0], sens["costs"][-1]
            vals = [Fraction(v["npv"]) for v in (lo, hi, bl, cl)] + [Fraction(row["npv"])]
            if any(fmt(v, 2) in ("0.00", "-0.00") for v in vals):
                return None
            if len({v > 0 for v in vals}) > 1:
                flips.append(row["id"])
            lines.append(T.APPRAISAL_SENS_ROW[lang].format(
                name=BY_ID[row["id"]][lang], npv=fmt(Fraction(row["npv"]), 2), rate=rate,
                r_lo=num(Fraction(lo["rate_percent"]), 2), npv_lo=fmt(Fraction(lo["npv"]), 2),
                r_hi=num(Fraction(hi["rate_percent"]), 2), npv_hi=fmt(Fraction(hi["npv"]), 2),
                npv_b=fmt(Fraction(bl["npv"]), 2), npv_c=fmt(Fraction(cl["npv"]), 2), core=core))
        lines.append(T.APPRAISAL_FLIPS[lang].format(names=_names(flips, lang), core=core) if flips
                     else T.APPRAISAL_NO_FLIPS[lang].format(core=core))
    return b.item("appraisal", subtype, lang, fact, t, "\n".join(lines), cells)
