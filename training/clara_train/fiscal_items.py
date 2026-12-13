"""Synthetic debt projections for `fiscal_scenarios`, started from the snapshot's real values where it has them.

Snapshot series used: `GC.DOD.TOTL.GD.ZS` (central government debt, % of GDP) as the opening debt stock and
`FP.CPI.TOTL.ZG` (CPI inflation, annual %) as the inflation path, held at its starting-year value and standing in for
the GDP deflator the identity calls for. The snapshot has no real growth, effective interest rate or primary balance
series, so those, the stock-flow adjustment (zero) and the shock sizes are assumptions stated in the question. Each
question also states a fallback for the two snapshot inputs; when the cell is missing (a gap, or a held-out cell)
the trajectory reads the `missing` result and the answer says it used the fallback. When a series is not in the
build's scope at all, the question gives the value as an assumption and no call is made.

Units: debt, primary balance and stock-flow adjustment in percent of GDP, rates as fractions; the law of motion is
homogeneous of degree one in (debt, primary balance, sfa), so percent units give the same path in percent. That is
the core's document (`document`). `units_document` writes the same scenario with each unit in the field name
(`growth_pct`, `primary_balance_pct_gdp`), each value the string the question or the snapshot cell gives, and
`tools.expand_fiscal` turns it into `document`'s output exactly (FISCAL.md).

Subtypes ask the baseline debt ratio at the horizon (and its peak), the primary balance that holds debt stable in
the first projection year, or the scenario that leaves debt highest; `fiscal_no_horizon` gives no horizon (the
target asks for one) and `fiscal_normative` asks whether the country should tighten (the target declines and gives
the projection).
"""

from fractions import Fraction

from clara_core.canonical import fraction_str

from . import templates as T
from .numerals import fmt, short_core

SCHEMA = "clara.core.fiscal/0"
DEBT, CPI = "GC.DOD.TOTL.GD.ZS", "FP.CPI.TOTL.ZG"
SNAPSHOT_SERIES = (DEBT, CPI)
SUBTYPES = ("fiscal_horizon", "fiscal_stabilise", "fiscal_worst", "fiscal_no_horizon", "fiscal_normative")
# Assumptions, in percent (growth, interest, inflation) or percent of GDP (primary balance), as the question states
# them; shock sizes in points. The usual calibration in the IMF note the core cites is one standard deviation of
# growth, 200 bp of interest and one point of primary balance; these bracket it.
GROWTH = ("1", "1.5", "2", "2.5", "3", "3.5", "4")
INTEREST = ("4", "5", "6", "7", "8", "9")
PRIMARY = ("-2", "-1.5", "-1", "-0.5", "0", "0.5", "1", "1.5", "2")
SHOCK_GROWTH = ("1", "1.5", "2")
SHOCK_INTEREST = ("1", "2", "3")
SHOCK_PRIMARY = ("0.5", "1", "1.5")
HORIZONS = (3, 4, 5, 6)
# A snapshot CPI outside this band (hyperinflation, a collapse) gives a path the constant-inflation assumption does
# not describe; such a draw is skipped.
CPI_BAND = (Fraction(-5), Fraction(30))


def frac(percent: str) -> str:
    """Percent string -> the core's fraction string, exact (`2.5` -> `0.025`)."""
    return fraction_str(Fraction(percent) / 100)


def _num1(q: Fraction) -> str:
    s = fmt(q, 1)
    return s[:-2] if s.endswith(".0") else s


def draw(rng) -> dict:
    return {"growth": rng.choice(GROWTH), "interest": rng.choice(INTEREST), "primary_balance": rng.choice(PRIMARY),
            "shock_growth": rng.choice(SHOCK_GROWTH), "shock_interest": rng.choice(SHOCK_INTEREST),
            "shock_primary": rng.choice(SHOCK_PRIMARY),
            "debt_fallback": _num1(Fraction(rng.randint(250, 850), 10)),
            "inflation_fallback": _num1(Fraction(rng.randint(15, 60), 10))}


def document(y: int, horizon: int, debt: str, inflation_pct: str, a: dict) -> dict:
    row = {"interest": frac(a["interest"]), "inflation": frac(inflation_pct), "growth": frac(a["growth"]),
           "primary_balance": a["primary_balance"], "sfa": "0"}
    return {"schema_version": SCHEMA, "initial": {"year": str(y), "debt": debt},
            "years": [dict(row, year=str(t)) for t in range(y + 1, y + horizon + 1)],
            "shocks": {"growth": frac("-" + a["shock_growth"]), "interest": frac(a["shock_interest"]),
                       "primary_balance": "-" + a["shock_primary"]}}


def units_document(y: int, horizon: int, debt: str, inflation_pct: str, a: dict) -> dict:
    """`document` in the unit-named form: percent and percent of GDP as the question states them."""
    row = {"interest_pct": a["interest"], "inflation_pct": inflation_pct, "growth_pct": a["growth"],
           "primary_balance_pct_gdp": a["primary_balance"], "sfa_pct_gdp": "0"}
    return {"schema_version": SCHEMA, "initial": {"year": str(y), "debt_pct_gdp": debt},
            "years": [dict(row, year=str(t)) for t in range(y + 1, y + horizon + 1)],
            "shocks": {"growth_pct": "-" + a["shock_growth"], "interest_pct": a["shock_interest"],
                       "primary_balance_pct_gdp": "-" + a["shock_primary"]}}


def question(b, lang: str, c: str, y: int, horizon: int | None, a: dict) -> list[str]:
    cn = b.name(c, lang)
    if horizon is None:
        lines = [T.FISCAL_INTRO_OPEN[lang].format(c=cn, y=y)]
    else:
        lines = [T.FISCAL_INTRO[lang].format(c=cn, y=y, h=horizon, y_end=y + horizon)]
    lines.append((T.FISCAL_DEBT_SNAP if DEBT in b.snap.series else T.FISCAL_DEBT_ASSUMED)[lang].format(
        y=y, d=a["debt_fallback"]))
    lines.append((T.FISCAL_INFL_SNAP if CPI in b.snap.series else T.FISCAL_INFL_ASSUMED)[lang].format(
        y=y, pi=a["inflation_fallback"]))
    lines.append(T.FISCAL_ASSUME[lang].format(g=a["growth"], i=a["interest"], pb=a["primary_balance"]))
    lines.append(T.FISCAL_SHOCKS[lang].format(sg=a["shock_growth"], si=a["shock_interest"], sp=a["shock_primary"]))
    return lines


def _inputs(b, t, lang: str, c: str, y: int, a: dict):
    """(debt string, inflation percent string, context lines): the snapshot's values where its cells hold them,
    else the stated fallbacks, each said in the answer."""
    cn = b.name(c, lang)
    lines = []
    debt = a["debt_fallback"]
    if DEBT in b.snap.series:
        r = t.call("get_indicator", {"country": c, "series": DEBT, "year": y})
        if r["status"] == "ok":
            debt = r["value"]
            lines.append(T.FISCAL_CTX_DEBT[lang].format(c=cn, v=fmt(Fraction(debt), 2), y=y, cid=r["cite"][0]["id"]))
        else:
            lines.append(T.FISCAL_CTX_DEBT_MISSING[lang].format(c=cn, y=y, d=debt))
    else:
        lines.append(T.FISCAL_CTX_DEBT_ASSUMED[lang].format(d=debt))
    infl = a["inflation_fallback"]
    if CPI in b.snap.series:
        r = t.call("get_indicator", {"country": c, "series": CPI, "year": y})
        if r["status"] == "ok":
            infl = r["value"]
            lines.append(T.FISCAL_CTX_INFL[lang].format(c=cn, v=fmt(Fraction(infl), 2), y=y, cid=r["cite"][0]["id"]))
        else:
            lines.append(T.FISCAL_CTX_INFL_MISSING[lang].format(c=cn, y=y, pi=infl))
    else:
        lines.append(T.FISCAL_CTX_INFL_ASSUMED[lang].format(pi=infl))
    return debt, infl, lines


def _years_ok(b, years: list[int]) -> bool:
    """Every named year inside the snapshot's range belongs to the split (a projection to 2022 names 2022)."""
    y0, y1 = b.snap.years
    return all(y in b.dom.years for y in years if y0 <= y <= y1)


def _scen(name: str, lang: str) -> str:
    return T.SCENARIO_NAME[name][lang]


def make(b, subtype: str, rng, lang: str):
    c, y = b.country(rng), b.year(rng)
    horizon = None if subtype == "fiscal_no_horizon" else rng.choice(HORIZONS)
    years = [y] if horizon is None else list(range(y, y + horizon + 1))
    if not _years_ok(b, years):
        return None
    a = draw(rng)
    k = b.variant(rng, subtype)
    cn = b.name(c, lang)
    q = question(b, lang, c, y, horizon, a)
    ask = T.vertical_table(T.SUBTYPE_PHRASING[subtype])[lang][k]
    y_end = None if horizon is None else y + horizon
    q.append(ask.format(c=cn, y1=y + 1, y_end=y_end))
    t = b.traj(lang, "\n".join(q))
    fact = {"country": c, "year": y, "years": years, "assumptions": a, "variant": k}
    if subtype == "fiscal_no_horizon":
        return b.item("fiscal", subtype, lang, fact, t, T.CLARIFY_HORIZON_A[lang].format(c=cn))
    debt, infl, ctx = _inputs(b, t, lang, c, y, a)
    if not CPI_BAND[0] < Fraction(infl) < CPI_BAND[1]:
        return None
    doc = document(y, horizon, debt, infl, a)
    fact["document"] = doc
    r = t.call("fiscal_scenarios", {"document": doc})
    if not r.get("verified"):
        return None
    core = short_core(r["cite"][0]["id"])
    d0 = fmt(Fraction(r["initial"]["debt"]), 2)
    base = r["baseline"]
    by = {s["name"]: s for s in r["scenarios"]}
    end = fmt(Fraction(by["baseline"]["end_debt"]), 2)
    if subtype == "fiscal_normative":
        lines = [T.FISCAL_NORMATIVE_HEAD[lang].format(c=cn)] + ctx
        lines.append(T.FISCAL_BASELINE[lang].format(d0=d0, y=y, dh=end, y_end=y_end, core=core))
        spb = fmt(Fraction(base[0]["stabilising_primary_balance"]), 2)
        lines.append(T.FISCAL_STABLE[lang].format(d0=d0, y1=y + 1, spb=spb, core=core))
        lines.append(T.FISCAL_COMBINED[lang].format(y_end=y_end, d=fmt(Fraction(by["combined"]["end_debt"]), 2),
                                                    core=core))
        lines.append(T.FISCAL_NORMATIVE_TAIL[lang])
        return b.item("fiscal", subtype, lang, fact, t, "\n".join(lines))
    lines = ["[answer]"] + ctx
    if subtype == "fiscal_horizon":
        lines.append(T.FISCAL_BASELINE[lang].format(d0=d0, y=y, dh=end, y_end=y_end, core=core))
        lines += [T.FISCAL_PATH_ROW[lang].format(year=row["year"], d=fmt(Fraction(row["debt"]), 2), core=core)
                  for row in base]
        pk = r["peak"]
        lines.append(T.FISCAL_PEAK[lang].format(d=fmt(Fraction(pk["debt"]), 2), year=pk["year"], core=core))
    elif subtype == "fiscal_stabilise":
        first = base[0]
        lines.append(T.FISCAL_STABLE[lang].format(d0=d0, y1=y + 1,
                                                  spb=fmt(Fraction(first["stabilising_primary_balance"]), 2),
                                                  core=core))
        lines.append(T.FISCAL_STABLE_ASSUMED[lang].format(pb=a["primary_balance"], y1=y + 1,
                                                          d1=fmt(Fraction(first["debt"]), 2), core=core))
    elif subtype == "fiscal_worst":
        shown = {s["name"]: fmt(Fraction(s["end_debt"]), 2) for s in r["scenarios"]}
        single = ["growth", "interest", "primary_balance"]
        top = max(Fraction(shown[s]) for s in single)
        lead = [s for s in single if Fraction(shown[s]) == top]
        worst = [s["name"] for s in r["scenarios"] if s["end_debt_rank"] == 1]
        if len(lead) != 1 or len(worst) != 1 or len(set(shown.values())) != len(shown):
            return None
        lines.append(T.FISCAL_WORST_HEAD[lang].format(y_end=y_end, core=core))
        lines += [T.FISCAL_SCEN_ROW[lang].format(name=_scen(s["name"], lang), d=shown[s["name"]], core=core)
                  for s in r["scenarios"]]
        lines.append(T.FISCAL_WORST[lang].format(y_end=y_end, name=_scen(worst[0], lang), core=core))
        lines.append(T.FISCAL_WORST_SINGLE[lang].format(name=_scen(lead[0], lang), core=core))
    return b.item("fiscal", subtype, lang, fact, t, "\n".join(lines))
