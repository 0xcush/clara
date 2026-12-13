"""Composite trajectories: three to six tool calls, each final number cited to the call that produced it.

Subtypes, and when a build emits them (`--verticals`; a build with none is unchanged):

- `fiscal_from_data` (needs fiscal). Look up opening debt and the two GDP-per-capita endpoints, compute the
  nominal compound rate, look up CPI when that series is in the snapshot, then `fiscal_scenarios`. The snapshot
  has no real-growth series, no effective interest rate and no primary balance (`fiscal_items`), so growth in the
  identity is that nominal per-capita rate, said so in the question, and interest and the primary balance stay
  stated assumptions. CPI outside the snapshot is the same stated fallback fiscal items already use, with no call.
- `appraisal_at_country_rate` (needs appraisal). Look up the three cells that scale the projects, look up a rate
  series, then `appraise_projects` at that rate. There is no social discount rate in the snapshot. Preference is
  CPI inflation when the cell falls in the band below, otherwise the central-government expense share, which the
  fixture does have. The question names the series.
- `compare_then_compute` (either vertical). Two `get_indicator` calls and `compute` `gap_to_frontier`.
- `missing_step` (either vertical). One cell the comparison needs is absent from the snapshot view. The gold
  abstains with reason `missing` and still answers the series both countries have. A clarify would drop the
  part the snapshot can support; the question names both countries, both series and the year, so nothing is
  underspecified, and a missing cell is the same abstention the other families use. Masked cells are preferred
  over natural gaps. The tool result is `missing` either way, and the answer does not claim to know which.

Phrasings live here, not in `templates.py`, so a build without the flag holds out the same tables as before.
"""

from fractions import Fraction

from clara_core.appraisal import InputError as AppraisalInputError
from clara_core.canonical import fraction_str
from clara_core.fiscal import InputError as FiscalInputError

from . import appraisal_items as AP
from . import budget as bud
from . import fiscal_items as FI
from . import templates as T
from .cells import cell_id, parse_cell
from .numerals import fmt, short_core
from .series import CHANGE_UNIT, SERIES

FAMILY = "composite"
SUBTYPES = ("fiscal_from_data", "appraisal_at_country_rate", "compare_then_compute", "missing_step")
SUBTYPE_PHRASING = {
    "fiscal_from_data": "FISCAL_FROM_DATA_Q",
    "appraisal_at_country_rate": "APPRAISAL_AT_RATE_Q",
    "compare_then_compute": "COMPARE_THEN_COMPUTE_Q",
    "missing_step": "MISSING_STEP_Q",
}
STYLES = {s: "precise" for s in SUBTYPES}
# Each 1% of the mix, taken from the non-short subtypes together with the verticals. `either` is added whenever
# any vertical is on; the other two only with their tool.
MIX = {
    "appraisal": (("composite", "appraisal_at_country_rate", 0.01, "precise"),),
    "fiscal": (("composite", "fiscal_from_data", 0.01, "precise"),),
    "either": (
        ("composite", "compare_then_compute", 0.01, "precise"),
        ("composite", "missing_step", 0.01, "precise"),
    ),
}

# Nominal GDP-per-capita CAGR, in percent. Outside this the constant-rate identity is a poor stand-in.
GROWTH_BAND = (Fraction(-30), Fraction(45))
# A percent series can be the appraisal's real discount rate inside this band (rate = value/100).
RATE_LO, RATE_HI = Fraction(1), Fraction(40)
# CPI first: it is a rate. Expense share is the fallback the fixture can actually look up.
RATE_SERIES = (FI.CPI, AP.XPN)

_N = 5  # phrasings per language; the build holds two out

FISCAL_FROM_DATA_Q = {
    "en": [
        "Where does the baseline put the debt ratio in {y_end}, and when does the path peak?",
        "What debt ratio does the baseline reach in {y_end}, and what is its highest point?",
        "Report the baseline debt ratio for {y_end} and the peak of that path.",
        "To what debt ratio does the baseline arrive in {y_end}, and where does it peak?",
        "Give the baseline's debt ratio in {y_end} together with the peak of the path.",
    ],
    "es": [
        "¿Dónde deja el escenario base la razón de deuda en {y_end} y cuándo alcanza el máximo la trayectoria?",
        "¿Qué razón de deuda alcanza el escenario base en {y_end} y cuál es su punto más alto?",
        "Informe la razón de deuda del escenario base en {y_end} y el máximo de esa trayectoria.",
        "¿A qué razón de deuda llega el escenario base en {y_end} y dónde está el máximo?",
        "Deme la razón de deuda del escenario base en {y_end} junto con el máximo de la trayectoria.",
    ],
    "pt": [
        "Onde o cenário base deixa a razão da dívida em {y_end}, e quando a trajetória atinge o máximo?",
        "Que razão da dívida o cenário base alcança em {y_end}, e qual é seu ponto mais alto?",
        "Informe a razão da dívida do cenário base em {y_end} e o máximo dessa trajetória.",
        "A que razão da dívida o cenário base chega em {y_end}, e onde está o máximo?",
        "Dê a razão da dívida do cenário base em {y_end} junto com o máximo da trajetória.",
    ],
}
APPRAISAL_AT_RATE_Q = {
    "en": [
        "Which projects have a positive NPV at that rate?",
        "What is each project's NPV at that rate, and which ones clear it?",
        "At the rate just named, which projects are worth doing on NPV?",
        "Appraise every project at that rate and say which have NPV above zero.",
        "Which of these projects pass if they are discounted at that rate?",
    ],
    "es": [
        "¿Qué proyectos tienen VAN positivo a esa tasa?",
        "¿Cuál es el VAN de cada proyecto a esa tasa y cuáles la superan?",
        "A la tasa recién nombrada, ¿qué proyectos conviene hacer según el VAN?",
        "Evalúe cada proyecto a esa tasa y diga cuáles tienen VAN por encima de cero.",
        "¿Cuáles de estos proyectos pasan si se descuentan a esa tasa?",
    ],
    "pt": [
        "Quais projetos têm VPL positivo a essa taxa?",
        "Qual é o VPL de cada projeto a essa taxa e quais a superam?",
        "À taxa recém-nomeada, quais projetos valem a pena pelo VPL?",
        "Avalie cada projeto a essa taxa e diga quais têm VPL acima de zero.",
        "Quais destes projetos passam se forem descontados a essa taxa?",
    ],
}
COMPARE_THEN_COMPUTE_Q = {
    "en": [
        "How do {c1} and {c2} compare on {label} in {y}, and what is {c1}'s gap to the frontier?",
        "Set {c1} beside {c2} on {label} for {y} and give the gap from {c1} to the frontier.",
        "Between {c1} and {c2}, where does {c1} stand on {label} in {y} relative to the frontier?",
        "Compare {label} for {c1} and {c2} in {y}, including {c1}'s gap to the frontier.",
        "For {y}, put {c1} next to {c2} on {label} and report {c1}'s frontier gap.",
    ],
    "es": [
        "¿Cómo se comparan {c1} y {c2} en {label} en {y}, y cuál es la brecha de {c1} hasta la frontera?",
        "Ponga {c1} junto a {c2} en {label} para {y} y dé la brecha de {c1} hasta la frontera.",
        "Entre {c1} y {c2}, ¿dónde queda {c1} en {label} en {y} respecto de la frontera?",
        "Compare {label} de {c1} y de {c2} en {y}, incluida la brecha de {c1} hasta la frontera.",
        "Para {y}, ubique {c1} al lado de {c2} en {label} e informe la brecha de {c1} a la frontera.",
    ],
    "pt": [
        "Como {c1} e {c2} se comparam em {label} em {y}, e qual é a folga de {c1} até a fronteira?",
        "Ponha {c1} ao lado de {c2} em {label} para {y} e dê a folga de {c1} até a fronteira.",
        "Entre {c1} e {c2}, onde {c1} fica em {label} em {y} em relação à fronteira?",
        "Compare {label} de {c1} e de {c2} em {y}, incluindo a folga de {c1} até a fronteira.",
        "Para {y}, coloque {c1} ao lado de {c2} em {label} e informe a folga de {c1} até a fronteira.",
    ],
}
MISSING_STEP_Q = {
    "en": [
        "Compare {c1} and {c2} on {label_a} and on {label_b} in {y}.",
        "For {y}, how do {c1} and {c2} stand on {label_a} and on {label_b}?",
        "Set {c1} beside {c2} in {y} for both {label_a} and {label_b}.",
        "Where do {c1} and {c2} come out on {label_a} and {label_b} in {y}?",
        "In {y}, put {c1} next to {c2} on {label_a} and again on {label_b}.",
    ],
    "es": [
        "Compare {c1} y {c2} en {label_a} y en {label_b} en {y}.",
        "Para {y}, ¿cómo quedan {c1} y {c2} en {label_a} y en {label_b}?",
        "Ponga {c1} junto a {c2} en {y} tanto en {label_a} como en {label_b}.",
        "¿Dónde quedan {c1} y {c2} en {label_a} y en {label_b} en {y}?",
        "En {y}, ubique {c1} al lado de {c2} en {label_a} y otra vez en {label_b}.",
    ],
    "pt": [
        "Compare {c1} e {c2} em {label_a} e em {label_b} em {y}.",
        "Para {y}, como ficam {c1} e {c2} em {label_a} e em {label_b}?",
        "Ponha {c1} ao lado de {c2} em {y} tanto em {label_a} como em {label_b}.",
        "Onde ficam {c1} e {c2} em {label_a} e em {label_b} em {y}?",
        "Em {y}, coloque {c1} ao lado de {c2} em {label_a} e de novo em {label_b}.",
    ],
}
_PHRASING = {
    "FISCAL_FROM_DATA_Q": FISCAL_FROM_DATA_Q,
    "APPRAISAL_AT_RATE_Q": APPRAISAL_AT_RATE_Q,
    "COMPARE_THEN_COMPUTE_Q": COMPARE_THEN_COMPUTE_Q,
    "MISSING_STEP_Q": MISSING_STEP_Q,
}

_CELL = {
    "en": "{label} in {c} in {y} was {val} [{cid}].",
    "es": "{label} en {c} en {y} fue {val} [{cid}].",
    "pt": "{label} em {c} em {y} foi {val} [{cid}].",
}
_CAGR = {
    "en": "The nominal compound annual rate from {y0} to {y} is {g}% [{c0}] [{c1}].",
    "es": "La tasa anual compuesta nominal de {y0} a {y} es {g}% [{c0}] [{c1}].",
    "pt": "A taxa anual composta nominal de {y0} a {y} é {g}% [{c0}] [{c1}].",
}
_INFL_ASSUMED = {
    "en": "Inflation is the assumed {pi}% a year.",
    "es": "La inflación supuesta es de {pi}% anual.",
    "pt": "A inflação suposta é de {pi}% ao ano.",
}
_END = {
    "en": "Baseline debt in {y_end} is {d}% of GDP [{core}].",
    "es": "La deuda del escenario base en {y_end} es {d}% del PIB [{core}].",
    "pt": "A dívida do cenário base em {y_end} é {d}% do PIB [{core}].",
}
_PEAK = {
    "en": "The path peaks at {d}% of GDP in {year} [{core}].",
    "es": "La trayectoria alcanza su máximo en {d}% del PIB en {year} [{core}].",
    "pt": "A trajetória atinge o máximo em {d}% do PIB em {year} [{core}].",
}
_RATE = {
    "en": "{label} in {c} in {y} was {val} [{cid}], and the appraisal discounts at that percent.",
    "es": "{label} en {c} en {y} fue {val} [{cid}], y la evaluación descuenta a ese porcentaje.",
    "pt": "{label} em {c} em {y} foi {val} [{cid}], e a avaliação desconta a essa porcentagem.",
}
_NPV = {
    "en": "{name}: NPV {npv} [{core}].",
    "es": "{name}: VAN {npv} [{core}].",
    "pt": "{name}: VPL {npv} [{core}].",
}
_PASS = {
    "en": "Positive NPV: {names} [{core}].",
    "es": "VAN positivo: {names} [{core}].",
    "pt": "VPL positivo: {names} [{core}].",
}
_NONE = {
    "en": "No project has a positive NPV [{core}].",
    "es": "Ningún proyecto tiene VAN positivo [{core}].",
    "pt": "Nenhum projeto tem VPL positivo [{core}].",
}
_FAIL = {
    "en": "The others do not [{core}].",
    "es": "Los demás no [{core}].",
    "pt": "Os demais não [{core}].",
}
_GAP = {
    "en": "The gap from {c} to the frontier ({names}) is {gap} {unit} {cites}.",
    "es": "La brecha de {c} hasta la frontera ({names}) es {gap} {unit} {cites}.",
    "pt": "A folga de {c} até a fronteira ({names}) é {gap} {unit} {cites}.",
}
_MISS = {
    "en": "{label} for {c} in {y} is not in the snapshot, so there is no comparison of the two countries on it.",
    "es": "{label} de {c} en {y} no está en la base, así que no hay comparación de los dos países en esa serie.",
    "pt": "{label} de {c} em {y} não está na base, então não há comparação dos dois países nessa série.",
}
_FISCAL_INTRO = {
    "en": "Project central government debt for {c} from {y} through {y_end} ({h} years).\n"
          "Opening debt is the snapshot's central government debt in {y}.\n"
          "For growth in the debt identity, use the nominal GDP per capita compound annual rate from {y0} to {y}. "
          "The snapshot has no real-growth series, so that nominal rate stands in for it.\n",
    "es": "Proyecte la deuda del gobierno central de {c} desde {y} hasta {y_end} ({h} años).\n"
          "La deuda inicial es la deuda del gobierno central de {y} según la base.\n"
          "Para el crecimiento en la identidad de la deuda, use la tasa anual compuesta nominal del PIB per cápita "
          "de {y0} a {y}. La base no tiene una serie de crecimiento real, así que esa tasa nominal la sustituye.\n",
    "pt": "Projete a dívida do governo central de {c} de {y} até {y_end} ({h} anos).\n"
          "A dívida inicial é a dívida do governo central de {y} segundo a base.\n"
          "Para o crescimento na identidade da dívida, use a taxa anual composta nominal do PIB per capita "
          "de {y0} a {y}. A base não tem série de crescimento real, então essa taxa nominal fica no lugar dela.\n",
}
_FISCAL_INFL_Q = {
    "en": "Hold inflation at the snapshot's consumer price inflation for {y}.",
    "es": "Mantenga la inflación en la inflación de precios al consumidor de {y} según la base.",
    "pt": "Mantenha a inflação na inflação de preços ao consumidor de {y} segundo a base.",
}
_FISCAL_INFL_ASSUME_Q = {
    "en": "Hold inflation at {pi}% a year: this snapshot has no CPI series, so that figure is an assumption.",
    "es": "Mantenga la inflación en {pi}% anual: esta base no tiene serie de IPC, así que esa cifra es un supuesto.",
    "pt": "Mantenha a inflação em {pi}% ao ano: esta base não tem série de IPC, então esse número é uma premissa.",
}
_FISCAL_REST_Q = {
    "en": "Assume a primary balance of {pb}% of GDP and a nominal interest rate of {i}%. "
          "The snapshot has neither series.\n"
          "Shocks, subtracted or added every projection year: growth lower by {sg} percentage points, "
          "interest higher by {si} percentage points, primary balance lower by {sp} percentage points of GDP.",
    "es": "Suponga un balance primario de {pb}% del PIB y una tasa de interés nominal de {i}%. "
          "La base no tiene ninguna de las dos series.\n"
          "Choques, restados o sumados cada año de la proyección: crecimiento menor en {sg} puntos porcentuales, "
          "interés mayor en {si} puntos porcentuales, balance primario menor en {sp} puntos porcentuales del PIB.",
    "pt": "Suponha um saldo primário de {pb}% do PIB e uma taxa de juros nominal de {i}%. "
          "A base não tem nenhuma das duas séries.\n"
          "Choques, subtraídos ou somados em cada ano da projeção: crescimento menor em {sg} pontos percentuais, "
          "juros maiores em {si} pontos percentuais, saldo primário menor em {sp} pontos percentuais do PIB.",
}
_APP_INTRO = {
    "en": "The planning ministry of {c} is appraising these public investment projects. Amounts are USD million, "
          "scaled to {share}% of central government expense in {y}. Cash flows are the ministry's assumptions, "
          "not measured outcomes. Discount the projects at {c}'s {rate_label} for {y}, read from the snapshot, "
          "as the real discount rate: the snapshot has no social discount rate series.",
    "es": "El ministerio de planificación de {c} evalúa estos proyectos de inversión pública. Los montos están en "
          "millones de USD, dimensionados al {share}% del gasto del gobierno central en {y}. Los flujos son supuestos "
          "del ministerio, no resultados medidos. Descuente los proyectos según {rate_label} de {c} en {y}, tal como "
          "figura en la base, como tasa de descuento real: la base no tiene una serie de tasa social de descuento.",
    "pt": "O ministério do planejamento de {c} avalia estes projetos de investimento público. Os valores estão em "
          "milhões de USD, dimensionados a {share}% da despesa do governo central em {y}. Os fluxos são premissas "
          "do ministério, não resultados medidos. Desconte os projetos segundo {rate_label} de {c} em {y}, tal como "
          "consta na base, como taxa de desconto real: a base não tem série de taxa social de desconto.",
}

_ANSWER_DICTS = (_CELL, _CAGR, _INFL_ASSUMED, _END, _PEAK, _RATE, _NPV, _PASS, _NONE, _FAIL, _GAP, _MISS,
                 _FISCAL_INTRO, _FISCAL_INFL_Q, _FISCAL_INFL_ASSUME_Q, _FISCAL_REST_Q, _APP_INTRO)


def tables_for(verticals=()) -> dict:
    """Question tables of the composite subtypes a build with `verticals` actually draws."""
    if not verticals:
        return {}
    out = {}
    if "fiscal" in verticals:
        out["FISCAL_FROM_DATA_Q"] = FISCAL_FROM_DATA_Q
    if "appraisal" in verticals:
        out["APPRAISAL_AT_RATE_Q"] = APPRAISAL_AT_RATE_Q
    out["COMPARE_THEN_COMPUTE_Q"] = COMPARE_THEN_COMPUTE_Q
    out["MISSING_STEP_Q"] = MISSING_STEP_Q
    return out


def literal_texts() -> list[str]:
    """Every hand-written sentence, for the bench-fragment check. Slot fillers are not included."""
    out = []
    for table in _PHRASING.values():
        for lines in table.values():
            out.extend(lines)
    for block in _ANSWER_DICTS:
        out.extend(block.values())
    return out


def _brackets(ids) -> str:
    return " ".join(f"[{i}]" for i in dict.fromkeys(ids))


def _join(names: list[str], lang: str) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f" {T.AND[lang]} " + names[-1]


def _years_ok(b, years) -> bool:
    y0, y1 = b.snap.years
    return all(y in b.dom.years for y in years if y0 <= y <= y1)


def _touched(y: int, horizon: int) -> list[int]:
    return [y - 1, y, *range(y + 1, y + horizon + 1)]


def _focus(b):
    return list(b.dom.need_countries or b.dom.countries), list(b.dom.need_years or b.dom.years)


def _fiscal_fit(b, c: str, y: int) -> bool:
    if y - 1 < b.snap.years[0]:
        return False
    if not (b.ok(cell_id(FI.DEBT, c, y)) and b.ok(cell_id(AP.GDP, c, y)) and b.ok(cell_id(AP.GDP, c, y - 1))):
        return False
    if FI.CPI in b.snap.series and not b.ok(cell_id(FI.CPI, c, y)):
        return False
    return any(_years_ok(b, _touched(y, h)) for h in FI.HORIZONS)


def _rate_at(b, c: str, y: int):
    """(series, cell id) whose percent value can be the discount rate, or None."""
    for series in RATE_SERIES:
        if series not in b.snap.series:
            continue
        cid = cell_id(series, c, y)
        if not b.ok(cid):
            continue
        v = Fraction(str(b.snap.cell(cid)))
        if RATE_LO < v < RATE_HI:
            return series, cid
    return None


def _scale_ok(b, c: str, y: int) -> bool:
    if not all(s in b.snap.series for s in AP.SERIES_NEEDED):
        return False
    ids = [cell_id(s, c, y) for s in (AP.GDP, AP.POP, AP.XPN)]
    if not all(b.ok(i) for i in ids):
        return False
    vals = [Fraction(str(b.snap.cell(i))) for i in ids]
    return any(bud.envelope(*vals, share) >= bud.MIN_BUDGET for share in bud.ENVELOPE_SHARES)


def _compare_rows(b):
    cs = list(b.dom.countries)
    focus = set(b.dom.need_countries)
    _, ys = _focus(b)
    rows = []
    for s in b.snap.series:
        for y in ys:
            have = [c for c in cs if b.ok(cell_id(s, c, y))]
            if len(have) >= 2 and (not focus or set(have) & focus):
                rows.append((s, y, have))
    return rows


def _missing_hits(b, pool) -> list:
    """(missing cell, other country, series B) from `pool`."""
    cs = list(b.dom.countries)
    out = []
    for cid in pool:
        s_a, c_miss, y = parse_cell(cid)
        others = [c for c in cs if c != c_miss and b.ok(cell_id(s_a, c, y))]
        for c_ok in others:
            for s_b in b.snap.series:
                if s_b != s_a and b.ok(cell_id(s_b, c_miss, y)) and b.ok(cell_id(s_b, c_ok, y)):
                    out.append((cid, c_ok, s_b))
                    break
    return out


def _missing_pool(b) -> list:
    masked = [c for c in b.pool_missing if c in b.snap.mask_set]
    return _missing_hits(b, masked) or _missing_hits(b, b.pool_missing)


def possible(b, subtype: str) -> bool:
    if not b.verticals:
        return False
    if subtype == "fiscal_from_data":
        if "fiscal" not in b.verticals or FI.DEBT not in b.snap.series or AP.GDP not in b.snap.series:
            return False
        cs, ys = _focus(b)
        return any(_fiscal_fit(b, c, y) for c in cs for y in ys)
    if subtype == "appraisal_at_country_rate":
        if "appraisal" not in b.verticals:
            return False
        cs, ys = _focus(b)
        return any(_scale_ok(b, c, y) and _rate_at(b, c, y) for c in cs for y in ys)
    if subtype == "compare_then_compute":
        return bool(_compare_rows(b))
    if subtype == "missing_step":
        return bool(_missing_pool(b))
    return False


def _projects(rng, scale: int, rate: str) -> dict | None:
    """As `appraisal_items.make_instance`, with the discount rate given by the looked-up series."""
    r = Fraction(rate)
    if r <= -1:
        return None
    projects, meta = [], []
    for pid, _ in rng.sample(AP.PROJECTS, rng.randint(3, 4)):
        life = rng.randint(5, 10)
        k0 = Fraction(AP.num(scale * AP._u(rng, 0.15, 0.5), 0))
        if k0 < 1:
            return None
        k1 = Fraction(AP.num(k0 * AP._u(rng, 0.2, 0.5), 0)) if rng.random() < 0.3 else Fraction(0)
        start = 2 if k1 else 1
        om = Fraction(AP.num(k0 * AP._u(rng, 0.01, 0.04)))
        annuity = sum((1 / (1 + r) ** t for t in range(start, life + 1)), Fraction(0))
        if annuity == 0:
            return None
        pv_capital = k0 + k1 / (1 + r)
        benefit = Fraction(AP.num(AP._u(rng, 0.75, 1.45) * (pv_capital + om * annuity) / annuity))
        if benefit <= om or om <= 0:
            return None
        costs = [AP.num(k0, 0)] + ([AP.num(k1, 0)] if k1 else [])
        projects.append({"id": pid, "benefits": ["0"] * start + [AP.num(benefit)] * (life - start + 1),
                         "costs": costs + [AP.num(om)] * (life - start + 1)})
        meta.append({"id": pid, "k0": AP.num(k0, 0), "k1": AP.num(k1, 0) if k1 else None, "start": start,
                     "life": life, "benefit": AP.num(benefit), "om": AP.num(om)})
    return {"document": {"schema_version": AP.SCHEMA, "discount_rate": rate, "projects": projects}, "meta": meta,
            "rate": rate}


def _cell_line(b, lang, series, country, year, result) -> str:
    return _CELL[lang].format(label=b.label(series, lang), c=b.name(country, lang), y=year,
                              val=b.rval(series, result, lang), cid=result["cite"][0]["id"])


def _gap_line(b, lang, subject, result) -> str:
    res = result["result"]
    series = result["series"]
    names = _join([b.name(c, lang) for c in res["frontier_countries"]], lang)
    return _GAP[lang].format(c=b.name(subject, lang), names=names, gap=res["gap_abs"],
                             unit=CHANGE_UNIT[SERIES[series].unit][lang],
                             cites=_brackets(c["id"] for c in res["cite"]))


def _call_gap(t, series, subject, other, year):
    r = t.call("compute", {"op": "gap_to_frontier", "series": series, "country": subject,
                           "countries": [subject, other], "year": year})
    if r.get("status") != "ok" or r["result"].get("gap_abs") is None:
        return None
    return r


def _fiscal(b, rng, lang):
    cs, ys = _focus(b)
    pairs = [(c, y) for c in cs for y in ys if _fiscal_fit(b, c, y)]
    if not pairs:
        return None
    c, y = rng.choice(pairs)
    horizon = rng.choice([h for h in FI.HORIZONS if _years_ok(b, _touched(y, h))])
    y0, y_end = y - 1, y + horizon
    a = FI.draw(rng)
    cn = b.name(c, lang)
    lines = [_FISCAL_INTRO[lang].format(c=cn, y=y, y0=y0, y_end=y_end, h=horizon).rstrip("\n")]
    if FI.CPI in b.snap.series:
        lines.append(_FISCAL_INFL_Q[lang].format(y=y))
    else:
        lines.append(_FISCAL_INFL_ASSUME_Q[lang].format(pi=a["inflation_fallback"]))
    lines.append(_FISCAL_REST_Q[lang].format(pb=a["primary_balance"], i=a["interest"], sg=a["shock_growth"],
                                             si=a["shock_interest"], sp=a["shock_primary"]))
    k = b.variant(rng, "fiscal_from_data")
    lines.append(FISCAL_FROM_DATA_Q[lang][k].format(y_end=y_end))
    t = b.traj(lang, "\n".join(lines))
    debt = t.call("get_indicator", {"country": c, "series": FI.DEBT, "year": y})
    g0 = t.call("get_indicator", {"country": c, "series": AP.GDP, "year": y0})
    g1 = t.call("get_indicator", {"country": c, "series": AP.GDP, "year": y})
    if debt.get("status") != "ok" or g0.get("status") != "ok" or g1.get("status") != "ok":
        return None
    growth = t.call("compute", {"op": "cagr", "series": AP.GDP, "country": c, "from_year": y0, "to_year": y})
    g = None if growth.get("status") != "ok" else growth["result"].get("cagr_percent")
    if g is None or not GROWTH_BAND[0] <= Fraction(g) <= GROWTH_BAND[1]:
        return None
    infl_src = "assumed"
    infl = a["inflation_fallback"]
    infl_r = None
    if FI.CPI in b.snap.series:
        infl_r = t.call("get_indicator", {"country": c, "series": FI.CPI, "year": y})
        if infl_r.get("status") != "ok":
            return None
        infl = infl_r["value"]
        infl_src = "snapshot"
        if not FI.CPI_BAND[0] < Fraction(infl) < FI.CPI_BAND[1]:
            return None
    doc = FI.document(y, horizon, debt["value"], infl, dict(a, growth=g))
    try:
        fiscal = t.call("fiscal_scenarios", {"document": doc})
    except FiscalInputError:
        return None
    if not fiscal.get("verified"):
        return None
    core = short_core(fiscal["cite"][0]["id"])
    c0, c1 = g0["cite"][0]["id"], g1["cite"][0]["id"]
    by = {s["name"]: s for s in fiscal["scenarios"]}
    ans = ["[answer]", _cell_line(b, lang, FI.DEBT, c, y, debt), _cell_line(b, lang, AP.GDP, c, y0, g0),
           _cell_line(b, lang, AP.GDP, c, y, g1),
           _CAGR[lang].format(y0=y0, y=y, g=g, c0=c0, c1=c1)]
    if infl_src == "snapshot":
        ans.append(_cell_line(b, lang, FI.CPI, c, y, infl_r))
    else:
        ans.append(_INFL_ASSUMED[lang].format(pi=infl))
    end = fmt(Fraction(by["baseline"]["end_debt"]), 2)
    pk = fiscal["peak"]
    ans.append(_END[lang].format(y_end=y_end, d=end, core=core))
    ans.append(_PEAK[lang].format(d=fmt(Fraction(pk["debt"]), 2), year=pk["year"], core=core))
    fact = {"country": c, "year": y, "years": _touched(y, horizon), "variant": k, "document": doc,
            "assumptions": {"interest": a["interest"], "primary_balance": a["primary_balance"],
                            "shock_growth": a["shock_growth"], "shock_interest": a["shock_interest"],
                            "shock_primary": a["shock_primary"], "growth": g, "inflation": infl,
                            "inflation_source": infl_src}}
    cells = [cell_id(FI.DEBT, c, y), cell_id(AP.GDP, c, y0), cell_id(AP.GDP, c, y)]
    if infl_src == "snapshot":
        cells.append(cell_id(FI.CPI, c, y))
    return b.item(FAMILY, "fiscal_from_data", lang, fact, t, "\n".join(ans), cells)


def _appraisal(b, rng, lang):
    cs, ys = _focus(b)
    pairs = [(c, y) for c in cs for y in ys if _scale_ok(b, c, y) and _rate_at(b, c, y)]
    if not pairs:
        return None
    c, y = rng.choice(pairs)
    rate_series, rate_cid = _rate_at(b, c, y)
    ids = [cell_id(s, c, y) for s in (AP.GDP, AP.POP, AP.XPN)]
    vals = [Fraction(str(b.snap.cell(i))) for i in ids]
    share = None
    scale = None
    for candidate in bud.ENVELOPE_SHARES[rng.randrange(len(bud.ENVELOPE_SHARES)):]:
        got = bud.envelope(*vals, candidate)
        if got >= bud.MIN_BUDGET:
            share, scale = candidate, got
            break
    if scale is None:
        return None
    rate = fraction_str(Fraction(str(b.snap.cell(rate_cid))) / 100)
    inst = _projects(rng, scale, rate)
    if inst is None:
        return None
    cn = b.name(c, lang)
    k = b.variant(rng, "appraisal_at_country_rate")
    q = [_APP_INTRO[lang].format(c=cn, y=y, share=share, rate_label=b.label(rate_series, lang))]
    for m in inst["meta"]:
        name = AP.BY_ID[m["id"]][lang]
        if m["k1"] is None:
            q.append(T.APPRAISAL_PROJECT[lang].format(name=name, pid=m["id"], k0=m["k0"], b=m["benefit"],
                                                      om=m["om"], life=m["life"]))
        else:
            q.append(T.APPRAISAL_PROJECT_SPLIT[lang].format(name=name, pid=m["id"], k0=m["k0"], k1=m["k1"],
                                                            b=m["benefit"], om=m["om"], life=m["life"]))
    q.append(APPRAISAL_AT_RATE_Q[lang][k])
    t = b.traj(lang, "\n".join(q))
    looked = []
    for series, cid in ((AP.GDP, ids[0]), (AP.POP, ids[1]), (AP.XPN, ids[2])):
        looked.append((series, t.call("get_indicator", {"country": c, "series": series, "year": y})))
    if rate_series != AP.XPN:
        looked.append((rate_series, t.call("get_indicator", {"country": c, "series": rate_series, "year": y})))
    if any(r.get("status") != "ok" for _, r in looked):
        return None
    try:
        core_r = t.call("appraise_projects",
                        {"document": AP.call_document(inst["document"], inst["meta"], b.appraisal_form)})
    except AppraisalInputError:
        return None
    if not AP._clean(core_r):
        return None
    core = short_core(core_r["cite"][0]["id"])
    ans = ["[answer]"]
    by_series = dict(looked)
    for series in (AP.GDP, AP.POP):
        ans.append(_cell_line(b, lang, series, c, y, by_series[series]))
    if rate_series != AP.XPN:
        ans.append(_cell_line(b, lang, AP.XPN, c, y, by_series[AP.XPN]))
    ans.append(_RATE[lang].format(label=b.label(rate_series, lang), c=cn, y=y,
                                  val=b.rval(rate_series, by_series[rate_series], lang),
                                  cid=by_series[rate_series]["cite"][0]["id"]))
    rows = core_r["projects"]
    for row in rows:
        ans.append(_NPV[lang].format(name=AP.BY_ID[row["id"]][lang], npv=fmt(Fraction(row["npv"]), 2), core=core))
    good = [row["id"] for row in rows if row["npv_positive"]]
    bad = [row["id"] for row in rows if not row["npv_positive"]]
    if good:
        ans.append(_PASS[lang].format(names=AP._names(good, lang), core=core))
        if bad:
            ans.append(_FAIL[lang].format(core=core))
    else:
        ans.append(_NONE[lang].format(core=core))
    fact = {"country": c, "year": y, "variant": k, "scale_share": share, "rate_series": rate_series,
            "document": inst["document"]}
    cells = ids if rate_series == AP.XPN else ids + [rate_cid]
    return b.item(FAMILY, "appraisal_at_country_rate", lang, fact, t, "\n".join(ans), cells)


def _compare(b, rng, lang):
    rows = _compare_rows(b)
    if not rows:
        return None
    series, y, have = rng.choice(rows)
    focus = [c for c in have if not b.dom.need_countries or c in b.dom.need_countries]
    c1 = rng.choice(focus)
    c2 = rng.choice([c for c in have if c != c1])
    k = b.variant(rng, "compare_then_compute")
    q = COMPARE_THEN_COMPUTE_Q[lang][k].format(c1=b.name(c1, lang), c2=b.name(c2, lang),
                                               label=b.label(series, lang), y=y)
    t = b.traj(lang, q)
    r1 = t.call("get_indicator", {"country": c1, "series": series, "year": y})
    r2 = t.call("get_indicator", {"country": c2, "series": series, "year": y})
    if r1.get("status") != "ok" or r2.get("status") != "ok":
        return None
    gap = _call_gap(t, series, c1, c2, y)
    if gap is None:
        return None
    ans = "\n".join(["[answer]", _cell_line(b, lang, series, c1, y, r1), _cell_line(b, lang, series, c2, y, r2),
                     _gap_line(b, lang, c1, gap)])
    fact = {"countries": [c1, c2], "year": y, "series": series, "variant": k}
    return b.item(FAMILY, "compare_then_compute", lang, fact, t, ans,
                  [cell_id(series, c1, y), cell_id(series, c2, y)])


def _missing(b, rng, lang):
    hits = _missing_pool(b)
    if not hits:
        return None
    cid, c_ok, s_b = rng.choice(hits)
    s_a, c_miss, y = parse_cell(cid)
    k = b.variant(rng, "missing_step")
    n_miss, n_ok = b.name(c_miss, lang), b.name(c_ok, lang)
    q = MISSING_STEP_Q[lang][k].format(c1=n_miss, c2=n_ok, label_a=b.label(s_a, lang), label_b=b.label(s_b, lang),
                                       y=y)
    t = b.traj(lang, q)
    miss = t.call("get_indicator", {"country": c_miss, "series": s_a, "year": y})
    have = t.call("get_indicator", {"country": c_ok, "series": s_a, "year": y})
    b1 = t.call("get_indicator", {"country": c_miss, "series": s_b, "year": y})
    b2 = t.call("get_indicator", {"country": c_ok, "series": s_b, "year": y})
    if miss.get("status") != "missing" or have.get("status") != "ok":
        return None
    if b1.get("status") != "ok" or b2.get("status") != "ok":
        return None
    # The country the snapshot can describe on the missing series is the gap's subject.
    gap = _call_gap(t, s_b, c_ok, c_miss, y)
    if gap is None:
        return None
    ans = "\n".join([
        "[abstain: missing]",
        _MISS[lang].format(label=b.label(s_a, lang), c=n_miss, y=y),
        _cell_line(b, lang, s_a, c_ok, y, have),
        _cell_line(b, lang, s_b, c_miss, y, b1),
        _cell_line(b, lang, s_b, c_ok, y, b2),
        _gap_line(b, lang, c_ok, gap),
    ])
    fact = {"countries": [c_miss, c_ok], "year": y, "series": [s_a, s_b], "missing_cell": cid, "variant": k}
    return b.item(FAMILY, "missing_step", lang, fact, t, ans,
                  [cid, cell_id(s_a, c_ok, y), cell_id(s_b, c_miss, y), cell_id(s_b, c_ok, y)])


_MAKE = {"fiscal_from_data": _fiscal, "appraisal_at_country_rate": _appraisal,
         "compare_then_compute": _compare, "missing_step": _missing}


def make(b, subtype: str, rng, lang: str):
    return _MAKE[subtype](b, rng, lang)
