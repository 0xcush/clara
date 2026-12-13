"""Synthetic budget instances: seeded programme templates scaled to a country's real fiscal size.

The envelope is a stated share of central government expense, which is the snapshot's GDP per capita x population
x expense share of GDP for that country-year; programme costs, benefit scores and limits are drawn relative to it.
Benefit scores are appraisal inputs we invent, said so in every question; nothing here is a measured outcome.
"""

from fractions import Fraction

from .numerals import fmt

SCHEMA = "clara.core.lp.budget/1"

SECTORS = {
    "health": {"en": "health", "es": "salud", "pt": "saúde"},
    "education": {"en": "education", "es": "educación", "pt": "educação"},
    "infrastructure": {"en": "infrastructure", "es": "infraestructura", "pt": "infraestrutura"},
    "social": {"en": "social protection", "es": "protección social", "pt": "proteção social"},
    "water": {"en": "water and sanitation", "es": "agua y saneamiento", "pt": "água e saneamento"},
}

# (id, sector, kind, names). Ids carry no digits, so no number token leaks out of a programme name.
PROGRAMMES = [
    ("primary_care", "health", "continuous",
     {"en": "primary care staffing", "es": "personal de atención primaria", "pt": "equipes de atenção primária"}),
    ("vaccination", "health", "continuous",
     {"en": "vaccination campaign", "es": "campaña de vacunación", "pt": "campanha de vacinação"}),
    ("hospital_wing", "health", "binary",
     {"en": "district hospital wing", "es": "ala de hospital distrital", "pt": "ala de hospital distrital"}),
    ("teacher_training", "education", "continuous",
     {"en": "teacher training", "es": "formación docente", "pt": "formação de professores"}),
    ("school_meals", "education", "continuous",
     {"en": "school meals", "es": "alimentación escolar", "pt": "merenda escolar"}),
    ("secondary_school", "education", "binary",
     {"en": "secondary school building", "es": "edificio de escuela secundaria", "pt": "prédio de escola secundária"}),
    ("rural_roads", "infrastructure", "continuous",
     {"en": "rural road maintenance", "es": "mantenimiento de caminos rurales", "pt": "manutenção de estradas rurais"}),
    ("street_lighting", "infrastructure", "continuous",
     {"en": "street lighting", "es": "alumbrado público", "pt": "iluminação pública"}),
    ("river_bridge", "infrastructure", "binary",
     {"en": "river bridge", "es": "puente fluvial", "pt": "ponte fluvial"}),
    ("cash_transfers", "social", "continuous",
     {"en": "conditional cash transfers", "es": "transferencias monetarias condicionadas",
      "pt": "transferências condicionadas de renda"}),
    ("childcare", "social", "continuous",
     {"en": "early childhood centres", "es": "centros de primera infancia", "pt": "centros de primeira infância"}),
    ("water_connections", "water", "continuous",
     {"en": "household water connections", "es": "conexiones domiciliarias de agua",
      "pt": "ligações domiciliares de água"}),
    ("treatment_plant", "water", "binary",
     {"en": "water treatment plant", "es": "planta potabilizadora", "pt": "estação de tratamento de água"}),
]
BY_ID = {p[0]: p for p in PROGRAMMES}

ENVELOPE_SHARES = ("0.25", "0.5", "1")  # percent of central government expense
MIN_BUDGET = 20  # USD million; smaller envelopes give degenerate instances


def envelope(gdp_pc: Fraction, pop: Fraction, expense_pct: Fraction, share_pct: str) -> int:
    """USD million, rounded half away from zero to a whole number."""
    gdp_musd = gdp_pc * pop / 10 ** 6
    return int(fmt(gdp_musd * expense_pct / 100 * Fraction(share_pct) / 100, 0))


def _q(rng, lo: float, hi: float, places: int) -> Fraction:
    return Fraction(fmt(Fraction(rng.uniform(lo, hi)).limit_denominator(10 ** 6), places))


def make_instance(rng, budget: int, *, infeasible: bool = False, milp: bool | None = None,
                  sweep: bool = True) -> dict:
    """A budget/1 document plus the display metadata the templates need.

    Feasible instances: a cap on one sector, a floor on another below that sector's capacity and the budget.
    Infeasible instances: continuous only, two floors that each fit their sector but together exceed the budget,
    so the Farkas ray names the budget and both floors.
    """
    sectors = rng.sample(sorted(SECTORS), 3)
    progs = []
    if milp is None:
        milp = rng.random() < 0.4
    for s in sectors:
        cont = [p for p in PROGRAMMES if p[1] == s and p[2] == "continuous"]
        progs.extend(rng.sample(cont, min(len(cont), rng.choice((1, 2)))))
    if milp and not infeasible:
        binaries = [p for p in PROGRAMMES if p[1] in sectors and p[2] == "binary"]
        if binaries:
            progs.extend(rng.sample(binaries, min(len(binaries), rng.choice((1, 2)))))
        else:
            milp = False
    B = Fraction(budget)
    programs, capacity = [], {s: Fraction(0) for s in sectors}
    # Continuous capacity is drawn at 1.3-2.2x the budget in total, so the budget row binds and the trade-off moves.
    n_cont = sum(p[2] == "continuous" for p in progs)
    share_lo, share_hi = 1.3 / n_cont, 2.2 / n_cont
    for pid, sector, kind, _ in progs:
        if kind == "binary":
            cost = Fraction(fmt(B * _q(rng, 0.08, 0.25, 2), 0)) or Fraction(1)
            benefit = _q(rng, 0.9, 2.6, 2) * cost
            programs.append({"id": pid, "kind": "binary", "benefit": fmt(benefit, 2), "cost": fmt(cost, 0)})
        else:
            hi = rng.randint(5, 40)
            max_spend = B * _q(rng, share_lo, share_hi, 2)
            cost = max(Fraction(1, 100), Fraction(fmt(max_spend / hi, 2)))
            benefit = max(Fraction(1, 100), Fraction(fmt(cost * _q(rng, 0.8, 3.0, 2), 2)))
            programs.append({"id": pid, "benefit": fmt(benefit, 2), "cost": fmt(cost, 2), "hi": str(hi)})
            capacity[sector] += cost * hi
    groups = []
    members = {s: [p[0] for p in progs if p[1] == s] for s in sectors}
    if infeasible:
        a, b = [s for s in sectors if capacity[s] > 0][:2]
        fa = min(capacity[a], B * _q(rng, 0.55, 0.7, 2))
        fb = max(B - fa + 1, min(capacity[b], B * _q(rng, 0.55, 0.7, 2)))
        if fa + fb <= B or fb > capacity[b]:
            return None
        groups = [{"id": a, "programs": members[a], "floor": fmt(fa, 0)},
                  {"id": b, "programs": members[b], "floor": fmt(fb, 0)}]
        if Fraction(groups[0]["floor"]) > capacity[a] or Fraction(groups[1]["floor"]) > capacity[b]:
            return None
    else:
        cap_s, floor_s = sectors[0], sectors[1]
        cap = B * _q(rng, 0.2, 0.4, 2)
        floor = min(capacity[floor_s] * Fraction(9, 10), B * _q(rng, 0.1, 0.3, 2))
        if floor < 1:
            return None
        groups = [{"id": cap_s, "programs": members[cap_s], "cap": fmt(cap, 0)},
                  {"id": floor_s, "programs": members[floor_s], "floor": fmt(floor, 0)}]
    doc = {"schema_version": SCHEMA, "budget": str(budget), "programs": programs, "groups": groups}
    if sweep and not infeasible:
        lo, hi = int(fmt(B * Fraction(8, 10), 0)), int(fmt(B * Fraction(12, 10), 0))
        doc["budget_sweep"] = [str(lo), str(budget), str(hi)]
    return {"document": doc, "sectors": sectors, "milp": milp, "infeasible": infeasible}
