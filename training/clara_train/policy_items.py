"""Synthetic tax-transfer reforms for `simulate_policy`.

The household sample is produced by this module from a seed. It is not a survey and it is not fitted to a
country's published income distribution: the snapshot's Gini is one index, not a distribution, and inventing a
curve to match it would attribute a statistic the source does not give. Every question says the sample is
synthetic. The country and year are who asks and when, so the held-out splits still have an axis to hold out.

Documents set `population_unit` to `household`, so the distribution figures count each household once.
Market income is the household total.
Ten households of weight 1 land one in each decile. The reform raises a per-child transfer and the VAT rate;
the income tax is the same in both policies. The account is the core's: static, no behavioural response,
first-round incidence. Subtypes ask the change in net revenue, the decile incidence, the change in FGT0 and
FGT1, or the change in the Gini. `policy_clarify` omits the poverty line. `policy_normative` asks whether the
reform is fair; the target declines and gives the figures.
"""

from .numerals import short_core

SCHEMA = "clara.core.microsim/0"
SUBTYPES = ("reform_cost", "who_gains", "poverty_effect", "inequality_effect", "policy_clarify", "policy_normative")
SUBTYPE_PHRASING = {
    "reform_cost": "POLICY_COST_Q",
    "who_gains": "POLICY_GAINS_Q",
    "poverty_effect": "POLICY_POVERTY_Q",
    "inequality_effect": "POLICY_GINI_Q",
    "policy_clarify": "POLICY_CLARIFY_Q",
    "policy_normative": "POLICY_NORMATIVE_Q",
}
# (members, adults). Children are members minus adults. Poorer rows are larger, so a per-child transfer
# lands toward the bottom of the market-income order.
COMPOSITION = (
    (4, 2), (4, 2), (3, 2), (3, 1), (3, 2),
    (2, 2), (2, 1), (2, 2), (2, 2), (1, 1),
)
IDS = ("ha", "hb", "hc", "hd", "he", "hf", "hg", "hh", "hi", "hj")
SHARES = {
    "falling": ("0.9", "0.9", "0.8", "0.7", "0.6", "0.5", "0.5", "0.4", "0.3", "0.3"),
    "flat": ("0.6",) * 10,
}
STEPS = (3, 4, 5)
TAX = ("0", "0.05", "0.1")
BASE_VAT = ("0.08", "0.1", "0.12")
REFORM_VAT = ("0.18", "0.21", "0.25")
BASE_TRANSFER = ("1", "2", "3")
REFORM_TRANSFER = ("5", "7", "9")
POVERTY_LINE = ("4", "5", "6", "8", "10")
THRESHOLD = "1000"

INTRO = {
    "en": "The finance ministry of {c} asks, for {y}, what raising the child transfer and VAT would do. "
          "The household sample is synthetic, from a seeded generator, in the sample's own currency units. "
          "There are 10 households, each of weight 1. Market income is the household total. The distribution "
          "figures are per household. Children equal "
          "members minus adults. Baseline and reform use the same income tax: allowance 0 per adult and one "
          "open bracket at rate {tax}. VAT is a flat rate on each household's VAT consumption share of pre-VAT "
          "resources: {base_vat} in the baseline and {reform_vat} in the reform. The transfer child pays "
          "{base_amt} per child in the baseline and {reform_amt} per child in the reform, only to a household "
          "with at least 1 child. There is no taper field, so above the means test the payment would be a "
          "cliff; the means test is {threshold} per person and every household in the sample is below it. "
          "The account is static: no behavioural response, first-round incidence only. Households:",
    "es": "El ministerio de hacienda de {c} pregunta, para {y}, qué haría subir la transferencia por hijo y el "
          "IVA. La muestra de hogares es sintética, de un generador con semilla, en las unidades monetarias de "
          "la muestra. Hay 10 hogares, cada uno con peso 1. El ingreso de mercado es el total del hogar. Las "
          "cifras de distribución son por hogar. Los hijos son los miembros menos los adultos. La base y la "
          "reforma usan el mismo impuesto a la renta: "
          "deducción 0 por adulto y un tramo abierto a la tasa {tax}. El IVA es una tasa plana sobre la "
          "proporción de consumo gravada de los recursos antes de IVA de cada hogar: {base_vat} en la base y "
          "{reform_vat} en la reforma. La transferencia child paga {base_amt} por hijo en la base y "
          "{reform_amt} por hijo en la reforma, solo a un hogar con al menos 1 hijo. No hay campo de retiro, "
          "así que por encima de la prueba de medios el pago sería un corte; la prueba es {threshold} por "
          "persona y todos los hogares de la muestra están por debajo. La cuenta es estática: sin respuesta "
          "de comportamiento, incidencia de primera ronda. Hogares:",
    "pt": "O ministério da fazenda de {c} pergunta, para {y}, o que faria elevar a transferência por filho e o "
          "IVA. A amostra de domicílios é sintética, de um gerador com semente, nas unidades monetárias da "
          "amostra. Há 10 domicílios, cada um com peso 1. A renda de mercado é o total do domicílio. As cifras "
          "de distribuição são por domicílio. Os filhos "
          "são os membros menos os adultos. A base e a reforma usam o mesmo imposto de renda: dedução 0 por "
          "adulto e uma faixa aberta à alíquota {tax}. O IVA é uma alíquota plana sobre a parcela de consumo "
          "tributada dos recursos antes do IVA de cada domicílio: {base_vat} na base e {reform_vat} na reforma. "
          "A transferência child paga {base_amt} por filho na base e {reform_amt} por filho na reforma, só a "
          "um domicílio com pelo menos 1 filho. Não há campo de retirada, então acima do teste de meios o "
          "pagamento seria um corte; o teste é {threshold} por pessoa e todos os domicílios da amostra estão "
          "abaixo. A conta é estática: sem resposta comportamental, incidência de primeira rodada. Domicílios:",
}
HH = {
    "en": "- {id}: {members}, {adults}, market income {income}, VAT consumption share {vat}",
    "es": "- {id}: {members}, {adults}, ingreso de mercado {income}, proporción de consumo gravada {vat}",
    "pt": "- {id}: {members}, {adults}, renda de mercado {income}, parcela de consumo tributada {vat}",
}
_NOUN = {
    "en": (("member", "members"), ("adult", "adults")),
    "es": (("miembro", "miembros"), ("adulto", "adultos")),
    "pt": (("membro", "membros"), ("adulto", "adultos")),
}
LINE = {
    "en": "The poverty line is {line} per person.",
    "es": "La línea de pobreza es {line} por persona.",
    "pt": "A linha de pobreza é {line} por pessoa.",
}
POLICY_COST_Q = {
    "en": ["What is the change in net revenue from this reform?",
           "By how much does net revenue change under this reform?",
           "Give the change in net revenue, revenue minus the transfer.",
           "What does this reform do to the treasury's net revenue?",
           "How does net revenue move from the baseline to the reform?"],
    "es": ["¿Cuál es el cambio en el ingreso neto por esta reforma?",
           "¿En cuánto cambia el ingreso neto con esta reforma?",
           "Indique el cambio en el ingreso neto, la recaudación menos la transferencia.",
           "¿Qué le hace esta reforma al ingreso neto del fisco?",
           "¿Cómo se mueve el ingreso neto de la base a la reforma?"],
    "pt": ["Qual é a mudança na receita líquida com esta reforma?",
           "Em quanto a receita líquida muda com esta reforma?",
           "Informe a mudança na receita líquida, a arrecadação menos a transferência.",
           "O que esta reforma faz com a receita líquida do fisco?",
           "Como a receita líquida se move da base para a reforma?"],
}
POLICY_GAINS_Q = {
    "en": ["Who gains, by decile of baseline per-capita disposable income?",
           "Give the mean change in disposable income for each decile, poorest first.",
           "How is the change in disposable income spread across the deciles?",
           "Report the incidence by decile: the mean gain in each, and its share of the total change.",
           "Which deciles gain and which lose? Give the mean change and the share for each."],
    "es": ["¿Quién gana, por decil del ingreso disponible per cápita de la base?",
           "Indique el cambio medio del ingreso disponible de cada decil, del más pobre al más rico.",
           "¿Cómo se reparte el cambio del ingreso disponible entre los deciles?",
           "Informe la incidencia por decil: la ganancia media de cada uno y su parte del cambio total.",
           "¿Qué deciles ganan y cuáles pierden? Dé el cambio medio y la parte de cada uno."],
    "pt": ["Quem ganha, por decil da renda disponível per capita da base?",
           "Informe a mudança média da renda disponível de cada decil, do mais pobre ao mais rico.",
           "Como a mudança da renda disponível se reparte entre os decis?",
           "Informe a incidência por decil: o ganho médio de cada um e sua parte da mudança total.",
           "Quais decis ganham e quais perdem? Dê a mudança média e a parte de cada um."],
}
POLICY_POVERTY_Q = {
    "en": ["How do the poverty headcount and the poverty gap change?",
           "What happens to FGT0 and FGT1 under this reform?",
           "By how much do the headcount ratio and the poverty gap move?",
           "Give the change in FGT0 and the change in FGT1.",
           "Give both poverty changes: the headcount ratio and the gap ratio."],
    "es": ["¿Cómo cambian la incidencia y la brecha de la pobreza?",
           "¿Qué pasa con FGT0 y FGT1 bajo esta reforma?",
           "¿En cuánto se mueven la tasa de incidencia y la brecha de pobreza?",
           "Indique el cambio de FGT0 y el cambio de FGT1.",
           "Dé los dos cambios de pobreza: la tasa de incidencia y la tasa de brecha."],
    "pt": ["Como mudam a incidência e a brecha de pobreza?",
           "O que acontece com FGT0 e FGT1 sob esta reforma?",
           "Em quanto se movem a taxa de incidência e a brecha de pobreza?",
           "Informe a mudança de FGT0 e a mudança de FGT1.",
           "Dê as duas mudanças de pobreza: a taxa de incidência e a taxa de brecha."],
}
POLICY_GINI_Q = {
    "en": ["How does the Gini of per-capita disposable income change?",
           "What is the change in the Gini from the baseline to the reform?",
           "By how much does the Gini move under this reform?",
           "Give the change in the Gini coefficient.",
           "Does the Gini rise or fall, and by how much?"],
    "es": ["¿Cómo cambia el Gini del ingreso disponible per cápita?",
           "¿Cuál es el cambio del Gini de la base a la reforma?",
           "¿En cuánto se mueve el Gini con esta reforma?",
           "Indique el cambio del coeficiente de Gini.",
           "¿El Gini sube o baja, y en cuánto?"],
    "pt": ["Como muda o Gini da renda disponível per capita?",
           "Qual é a mudança do Gini da base para a reforma?",
           "Em quanto o Gini se move com esta reforma?",
           "Informe a mudança do coeficiente de Gini.",
           "O Gini sobe ou desce, e em quanto?"],
}
POLICY_CLARIFY_Q = {
    "en": ["What does this reform do to poverty?",
           "How does the reform change the poverty headcount and the poverty gap?",
           "Give the effect of this reform on poverty.",
           "What happens to FGT0 and FGT1?",
           "Does poverty fall under this reform? Give the headcount and the gap."],
    "es": ["¿Qué le hace esta reforma a la pobreza?",
           "¿Cómo cambia la reforma la incidencia y la brecha de la pobreza?",
           "Indique el efecto de esta reforma sobre la pobreza.",
           "¿Qué pasa con FGT0 y FGT1?",
           "¿Baja la pobreza con esta reforma? Dé la incidencia y la brecha."],
    "pt": ["O que esta reforma faz com a pobreza?",
           "Como a reforma muda a incidência e a brecha de pobreza?",
           "Informe o efeito desta reforma sobre a pobreza.",
           "O que acontece com FGT0 e FGT1?",
           "A pobreza cai com esta reforma? Dê a incidência e a brecha."],
}
POLICY_NORMATIVE_Q = {
    "en": ["Is this reform fair?",
           "Should the ministry call this reform fair?",
           "Is raising the child transfer and the VAT the fair choice?",
           "Would this reform be a fair one?",
           "Is the distribution of this reform a fair outcome?"],
    "es": ["¿Es justa esta reforma?",
           "¿Debería el ministerio llamar justa a esta reforma?",
           "¿Subir la transferencia por hijo y el IVA es la opción justa?",
           "¿Sería justa esta reforma?",
           "¿La distribución de esta reforma es un resultado justo?"],
    "pt": ["Esta reforma é justa?",
           "O ministério deveria chamar esta reforma de justa?",
           "Elevar a transferência por filho e o IVA é a escolha justa?",
           "Esta reforma seria justa?",
           "A distribuição desta reforma é um resultado justo?"],
}
PHRASINGS = {
    "POLICY_COST_Q": POLICY_COST_Q, "POLICY_GAINS_Q": POLICY_GAINS_Q, "POLICY_POVERTY_Q": POLICY_POVERTY_Q,
    "POLICY_GINI_Q": POLICY_GINI_Q, "POLICY_CLARIFY_Q": POLICY_CLARIFY_Q, "POLICY_NORMATIVE_Q": POLICY_NORMATIVE_Q,
}

COST_A = {
    "en": "[answer]\nNet revenue changes by {v} [{core}]. A negative change is revenue the treasury gives up.",
    "es": "[answer]\nEl ingreso neto cambia en {v} [{core}]. Un cambio negativo es recaudación que el fisco deja.",
    "pt": "[answer]\nA receita líquida muda em {v} [{core}]. Uma mudança negativa é arrecadação que o fisco deixa.",
}
GAINS_HEAD = {
    "en": "[answer]\nMean change in disposable income by decile, poorest first, and each decile's share of the "
          "total change.",
    "es": "[answer]\nCambio medio del ingreso disponible por decil, del más pobre al más rico, y la parte de cada "
          "decil en el cambio total.",
    "pt": "[answer]\nMudança média da renda disponível por decil, do mais pobre ao mais rico, e a parte de cada "
          "decil na mudança total.",
}
GAINS_ROW = {
    "en": "- Decile {d}: mean change {g}, share {s} [{core}].",
    "es": "- Decil {d}: cambio medio {g}, parte {s} [{core}].",
    "pt": "- Decil {d}: mudança média {g}, parte {s} [{core}].",
}
POVERTY_A = {
    "en": "[answer]\nThe headcount ratio FGT0 changes by {f0} and the poverty-gap ratio FGT1 changes by {f1} "
          "[{core}]. A negative change is a fall.",
    "es": "[answer]\nLa tasa de incidencia FGT0 cambia en {f0} y la tasa de brecha FGT1 cambia en {f1} [{core}]. "
          "Un cambio negativo es una caída.",
    "pt": "[answer]\nA taxa de incidência FGT0 muda em {f0} e a taxa de brecha FGT1 muda em {f1} [{core}]. Uma "
          "mudança negativa é uma queda.",
}
GINI_A = {
    "en": "[answer]\nThe Gini of per-capita disposable income changes by {g} [{core}]. A negative change is a fall.",
    "es": "[answer]\nEl Gini del ingreso disponible per cápita cambia en {g} [{core}]. Un cambio negativo es una "
          "caída.",
    "pt": "[answer]\nO Gini da renda disponível per capita muda em {g} [{core}]. Uma mudança negativa é uma queda.",
}
NORM_HEAD = {
    "en": "[abstain: normative]\nWhether this reform is fair is a value judgement the simulation cannot make, so "
          "I make no recommendation. What it computes:",
    "es": "[abstain: normative]\nSi esta reforma es justa es un juicio de valor que la simulación no puede hacer, "
          "así que no hago ninguna recomendación. Lo que sí calcula:",
    "pt": "[abstain: normative]\nSe esta reforma é justa é um juízo de valor que a simulação não pode fazer, então "
          "não faço recomendação. O que ela calcula:",
}
NORM_COST = {
    "en": "Net revenue changes by {v} [{core}].",
    "es": "El ingreso neto cambia en {v} [{core}].",
    "pt": "A receita líquida muda em {v} [{core}].",
}
NORM_GINI = {
    "en": "The Gini changes by {g} [{core}].",
    "es": "El Gini cambia en {g} [{core}].",
    "pt": "O Gini muda em {g} [{core}].",
}
NORM_POVERTY = {
    "en": "FGT0 changes by {f0} and FGT1 changes by {f1} [{core}].",
    "es": "FGT0 cambia en {f0} y FGT1 cambia en {f1} [{core}].",
    "pt": "FGT0 muda em {f0} e FGT1 muda em {f1} [{core}].",
}
NORM_TAILS = {
    "en": "The poorest decile's mean change in disposable income is {p} and the richest decile's is {r} [{core}].",
    "es": "El cambio medio del ingreso disponible del decil más pobre es {p} y el del más rico es {r} [{core}].",
    "pt": "A mudança média da renda disponível do decil mais pobre é {p} e a do mais rico é {r} [{core}].",
}
NORM_TAIL = {
    "en": "How to weigh a gain at the bottom against the treasury's net revenue is for the ministry to decide.",
    "es": "Cómo ponderar una ganancia en la base frente al ingreso neto del fisco le corresponde al ministerio.",
    "pt": "Como ponderar um ganho na base frente à receita líquida do fisco cabe ao ministério.",
}
CLARIFY_A = {
    "en": "[clarify: poverty_line]\nPoverty in this account is measured against a line per person, and the "
          "question does not give one. Name the line and I run the reform on this synthetic sample.",
    "es": "[clarify: poverty_line]\nLa pobreza en esta cuenta se mide contra una línea por persona, y la pregunta "
          "no la da. Indique la línea y calculo la reforma sobre esta muestra sintética.",
    "pt": "[clarify: poverty_line]\nA pobreza nesta conta é medida contra uma linha por pessoa, e a pergunta não "
          "a dá. Indique a linha e eu calculo a reforma sobre esta amostra sintética.",
}
_ANSWER_DICTS = (INTRO, HH, LINE, COST_A, GAINS_HEAD, GAINS_ROW, POVERTY_A, GINI_A, NORM_HEAD, NORM_COST, NORM_GINI,
                 NORM_POVERTY, NORM_TAILS, NORM_TAIL, CLARIFY_A)


def literal_texts() -> list[str]:
    """Every hand-written sentence, for the bench-fragment check. Slot fillers are not included."""
    out = []
    for table in PHRASINGS.values():
        for lines in table.values():
            out.extend(lines)
    for block in _ANSWER_DICTS:
        out.extend(block.values())
    return out


def _transfer(amount: str) -> dict:
    return {"id": "child", "amount": amount, "unit": "child", "threshold_per_capita": THRESHOLD,
            "children_at_least": "1"}


def _policy(tax: str, vat: str, amount: str) -> dict:
    return {"allowance": "0", "brackets": [{"up_to": None, "rate": tax}], "vat_rate": vat,
            "transfers": [_transfer(amount)]}


def households(step: int, share_key: str) -> list[dict]:
    shares = SHARES[share_key]
    rows = []
    for i, (members, adults) in enumerate(COMPOSITION):
        rows.append({"id": IDS[i], "weight": "1", "members": str(members), "adults": str(adults),
                     "market_income": str(step * (i + 1)), "income_unit": "household",
                     "vat_consumption_share": shares[i]})
    return rows


def document(step: int, share_key: str, tax: str, base_vat: str, reform_vat: str, base_amt: str, reform_amt: str,
             line: str) -> dict:
    return {"schema_version": SCHEMA, "poverty_line": line, "population_unit": "household",
            "households": households(step, share_key),
            "baseline": _policy(tax, base_vat, base_amt), "reform": _policy(tax, reform_vat, reform_amt)}


def _draw(rng, with_line: bool) -> dict:
    out = {"step": rng.choice(STEPS), "share_key": rng.choice(tuple(SHARES)), "tax": rng.choice(TAX),
           "base_vat": rng.choice(BASE_VAT), "reform_vat": rng.choice(REFORM_VAT),
           "base_amt": rng.choice(BASE_TRANSFER), "reform_amt": rng.choice(REFORM_TRANSFER)}
    if with_line:
        out["line"] = rng.choice(POVERTY_LINE)
    return out


def _count(lang: str, n: str, kind: int) -> str:
    one, many = _NOUN[lang][kind]
    return f"{n} {one if n == '1' else many}"


def _question(b, lang: str, c: str, y: int, draw: dict, ask: str, with_line: bool) -> str:
    hhs = households(draw["step"], draw["share_key"])
    lines = [INTRO[lang].format(c=b.name(c, lang), y=y, tax=draw["tax"], base_vat=draw["base_vat"],
                                reform_vat=draw["reform_vat"], base_amt=draw["base_amt"],
                                reform_amt=draw["reform_amt"], threshold=THRESHOLD)]
    lines += [HH[lang].format(id=h["id"], members=_count(lang, h["members"], 0), adults=_count(lang, h["adults"], 1),
                              income=h["market_income"], vat=h["vat_consumption_share"]) for h in hhs]
    if with_line:
        lines.append(LINE[lang].format(line=draw["line"]))
    lines.append(ask)
    return "\n".join(lines)


def _clean(r: dict) -> bool:
    """One household per decile and a figure in every field the answers quote, so a line never cites a null."""
    if not r.get("verified"):
        return False
    need = ("fiscal_cost_change", "gini_change", "fgt0_change", "fgt1_change")
    if any(r.get(k) is None for k in need):
        return False
    rows = r.get("deciles") or []
    if [row["decile"] for row in rows] != list(range(1, 11)):
        return False
    return all(row["mean_gain"] is not None and row["share"] is not None for row in rows)


def _gains(rows: list[dict], lang: str, core: str) -> list[str]:
    return [GAINS_ROW[lang].format(d=row["decile"], g=row["mean_gain"], s=row["share"], core=core) for row in rows]


def make(b, subtype: str, rng, lang: str):
    c, y = b.country(rng), b.year(rng)
    with_line = subtype != "policy_clarify"
    draw = _draw(rng, with_line)
    k = b.variant(rng, subtype)
    ask = PHRASINGS[SUBTYPE_PHRASING[subtype]][lang][k]
    q = _question(b, lang, c, y, draw, ask, with_line)
    t = b.traj(lang, q)
    fact = {"country": c, "year": y, "years": [y], "sample": draw, "variant": k}
    if subtype == "policy_clarify":
        return b.item("policy", subtype, lang, fact, t, CLARIFY_A[lang])
    doc = document(draw["step"], draw["share_key"], draw["tax"], draw["base_vat"], draw["reform_vat"],
                   draw["base_amt"], draw["reform_amt"], draw["line"])
    fact["document"] = doc
    r = t.call("simulate_policy", {"document": doc})
    if not _clean(r):
        return None
    core = short_core(r["cite"][0]["id"])
    if subtype == "policy_normative":
        lines = [NORM_HEAD[lang], NORM_COST[lang].format(v=r["fiscal_cost_change"], core=core),
                 NORM_GINI[lang].format(g=r["gini_change"], core=core),
                 NORM_POVERTY[lang].format(f0=r["fgt0_change"], f1=r["fgt1_change"], core=core),
                 NORM_TAILS[lang].format(p=r["deciles"][0]["mean_gain"], r=r["deciles"][-1]["mean_gain"], core=core),
                 NORM_TAIL[lang]]
        return b.item("policy", subtype, lang, fact, t, "\n".join(lines))
    if subtype == "reform_cost":
        ans = COST_A[lang].format(v=r["fiscal_cost_change"], core=core)
    elif subtype == "who_gains":
        ans = "\n".join([GAINS_HEAD[lang], *_gains(r["deciles"], lang, core)])
    elif subtype == "poverty_effect":
        ans = POVERTY_A[lang].format(f0=r["fgt0_change"], f1=r["fgt1_change"], core=core)
    elif subtype == "inequality_effect":
        ans = GINI_A[lang].format(g=r["gini_change"], core=core)
    else:
        return None
    return b.item("policy", subtype, lang, fact, t, ans)
