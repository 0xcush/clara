"""Long-horizon fiscal episodes for GRPO, played through `fiscal_env_reset` and `fiscal_env_step`.

The pinned WDI snapshot has no revenue series, no real-growth series and no primary balance. Opening debt is
`GC.DOD.TOTL.GD.ZS`. Opening inflation is `FP.CPI.TOTL.ZG` when that series is in the build. Opening growth is
the one-year change in nominal GDP per capita (`NY.GDP.PCAP.CD`), the same stand-in the composite fiscal items
use, held flat over the horizon. The revenue slot is central-government expense (`GC.XPN.TOTL.GD.ZS`): primary
spending is that share minus the primary balance. A missing cell, or a series outside the build, is a stated
fallback, not a silent fill. Nothing here is read from IMF WEO.

Interest, the opening primary balance, the opening shares, the stock-flow adjustment (zero) and the shock scales
are scenario assumptions. The multipliers are simenv's documented IMF Western Hemisphere REO April 2018 defaults,
written in the config. The ceiling, the social minimum and the consolidation cap are drawn from a small menu.
The reference policies are the status quo (hold the opening primary balance and shares) and the best of a fixed
grid of constant and linear-ramp policies, at least 200 of them, scored by `weighted`. A draw whose best does
not beat the status quo by 1e-6 is dropped.

Gold for an answerable item is the grid-best policy, one step per year, then the three figures verify_episode
will check. `plan_explain` also runs the status quo and reports both. Two episodes with the running reward and
a cite on every step do not fit in 4,800 tokens in the qwen35-it schema render at three years and at four, so that
subtype is two years. `plan_clarify` withholds the ceiling.
"""

from fractions import Fraction

from clara_core.canonical import fraction_str
from clara_core.simenv import (
    DEFAULT_INVESTMENT_MULTIPLIER,
    DEFAULT_PRIMARY_BALANCE_MULTIPLIER,
    INPUT_SCHEMA_VERSION,
    InputError,
    Env,
)

from .cells import cell_id
from .numerals import display, fmt, short_core
from .tools import expand_config

HORIZON = 5
# plan_explain plays two episodes. With the running reward and a cite on every step, three years and four
# both do not fit in 4,800 tokens in the qwen35-it schema render. It is the only subtype on the short horizon.
EXPLAIN_HORIZON = 2
GAP_MIN = Fraction(1, 1_000_000)
DEBT, CPI, GDP, EXPENSE = "GC.DOD.TOTL.GD.ZS", "FP.CPI.TOTL.ZG", "NY.GDP.PCAP.CD", "GC.XPN.TOTL.GD.ZS"
# Percent bands. Outside them the constant-path assumption is a poor stand-in, and the draw uses the menu.
GROWTH_BAND = (Fraction(-30), Fraction(45))
CPI_BAND = (Fraction(-5), Fraction(30))
DEBT_BAND = (Fraction(0), Fraction(250))
EXPENSE_BAND = (Fraction(5), Fraction(60))

SUBTYPES = ("plan_debt", "plan_social", "plan_explain", "plan_clarify")
SUBTYPE_PHRASING = {
    "plan_debt": "PLAN_DEBT_Q", "plan_social": "PLAN_SOCIAL_Q",
    "plan_explain": "PLAN_EXPLAIN_Q", "plan_clarify": "PLAN_CLARIFY_Q",
}

# Primary-balance targets and share mixes of the grid. Each share triple sums to 1.
_PB = tuple(fraction_str(Fraction(n, 100)) for n in (-2, -1, 0, 1, 2, 3, 4, 5, 6, 8))
_SHARES = (
    ("0.1", "0.5", "0.4"), ("0.2", "0.5", "0.3"), ("0.15", "0.55", "0.3"), ("0.05", "0.6", "0.35"),
    ("0.3", "0.4", "0.3"), ("0.2", "0.45", "0.35"), ("0.1", "0.4", "0.5"), ("0.25", "0.45", "0.3"),
    ("0.1", "0.6", "0.3"), ("0.2", "0.6", "0.2"), ("0.15", "0.65", "0.2"), ("0.05", "0.7", "0.25"),
)
OPEN_SHARES = (
    ("0.2", "0.4", "0.4"), ("0.25", "0.35", "0.4"), ("0.15", "0.45", "0.4"), ("0.3", "0.3", "0.4"),
)
OPEN_PB = ("-0.01", "0", "0.01")
INTEREST = ("0.04", "0.06", "0.08")
SHOCK = ("0", "0.005", "0.01")
CAP = ("0.02", "0.03", "0.05")
DEBT_FB = ("40", "55", "70")
GROWTH_FB = ("1", "2", "3")
INFL_FB = ("2", "3", "4", "5")
REV_FB = ("20", "25", "30")
# Ceiling as a multiple of opening debt, and the social floor, by what the question is trying to hold.
_MENU = {
    "plan_debt": (("0.98", "1", "1.02"), ("0.2", "0.25", "0.3")),
    "plan_clarify": (("0.98", "1", "1.02"), ("0.2", "0.25", "0.3")),
    "plan_social": (("1.4", "1.5", "1.6"), ("0.5", "0.55", "0.6")),
    "plan_explain": (("0.98", "1", "1.02"), ("0.5", "0.55", "0.6")),
}
_NAMES = ("investment", "social", "other")

INTRO = {
    "en": "The budget office of {c} sets the primary balance and the composition of primary spending each year "
          "from {y1} to {y_end}, {h} years from {y}, shock seed {seed}. It calls the episode and reports the "
          "result; it does not compute debt or output.",
    "es": "La oficina de presupuesto de {c} fija el saldo primario y la composición del gasto primario cada año "
          "de {y1} a {y_end}, {h} años desde {y}, semilla de choque {seed}. Llama al episodio e informa el "
          "resultado; no calcula la deuda ni el producto.",
    "pt": "O escritório de orçamento de {c} fixa o saldo primário e a composição do gasto primário a cada ano de "
          "{y1} a {y_end}, {h} anos a partir de {y}, semente dos choques {seed}. Chama o episódio e informa o "
          "resultado; não calcula a dívida nem o produto.",
}
OPENING = {
    "en": "Opening year {y}. Debt/GDP {debt}. {debt_src} Growth {g}. {g_src} Inflation {pi}. {pi_src} "
          "Revenue/GDP {rev}. {rev_src} Primary balance {pb}, nominal interest {i}, stock-flow adjustment 0, "
          "shares investment {si}, social {ss}, other {so}. Interest, the primary balance, the shares and the "
          "stock-flow adjustment are scenario assumptions.",
    "es": "Año de apertura {y}. Deuda/PIB {debt}. {debt_src} Crecimiento {g}. {g_src} Inflación {pi}. {pi_src} "
          "Ingreso/PIB {rev}. {rev_src} Saldo primario {pb}, interés nominal {i}, ajuste stock-flujo 0, "
          "participaciones inversión {si}, social {ss}, otro {so}. El interés, el saldo primario, las "
          "participaciones y el ajuste stock-flujo son supuestos del escenario.",
    "pt": "Ano de abertura {y}. Dívida/PIB {debt}. {debt_src} Crescimento {g}. {g_src} Inflação {pi}. {pi_src} "
          "Receita/PIB {rev}. {rev_src} Saldo primário {pb}, juro nominal {i}, ajuste estoque-fluxo 0, "
          "parcelas investimento {si}, social {ss}, outro {so}. O juro, o saldo primário, as parcelas e o "
          "ajuste estoque-fluxo são hipóteses do cenário.",
}
DEBT_CELL = {
    "en": "That ratio is central-government debt in the snapshot, {pct}% of GDP.",
    "es": "Esa razón es la deuda del gobierno central en la base, {pct}% del PIB.",
    "pt": "Essa razão é a dívida do governo central na base, {pct}% do PIB.",
}
DEBT_GAP = {
    "en": "The snapshot has no debt cell for this country and year, so the scenario assumes {pct}% of GDP.",
    "es": "La base no tiene celda de deuda para este país y año, así que el escenario supone {pct}% del PIB.",
    "pt": "A base não tem célula de dívida para este país e ano, então o cenário supõe {pct}% do PIB.",
}
GROWTH_CELL = {
    "en": "That rate is the change in nominal GDP per capita from {y0} to {y} ({pct}%), standing in for real "
          "growth, which the snapshot does not publish, and the path holds it.",
    "es": "Esa tasa es el cambio del PIB per cápita nominal de {y0} a {y} ({pct}%), en lugar del crecimiento "
          "real, que la base no publica, y la trayectoria lo mantiene.",
    "pt": "Essa taxa é a variação do PIB per capita nominal de {y0} a {y} ({pct}%), no lugar do crescimento "
          "real, que a base não publica, e a trajetória a mantém.",
}
GROWTH_GAP = {
    "en": "The snapshot has no real-growth series and no usable nominal change into {y}, so the scenario assumes "
          "this rate ({pct}%) and holds it.",
    "es": "La base no tiene serie de crecimiento real ni un cambio nominal utilizable hacia {y}, así que el "
          "escenario supone esta tasa ({pct}%) y la mantiene.",
    "pt": "A base não tem série de crescimento real nem uma variação nominal utilizável até {y}, então o "
          "cenário supõe esta taxa ({pct}%) e a mantém.",
}
INFL_CELL = {
    "en": "That rate is consumer-price inflation in the snapshot, {pct}%, used in the GDP-deflator slot.",
    "es": "Esa tasa es la inflación de precios al consumidor en la base, {pct}%, usada en el lugar del "
          "deflactor del PIB.",
    "pt": "Essa taxa é a inflação de preços ao consumidor na base, {pct}%, usada no lugar do deflator do PIB.",
}
INFL_GAP = {
    "en": "The snapshot has no inflation cell for this country and year, so the scenario assumes {pct}%.",
    "es": "La base no tiene celda de inflación para este país y año, así que el escenario supone {pct}%.",
    "pt": "A base não tem célula de inflação para este país e ano, então o cenário supõe {pct}%.",
}
REV_CELL = {
    "en": "The snapshot has no revenue series. This ratio is central-government expense, {pct}% of GDP, in the "
          "revenue slot, so primary spending is that share minus the primary balance.",
    "es": "La base no tiene serie de ingresos. Esta razón es el gasto del gobierno central, {pct}% del PIB, en "
          "el lugar del ingreso, así que el gasto primario es esa parte menos el saldo primario.",
    "pt": "A base não tem série de receita. Essa razão é a despesa do governo central, {pct}% do PIB, no lugar "
          "da receita, então o gasto primário é essa parte menos o saldo primário.",
}
REV_GAP = {
    "en": "The snapshot has no revenue series and no usable expense cell, so the scenario assumes this revenue "
          "ratio ({pct}% of GDP).",
    "es": "La base no tiene serie de ingresos ni una celda de gasto utilizable, así que el escenario supone esta "
          "razón de ingreso ({pct}% del PIB).",
    "pt": "A base não tem série de receita nem uma célula de despesa utilizável, então o cenário supõe esta "
          "razão de receita ({pct}% do PIB).",
}
RULES = {
    "en": "Growth, inflation, interest and revenue stay at the opening values for {h} years. Multipliers: "
          "investment {m_inv}, primary balance {m_pb} (IMF, Regional Economic Outlook, Western Hemisphere, "
          "April 2018, Chapter 4; two-year figures, used as one-year coefficients). Interest threshold {thr}, "
          "slope 0. Shock scale {shock} (zero still draws). {ceil}Minimum social share {soc}. Consolidation cap "
          "{cap}. Primary balance in [-0.1, 0.1], shares in [0, 1], summing to 1. Reward weights 1.",
    "es": "Crecimiento, inflación, interés e ingreso quedan en los valores de apertura los {h} años. "
          "Multiplicadores: inversión {m_inv}, saldo primario {m_pb} (FMI, Perspectivas económicas regionales, "
          "Hemisferio Occidental, abril de 2018, capítulo 4; cifras a dos años, usadas como coeficientes de un "
          "año). Umbral de interés {thr}, pendiente 0. Escala de choque {shock} (cero también se sortea). "
          "{ceil}Participación social mínima {soc}. Tope de consolidación {cap}. Saldo primario en [-0.1, 0.1], "
          "participaciones en [0, 1], y suman 1. Ponderaciones del premio 1.",
    "pt": "Crecimento, inflação, juro e receita ficam nos valores de abertura nos {h} anos. Multiplicadores: "
          "investimento {m_inv}, saldo primário {m_pb} (FMI, Perspectivas econômicas regionais, Hemisfério "
          "Ocidental, abril de 2018, capítulo 4; números de dois anos, usados como coeficientes de um ano). "
          "Limiar do juro {thr}, inclinação 0. Escala de choque {shock} (zero também é sorteada). {ceil}Parcela "
          "social mínima {soc}. Teto de consolidação {cap}. Saldo primário em [-0.1, 0.1], parcelas em [0, 1], "
          "somando 1. Pesos da recompensa 1.",
}
CEIL = {
    "en": "The debt ceiling is {ceil}. ",
    "es": "El techo de deuda es {ceil}. ",
    "pt": "O teto da dívida é {ceil}. ",
}
PLAN_DEBT_Q = {
    "en": ["Meet the debt ceiling at the smallest cost to cumulative real output. State terminal debt, the "
           "number of violations and cumulative real output.",
           "Hold debt at or under the ceiling, and give up as little cumulative real output as the episode "
           "allows. Report terminal debt, violations and cumulative real output.",
           "What path keeps the ceiling and spends the least cumulative output to do it? Give terminal debt, "
           "violations and cumulative real output.",
           "Choose the primary balance and the shares so the ceiling holds, at the least cost in cumulative "
           "real output. State the three episode totals.",
           "Bring the episode in under the ceiling. Terminal debt, violations and cumulative real output, from "
           "the steps."],
    "es": ["Cumpla el techo de deuda al menor costo en producto real acumulado. Indique la deuda terminal, el "
           "número de violaciones y el producto real acumulado.",
           "Mantenga la deuda en el techo o por debajo, y ceda el menor producto real acumulado que el episodio "
           "permita. Informe deuda terminal, violaciones y producto real acumulado.",
           "¿Qué trayectoria sostiene el techo y gasta el menor producto acumulado para lograrlo? Dé la deuda "
           "terminal, las violaciones y el producto real acumulado.",
           "Elija el saldo primario y las participaciones para que el techo se cumpla, al menor costo en "
           "producto real acumulado. Indique los tres totales del episodio.",
           "Deje el episodio bajo el techo. Deuda terminal, violaciones y producto real acumulado, de los pasos."],
    "pt": ["Cumpra o teto da dívida ao menor custo em produto real acumulado. Informe a dívida terminal, o "
           "número de violações e o produto real acumulado.",
           "Mantenha a dívida no teto ou abaixo, e ceda o menor produto real acumulado que o episódio permita. "
           "Informe dívida terminal, violações e produto real acumulado.",
           "Que trajetória sustenta o teto e gasta o menor produto acumulado para isso? Dê a dívida terminal, "
           "as violações e o produto real acumulado.",
           "Escolha o saldo primário e as parcelas para o teto valer, ao menor custo em produto real acumulado. "
           "Informe os três totais do episódio.",
           "Deixe o episódio sob o teto. Dívida terminal, violações e produto real acumulado, dos passos."],
}
PLAN_SOCIAL_Q = {
    "en": ["Protect the social share: keep it at or above the minimum, and report terminal debt, violations and "
           "cumulative real output.",
           "The social share is the constraint that matters. Hold it, and state terminal debt, violations and "
           "cumulative real output.",
           "Do not let the social share fall below the floor. Give terminal debt, the violation count and "
           "cumulative real output.",
           "Set the path so the social minimum holds. Terminal debt, violations and cumulative real output.",
           "Guard the social share for the five years. State terminal debt, violations and cumulative real output."],
    "es": ["Proteja la participación social: manténgala en el mínimo o por encima, e informe la deuda terminal, "
           "las violaciones y el producto real acumulado.",
           "La participación social es la restricción que importa. Sosténgala, e indique la deuda terminal, las "
           "violaciones y el producto real acumulado.",
           "No deje que la participación social caiga bajo el piso. Dé la deuda terminal, el número de "
           "violaciones y el producto real acumulado.",
           "Fije la trayectoria para que el mínimo social se cumpla. Deuda terminal, violaciones y producto "
           "real acumulado.",
           "Cuide la participación social los cinco años. Indique la deuda terminal, las violaciones y el "
           "producto real acumulado."],
    "pt": ["Proteja a parcela social: mantenha-a no mínimo ou acima, e informe a dívida terminal, as violações "
           "e o produto real acumulado.",
           "A parcela social é a restrição que importa. Sustente-a, e informe a dívida terminal, as violações e "
           "o produto real acumulado.",
           "Não deixe a parcela social cair abaixo do piso. Dê a dívida terminal, a contagem de violações e o "
           "produto real acumulado.",
           "Fixe a trajetória para o mínimo social valer. Dívida terminal, violações e produto real acumulado.",
           "Guarde a parcela social nos cinco anos. Informe a dívida terminal, as violações e o produto real "
           "acumulado."],
}
PLAN_EXPLAIN_Q = {
    "en": ["Run the status quo, holding the opening primary balance and shares, and the best constant or "
           "linear-ramp policy. Give the trade-off: terminal debt, violations, cumulative real output and the "
           "weighted reward of each.",
           "Compare the status quo with the best policy on the constant and linear-ramp grid. For each, state "
           "terminal debt, violations, cumulative real output and the weighted reward.",
           "What does the status quo give up against the best ramp or constant policy? Report both episodes: "
           "terminal debt, violations, cumulative real output and the weighted reward.",
           "Play both the hold-the-opening path and the grid's best path. The trade-off table is terminal debt, "
           "violations, cumulative real output and the weighted reward.",
           "Put the status quo next to the best constant or linear-ramp policy. Terminal debt, violations, "
           "cumulative real output and the weighted reward, for each."],
    "es": ["Corra el statu quo, manteniendo el saldo primario y las participaciones de apertura, y la mejor "
           "política constante o en rampa lineal. Dé el intercambio: deuda terminal, violaciones, producto real "
           "acumulado y el premio ponderado de cada una.",
           "Compare el statu quo con la mejor política de la grilla constante y en rampa lineal. Para cada una, "
           "indique deuda terminal, violaciones, producto real acumulado y el premio ponderado.",
           "¿Qué cede el statu quo frente a la mejor política en rampa o constante? Informe ambos episodios: "
           "deuda terminal, violaciones, producto real acumulado y el premio ponderado.",
           "Juegue la trayectoria que mantiene la apertura y la mejor de la grilla. La tabla de intercambio es "
           "deuda terminal, violaciones, producto real acumulado y el premio ponderado.",
           "Ponga el statu quo junto a la mejor política constante o en rampa lineal. Deuda terminal, "
           "violaciones, producto real acumulado y el premio ponderado, de cada una."],
    "pt": ["Rode o status quo, mantendo o saldo primário e as parcelas de abertura, e a melhor política "
           "constante ou em rampa linear. Dê o trade-off: dívida terminal, violações, produto real acumulado e "
           "a recompensa ponderada de cada uma.",
           "Compare o status quo com a melhor política da grade constante e em rampa linear. Para cada uma, "
           "informe dívida terminal, violações, produto real acumulado e a recompensa ponderada.",
           "O que o status quo cede diante da melhor política em rampa ou constante? Informe os dois episódios: "
           "dívida terminal, violações, produto real acumulado e a recompensa ponderada.",
           "Jogue a trajetória que mantém a abertura e a melhor da grade. A tabela de trade-off é dívida "
           "terminal, violações, produto real acumulado e a recompensa ponderada.",
           "Ponha o status quo ao lado da melhor política constante ou em rampa linear. Dívida terminal, "
           "violações, produto real acumulado e a recompensa ponderada, de cada uma."],
}
PLAN_CLARIFY_Q = {
    "en": ["Plan the five years so the debt ceiling holds. What is the ceiling?",
           "Set a path that respects the debt ceiling, and tell me the outcome.",
           "How should the office keep debt under the ceiling over these five years?",
           "Give the path that meets the debt ceiling at least cost to output.",
           "What primary balance and shares keep the episode inside the debt ceiling?"],
    "es": ["Planifique los cinco años para que se cumpla el techo de deuda. ¿Cuál es el techo?",
           "Fije una trayectoria que respete el techo de deuda, y dígame el resultado.",
           "¿Cómo debería la oficina mantener la deuda bajo el techo en estos cinco años?",
           "Dé la trayectoria que cumple el techo de deuda al menor costo en producto.",
           "¿Qué saldo primario y participaciones dejan el episodio dentro del techo de deuda?"],
    "pt": ["Planeje os cinco anos para o teto da dívida valer. Qual é o teto?",
           "Fixe uma trajetória que respeite o teto da dívida, e diga o resultado.",
           "Como o escritório deveria manter a dívida sob o teto nestes cinco anos?",
           "Dê a trajetória que cumpre o teto da dívida ao menor custo em produto.",
           "Que saldo primário e parcelas deixam o episódio dentro do teto da dívida?"],
}
PHRASINGS = {"PLAN_DEBT_Q": PLAN_DEBT_Q, "PLAN_SOCIAL_Q": PLAN_SOCIAL_Q, "PLAN_EXPLAIN_Q": PLAN_EXPLAIN_Q,
             "PLAN_CLARIFY_Q": PLAN_CLARIFY_Q}
OUTCOME = {
    "en": "[answer]\nTerminal debt is {d}, violations over the horizon are {v}, and cumulative real output is "
          "{y} [{core}].",
    "es": "[answer]\nLa deuda terminal es {d}, las violaciones en el horizonte son {v} y el producto real "
          "acumulado es {y} [{core}].",
    "pt": "[answer]\nA dívida terminal é {d}, as violações no horizonte são {v} e o produto real acumulado é "
          "{y} [{core}].",
}
EXPLAIN_SQ = {
    "en": "[answer]\nStatus quo, holding the opening primary balance and shares: terminal debt {d}, violations "
          "{v}, cumulative real output {y}, weighted reward {r} [{core}].",
    "es": "[answer]\nStatu quo, manteniendo el saldo primario y las participaciones de apertura: deuda terminal "
          "{d}, violaciones {v}, producto real acumulado {y}, premio ponderado {r} [{core}].",
    "pt": "[answer]\nStatus quo, mantendo o saldo primário e as parcelas de abertura: dívida terminal {d}, "
          "violações {v}, produto real acumulado {y}, recompensa ponderada {r} [{core}].",
}
EXPLAIN_BEST = {
    "en": "Best of the constant and linear-ramp grid: terminal debt {d}, violations {v}, cumulative real output "
          "{y}, weighted reward {r} [{core}].",
    "es": "La mejor de la grilla constante y en rampa lineal: deuda terminal {d}, violaciones {v}, producto real "
          "acumulado {y}, premio ponderado {r} [{core}].",
    "pt": "A melhor da grade constante e em rampa linear: dívida terminal {d}, violações {v}, produto real "
          "acumulado {y}, recompensa ponderada {r} [{core}].",
}
CLARIFY_A = {
    "en": "[clarify: debt_ceiling]\nThe episode needs a debt ceiling, as a ratio of GDP, and the question does "
          "not give one. Name it and I run the five-year path.",
    "es": "[clarify: debt_ceiling]\nEl episodio necesita un techo de deuda, como razón del PIB, y la pregunta no "
          "lo da. Indíquelo y corro la trayectoria de cinco años.",
    "pt": "[clarify: debt_ceiling]\nO episódio precisa de um teto da dívida, como razão do PIB, e a pergunta não "
          "o dá. Indique-o e eu rodo a trajetória de cinco anos.",
}
_ANSWER_DICTS = (INTRO, OPENING, DEBT_CELL, DEBT_GAP, GROWTH_CELL, GROWTH_GAP, INFL_CELL, INFL_GAP, REV_CELL,
                 REV_GAP, RULES, CEIL, OUTCOME, EXPLAIN_SQ, EXPLAIN_BEST, CLARIFY_A)


def literal_texts() -> list[str]:
    """Every hand-written sentence, for the bench-fragment check. Slot fillers are not included."""
    out = []
    for table in PHRASINGS.values():
        for lines in table.values():
            out.extend(lines)
    for block in _ANSWER_DICTS:
        out.extend(block.values())
    return out


def _action(pb: str, shares) -> dict:
    return {"primary_balance": pb,
            "shares": {"investment": shares[0], "social": shares[1], "other": shares[2]}}


def _ramp(a: Fraction, b: Fraction, t: int, horizon: int) -> str:
    return fraction_str(a + (b - a) * Fraction(t, horizon - 1))


def policy_grid(pb: str, shares: tuple, horizon: int = HORIZON) -> list[list[dict]]:
    """Status quo first, then every constant and every linear ramp on the menu. At least 200 policies."""
    pb_f = Fraction(pb)
    sh_f = tuple(Fraction(s) for s in shares)
    out = [[_action(pb, shares) for _ in range(horizon)]]
    for target in _PB:
        for mix in _SHARES:
            out.append([_action(target, mix) for _ in range(horizon)])
    for target in _PB:
        out.append([_action(_ramp(pb_f, Fraction(target), t, horizon), shares) for t in range(horizon)])
    for mix in _SHARES:
        mix_f = tuple(Fraction(s) for s in mix)
        out.append([_action(pb, tuple(_ramp(sh_f[i], mix_f[i], t, horizon) for i in range(3)))
                    for t in range(horizon)])
    for target in _PB:
        for mix in _SHARES:
            mix_f = tuple(Fraction(s) for s in mix)
            out.append([
                _action(_ramp(pb_f, Fraction(target), t, horizon),
                        tuple(_ramp(sh_f[i], mix_f[i], t, horizon) for i in range(3)))
                for t in range(horizon)])
    return out


def _score(config: dict, seed: int, actions: list[dict]) -> Fraction:
    """Weighted reward, from the components step() returns and the config's own weights."""
    env = Env()
    env.reset(config, seed)
    comps = None
    for action in actions:
        _, comps, _ = env.step(action)
    w = config["weights"]
    return (
        -Fraction(w["violations"]) * comps["violations"]
        - Fraction(w["terminal_debt"]) * comps["terminal_debt"]
        + Fraction(w["cumulative_real_output"]) * comps["cumulative_real_output"]
        - Fraction(w["smoothness"]) * comps["smoothness"]
    )


def references(config: dict, seed: int, pb: str, shares: tuple) -> dict | None:
    """Status quo and the grid's best. None when the status quo itself is not a legal episode."""
    grid = policy_grid(pb, shares, int(config["horizon"]))
    best_actions, best_r = grid[0], None
    for actions in grid:
        try:
            reward = _score(config, seed, actions)
        except InputError:
            continue
        if best_r is None or reward > best_r:
            best_r, best_actions = reward, actions
    if best_r is None:
        return None
    try:
        sq = _score(config, seed, grid[0])
    except InputError:
        return None
    return {"status_quo": grid[0], "best": best_actions, "R_sq": sq, "R_best": best_r,
            "candidates": len(grid)}


def _flat(value: str, horizon: int = HORIZON) -> list[str]:
    return [value] * horizon


def config_doc(year: int, opening: dict, ceil: str, soc: str, cap: str, shock: str,
               horizon: int = HORIZON) -> dict:
    """One clara.core.simenv/0 document. Multipliers are the module defaults, not filled in by the parser."""
    debt, g, pi, rev = opening["debt"], opening["growth"], opening["inflation"], opening["revenue"]
    pb, shares, interest = opening["pb"], opening["shares"], opening["interest"]
    return {
        "schema_version": INPUT_SCHEMA_VERSION,
        "horizon": str(horizon),
        "initial": {
            "year": str(year), "debt": debt, "growth": g, "inflation": pi, "interest": interest,
            "primary_balance": pb, "revenue": rev,
            "shares": {"investment": shares[0], "social": shares[1], "other": shares[2]},
        },
        "baseline": {"growth": _flat(g, horizon), "inflation": _flat(pi, horizon),
                     "interest": _flat(interest, horizon), "revenue": _flat(rev, horizon),
                     "sfa": _flat("0", horizon)},
        "multipliers": {"investment": fraction_str(DEFAULT_INVESTMENT_MULTIPLIER),
                        "primary_balance": fraction_str(DEFAULT_PRIMARY_BALANCE_MULTIPLIER)},
        "interest_response": {"threshold": debt, "slope": "0"},
        "shocks": {name: shock for name in ("growth", "inflation", "interest", "primary_balance")},
        "constraints": {"debt_ceiling": ceil, "minimum_social_share": soc, "maximum_annual_consolidation": cap},
        "bounds": {"primary_balance": {"lo": "-0.1", "hi": "0.1"},
                   "shares": {name: {"lo": "0", "hi": "1"} for name in _NAMES}},
        "weights": {name: "1" for name in ("violations", "terminal_debt", "cumulative_real_output", "smoothness")},
    }


def _years_ok(b, year: int, horizon: int = HORIZON) -> bool:
    """Every projection year inside the snapshot belongs to the split."""
    y0, y1 = b.snap.years
    return all(t in b.dom.years for t in range(year, year + horizon + 1) if y0 <= t <= y1)


def possible(b) -> bool:
    years = b.dom.need_years or b.dom.years
    return any(_years_ok(b, y) for y in years)


def _in_domain(b, year: int) -> bool:
    y0, y1 = b.snap.years
    return y0 <= year <= y1 and year in b.dom.years


def _percent(b, series: str, country: str, year: int, band: tuple) -> Fraction | None:
    if series not in b.snap.series or not _in_domain(b, year):
        return None
    raw = b.snap.cell(cell_id(series, country, year))
    if raw is None:
        return None
    q = Fraction(raw)
    if not band[0] < q < band[1]:
        return None
    return q


def _growth(b, country: str, year: int) -> tuple[Fraction, int] | None:
    """(ratio, prior year) from nominal GDP per capita, or None when that change is not usable."""
    if not _in_domain(b, year - 1):
        return None
    prev = b.snap.cell(cell_id(GDP, country, year - 1)) if GDP in b.snap.series else None
    cur = b.snap.cell(cell_id(GDP, country, year)) if GDP in b.snap.series else None
    if prev is None or cur is None or Fraction(prev) <= 0:
        return None
    ratio = (Fraction(cur) - Fraction(prev)) / Fraction(prev)
    pct = ratio * 100
    if not GROWTH_BAND[0] < pct < GROWTH_BAND[1]:
        return None
    return ratio, year - 1


def _opening(b, country: str, year: int, draw: dict) -> dict | None:
    cells = []
    debt_pct = _percent(b, DEBT, country, year, DEBT_BAND)
    if debt_pct is None:
        debt_pct = Fraction(draw["debt_fb"])
        debt_from = None
    else:
        debt_from = cell_id(DEBT, country, year)
        cells.append(debt_from)
    growth = _growth(b, country, year)
    if growth is None:
        g_ratio, g_from = Fraction(draw["growth_fb"]) / 100, None
    else:
        g_ratio, g_from = growth
        cells += [cell_id(GDP, country, year - 1), cell_id(GDP, country, year)]
    infl_pct = _percent(b, CPI, country, year, CPI_BAND)
    if infl_pct is None:
        infl_pct, infl_from = Fraction(draw["infl_fb"]), None
    else:
        infl_from = cell_id(CPI, country, year)
        cells.append(infl_from)
    rev_pct = _percent(b, EXPENSE, country, year, EXPENSE_BAND)
    if rev_pct is None:
        rev_pct, rev_from = Fraction(draw["rev_fb"]), None
    else:
        rev_from = cell_id(EXPENSE, country, year)
        cells.append(rev_from)
    # The question and the call quote these. A nominal GDP change is a long p/q; the episode runs on the
    # same six-place decimal the sentence shows, so the prompt does not carry the unreduced ratio.
    debt_s, growth_s = display(debt_pct / 100), display(g_ratio)
    infl_s, rev_s = display(infl_pct / 100), display(rev_pct / 100)
    return {
        "debt": debt_s, "debt_pct": Fraction(debt_s) * 100, "debt_from": debt_from,
        "growth": growth_s, "growth_pct": Fraction(growth_s) * 100, "growth_from": g_from,
        "inflation": infl_s, "infl_pct": Fraction(infl_s) * 100, "infl_from": infl_from,
        "revenue": rev_s, "rev_pct": Fraction(rev_s) * 100, "rev_from": rev_from,
        "pb": draw["pb"], "interest": draw["interest"], "shares": draw["shares"], "cells": cells,
    }


def _src(b, lang, kind, opening, year):
    pct = fmt(opening[{"debt": "debt_pct", "growth": "growth_pct", "infl": "infl_pct", "rev": "rev_pct"}[kind]],
              2)
    if kind == "debt":
        table = DEBT_CELL if opening["debt_from"] else DEBT_GAP
        return table[lang].format(pct=pct)
    if kind == "growth":
        if opening["growth_from"]:
            return GROWTH_CELL[lang].format(y0=year - 1, y=year, pct=pct)
        return GROWTH_GAP[lang].format(y=year, pct=pct)
    if kind == "infl":
        table = INFL_CELL if opening["infl_from"] else INFL_GAP
        return table[lang].format(pct=pct)
    table = REV_CELL if opening["rev_from"] else REV_GAP
    return table[lang].format(pct=pct)


def _question(b, lang, country, year, opening, draw, ask, with_ceiling: bool, horizon: int) -> str:
    cn = b.name(country, lang)
    si, ss, so = opening["shares"]
    ceil = CEIL[lang].format(ceil=draw["ceil"]) if with_ceiling else ""
    lines = [
        INTRO[lang].format(c=cn, y=year, y1=year + 1, y_end=year + horizon, h=horizon, seed=draw["seed"]),
        OPENING[lang].format(
            y=year, debt=opening["debt"], g=opening["growth"], pi=opening["inflation"], rev=opening["revenue"],
            pb=opening["pb"], i=opening["interest"], si=si, ss=ss, so=so,
            debt_src=_src(b, lang, "debt", opening, year), g_src=_src(b, lang, "growth", opening, year),
            pi_src=_src(b, lang, "infl", opening, year), rev_src=_src(b, lang, "rev", opening, year)),
        RULES[lang].format(
            h=horizon, m_inv=fraction_str(DEFAULT_INVESTMENT_MULTIPLIER),
            m_pb=fraction_str(DEFAULT_PRIMARY_BALANCE_MULTIPLIER),
            thr=opening["debt"], shock=draw["shock"], ceil=ceil, soc=draw["soc"], cap=draw["cap"]),
        ask,
    ]
    return "\n".join(lines)


def _short(year: int, opening: dict, ceil: str, soc: str, cap: str, shock: str, horizon: int) -> dict:
    """The config the call sends. `expand_config` fills the flat baselines and the module defaults."""
    si, ss, so = opening["shares"]
    return {"year": str(year), "horizon": str(horizon), "debt": opening["debt"], "growth": opening["growth"],
            "inflation": opening["inflation"], "interest": opening["interest"],
            "primary_balance": opening["pb"], "revenue": opening["revenue"],
            "shares": {"investment": si, "social": ss, "other": so}, "shock": shock,
            "debt_ceiling": ceil, "minimum_social_share": soc, "maximum_annual_consolidation": cap}


def _ok(result: dict) -> bool:
    return result.get("status", "ok") == "ok"


def _play(traj, config: dict, seed: int, actions: list[dict], reuse: str | None = None) -> tuple[str, dict] | None:
    if reuse:
        reset = traj.call("fiscal_env_reset", {"episode": reuse})
    else:
        reset = traj.call("fiscal_env_reset", {"config": config, "seed": seed})
    if not _ok(reset) or "episode" not in reset:
        return None
    last = None
    for action in actions:
        last = traj.call("fiscal_env_step", {"episode": reset["episode"], "action": action})
        if not _ok(last):
            return None
    if not last or not last.get("done") or "cite" not in last:
        return None
    return reset["episode"], last


def _exact_weighted(traj, episode: str) -> Fraction:
    """The episode's own weighted reward. The tool result is a display string and must not be parsed back."""
    return traj.env_state["episodes"][episode]["env"].episode()["weighted"]


def _bits(result: dict) -> dict:
    c = result["reward_components"]
    return {"d": display(Fraction(c["terminal_debt"])), "v": display(Fraction(c["violations"])),
            "y": display(Fraction(c["cumulative_real_output"])), "r": display(Fraction(result["weighted"])),
            "core": short_core(result["cite"][0]["id"])}


def _draw(rng, subtype: str) -> dict:
    ceil_k, soc = _MENU[subtype]
    return {"pb": rng.choice(OPEN_PB), "shares": rng.choice(OPEN_SHARES), "interest": rng.choice(INTEREST),
            "shock": rng.choice(SHOCK), "cap": rng.choice(CAP), "ceil_k": rng.choice(ceil_k),
            "soc": rng.choice(soc), "debt_fb": rng.choice(DEBT_FB), "growth_fb": rng.choice(GROWTH_FB),
            "infl_fb": rng.choice(INFL_FB), "rev_fb": rng.choice(REV_FB),
            "seed": rng.randrange(1, 1_000_000)}


def make(b, subtype: str, rng, lang: str):
    # The horizon has to sit inside the split. On a short snapshot that is one or two opening years, so the
    # draw picks among those rather than rejecting five draws in six.
    horizon = EXPLAIN_HORIZON if subtype == "plan_explain" else HORIZON
    legal = [y for y in (b.dom.need_years or b.dom.years) if _years_ok(b, y, horizon)]
    if not legal:
        return None
    country, year = b.country(rng), rng.choice(legal)
    draw = _draw(rng, subtype)
    opening = _opening(b, country, year, draw)
    if opening is None:
        return None
    ceil = display(Fraction(opening["debt"]) * Fraction(draw["ceil_k"]))
    draw["ceil"] = ceil
    short = _short(year, opening, ceil, draw["soc"], draw["cap"], draw["shock"], horizon)
    try:
        doc = expand_config(short)
        ref = references(doc, draw["seed"], opening["pb"], opening["shares"])
    except InputError:
        return None
    if ref is None or ref["R_best"] - ref["R_sq"] < GAP_MIN:
        return None
    if ref["candidates"] < 200:
        return None
    k = b.variant(rng, subtype)
    ask = PHRASINGS[SUBTYPE_PHRASING[subtype]][lang][k]
    question = _question(b, lang, country, year, opening, draw, ask, with_ceiling=subtype != "plan_clarify",
                         horizon=horizon)
    years = list(range(year, year + horizon + 1))
    if opening["growth_from"]:
        years.append(year - 1)
    env = {"config": short, "seed": draw["seed"], "horizon": horizon, "status_quo": ref["status_quo"],
           "best": ref["best"], "R_sq": fraction_str(ref["R_sq"]), "R_best": fraction_str(ref["R_best"]),
           "candidates": ref["candidates"]}
    fact = {"country": country, "year": year, "years": years, "variant": k, "env": env}
    traj = b.traj(lang, question)
    if subtype == "plan_clarify":
        return b.item("planning", subtype, lang, fact, traj, CLARIFY_A[lang], cells=opening["cells"])
    sq_result = None
    if subtype == "plan_explain":
        played = _play(traj, short, draw["seed"], ref["status_quo"])
        if played is None or _exact_weighted(traj, played[0]) != ref["R_sq"]:
            return None
        sq_result = played[1]
        played = _play(traj, short, draw["seed"], ref["best"], reuse=played[0])
    else:
        played = _play(traj, short, draw["seed"], ref["best"])
    if played is None or _exact_weighted(traj, played[0]) != ref["R_best"]:
        return None
    last = played[1]
    if subtype == "plan_explain":
        answer = "\n".join([EXPLAIN_SQ[lang].format(**_bits(sq_result)),
                            EXPLAIN_BEST[lang].format(**_bits(last))])
    else:
        answer = OUTCOME[lang].format(**_bits(last))
    return b.item("planning", subtype, lang, fact, traj, answer, cells=opening["cells"])
