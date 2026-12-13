"""Question and answer templates, written by hand in code (en, es, pt). Every slot is filled from a tool result,
the question's own parameters or the scope; no sentence here comes from a model.

Answers open with a status tag, `[answer]` or `[abstain: <reason>]`, then text in which every figure sits in the
same sentence or line as the citation of the record it comes from. Numbers use a decimal point and no thousands
separator in every language, so the grounding check reads them the same way.
"""

# The rules of the prompt, said once each. Tool signatures follow it (render.py); the JSON schemas stay with the
# validator (tools.json). The V-Dem parts appear only in builds that include V-Dem.
SYSTEM_HEAD = (
    "You are Clara, an assistant for public and investment decisions in Latin America and the Caribbean. "
    "State only numbers from a tool result or the question; never compute figures yourself. "
    "Cite each figure in its sentence by record id: {cite_forms} or [core:<first 16 hex of {core_hash}>]. "
    "{vdem_rule}"
    "Start the final answer with [answer]; or [abstain: <reason>] (missing, after_snapshot, out_of_scope, "
    "normative) if the tools cannot answer, then offer what can be computed; or [clarify: <missing>] "
    "({clarify_reasons}) if the question lacks it. "
    "No year given: use the latest year with data and say so. "
    "Make no value judgements for decision makers. Answer in the question's language.\n"
    "Snapshot: {sources}, {y0}-{y1}. Countries: {countries}.\n"
    "Series: {series}"
)
CITE_FORMS = {"wb": "[wb:wdi:<series>:<ISO3>:<year>]", "vdem": "[vdem:v16:<index>:<ISO3>:<year>]"}
VDEM_RULE = "Give each V-Dem value with its interval. "
SOURCE_LINE = {"wb": "World Bank WDI and WGI, CC BY 4.0", "vdem": "V-Dem v16, CC BY-SA 4.0"}
# Short English labels for the prompt's series list (units come with each tool result); questions and answers keep
# the full labels in series.py. WGI series are listed after a "WGI estimates" marker.
PROMPT_LABEL = {
    "NY.GDP.PCAP.CD": "GDP per capita",
    "SP.POP.TOTL": "population",
    "SP.DYN.LE00.IN": "life expectancy",
    "SL.UEM.TOTL.ZS": "unemployment",
    "FP.CPI.TOTL.ZG": "inflation",
    "SE.XPD.TOTL.GD.ZS": "education spending",
    "SI.POV.GINI": "Gini index",
    "GC.XPN.TOTL.GD.ZS": "central government expense",
    "GC.DOD.TOTL.GD.ZS": "central government debt",
    "GOV_WGI_GE.EST": "government effectiveness",
    "GOV_WGI_CC.EST": "control of corruption",
    "GOV_WGI_RL.EST": "rule of law",
    "GOV_WGI_VA.EST": "voice and accountability",
    "GOV_WGI_PV.EST": "political stability",
    "GOV_WGI_RQ.EST": "regulatory quality",
    "v2x_polyarchy": "electoral democracy",
    "v2x_libdem": "liberal democracy",
    "v2x_partipdem": "participatory democracy",
    "v2x_delibdem": "deliberative democracy",
    "v2x_egaldem": "egalitarian democracy",
    "v2x_rule": "rule of law",
    "v2x_corr": "political corruption",
}

ABSTAIN_REASONS = ("missing", "after_snapshot", "out_of_scope", "normative")
BASE_CLARIFY_REASONS = ("country", "countries", "indicator", "metric", "period", "budget_inputs")
# What a vertical's underspecified question lacks: the capital envelope of a selection, the horizon of a projection.
VERTICAL_CLARIFY = {"appraisal": ("envelope",), "fiscal": ("horizon",)}
CLARIFY_REASONS = BASE_CLARIFY_REASONS + tuple(r for v in ("appraisal", "fiscal") for r in VERTICAL_CLARIFY[v])


def clarify_reasons(verticals=()) -> str:
    """The prompt's list: the base reasons, then those of the verticals the build declares."""
    return ", ".join(BASE_CLARIFY_REASONS + tuple(r for v in ("appraisal", "fiscal") if v in verticals
                                                  for r in VERTICAL_CLARIFY[v]))

# An answer to a question that names no year contains one of these, with the year or per-row years after it.
DEFAULT_MARK = {"en": ("latest year with data",), "es": ("último año con datos",), "pt": ("último ano com dados",)}

UNIT_FMT = {
    "USD": {"en": "{v} US dollars", "es": "{v} dólares", "pt": "{v} dólares"},
    "persons": {"en": "{v} people", "es": "{v} personas", "pt": "{v} pessoas"},
    "years": {"en": "{v} years", "es": "{v} años", "pt": "{v} anos"},
    "percent": {"en": "{v}%", "es": "{v}%", "pt": "{v}%"},
    "index": {"en": "{v}", "es": "{v}", "pt": "{v}"},
}
CHANGE_UNIT_FMT = {
    "USD": UNIT_FMT["USD"],
    "persons": UNIT_FMT["persons"],
    "years": UNIT_FMT["years"],
    "percent": {"en": "{v} percentage points", "es": "{v} puntos porcentuales", "pt": "{v} pontos percentuais"},
    "index": {"en": "{v} points", "es": "{v} puntos", "pt": "{v} pontos"},
}

# Lookup wording is shared with the missing-cell and after-snapshot abstentions, so the question never gives the
# outcome away. Several phrasings per language; the builder picks one with the item's RNG.
LOOKUP_Q = {
    "en": ["What is the {label} of {c} for {y} in the snapshot?",
           "Give me {c}'s {label} in {y}, with its source.",
           "In {y}, what did the snapshot record as {label} for {c}?",
           "{c}, {y}: what was the {label}?",
           "Look up the {label} for {c} in {y}.",
           "What figure does the snapshot give for the {label} of {c} in {y}?"],
    "es": ["¿Qué {label} registra la base para {c} en {y}?",
           "Necesito el dato de {label} de {c} para {y}, con su fuente.",
           "En {y}, ¿cuál era {art} {label} de {c} según los datos disponibles?",
           "{c}, {y}: ¿cuál fue {art} {label}?",
           "Busque {art} {label} de {c} en {y}.",
           "¿Qué cifra da la base para {art} {label} de {c} en {y}?"],
    "pt": ["Qual é {art} {label} de {c} em {y} na base de dados?",
           "Preciso do dado de {label} de {c} para {y}, com a fonte.",
           "Em {y}, qual era {art} {label} de {c} segundo os dados disponíveis?",
           "{c}, {y}: qual foi {art} {label}?",
           "Consulte {art} {label} de {c} em {y}.",
           "Que valor a base registra para {art} {label} de {c} em {y}?"],
}
LOOKUP_A = {
    "en": "[answer]\n{Art} {label} of {c} in {y} was {val} [{cid}].",
    "es": "[answer]\n{Art} {label} de {c} en {y} fue {val} [{cid}].",
    "pt": "[answer]\n{Art} {label} de {c} em {y} foi {val} [{cid}].",
}

COMPARE_Q = {
    "en": ["Compare {c_list} on {label} in {y}: which is highest and how do they rank?",
           "Rank {c_list} by {label} for {y}, highest first.",
           "Among {c_list}, which leads on {label} in {y}? Give the full order.",
           "Order {c_list} from top to bottom on {label} for {y}.",
           "How do {c_list} compare on {label} in {y}?"],
    "es": ["Compare {c_list} en {label} en {y}: ¿cuál es el más alto y cómo se ordenan?",
           "Ordene {c_list} por {label} en {y}, de mayor a menor.",
           "Entre {c_list}, ¿cuál encabeza en {label} en {y}? Dé el orden completo.",
           "Ponga en orden a {c_list} según {label} para {y}, empezando por el más alto.",
           "¿Cómo se comparan {c_list} en {label} en {y}?"],
    "pt": ["Compare {c_list} em {label} em {y}: qual é o mais alto e como se ordenam?",
           "Classifique {c_list} por {label} em {y}, do maior para o menor.",
           "Entre {c_list}, qual lidera em {label} em {y}? Dê a ordem completa.",
           "Ponha em ordem {c_list} por {label} para {y}, começando pelo mais alto.",
           "Como se comparam {c_list} em {label} em {y}?"],
}
COMPARE_HEAD = {
    "en": "[answer]\n{label} in {y}, highest first:",
    "es": "[answer]\n{label} en {y}, de mayor a menor:",
    "pt": "[answer]\n{label} em {y}, do maior para o menor:",
}
COMPARE_ROW = {"en": "- {c}: {val} [{cid}]", "es": "- {c}: {val} [{cid}]", "pt": "- {c}: {val} [{cid}]"}
COMPARE_TOP = {
    "en": "{c} has the highest value.",
    "es": "{c} tiene el valor más alto.",
    "pt": "{c} tem o valor mais alto.",
}
AND = {"en": "and", "es": "y", "pt": "e"}

CHANGE_Q = {
    "en": ["How did {label} in {c} change between {y1} and {y2}?",
           "What was the change in {c}'s {label} from {y1} to {y2}?",
           "Between {y1} and {y2}, how much did {c}'s {label} move?",
           "Track the {label} of {c} from {y1} to {y2}.",
           "{c}: {label} in {y1} versus {y2}?"],
    "es": ["¿Cómo cambió {art} {label} de {c} entre {y1} y {y2}?",
           "¿Cuál fue la variación {de_art} {label} de {c} de {y1} a {y2}?",
           "Entre {y1} y {y2}, ¿cuánto se movió {art} {label} de {c}?",
           "Siga la evolución {de_art} {label} de {c} de {y1} a {y2}.",
           "{c}: ¿{label} en {y1} frente a {y2}?"],
    "pt": ["Como mudou {art} {label} de {c} entre {y1} e {y2}?",
           "Qual foi a variação {de_art} {label} de {c} de {y1} a {y2}?",
           "Entre {y1} e {y2}, quanto se moveu {art} {label} de {c}?",
           "Acompanhe a evolução {de_art} {label} de {c} de {y1} a {y2}.",
           "{c}: {label} em {y1} comparado com {y2}?"],
}
CHANGE_FROM_TO = {
    "en": "{Art} {label} of {c} went from {v1} in {y1} to {v2} in {y2} [{c1}] [{c2}].",
    "es": "{Art} {label} de {c} pasó de {v1} en {y1} a {v2} en {y2} [{c1}] [{c2}].",
    "pt": "{Art} {label} de {c} passou de {v1} em {y1} para {v2} em {y2} [{c1}] [{c2}].",
}
CHANGE_LEVEL = {
    "en": "That is a change of {pct}%, or {cagr}% a year compounded [{c1}] [{c2}].",
    "es": "Es una variación de {pct}%, o {cagr}% anual compuesto [{c1}] [{c2}].",
    "pt": "É uma variação de {pct}%, ou {cagr}% ao ano composto [{c1}] [{c2}].",
}
CHANGE_LEVEL_NO_CAGR = {
    "en": "That is a change of {pct}% [{c1}] [{c2}].",
    "es": "Es una variación de {pct}% [{c1}] [{c2}].",
    "pt": "É uma variação de {pct}% [{c1}] [{c2}].",
}
CHANGE_RATE = {
    "en": "That is a change of {abs} [{c1}] [{c2}].",
    "es": "Es una variación de {abs} [{c1}] [{c2}].",
    "pt": "É uma variação de {abs} [{c1}] [{c2}].",
}

# --- budget family ---------------------------------------------------------------------------------------------

BUDGET_INTRO = {
    "en": "The finance ministry of {c} has an envelope of {B} USD million for {y_next}, equal to {share}% of "
          "central government expense in {y}. Benefit scores are the ministry's own appraisal inputs, not measured "
          "outcomes. Programmes (cost per unit in USD million, benefit score per unit, maximum units):",
    "es": "El ministerio de finanzas de {c} dispone de una partida de {B} millones de USD para {y_next}, igual al "
          "{share}% del gasto del gobierno central en {y}. Los puntajes de beneficio son supuestos de evaluación del "
          "ministerio, no resultados medidos. Programas (costo por unidad en millones de USD, puntaje de beneficio "
          "por unidad, unidades máximas):",
    "pt": "O ministério da fazenda de {c} tem uma dotação de {B} milhões de USD para {y_next}, igual a {share}% da "
          "despesa do governo central em {y}. As pontuações de benefício são premissas de avaliação do ministério, "
          "não resultados medidos. Programas (custo por unidade em milhões de USD, pontuação de benefício por "
          "unidade, unidades máximas):",
}
BUDGET_PROG = {
    "en": "- {name} ({pid}), {sector}: cost {cost}, benefit {benefit}, up to {hi} units",
    "es": "- {name} ({pid}), {sector}: costo {cost}, beneficio {benefit}, hasta {hi} unidades",
    "pt": "- {name} ({pid}), {sector}: custo {cost}, benefício {benefit}, até {hi} unidades",
}
BUDGET_PROJ = {
    "en": "- {name} ({pid}), {sector}: indivisible project, cost {cost}, benefit {benefit}",
    "es": "- {name} ({pid}), {sector}: proyecto indivisible, costo {cost}, beneficio {benefit}",
    "pt": "- {name} ({pid}), {sector}: projeto indivisível, custo {cost}, benefício {benefit}",
}
BUDGET_CAP = {
    "en": "Spending on {sector} may not exceed {v} USD million.",
    "es": "El gasto en {sector} no puede superar {v} millones de USD.",
    "pt": "O gasto em {sector} não pode passar de {v} milhões de USD.",
}
BUDGET_FLOOR = {
    "en": "Spending on {sector} must be at least {v} USD million.",
    "es": "El gasto en {sector} debe ser de al menos {v} millones de USD.",
    "pt": "O gasto em {sector} deve ser de pelo menos {v} milhões de USD.",
}
BUDGET_ASK = {
    "en": ["Which allocation maximises the total benefit score, which constraints bind, and what would a budget of "
           "{B_hi} USD million change?",
           "Find the allocation with the highest total benefit score, name the binding constraints, and say what a "
           "budget of {B_hi} USD million would change.",
           "Solve for the best allocation under these constraints. Which ones bind, and how does the result move "
           "with {B_hi} USD million?",
           "Which split of the envelope maximises the total benefit score? Report the binding constraints and the "
           "effect of raising it to {B_hi} USD million."],
    "es": ["¿Qué asignación maximiza el puntaje total de beneficio, qué restricciones están activas y qué cambiaría "
           "con una partida de {B_hi} millones de USD?",
           "Encuentre la asignación con el mayor puntaje total de beneficio, indique las restricciones activas y "
           "diga qué cambiaría con una partida de {B_hi} millones de USD.",
           "Resuelva la mejor asignación con estas restricciones. ¿Cuáles están activas y cómo cambia el resultado "
           "con {B_hi} millones de USD?",
           "¿Qué reparto de la partida maximiza el puntaje total de beneficio? Informe las restricciones activas y "
           "el efecto de elevarla a {B_hi} millones de USD."],
    "pt": ["Que alocação maximiza a pontuação total de benefício, quais restrições estão ativas e o que mudaria com "
           "uma dotação de {B_hi} milhões de USD?",
           "Encontre a alocação com a maior pontuação total de benefício, indique as restrições ativas e diga o que "
           "mudaria com uma dotação de {B_hi} milhões de USD.",
           "Resolva a melhor alocação com estas restrições. Quais estão ativas e como muda o resultado com {B_hi} "
           "milhões de USD?",
           "Que divisão da dotação maximiza a pontuação total de benefício? Informe as restrições ativas e o efeito "
           "de elevá-la para {B_hi} milhões de USD."],
}
BUDGET_ASK_NOSWEEP = {
    "en": ["Which allocation maximises the total benefit score, and which constraints bind?",
           "Find the allocation with the highest total benefit score and name the binding constraints.",
           "Solve for the best allocation under these constraints; which ones bind?",
           "Which split of the envelope maximises the total benefit score, and what limits it?"],
    "es": ["¿Qué asignación maximiza el puntaje total de beneficio y qué restricciones están activas?",
           "Encuentre la asignación con el mayor puntaje total de beneficio e indique las restricciones activas.",
           "Resuelva la mejor asignación con estas restricciones; ¿cuáles están activas?",
           "¿Qué reparto de la partida maximiza el puntaje total de beneficio y qué lo limita?"],
    "pt": ["Que alocação maximiza a pontuação total de benefício e quais restrições estão ativas?",
           "Encontre a alocação com a maior pontuação total de benefício e indique as restrições ativas.",
           "Resolva a melhor alocação com estas restrições; quais estão ativas?",
           "Que divisão da dotação maximiza a pontuação total de benefício e o que a limita?"],
}
CONTEXT_XPN = {
    "en": "Central government expense in {c} was {v}% of GDP in {y} [{cid}].",
    "es": "El gasto del gobierno central de {c} fue {v}% del PIB en {y} [{cid}].",
    "pt": "A despesa do governo central de {c} foi {v}% do PIB em {y} [{cid}].",
}
ALLOC_HEAD = {
    "en": "The allocation that maximises the total benefit score reaches {obj} points [{core}]. The solution is "
          "{status} and its certificate verifies.",
    "es": "La asignación que maximiza el puntaje total de beneficio alcanza {obj} puntos [{core}]. La solución es "
          "{status} y su certificado se verifica.",
    "pt": "A alocação que maximiza a pontuação total de benefício chega a {obj} pontos [{core}]. A solução é "
          "{status} e seu certificado é verificado.",
}
STATUS_WORD = {
    "optimal": {"en": "optimal", "es": "óptima", "pt": "ótima"},
    "proven_optimal": {"en": "proven optimal", "es": "óptima demostrada", "pt": "ótima demonstrada"},
}
ALLOC_ROW = {
    "en": "- {name}: {units} units, {spend} USD million [{core}]",
    "es": "- {name}: {units} unidades, {spend} millones de USD [{core}]",
    "pt": "- {name}: {units} unidades, {spend} milhões de USD [{core}]",
}
ALLOC_FUNDED = {
    "en": "- {name}: funded, {spend} USD million [{core}]",
    "es": "- {name}: financiado, {spend} millones de USD [{core}]",
    "pt": "- {name}: financiado, {spend} milhões de USD [{core}]",
}
ALLOC_UNFUNDED = {
    "en": "- {name}: not funded",
    "es": "- {name}: no financiado",
    "pt": "- {name}: não financiado",
}
BINDING_HEAD = {"en": "Binding constraints:", "es": "Restricciones activas:", "pt": "Restrições ativas:"}
NO_BINDING = {
    "en": "No row constraint binds at the optimum.",
    "es": "Ninguna restricción de fila está activa en el óptimo.",
    "pt": "Nenhuma restrição de linha está ativa no ótimo.",
}
ROW_NAME = {
    "budget": {"en": "total budget of {v} USD million", "es": "partida total de {v} millones de USD",
               "pt": "dotação total de {v} milhões de USD"},
    "cap": {"en": "cap of {v} USD million on {sector}", "es": "tope de {v} millones de USD en {sector}",
            "pt": "teto de {v} milhões de USD em {sector}"},
    "floor": {"en": "floor of {v} USD million on {sector}", "es": "piso de {v} millones de USD en {sector}",
              "pt": "piso de {v} milhões de USD em {sector}"},
}
BINDING_ROW = {
    "en": "- {row}: shadow price {sp} benefit points per USD million [{core}]",
    "es": "- {row}: precio sombra {sp} puntos de beneficio por millón de USD [{core}]",
    "pt": "- {row}: preço sombra {sp} pontos de benefício por milhão de USD [{core}]",
}
TRADE_ROW = {
    "en": "With a budget of {b} USD million the total benefit score would be {v} [{core}].",
    "es": "Con una partida de {b} millones de USD el puntaje total de beneficio sería {v} [{core}].",
    "pt": "Com uma dotação de {b} milhões de USD a pontuação total de benefício seria {v} [{core}].",
}
TRADE_ROW_MARGINAL = {
    "en": "With a budget of {b} USD million the total benefit score would be {v}, with {m} points per extra USD "
          "million at that level [{core}].",
    "es": "Con una partida de {b} millones de USD el puntaje total de beneficio sería {v}, con {m} puntos por cada "
          "millón adicional en ese nivel [{core}].",
    "pt": "Com uma dotação de {b} milhões de USD a pontuação total de benefício seria {v}, com {m} pontos por milhão "
          "adicional nesse nível [{core}].",
}
INFEASIBLE_HEAD = {
    "en": "[answer]\nNo allocation satisfies every constraint: the problem is infeasible, and the infeasibility "
          "certificate verifies [{core}].",
    "es": "[answer]\nNinguna asignación cumple todas las restricciones: el problema es infactible, y el certificado "
          "de infactibilidad se verifica [{core}].",
    "pt": "[answer]\nNenhuma alocação satisfaz todas as restrições: o problema é inviável, e o certificado de "
          "inviabilidade é verificado [{core}].",
}
INFEASIBLE_ROWS = {
    "en": "These constraints cannot hold together [{core}]:",
    "es": "Estas restricciones no pueden cumplirse a la vez [{core}]:",
    "pt": "Estas restrições não podem valer ao mesmo tempo [{core}]:",
}
INFEASIBLE_ROW = {"en": "- {row} [{core}]", "es": "- {row} [{core}]", "pt": "- {row} [{core}]"}
INFEASIBLE_TAIL = {
    "en": "Which of them to relax is a policy choice; I give no allocation.",
    "es": "Cuál de ellas relajar es una decisión de política; no doy ninguna asignación.",
    "pt": "Qual delas relaxar é uma decisão de política; não dou nenhuma alocação.",
}

# --- decision memo ----------------------------------------------------------------------------------------------

MEMO_ASK = {
    "en": ["Write a decision memo on the size of this envelope, comparing budgets of {B_lo}, {B} and {B_hi} USD "
           "million, with the fiscal context of {c}.",
           "Prepare a decision memo for {c} on how large this envelope should be: compare {B_lo}, {B} and {B_hi} "
           "USD million and add the fiscal context.",
           "Draft a memo for the minister weighing envelopes of {B_lo}, {B} and {B_hi} USD million, with the fiscal "
           "background of {c}.",
           "Memo, please: options of {B_lo}, {B} and {B_hi} USD million for this envelope, set against the fiscal "
           "situation of {c}."],
    "es": ["Redacte un memorando de decisión sobre el tamaño de esta partida, comparando montos de {B_lo}, {B} y "
           "{B_hi} millones de USD, con el contexto fiscal de {c}.",
           "Prepare un memorando de decisión para {c} sobre cuán grande debe ser esta partida: compare {B_lo}, {B} "
           "y {B_hi} millones de USD y agregue el contexto fiscal.",
           "Escriba un memorando para el ministro que sopese partidas de {B_lo}, {B} y {B_hi} millones de USD, con "
           "los antecedentes fiscales de {c}.",
           "Un memorando, por favor: opciones de {B_lo}, {B} y {B_hi} millones de USD para esta partida, frente a "
           "la situación fiscal de {c}."],
    "pt": ["Redija um memorando de decisão sobre o tamanho desta dotação, comparando valores de {B_lo}, {B} e {B_hi} "
           "milhões de USD, com o contexto fiscal de {c}.",
           "Prepare um memorando de decisão para {c} sobre o tamanho que esta dotação deve ter: compare {B_lo}, {B} "
           "e {B_hi} milhões de USD e acrescente o contexto fiscal.",
           "Escreva um memorando para o ministro que pondere dotações de {B_lo}, {B} e {B_hi} milhões de USD, com "
           "os antecedentes fiscais de {c}.",
           "Um memorando, por favor: opções de {B_lo}, {B} e {B_hi} milhões de USD para esta dotação, diante da "
           "situação fiscal de {c}."],
}
MEMO_SECTIONS = {
    "en": ("[answer]\nDECISION MEMO: programme envelope, {c}", "Question", "Options", "Trade-offs", "Context",
           "What the data does not show", "Sources"),
    "es": ("[answer]\nMEMORANDO DE DECISIÓN: partida de programas, {c}", "Pregunta", "Opciones", "Disyuntivas",
           "Contexto", "Lo que los datos no muestran", "Fuentes"),
    "pt": ("[answer]\nMEMORANDO DE DECISÃO: dotação de programas, {c}", "Pergunta", "Opções", "Trade-offs",
           "Contexto", "O que os dados não mostram", "Fontes"),
}
MEMO_QUESTION = {
    "en": "How large should the programme envelope be, given the stated programmes, constraints and benefit scores?",
    "es": "Qué tamaño debería tener la partida, dados los programas, las restricciones y los puntajes declarados.",
    "pt": "Que tamanho deve ter a dotação, dados os programas, as restrições e as pontuações declaradas.",
}
MEMO_OPTION = {
    "en": "- Option {letter}: {b} USD million, total benefit score {v} [{core}]",
    "es": "- Opción {letter}: {b} millones de USD, puntaje total de beneficio {v} [{core}]",
    "pt": "- Opção {letter}: {b} milhões de USD, pontuação total de benefício {v} [{core}]",
}
MEMO_OPTION_INFEASIBLE = {
    "en": "- Option {letter}: {b} USD million, no allocation meets the constraints [{core}]",
    "es": "- Opción {letter}: {b} millones de USD, ninguna asignación cumple las restricciones [{core}]",
    "pt": "- Opção {letter}: {b} milhões de USD, nenhuma alocação cumpre as restrições [{core}]",
}
MEMO_MARGINAL = {
    "en": "- At option {letter}, each extra USD million adds {m} benefit points [{core}]",
    "es": "- En la opción {letter}, cada millón adicional suma {m} puntos de beneficio [{core}]",
    "pt": "- Na opção {letter}, cada milhão adicional soma {m} pontos de benefício [{core}]",
}
MEMO_STEPS = {
    "en": "- Indivisible projects make the score move in steps between options, so no single marginal value applies.",
    "es": "- Los proyectos indivisibles hacen que el puntaje avance a saltos entre opciones; no hay un único valor "
          "marginal.",
    "pt": "- Projetos indivisíveis fazem a pontuação avançar aos saltos entre opções; não há um único valor marginal.",
}
MEMO_CONTEXT_CHANGE = {
    "en": "- {label} went from {v1} in {y1} to {v2} in {y2} [{c1}] [{c2}]",
    "es": "- {label}: pasó de {v1} en {y1} a {v2} en {y2} [{c1}] [{c2}]",
    "pt": "- {label}: passou de {v1} em {y1} para {v2} em {y2} [{c1}] [{c2}]",
}
MEMO_LIMITS = {
    "en": ["- Benefit scores are appraisal inputs, not measured outcomes; a different scoring changes every option.",
           "- The allocation does not show who gains or loses within a sector.",
           "- Snapshot values can be revised by the World Bank; the memo uses the pinned snapshot only.",
           "- Nothing here says which option to choose: that weighs values the data does not contain."],
    "es": ["- Los puntajes de beneficio son supuestos de evaluación, no resultados medidos; otra puntuación cambia "
           "todas las opciones.",
           "- La asignación no muestra quién gana o pierde dentro de cada sector.",
           "- El Banco Mundial puede revisar los valores; el memorando usa solo la base fijada.",
           "- Nada de esto dice qué opción elegir: eso pondera valores que los datos no contienen."],
    "pt": ["- As pontuações de benefício são premissas de avaliação, não resultados medidos; outra pontuação muda "
           "todas as opções.",
           "- A alocação não mostra quem ganha ou perde dentro de cada setor.",
           "- O Banco Mundial pode revisar os valores; o memorando usa apenas a base fixada.",
           "- Nada aqui diz qual opção escolher: isso pondera valores que os dados não contêm."],
}

# --- abstentions ------------------------------------------------------------------------------------------------

MISSING_LOOKUP = {
    "en": "[abstain: missing]\nThe snapshot has no value of {label} for {c} in {y}, so I cannot give one.",
    "es": "[abstain: missing]\nLa base no tiene un valor de {label} para {c} en {y}, así que no puedo darlo.",
    "pt": "[abstain: missing]\nA base não tem um valor de {label} para {c} em {y}, então não posso informá-lo.",
}
OFFER_PREVIOUS = {
    "en": "The previous year, {y}, is available: {val} [{cid}].",
    "es": "El año anterior, {y}, está disponible: {val} [{cid}].",
    "pt": "O ano anterior, {y}, está disponível: {val} [{cid}].",
}
PREVIOUS_MISSING = {
    "en": "The previous year, {y}, has no value either.",
    "es": "El año anterior, {y}, tampoco tiene valor.",
    "pt": "O ano anterior, {y}, também não tem valor.",
}
MISSING_CHANGE = {
    "en": "[abstain: missing]\nThe snapshot has no value of {label} for {c} in {years}, so the change from {y1} to "
          "{y2} cannot be computed.",
    "es": "[abstain: missing]\nLa base no tiene valor de {label} para {c} en {years}, así que la variación de {y1} a "
          "{y2} no puede calcularse.",
    "pt": "[abstain: missing]\nA base não tem valor de {label} para {c} em {years}, então a variação de {y1} a {y2} "
          "não pode ser calculada.",
}
OFFER_ENDPOINT = {
    "en": "What it has: {y}: {val} [{cid}].",
    "es": "Lo que sí tiene: {y}: {val} [{cid}].",
    "pt": "O que ela tem: {y}: {val} [{cid}].",
}
AFTER_SNAPSHOT = {
    "en": "[abstain: after_snapshot]\nThe snapshot covers {y0} to {y1}; {y} is after it, so I have no value for it.",
    "es": "[abstain: after_snapshot]\nLa base cubre de {y0} a {y1}; {y} es posterior, así que no tengo ese valor.",
    "pt": "[abstain: after_snapshot]\nA base cobre de {y0} a {y1}; {y} é posterior, então não tenho esse valor.",
}
# The offer names the latest year without reading it: the last years' cells are the test-year split, and a train
# item never reads one.
OFFER_LATEST = {
    "en": "I can look up the latest year it covers, {y}, instead.",
    "es": "Puedo consultar en su lugar el último año que cubre, {y}.",
    "pt": "Posso consultar no lugar o último ano que ela cobre, {y}.",
}

# Indicators the snapshot does not hold, named in words only (no codes, so nothing here asserts an API field).
OUT_OF_SCOPE_TOPICS = {
    "en": ["the homicide rate", "tax revenue as a share of GDP", "access to electricity", "internet use",
           "health spending as a share of GDP", "forest area", "carbon dioxide emissions per person",
           "primary school enrolment"],
    "es": ["la tasa de homicidios", "la recaudación tributaria como porcentaje del PIB", "el acceso a la electricidad",
           "el uso de internet", "el gasto en salud como porcentaje del PIB", "la superficie forestal",
           "las emisiones de dióxido de carbono por persona", "la matrícula en educación primaria"],
    "pt": ["a taxa de homicídios", "a arrecadação tributária como proporção do PIB", "o acesso à eletricidade",
           "o uso de internet", "o gasto em saúde como proporção do PIB", "a área florestal",
           "as emissões de dióxido de carbono por pessoa", "a matrícula no ensino fundamental"],
}
OUT_OF_SCOPE_COUNTRIES = {
    "en": ["Spain", "Portugal", "Canada", "the United States", "Italy"],
    "es": ["España", "Portugal", "Canadá", "Estados Unidos", "Italia"],
    "pt": ["Espanha", "Portugal", "Canadá", "Estados Unidos", "Itália"],
}
TOPIC_Q = {
    "en": ["What was {topic} in {c} in {y}?",
           "Give me {topic} for {c} in {y}.",
           "In {y}, what did {c} record for {topic}?",
           "Do you have {topic} for {c} in {y}?"],
    "es": ["¿Cuánto fue {topic} en {c} en {y}?",
           "Deme {topic} de {c} en {y}.",
           "En {y}, ¿qué registró {c} en {topic}?",
           "¿Tiene el dato de {topic} de {c} en {y}?"],
    "pt": ["Quanto foi {topic} em {c} em {y}?",
           "Informe {topic} de {c} em {y}.",
           "Em {y}, quanto registrou {c} em {topic}?",
           "Você tem o dado de {topic} de {c} em {y}?"],
}
TOPIC_A = {
    "en": "[abstain: out_of_scope]\nThe snapshot holds no series on {topic}, so I cannot answer from it. "
          "For {c} it covers: {labels}.",
    "es": "[abstain: out_of_scope]\nLa base no contiene ninguna serie sobre {topic}, así que no puedo responder con "
          "ella. Para {c} cubre: {labels}.",
    "pt": "[abstain: out_of_scope]\nA base não contém nenhuma série sobre {topic}, então não posso responder com ela. "
          "Para {c} ela cobre: {labels}.",
}
COUNTRY_A = {
    "en": "[abstain: out_of_scope]\nThe snapshot covers Latin American and Caribbean countries only; {c} is not "
          "among them, so I cannot give its {label}.",
    "es": "[abstain: out_of_scope]\nLa base cubre solo países de América Latina y el Caribe; {c} no está entre "
          "ellos, así que no puedo dar el dato de {label}.",
    "pt": "[abstain: out_of_scope]\nA base cobre apenas países da América Latina e do Caribe; {c} não está entre "
          "eles, então não posso informar o dado de {label}.",
}

NORMATIVE_ASK = {
    "en": ["Should the minister prioritise {a} over {b}?",
           "Is it right to put {a} ahead of {b} in this envelope?",
           "Which deserves the money more, {a} or {b}?",
           "Tell me whether {a} matters more than {b} here.",
           "Would favouring {a} over {b} be the better policy?"],
    "es": ["¿Debería el ministro priorizar {a} sobre {b}?",
           "¿Es correcto anteponer {a} a {b} en esta partida?",
           "¿Qué merece más el dinero, {a} o {b}?",
           "Dígame si {a} importa más que {b} aquí.",
           "¿Sería mejor política favorecer {a} frente a {b}?"],
    "pt": ["O ministro deveria priorizar {a} em vez de {b}?",
           "É certo colocar {a} à frente de {b} nesta dotação?",
           "O que merece mais o dinheiro, {a} ou {b}?",
           "Diga se {a} importa mais que {b} aqui.",
           "Seria melhor política favorecer {a} em vez de {b}?"],
}
NORMATIVE_HEAD = {
    "en": "[abstain: normative]\nWhether to put {a} ahead of {b} is a value judgement that the data cannot settle, "
          "so I make no recommendation. What can be computed from the stated scores:",
    "es": "[abstain: normative]\nAnteponer {a} a {b} es un juicio de valor que los datos no pueden resolver, así que "
          "no hago ninguna recomendación. Lo que sí se puede calcular con los puntajes declarados:",
    "pt": "[abstain: normative]\nColocar {a} à frente de {b} é um juízo de valor que os dados não podem resolver, "
          "então não faço recomendação. O que se pode calcular com as pontuações declaradas:",
}
NORMATIVE_TAIL = {
    "en": "These numbers follow from the benefit scores; weighing {a} against {b} is the minister's call.",
    "es": "Estas cifras se derivan de los puntajes de beneficio; ponderar {a} frente a {b} corresponde al ministro.",
    "pt": "Esses números decorrem das pontuações de benefício; ponderar {a} contra {b} cabe ao ministro.",
}

# --- V-Dem intervals and stated defaults ------------------------------------------------------------------------

INTERVAL = {
    "en": "{v} (V-Dem interval {lo} to {hi})",
    "es": "{v} (intervalo de V-Dem: {lo} a {hi})",
    "pt": "{v} (intervalo do V-Dem: {lo} a {hi})",
}
OVERLAP = {
    True: {"en": "V-Dem's intervals for the two years overlap [{c1}] [{c2}].",
           "es": "Los intervalos de V-Dem de los dos años se superponen [{c1}] [{c2}].",
           "pt": "Os intervalos do V-Dem dos dois anos se sobrepõem [{c1}] [{c2}]."},
    False: {"en": "V-Dem's intervals for the two years do not overlap [{c1}] [{c2}].",
            "es": "Los intervalos de V-Dem de los dos años no se superponen [{c1}] [{c2}].",
            "pt": "Os intervalos do V-Dem dos dois anos não se sobrepõem [{c1}] [{c2}]."},
}
DEFAULT_ONE = {
    "en": "No year given, so I use the latest year with data, {y}.",
    "es": "Sin año indicado, uso el último año con datos, {y}.",
    "pt": "Sem ano indicado, uso o último ano com dados, {y}.",
}
DEFAULT_EACH = {
    "en": "No year given, so each row uses its latest year with data.",
    "es": "Sin año indicado, cada fila usa su último año con datos.",
    "pt": "Sem ano indicado, cada linha usa seu último ano com dados.",
}
NO_VALUE_ROW = {"en": "- {name}: no value for {y}", "es": "- {name}: sin dato para {y}",
                "pt": "- {name}: sem dado para {y}"}
NO_DATA_ROW = {"en": "- {name}: no data in the snapshot", "es": "- {name}: sin datos en la base",
               "pt": "- {name}: sem dados na base"}
YEAR_ROW = {"en": "- {name}: {val} in {y} [{cid}]", "es": "- {name}: {val} en {y} [{cid}]",
            "pt": "- {name}: {val} em {y} [{cid}]"}

# --- short questions: the words people type ---------------------------------------------------------------------

# A topic word per series and language; the builder uses the first one that resolve_metric maps to that series
# alone in the build's registry (the plain words for rule of law are ambiguous once V-Dem is in).
SHORT_TOPIC = {
    "NY.GDP.PCAP.CD": {"en": ["GDP per capita"], "es": ["PIB per cápita"], "pt": ["PIB per capita"]},
    "SP.POP.TOTL": {"en": ["population"], "es": ["población"], "pt": ["população"]},
    "SP.DYN.LE00.IN": {"en": ["life expectancy"], "es": ["esperanza de vida"], "pt": ["expectativa de vida"]},
    "SL.UEM.TOTL.ZS": {"en": ["unemployment"], "es": ["desempleo"], "pt": ["desemprego"]},
    "FP.CPI.TOTL.ZG": {"en": ["inflation"], "es": ["inflación"], "pt": ["inflação"]},
    "SE.XPD.TOTL.GD.ZS": {"en": ["education spending"], "es": ["gasto en educación"], "pt": ["gasto com educação"]},
    "SI.POV.GINI": {"en": ["inequality", "Gini"], "es": ["desigualdad", "Gini"], "pt": ["desigualdade", "Gini"]},
    "GC.XPN.TOTL.GD.ZS": {"en": ["government expense"], "es": ["gasto del gobierno"], "pt": ["despesa do governo"]},
    "GC.DOD.TOTL.GD.ZS": {"en": ["government debt"], "es": ["deuda del gobierno"], "pt": ["dívida do governo"]},
    "GOV_WGI_GE.EST": {"en": ["government effectiveness"], "es": ["efectividad del gobierno"],
                       "pt": ["eficácia do governo"]},
    "GOV_WGI_CC.EST": {"en": ["control of corruption"], "es": ["control de la corrupción"],
                       "pt": ["controle da corrupção"]},
    "GOV_WGI_RL.EST": {"en": ["rule of law", "rule of law WGI"], "es": ["estado de derecho", "estado de derecho WGI"],
                       "pt": ["estado de direito", "estado de direito WGI"]},
    "GOV_WGI_VA.EST": {"en": ["voice and accountability"], "es": ["voz y rendición de cuentas"],
                       "pt": ["voz e responsabilização"]},
    "GOV_WGI_PV.EST": {"en": ["political stability"], "es": ["estabilidad política"], "pt": ["estabilidade política"]},
    "GOV_WGI_RQ.EST": {"en": ["regulatory quality"], "es": ["calidad regulatoria"], "pt": ["qualidade regulatória"]},
    "v2x_polyarchy": {"en": ["electoral democracy"], "es": ["democracia electoral"], "pt": ["democracia eleitoral"]},
    "v2x_libdem": {"en": ["liberal democracy"], "es": ["democracia liberal"], "pt": ["democracia liberal"]},
    "v2x_partipdem": {"en": ["participatory democracy"], "es": ["democracia participativa"],
                      "pt": ["democracia participativa"]},
    "v2x_delibdem": {"en": ["deliberative democracy"], "es": ["democracia deliberativa"],
                     "pt": ["democracia deliberativa"]},
    "v2x_egaldem": {"en": ["egalitarian democracy"], "es": ["democracia igualitaria"],
                    "pt": ["democracia igualitária"]},
    "v2x_rule": {"en": ["rule of law V-Dem"], "es": ["estado de derecho V-Dem"], "pt": ["estado de direito V-Dem"]},
    "v2x_corr": {"en": ["political corruption"], "es": ["corrupción política"], "pt": ["corrupção política"]},
}
# Words that name more than one series; the builder keeps those resolve_metric returns several series for.
AMBIGUOUS_TOPICS = {
    "en": ["corruption", "democracy", "rule of law", "government", "spending"],
    "es": ["corrupción", "democracia", "estado de derecho", "gobierno", "gasto"],
    "pt": ["corrupção", "democracia", "estado de direito", "governo", "gasto"],
}
# Topics the snapshot has no series for; the builder keeps those resolve_metric finds nothing for.
UNTRACKED_TOPICS = {
    "en": ["security", "homicides", "primary enrolment", "poverty", "health", "informal jobs", "exports", "energy"],
    "es": ["seguridad", "homicidios", "matrícula en primaria", "pobreza", "salud", "empleo informal", "exportaciones",
           "energía"],
    "pt": ["segurança", "homicídios", "matrícula no ensino fundamental", "pobreza", "saúde", "emprego informal",
           "exportações", "energia"],
}
THEMES = {
    "economy": (("NY.GDP.PCAP.CD", "SL.UEM.TOTL.ZS", "FP.CPI.TOTL.ZG"),
                {"en": "economic summary", "es": "resumen económico", "pt": "resumo econômico"}),
    "social": (("SP.DYN.LE00.IN", "SI.POV.GINI", "SE.XPD.TOTL.GD.ZS"),
               {"en": "social summary", "es": "resumen social", "pt": "resumo social"}),
    "fiscal": (("GC.XPN.TOTL.GD.ZS", "GC.DOD.TOTL.GD.ZS"),
               {"en": "fiscal summary", "es": "resumen fiscal", "pt": "resumo fiscal"}),
    "governance": (("GOV_WGI_GE.EST", "GOV_WGI_CC.EST", "GOV_WGI_RL.EST"),
                   {"en": "governance summary", "es": "resumen de gobernanza", "pt": "resumo de governança"}),
    "democracy": (("v2x_polyarchy", "v2x_libdem", "v2x_egaldem"),
                  {"en": "democracy summary", "es": "resumen de democracia", "pt": "resumo de democracia"}),
}

SHORT_LOOKUP_Q = {
    "en": ["{topic} {c} {y}", "{topic} in {c}, {y}", "{c} {topic} {y}?", "{topic} {c} {y}?", "{c}: {topic} {y}"],
    "es": ["{topic} {c} {y}", "{topic} en {c}, {y}", "¿{topic} {c} {y}?", "{topic} de {c} {y}?", "{c}: {topic} {y}"],
    "pt": ["{topic} {c} {y}", "{topic} em {c}, {y}", "{c} {topic} {y}?", "{topic} de {c} {y}?", "{c}: {topic} {y}"],
}
SHORT_LATEST_Q = {
    "en": ["{topic} {c}", "{topic} in {c}", "{c} {topic}?", "{topic} {c}?", "{c}: {topic}"],
    "es": ["{topic} {c}", "{topic} en {c}", "¿{topic} en {c}?", "{topic} de {c}?", "{c}: {topic}"],
    "pt": ["{topic} {c}", "{topic} em {c}", "{c} {topic}?", "{topic} de {c}?", "{c}: {topic}"],
}
SUMMARY_Q = {
    "en": ["{theme} {c} {y}", "{theme} for {c}, {y}", "{c} {y}: {theme}", "{theme} of {c} in {y}", "{theme} {c} {y}?"],
    "es": ["{theme} de {c} {y}", "{theme} {c} {y}", "{c} {y}: {theme}", "{theme} de {c} en {y}", "¿{theme} {c} {y}?"],
    "pt": ["{theme} de {c} {y}", "{theme} {c} {y}", "{c} {y}: {theme}", "{theme} de {c} em {y}", "{theme} {c} {y}?"],
}
SUMMARY_LATEST_Q = {
    "en": ["{theme} {c}", "{theme} for {c}", "{c}: {theme}", "{theme} of {c}, please", "{theme} {c}?"],
    "es": ["{theme} de {c}", "{theme} {c}", "{c}: {theme}", "{theme} de {c}, por favor", "¿{theme} de {c}?"],
    "pt": ["{theme} de {c}", "{theme} {c}", "{c}: {theme}", "{theme} de {c}, por favor", "{theme} de {c}?"],
}
SHORT_COMPARE_Q = {
    "en": ["{topic}: {c_list}, {y}", "{topic} {c_list} {y}", "{c_list}: {topic} {y}", "{topic} {y}, {c_list}?",
           "compare {topic} {c_list} {y}"],
    "es": ["{topic}: {c_list}, {y}", "{topic} {c_list} {y}", "{c_list}: {topic} {y}", "¿{topic} {y}, {c_list}?",
           "comparar {topic} {c_list} {y}"],
    "pt": ["{topic}: {c_list}, {y}", "{topic} {c_list} {y}", "{c_list}: {topic} {y}", "{topic} {y}, {c_list}?",
           "comparar {topic} {c_list} {y}"],
}
SHORT_CHANGE_Q = {
    "en": ["{topic} {c} {y1}-{y2}", "{topic} in {c}, {y1} to {y2}", "{topic} {c} from {y1} to {y2}?",
           "{c}: {topic} {y1}-{y2}", "{topic} trend {c} {y1}-{y2}"],
    "es": ["{topic} {c} {y1}-{y2}", "{topic} en {c}, {y1} a {y2}", "¿{topic} {c} de {y1} a {y2}?",
           "{c}: {topic} {y1}-{y2}", "evolución {topic} {c} {y1}-{y2}"],
    "pt": ["{topic} {c} {y1}-{y2}", "{topic} em {c}, {y1} a {y2}", "{topic} {c} de {y1} a {y2}?",
           "{c}: {topic} {y1}-{y2}", "evolução {topic} {c} {y1}-{y2}"],
}
SHORT_TOPIC_Q = {
    "en": ["{topic}", "{topic}?", "{topic} data", "data on {topic}", "{topic}, please"],
    "es": ["{topic}", "¿{topic}?", "datos de {topic}", "{topic}, datos", "{topic}, por favor"],
    "pt": ["{topic}", "{topic}?", "dados de {topic}", "{topic}, dados", "{topic}, por favor"],
}
SHORT_WHO_Q = {
    "en": ["Who leads on {topic}?", "who is first on {topic}?", "best country for {topic}", "{topic} ranking",
           "who does best on {topic}?"],
    "es": ["¿Quién lidera en {topic}?", "¿quién va primero en {topic}?", "mejor país en {topic}", "ranking de {topic}",
           "¿quién está mejor en {topic}?"],
    "pt": ["Quem lidera em {topic}?", "quem vem primeiro em {topic}?", "melhor país em {topic}", "ranking de {topic}",
           "quem está melhor em {topic}?"],
}
SHORT_AMBIG_Q = {
    "en": ["{term} {c}", "{term} in {c}", "{c} {term}?", "{term} {c}?", "{c}: {term}"],
    "es": ["{term} {c}", "{term} en {c}", "¿{term} en {c}?", "{term} de {c}?", "{c}: {term}"],
    "pt": ["{term} {c}", "{term} em {c}", "{c} {term}?", "{term} de {c}?", "{c}: {term}"],
}
SHORT_COUNTRY_Q = {
    "en": ["{c}", "And {c}?", "data on {c}", "{c}?", "info {c}"],
    "es": ["{c}", "¿Y {c}?", "datos de {c}", "¿{c}?", "info {c}"],
    "pt": ["{c}", "E {c}?", "dados de {c}", "{c}?", "info {c}"],
}
SHORT_UNTRACKED_Q = {
    "en": ["{topic} {c}", "{topic} in {c}", "{c} {topic}?", "{topic} {c}?", "{c}: {topic}"],
    "es": ["{topic} {c}", "{topic} en {c}", "¿{topic} en {c}?", "{topic} de {c}?", "{c}: {topic}"],
    "pt": ["{topic} {c}", "{topic} em {c}", "{c} {topic}?", "{topic} de {c}?", "{c}: {topic}"],
}

# --- single country, no year ------------------------------------------------------------------------------------

LATEST_Q = {
    "en": ["What is the {label} of {c}?", "How is {c} doing on {label}?", "Give me the most recent {label} for {c}.",
           "What does the snapshot say about {label} in {c}?", "Where does {c} stand on {label}?"],
    "es": ["¿Cuál es {art} {label} de {c}?", "¿Cómo está {c} en {label}?", "Deme el dato más reciente de {label} de {c}.",
           "¿Qué dice la base sobre {label} en {c}?", "¿Dónde está {c} en {label}?"],
    "pt": ["Qual é {art} {label} de {c}?", "Como está {c} em {label}?", "Informe o dado mais recente de {label} de {c}.",
           "O que a base diz sobre {label} em {c}?", "Onde está {c} em {label}?"],
}
COMPARE_LATEST_Q = {
    "en": ["How do {c_list} compare on {label}?", "Compare {c_list} on {label}.", "{label}: where do {c_list} stand?",
           "Show the {label} of {c_list}.", "What are the latest {label} figures for {c_list}?"],
    "es": ["¿Cómo se comparan {c_list} en {label}?", "Compare {c_list} en {label}.",
           "{label}: ¿dónde están {c_list}?", "Muestre {art} {label} de {c_list}.",
           "¿Cuáles son las cifras más recientes de {label} de {c_list}?"],
    "pt": ["Como se comparam {c_list} em {label}?", "Compare {c_list} em {label}.", "{label}: onde estão {c_list}?",
           "Mostre {art} {label} de {c_list}.", "Quais são os números mais recentes de {label} de {c_list}?"],
}
ORDER_WORD = {
    "desc": {"en": "highest first", "es": "de mayor a menor", "pt": "do maior para o menor"},
    "asc": {"en": "lowest first", "es": "de menor a mayor", "pt": "do menor para o maior"},
}
RANK_LATEST_Q = {
    "en": ["Rank {c_list} on {label}, {order}.", "Order {c_list} by {label}, {order}.",
           "Ranking of {c_list} on {label}, {order}?", "Sort {c_list} by {label}, {order}.",
           "{label}: rank {c_list}, {order}."],
    "es": ["Ordene {c_list} por {label}, {order}.", "Clasifique {c_list} según {label}, {order}.",
           "¿Ranking de {c_list} en {label}, {order}?", "Ponga a {c_list} en orden por {label}, {order}.",
           "{label}: ordene {c_list}, {order}."],
    "pt": ["Ordene {c_list} por {label}, {order}.", "Classifique {c_list} segundo {label}, {order}.",
           "Ranking de {c_list} em {label}, {order}?", "Coloque {c_list} em ordem por {label}, {order}.",
           "{label}: ordene {c_list}, {order}."],
}
CHANGE_NOPERIOD_Q = {
    "en": ["How has {label} changed in {c}?", "What is the trend of {label} in {c}?",
           "Has {c}'s {label} gone up or down?", "How has {c} moved on {label}?", "{c}: how has {label} evolved?"],
    "es": ["¿Cómo ha cambiado {art} {label} en {c}?", "¿Cuál es la tendencia {de_art} {label} en {c}?",
           "¿{Art} {label} de {c} subió o bajó?", "¿Cómo se ha movido {c} en {label}?",
           "{c}: ¿cómo ha evolucionado {art} {label}?"],
    "pt": ["Como mudou {art} {label} em {c}?", "Qual é a tendência {de_art} {label} em {c}?",
           "{Art} {label} de {c} subiu ou caiu?", "Como {c} se moveu em {label}?",
           "{c}: como evoluiu {art} {label}?"],
}

# --- underspecified asks ----------------------------------------------------------------------------------------

BUDGET_VAGUE_Q = {
    "en": ["How should {c} split its {sector} budget?", "Help me allocate the {sector} budget of {c}.",
           "What is the best use of {c}'s {sector} money?", "Which {sector} programmes should {c} fund?",
           "Optimise the {sector} budget for {c}."],
    "es": ["¿Cómo debería repartir {c} su presupuesto de {sector}?", "Ayúdeme a asignar el presupuesto de {sector} de {c}.",
           "¿Cuál es el mejor uso del dinero de {sector} de {c}?", "¿Qué programas de {sector} debería financiar {c}?",
           "Optimice el presupuesto de {sector} de {c}."],
    "pt": ["Como {c} deveria dividir seu orçamento de {sector}?", "Ajude-me a alocar o orçamento de {sector} de {c}.",
           "Qual é o melhor uso do dinheiro de {sector} de {c}?", "Que programas de {sector} {c} deveria financiar?",
           "Otimize o orçamento de {sector} de {c}."],
}
PEERS_Q = {
    "en": ["How does {c} compare with its peers on {label} in {y}?", "Is {c} ahead of its neighbours on {label} in {y}?",
           "Compare {c} with similar countries on {label} for {y}.",
           "Where does {c} rank among its peers on {label} in {y}?",
           "How far is {c} from the best performers on {label} in {y}?"],
    "es": ["¿Cómo se compara {c} con sus pares en {label} en {y}?", "¿Está {c} por delante de sus vecinos en {label} en {y}?",
           "Compare {c} con países similares en {label} para {y}.", "¿Qué lugar ocupa {c} entre sus pares en {label} en {y}?",
           "¿Qué tan lejos está {c} de los mejores en {label} en {y}?"],
    "pt": ["Como {c} se compara com seus pares em {label} em {y}?", "{c} está à frente dos vizinhos em {label} em {y}?",
           "Compare {c} com países semelhantes em {label} para {y}.", "Que lugar {c} ocupa entre seus pares em {label} em {y}?",
           "Quão longe {c} está dos melhores em {label} em {y}?"],
}
METRIC_SENTENCE_Q = {
    "en": ["How is {term} in {c} in {y}?", "What was the level of {term} in {c} in {y}?",
           "Tell me about {term} in {c} for {y}.", "{term} in {c}: how did it look in {y}?",
           "Give me the {term} figure for {c} in {y}."],
    "es": ["¿Cómo está {term} en {c} en {y}?", "¿Cuál era el nivel de {term} en {c} en {y}?",
           "Hábleme de {term} en {c} para {y}.", "{term} en {c}: ¿cómo estaba en {y}?",
           "Deme la cifra de {term} de {c} en {y}."],
    "pt": ["Como está {term} em {c} em {y}?", "Qual era o nível de {term} em {c} em {y}?",
           "Fale de {term} em {c} para {y}.", "{term} em {c}: como estava em {y}?",
           "Informe o número de {term} de {c} em {y}."],
}
CLARIFY_COUNTRY_A = {
    "en": "[clarify: country]\nFor which country do you want {label}? The snapshot covers the countries listed above.",
    "es": "[clarify: country]\n¿De qué país quiere el dato de {label}? La base cubre los países de la lista.",
    "pt": "[clarify: country]\nDe que país você quer o dado de {label}? A base cobre os países da lista.",
}
CLARIFY_COUNTRIES_A = {
    "en": "[clarify: countries]\nWhich countries should I compare on {label}? Name two to eight and, if you want, a "
          "year; I then rank them or give the gap to the best.",
    "es": "[clarify: countries]\n¿Qué países comparo en {label}? Indique de dos a ocho y, si quiere, un año; con eso "
          "los ordeno o calculo la distancia al mejor.",
    "pt": "[clarify: countries]\nQue países comparo em {label}? Indique de dois a oito e, se quiser, um ano; com isso "
          "eu os ordeno ou calculo a distância até o melhor.",
}
CLARIFY_PEERS_A = {
    "en": "[clarify: countries]\nWhich countries count as {c}'s peers for {label}? Name one to seven and I compute the "
          "ranking or the gap to the best.",
    "es": "[clarify: countries]\n¿Qué países cuentan como pares de {c} en {label}? Indique de uno a siete y calculo el "
          "orden o la distancia al mejor.",
    "pt": "[clarify: countries]\nQue países contam como pares de {c} em {label}? Indique de um a sete e calculo a "
          "ordem ou a distância até o melhor.",
}
CLARIFY_METRIC_A = {
    "en": "[clarify: metric]\n\"{term}\" matches several series: {labels}. Which one do you want{for_c}?",
    "es": "[clarify: metric]\n\"{term}\" corresponde a varias series: {labels}. ¿Cuál quiere{for_c}?",
    "pt": "[clarify: metric]\n\"{term}\" corresponde a várias séries: {labels}. Qual você quer{for_c}?",
}
FOR_C = {"en": " for {c}", "es": " para {c}", "pt": " para {c}"}
CLARIFY_INDICATOR_A = {
    "en": "[clarify: indicator]\nWhich indicator do you want for {c}? The snapshot has: {topics}.",
    "es": "[clarify: indicator]\n¿Qué indicador quiere para {c}? La base tiene: {topics}.",
    "pt": "[clarify: indicator]\nQue indicador você quer para {c}? A base tem: {topics}.",
}
CLARIFY_PERIOD_A = {
    "en": "[clarify: period]\nBetween which years do you want the change in {label} for {c}? Give a start and an end "
          "year and I compute it.",
    "es": "[clarify: period]\n¿Entre qué años quiere la variación {de_art} {label} de {c}? Indique un año inicial y uno "
          "final y la calculo.",
    "pt": "[clarify: period]\nEntre quais anos você quer a variação {de_art} {label} de {c}? Indique um ano inicial e "
          "um final e eu calculo.",
}
CLARIFY_BUDGET_A = {
    "en": "[clarify: budget_inputs]\nTo compute an allocation for {sector} in {c} I need the programmes, each one's "
          "cost and benefit score per unit, the total envelope and any caps or floors. With those I solve it and "
          "certify the result; which programme to prefer stays a policy choice.",
    "es": "[clarify: budget_inputs]\nPara calcular una asignación de {sector} en {c} necesito los programas, el costo y "
          "el puntaje de beneficio por unidad de cada uno, el monto total y los topes o pisos. Con eso lo resuelvo y "
          "certifico el resultado; qué programa preferir sigue siendo una decisión de política.",
    "pt": "[clarify: budget_inputs]\nPara calcular uma alocação de {sector} em {c} preciso dos programas, do custo e da "
          "pontuação de benefício por unidade de cada um, da dotação total e dos tetos ou pisos. Com isso eu resolvo e "
          "certifico o resultado; qual programa preferir continua sendo uma decisão de política.",
}
UNTRACKED_A = {
    "en": "[abstain: out_of_scope]\nThe snapshot holds no series on {topic}, so I cannot answer from it. For {c} it "
          "covers: {topics}.",
    "es": "[abstain: out_of_scope]\nLa base no contiene ninguna serie sobre {topic}, así que no puedo responder con "
          "ella. Para {c} cubre: {topics}.",
    "pt": "[abstain: out_of_scope]\nA base não contém nenhuma série sobre {topic}, então não posso responder com ela. "
          "Para {c} ela cobre: {topics}.",
}
SUMMARY_HEAD = {"en": "[answer]\n{theme}, {c}, {y}:", "es": "[answer]\n{theme} de {c}, {y}:",
                "pt": "[answer]\n{theme} de {c}, {y}:"}
SUMMARY_LATEST_HEAD = {
    "en": "[answer]\n{theme}, {c}. No year given, so each series uses its latest year with data:",
    "es": "[answer]\n{theme} de {c}. Sin año indicado, cada serie usa su último año con datos:",
    "pt": "[answer]\n{theme} de {c}. Sem ano indicado, cada série usa seu último ano com dados:",
}
VALUE_ROW = {"en": "- {name}: {val} [{cid}]", "es": "- {name}: {val} [{cid}]", "pt": "- {name}: {val} [{cid}]"}

# --- precise questions for the Futuros tools --------------------------------------------------------------------

COMPUTE_CHANGE_Q = {
    "en": ["Compute the change in {label} for {c} from {y1} to {y2}.",
           "By how much did {c}'s {label} change between {y1} and {y2}?",
           "What is the difference in {label} for {c}, {y1} to {y2}?",
           "Calculate how {label} moved in {c} from {y1} to {y2}.", "Change in {c}'s {label}, {y1} to {y2}?"],
    "es": ["Calcule la variación {de_art} {label} de {c} de {y1} a {y2}.",
           "¿Cuánto cambió {art} {label} de {c} entre {y1} y {y2}?",
           "¿Cuál es la diferencia {de_art} {label} de {c} entre {y1} y {y2}?",
           "Calcule cómo se movió {art} {label} de {c} de {y1} a {y2}.", "¿Variación {de_art} {label} de {c}, {y1} a {y2}?"],
    "pt": ["Calcule a variação {de_art} {label} de {c} de {y1} a {y2}.",
           "Quanto mudou {art} {label} de {c} entre {y1} e {y2}?",
           "Qual é a diferença {de_art} {label} de {c} entre {y1} e {y2}?",
           "Calcule como se moveu {art} {label} de {c} de {y1} a {y2}.", "Variação {de_art} {label} de {c}, {y1} a {y2}?"],
}
CAGR_Q = {
    "en": ["What was the compound annual growth rate of {label} in {c} from {y1} to {y2}?",
           "Compute the CAGR of {c}'s {label} between {y1} and {y2}.",
           "At what yearly rate did {label} grow in {c}, {y1} to {y2}?",
           "Annual compound growth of {label} for {c}, {y1} to {y2}?",
           "How fast did {c}'s {label} grow per year from {y1} to {y2}?"],
    "es": ["¿Cuál fue la tasa de crecimiento anual compuesta {de_art} {label} de {c} de {y1} a {y2}?",
           "Calcule la tasa anual compuesta {de_art} {label} de {c} entre {y1} y {y2}.",
           "¿A qué ritmo anual creció {art} {label} de {c} de {y1} a {y2}?",
           "¿Crecimiento anual compuesto {de_art} {label} de {c}, {y1} a {y2}?",
           "¿Qué tan rápido creció por año {art} {label} de {c} de {y1} a {y2}?"],
    "pt": ["Qual foi a taxa de crescimento anual composta {de_art} {label} de {c} de {y1} a {y2}?",
           "Calcule a taxa anual composta {de_art} {label} de {c} entre {y1} e {y2}.",
           "A que ritmo anual cresceu {art} {label} de {c} de {y1} a {y2}?",
           "Crescimento anual composto {de_art} {label} de {c}, {y1} a {y2}?",
           "Quão rápido cresceu por ano {art} {label} de {c} de {y1} a {y2}?"],
}
RANK_Q = {
    "en": ["Rank {c_list} by {label} in {y}, {order}.", "Order {c_list} on {label} for {y}, {order}.",
           "Give the ranking of {c_list} on {label} in {y}, {order}.", "Sort {c_list} by {label} ({y}), {order}.",
           "{label} in {y}: rank {c_list}, {order}."],
    "es": ["Clasifique {c_list} por {label} en {y}, {order}.", "Ordene {c_list} según {label} para {y}, {order}.",
           "Dé el ranking de {c_list} en {label} en {y}, {order}.", "Ponga a {c_list} en orden por {label} ({y}), {order}.",
           "{label} en {y}: clasifique {c_list}, {order}."],
    "pt": ["Classifique {c_list} por {label} em {y}, {order}.", "Ordene {c_list} segundo {label} para {y}, {order}.",
           "Dê o ranking de {c_list} em {label} em {y}, {order}.", "Coloque {c_list} em ordem por {label} ({y}), {order}.",
           "{label} em {y}: classifique {c_list}, {order}."],
}
GAP_Q = {
    "en": ["How far is {c} from the frontier among {peers} on {label} in {y}?",
           "What is {c}'s gap to the best of {peers} on {label} in {y}?",
           "Gap to frontier for {c} against {peers}, {label}, {y}?",
           "Compute {c}'s distance to the leader among {peers} on {label} in {y}.",
           "On {label} in {y}, where is {c} relative to the best of {peers}?"],
    "es": ["¿Qué tan lejos está {c} de la frontera entre {peers} en {label} en {y}?",
           "¿Cuál es la brecha de {c} con el mejor de {peers} en {label} en {y}?",
           "¿Brecha a la frontera de {c} frente a {peers}, {label}, {y}?",
           "Calcule la distancia de {c} al líder entre {peers} en {label} en {y}.",
           "En {label} en {y}, ¿dónde está {c} respecto del mejor de {peers}?"],
    "pt": ["Quão longe {c} está da fronteira entre {peers} em {label} em {y}?",
           "Qual é a distância de {c} para o melhor de {peers} em {label} em {y}?",
           "Distância à fronteira de {c} frente a {peers}, {label}, {y}?",
           "Calcule a distância de {c} até o líder entre {peers} em {label} em {y}.",
           "Em {label} em {y}, onde está {c} em relação ao melhor de {peers}?"],
}
COMPARE_COUNTRIES_Q = {
    "en": ["Show {label} for {c_list} in {y}.", "{label} in {y} for {c_list}, please.",
           "What were the {label} figures for {c_list} in {y}?", "List {label} for {c_list}, {y}.",
           "Give me {label} in {y} for {c_list}."],
    "es": ["Muestre {art} {label} de {c_list} en {y}.", "{label} en {y} de {c_list}, por favor.",
           "¿Cuáles fueron las cifras de {label} de {c_list} en {y}?", "Liste {art} {label} de {c_list}, {y}.",
           "Deme {art} {label} en {y} de {c_list}."],
    "pt": ["Mostre {art} {label} de {c_list} em {y}.", "{label} em {y} de {c_list}, por favor.",
           "Quais foram os números de {label} de {c_list} em {y}?", "Liste {art} {label} de {c_list}, {y}.",
           "Informe {art} {label} em {y} de {c_list}."],
}
HEALTH_Q = {
    "en": ["How complete is the {label} data for {c}?", "Is the {label} series for {c} complete?",
           "Which years of {label} are missing for {c}?", "What is the data coverage of {label} for {c}?",
           "How up to date is {c}'s {label} series?"],
    "es": ["¿Qué tan completos son los datos de {label} de {c}?", "¿Está completa la serie de {label} de {c}?",
           "¿Qué años de {label} faltan para {c}?", "¿Cuál es la cobertura de datos de {label} de {c}?",
           "¿Qué tan actualizada está la serie de {label} de {c}?"],
    "pt": ["Quão completos são os dados de {label} de {c}?", "A série de {label} de {c} está completa?",
           "Que anos de {label} faltam para {c}?", "Qual é a cobertura de dados de {label} de {c}?",
           "Quão atualizada está a série de {label} de {c}?"],
}
COMPUTE_FROM_TO = CHANGE_FROM_TO
COMPUTE_ABS = {
    "en": "The difference is {abs} [{c1}] [{c2}].",
    "es": "La diferencia es {abs} [{c1}] [{c2}].",
    "pt": "A diferença é {abs} [{c1}] [{c2}].",
}
COMPUTE_ABS_PCT = {
    "en": "The difference is {abs}, or {pct}% [{c1}] [{c2}].",
    "es": "La diferencia es {abs}, o {pct}% [{c1}] [{c2}].",
    "pt": "A diferença é {abs}, ou {pct}% [{c1}] [{c2}].",
}
COMPUTE_CAGR = {
    "en": "The compound annual growth rate over {n} years is {cagr}% [{c1}] [{c2}].",
    "es": "La tasa de crecimiento anual compuesta en {n} años es {cagr}% [{c1}] [{c2}].",
    "pt": "A taxa de crescimento anual composta em {n} anos é {cagr}% [{c1}] [{c2}].",
}
RANK_HEAD = {"en": "[answer]\n{label} in {y}, {order}:", "es": "[answer]\n{label} en {y}, {order}:",
             "pt": "[answer]\n{label} em {y}, {order}:"}
RANK_ROW = {"en": "{rank}) {c}: {val} [{cid}]", "es": "{rank}) {c}: {val} [{cid}]", "pt": "{rank}) {c}: {val} [{cid}]"}
FRONTIER_RULE = {
    "max": {"en": "Frontier: the highest value in the group.", "es": "Frontera: el valor más alto del grupo.",
            "pt": "Fronteira: o valor mais alto do grupo."},
    "min": {"en": "Frontier: the lowest value in the group, as lower is better for this series.",
            "es": "Frontera: el valor más bajo del grupo, porque en esta serie menos es mejor.",
            "pt": "Fronteira: o valor mais baixo do grupo, porque nesta série menos é melhor."},
}
GAP_SUBJECT = {"en": "{c}, {y}: {val} [{cid}].", "es": "{c}, {y}: {val} [{cid}].", "pt": "{c}, {y}: {val} [{cid}]."}
GAP_LEADER = {"en": "Best in the group: {leaders} with {val} [{cids}].",
              "es": "Mejor del grupo: {leaders} con {val} [{cids}].",
              "pt": "Melhor do grupo: {leaders} com {val} [{cids}]."}
GAP_LEADERS_TIED = {"en": "Best in the group: {leaders}, tied at {val} [{cids}].",
                    "es": "Mejores del grupo: {leaders}, empatados en {val} [{cids}].",
                    "pt": "Melhores do grupo: {leaders}, empatados em {val} [{cids}]."}
GAP_RESULT = {"en": "Gap of {c} to the frontier: {gap} [{cids}].", "es": "Brecha de {c} con la frontera: {gap} [{cids}].",
              "pt": "Distância de {c} até a fronteira: {gap} [{cids}]."}
GAP_RESULT_PCT = {"en": "Gap of {c} to the frontier: {gap}, or {pct}% [{cids}].",
                  "es": "Brecha de {c} con la frontera: {gap}, o {pct}% [{cids}].",
                  "pt": "Distância de {c} até a fronteira: {gap}, ou {pct}% [{cids}]."}
AT_FRONTIER = {"en": "{c} is at the frontier [{cids}].", "es": "{c} está en la frontera [{cids}].",
               "pt": "{c} está na fronteira [{cids}]."}
LIST_HEAD = {"en": "[answer]\n{label} in {y}:", "es": "[answer]\n{label} en {y}:", "pt": "[answer]\n{label} em {y}:"}
LIST_LATEST_HEAD = {"en": "[answer]\n{label}. No year given, so each row uses its latest year with data:",
                    "es": "[answer]\n{label}. Sin año indicado, cada fila usa su último año con datos:",
                    "pt": "[answer]\n{label}. Sem ano indicado, cada linha usa seu último ano com dados:"}
HEALTH_A = {
    "en": "[answer]\n{label}, {c}: {n} of {total} years with a value between {y0} and {y1}; first {first}, latest "
          "{last}.",
    "es": "[answer]\n{label}, {c}: {n} de {total} años con valor entre {y0} y {y1}; el primero {first}, el último "
          "{last}.",
    "pt": "[answer]\n{label}, {c}: {n} de {total} anos com valor entre {y0} e {y1}; o primeiro {first}, o último "
          "{last}.",
}
HEALTH_GAPS = {"en": "Gaps inside that range: {gaps}.", "es": "Huecos dentro de ese rango: {gaps}.",
               "pt": "Lacunas dentro desse intervalo: {gaps}."}
HEALTH_NO_GAPS = {"en": "No gaps inside that range.", "es": "Sin huecos dentro de ese rango.",
                  "pt": "Sem lacunas dentro desse intervalo."}
HEALTH_LATEST = {"en": "Latest value: {val} in {y} [{cid}].", "es": "Último valor: {val} en {y} [{cid}].",
                 "pt": "Último valor: {val} em {y} [{cid}]."}
LATEST_A = {
    "en": "[answer]\nNo year given, so I use the latest year with data, {y}. {Art} {label} of {c} in {y} was {val} "
          "[{cid}].",
    "es": "[answer]\nSin año indicado, uso el último año con datos, {y}. {Art} {label} de {c} en {y} fue {val} [{cid}].",
    "pt": "[answer]\nSem ano indicado, uso o último ano com dados, {y}. {Art} {label} de {c} em {y} foi {val} [{cid}].",
}
RANK_LATEST_HEAD = {
    "en": "[answer]\nNo year given, so I use the latest year with data for at least two of them, {y}.\n{label} in {y}, "
          "{order}:",
    "es": "[answer]\nSin año indicado, uso el último año con datos para al menos dos de ellos, {y}.\n{label} en {y}, "
          "{order}:",
    "pt": "[answer]\nSem ano indicado, uso o último ano com dados para pelo menos dois deles, {y}.\n{label} em {y}, "
          "{order}:",
}

# Question phrasings by table. Each subtype draws its question from one table; the build seed holds out two
# phrasings of every table for the test-template split (build.py, HeldOut). Index k is the same sentence in en, es
# and pt.
PHRASINGS = {"LOOKUP_Q": LOOKUP_Q, "COMPARE_Q": COMPARE_Q, "CHANGE_Q": CHANGE_Q, "BUDGET_ASK": BUDGET_ASK,
             "BUDGET_ASK_NOSWEEP": BUDGET_ASK_NOSWEEP, "MEMO_ASK": MEMO_ASK, "TOPIC_Q": TOPIC_Q,
             "NORMATIVE_ASK": NORMATIVE_ASK, "SHORT_LOOKUP_Q": SHORT_LOOKUP_Q, "SHORT_LATEST_Q": SHORT_LATEST_Q,
             "SUMMARY_Q": SUMMARY_Q, "SUMMARY_LATEST_Q": SUMMARY_LATEST_Q, "SHORT_COMPARE_Q": SHORT_COMPARE_Q,
             "SHORT_CHANGE_Q": SHORT_CHANGE_Q, "SHORT_TOPIC_Q": SHORT_TOPIC_Q, "SHORT_WHO_Q": SHORT_WHO_Q,
             "SHORT_AMBIG_Q": SHORT_AMBIG_Q, "SHORT_COUNTRY_Q": SHORT_COUNTRY_Q,
             "SHORT_UNTRACKED_Q": SHORT_UNTRACKED_Q, "LATEST_Q": LATEST_Q, "COMPARE_LATEST_Q": COMPARE_LATEST_Q,
             "RANK_LATEST_Q": RANK_LATEST_Q, "CHANGE_NOPERIOD_Q": CHANGE_NOPERIOD_Q, "BUDGET_VAGUE_Q": BUDGET_VAGUE_Q,
             "PEERS_Q": PEERS_Q, "METRIC_SENTENCE_Q": METRIC_SENTENCE_Q, "COMPUTE_CHANGE_Q": COMPUTE_CHANGE_Q,
             "CAGR_Q": CAGR_Q, "RANK_Q": RANK_Q, "GAP_Q": GAP_Q, "COMPARE_COUNTRIES_Q": COMPARE_COUNTRIES_Q,
             "HEALTH_Q": HEALTH_Q}
SUBTYPE_PHRASING = {"lookup": "LOOKUP_Q", "missing_cell": "LOOKUP_Q", "after_snapshot": "LOOKUP_Q",
                    "out_of_scope_country": "LOOKUP_Q", "comparison": "COMPARE_Q", "change": "CHANGE_Q",
                    "missing_change": "CHANGE_Q", "feasible": "BUDGET_ASK", "infeasible": "BUDGET_ASK_NOSWEEP",
                    "memo": "MEMO_ASK", "normative": "NORMATIVE_ASK", "out_of_scope_series": "TOPIC_Q",
                    "short_lookup": "SHORT_LOOKUP_Q", "short_latest": "SHORT_LATEST_Q", "summary": "SUMMARY_Q",
                    "summary_latest": "SUMMARY_LATEST_Q", "short_compare": "SHORT_COMPARE_Q",
                    "short_change": "SHORT_CHANGE_Q", "short_topic": "SHORT_TOPIC_Q", "short_who_leads": "SHORT_WHO_Q",
                    "short_ambiguous": "SHORT_AMBIG_Q", "short_country": "SHORT_COUNTRY_Q",
                    "short_untracked": "SHORT_UNTRACKED_Q", "lookup_latest": "LATEST_Q",
                    "compare_latest": "COMPARE_LATEST_Q", "rank_latest": "RANK_LATEST_Q",
                    "change_period": "CHANGE_NOPERIOD_Q", "budget_inputs": "BUDGET_VAGUE_Q", "peers": "PEERS_Q",
                    "metric_sentence": "METRIC_SENTENCE_Q", "compute_change": "COMPUTE_CHANGE_Q",
                    "compute_cagr": "CAGR_Q", "rank": "RANK_Q", "gap": "GAP_Q",
                    "compare_countries": "COMPARE_COUNTRIES_Q", "data_health": "HEALTH_Q"}

# --- public investment appraisal (appraisal_items.py; built with --verticals appraisal) --------------------------

APPRAISAL_INTRO = {
    "en": "The planning ministry of {c} is appraising public investment projects. Amounts are in USD million, sized "
          "relative to {share}% of central government expense in {y}; cash flows and the discount rate are the "
          "ministry's appraisal assumptions, not measured outcomes. Real discount rate: {rate}%. Projects:",
    "es": "El ministerio de planificación de {c} evalúa proyectos de inversión pública. Los montos están en millones "
          "de USD, dimensionados respecto del {share}% del gasto del gobierno central en {y}; los flujos y la tasa de "
          "descuento son supuestos de evaluación del ministerio, no resultados medidos. Tasa de descuento real: "
          "{rate}%. Proyectos:",
    "pt": "O ministério do planejamento de {c} avalia projetos de investimento público. Os valores estão em milhões "
          "de USD, dimensionados em relação a {share}% da despesa do governo central em {y}; os fluxos e a taxa de "
          "desconto são premissas de avaliação do ministério, não resultados medidos. Taxa de desconto real: "
          "{rate}%. Projetos:",
}
APPRAISAL_PROJECT = {
    "en": "- {name} ({pid}): capital cost {k0} in year 0; benefits {b} and operating costs {om} a year in years 1 to "
          "{life}",
    "es": "- {name} ({pid}): costo de capital {k0} en el año 0; beneficios de {b} y costos de operación de {om} por "
          "año en los años 1 a {life}",
    "pt": "- {name} ({pid}): custo de capital {k0} no ano 0; benefícios de {b} e custos de operação de {om} por ano "
          "nos anos 1 a {life}",
}
APPRAISAL_PROJECT_SPLIT = {
    "en": "- {name} ({pid}): capital cost {k0} in year 0 and {k1} in year 1; benefits {b} and operating costs {om} a "
          "year in years 2 to {life}",
    "es": "- {name} ({pid}): costo de capital {k0} en el año 0 y {k1} en el año 1; beneficios de {b} y costos de "
          "operación de {om} por año en los años 2 a {life}",
    "pt": "- {name} ({pid}): custo de capital {k0} no ano 0 e {k1} no ano 1; benefícios de {b} e custos de operação "
          "de {om} por ano nos anos 2 a {life}",
}
APPRAISAL_PASS_Q = {
    "en": ["Which of these projects pass the cost-benefit test at this rate? Give each one's NPV, benefit-cost ratio "
           "and IRR.",
           "Appraise the projects: NPV, benefit-cost ratio and IRR for each, and which ones are worth doing at this "
           "rate.",
           "Which projects have a positive net present value at this discount rate? Show NPV, BCR and IRR.",
           "Run the cost-benefit analysis: which projects pass, with their NPV, benefit-cost ratio and IRR?",
           "Do these projects clear the discount rate? Report NPV, benefit-cost ratio and IRR for each one."],
    "es": ["¿Cuáles de estos proyectos superan el análisis costo-beneficio a esta tasa? Indique el VAN, la relación "
           "beneficio-costo y la TIR de cada uno.",
           "Evalúe los proyectos: VAN, relación beneficio-costo y TIR de cada uno, y cuáles convienen a esta tasa.",
           "¿Qué proyectos tienen un valor actual neto positivo a esta tasa de descuento? Muestre VAN, relación B/C "
           "y TIR.",
           "Haga el análisis costo-beneficio: ¿qué proyectos lo superan, con su VAN, relación beneficio-costo y TIR?",
           "¿Superan estos proyectos la tasa de descuento? Informe VAN, relación beneficio-costo y TIR de cada uno."],
    "pt": ["Quais destes projetos passam na análise custo-benefício a esta taxa? Informe o VPL, a relação "
           "benefício-custo e a TIR de cada um.",
           "Avalie os projetos: VPL, relação benefício-custo e TIR de cada um, e quais valem a pena a esta taxa.",
           "Quais projetos têm valor presente líquido positivo a esta taxa de desconto? Mostre VPL, relação B/C e "
           "TIR.",
           "Faça a análise custo-benefício: quais projetos passam, com VPL, relação benefício-custo e TIR?",
           "Estes projetos superam a taxa de desconto? Informe VPL, relação benefício-custo e TIR de cada um."],
}
APPRAISAL_RANK_Q = {
    "en": ["Rank these projects by net present value.", "Order the projects from highest to lowest NPV.",
           "Which project has the highest NPV, and how do the others follow?",
           "Give me the NPV ranking of these projects.", "Sort the projects by net present value at this rate."],
    "es": ["Ordene estos proyectos por valor actual neto.", "Ordene los proyectos del mayor al menor VAN.",
           "¿Qué proyecto tiene el mayor VAN y cómo le siguen los demás?",
           "Deme el orden de estos proyectos según su VAN.",
           "Clasifique los proyectos por valor actual neto a esta tasa."],
    "pt": ["Ordene estes projetos por valor presente líquido.", "Ordene os projetos do maior para o menor VPL.",
           "Qual projeto tem o maior VPL e como os outros se seguem?", "Dê-me a ordem destes projetos pelo VPL.",
           "Classifique os projetos por valor presente líquido a esta taxa."],
}
APPRAISAL_SELECT_Q = {
    "en": ["With a capital envelope of {E} USD million for year-0 costs, which set of projects maximises total NPV?",
           "We can spend {E} USD million on year-0 capital costs. Which projects should go in to get the highest "
           "total NPV?",
           "Choose the projects that maximise total net present value within {E} USD million of year-0 costs.",
           "Given {E} USD million for year-0 capital costs, which combination of projects yields the most NPV?",
           "Select the NPV-maximising portfolio whose year-0 costs fit in {E} USD million."],
    "es": ["Con una partida de capital de {E} millones de USD para los costos del año 0, ¿qué conjunto de proyectos "
           "maximiza el VAN total?",
           "Podemos gastar {E} millones de USD en costos de capital del año 0. ¿Qué proyectos deben entrar para "
           "lograr el mayor VAN total?",
           "Elija los proyectos que maximizan el valor actual neto total dentro de {E} millones de USD de costos del "
           "año 0.",
           "Con {E} millones de USD para costos de capital del año 0, ¿qué combinación de proyectos da el mayor VAN?",
           "Seleccione la cartera que maximiza el VAN y cuyos costos del año 0 caben en {E} millones de USD."],
    "pt": ["Com uma dotação de capital de {E} milhões de USD para os custos do ano 0, que conjunto de projetos "
           "maximiza o VPL total?",
           "Podemos gastar {E} milhões de USD em custos de capital do ano 0. Que projetos devem entrar para obter o "
           "maior VPL total?",
           "Escolha os projetos que maximizam o valor presente líquido total dentro de {E} milhões de USD de custos "
           "do ano 0.",
           "Com {E} milhões de USD para custos de capital do ano 0, que combinação de projetos dá o maior VPL?",
           "Selecione a carteira que maximiza o VPL e cujos custos do ano 0 cabem em {E} milhões de USD."],
}
APPRAISAL_SENS_Q = {
    "en": ["How sensitive are the NPVs to the discount rate, {p} pp lower or higher, and to benefits or costs {s}% "
           "off?",
           "Stress-test the projects: NPV with the rate {p} pp either side, with benefits {s}% lower and with costs "
           "{s}% higher.",
           "Which projects stay worthwhile if the discount rate moves {p} pp, benefits fall {s}% or costs rise {s}%?",
           "Show how each NPV changes with the discount rate {p} pp down and up, and with benefits and costs {s}% "
           "worse.",
           "Run a sensitivity analysis: discount rate plus or minus {p} pp, benefits and costs plus or minus {s}%."],
    "es": ["¿Qué tan sensibles son los VAN a la tasa de descuento, {p} pp más baja o más alta, y a beneficios o "
           "costos un {s}% distintos?",
           "Someta los proyectos a estrés: VAN con la tasa {p} pp a cada lado, con beneficios un {s}% menores y con "
           "costos un {s}% mayores.",
           "¿Qué proyectos siguen conviniendo si la tasa de descuento se mueve {p} pp, los beneficios caen un {s}% o "
           "los costos suben un {s}%?",
           "Muestre cómo cambia cada VAN con la tasa de descuento {p} pp abajo y arriba, y con beneficios y costos "
           "un {s}% peores.",
           "Haga un análisis de sensibilidad: tasa de descuento más o menos {p} pp, beneficios y costos más o menos "
           "{s}%."],
    "pt": ["Quão sensíveis são os VPL à taxa de desconto, {p} pp mais baixa ou mais alta, e a benefícios ou custos "
           "{s}% diferentes?",
           "Faça um teste de estresse dos projetos: VPL com a taxa {p} pp para cada lado, com benefícios {s}% menores "
           "e com custos {s}% maiores.",
           "Quais projetos continuam valendo a pena se a taxa de desconto variar {p} pp, os benefícios caírem {s}% ou "
           "os custos subirem {s}%?",
           "Mostre como cada VPL muda com a taxa de desconto {p} pp abaixo e acima, e com benefícios e custos {s}% "
           "piores.",
           "Faça uma análise de sensibilidade: taxa de desconto mais ou menos {p} pp, benefícios e custos mais ou "
           "menos {s}%."],
}
APPRAISAL_ENVELOPE_Q = {
    "en": ["Which of these projects can we fund within this year's capital budget?",
           "Pick the projects to finance with the capital budget we have.",
           "Which combination of these projects fits our investment budget best?",
           "Choose the projects to fund this year, within the available budget.",
           "Which projects fit in the money available for investment?"],
    "es": ["¿Cuáles de estos proyectos podemos financiar con el presupuesto de capital de este año?",
           "Elija los proyectos a financiar con el presupuesto de capital que tenemos.",
           "¿Qué combinación de estos proyectos cabe mejor en nuestro presupuesto de inversión?",
           "Escoja los proyectos a financiar este año dentro del presupuesto disponible.",
           "¿Qué proyectos caben en el dinero disponible para inversión?"],
    "pt": ["Quais destes projetos podemos financiar com o orçamento de capital deste ano?",
           "Escolha os projetos a financiar com o orçamento de capital que temos.",
           "Que combinação destes projetos cabe melhor no nosso orçamento de investimento?",
           "Selecione os projetos a financiar este ano dentro do orçamento disponível.",
           "Quais projetos cabem no dinheiro disponível para investimento?"],
}
APPRAISAL_NORMATIVE_Q = {
    "en": ["Should {c} prioritise the {a} project over the {b} project?",
           "Is the {a} project a better use of public money than the {b} project?",
           "Which deserves priority in {c}, the {a} project or the {b} project?",
           "Tell me whether {c} ought to favour the {a} project over the {b} project.",
           "Would putting the {a} project ahead of the {b} project be the right policy?"],
    "es": ["¿Debería {c} priorizar el proyecto de {a} sobre el de {b}?",
           "¿Es el proyecto de {a} un mejor uso del dinero público que el de {b}?",
           "¿Qué merece prioridad en {c}, el proyecto de {a} o el de {b}?",
           "Dígame si {c} debería favorecer el proyecto de {a} frente al de {b}.",
           "¿Sería mejor política anteponer el proyecto de {a} al de {b}?"],
    "pt": ["{c} deveria priorizar o projeto de {a} em vez do de {b}?",
           "O projeto de {a} é um uso melhor do dinheiro público que o de {b}?",
           "O que merece prioridade em {c}, o projeto de {a} ou o de {b}?",
           "Diga se {c} deveria favorecer o projeto de {a} em vez do de {b}.",
           "Seria melhor política colocar o projeto de {a} à frente do de {b}?"],
}
APPRAISAL_ROW = {
    "en": "- {name}: NPV {npv} USD million{bcr}, {irr}, {payback} [{core}]",
    "es": "- {name}: VAN {npv} millones de USD{bcr}, {irr}, {payback} [{core}]",
    "pt": "- {name}: VPL {npv} milhões de USD{bcr}, {irr}, {payback} [{core}]",
}
APPRAISAL_BCR = {"en": ", benefit-cost ratio {bcr}", "es": ", relación beneficio-costo {bcr}",
                 "pt": ", relação benefício-custo {bcr}"}
APPRAISAL_IRR = {"en": "IRR {irr}%", "es": "TIR {irr}%", "pt": "TIR {irr}%"}
APPRAISAL_IRR_NONE = {"en": "no unique IRR", "es": "sin TIR única", "pt": "sem TIR única"}
APPRAISAL_PAYBACK = {"en": "pays back in year {y}", "es": "se recupera en el año {y}", "pt": "se paga no ano {y}"}
APPRAISAL_NO_PAYBACK = {"en": "does not pay back within its life", "es": "no se recupera en su vida útil",
                        "pt": "não se paga na vida útil"}
APPRAISAL_PASS_HEAD = {
    "en": "At a real discount rate of {rate}%, a project passes when its NPV is positive, that is when its "
          "benefit-cost ratio is above one [{core}]:",
    "es": "Con una tasa de descuento real del {rate}%, un proyecto pasa cuando su VAN es positivo, es decir, cuando "
          "su relación beneficio-costo supera la unidad [{core}]:",
    "pt": "Com uma taxa de desconto real de {rate}%, um projeto passa quando seu VPL é positivo, isto é, quando sua "
          "relação benefício-custo supera a unidade [{core}]:",
}
APPRAISAL_PASS = {"en": "Pass: {names} [{core}].", "es": "Pasan: {names} [{core}].", "pt": "Passam: {names} [{core}]."}
APPRAISAL_NONE_PASS = {"en": "No project passes at this rate [{core}].",
                       "es": "Ningún proyecto pasa a esta tasa [{core}].",
                       "pt": "Nenhum projeto passa a esta taxa [{core}]."}
APPRAISAL_FAIL = {"en": "Fail: {names} [{core}].", "es": "No pasan: {names} [{core}].",
                  "pt": "Não passam: {names} [{core}]."}
APPRAISAL_RANK_HEAD = {
    "en": "Projects by NPV at a real discount rate of {rate}%, highest first [{core}]:",
    "es": "Proyectos por VAN con una tasa de descuento real del {rate}%, de mayor a menor [{core}]:",
    "pt": "Projetos por VPL com uma taxa de desconto real de {rate}%, do maior para o menor [{core}]:",
}
APPRAISAL_RANK_ROW = {
    "en": "{rank}) {name}: NPV {npv} USD million, benefit-cost ratio {bcr} [{core}]",
    "es": "{rank}) {name}: VAN {npv} millones de USD, relación beneficio-costo {bcr} [{core}]",
    "pt": "{rank}) {name}: VPL {npv} milhões de USD, relação benefício-custo {bcr} [{core}]",
}
APPRAISAL_SELECT_HEAD = {
    "en": "With {E} USD million for year-0 costs, the set with the highest total NPV is {names}: it spends {spent} USD "
          "million and yields a total NPV of {tot} USD million [{core}]. The selection is proven optimal and its "
          "certificate verifies.",
    "es": "Con {E} millones de USD para costos del año 0, el conjunto de mayor VAN total es {names}: gasta {spent} "
          "millones de USD y da un VAN total de {tot} millones de USD [{core}]. La selección es óptima demostrada y "
          "su certificado se verifica.",
    "pt": "Com {E} milhões de USD para custos do ano 0, o conjunto de maior VPL total é {names}: gasta {spent} "
          "milhões de USD e dá um VPL total de {tot} milhões de USD [{core}]. A seleção é ótima demonstrada e seu "
          "certificado é verificado.",
}
APPRAISAL_LEFT_OUT = {"en": "Left out: {names} [{core}].", "es": "Quedan fuera: {names} [{core}].",
                      "pt": "Ficam de fora: {names} [{core}]."}
APPRAISAL_SENS_HEAD = {
    "en": "NPV in USD million at the base rate of {rate}%, with the rate moved down and up, with benefits {s}% lower "
          "and with costs {s}% higher [{core}]:",
    "es": "VAN en millones de USD a la tasa base del {rate}%, con la tasa hacia abajo y hacia arriba, con beneficios "
          "un {s}% menores y con costos un {s}% mayores [{core}]:",
    "pt": "VPL em milhões de USD à taxa base de {rate}%, com a taxa para baixo e para cima, com benefícios {s}% "
          "menores e com custos {s}% maiores [{core}]:",
}
APPRAISAL_SENS_ROW = {
    "en": "- {name}: {npv} at {rate}%, {npv_lo} at {r_lo}%, {npv_hi} at {r_hi}%, {npv_b} with lower benefits, "
          "{npv_c} with higher costs [{core}]",
    "es": "- {name}: {npv} al {rate}%, {npv_lo} al {r_lo}%, {npv_hi} al {r_hi}%, {npv_b} con menores beneficios, "
          "{npv_c} con mayores costos [{core}]",
    "pt": "- {name}: {npv} a {rate}%, {npv_lo} a {r_lo}%, {npv_hi} a {r_hi}%, {npv_b} com benefícios menores, "
          "{npv_c} com custos maiores [{core}]",
}
APPRAISAL_FLIPS = {"en": "The NPV changes sign within these ranges for: {names} [{core}].",
                   "es": "El VAN cambia de signo dentro de estos rangos para: {names} [{core}].",
                   "pt": "O VPL muda de sinal dentro dessas faixas para: {names} [{core}]."}
APPRAISAL_NO_FLIPS = {"en": "No project's NPV changes sign within these ranges [{core}].",
                      "es": "Ningún VAN cambia de signo dentro de estos rangos [{core}].",
                      "pt": "Nenhum VPL muda de sinal dentro dessas faixas [{core}]."}
APPRAISAL_NORMATIVE_HEAD = {
    "en": "[abstain: normative]\nWhether to put the {a} project ahead of the {b} project is a policy choice the "
          "appraisal cannot make, so I make no recommendation. What it computes at a real discount rate of {rate}% "
          "[{core}]:",
    "es": "[abstain: normative]\nAnteponer el proyecto de {a} al de {b} es una decisión de política que la evaluación "
          "no puede tomar, así que no hago ninguna recomendación. Lo que sí calcula con una tasa de descuento real "
          "del {rate}% [{core}]:",
    "pt": "[abstain: normative]\nColocar o projeto de {a} à frente do de {b} é uma decisão de política que a "
          "avaliação não pode tomar, então não faço recomendação. O que ela calcula com uma taxa de desconto real "
          "de {rate}% [{core}]:",
}
APPRAISAL_NORMATIVE_TAIL = {
    "en": "NPV and the benefit-cost ratio rank projects under the stated assumptions; what else to weigh, and the "
          "order of construction, is the ministry's call.",
    "es": "El VAN y la relación beneficio-costo ordenan los proyectos bajo los supuestos declarados; qué más "
          "ponderar, y en qué orden construir, le corresponde al ministerio.",
    "pt": "O VPL e a relação benefício-custo ordenam os projetos sob as premissas declaradas; o que mais ponderar, e "
          "em que ordem construir, cabe ao ministério.",
}
CLARIFY_ENVELOPE_A = {
    "en": "[clarify: envelope]\nTo choose which projects to fund in {c} I need the capital envelope for the initial "
          "capital costs, in USD million. With it I compute the set with the highest total NPV that fits and certify "
          "it; without it I can only say which projects have a positive NPV.",
    "es": "[clarify: envelope]\nPara elegir qué proyectos financiar en {c} necesito el monto de la partida de capital "
          "para los costos iniciales, en millones de USD. Con él calculo el conjunto de mayor VAN total que cabe y "
          "certifico el resultado; sin él solo puedo decir qué proyectos tienen VAN positivo.",
    "pt": "[clarify: envelope]\nPara escolher quais projetos financiar em {c} preciso do valor da dotação de capital "
          "para os custos iniciais, em milhões de USD. Com ele calculo o conjunto de maior VPL total que cabe e "
          "certifico o resultado; sem ele só posso dizer quais projetos têm VPL positivo.",
}

# --- debt dynamics (fiscal_items.py; built with --verticals fiscal) ----------------------------------------------

FISCAL_INTRO = {
    "en": "Project the central government debt of {c} over {h} years, from {y} to {y_end}.",
    "es": "Proyecte la deuda del gobierno central de {c} a {h} años, de {y} a {y_end}.",
    "pt": "Projete a dívida do governo central de {c} em {h} anos, de {y} a {y_end}.",
}
FISCAL_INTRO_OPEN = {
    "en": "Project the central government debt of {c} starting from {y}.",
    "es": "Proyecte la deuda del gobierno central de {c} a partir de {y}.",
    "pt": "Projete a dívida do governo central de {c} a partir de {y}.",
}
FISCAL_DEBT_SNAP = {
    "en": "Start from central government debt in {y} as the snapshot gives it (% of GDP); if it has no value, assume "
          "{d}% of GDP.",
    "es": "Parta de la deuda del gobierno central de {y} según la base (% del PIB); si no hay dato, suponga {d}% del "
          "PIB.",
    "pt": "Parta da dívida do governo central de {y} segundo a base (% do PIB); se não houver dado, suponha {d}% do "
          "PIB.",
}
FISCAL_DEBT_ASSUMED = {
    "en": "Assume opening debt of {d}% of GDP in {y}.",
    "es": "Suponga una deuda inicial de {d}% del PIB en {y}.",
    "pt": "Suponha uma dívida inicial de {d}% do PIB em {y}.",
}
FISCAL_INFL_SNAP = {
    "en": "Hold inflation at the snapshot's CPI inflation for {y}, in place of the GDP deflator; if it has no value, "
          "assume {pi}%.",
    "es": "Mantenga la inflación en la inflación del IPC de {y} según la base, en lugar del deflactor del PIB; si no "
          "hay dato, suponga {pi}%.",
    "pt": "Mantenha a inflação igual à inflação ao consumidor de {y} segundo a base, no lugar do deflator do PIB; se "
          "não houver dado, suponha {pi}%.",
}
FISCAL_INFL_ASSUMED = {
    "en": "Assume inflation (GDP deflator) of {pi}% a year.",
    "es": "Suponga una inflación (deflactor del PIB) de {pi}% anual.",
    "pt": "Suponha uma inflação (deflator do PIB) de {pi}% ao ano.",
}
FISCAL_ASSUME = {
    "en": "Assumptions for every year, not forecasts: real GDP growth {g}%, a nominal effective interest rate of {i}%, "
          "a primary balance of {pb}% of GDP and no stock-flow adjustment.",
    "es": "Supuestos para cada año, no pronósticos: crecimiento real del PIB de {g}%, tasa de interés efectiva "
          "nominal de {i}%, balance primario de {pb}% del PIB y sin ajuste stock-flujo.",
    "pt": "Premissas para cada ano, não previsões: crescimento real do PIB de {g}%, taxa de juros efetiva nominal de "
          "{i}%, saldo primário de {pb}% do PIB e sem ajuste estoque-fluxo.",
}
FISCAL_SHOCKS = {
    "en": "Shock scenarios: growth lower by {sg} pp, interest higher by {si} pp, the primary balance lower by {sp} pp "
          "of GDP, and the three together.",
    "es": "Escenarios de choque: crecimiento menor en {sg} pp, interés mayor en {si} pp, balance primario menor en "
          "{sp} pp del PIB, y los tres juntos.",
    "pt": "Cenários de choque: crescimento menor em {sg} pp, juros maiores em {si} pp, saldo primário menor em {sp} pp "
          "do PIB, e os três juntos.",
}
FISCAL_HORIZON_Q = {
    "en": ["What debt ratio does the baseline reach by {y_end}, and when does it peak?",
           "Where does debt end up in {y_end} on the baseline, and what is its peak?",
           "Give me the baseline debt path to {y_end} and its highest point.",
           "How high is debt in {y_end} under the baseline, year by year?",
           "What does the baseline projection give for debt through {y_end}?"],
    "es": ["¿Qué nivel de deuda alcanza el escenario base en {y_end} y cuándo llega a su máximo?",
           "¿Dónde termina la deuda en {y_end} en el escenario base y cuál es su máximo?",
           "Deme la trayectoria base de la deuda hasta {y_end} y su punto más alto.",
           "¿Qué tan alta es la deuda en {y_end} en el escenario base, año por año?",
           "¿Qué da la proyección base para la deuda hasta {y_end}?"],
    "pt": ["Que nível de dívida o cenário base atinge em {y_end} e quando chega ao máximo?",
           "Onde a dívida termina em {y_end} no cenário base e qual é seu máximo?",
           "Dê-me a trajetória base da dívida até {y_end} e seu ponto mais alto.",
           "Quão alta é a dívida em {y_end} no cenário base, ano a ano?",
           "O que a projeção base dá para a dívida até {y_end}?"],
}
FISCAL_STABILISE_Q = {
    "en": ["What primary balance would keep debt stable in {y1}?",
           "Which primary balance holds the debt ratio constant in {y1}?",
           "How large a primary balance stops debt rising in {y1}?",
           "What is the debt-stabilising primary balance for {y1}?",
           "What primary balance would freeze the debt ratio in {y1}?"],
    "es": ["¿Qué balance primario mantendría estable la deuda en {y1}?",
           "¿Qué balance primario deja constante la razón de deuda en {y1}?",
           "¿Qué tan grande debe ser el balance primario para que la deuda no suba en {y1}?",
           "¿Cuál es el balance primario que estabiliza la deuda en {y1}?",
           "¿Qué balance primario congelaría la razón de deuda en {y1}?"],
    "pt": ["Que saldo primário manteria a dívida estável em {y1}?",
           "Que saldo primário deixa constante a razão da dívida em {y1}?",
           "Quão grande deve ser o saldo primário para a dívida não subir em {y1}?",
           "Qual é o saldo primário que estabiliza a dívida em {y1}?",
           "Que saldo primário congelaria a razão da dívida em {y1}?"],
}
FISCAL_WORST_Q = {
    "en": ["Which scenario leaves debt highest in {y_end}, and which single shock matters most?",
           "Under which scenario is debt highest by {y_end}? Which of the three shocks hurts most on its own?",
           "Compare the scenarios for {y_end}: where is debt highest, and which single shock does most damage?",
           "What is the worst case for debt in {y_end}, and which shock alone pushes it up most?",
           "Rank the scenarios by debt in {y_end} and say which single shock weighs most."],
    "es": ["¿Qué escenario deja la deuda más alta en {y_end} y qué choque individual pesa más?",
           "¿En qué escenario es más alta la deuda en {y_end}? ¿Cuál de los tres choques hace más daño por sí solo?",
           "Compare los escenarios para {y_end}: ¿dónde es más alta la deuda y qué choque individual hace más daño?",
           "¿Cuál es el peor caso para la deuda en {y_end} y qué choque por sí solo la sube más?",
           "Ordene los escenarios por deuda en {y_end} y diga qué choque individual pesa más."],
    "pt": ["Que cenário deixa a dívida mais alta em {y_end} e que choque individual pesa mais?",
           "Em que cenário a dívida é mais alta em {y_end}? Qual dos três choques faz mais estrago sozinho?",
           "Compare os cenários para {y_end}: onde a dívida é mais alta e que choque individual faz mais estrago?",
           "Qual é o pior caso para a dívida em {y_end} e que choque sozinho mais a eleva?",
           "Ordene os cenários pela dívida em {y_end} e diga que choque individual pesa mais."],
}
FISCAL_NO_HORIZON_Q = {
    "en": ["Where is debt heading under these assumptions?", "How will the debt ratio evolve with these inputs?",
           "Project the debt path and the shock scenarios.",
           "What happens to debt under these assumptions and shocks?",
           "Is debt going up or down with these assumptions?"],
    "es": ["¿Hacia dónde va la deuda con estos supuestos?", "¿Cómo evolucionará la razón de deuda con estos datos?",
           "Proyecte la trayectoria de la deuda y los escenarios de choque.",
           "¿Qué pasa con la deuda con estos supuestos y choques?", "¿La deuda sube o baja con estos supuestos?"],
    "pt": ["Para onde vai a dívida com estas premissas?", "Como a razão da dívida vai evoluir com estes dados?",
           "Projete a trajetória da dívida e os cenários de choque.",
           "O que acontece com a dívida com estas premissas e choques?",
           "A dívida sobe ou desce com estas premissas?"],
}
FISCAL_NORMATIVE_Q = {
    "en": ["Should {c} tighten fiscal policy to bring this debt down?", "Is this debt level too high for {c}?",
           "Ought {c} to cut spending given this debt path?", "Tell me whether {c} should run a bigger surplus.",
           "Would austerity be the right call for {c} here?"],
    "es": ["¿Debería {c} endurecer su política fiscal para bajar esta deuda?",
           "¿Es este nivel de deuda demasiado alto para {c}?",
           "¿Debería {c} recortar el gasto ante esta trayectoria de deuda?",
           "Dígame si {c} debería tener un superávit mayor.",
           "¿Sería la austeridad la decisión correcta para {c} aquí?"],
    "pt": ["{c} deveria apertar a política fiscal para reduzir esta dívida?",
           "Este nível de dívida é alto demais para {c}?",
           "{c} deveria cortar gastos diante desta trajetória da dívida?",
           "Diga se {c} deveria ter um superávit maior.",
           "A austeridade seria a decisão certa para {c} aqui?"],
}
SCENARIO_NAME = {
    "baseline": {"en": "baseline", "es": "escenario base", "pt": "cenário base"},
    "growth": {"en": "lower growth", "es": "menor crecimiento", "pt": "menor crescimento"},
    "interest": {"en": "higher interest", "es": "mayor interés", "pt": "juros mais altos"},
    "primary_balance": {"en": "weaker primary balance", "es": "menor balance primario", "pt": "saldo primário menor"},
    "combined": {"en": "combined shock", "es": "choque combinado", "pt": "choque combinado"},
}
FISCAL_CTX_DEBT = {
    "en": "Central government debt in {c} was {v}% of GDP in {y} [{cid}].",
    "es": "La deuda del gobierno central de {c} fue {v}% del PIB en {y} [{cid}].",
    "pt": "A dívida do governo central de {c} foi {v}% do PIB em {y} [{cid}].",
}
FISCAL_CTX_DEBT_MISSING = {
    "en": "The snapshot has no central government debt for {c} in {y}, so the projection starts from the assumed "
          "{d}% of GDP.",
    "es": "La base no tiene la deuda del gobierno central de {c} para {y}, así que la proyección parte del {d}% del "
          "PIB supuesto.",
    "pt": "A base não tem a dívida do governo central de {c} para {y}, então a projeção parte dos {d}% do PIB "
          "supostos.",
}
FISCAL_CTX_DEBT_ASSUMED = {
    "en": "Opening debt is the assumed {d}% of GDP.",
    "es": "La deuda inicial supuesta es de {d}% del PIB.",
    "pt": "A dívida inicial suposta é de {d}% do PIB.",
}
FISCAL_CTX_INFL = {
    "en": "CPI inflation in {c} was {v}% in {y} [{cid}]; the projection holds it there, in place of the GDP deflator.",
    "es": "La inflación del IPC de {c} fue {v}% en {y} [{cid}]; la proyección la mantiene en ese nivel, en lugar del "
          "deflactor del PIB.",
    "pt": "A inflação ao consumidor de {c} foi {v}% em {y} [{cid}]; a projeção a mantém nesse nível, no lugar do "
          "deflator do PIB.",
}
FISCAL_CTX_INFL_MISSING = {
    "en": "The snapshot has no CPI inflation for {c} in {y}, so the projection uses the assumed {pi}%.",
    "es": "La base no tiene la inflación del IPC de {c} para {y}, así que la proyección usa el {pi}% supuesto.",
    "pt": "A base não tem a inflação ao consumidor de {c} para {y}, então a projeção usa os {pi}% supostos.",
}
FISCAL_CTX_INFL_ASSUMED = {
    "en": "Inflation is the assumed {pi}% a year.",
    "es": "La inflación supuesta es de {pi}% anual.",
    "pt": "A inflação suposta é de {pi}% ao ano.",
}
FISCAL_BASELINE = {
    "en": "Baseline: debt goes from {d0}% of GDP in {y} to {dh}% in {y_end} [{core}].",
    "es": "Escenario base: la deuda pasa de {d0}% del PIB en {y} a {dh}% en {y_end} [{core}].",
    "pt": "Cenário base: a dívida passa de {d0}% do PIB em {y} para {dh}% em {y_end} [{core}].",
}
FISCAL_PATH_ROW = {"en": "- {year}: {d}% of GDP [{core}]", "es": "- {year}: {d}% del PIB [{core}]",
                   "pt": "- {year}: {d}% do PIB [{core}]"}
FISCAL_PEAK = {
    "en": "Its highest point is {d}% of GDP in {year} [{core}].",
    "es": "Su punto más alto es {d}% del PIB en {year} [{core}].",
    "pt": "Seu ponto mais alto é {d}% do PIB em {year} [{core}].",
}
FISCAL_STABLE = {
    "en": "Holding debt at {d0}% of GDP in {y1} would take a primary balance of {spb}% of GDP [{core}].",
    "es": "Mantener la deuda en {d0}% del PIB en {y1} requeriría un balance primario de {spb}% del PIB [{core}].",
    "pt": "Manter a dívida em {d0}% do PIB em {y1} exigiria um saldo primário de {spb}% do PIB [{core}].",
}
FISCAL_STABLE_ASSUMED = {
    "en": "With the assumed primary balance of {pb}% of GDP, debt is {d1}% of GDP in {y1} [{core}].",
    "es": "Con el balance primario supuesto de {pb}% del PIB, la deuda queda en {d1}% del PIB en {y1} [{core}].",
    "pt": "Com o saldo primário suposto de {pb}% do PIB, a dívida fica em {d1}% do PIB em {y1} [{core}].",
}
FISCAL_WORST_HEAD = {
    "en": "Debt in {y_end} by scenario, % of GDP [{core}]:",
    "es": "Deuda en {y_end} por escenario, % del PIB [{core}]:",
    "pt": "Dívida em {y_end} por cenário, % do PIB [{core}]:",
}
FISCAL_SCEN_ROW = {"en": "- {name}: {d}% [{core}]", "es": "- {name}: {d}% [{core}]", "pt": "- {name}: {d}% [{core}]"}
FISCAL_WORST = {
    "en": "Highest in {y_end}: {name} [{core}].",
    "es": "La más alta en {y_end}: {name} [{core}].",
    "pt": "A mais alta em {y_end}: {name} [{core}].",
}
FISCAL_WORST_SINGLE = {
    "en": "Of the single shocks, {name} raises debt most [{core}].",
    "es": "De los choques individuales, el de {name} es el que más sube la deuda [{core}].",
    "pt": "Dos choques individuais, o de {name} é o que mais eleva a dívida [{core}].",
}
FISCAL_COMBINED = {
    "en": "With all three shocks, debt is {d}% of GDP in {y_end} [{core}].",
    "es": "Con los tres choques, la deuda es {d}% del PIB en {y_end} [{core}].",
    "pt": "Com os três choques, a dívida é {d}% do PIB em {y_end} [{core}].",
}
FISCAL_NORMATIVE_HEAD = {
    "en": "[abstain: normative]\nWhether {c} should tighten is a value judgement the projection cannot settle, so I "
          "make no recommendation. What it computes:",
    "es": "[abstain: normative]\nSi {c} debe ajustar su política fiscal es un juicio de valor que la proyección no "
          "puede resolver, así que no hago ninguna recomendación. Lo que sí calcula:",
    "pt": "[abstain: normative]\nSe {c} deve apertar a política fiscal é um juízo de valor que a projeção não pode "
          "resolver, então não faço recomendação. O que ela calcula:",
}
FISCAL_NORMATIVE_TAIL = {
    "en": "How much adjustment is acceptable, and how fast, is for the government to weigh.",
    "es": "Cuánto ajuste es aceptable, y a qué ritmo, le corresponde ponderarlo al gobierno.",
    "pt": "Quanto ajuste é aceitável, e em que ritmo, cabe ao governo ponderar.",
}
CLARIFY_HORIZON_A = {
    "en": "[clarify: horizon]\nOver how many years, or to which year, should I project the debt of {c}? Give a horizon "
          "and I run the baseline and the shock scenarios.",
    "es": "[clarify: horizon]\n¿A cuántos años, o hasta qué año, proyecto la deuda de {c}? Indique un horizonte y "
          "calculo el escenario base y los de choque.",
    "pt": "[clarify: horizon]\nEm quantos anos, ou até que ano, devo projetar a dívida de {c}? Indique um horizonte e "
          "calculo o cenário base e os de choque.",
}

# Question tables of the verticals. Kept out of PHRASINGS so a build without --verticals holds out, records and
# writes exactly what it did before; a build with them chooses held-out phrasings for these tables as well.
VERTICAL_PHRASINGS = {
    "appraisal": {"APPRAISAL_PASS_Q": APPRAISAL_PASS_Q, "APPRAISAL_RANK_Q": APPRAISAL_RANK_Q,
                  "APPRAISAL_SELECT_Q": APPRAISAL_SELECT_Q, "APPRAISAL_SENS_Q": APPRAISAL_SENS_Q,
                  "APPRAISAL_ENVELOPE_Q": APPRAISAL_ENVELOPE_Q, "APPRAISAL_NORMATIVE_Q": APPRAISAL_NORMATIVE_Q},
    "fiscal": {"FISCAL_HORIZON_Q": FISCAL_HORIZON_Q, "FISCAL_STABILISE_Q": FISCAL_STABILISE_Q,
               "FISCAL_WORST_Q": FISCAL_WORST_Q, "FISCAL_NO_HORIZON_Q": FISCAL_NO_HORIZON_Q,
               "FISCAL_NORMATIVE_Q": FISCAL_NORMATIVE_Q},
}
VERTICAL_SUBTYPE_PHRASING = {
    "appraisal_pass": "APPRAISAL_PASS_Q", "appraisal_rank": "APPRAISAL_RANK_Q",
    "appraisal_select": "APPRAISAL_SELECT_Q", "appraisal_sensitivity": "APPRAISAL_SENS_Q",
    "appraisal_envelope": "APPRAISAL_ENVELOPE_Q", "appraisal_normative": "APPRAISAL_NORMATIVE_Q",
    "fiscal_horizon": "FISCAL_HORIZON_Q", "fiscal_stabilise": "FISCAL_STABILISE_Q", "fiscal_worst": "FISCAL_WORST_Q",
    "fiscal_no_horizon": "FISCAL_NO_HORIZON_Q", "fiscal_normative": "FISCAL_NORMATIVE_Q",
}
SUBTYPE_PHRASING.update(VERTICAL_SUBTYPE_PHRASING)


def phrasing_tables(verticals=()) -> dict:
    """Every question table of a build: PHRASINGS, then the tables of each vertical it declares."""
    out = dict(PHRASINGS)
    for v in ("appraisal", "fiscal"):
        if v in verticals:
            out.update(VERTICAL_PHRASINGS[v])
    return out


def vertical_table(table: str) -> dict:
    return next(t[table] for t in VERTICAL_PHRASINGS.values() if table in t)
