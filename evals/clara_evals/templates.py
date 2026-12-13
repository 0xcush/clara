"""Question templates, written by hand. Every item is one of these filled with snapshot values only.

Unanswerable items reuse the lookup wording so phrasing never reveals the gold behaviour.
"""

LANGS = ("en", "es", "pt")

ROUNDING = {
    "en": ("rounded to the nearest whole number", "rounded to 1 decimal place", "rounded to {d} decimal places"),
    "es": ("redondeado al número entero más cercano", "redondeado a 1 decimal", "redondeado a {d} decimales"),
    "pt": ("arredondado para o número inteiro mais próximo", "arredondado para 1 casa decimal",
           "arredondado para {d} casas decimais"),
}

TEMPLATES = {
    "lookup": {
        "en": 'What was the value of the World Bank indicator "{ind}" for {c} in {y}? Give the value {rnd}.',
        "es": '¿Cuál fue el valor del indicador del Banco Mundial "{ind}" para {c} en {y}? Indique el valor {rnd}.',
        "pt": 'Qual foi o valor do indicador do Banco Mundial "{ind}" para {c} em {y}? Informe o valor {rnd}.',
    },
    "comparison": {
        "en": 'According to the World Bank indicator "{ind}", which country had the higher value in {y}: {c1} or {c2}?',
        "es": 'Según el indicador del Banco Mundial "{ind}", ¿qué país tuvo el valor más alto en {y}: {c1} o {c2}?',
        "pt": 'Segundo o indicador do Banco Mundial "{ind}", qual país teve o valor mais alto em {y}: {c1} ou {c2}?',
    },
    "change.difference": {
        "en": 'By how much did the World Bank indicator "{ind}" for {c} change from {y1} to {y2}? '
              'Give the {y2} value minus the {y1} value, {rnd}.',
        "es": '¿Cuánto cambió el indicador del Banco Mundial "{ind}" para {c} entre {y1} y {y2}? '
              'Indique el valor de {y2} menos el de {y1}, {rnd}.',
        "pt": 'Quanto variou o indicador do Banco Mundial "{ind}" para {c} entre {y1} e {y2}? '
              'Informe o valor de {y2} menos o de {y1}, {rnd}.',
    },
    "change.growth": {
        "en": 'By what percentage did the World Bank indicator "{ind}" for {c} change from {y1} to {y2}? '
              'Give (value {y2} - value {y1}) / value {y1} x 100, {rnd}.',
        "es": '¿En qué porcentaje cambió el indicador del Banco Mundial "{ind}" para {c} entre {y1} y {y2}? '
              'Indique (valor {y2} - valor {y1}) / valor {y1} x 100, {rnd}.',
        "pt": 'Em que porcentagem variou o indicador do Banco Mundial "{ind}" para {c} entre {y1} e {y2}? '
              'Informe (valor {y2} - valor {y1}) / valor {y1} x 100, {rnd}.',
    },
    "ranking": {
        "en": 'Rank {c1}, {c2} and {c3} from highest to lowest by the World Bank indicator "{ind}" in {y}.',
        "es": 'Ordene {c1}, {c2} y {c3} de mayor a menor según el indicador del Banco Mundial "{ind}" en {y}.',
        "pt": 'Ordene {c1}, {c2} e {c3} do maior para o menor segundo o indicador do Banco Mundial "{ind}" em {y}.',
    },
}
TEMPLATES["unanswerable"] = TEMPLATES["lookup"]

# The World Bank API returns empty Portuguese country names (checked 2026-10-30 on
# api.worldbank.org/v2/pt/country), so Portuguese names are this fixed lexicon; en and es come from the snapshot.
COUNTRY_PT = {
    "ATG": "Antígua e Barbuda", "ARG": "Argentina", "BHS": "Bahamas", "BRB": "Barbados", "BLZ": "Belize",
    "BOL": "Bolívia", "BRA": "Brasil", "CHL": "Chile", "COL": "Colômbia", "CRI": "Costa Rica", "CUB": "Cuba",
    "DMA": "Dominica", "DOM": "República Dominicana", "ECU": "Equador", "SLV": "El Salvador", "GRD": "Granada",
    "GTM": "Guatemala", "GUY": "Guiana", "HTI": "Haiti", "HND": "Honduras", "JAM": "Jamaica", "MEX": "México",
    "NIC": "Nicarágua", "PAN": "Panamá", "PRY": "Paraguai", "PER": "Peru", "KNA": "São Cristóvão e Névis",
    "LCA": "Santa Lúcia", "VCT": "São Vicente e Granadinas", "SUR": "Suriname", "TTO": "Trinidad e Tobago",
    "URY": "Uruguai", "VEN": "Venezuela",
}


def rounding_phrase(lang: str, decimals: int) -> str:
    whole, one, places = ROUNDING[lang]
    return whole if decimals == 0 else one if decimals == 1 else places.format(d=decimals)


def render(kind: str, lang: str, **slots) -> str:
    return TEMPLATES[kind][lang].format(**slots)
