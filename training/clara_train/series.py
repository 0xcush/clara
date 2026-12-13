"""Series in the governance scope: source, answer conventions and display labels (World Bank and V-Dem).

Labels are ours (en, es, pt); the API leaves several es/pt names empty (WGI in es and pt, GC.* in pt, checked
2026-11-07 on api.worldbank.org/v2/<lang>/indicator/<code>). Cell ids keep the evals namespace `wb:wdi:` for every
series served by API v2, WGI included; the series code names the database, the manifest records each source.
"""

from dataclasses import dataclass

from . import vdem

# A licence is read per series from the API metadata; only this exact value is accepted.
ACCEPTED_LICENCE = "CC BY-4.0"

WDI, WGI, VDEM = "wb-wdi", "wb-wgi", "vdem"
SOURCE_API_ID = {WDI: "2", WGI: "3"}


@dataclass(frozen=True)
class Series:
    source: str
    unit: str
    decimals: int
    # level: percent change and CAGR are meaningful; rate/index: absolute difference only
    kind: str
    label: dict


def _s(source, unit, decimals, kind, en, es, pt):
    return Series(source, unit, decimals, kind, {"en": en, "es": es, "pt": pt})


SERIES = {
    "NY.GDP.PCAP.CD": _s(WDI, "USD", 0, "level", "GDP per capita (current US$)",
                         "PIB per cápita (US$ a precios actuales)", "PIB per capita (US$ correntes)"),
    "SP.POP.TOTL": _s(WDI, "persons", 0, "level", "total population", "población total", "população total"),
    "SP.DYN.LE00.IN": _s(WDI, "years", 2, "rate", "life expectancy at birth (years)",
                         "esperanza de vida al nacer (años)", "expectativa de vida ao nascer (anos)"),
    "SL.UEM.TOTL.ZS": _s(WDI, "percent", 2, "rate", "unemployment (% of labour force, ILO modelled estimate)",
                         "desempleo (% de la población activa, estimación modelada de la OIT)",
                         "desemprego (% da força de trabalho, estimativa modelada da OIT)"),
    "FP.CPI.TOTL.ZG": _s(WDI, "percent", 2, "rate", "consumer price inflation (annual %)",
                         "inflación de precios al consumidor (% anual)", "inflação de preços ao consumidor (% anual)"),
    "SE.XPD.TOTL.GD.ZS": _s(WDI, "percent", 2, "rate", "public spending on education (% of GDP)",
                            "gasto público en educación (% del PIB)", "gasto público com educação (% do PIB)"),
    "SI.POV.GINI": _s(WDI, "index", 1, "rate", "Gini index", "índice de Gini", "índice de Gini"),
    "GC.XPN.TOTL.GD.ZS": _s(WDI, "percent", 2, "rate", "central government expense (% of GDP)",
                            "gasto del gobierno central (% del PIB)", "despesa do governo central (% do PIB)"),
    "GC.DOD.TOTL.GD.ZS": _s(WDI, "percent", 2, "rate", "central government debt (% of GDP)",
                            "deuda del gobierno central (% del PIB)", "dívida do governo central (% do PIB)"),
    "GOV_WGI_GE.EST": _s(WGI, "index", 2, "rate", "government effectiveness (WGI estimate)",
                         "efectividad del gobierno (estimación WGI)", "eficácia do governo (estimativa WGI)"),
    "GOV_WGI_CC.EST": _s(WGI, "index", 2, "rate", "control of corruption (WGI estimate)",
                         "control de la corrupción (estimación WGI)", "controle da corrupção (estimativa WGI)"),
    "GOV_WGI_RL.EST": _s(WGI, "index", 2, "rate", "rule of law (WGI estimate)",
                         "estado de derecho (estimación WGI)", "estado de direito (estimativa WGI)"),
    "GOV_WGI_VA.EST": _s(WGI, "index", 2, "rate", "voice and accountability (WGI estimate)",
                         "voz y rendición de cuentas (estimación WGI)", "voz e responsabilização (estimativa WGI)"),
    "GOV_WGI_PV.EST": _s(WGI, "index", 2, "rate",
                         "political stability and absence of violence (WGI estimate)",
                         "estabilidad política y ausencia de violencia (estimación WGI)",
                         "estabilidade política e ausência de violência (estimativa WGI)"),
    "GOV_WGI_RQ.EST": _s(WGI, "index", 2, "rate", "regulatory quality (WGI estimate)",
                         "calidad regulatoria (estimación WGI)", "qualidade regulatória (estimativa WGI)"),
}

for _code, _ix in vdem.INDICES.items():
    SERIES[_code] = Series(VDEM, "index", 3, "rate", dict(_ix.label))

# Our reading of which way each series improves, used as gap_to_frontier's default frontier and shown by
# resolve_metric. "neutral": no default (population, inflation, the size of the state). V-Dem's from vdem.py.
GOOD_DIRECTION = {
    "NY.GDP.PCAP.CD": "up", "SP.POP.TOTL": "neutral", "SP.DYN.LE00.IN": "up", "SL.UEM.TOTL.ZS": "down",
    "FP.CPI.TOTL.ZG": "neutral", "SE.XPD.TOTL.GD.ZS": "up", "SI.POV.GINI": "down", "GC.XPN.TOTL.GD.ZS": "neutral",
    "GC.DOD.TOTL.GD.ZS": "down", "GOV_WGI_GE.EST": "up", "GOV_WGI_CC.EST": "up", "GOV_WGI_RL.EST": "up",
    "GOV_WGI_VA.EST": "up", "GOV_WGI_PV.EST": "up", "GOV_WGI_RQ.EST": "up",
    **{k: v.good_direction for k, v in vdem.INDICES.items()},
}

# Grammatical gender of the es and pt labels, for articles ("el PIB", "la deuda"; "o PIB", "a dívida").
GENDER = {
    "NY.GDP.PCAP.CD": ("m", "m"), "SP.POP.TOTL": ("f", "f"), "SP.DYN.LE00.IN": ("f", "f"),
    "SL.UEM.TOTL.ZS": ("m", "m"), "FP.CPI.TOTL.ZG": ("f", "f"), "SE.XPD.TOTL.GD.ZS": ("m", "m"),
    "SI.POV.GINI": ("m", "m"), "GC.XPN.TOTL.GD.ZS": ("m", "f"), "GC.DOD.TOTL.GD.ZS": ("f", "f"),
    "GOV_WGI_GE.EST": ("f", "f"), "GOV_WGI_CC.EST": ("m", "m"), "GOV_WGI_RL.EST": ("m", "m"),
    "GOV_WGI_VA.EST": ("f", "f"), "GOV_WGI_PV.EST": ("f", "f"), "GOV_WGI_RQ.EST": ("f", "f"),
    **vdem.GENDER,
}
ARTICLES = {
    "en": {"m": ("the", "The", "of the"), "f": ("the", "The", "of the")},
    "es": {"m": ("el", "El", "del"), "f": ("la", "La", "de la")},
    "pt": {"m": ("o", "O", "do"), "f": ("a", "A", "da")},
}


def articles(series: str, lang: str) -> dict:
    g = "m" if lang == "en" else GENDER[series][0 if lang == "es" else 1]
    art, Art, de_art = ARTICLES[lang][g]
    return {"art": art, "Art": Art, "de_art": de_art}


UNIT_LABEL = {
    "USD": {"en": "US dollars", "es": "dólares", "pt": "dólares"},
    "persons": {"en": "people", "es": "personas", "pt": "pessoas"},
    "years": {"en": "years", "es": "años", "pt": "anos"},
    "percent": {"en": "%", "es": "%", "pt": "%"},
    "index": {"en": "", "es": "", "pt": ""},
}
CHANGE_UNIT = {
    "USD": UNIT_LABEL["USD"],
    "persons": UNIT_LABEL["persons"],
    "years": UNIT_LABEL["years"],
    "percent": {"en": "percentage points", "es": "puntos porcentuales", "pt": "pontos percentuais"},
    "index": {"en": "points", "es": "puntos", "pt": "pontos"},
}
