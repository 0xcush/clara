"""The metric registry behind `resolve_metric`: words -> a series id of our snapshot.

Built from our series metadata (labels in en/es/pt, unit, source) plus, where a series is the same one Futuros
tracks, that registry entry's three labels as extra match terms and its `good_direction`. The Futuros entries come
from `sources/futuros_metrics.json`, extracted by `python -m clara_train.registry extract` from Futuros's
`public/data/metrics/registry.json`; only labels, unit and direction of matched entries are kept (no definitions,
no narrative). A series matches an entry when the entry's `wb_code` or `citation_prefix` names the same World Bank
code, or, for V-Dem, the entry names the same V-Dem index and V-Dem as its source (FUTUROS_MATCH).

Matching is deterministic: query and terms are lower-cased, accent-folded and split into words; parenthesised unit
qualifiers ("(% of GDP)") and generic words are dropped. A query word hits a term word when they are equal or share
their first five letters (desempleo/desemprego, corrupción/corruption). An entry scores the number of query words
that hit it; every entry at the best positive score is returned, so a query that two series answer equally well
("corrupción": WGI control of corruption and V-Dem political corruption) comes back with both and the caller has
to ask which one. No hit: `not_tracked`.
"""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

from .series import GOOD_DIRECTION, SERIES

EXTRACT_PATH = Path(__file__).resolve().parent.parent / "sources" / "futuros_metrics.json"
STEM = 5
MAX_MATCHES = 5

# Our series -> Futuros registry id, with the field that shows they are the same series.
FUTUROS_MATCH = {
    "NY.GDP.PCAP.CD": ("ny_gdp_pcap_cd", "wb_code"),
    "SP.DYN.LE00.IN": ("sp_dyn_le00_in", "wb_code"),
    "SE.XPD.TOTL.GD.ZS": ("se_xpd_totl_gd_zs", "wb_code"),
    "SL.UEM.TOTL.ZS": ("sl_uem_totl_zs", "citation_prefix"),
    "SI.POV.GINI": ("si_pov_gini", "citation_prefix"),
    "GOV_WGI_GE.EST": ("ge_est", "wb_code"),
    "GOV_WGI_CC.EST": ("cc_est", "wb_code"),
    "GOV_WGI_RL.EST": ("rl_est", "wb_code"),
    "GOV_WGI_VA.EST": ("va_est", "wb_code"),
    "GOV_WGI_PV.EST": ("pv_est", "wb_code"),
    "GOV_WGI_RQ.EST": ("rq_est", "wb_code"),
    "v2x_polyarchy": ("vdem_electoral_democracy", "vdem"),
    "v2x_libdem": ("vdem_liberal_democracy", "vdem"),
    "v2x_rule": ("vdem_rule_of_law", "vdem"),
    "v2x_corr": ("owid_corruption_vdem", "vdem"),
}
KEEP_FIELDS = ("id", "label", "label_en", "label_pt", "unit", "good_direction", "source", "citation_prefix",
               "wb_code")

# Words people use that no label carries. Ours, by hand; accent-folded on use.
ALIASES = {
    "NY.GDP.PCAP.CD": ["PBI per cápita", "ingreso per cápita", "income per capita", "renda per capita"],
    "SP.POP.TOTL": ["habitantes", "inhabitants"],
    "SP.DYN.LE00.IN": ["longevidad", "longevity", "longevidade"],
    "SL.UEM.TOTL.ZS": ["desocupación", "jobless", "desocupação"],
    "FP.CPI.TOTL.ZG": ["IPC", "CPI", "IPCA", "precios", "prices", "preços"],
    "SI.POV.GINI": ["desigualdad", "inequality", "desigualdade"],
    "GC.DOD.TOTL.GD.ZS": ["endeudamiento", "indebtedness", "endividamento"],
    "v2x_polyarchy": ["poliarquía", "polyarchy", "poliarquia"],
}

# Words that carry no metric meaning on their own (accent-folded).
STOP = frozenset("""
a al and as at by con da das de del do dos e el em en es et for from in la las los na no o of on or os para por
the to um uma un una y
what which how is was are were cual cuales como que qual quais foi fue es ser
dato datos dado dados data figure cifra valor value values numero number
indice index indicador indicator indicadores indicators tasa taxa rate total estimacion estimate estimativa
wgi vdem v dem current actuales correntes precios us usd
resumen summary resumo panorama overview general geral
pais country paises countries region regiao latin america latina caribe caribbean
""".split())


def fold(text: str) -> str:
    t = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in t if not unicodedata.combining(ch))


def words(text: str) -> list[str]:
    t = re.sub(r"\([^)]*\)", " ", fold(text))
    return [w for w in re.findall(r"[a-z0-9]+", t) if w not in STOP]


def hit(q: str, t: str) -> bool:
    return q == t or (len(q) >= STEM and len(t) >= STEM and q[:STEM] == t[:STEM])


def extract(registry_path: Path) -> dict:
    """The committed extract: matched Futuros entries, their match evidence checked."""
    raw = Path(registry_path).read_bytes()
    reg = json.loads(raw)
    by_id = {m["id"]: m for m in reg["metrics"]}
    out = {}
    for series, (fid, field) in sorted(FUTUROS_MATCH.items()):
        m = by_id.get(fid)
        if m is None:
            raise ValueError(f"{fid}: not in the Futuros registry")
        code = series.replace("GOV_WGI_", "")
        if field == "wb_code" and m.get("wb_code") != code:
            raise ValueError(f"{fid}: wb_code {m.get('wb_code')!r} is not {code}")
        if field == "citation_prefix" and m.get("citation_prefix") != "wb-" + series.lower().replace(".", "-"):
            raise ValueError(f"{fid}: citation_prefix {m.get('citation_prefix')!r} does not name {series}")
        if field == "vdem" and "V-Dem" not in (m.get("source") or ""):
            raise ValueError(f"{fid}: source {m.get('source')!r} is not V-Dem")
        out[series] = dict({k: m[k] for k in KEEP_FIELDS if m.get(k) is not None}, matched_by=field)
    return {"source": "futuros public/data/metrics/registry.json", "registry_sha256": hashlib.sha256(raw).hexdigest(),
            "registry_generated_at": reg.get("generated_at"), "registry_metrics": len(reg["metrics"]),
            "generator": "training/clara_train/registry.py", "matches": out}


def load_extract(path: Path = EXTRACT_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Registry:
    def __init__(self, series: list[str], extract_doc: dict | None = None):
        doc = load_extract() if extract_doc is None else extract_doc
        fut = doc["matches"]
        self.entries = {}
        for s in series:
            spec = SERIES[s]
            terms = [spec.label[lang] for lang in ("en", "es", "pt")] + ALIASES.get(s, [])
            f = fut.get(s)
            if f is not None:
                terms += [f[k] for k in ("label", "label_en", "label_pt") if f.get(k)]
            direction = (f or {}).get("good_direction") or GOOD_DIRECTION[s]
            self.entries[s] = {"terms": sorted({w for t in terms for w in words(t)}),
                               "good_direction": direction, "futuros_id": (f or {}).get("id")}
        self.series = list(series)

    def good_direction(self, series: str) -> str:
        return self.entries[series]["good_direction"]

    def scores(self, query: str) -> dict[str, int]:
        qs = sorted(set(words(query)))
        out = {}
        for s in self.series:
            terms = self.entries[s]["terms"]
            out[s] = sum(any(hit(q, t) for t in terms) for q in qs)
        return out

    def resolve(self, query: str) -> list[str]:
        """Series at the best positive score, in scope order; empty when nothing matches."""
        sc = self.scores(query)
        best = max(sc.values(), default=0)
        if best <= 0:
            return []
        return [s for s in self.series if sc[s] == best][:MAX_MATCHES]

    def record(self) -> dict:
        return {s: {"terms": e["terms"], "good_direction": e["good_direction"], "futuros_id": e["futuros_id"]}
                for s, e in self.entries.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="write sources/futuros_metrics.json from a Futuros registry.json")
    e.add_argument("--futuros-registry", type=Path, required=True)
    e.add_argument("--out", type=Path, default=EXTRACT_PATH)
    args = ap.parse_args(argv)
    doc = extract(args.futuros_registry)
    args.out.write_text(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(doc['matches'])} matched entries, registry sha256 {doc['registry_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
