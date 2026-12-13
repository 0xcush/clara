"""V-Dem v16 country-year core indices: extraction from the published RData, manifest, and the masked view.

Distribution: the V-Dem Institute's `vdemdata` R package, version 16.0 ("v16 release" commit), file `data/vdem.RData`,
the full country-year data set. The download form on v-dem.net asks for an email address, so the pinned package
file is used instead; its sha256 is fixed below. The data are CC BY-SA 4.0 ("any derivative products are distributed
under the same license terms", https://www.v-dem.net/data/the-v-dem-dataset/, read 2026-11-08): every item and file
built from them carries that licence, separately from the World Bank's CC BY 4.0.

The snapshot holds the archive and one derived JSON document, `[meta, records]`, one record per (variable, country,
year) with the point estimate and V-Dem's `codelow` / `codehigh` interval as decimal strings (the archive's doubles
printed shortest-round-trip; V-Dem publishes three decimals). The receipts tree is over the derived document, so a
V-Dem citation is `{id, chunk, span, leaf_hash}` like a World Bank one. A seeded share of present cells is held out
exactly as for the World Bank snapshot: the record leaves the document and the tree is rebuilt.
"""

import json
import random
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from clara_evals import merkle
from clara_evals.canonical import sha256_hex
from clara_receipts import jcs
from clara_receipts import snapshot as rs

from . import rdata

NAMESPACE = "vdem:v16"
SOURCE = "vdem"
ACCEPTED_LICENCE = "CC BY-SA 4.0"
SPDX = "CC-BY-SA-4.0"
VERSION = "v16"
GENERATOR = "training/clara_train/vdem.py"
ARCHIVE_COMMIT = "f4dd26922e658442524dfd954bf14f7ebe622d5d"
ARCHIVE_URL = f"https://raw.githubusercontent.com/vdeminstitute/vdemdata/{ARCHIVE_COMMIT}/data/vdem.RData"
ARCHIVE_SHA256 = "39b412d39a061c18f20c98e4ad4d6355b05a0441df31be4ee9aec420dc3d95ea"
ARCHIVE_PATH = "vdem/raw/vdem.RData"
DATA_PATH = "vdem/data/v16.json"
LICENCE_PAGE = "https://www.v-dem.net/data/the-v-dem-dataset/"
CITATION = ("Coppedge, Michael, John Gerring, Carl Henrik Knutsen, Staffan I. Lindberg, Jan Teorell, David Altman, "
            "Fabio Angiolillo, Michael Bernhard, Agnes Cornell, M. Steven Fish, Linnea Fox, Lisa Gastaldi, Haakon "
            "Gjerløw, Adam Glynn, Ana Good God, Allen Hicken, Katrin Kinzelbach, Joshua Krusell, Kyle L. Marquardt, "
            "Kelly McMann, Valeriya Mechkova, Juraj Medzihorsky, Anja Neundorf, Pamela Paxton, Daniel Pemstein, "
            "Josefine Pernes, Johannes von Römer, Brigitte Seim, Rachel Sigman, Svend-Erik Skaaning, Jeffrey Staton, "
            "Aksel Sundström, Marcus Tannenberg, Eitan Tzelgov, Yi-ting Wang, Tore Wig, Steven Wilson and Daniel "
            "Ziblatt. 2026. \"V-Dem Country-Year Dataset v16\" Varieties of Democracy (V-Dem) Project. "
            "https://doi.org/10.23696/vdemds26")
SOURCE_RECORD = {
    "publisher": "V-Dem Institute, University of Gothenburg",
    "dataset": "V-Dem Country-Year Dataset v16",
    "distribution": f"vdemdata R package 16.0, data/vdem.RData at commit {ARCHIVE_COMMIT}",
    "licence_id": SPDX,
    "licence_name": "Creative Commons Attribution-ShareAlike 4.0 International",
    "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    "licence_stated_at": LICENCE_PAGE,
    "licence_statement": ("The V-Dem Dataset is publicly available and published under a Creative Commons "
                          "Attribution-ShareAlike (CC BY-SA) 4.0 license. This means that anyone is free to use, "
                          "adapt, and share the data, including for commercial purposes, provided that appropriate "
                          "attribution is given and that any derivative products are distributed under the same "
                          "license terms."),
    "licence_verified_on": "2026-11-08",
    "citation": CITATION,
    "doi": "10.23696/vdemds26",
    "attribution": "V-Dem Institute, Varieties of Democracy (V-Dem) Country-Year Dataset v16, CC BY-SA 4.0",
}
DEFAULT_MASK_RATE = 0.04


@dataclass(frozen=True)
class Index:
    label: dict
    good_direction: str


def _i(direction, en, es, pt):
    return Index({"en": en, "es": es, "pt": pt}, direction)


# Labels are ours. v2x_corr runs from less to more corrupt, so lower is better; the other six rise with the quality
# they name (V-Dem codebook v16, https://www.v-dem.net/documents/70/codebook_v16.pdf).
INDICES = {
    "v2x_polyarchy": _i("up", "electoral democracy index (V-Dem)", "índice de democracia electoral (V-Dem)",
                        "índice de democracia eleitoral (V-Dem)"),
    "v2x_libdem": _i("up", "liberal democracy index (V-Dem)", "índice de democracia liberal (V-Dem)",
                     "índice de democracia liberal (V-Dem)"),
    "v2x_partipdem": _i("up", "participatory democracy index (V-Dem)", "índice de democracia participativa (V-Dem)",
                        "índice de democracia participativa (V-Dem)"),
    "v2x_delibdem": _i("up", "deliberative democracy index (V-Dem)", "índice de democracia deliberativa (V-Dem)",
                       "índice de democracia deliberativa (V-Dem)"),
    "v2x_egaldem": _i("up", "egalitarian democracy index (V-Dem)", "índice de democracia igualitaria (V-Dem)",
                      "índice de democracia igualitária (V-Dem)"),
    "v2x_rule": _i("up", "rule of law index (V-Dem)", "índice de estado de derecho (V-Dem)",
                   "índice de estado de direito (V-Dem)"),
    "v2x_corr": _i("down", "political corruption index (V-Dem)", "índice de corrupción política (V-Dem)",
                   "índice de corrupção política (V-Dem)"),
}
GENDER = {s: ("m", "m") for s in INDICES}
SERIES_ORDER = tuple(INDICES)


def is_vdem(series: str) -> bool:
    return series in INDICES


def _dec(x: float) -> str:
    d = Decimal(repr(x))
    s = format(d, "f")
    return "0" if s in ("-0", "-0.0") else s


def extract(archive: Path, countries: list[str], years: tuple[int, int], series=SERIES_ORDER) -> bytes:
    """The derived JSON document for a scope, from the archive; same archive and scope, same bytes."""
    cols = ["country_text_id", "year"] + [f"{v}{s}" for v in series for s in ("", "_codelow", "_codehigh")]
    d = rdata.read_columns(archive, cols)
    scope = set(countries)
    y0, y1 = years
    records, seen = [], set()
    for i, (c, y) in enumerate(zip(d["country_text_id"], d["year"])):
        if c not in scope or y is None or not y0 <= int(y) <= y1:
            continue
        for v in series:
            key = (v, c, int(y))
            if key in seen:
                raise ValueError(f"duplicate V-Dem row {key}")
            seen.add(key)
            val, lo, hi = d[v][i], d[f"{v}_codelow"][i], d[f"{v}_codehigh"][i]
            records.append({"country": c, "year": int(y), "variable": v,
                            "value": None if val is None else _dec(val),
                            "codelow": None if lo is None else _dec(lo),
                            "codehigh": None if hi is None else _dec(hi)})
    records.sort(key=lambda r: (r["variable"], r["country"], r["year"]))
    meta = {"dataset": SOURCE_RECORD["dataset"], "generator": GENERATOR, "variables": list(series),
            "columns": ["value", "codelow", "codehigh"],
            "derived_from": {"path": ARCHIVE_PATH, "url": ARCHIVE_URL, "sha256": ARCHIVE_SHA256},
            "scope": {"countries": sorted(countries), "years": [y0, y1]}}
    return jcs.dumps([meta, records])


def make_manifest(scope: dict, archive_entry: dict, data: bytes, snapshot_dir: str, read_at: str) -> dict:
    doc = jcs.loads(data)
    listed = sorted({r["country"] for r in doc[1]})
    data_entry = {"path": DATA_PATH, "source": SOURCE, "kind": "data", "generator": GENERATOR,
                  "derived_from": ARCHIVE_PATH, "sha256": sha256_hex(data), "bytes": len(data),
                  "media_type": "application/json"}
    return {
        "manifest_version": 1,
        "generator": "training/clara_train/fetch.py",
        "snapshot_dir": snapshot_dir,
        "scope": {"source": SOURCE, "countries": list(scope["countries"]), "series": list(scope["series"]),
                  "years": list(scope["years"])},
        "sources": {SOURCE: SOURCE_RECORD},
        "series_licences": {s: {"source": SOURCE, "licence_type": ACCEPTED_LICENCE,
                                "licence_url": SOURCE_RECORD["licence_url"], "metadata_url": LICENCE_PAGE,
                                "read_at": read_at} for s in scope["series"]},
        "not_covered": sorted(set(scope["countries"]) - set(listed)),
        "merkle": merkle.commitment({DATA_PATH: data}),
        "files": [archive_entry, data_entry],
    }


class VdemError(Exception):
    pass


def licence_problems(manifest: dict) -> list[str]:
    out = []
    src = (manifest.get("sources") or {}).get(SOURCE) or {}
    if src.get("licence_id") != SPDX:
        out.append(f"vdem: source licence {src.get('licence_id')!r} is not {SPDX}")
    recs = manifest.get("series_licences") or {}
    for s in manifest["scope"]["series"]:
        rec = recs.get(s)
        if rec is None:
            out.append(f"{s}: no licence record in the V-Dem manifest")
        elif rec.get("licence_type") != ACCEPTED_LICENCE:
            out.append(f"{s}: licence {rec.get('licence_type')!r} is not {ACCEPTED_LICENCE}")
        elif not rec.get("read_at"):
            out.append(f"{s}: licence record has no read date")
        if s not in INDICES:
            out.append(f"{s}: no conventions in clara_train/vdem.py")
    return out


def cell_id(series: str, country: str, year: int) -> str:
    return f"{NAMESPACE}:{series}:{country}:{year}"


class VdemSnapshot:
    """The derived V-Dem document as cells, with a seeded held-out view and its receipts tree."""

    def __init__(self, manifest_path, seed: int, mask_rate: float = DEFAULT_MASK_RATE, exclude=frozenset()):
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        problems = licence_problems(self.manifest)
        if problems:
            raise VdemError("; ".join(problems))
        base = (self.manifest_path.parent / self.manifest["snapshot_dir"]).resolve()
        entry = next(f for f in self.manifest["files"] if f["kind"] == "data")
        raw = (base / entry["path"]).read_bytes()
        if sha256_hex(raw) != entry["sha256"]:
            raise VdemError(f"{entry['path']}: sha256 does not match the manifest")
        if merkle.commitment({entry["path"]: raw}) != self.manifest["merkle"]:
            raise VdemError("V-Dem merkle commitment does not match the manifest")
        self.raw_root = self.manifest["merkle"]["root"]
        self.scope = self.manifest["scope"]
        self.series = list(self.scope["series"])
        self.years = tuple(self.scope["years"])
        self.licences = self.manifest["series_licences"]
        meta, records = jcs.loads(raw)
        self.meta = meta
        present = sorted(cell_id(r["variable"], r["country"], r["year"]) for r in records if r["value"] is not None)
        rng = random.Random(f"{seed}:train-mask:vdem")
        self.mask = [c for c in present if c not in exclude and rng.random() < mask_rate]
        masked = set(self.mask)
        kept = [r for r in records if cell_id(r["variable"], r["country"], r["year"]) not in masked]
        self.data_path = entry["path"]
        view = jcs.dumps([meta, kept])
        self.tree = rs.Snapshot(merkle.receipts_manifest({self.data_path: view}))
        self.root = self.tree.manifest["root"]
        self.chunk = merkle.records_chunk_id(self.data_path)
        self.leaf = self.tree.leaf(self.chunk)[1]["leaf_hash"]
        self.cells: dict[str, Decimal | None] = {}
        self.intervals: dict[str, tuple[str, str]] = {}
        self.spans: dict[str, tuple[int, int]] = {}
        for rec, span in zip(kept, merkle.record_spans(view)):
            cid = cell_id(rec["variable"], rec["country"], rec["year"])
            self.cells[cid] = None if rec["value"] is None else Decimal(rec["value"])
            if rec["value"] is not None:
                self.spans[cid] = span
                if rec["codelow"] is not None and rec["codehigh"] is not None:
                    self.intervals[cid] = (rec["codelow"], rec["codehigh"])
        for cid in self.mask:
            self.cells[cid] = None
        self.not_covered = tuple(self.manifest.get("not_covered") or ())

    def cite(self, cid: str) -> dict:
        return {"id": cid, "chunk": self.chunk, "span": list(self.spans[cid]), "leaf_hash": self.leaf}
