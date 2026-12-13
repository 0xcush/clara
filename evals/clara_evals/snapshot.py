"""Read a verified snapshot into a cell table keyed by cell id.

A masked view holds out present cells so unanswerable items exist on every series. The raw snapshot and its
manifest stay untouched; everything downstream reads the masked view and its Merkle root.
"""

import json
import random
from collections import Counter
from decimal import Decimal
from pathlib import Path

from clara_receipts import jcs
from clara_receipts import snapshot as rs

from . import manifest as mf
from . import merkle
from .canonical import dumps, sha256_hex
from .series import cell_id, parse_cell_id
from .templates import COUNTRY_PT

# Uniform share (equal count per series): leaves natural sparsity visible by series;
# kept for comparison. Production builds hold out exchangeable lookup slots (build.exchangeable_mask).
DEFAULT_MASKED_SHARE = 0.3
# quota and unbalanced constructions: unanswerables drawn from the mask as this fraction of the budget.
DEFAULT_UNANSWERABLE_MASKED_SHARE = 0.3
# After equalisation, every series' missing rate must lie within this of the target (one cell
# on the smallest listed count, at least 0.01).
DEFAULT_RATE_TOLERANCE = 0.01


class SnapshotError(Exception):
    pass


class Snapshot:
    def __init__(self, manifest_path, verify: bool = True):
        self.manifest_path = Path(manifest_path)
        self.manifest = mf.load(manifest_path)
        if verify:
            errs = mf.verify(self.manifest, manifest_path)
            if errs:
                raise SnapshotError("snapshot does not match manifest:\n  " + "\n  ".join(errs))
        self.base = mf.snapshot_dir(self.manifest, manifest_path)
        self.scope = self.manifest["scope"]
        self.files = {f["path"]: f for f in self.manifest["files"]}
        # None marks a country-year the source lists without a value: the basis of unanswerable items.
        self.cells: dict[str, Decimal | None] = {}
        self.cell_file: dict[str, dict] = {}
        # (chunk id, code-point span) of each cell's record in the receipts tree.
        self.cell_chunk: dict[str, tuple[str, tuple[int, int]]] = {}
        self.indicator: dict[str, dict[str, str]] = {}
        self.country: dict[str, dict[str, str]] = {"pt": dict(COUNTRY_PT)}
        self.mask: list[str] = []
        self.natural_missing: list[str] = []
        self.masked_root: str | None = None
        self.raw_root: str = self.manifest["merkle"]["root"]
        documents = {}
        for path, f in sorted(self.files.items()):
            raw = documents[path] = (self.base / path).read_bytes()
            doc = json.loads(raw, parse_float=Decimal, parse_int=Decimal)
            if f["kind"] == "data":
                self._load_data(doc[1], f, merkle.record_spans(raw))
            elif f["kind"] == "indicator":
                lang = path.split("/")[-2]
                for rec in doc[1]:
                    if rec["name"].strip():
                        self.indicator.setdefault(lang, {})[rec["id"]] = rec["name"].strip()
            elif f["kind"] == "country":
                lang = Path(path).stem
                for rec in doc[1]:
                    if rec["name"].strip():
                        self.country.setdefault(lang, {})[rec["id"]] = rec["name"].strip()
        self.natural_missing = sorted(c for c, v in self.cells.items() if v is None)
        self.tree = rs.Snapshot(merkle.receipts_manifest(documents))
        self.documents = documents

    def _load_data(self, records: list, f: dict, spans: list) -> None:
        countries = set(self.scope["countries"])
        y0, y1 = self.scope["years"]
        if len(spans) != len(records):
            raise SnapshotError(f"{f['path']}: {len(spans)} JCS records != {len(records)} parsed")
        for rec, span in zip(records, spans):
            iso3, year = rec["countryiso3code"], int(rec["date"])
            if iso3 not in countries or not y0 <= year <= y1:
                continue
            cid = cell_id(rec["indicator"]["id"], iso3, year)
            if cid in self.cells:
                raise SnapshotError(f"duplicate cell {cid} in {f['path']}")
            self.cells[cid] = rec["value"]
            self.cell_file[cid] = f
            self.cell_chunk[cid] = (merkle.records_chunk_id(f["path"]), span)

    def value(self, cid: str) -> Decimal | None:
        return self.cells.get(cid)

    def present(self, cid: str) -> bool:
        return self.cells.get(cid) is not None

    def missing_rates(self) -> dict[str, float]:
        """Per series: share of listed country-years without a value."""
        listed, missing = {}, {}
        for cid, v in self.cells.items():
            s = parse_cell_id(cid)[0]
            listed[s] = listed.get(s, 0) + 1
            missing[s] = missing.get(s, 0) + (v is None)
        return {s: missing[s] / listed[s] for s in sorted(listed)}

    def names(self, iso3: str) -> list[str]:
        return [self.country[lang][iso3] for lang in sorted(self.country) if self.country[lang].get(iso3)]

    def root(self) -> str:
        """Merkle root systems and checks verify citations against (masked when masked)."""
        return self.masked_root if self.masked_root is not None else self.raw_root

    def masked(self, mask: list[str]) -> "Snapshot":
        """Held-out view: mask cells have no value and no chunk; tree is over the reduced records."""
        mask_set = set(mask)
        if len(mask_set) != len(mask):
            raise SnapshotError("mask has duplicate cell ids")
        if not mask_set:
            out = Snapshot.__new__(Snapshot)
            out.__dict__.update(self.__dict__)
            out.mask = []
            out.masked_root = self.raw_root
            return out
        for cid in mask_set:
            if cid not in self.cells:
                raise SnapshotError(f"mask cell {cid} is not listed in the snapshot")
            if self.cells[cid] is None:
                raise SnapshotError(f"mask cell {cid} is already missing; mask only present cells")
            if cid not in self.cell_file:
                raise SnapshotError(f"mask cell {cid} has no source file")

        documents: dict[str, bytes] = {}
        for path, f in sorted(self.files.items()):
            raw = self.documents[path]
            if f["kind"] != "data":
                documents[path] = raw
                continue
            page, records = jcs.loads(raw)
            kept = []
            for rec in records:
                cid = cell_id(rec["indicator"]["id"], rec["countryiso3code"], int(rec["date"]))
                if cid not in mask_set:
                    kept.append(rec)
            documents[path] = jcs.dumps([page, kept])

        out = Snapshot.__new__(Snapshot)
        out.manifest_path = self.manifest_path
        out.manifest = self.manifest
        out.base = self.base
        out.scope = self.scope
        out.files = self.files
        out.indicator = self.indicator
        out.country = self.country
        out.documents = documents
        out.mask = sorted(mask_set)
        out.natural_missing = list(self.natural_missing)
        out.raw_root = self.raw_root
        out.cells = {}
        out.cell_file = {}
        out.cell_chunk = {}
        for path, f in sorted(out.files.items()):
            if f["kind"] != "data":
                continue
            raw = documents[path]
            doc = json.loads(raw, parse_float=Decimal, parse_int=Decimal)
            out._load_data(doc[1], f, merkle.record_spans(raw))
        for cid in out.mask:
            out.cells[cid] = None
            out.cell_file[cid] = self.cell_file[cid]
        out.tree = rs.Snapshot(merkle.receipts_manifest(documents))
        out.masked_root = out.tree.manifest["root"]
        return out


def listed_per_series(snap: Snapshot) -> dict[str, int]:
    return dict(Counter(parse_cell_id(c)[0] for c in snap.cells))


def missing_per_series(snap: Snapshot) -> dict[str, int]:
    return dict(Counter(parse_cell_id(c)[0] for c, v in snap.cells.items() if v is None))


def present_per_series(snap: Snapshot) -> dict[str, int]:
    return dict(Counter(parse_cell_id(c)[0] for c, v in snap.cells.items() if v is not None))


def rate_tolerance(snap: Snapshot, floor: float = DEFAULT_RATE_TOLERANCE) -> float:
    listed = listed_per_series(snap)
    return max(floor, 1 / min(listed.values()))


def mask_per_series(snap: Snapshot, share: float) -> int:
    """Equal count of present cells held out per series from `share` of the smallest listed count."""
    if share <= 0:
        return 0
    listed = listed_per_series(snap)
    present = present_per_series(snap)
    n = int(share * min(listed.values()))
    return max(0, min(n, min(present.values())))


def select_mask_uniform(snap: Snapshot, seed: int, share: float = DEFAULT_MASKED_SHARE) -> list[str]:
    """Deterministic uniform mask: equal count per series (leaves natural sparsity visible by series)."""
    k = mask_per_series(snap, share)
    if k == 0:
        return []
    by_series: dict[str, list[str]] = {}
    for cid, v in snap.cells.items():
        if v is not None:
            by_series.setdefault(parse_cell_id(cid)[0], []).append(cid)
    rng = random.Random(f"{seed}:mask")
    out: list[str] = []
    for s in sorted(by_series):
        pool = sorted(by_series[s])
        out.extend(rng.sample(pool, k))
    return sorted(out)


# Backward-compatible name used by older call sites / leaky tests.
select_mask = select_mask_uniform


def select_mask_equalised(snap: Snapshot, seed: int,
                          tolerance: float | None = None) -> tuple[list[str], dict]:
    """Hold out more cells in dense series so every series reaches the same missing rate (max natural).

    Returns (sorted cell ids, meta with target_rate, tolerance, counts per series, achieved rates).
    """
    listed = listed_per_series(snap)
    missing_counts = missing_per_series(snap)
    missing = {s: missing_counts.get(s, 0) for s in listed}
    present = {s: [] for s in listed}
    for cid, v in snap.cells.items():
        if v is not None:
            present[parse_cell_id(cid)[0]].append(cid)
    for s in present:
        present[s] = sorted(present[s])
    natural_rates = {s: missing[s] / listed[s] for s in listed}
    target = max(natural_rates.values())
    tol = rate_tolerance(snap) if tolerance is None else tolerance
    rng = random.Random(f"{seed}:mask:equalised")
    counts: dict[str, int] = {}
    out: list[str] = []
    for s in sorted(listed):
        # Smallest integer missing count with rate >= target - tol, and <= target + tol when possible.
        want_missing = min(listed[s], max(missing[s], round(target * listed[s])))
        # Nudge so the achieved rate stays inside [target - tol, target + tol].
        while want_missing < listed[s] and want_missing / listed[s] < target - tol:
            want_missing += 1
        while want_missing > missing[s] and want_missing / listed[s] > target + tol:
            want_missing -= 1
        k = max(0, min(want_missing - missing[s], len(present[s])))
        counts[s] = k
        if k:
            out.extend(rng.sample(present[s], k))
    cells = sorted(out)
    # Achieved rates on the masked view (natural missing + held out).
    achieved = {s: (missing[s] + counts[s]) / listed[s] for s in sorted(listed)}
    spread = max(achieved.values()) - min(achieved.values())
    if spread > tol + 1e-12:
        raise SnapshotError(
            f"equalised mask rates spread {spread:.6f} exceeds tolerance {tol:.6f}: {achieved}"
        )
    meta = {
        "mode": "equalised",
        "target_rate": target,
        "tolerance": tol,
        "counts": counts,
        "achieved_rates": achieved,
        "natural_rates": natural_rates,
    }
    return cells, meta


def mask_document(seed: int, cells: list[str], *, mode: str = "equalised",
                  share: float | None = None, per_series: int | dict | None = None,
                  target_rate: float | None = None, tolerance: float | None = None,
                  counts: dict | None = None, achieved_rates: dict | None = None,
                  natural_rates: dict | None = None, slots: dict | None = None) -> dict:
    doc = {"seed": seed, "mode": mode, "cells": list(cells)}
    if mode == "exchangeable":
        # slots: {slice: [answerable, held out]}; counts: held-out cells per series (no quota: they vary).
        doc["slots"] = dict(slots or {})
        doc["counts"] = dict(counts or {})
    elif mode == "uniform":
        doc["masked_share"] = share
        doc["per_series"] = per_series
    else:
        doc["target_rate"] = target_rate
        doc["tolerance"] = tolerance
        doc["counts"] = dict(counts or {})
        doc["achieved_rates"] = dict(achieved_rates or {})
        if natural_rates is not None:
            doc["natural_rates"] = dict(natural_rates)
        # Convenience: total held out and the (possibly varying) per-series counts.
        doc["per_series"] = dict(counts or {})
    return doc


def mask_bytes(doc: dict) -> bytes:
    return dumps(doc).encode("utf-8")


def mask_sha256(doc: dict) -> str:
    return sha256_hex(mask_bytes(doc))


def write_mask(path: Path, doc: dict) -> bytes:
    data = mask_bytes(doc)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data + b"\n")
    return data


def load_mask(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_mask(bench_path, mask_arg=None) -> Path | None:
    if mask_arg:
        return Path(mask_arg)
    beside = Path(bench_path).parent / "mask.json"
    return beside if beside.is_file() else None


def load_bench_snapshot(bench_path, manifest_arg=None, mask_arg=None, verify: bool = True) -> Snapshot:
    """Snapshot the bench was built against: masked view when mask.json is present."""
    raw = Snapshot(resolve_manifest(bench_path, manifest_arg), verify=verify)
    mpath = resolve_mask(bench_path, mask_arg)
    if mpath is None:
        return raw
    return raw.masked(load_mask(mpath)["cells"])


def resolve_manifest(bench_path, manifest_arg=None) -> Path:
    """--manifest if given, else manifest.json beside the bench, else the committed source manifest."""
    if manifest_arg:
        return Path(manifest_arg)
    beside = Path(bench_path).parent / "manifest.json"
    if beside.is_file():
        return beside
    return Path(__file__).resolve().parent.parent / "sources" / "manifest.json"
