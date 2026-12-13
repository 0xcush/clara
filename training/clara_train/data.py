"""The governance snapshot as the tools see it: the evals Snapshot, licence-checked, with a seeded held-out view,
and optionally the V-Dem indices (vdem.py) beside it.

Held-out cells (the training mask) lose their value and their chunk, exactly as the bench's masked view does, so a
masked cell and a natural gap return the same `missing` result and no receipt can prove either. Citations prove
against the masked root of their source: `root` for World Bank cells, `vdem_root` for V-Dem cells.
"""

import random
from decimal import Decimal

from clara_evals.snapshot import Snapshot

from . import vdem as vd
from .cells import VDEM_PREFIX, cell_id, parse_cell
from .registry import Registry
from .series import ACCEPTED_LICENCE, SERIES

SOURCES = ("wb", "vdem")
# Licence each source must carry, as its records state it, and the SPDX id items record.
SOURCE_LICENCE = {"wb": ACCEPTED_LICENCE, "vdem": vd.ACCEPTED_LICENCE}
SOURCE_SPDX = {"wb": "CC-BY-4.0", "vdem": vd.SPDX}

DEFAULT_MASK_RATE = 0.04


class LicenceError(Exception):
    pass


def licence_problems(manifest: dict) -> list[str]:
    recs = manifest.get("series_licences") or {}
    out = []
    for s in manifest["scope"]["series"]:
        rec = recs.get(s)
        if rec is None:
            out.append(f"{s}: no licence record in the manifest")
        elif rec.get("licence_type") != ACCEPTED_LICENCE:
            out.append(f"{s}: licence {rec.get('licence_type')!r} is not {ACCEPTED_LICENCE}")
        elif not rec.get("read_at"):
            out.append(f"{s}: licence record has no read date")
    return out


def select_mask(raw: Snapshot, seed: int, rate: float = DEFAULT_MASK_RATE,
                exclude: frozenset = frozenset()) -> list[str]:
    """Seeded held-out cells: an independent draw per present cell, so no series is favoured."""
    rng = random.Random(f"{seed}:train-mask")
    out = []
    for cid in sorted(raw.cells):
        if raw.cells[cid] is None or cid in exclude:
            continue
        if rng.random() < rate:
            out.append(cid)
    return out


def parse_sources(text: str) -> tuple[str, ...]:
    got = tuple(s.strip() for s in text.split(",") if s.strip())
    if not got or "wb" not in got or any(s not in SOURCES for s in got) or len(set(got)) != len(got):
        raise ValueError(f"--sources must be wb or wb,vdem, got {text!r}")
    return tuple(s for s in SOURCES if s in got)


class GovSnapshot:
    def __init__(self, manifest_path, seed: int, mask_rate: float = DEFAULT_MASK_RATE, verify: bool = True,
                 vdem_manifest=None):
        self.raw = Snapshot(manifest_path, verify=verify)
        problems = licence_problems(self.raw.manifest)
        if problems:
            raise LicenceError("; ".join(problems))
        unknown = [s for s in self.raw.scope["series"] if s not in SERIES]
        if unknown:
            raise LicenceError(f"series without conventions: {unknown}")
        self.mask = select_mask(self.raw, seed, mask_rate)
        self.view = self.raw.masked(self.mask)
        self.scope = self.raw.scope
        self.countries = list(self.scope["countries"])
        self.series = list(self.scope["series"])
        self.years = tuple(self.scope["years"])
        self.licences = self.raw.manifest["series_licences"]
        self.root = self.view.root()
        self.raw_root = self.raw.raw_root
        self.wb_series = list(self.series)
        self.vdem = None
        if vdem_manifest is not None:
            self.vdem = vd.VdemSnapshot(vdem_manifest, seed, mask_rate)
            if tuple(self.vdem.years) != self.years:
                raise LicenceError(f"V-Dem years {self.vdem.years} differ from the snapshot's {self.years}")
            self.series += [s for s in self.vdem.series if s not in self.series]
            self.licences = dict(self.licences, **self.vdem.licences)
            self.mask = self.mask + self.vdem.mask
        self.registry = Registry(self.series)
        self.sources = ("wb", "vdem") if self.vdem is not None else ("wb",)
        self.vdem_root = None if self.vdem is None else self.vdem.root
        self.vdem_raw_root = None if self.vdem is None else self.vdem.raw_root
        self.mask_set = frozenset(self.mask)
        self._leaf: dict[str, str] = {}

    def _cells(self, cid: str) -> dict:
        if cid.startswith(VDEM_PREFIX):
            return self.vdem.cells if self.vdem is not None else {}
        return self.view.cells

    def cell(self, cid: str) -> Decimal | None:
        return self._cells(cid).get(cid)

    def value(self, series: str, country: str, year: int) -> Decimal | None:
        return self.cell(cell_id(series, country, year))

    def listed(self, cid: str) -> bool:
        return cid in self._cells(cid)

    def present(self, cid: str) -> bool:
        return self.cell(cid) is not None

    def interval(self, cid: str) -> tuple[str, str] | None:
        """V-Dem's codelow / codehigh for a present V-Dem cell, else None."""
        if self.vdem is None or not cid.startswith(VDEM_PREFIX):
            return None
        return self.vdem.intervals.get(cid)

    def leaf_hash(self, chunk_id: str) -> str:
        if chunk_id not in self._leaf:
            self._leaf[chunk_id] = self.view.tree.leaf(chunk_id)[1]["leaf_hash"]
        return self._leaf[chunk_id]

    def cite(self, cid: str) -> dict:
        if cid.startswith(VDEM_PREFIX):
            return self.vdem.cite(cid)
        chunk, span = self.view.cell_chunk[cid]
        return {"id": cid, "chunk": chunk, "span": list(span), "leaf_hash": self.leaf_hash(chunk)}

    def all_cells(self) -> dict:
        if self.vdem is None:
            return self.view.cells
        return {**self.view.cells, **self.vdem.cells}

    def present_cells(self, series: str | None = None) -> list[str]:
        out = [c for c, v in self.all_cells().items() if v is not None]
        if series is not None:
            out = [c for c in out if parse_cell(c)[0] == series]
        return sorted(out)

    def missing_cells(self) -> list[str]:
        """Listed without a value in the view: natural gaps and held-out cells alike."""
        return sorted(c for c, v in self.all_cells().items() if v is None)

    def series_cells(self, series: str, country: str) -> list[tuple[int, Decimal | None]]:
        """(year, value) of every listed cell of one series and country in the scope's years, in year order."""
        cells = self._cells(cell_id(series, country, self.years[0]))
        out = []
        for y in range(self.years[0], self.years[1] + 1):
            cid = cell_id(series, country, y)
            if cid in cells:
                out.append((y, cells[cid]))
        return out

    def country_name(self, iso3: str, lang: str) -> str:
        return self.view.country[lang][iso3]

    def licence_of(self, cid: str) -> str | None:
        rec = self.licences.get(parse_cell(cid)[0])
        return rec and rec.get("licence_type")

    def roots(self) -> dict:
        out = {"snapshot_root": self.root, "raw_root": self.raw_root}
        if self.vdem is not None:
            out.update(vdem_root=self.vdem_root, vdem_raw_root=self.vdem_raw_root)
        return out
