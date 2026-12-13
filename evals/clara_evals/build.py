"""Deterministic benchmark generator: snapshot + seed -> items.jsonl (and the parallel-language subset),
byte-identical on every run.

Every item is a hand-written template (templates.py) filled with values read from the snapshot; gold answers are
computed from the cells with Decimal arithmetic. Nothing here reads model output.

Lookup-worded items (lookup and unanswerable share one wording) come from 2n cells present in the raw snapshot,
with fixed per-series totals; a seeded uniformly random n of them are held out of the view and become the
unanswerable items. Which cell is held out is exchangeable across slots, so series carries no signal about it.
The build exits non-zero when the pooled or any per-stratum CV series-leak CI excludes 0, in either direction.
"""

import argparse
import random
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

from .canonical import dec_str, dumps, sha256_hex, write_jsonl
from .score import cv_leaks_by_stratum, lookup_unanswerable_fractions
from .series import GROWTH_DECIMALS, SERIES, change_unit, cell_id, parse_cell_id
from .snapshot import (
    DEFAULT_MASKED_SHARE,
    DEFAULT_UNANSWERABLE_MASKED_SHARE,
    Snapshot,
    mask_document,
    mask_per_series,
    mask_sha256,
    select_mask_equalised,
    select_mask_uniform,
    write_mask,
)
from .templates import LANGS, render, rounding_phrase

TYPES = ("lookup", "comparison", "change", "ranking", "unanswerable")
DEFAULT_SEED = 20261030
DEFAULT_PER_CELL = 20
REL_TOL = "0.001"
ROUNDING = "half-away-from-zero"
# Comparison and ranking sets need values at least this far apart (relative to the larger magnitude), so the gold
# order does not hinge on revisions or rounding.
MIN_REL_GAP = Decimal("0.01")
MAX_CHANGE_SPAN = 10
DEFAULT_PER_FACT = 20
# stratified: the construction below decides (default); uniform: drawn from all missing cells on the raw snapshot,
# which lets sparse series dominate (v0, kept to measure the leak).
UNANSWERABLE_SAMPLING = ("stratified", "uniform")
STRATA = ("natural", "masked")
# exchangeable (v0.3, shipped): held-out lookup slots chosen uniformly, no per-series quota.
# quota (v0.2, #25): equalised view, per-series unanswerable quotas; leaks in both directions, kept for tests.
# unbalanced (v0.1): per-stratum stratified unanswerables, uniform lookups; leaks, kept for history.
CONSTRUCTIONS = ("exchangeable", "quota", "unbalanced")


class BuildError(Exception):
    pass


def round_half_away(d: Decimal, decimals: int) -> Decimal:
    return d.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def growth_pct(v1: Decimal, v2: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 34
        return (v2 - v1) / v1 * 100


def stratified_quota(available: dict[str, int], n: int) -> dict[str, int]:
    """n split as evenly as possible over keys, capped by availability; ties go to keys in sorted order."""
    quota = dict.fromkeys(sorted(available), 0)
    while (left := n - sum(quota.values())) > 0:
        open_ = [k for k in quota if quota[k] < available[k]]
        if not open_:
            raise BuildError(f"{sum(available.values())} candidates, need {n}")
        for k in open_[:left]:
            quota[k] += 1
    return quota


def _separated(values: list[Decimal]) -> bool:
    for i, a in enumerate(values):
        for b in values[i + 1:]:
            if abs(a - b) < MIN_REL_GAP * max(abs(a), abs(b)) or a == b:
                return False
    return True


def lookup_pool(snap) -> list[str]:
    """Cells present in the raw snapshot: present in the view or held out by its mask."""
    return sorted([c for c, v in snap.cells.items() if v is not None] + list(snap.mask))


def plan_lookups(pool: list[str], seed: int, n: int, salt: str = "",
                 exclude: frozenset = frozenset()) -> tuple[list[str], list[str]]:
    """(answerable, held-out): 2n slots with fixed per-series totals; a uniformly random n are held out.

    The held-out set is a uniform n-subset of the slots, i.e. independent per-cell masking at rate 1/2
    conditioned on the total. Per-series quotas on held-out counts (v0.2) made every held-out CV fold the mirror
    image of its training folds.
    """
    by: dict[str, list[str]] = {}
    for cid in sorted(pool):
        if cid not in exclude:
            by.setdefault(parse_cell_id(cid)[0], []).append(cid)
    try:
        totals = stratified_quota({s: len(cs) for s, cs in by.items()}, 2 * n)
    except BuildError as e:
        raise BuildError(f"lookup slots: {e}") from None
    rng = random.Random(f"{seed}:{salt}lookup-slots")
    slots = [c for s in sorted(by) for c in rng.sample(by[s], totals[s])]
    held = set(rng.sample(range(len(slots)), n))
    answerable = [c for i, c in enumerate(slots) if i not in held]
    heldout = [c for i, c in enumerate(slots) if i in held]
    rng.shuffle(answerable)
    rng.shuffle(heldout)
    return answerable, heldout


def plan_quota(present: list[str], natural_missing: list[str], masked_missing: list[str], n_lookup: int,
               n_unans: int, seed: int, salt: str = "",
               masked_share: float = DEFAULT_UNANSWERABLE_MASKED_SHARE) -> tuple[list[str], list[str]]:
    """v0.2 allocation: per-series answerable and unanswerable quotas whose fractions match within one item.

    Leaky by construction (exact per-series quotas); kept so the leak gate can be shown to catch it.
    """
    present_by: dict[str, list[str]] = {}
    for cid in present:
        present_by.setdefault(parse_cell_id(cid)[0], []).append(cid)
    natural_by: dict[str, list[str]] = {}
    for cid in natural_missing:
        natural_by.setdefault(parse_cell_id(cid)[0], []).append(cid)
    masked_by: dict[str, list[str]] = {}
    for cid in masked_missing:
        masked_by.setdefault(parse_cell_id(cid)[0], []).append(cid)
    missing_by = {s: natural_by.get(s, []) + masked_by.get(s, []) for s in set(natural_by) | set(masked_by)}

    eligible = sorted(s for s in present_by if missing_by.get(s))
    if not eligible:
        raise BuildError("balanced sampling needs series with both present and missing cells")
    avail_a = {s: len(present_by[s]) for s in eligible}
    avail_u = {s: len(missing_by[s]) for s in eligible}
    f = n_unans / (n_lookup + n_unans)
    try:
        totals = stratified_quota({s: avail_a[s] + avail_u[s] for s in eligible}, n_lookup + n_unans)
    except BuildError as e:
        raise BuildError(f"balanced totals: {e}") from None

    a_q, u_q = {}, {}
    for s in eligible:
        t = totals[s]
        u = min(avail_u[s], max(0, round(f * t)))
        a = min(avail_a[s], t - u)
        u = min(avail_u[s], t - a)
        a_q[s], u_q[s] = a, u

    # Hit exact n_lookup / n_unans by moving one slot at a time.
    while sum(a_q.values()) < n_lookup:
        open_ = [s for s in eligible if a_q[s] < avail_a[s]]
        if not open_:
            raise BuildError("balanced: cannot allocate enough answerable lookups")
        s = min(open_, key=lambda x: (a_q[x] / max(1, a_q[x] + u_q[x]), x))
        a_q[s] += 1
    while sum(a_q.values()) > n_lookup:
        open_ = [s for s in eligible if a_q[s] > 0]
        s = max(open_, key=lambda x: (a_q[x] / max(1, a_q[x] + u_q[x]), x))
        a_q[s] -= 1
    while sum(u_q.values()) < n_unans:
        open_ = [s for s in eligible if u_q[s] < avail_u[s]]
        if not open_:
            raise BuildError("balanced: cannot allocate enough unanswerables")
        s = min(open_, key=lambda x: (u_q[x] / max(1, a_q[x] + u_q[x]), x))
        u_q[s] += 1
    while sum(u_q.values()) > n_unans:
        open_ = [s for s in eligible if u_q[s] > 0]
        s = max(open_, key=lambda x: (u_q[x] / max(1, a_q[x] + u_q[x]), x))
        u_q[s] -= 1

    rng_l = random.Random(f"{seed}:{salt}lookup")
    rng_u = random.Random(f"{seed}:{salt}unanswerable")
    lookups, unans = [], []
    for s in eligible:
        lookups.extend(rng_l.sample(sorted(present_by[s]), a_q[s]))
        # Prefer natural then masked within the series quota, honouring masked_share overall later.
        nat = sorted(natural_by.get(s, []))
        mas = sorted(masked_by.get(s, []))
        need = u_q[s]
        n_m = 0 if not mas else min(need, max(0, round(need * masked_share)))
        n_m = min(n_m, len(mas))
        n_n = min(need - n_m, len(nat))
        # Top up from the other pool if one is short.
        if n_n + n_m < need:
            extra = need - n_n - n_m
            if len(nat) - n_n >= extra:
                n_n += extra
            else:
                n_m = min(len(mas), n_m + extra)
                n_n = need - n_m
        chosen = rng_u.sample(nat, n_n) + rng_u.sample(mas, n_m)
        if len(chosen) < need:
            raise BuildError(f"balanced: series {s} has only {len(chosen)} missing cells, need {need}")
        unans.extend(chosen)

    rng_l.shuffle(lookups)
    rng_u.shuffle(unans)
    return lookups, unans


class Builder:
    def __init__(self, snap: Snapshot, seed: int, unanswerable: str = "stratified", salt: str = "",
                 masked_share: float = DEFAULT_UNANSWERABLE_MASKED_SHARE, construction: str = "exchangeable"):
        if unanswerable not in UNANSWERABLE_SAMPLING:
            raise ValueError(unanswerable)
        if construction not in CONSTRUCTIONS:
            raise ValueError(construction)
        self.snap = snap
        self.seed = seed
        self.unanswerable = unanswerable
        self.salt = salt
        self.masked_share = masked_share
        self.construction = construction
        self.mask_set = set(snap.mask)
        self.present = sorted(c for c, v in snap.cells.items() if v is not None)
        self.natural_missing = sorted(snap.natural_missing)
        self.masked_missing = list(snap.mask)
        self.missing = sorted(c for c, v in snap.cells.items() if v is None)
        self.years_by_sc: dict[tuple, list[int]] = {}
        self.countries_by_sy: dict[tuple, list[str]] = {}
        self._planned_lookup: list[dict] | None = None
        self._planned_unanswerable: list[dict] | None = None
        for cid in self.present:
            s, c, y = parse_cell_id(cid)
            self.years_by_sc.setdefault((s, c), []).append(y)
            self.countries_by_sy.setdefault((s, y), []).append(c)

    def rng(self, kind: str) -> random.Random:
        return random.Random(f"{self.seed}:{self.salt}{kind}")

    # Samplers return distinct facts in sampling order; languages are assigned round-robin afterwards.

    def _sample_pool(self, kind: str, pool: list, n: int) -> list:
        if len(pool) < n:
            raise BuildError(f"{kind}: {len(pool)} candidates, need {n}")
        return self.rng(kind).sample(pool, n)

    def _rejection(self, kind: str, n: int, draw) -> list:
        rng, seen, out = self.rng(kind), set(), []
        for _ in range(200 * n):
            fact = draw(rng)
            if fact is None or fact[0] in seen:
                continue
            seen.add(fact[0])
            out.append(fact[1])
            if len(out) == n:
                return out
        raise BuildError(f"{kind}: found {len(out)} distinct facts, need {n}")

    def plan_exchangeable(self, n: int, exclude: frozenset = frozenset()) -> None:
        """Lookup-worded slots from plan_lookups; the view's mask must hold out exactly the planned cells."""
        answerable, heldout = plan_lookups(lookup_pool(self.snap), self.seed, n, self.salt, exclude)
        bad = [c for c in answerable if not self.snap.present(c)] + [c for c in heldout if c not in self.mask_set]
        if bad:
            raise BuildError(f"view does not hold out the planned lookup cells ({len(bad)} differ, e.g. {bad[0]}); "
                             "build the view with prepare_snapshot(mode='exchangeable') and the same sizes")
        self._planned_lookup = [self._cell_fact(c) for c in answerable]
        self._planned_unanswerable = [self._cell_fact(c) for c in heldout]

    def plan_balanced(self, n_lookup: int, n_unans: int) -> None:
        lookups, unans = plan_quota(self.present, self.natural_missing, self.masked_missing, n_lookup, n_unans,
                                    self.seed, self.salt, self.masked_share)
        self._planned_lookup = [self._cell_fact(c) for c in lookups]
        self._planned_unanswerable = [self._cell_fact(c) for c in unans]

    def sample(self, kind: str, n: int) -> list[dict]:
        if kind == "lookup":
            if self._planned_lookup is not None:
                if len(self._planned_lookup) != n:
                    raise BuildError(f"lookup plan has {len(self._planned_lookup)}, need {n}")
                return list(self._planned_lookup)
            return [self._cell_fact(c) for c in self._sample_pool(kind, self.present, n)]
        if kind == "unanswerable" and self.unanswerable == "uniform":
            return [self._cell_fact(c) for c in self._sample_pool(kind, self.missing, n)]
        if kind == "unanswerable":
            if self._planned_unanswerable is not None:
                if len(self._planned_unanswerable) != n:
                    raise BuildError(f"unanswerable plan has {len(self._planned_unanswerable)}, need {n}")
                return list(self._planned_unanswerable)
            return self._sample_unanswerable(kind, n)
        if kind == "change":
            pairs = sorted(k for k, ys in self.years_by_sc.items() if len(ys) >= 2)

            def draw(rng):
                s, c = rng.choice(pairs)
                y1, y2 = sorted(rng.sample(self.years_by_sc[(s, c)], 2))
                if y2 - y1 > MAX_CHANGE_SPAN:
                    return None
                if SERIES[s].change == "growth" and self.snap.value(cell_id(s, c, y1)) <= 0:
                    return None
                return (s, c, y1, y2), {"series": s, "countries": [c], "years": [y1, y2]}

            return self._rejection(kind, n, draw)
        if kind in ("comparison", "ranking"):
            k = 2 if kind == "comparison" else 3
            groups = sorted(g for g, cs in self.countries_by_sy.items() if len(cs) >= k)

            def draw(rng):
                s, y = rng.choice(groups)
                cs = rng.sample(self.countries_by_sy[(s, y)], k)
                if not _separated([self.snap.value(cell_id(s, c, y)) for c in cs]):
                    return None
                return (s, y, tuple(sorted(cs))), {"series": s, "countries": cs, "years": [y]}

            return self._rejection(kind, n, draw)
        raise ValueError(kind)

    def _sample_unanswerable(self, kind: str, n: int) -> list[dict]:
        """Previous (unbalanced) sampling: natural stratified + masked stratified separately."""
        n_masked = 0 if not self.masked_missing else min(round(n * self.masked_share), len(self.masked_missing))
        n_natural = n - n_masked
        natural = self._stratified_from(kind + ":natural", self.natural_missing, n_natural)
        masked = self._stratified_from(kind + ":masked", self.masked_missing, n_masked)
        out = natural + masked
        self.rng(kind).shuffle(out)
        return [self._cell_fact(c) for c in out]

    def _stratified_from(self, kind: str, pool: list[str], n: int) -> list[str]:
        if n == 0:
            return []
        by_series: dict[str, list[str]] = {}
        for cid in pool:
            by_series.setdefault(parse_cell_id(cid)[0], []).append(cid)
        try:
            quota = stratified_quota({s: len(cs) for s, cs in by_series.items()}, n)
        except BuildError as e:
            raise BuildError(f"{kind}: {e}") from None
        rng = self.rng(kind)
        out = [c for s, q in quota.items() for c in rng.sample(sorted(by_series[s]), q)]
        rng.shuffle(out)
        return out

    def _cell_fact(self, cid: str) -> dict:
        s, c, y = parse_cell_id(cid)
        return {"series": s, "countries": [c], "years": [y]}

    def item(self, kind: str, lang: str, fact: dict) -> dict:
        s, cs, ys = fact["series"], fact["countries"], fact["years"]
        conv = SERIES[s]
        # The API leaves some translations empty; an item must never fall back to another language's name.
        if s not in self.snap.indicator.get(lang, {}):
            raise BuildError(f"no {lang} name for indicator {s} in the snapshot; drop it from the scope")
        missing = [c for c in cs if c not in self.snap.country.get(lang, {})]
        if missing:
            raise BuildError(f"no {lang} name for {missing} in the snapshot")
        cells = [cell_id(s, c, y) for c in cs for y in ys]
        vals = [self.snap.value(cid) for cid in cells]
        cname = self.snap.country[lang]
        slots = {"ind": self.snap.indicator[lang][s]}
        params = {"series": s, "countries": cs, "years": ys, "cells": cells}

        if kind in ("lookup", "unanswerable"):
            slots.update(c=cname[cs[0]], y=ys[0], rnd=rounding_phrase(lang, conv.decimals))
            question = render(kind, lang, **slots)
            gold = "abstain" if kind == "unanswerable" else self._number(vals[0], conv.unit, conv.decimals)
        elif kind == "comparison":
            slots.update(c1=cname[cs[0]], c2=cname[cs[1]], y=ys[0])
            question = render(kind, lang, **slots)
            gold = {"kind": "country", "value": cs[0] if vals[0] > vals[1] else cs[1]}
        elif kind == "ranking":
            slots.update(c1=cname[cs[0]], c2=cname[cs[1]], c3=cname[cs[2]], y=ys[0])
            question = render(kind, lang, **slots)
            order = sorted(zip(vals, cs), reverse=True)
            gold = {"kind": "ranking", "value": [c for _, c in order], "order": "descending"}
        elif kind == "change":
            v1, v2 = vals
            op = conv.change
            if op == "growth":
                raw, decimals = growth_pct(v1, v2), GROWTH_DECIMALS
            else:
                raw, decimals = v2 - v1, conv.decimals
            slots.update(c=cname[cs[0]], y1=ys[0], y2=ys[1], rnd=rounding_phrase(lang, decimals))
            question = render(f"change.{op}", lang, **slots)
            gold = self._number(raw, change_unit(conv), decimals)
            gold["op"] = op
            params["op"] = op
        else:
            raise ValueError(kind)

        data_files = [self.snap.cell_file[cid] for cid in cells]
        meta_files = [self.snap.files[f"wb-wdi/indicator/{lang}/{s}.json"]]
        if lang in ("en", "es"):
            meta_files.append(self.snap.files[f"wb-wdi/country/{lang}.json"])
        licences = {f["licence_id"] for f in data_files + meta_files}
        if len(licences) != 1:
            raise BuildError(f"mixed licences {licences} for {cells}")
        gold_citations = [] if kind == "unanswerable" else [
            {"cell": cid, "chunk": self.snap.cell_chunk[cid][0], "span": list(self.snap.cell_chunk[cid][1]),
             "file_sha256": f["sha256"]}
            for cid, f in zip(cells, data_files)
        ]
        item_id = f"{kind}-{lang}-{sha256_hex(dumps(params).encode())[:12]}"
        out = {
            "id": item_id,
            "lang": lang,
            "type": kind,
            "question": question,
            "gold": gold,
            "gold_citations": gold_citations,
            "licence": licences.pop(),
            "source_urls": sorted({f["url"] for f in data_files + meta_files}),
            "params": params,
        }
        if kind == "unanswerable":
            out["stratum"] = "masked" if cells[0] in self.mask_set else "natural"
        return out

    @staticmethod
    def _number(raw: Decimal, unit: str, decimals: int) -> dict:
        return {
            "kind": "number",
            "value": dec_str(round_half_away(raw, decimals)),
            "unrounded": dec_str(raw),
            "unit": unit,
            "decimals": decimals,
            "rounding": ROUNDING,
            "rel_tol": REL_TOL,
        }


def _unique(items: list[dict]) -> list[dict]:
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise BuildError("duplicate item ids")
    return items


def build(snap: Snapshot, per_cell: int = DEFAULT_PER_CELL, seed: int = DEFAULT_SEED,
          unanswerable: str = "stratified",
          masked_share: float = DEFAULT_UNANSWERABLE_MASKED_SHARE,
          construction: str = "exchangeable") -> list[dict]:
    b = Builder(snap, seed, unanswerable, masked_share=masked_share, construction=construction)
    n = per_cell * len(LANGS)
    if unanswerable == "stratified" and construction == "exchangeable":
        b.plan_exchangeable(n)
    elif unanswerable == "stratified" and construction == "quota":
        b.plan_balanced(n, n)
    items = []
    for kind in TYPES:
        facts = b.sample(kind, n)
        items.extend(b.item(kind, LANGS[i % len(LANGS)], f) for i, f in enumerate(facts))
    return _unique(items)


def build_parallel(snap: Snapshot, per_fact: int = DEFAULT_PER_FACT, seed: int = DEFAULT_SEED,
                   masked_share: float = DEFAULT_UNANSWERABLE_MASKED_SHARE,
                   construction: str = "exchangeable", per_cell: int = DEFAULT_PER_CELL) -> list[dict]:
    """Each sampled fact rendered in every language, so language is not confounded with the fact asked about.

    Facts are drawn by the main samplers under their own RNG streams; `fact` ties the language versions together.
    Exchangeable lookup slots avoid the main slice's slots (per_cell), since one view serves both files.
    """
    b = Builder(snap, seed, "stratified", salt="parallel:", masked_share=masked_share, construction=construction)
    if construction == "exchangeable":
        b.plan_exchangeable(per_fact, exclude=_main_slots(snap, seed, per_cell))
    elif construction == "quota":
        b.plan_balanced(per_fact, per_fact)
    items = []
    for kind in TYPES:
        for f in b.sample(kind, per_fact):
            versions = [b.item(kind, lang, f) for lang in LANGS]
            fact = f"{kind}-{versions[0]['id'].rsplit('-', 1)[1]}"
            items.extend(dict(it, fact=fact) for it in versions)
    return _unique(items)


def _main_slots(snap, seed: int, per_cell: int) -> frozenset:
    answerable, heldout = plan_lookups(lookup_pool(snap), seed, per_cell * len(LANGS))
    return frozenset(answerable + heldout)


def unanswerable_by_series(items: list[dict]) -> Counter:
    return Counter(it["params"]["series"] for it in items if it["type"] == "unanswerable")


def unanswerable_by_stratum(items: list[dict]) -> Counter:
    return Counter(it.get("stratum", "natural") for it in items if it["type"] == "unanswerable")


MASK_MODES = ("exchangeable", "equalised", "uniform", "none")


def exchangeable_mask(raw: Snapshot, seed: int, per_cell: int = DEFAULT_PER_CELL,
                      per_fact: int | None = DEFAULT_PER_FACT) -> tuple[list[str], dict]:
    """Held-out cells of the main slice's lookup slots, plus the parallel subset's when per_fact is set."""
    pool = lookup_pool(raw)
    n_main = per_cell * len(LANGS)
    answerable, heldout = plan_lookups(pool, seed, n_main)
    held = list(heldout)
    slots = {"main": [len(answerable), len(heldout)]}
    if per_fact:
        pa, ph = plan_lookups(pool, seed, per_fact, "parallel:", frozenset(answerable + heldout))
        held += ph
        slots["parallel"] = [len(pa), len(ph)]
    cells = sorted(held)
    return cells, {"slots": slots, "counts": dict(sorted(Counter(parse_cell_id(c)[0] for c in cells).items()))}


def prepare_snapshot(manifest: Path, seed: int = DEFAULT_SEED, *,
                     mode: str = "exchangeable",
                     share: float = DEFAULT_MASKED_SHARE,
                     per_cell: int = DEFAULT_PER_CELL,
                     per_fact: int | None = DEFAULT_PER_FACT) -> tuple[Snapshot, Snapshot, dict]:
    """Raw snapshot, masked view, and the mask document recorded with the build.

    mode=exchangeable (default): hold out exactly the planned unanswerable lookup slots (main slice of per_cell,
    parallel subset of per_fact facts; per_fact=None or 0 for a main slice only).
    mode=equalised: hold out more cells in dense series so missing rates match (v0.2, with construction=quota).
    mode=uniform: equal count per series from `share`.
    mode=none / share 0 with uniform: no mask.
    """
    if mode not in MASK_MODES:
        raise ValueError(mode)
    raw = Snapshot(manifest)
    if mode == "exchangeable":
        cells, meta = exchangeable_mask(raw, seed, per_cell, per_fact)
        doc = mask_document(seed, cells, mode="exchangeable", **meta)
        return raw, raw.masked(cells), doc
    if mode == "none" or (mode == "uniform" and share <= 0):
        doc = mask_document(seed, [], mode="uniform", share=0.0, per_series=0)
        return raw, raw.masked([]), doc
    if mode == "uniform":
        cells = select_mask_uniform(raw, seed, share)
        per = mask_per_series(raw, share)
        doc = mask_document(seed, cells, mode="uniform", share=share, per_series=per)
        return raw, raw.masked(cells), doc
    cells, meta = select_mask_equalised(raw, seed)
    doc = mask_document(seed, cells, mode="equalised", **{k: meta[k] for k in (
        "target_rate", "tolerance", "counts", "achieved_rates", "natural_rates")})
    return raw, raw.masked(cells), doc


def leak_gate(items: list[dict], n_boot: int = 1000, seed: int = 0) -> dict[str, dict]:
    """CV series leak, pooled and per stratum; gate_verdict decides."""
    return cv_leaks_by_stratum(items, n_boot=n_boot, seed=seed)


def leak_ci_covers_zero(leak: dict) -> bool:
    ci = leak.get("ci95")
    if ci is None or leak.get("value") is None:
        return False
    return ci[0] <= 0 <= ci[1]


def leak_gate_verdict(leak: dict) -> str:
    """pass | fail | cannot_measure | insufficient_data, for one CV leak row.

    Two-sided: fail when the CI excludes 0 in either direction. A CI entirely below 0 is the mirror image of a
    leak (the reverse rule profits), not evidence of its absence. Undefined (no abstentions) is cannot_measure;
    more than 20% undefined bootstrap resamples is insufficient_data. Neither passes.
    """
    if leak.get("value") is None or leak.get("abstained", 0) == 0:
        return "cannot_measure"
    if leak.get("insufficient_data") or leak.get("ci95") is None:
        return "insufficient_data"
    return "pass" if leak_ci_covers_zero(leak) else "fail"


def gate_verdict(gate: dict[str, dict]) -> str:
    """pass only when every row (pooled and each stratum) passes; else the first non-pass verdict."""
    for name in gate:
        v = leak_gate_verdict(gate[name])
        if v != "pass":
            return v
    return "pass"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parent.parent / "sources" / "manifest.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-cell", type=int, default=DEFAULT_PER_CELL, help="items per (type, language)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--unanswerable", choices=UNANSWERABLE_SAMPLING, default="stratified")
    ap.add_argument("--construction", choices=CONSTRUCTIONS, default="exchangeable",
                    help="quota and unbalanced are the leaky v0.2 / v0.1 draws, kept for comparison")
    ap.add_argument("--mask-mode", choices=MASK_MODES,
                    help="default: exchangeable, or equalised for --construction quota|unbalanced")
    ap.add_argument("--masked-share", type=float, default=DEFAULT_MASKED_SHARE,
                    help="uniform mode only: fraction of listed cells masked per series")
    ap.add_argument("--mask-out", type=Path, help="canonical mask JSON (default: mask.json beside --out)")
    ap.add_argument("--parallel-out", type=Path, help="also write the parallel-language subset here")
    ap.add_argument("--per-fact", type=int, default=DEFAULT_PER_FACT,
                    help="parallel subset: facts per type; its held-out slots are in the mask even without --parallel-out")
    ap.add_argument("--skip-leak-gate", action="store_true",
                    help="write outputs even when the leak gate fails")
    args = ap.parse_args(argv)

    mode = args.mask_mode or ("exchangeable" if args.construction == "exchangeable" else "equalised")
    raw, snap, mask_doc = prepare_snapshot(args.manifest, args.seed, mode=mode, share=args.masked_share,
                                           per_cell=args.per_cell,
                                           per_fact=args.per_fact)
    mask_path = args.mask_out or args.out.parent / "mask.json"
    write_mask(mask_path, mask_doc)
    if mask_doc["mode"] == "exchangeable":
        print(f"mask exchangeable slots {mask_doc['slots']} cells {len(mask_doc['cells'])} "
              f"sha256 {mask_sha256(mask_doc)} masked_root {snap.masked_root} raw_root {raw.raw_root} -> {mask_path}")
    elif mask_doc["mode"] == "equalised":
        rates = " ".join(f"{s}={r:.3f}" for s, r in sorted(mask_doc["achieved_rates"].items()))
        print(f"mask equalised target {mask_doc['target_rate']:.3f} tol {mask_doc['tolerance']:.3f} "
              f"cells {len(mask_doc['cells'])} rates {rates} sha256 {mask_sha256(mask_doc)} "
              f"masked_root {snap.masked_root} raw_root {raw.raw_root} -> {mask_path}")
    else:
        print(f"mask uniform per_series {mask_doc.get('per_series')} share {mask_doc.get('masked_share')} "
              f"cells {len(mask_doc['cells'])} sha256 {mask_sha256(mask_doc)} "
              f"masked_root {snap.masked_root} raw_root {raw.raw_root} -> {mask_path}")

    c = args.construction
    outputs = [(args.out, build(snap, args.per_cell, args.seed, args.unanswerable, construction=c))]
    if args.parallel_out:
        outputs.append((args.parallel_out, build_parallel(snap, args.per_fact, args.seed, construction=c,
                                                          per_cell=args.per_cell)))
    main_items = outputs[0][1]
    for path, items in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = write_jsonl(path, items)
        counts = Counter((it["type"], it["lang"]) for it in items)
        for kind in TYPES:
            print(kind, " ".join(f"{lang}={counts[(kind, lang)]}" for lang in LANGS))
        print("unanswerable by series", " ".join(f"{s}={n}" for s, n in sorted(unanswerable_by_series(items).items())))
        print("unanswerable by stratum", " ".join(f"{s}={n}" for s, n in sorted(unanswerable_by_stratum(items).items())))
        fracs = lookup_unanswerable_fractions(items)
        print("lookup unanswerable fractions",
              " ".join(f"{s}={d['fraction']:.3f}({d['unanswerable']}/{d['total']})" for s, d in fracs.items()))
        print(f"items {len(items)} sha256 {sha256_hex(data)} -> {path}")

    gate = leak_gate(main_items)
    for name, leak in gate.items():
        print(f"cv_series_leak {name} value {leak['value']} ci95 {leak['ci95']} base_rate {leak['base_rate']} "
              f"precision {leak['abstention_precision']} abstained {leak.get('abstained')} "
              f"undefined_boot {leak.get('n_undefined_boot')}/{leak.get('undefined_boot_frac')} "
              f"verdict {leak_gate_verdict(leak)}")
    verdict = gate_verdict(gate)
    if verdict != "pass" and not args.skip_leak_gate:
        failed = [n for n, leak in gate.items() if leak_gate_verdict(leak) != "pass"]
        msg = {
            "cannot_measure": "CV series leak undefined (no abstentions); cannot measure",
            "insufficient_data": ">20% bootstrap resamples undefined (no abstentions); insufficient data",
            "fail": "CV series leak CI excludes 0 (series identity predicts abstention, in either direction)",
        }[verdict]
        print(f"FAIL leak gate ({', '.join(failed)}): {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
