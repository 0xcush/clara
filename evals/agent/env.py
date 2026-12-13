"""The deterministic side of a run: snapshot view, tool schemas and executor, the same objects training uses.

Training items run on `GovSnapshot(manifest, seed, vdem_manifest)`, whose roots must equal the ones each item
records. Bench items run on the bench's own masked view (`mask.json`), wrapped as a GovSnapshot so the executors
read it unchanged: its unanswerable cells are the bench's held-out cells, not training's 4% draw.
"""

from pathlib import Path

from clara_evals.snapshot import Snapshot, load_mask, mask_sha256
from clara_train.build import DEFAULT_SEED, parse_verticals, system_prompt
from clara_train.data import DEFAULT_MASK_RATE, GovSnapshot
from clara_train.registry import Registry
from clara_train.reward import Executor
from clara_train.tools import (APPRAISAL_FORMS, FISCAL_FORMS, FISCAL_UNIT_KEYS, FLOWS_KEYS, LISTS_KEYS, VERTICALS,
                               schemas)

from .items import ItemError

ROOT_KEYS = ("snapshot_root", "raw_root", "vdem_root", "vdem_raw_root")


class BenchView(GovSnapshot):
    """The bench's masked view behind GovSnapshot's interface (World Bank cells only, no V-Dem)."""

    def __init__(self, manifest: Path, mask: Path | None = None, verify: bool = True):
        self.raw = Snapshot(manifest, verify=verify)
        doc = load_mask(mask) if mask is not None else None
        self.mask = list(doc["cells"]) if doc else []
        self.mask_sha256 = mask_sha256(doc) if doc else None
        self.view = self.raw.masked(self.mask)
        self.scope = self.raw.scope
        self.countries = list(self.scope["countries"])
        self.series = list(self.scope["series"])
        self.years = tuple(self.scope["years"])
        self.licences = {}
        self.root = self.view.root()
        self.raw_root = self.raw.raw_root
        self.wb_series = list(self.series)
        self.vdem = None
        self.registry = Registry(self.series)
        self.sources = ("wb",)
        self.vdem_root = self.vdem_raw_root = None
        self.mask_set = frozenset(self.mask)
        self._leaf = {}


def verticals_for(items: list[dict], explicit: str | None) -> tuple:
    """The verticals an environment should declare for these items.

    With no explicit list, that is whichever of appraisal and fiscal the items use, in `VERTICALS` order. An
    explicit list (`appraisal,fiscal`) that drops one of those families cannot score the items' tool calls, so it
    is a `ValueError` naming the family."""
    present = tuple(v for v in VERTICALS if any(it.get("family") == v for it in items))
    if explicit is None:
        return present
    chosen = parse_verticals(explicit)
    missing = [v for v in present if v not in chosen]
    if missing:
        raise ValueError("--verticals omits " + ", ".join(missing))
    return chosen


def appraisal_form_for(items: list[dict], explicit: str | None = None) -> str:
    """How `appraise_projects` should be declared for these items: the form their gold calls state each project in.

    A flows build (gov-sft-v3) writes `capital`/`annual` projects, a lists build (gov-sft-v2) `benefits`/`costs`.
    Items with no appraisal call give `lists`, the declaration every eval made before the form existed. Items whose
    calls use both forms were not built by one build, so no declaration matches their training rows: `ValueError`.
    An explicit form overrides the items (a lists adapter on flows items, say) and is only checked as a form."""
    if explicit is not None:
        if explicit not in APPRAISAL_FORMS:
            raise ValueError(f"appraisal form must be one of {', '.join(APPRAISAL_FORMS)}, not {explicit!r}")
        return explicit
    seen: dict[str, str] = {}
    for it in items:
        for call in it.get("plan") or ():
            if call.get("name") != "appraise_projects":
                continue
            doc = (call.get("arguments") or {}).get("document")
            projects = doc.get("projects") if isinstance(doc, dict) else None
            for p in projects if isinstance(projects, list) else ():
                if not isinstance(p, dict):
                    continue
                if p.keys() & FLOWS_KEYS:
                    seen.setdefault("flows", it["id"])
                if p.keys() & LISTS_KEYS:
                    seen.setdefault("lists", it["id"])
    if len(seen) > 1:
        raise ValueError(f"items mix appraisal forms: flows ({seen['flows']}) and lists ({seen['lists']})")
    return next(iter(seen), "lists")


def fiscal_form_for(items: list[dict], explicit: str | None = None) -> str:
    """How `fiscal_scenarios` should be declared for these items: the form their gold calls write the document in.

    A gov-sft-v4 build (training/FISCAL.md) names each field's unit (`growth_pct`, `primary_balance_pct_gdp`), v2 and
    v3 use the core's names (`growth`, `primary_balance`). Items with no fiscal call give `core`, the declaration
    every eval made before the form existed. Items whose calls use both forms were not built by one build:
    `ValueError`. An explicit form overrides the items and is only checked as a form."""
    if explicit is not None:
        if explicit not in FISCAL_FORMS:
            raise ValueError(f"fiscal form must be one of {', '.join(FISCAL_FORMS)}, not {explicit!r}")
        return explicit
    seen: dict[str, str] = {}
    for it in items:
        for call in it.get("plan") or ():
            if call.get("name") != "fiscal_scenarios":
                continue
            doc = (call.get("arguments") or {}).get("document")
            if not isinstance(doc, dict):
                continue
            years = doc.get("years")
            sections = [("initial", doc.get("initial")), ("shocks", doc.get("shocks"))]
            sections += [("years", r) for r in years] if isinstance(years, list) else []
            for kind, obj in sections:
                if not isinstance(obj, dict):
                    continue
                units = FISCAL_UNIT_KEYS[kind]
                if obj.keys() & units.keys():
                    seen.setdefault("units", it["id"])
                if obj.keys() & {c for c, _ in units.values()}:
                    seen.setdefault("core", it["id"])
    if len(seen) > 1:
        raise ValueError(f"items mix fiscal forms: units ({seen['units']}) and core ({seen['core']})")
    return next(iter(seen), "core")


class Env:
    def __init__(self, snap: GovSnapshot, source: str, verticals=(), appraisal_form: str = "lists",
                 fiscal_form: str = "core"):
        if appraisal_form not in APPRAISAL_FORMS:
            raise ValueError(f"appraisal form must be one of {', '.join(APPRAISAL_FORMS)}, not {appraisal_form!r}")
        if fiscal_form not in FISCAL_FORMS:
            raise ValueError(f"fiscal form must be one of {', '.join(FISCAL_FORMS)}, not {fiscal_form!r}")
        self.snap = snap
        self.source = source
        # Same filter as training's Builder: known verticals, in VERTICALS order, then into both schemas and the
        # system prompt. The eval prompt for a vertical item then matches the training row.
        self.verticals = tuple(v for v in VERTICALS if v in verticals)
        # The build that wrote the items declared appraise_projects and fiscal_scenarios in one form each; the eval
        # declares the same ones.
        self.appraisal_form = appraisal_form
        self.fiscal_form = fiscal_form
        self.schemas = schemas(snap.countries, snap.series, self.verticals, appraisal_form, fiscal_form)
        self.system = system_prompt(snap.countries, snap.series, snap.years, snap.sources, self.verticals)

    @classmethod
    def training(cls, manifest: Path, seed: int = DEFAULT_SEED, vdem_manifest: Path | None = None,
                 mask_rate: float = DEFAULT_MASK_RATE, verticals=(), appraisal_form: str = "lists",
                 fiscal_form: str = "core") -> "Env":
        return cls(GovSnapshot(manifest, seed, mask_rate, vdem_manifest=vdem_manifest), "train", verticals,
                   appraisal_form, fiscal_form)

    @classmethod
    def bench(cls, manifest: Path, mask: Path | None = None) -> "Env":
        return cls(BenchView(manifest, mask), "bench")

    def executor(self, closed_book: bool = False) -> Executor:
        """Closed-book gets no schemas, so every call is an unknown tool: an error result, never a value."""
        return Executor(self.snap, [] if closed_book else self.schemas)

    def declaration(self) -> dict:
        """What the meta line adds about the vertical declarations: `appraisal_form` when appraisal is declared in the
        flows form, `fiscal_form` when fiscal is declared in the units form. Lists and core are what every eval
        declared before the forms existed, so a meta line of those keeps its bytes."""
        out = {}
        if "appraisal" in self.verticals and self.appraisal_form != "lists":
            out["appraisal_form"] = self.appraisal_form
        if "fiscal" in self.verticals and self.fiscal_form != "core":
            out["fiscal_form"] = self.fiscal_form
        return out

    def roots(self) -> dict:
        out = self.snap.roots()
        if isinstance(self.snap, BenchView):
            out["mask_sha256"] = self.snap.mask_sha256
        return out

    def check(self, items: list[dict]) -> None:
        """Refuse items built on another snapshot view: their gold results would not be these results."""
        mine = self.roots()
        for it in items:
            if it["source"] != self.source:
                raise ItemError(f"{it['id']}: {it['source']} item in a {self.source} environment")
            if it["source"] == "train" and (it.get("vdem_root") is None) != (mine.get("vdem_root") is None):
                raise ItemError(f"{it['id']}: item and environment disagree on V-Dem (tool enums and prompt differ)")
            for k in ROOT_KEYS:
                if it.get(k) is not None and it[k] != mine.get(k):
                    raise ItemError(f"{it['id']}: {k} {it[k]} != this snapshot's {mine.get(k)}")
