"""Score predictions against the benchmark, per item and in aggregate, with seeded bootstrap intervals.

Rules (also in README):
  number    correct iff |answer - unrounded| <= max(rel_tol * |unrounded|, half a unit in the last stated decimal);
            answers are JSON numbers or plain decimal strings ("1234.5", "-0.25"); no thousands separators.
  country   the ISO3 code or any snapshot/lexicon name of the gold country (case and accents ignored).
  ranking   the full order, highest first, each entry as for country.
  abstain   gold for unanswerable items; an abstention on an answerable item is wrong.
  citation  a cell id string; valid iff the cell exists with a value in the snapshot.
  cited correct: answerable -> correct, every gold cell cited, every citation valid;
                 unanswerable -> abstained, every citation valid.
  cited correct (lenient, the v0 rule): as above with >=1 gold cell cited instead of all.
  parallel  on a bench whose items carry `fact`, per-language scores and es-en, pt-en deltas, bootstrapped over facts.
"""

import argparse
import json
import random
import sys
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .canonical import read_jsonl, sha256_file
from .snapshot import Snapshot, load_bench_snapshot
from .systems import SYSTEMS

BOOTSTRAP = 1000
BOOTSTRAP_SEED = 0
PARALLEL_METRICS = ("cited_accuracy", "cited_accuracy_lenient", "accuracy")
PARALLEL_BASE = "en"

# metric -> (numerator field, denominator field) over per-item records; ratios of sums so bootstrap resamples them.
METRICS = {
    "cited_accuracy": ("cited_correct", "one"),
    "cited_accuracy_lenient": ("cited_correct_lenient", "one"),
    "accuracy": ("correct", "one"),
    "exactness": ("answerable_correct", "answerable"),
    "citation_precision": ("gold_hits", "n_citations"),
    "citation_recall": ("gold_hits", "n_gold"),
    "abstention_precision": ("abstained_unanswerable", "abstained"),
    "abstention_recall": ("abstained_unanswerable", "unanswerable"),
    "invalid_citation_rate": ("n_invalid", "n_citations"),
}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join("".join(ch if ch.isalnum() else " " for ch in s.casefold()).split())


def parse_number(x) -> Decimal | None:
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return Decimal(str(x))
    if isinstance(x, str):
        try:
            d = Decimal(x.strip())
        except InvalidOperation:
            return None
        return d if d.is_finite() else None
    return None


def number_correct(gold: dict, answer) -> bool:
    a = parse_number(answer)
    if a is None:
        return False
    exact = Decimal(gold["unrounded"])
    tol = max(Decimal(gold["rel_tol"]) * abs(exact), Decimal(5).scaleb(-(gold["decimals"] + 1)))
    return abs(a - exact) <= tol


class Matcher:
    def __init__(self, snap: Snapshot):
        self.alias: dict[str, str] = {}
        for lang_names in snap.country.values():
            for iso3, name in lang_names.items():
                self.alias[_norm(name)] = iso3
        for iso3 in snap.scope["countries"]:
            self.alias[_norm(iso3)] = iso3

    def country(self, x) -> str | None:
        return self.alias.get(_norm(x)) if isinstance(x, str) else None

    def correct(self, gold: dict, answer) -> bool:
        if gold["kind"] == "number":
            return number_correct(gold, answer)
        if gold["kind"] == "country":
            return self.country(answer) == gold["value"]
        if gold["kind"] == "ranking":
            return isinstance(answer, list) and [self.country(a) for a in answer] == gold["value"]
        raise ValueError(gold["kind"])


def score_item(item: dict, pred: dict | None, matcher: Matcher, snap: Snapshot) -> dict:
    answerable = item["gold"] != "abstain"
    pred = pred or {}
    abstained = pred.get("abstain") is True
    cites = pred.get("citations") or []
    cites = [c if isinstance(c, str) else (c.get("cell") if isinstance(c, dict) else None) for c in cites]
    gold = {c["cell"] for c in item["gold_citations"]}
    hits = len(set(c for c in cites if c) & gold)
    invalid = sum(1 for c in cites if not (c and snap.present(c)))
    if answerable:
        correct = not abstained and "answer" in pred and matcher.correct(item["gold"], pred["answer"])
        cited_correct = correct and hits == len(gold) and invalid == 0
        cited_correct_lenient = correct and hits >= 1 and invalid == 0
    else:
        correct = abstained
        cited_correct = cited_correct_lenient = abstained and invalid == 0
    row = {
        "id": item["id"], "type": item["type"], "lang": item["lang"],
        "missing_prediction": not pred,
        "one": 1,
        "answerable": int(answerable),
        "unanswerable": int(not answerable),
        "abstained": int(abstained),
        "abstained_unanswerable": int(abstained and not answerable),
        "correct": int(correct),
        "answerable_correct": int(correct and answerable),
        "cited_correct": int(cited_correct),
        "cited_correct_lenient": int(cited_correct_lenient),
        "n_citations": len(cites),
        "n_gold": len(gold),
        "gold_hits": hits,
        "n_invalid": invalid,
    }
    if "fact" in item:
        row["fact"] = item["fact"]
    if "stratum" in item:
        row["stratum"] = item["stratum"]
    return row


def lookup_worded(items: list[dict], stratum: str | None = None) -> list[dict]:
    """Single-cell questions (lookup wording), optionally restricting unanswerables to one stratum."""
    out = []
    for it in items:
        if len(it["params"]["cells"]) != 1:
            continue
        if it["gold"] == "abstain" and stratum is not None and it.get("stratum") != stratum:
            continue
        out.append(it)
    return out


def abstention_leak(items: list[dict], preds: list[dict], snap: Snapshot, stratum: str | None = None,
                    n_boot: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> dict:
    """Abstention precision minus unanswerable base rate on lookup-worded items; paired bootstrap CI.

    leak = abstention_precision - base_rate. Per-stratum slices keep all answerable lookups and only that
    stratum's unanswerables. Pooled (stratum=None) uses every unanswerable.
    """
    subset = lookup_worded(items, stratum)
    by_id = {p["id"]: p for p in preds}
    matcher = Matcher(snap)
    rows = [score_item(it, by_id.get(it["id"]), matcher, snap) for it in subset]
    n = len(rows)
    if n == 0:
        return {"value": None, "ci95": None, "n": 0, "base_rate": None, "abstention_precision": None,
                "stratum": stratum or "pooled"}

    def point(rs):
        base = _ratio(rs, "unanswerable", "one")
        prec = _ratio(rs, "abstained_unanswerable", "abstained")
        if base is None or prec is None:
            return None, base, prec
        return prec - base, base, prec

    value, base, prec = point(rows)
    rng = random.Random(seed)
    samples = []
    for _ in range(n_boot):
        rs = [rows[rng.randrange(n)] for _ in range(n)]
        v, _, _ = point(rs)
        if v is not None:
            samples.append(v)
    return {
        "value": value,
        "ci95": _ci(samples),
        "n": n,
        "base_rate": base,
        "abstention_precision": prec,
        "abstention_recall": _ratio(rows, "abstained_unanswerable", "unanswerable"),
        "stratum": stratum or "pooled",
    }


CV_FOLDS = 5
CV_FOLD_SEED = 0
# Gate: more than this fraction of bootstrap resamples with no abstentions → insufficient data.
UNDEFINED_BOOT_FRAC_LIMIT = 0.2


def _series_shares_and_base(items: list[dict]) -> tuple[dict[str, float], float]:
    """Per-series unanswerable share and overall base rate on a lookup-worded list."""
    listed, missing = {}, {}
    for it in items:
        s = it["params"]["series"]
        listed[s] = listed.get(s, 0) + 1
        missing[s] = missing.get(s, 0) + (it["gold"] == "abstain")
    shares = {s: missing[s] / listed[s] for s in listed}
    base = (sum(missing.values()) / sum(listed.values())) if listed else 0.0
    return shares, base


CV_DIRECTIONS = ("above", "below")


def _cv_heldout_rows(subset: list[dict], k: int, fold_seed: int, direction: str = "above") -> list[dict]:
    """k-fold CV: train series shares on other folds; score held-out with that rule; pool rows.

    direction=above abstains on series whose training share exceeds the training base rate, below on series under
    it. Under per-series quotas a held-out fold mirrors its training complement, so the below rule is the one that
    profits; a gate that watches only one rule and one sign misses that.
    """
    if direction not in CV_DIRECTIONS:
        raise ValueError(direction)
    n = len(subset)
    order = list(range(n))
    random.Random(f"{fold_seed}:cv").shuffle(order)
    folds = [order[i::k] for i in range(k)]
    rows = []
    for fi, held_idx in enumerate(folds):
        held = set(held_idx)
        train = [subset[i] for i in order if i not in held]
        if not train or not held_idx:
            continue
        shares, base = _series_shares_and_base(train)
        hot = {s for s, share in shares.items() if (share > base if direction == "above" else share < base)}
        for i in held_idx:
            it = subset[i]
            answerable = it["gold"] != "abstain"
            abstained = it["params"]["series"] in hot
            rows.append({
                "id": it["id"],
                "series": it["params"]["series"],
                "fold": fi,
                "one": 1,
                "unanswerable": int(not answerable),
                "abstained": int(abstained),
                "abstained_unanswerable": int(abstained and not answerable),
            })
    return rows


def _leak_from_heldout_rows(rows: list[dict]) -> tuple[float | None, float | None, float | None, int]:
    """precision − base on held-out CV rows. Undefined (None) when there are no abstentions."""
    if not rows:
        return None, None, None, 0
    base = _ratio(rows, "unanswerable", "one")
    abstained = sum(r["abstained"] for r in rows)
    if abstained == 0:
        return None, base, None, 0
    prec = _ratio(rows, "abstained_unanswerable", "abstained")
    if base is None or prec is None:
        return None, base, prec, abstained
    return prec - base, base, prec, abstained


def cv_series_leak(items: list[dict], k: int = CV_FOLDS, fold_seed: int = CV_FOLD_SEED,
                   n_boot: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED,
                   stratum: str | None = None, direction: str = "above") -> dict:
    """Cross-validated series baseline leak on lookup-worded items.

    For each of k seeded folds, learn per-series unanswerable shares on the other folds and abstain on
    held-out items whose series share is above (or, direction=below, under) the training base rate.
    Leak = abstention precision − base rate on the pooled held-out predictions. The bootstrap resamples
    those held-out rows (paired over items) and recomputes precision − base; it does not re-run CV, so the
    interval ignores fold-to-fold variance in which series the rule selects and is somewhat narrow.
    No abstentions ⇒ undefined (not 0).
    """
    subset = lookup_worded(items, stratum)
    empty = {
        "value": None, "ci95": None, "n": 0, "base_rate": None, "abstention_precision": None,
        "abstention_recall": None, "abstained": 0, "n_undefined_boot": 0, "undefined_boot_frac": 0.0,
        "insufficient_data": False, "k": k, "stratum": stratum or "pooled", "direction": direction,
    }
    if not subset:
        return empty

    rows = _cv_heldout_rows(subset, k, fold_seed, direction)
    value, base, prec, n_abstained = _leak_from_heldout_rows(rows)
    n = len(rows)
    rng = random.Random(seed)
    samples: list[float] = []
    n_undefined = 0
    for _ in range(n_boot):
        if n == 0:
            n_undefined += 1
            continue
        boot_rows = [rows[rng.randrange(n)] for _ in range(n)]
        v, _, _, _ = _leak_from_heldout_rows(boot_rows)
        if v is None:
            n_undefined += 1
        else:
            samples.append(v)
    undefined_frac = (n_undefined / n_boot) if n_boot else 0.0
    return {
        "value": value,
        "ci95": _ci(samples),
        "n": n,
        "base_rate": base,
        "abstention_precision": prec,
        "abstention_recall": _ratio(rows, "abstained_unanswerable", "unanswerable") if rows else None,
        "abstained": n_abstained,
        "n_undefined_boot": n_undefined,
        "undefined_boot_frac": undefined_frac,
        "insufficient_data": undefined_frac > UNDEFINED_BOOT_FRAC_LIMIT,
        "k": k,
        "stratum": stratum or "pooled",
        "direction": direction,
    }


def unanswerable_strata(items: list[dict]) -> list[str]:
    return sorted({it["stratum"] for it in items if it["gold"] == "abstain" and it.get("stratum")})


def cv_leaks_by_stratum(items: list[dict], n_boot: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED,
                        direction: str = "above") -> dict[str, dict]:
    """CV series leak pooled and for each stratum present. Per-stratum slices keep every answerable
    lookup-worded item and only that stratum's unanswerables."""
    return {name: cv_series_leak(items, n_boot=n_boot, seed=seed, stratum=st, direction=direction)
            for name, st in [("pooled", None)] + [(s, s) for s in unanswerable_strata(items)]}


def lookup_unanswerable_fractions(items: list[dict]) -> dict[str, dict]:
    """Per series: answerable lookups, unanswerables, and unanswerable fraction among lookup-worded items."""
    ans, una = {}, {}
    for it in lookup_worded(items):
        s = it["params"]["series"]
        if it["gold"] == "abstain":
            una[s] = una.get(s, 0) + 1
        else:
            ans[s] = ans.get(s, 0) + 1
    out = {}
    for s in sorted(set(ans) | set(una)):
        a, u = ans.get(s, 0), una.get(s, 0)
        out[s] = {"answerable": a, "unanswerable": u, "total": a + u,
                  "fraction": (u / (a + u)) if (a + u) else None}
    return out


def fractions_within_one_item(fracs: dict[str, dict]) -> bool:
    """True when every series' unanswerable fraction matches within a one-item reallocation."""
    totals = [(d["unanswerable"], d["total"]) for d in fracs.values() if d["total"]]
    if not totals:
        return True
    target = sum(u for u, _ in totals) / sum(t for _, t in totals)
    for u, t in totals:
        if abs(u - round(target * t)) > 1:
            return False
    for i, (u1, t1) in enumerate(totals):
        for (u2, t2) in totals[i + 1:]:
            if abs(u1 / t1 - u2 / t2) > max(1 / t1, 1 / t2) + 1e-12:
                return False
    return True


def _ratio(rows: list[dict], num: str, den: str) -> float | None:
    d = sum(r[den] for r in rows)
    return None if d == 0 else sum(r[num] for r in rows) / d


def aggregate(rows: list[dict], n_boot: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> dict:
    rng = random.Random(seed)
    n = len(rows)
    samples = {m: [] for m in METRICS}
    for _ in range(n_boot):
        rs = [rows[rng.randrange(n)] for _ in range(n)]
        for m, (num, den) in METRICS.items():
            v = _ratio(rs, num, den)
            if v is not None:
                samples[m].append(v)
    return {m: {"value": _ratio(rows, num, den), "ci95": _ci(samples[m]), "n": sum(r[den] for r in rows)}
            for m, (num, den) in METRICS.items()}


def _ci(s: list[float]) -> list[float] | None:
    s = sorted(s)
    return None if not s else [s[int(0.025 * (len(s) - 1))], s[int(round(0.975 * (len(s) - 1)))]]


def parallel(rows: list[dict], n_boot: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> dict:
    """Per-language scores on facts asked in every language, and paired deltas against English.

    Resamples facts, not items, so each replicate keeps the three renderings of a fact together and the deltas are
    paired.
    """
    by_fact: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_fact.setdefault(r["fact"], {})[r["lang"]] = r
    langs = sorted({r["lang"] for r in rows})
    incomplete = sorted(f for f, v in by_fact.items() if sorted(v) != langs)
    if incomplete:
        raise ValueError(f"facts not asked in every language {langs}: {incomplete[:5]}")
    facts = sorted(by_fact)
    others = [l for l in langs if l != PARALLEL_BASE]

    def point(fs):
        out = {}
        for m in PARALLEL_METRICS:
            num, den = METRICS[m]
            v = {l: _ratio([by_fact[f][l] for f in fs], num, den) for l in langs}
            out[m] = {**v, **{f"{l}-{PARALLEL_BASE}": v[l] - v[PARALLEL_BASE] for l in others}}
        return out

    rng = random.Random(seed)
    boots = [point([facts[rng.randrange(len(facts))] for _ in facts]) for _ in range(n_boot)]
    est = point(facts)
    metrics = {m: {k: {"value": v, "ci95": _ci([b[m][k] for b in boots])} for k, v in est[m].items()}
               for m in PARALLEL_METRICS}
    return {"n_facts": len(facts), "langs": langs, "metrics": metrics}


def score(items: list[dict], preds: list[dict], snap: Snapshot, n_boot: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> dict:
    by_id = {}
    for p in preds:
        if p.get("id") in by_id:
            raise ValueError(f"duplicate prediction for {p['id']}")
        by_id[p.get("id")] = p
    matcher = Matcher(snap)
    rows = [score_item(it, by_id.get(it["id"]), matcher, snap) for it in items]
    result = {"items": rows, "overall": aggregate(rows, n_boot, seed), "by_type": {}, "by_lang": {}}
    for key, group in (("by_type", "type"), ("by_lang", "lang")):
        for v in sorted({r[group] for r in rows}):
            result[key][v] = aggregate([r for r in rows if r[group] == v], n_boot, seed)
    if any("fact" in r for r in rows):
        result["parallel"] = parallel(rows, n_boot, seed)
    result["missing_predictions"] = sum(r["missing_prediction"] for r in rows)
    result["unknown_predictions"] = len(set(by_id) - {it["id"] for it in items})
    return result


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def _fmt_ci(ci) -> str:
    return "[n/a]" if ci is None else f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def report(result: dict, header: str) -> str:
    lines = [header]
    for m, a in result["overall"].items():
        lines.append(f"{m} {_fmt(a['value'])} {_fmt_ci(a['ci95'])} n={a['n']}")
    for key in ("by_type", "by_lang"):
        for v, agg in result[key].items():
            lines.append(f"{key[3:]}={v} " + " ".join(f"{m}={_fmt(agg[m]['value'])}" for m in (
                "cited_accuracy", "cited_accuracy_lenient", "accuracy", "citation_precision", "citation_recall")))
    if "parallel" in result:
        p = result["parallel"]
        lines.append(f"parallel facts={p['n_facts']} langs={','.join(p['langs'])}")
        for m, by_key in p["metrics"].items():
            lines.append(f"parallel {m} " + " ".join(f"{k}={_fmt(a['value'])} {_fmt_ci(a['ci95'])}"
                                                    for k, a in by_key.items()))
    lines.append(f"missing_predictions {result['missing_predictions']} unknown_predictions {result['unknown_predictions']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--system", choices=sorted(SYSTEMS))
    src.add_argument("--predictions", type=Path, help="JSONL: id, answer | abstain, citations")
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--mask", type=Path, help="mask.json; default: beside the bench")
    ap.add_argument("--seed", type=int, default=0, help="noisy-oracle seed")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    ap.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--json", type=Path, help="write per-item and aggregate results here")
    args = ap.parse_args(argv)

    items = read_jsonl(args.bench)
    snap = load_bench_snapshot(args.bench, args.manifest, args.mask)
    if args.system:
        preds = SYSTEMS[args.system](items, seed=args.seed, snap=snap)
        who = f"system {args.system}"
    else:
        preds = read_jsonl(args.predictions)
        who = f"predictions {args.predictions}"
    result = score(items, preds, snap, args.bootstrap, args.bootstrap_seed)
    if args.system in ("sparse-abstainer", "oracle-of-series") or any(it.get("stratum") for it in items):
        result["cv_series_leak"] = cv_leaks_by_stratum(items, n_boot=args.bootstrap, seed=args.bootstrap_seed)
        if args.system == "oracle-of-series":
            result["oracle_of_series_leak"] = abstention_leak(items, preds, snap, n_boot=args.bootstrap,
                                                              seed=args.bootstrap_seed)
    header = f"bench {args.bench} sha256 {sha256_file(args.bench)} items {len(items)} {who} bootstrap {args.bootstrap} seed {args.bootstrap_seed}"
    if snap.masked_root:
        header += f" masked_root {snap.masked_root}"
    print(report(result, header))
    for name, leak in result.get("cv_series_leak", {}).items():
        print(f"cv_series_leak {name} {_fmt(leak['value'])} {_fmt_ci(leak['ci95'])} "
              f"precision={_fmt(leak['abstention_precision'])} base={_fmt(leak['base_rate'])} n={leak['n']}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
