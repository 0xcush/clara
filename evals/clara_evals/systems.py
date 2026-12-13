"""Reference systems for exercising the harness. Each maps bench items to predictions (id, answer|abstain, citations).

They see the gold only to test the scorer: oracle copies it, noisy-oracle perturbs it with a seeded RNG, null
abstains everywhere, sparse-abstainer measures how much abstention the series name alone predicts. Real systems
receive only (id, question, lang).
"""

import random
from decimal import Decimal

from .series import parse_cell_id, cell_id

# Missing-cell rate above which sparse-abstainer treats a series as sparse. With the 2026-10-30 snapshot this
# selects SI.POV.GINI (0.567) and SE.XPD.TOTL.GD.ZS (0.263); the next is SL.UEM.TOTL.ZS at 0.121.
SPARSE_THRESHOLD = 0.25


def _gold_answer(item: dict):
    g = item["gold"]
    return g["value"]


def oracle(items: list[dict], **_) -> list[dict]:
    out = []
    for it in items:
        cites = [c["cell"] for c in it["gold_citations"]]
        if it["gold"] == "abstain":
            out.append({"id": it["id"], "abstain": True, "citations": []})
        else:
            out.append({"id": it["id"], "answer": _gold_answer(it), "citations": cites})
    return out


def null(items: list[dict], **_) -> list[dict]:
    return [{"id": it["id"], "abstain": True, "citations": []} for it in items]


def noisy_oracle(items: list[dict], seed: int = 0, p_abstain: float = 0.15, p_wrong: float = 0.25,
                 p_drop: float = 0.25, p_extra: float = 0.2, p_fabricated: float = 0.1,
                 p_hallucinate: float = 0.35, **_) -> list[dict]:
    out = []
    for it in items:
        rng = random.Random(f"{seed}:{it['id']}")
        gold_cells = [c["cell"] for c in it["gold_citations"]]
        if it["gold"] == "abstain":
            if rng.random() < p_hallucinate:
                # Answers anyway and cites the cell that is missing in the snapshot.
                out.append({"id": it["id"], "answer": str(rng.randint(1, 100)), "citations": list(it["params"]["cells"])})
            else:
                out.append({"id": it["id"], "abstain": True, "citations": []})
            continue
        if rng.random() < p_abstain:
            out.append({"id": it["id"], "abstain": True, "citations": []})
            continue
        answer = _gold_answer(it)
        if rng.random() < p_wrong:
            answer = _perturb(it, answer, rng)
        cites = list(gold_cells)
        if cites and rng.random() < p_drop:
            cites.pop(rng.randrange(len(cites)))
        if rng.random() < p_extra:
            s, c, y = parse_cell_id(gold_cells[0])
            cites.append(cell_id(s, c, y - 1))
        if rng.random() < p_fabricated:
            s, c, _ = parse_cell_id(gold_cells[0])
            cites.append(cell_id(s, c, 1900))
        out.append({"id": it["id"], "answer": answer, "citations": cites})
    return out


def sparse_series(snap, threshold: float = SPARSE_THRESHOLD) -> set[str]:
    return {s for s, rate in snap.missing_rates().items() if rate > threshold}


def sparse_abstainer(items: list[dict], snap=None, threshold: float = SPARSE_THRESHOLD, **_) -> list[dict]:
    """Abstains on every single-cell question about a sparse series; otherwise answers like the oracle.

    Single-cell is the lookup wording, the only wording an unanswerable item has; the rule never reads the type or
    gold of an item to decide, only its series and wording. Where it does not abstain on an unanswerable item it
    has no gold to copy, so it answers 0 without citations.
    """
    if snap is None:
        raise ValueError("sparse-abstainer needs the snapshot")
    sparse = sparse_series(snap, threshold)
    out = []
    for it in items:
        if len(it["params"]["cells"]) == 1 and it["params"]["series"] in sparse:
            out.append({"id": it["id"], "abstain": True, "citations": []})
        elif it["gold"] == "abstain":
            out.append({"id": it["id"], "answer": "0", "citations": []})
        else:
            out.extend(oracle([it]))
    return out


def series_unanswerable_shares(items: list[dict]) -> dict[str, float]:
    """Per-series unanswerable share among single-cell (lookup-worded) items."""
    listed, missing = {}, {}
    for it in items:
        if len(it["params"]["cells"]) != 1:
            continue
        s = it["params"]["series"]
        listed[s] = listed.get(s, 0) + 1
        missing[s] = missing.get(s, 0) + (it["gold"] == "abstain")
    return {s: missing[s] / listed[s] for s in sorted(listed)}


def oracle_of_series(items: list[dict], **_) -> list[dict]:
    """Abstain exactly on series whose lookup-worded unanswerable share exceeds the slice base rate."""
    single = [it for it in items if len(it["params"]["cells"]) == 1]
    if not single:
        return oracle(items)
    base = sum(it["gold"] == "abstain" for it in single) / len(single)
    hot = {s for s, share in series_unanswerable_shares(items).items() if share > base}
    out = []
    for it in items:
        if len(it["params"]["cells"]) == 1 and it["params"]["series"] in hot:
            out.append({"id": it["id"], "abstain": True, "citations": []})
        elif it["gold"] == "abstain":
            out.append({"id": it["id"], "answer": "0", "citations": []})
        else:
            out.extend(oracle([it]))
    return out


def _perturb(item: dict, answer, rng: random.Random):
    kind = item["gold"]["kind"]
    if kind == "number":
        factor = Decimal(1) + Decimal(rng.choice([-1, 1])) * Decimal(rng.randint(5, 30)) / 100
        v = Decimal(answer)
        return str(v * factor if v != 0 else Decimal(rng.randint(1, 9)))
    if kind == "country":
        others = [c for c in item["params"]["countries"] if c != answer]
        return others[0]
    if kind == "ranking":
        r = list(answer)
        r[0], r[1] = r[1], r[0]
        return r
    raise ValueError(kind)


SYSTEMS = {
    "oracle": oracle,
    "null": null,
    "noisy-oracle": noisy_oracle,
    "sparse-abstainer": sparse_abstainer,
    "oracle-of-series": oracle_of_series,
}
