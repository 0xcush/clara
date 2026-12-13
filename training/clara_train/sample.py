"""Prompt sampler for GRPO: a draw is a pure function of (seed, step, member), so resuming needs no state."""
import hashlib

DEFAULT_WEIGHTS = {"budget": 0.35, "memo": 0.30, "summary": 0.20}
OTHER_MASS = 1.0 - sum(DEFAULT_WEIGHTS.values())

# id(items) -> items; holding the list keeps its id from being reused while the entry lives.
_checked: dict[int, list] = {}


def check_train_only(items) -> None:
    for it in items:
        if it.get("split") != "train":
            raise ValueError(f"item {it.get('id')!r} has split {it.get('split')!r}, not 'train'")


def _unit(seed, step, member, tag: str) -> float:
    h = hashlib.sha256(f"{seed}:{step}:{member}:{tag}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def _family_weights(families: set, weights: dict) -> dict:
    """Weights over the families present: named ones as given, the rest share what is left uniformly;
    absent families drop out and the remainder is renormalised."""
    others = sorted(f for f in families if f not in weights)
    w = {f: weights[f] for f in sorted(families) if f in weights}
    if others:
        rest = max(0.0, 1.0 - sum(weights.values()))
        w.update({f: rest / len(others) for f in others})
    total = sum(w.values())
    if total <= 0:
        raise ValueError("no family with positive weight among the items")
    return {f: v / total for f, v in w.items()}


def draw(items, seed, step, member, weights=DEFAULT_WEIGHTS) -> str:
    if _checked.get(id(items)) is not items:
        check_train_only(items)
        _checked[id(items)] = items
    by_family: dict[str, list] = {}
    for it in items:
        by_family.setdefault(it["family"], []).append(it["id"])
    if not by_family:
        raise ValueError("no items to draw from")
    w = _family_weights(set(by_family), weights)
    u = _unit(seed, step, member, "family")
    acc, fam = 0.0, None
    for f in sorted(w):
        fam = f
        acc += w[f]
        if u < acc:
            break
    ids = by_family[fam]
    return ids[int(_unit(seed, step, member, "item") * len(ids)) % len(ids)]
