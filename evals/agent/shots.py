"""In-context examples: k worked training items rendered as prior exchanges before the item.

A shot is a training-split item whose own messages (user question, assistant tool calls, tool results, assistant final
answer) are spliced between the item's system turn and its question, so the format's renderer writes them exactly as
it writes the item and the model sees the protocol it is scored on. Their targets are the build's own renderings
(rule 2: written by our code, never a model's output).

Choice is deterministic: one shot per family in `FAMILY_ORDER`, capped at k; within a family the smallest
sha256(f"{seed}:{id}") among shots in the item's language, else among English ones. A shot must come from the train
split and share no id, params_sha256 or cell with the items evaluated; `select` drops such candidates from a pool,
`check` refuses them in a chosen set.
"""

from clara_evals.canonical import sha256_hex
from clara_train.gates import item_cells

from .items import items_sha256

FAMILY_ORDER = ("lookup", "comparison", "change", "compute", "budget", "abstention", "clarify", "memo", "summary",
                 "appraisal", "fiscal")
FALLBACK_LANG = "en"
SHOT_SPLIT = "train"


def default_k(shots: list[dict]) -> int:
    """One shot per family the pool actually contains.

    A build without the verticals still has the first nine, so an unset k stays 9 and an old run's shots do not
    move. Appraisal and fiscal count only when the pool has them. A family outside `FAMILY_ORDER` is not counted
    and `select` still refuses it."""
    present = {s.get("family") for s in shots}
    return sum(1 for fam in FAMILY_ORDER if fam in present)


class ShotError(Exception):
    pass


def rank(seed: int, shot: dict) -> str:
    return sha256_hex(f"{seed}:{shot['id']}".encode())


def _cells(item: dict) -> set[str]:
    return item_cells(item) if item.get("source") == "train" else set(item["params"].get("cells") or [])


class Held:
    """What the evaluated items hold: a shot touching any of it would show the model part of an answer."""

    def __init__(self, items: list[dict]):
        self.ids = {it["id"] for it in items}
        self.params = {it.get("params_sha256") for it in items} - {None}
        self.cells = set().union(*(_cells(it) for it in items)) if items else set()

    def conflict(self, shot: dict) -> str | None:
        if shot["id"] in self.ids:
            return "id"
        if shot.get("params_sha256") in self.params:
            return "params_sha256"
        shared = _cells(shot) & self.cells
        if shared:
            return f"cell {sorted(shared)[0]}"
        return None


def _from_train(shot: dict) -> None:
    if shot.get("source") != "train" or shot.get("split") != SHOT_SPLIT:
        raise ShotError(f"{shot.get('id')}: shots come from the {SHOT_SPLIT} split only, not "
                        f"{shot.get('source')}/{shot.get('split')}")
    if shot.get("family") not in FAMILY_ORDER:
        raise ShotError(f"{shot['id']}: family {shot.get('family')!r} is not in {FAMILY_ORDER}")


def check(shots: list[dict], items: list[dict]) -> None:
    """Refuse a shot from outside the train split, a duplicate, or one sharing an id, params or cell with an item."""
    held = Held(items)
    seen = set()
    for s in shots:
        _from_train(s)
        if s["id"] in seen:
            raise ShotError(f"{s['id']}: duplicate shot")
        seen.add(s["id"])
        why = held.conflict(s)
        if why:
            raise ShotError(f"{s['id']}: shares its {why} with an evaluated item")


def plan(shots: list[dict], lang: str, k: int, seed: int) -> list[dict]:
    """The shots one item in `lang` sees, in family order."""
    out = []
    for fam in FAMILY_ORDER:
        if len(out) >= k:
            break
        in_fam = [s for s in shots if s["family"] == fam]
        pick = [s for s in in_fam if s["lang"] == lang] or [s for s in in_fam if s["lang"] == FALLBACK_LANG]
        if pick:
            out.append(min(pick, key=lambda s: (rank(seed, s), s["id"])))
    return out


def select(pool: list[dict], items: list[dict], k: int, seed: int) -> list[dict]:
    """The shots every item's plan draws from: candidates that clash with an item are dropped, not refused, so a
    full train file serves as the pool. Ordered by family, then language, then id."""
    if k < 0:
        raise ShotError(f"k must be >= 0, not {k}")
    for s in pool:
        _from_train(s)
    held = Held(items)
    ok = [s for s in pool if held.conflict(s) is None]
    chosen = {s["id"]: s for lang in sorted({it["lang"] for it in items}) for s in plan(ok, lang, k, seed)}
    return sorted(chosen.values(), key=lambda s: (FAMILY_ORDER.index(s["family"]), s["lang"], s["id"]))


def exchange(shot: dict, n: int) -> list[dict]:
    """The shot's messages after its system turn, call ids prefixed so no two exchanges share one."""
    out = []
    for m in shot["messages"]:
        if m["role"] == "system":
            continue
        if m.get("tool_calls"):
            m = dict(m, tool_calls=[dict(c, id=f"shot{n}_{c['id']}") for c in m["tool_calls"]])
        elif m["role"] == "tool":
            m = dict(m, tool_call_id=f"shot{n}_{m['tool_call_id']}")
        out.append(m)
    if not out or out[0]["role"] != "user" or out[-1]["role"] != "assistant" or out[-1].get("tool_calls"):
        raise ShotError(f"{shot['id']}: not a complete exchange (user first, final answer last)")
    return out


def context(shots: list[dict]) -> list[dict]:
    return [m for n, s in enumerate(shots) for m in exchange(s, n)]


def record(shots: list[dict], items: list[dict], k: int, seed: int) -> dict:
    """The meta line's account of the shots: k, the ids each item language sees, and a digest of the shot items."""
    by_lang = {lang: [s["id"] for s in plan(shots, lang, k, seed)] for lang in sorted({it["lang"] for it in items})}
    used = sorted({i for ids in by_lang.values() for i in ids})
    rows = [s for s in sorted(shots, key=lambda s: s["id"]) if s["id"] in used]
    return {"k": k, "seed": seed, "ids": used, "by_lang": by_lang, "sha256": items_sha256(rows)}


def load_pool(path) -> list[dict]:
    from .items import load
    source, rows = load(path, system="")
    if source != "train":
        raise ShotError(f"{path}: shots come from a training item file, not {source}")
    return rows
