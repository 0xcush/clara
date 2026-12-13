"""Exact number handling shared by the tools, the build gates and the reward.

Tool results carry numbers as decimal strings (or core's `p/q`); answers carry decimals with a point, no thousands
separators. A number in an answer is grounded when it equals, after rounding half away from zero to its own number
of decimals, some number in the item's tool results or question.
"""

import re
from decimal import Decimal
from fractions import Fraction

DISPLAY_PLACES = 6

# Citation markers carry digits (years, hashes); they are removed before numbers are read. A core citation may give
# the certificate hash in full or its first CORE_PREFIX hex digits; a prefix stands for the one returned id it starts.
CORE_PREFIX = 16
CITE_RE = re.compile(r"\[((?:wb:wdi:[A-Za-z0-9_.]+:[A-Z]{3}:\d{4})|(?:vdem:v16:[a-z0-9_]+:[A-Z]{3}:\d{4})"
                     r"|(?:core:[0-9a-f]{16}(?:[0-9a-f]{48})?))\]")
NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")
# A comma joins a token only when a digit follows it. A comma then a space is a list separator.
SPAN_RE = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)*(?![\w])")
EXACT_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")
# "St. Lucia" must not end a segment: the country names in the snapshot use that abbreviation.
SEGMENT_RE = re.compile(r"\n|(?<=[.!?;])(?<!St\.)\s+")


def to_fraction(s) -> Fraction:
    if isinstance(s, Fraction):
        return s
    if isinstance(s, (int, Decimal)):
        return Fraction(s)
    return Fraction(str(s))


def round_half_away(q: Fraction, places: int) -> Decimal:
    """Exact: the Fraction is scaled and rounded in integers, so no binary float is involved."""
    scaled = q * 10 ** places
    n, d = scaled.numerator, scaled.denominator
    whole, rem = divmod(abs(n), d)
    if 2 * rem >= d:
        whole += 1
    if n < 0:
        whole = -whole
    return Decimal(whole).scaleb(-places)


def fmt(q, places: int) -> str:
    """Fixed places, half away from zero, never `-0`."""
    d = round_half_away(to_fraction(q), places)
    s = format(d, "f")
    if d == 0:
        return format(Decimal(0).scaleb(-places), "f") if places else "0"
    return s


def display(q) -> str:
    """Tool-side decimal string: 6 places, trailing zeros dropped."""
    s = fmt(q, DISPLAY_PLACES)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def dec_places(token: str) -> int:
    return len(token.split(".", 1)[1]) if "." in token else 0


def strip_citations(text: str) -> str:
    return CITE_RE.sub(" ", text)


def citations(text: str) -> list[str]:
    return CITE_RE.findall(text)


def _comma_token(token: str) -> list[str] | None:
    """Point-decimal form of a comma decimal or a comma-thousands integer, else None.

    A comma group of exactly three digits beside another `,ddd` or `.ddd` is thousands, not a
    decimal, and stays with the point-decimal scan. A lone group of three is a decimal: es/pt
    writes it that way, and the gold sets never use a comma for thousands.
    """
    euro = re.fullmatch(r"(-?)(\d+(?:\.\d{3})+),(\d+)", token)
    if euro and len(euro.group(3)) != 3:
        sign, whole, frac = euro.groups()
        return [sign + whole.replace(".", "") + "." + frac]
    if "." in token:
        return None
    grouped = re.fullmatch(r"(-?)(\d+(?:,\d+)+)", token)
    if not grouped:
        return None
    sign, body = grouped.groups()
    parts = body.split(",")
    if len(parts) >= 3 and all(len(p) == 3 for p in parts[1:]):
        return [sign + "".join(parts)]
    if len(parts) == 2:
        return [sign + parts[0] + "." + parts[1]]
    return None


def _point_tokens(token: str) -> list[str]:
    """The point-decimal scan of a span already cut out of the text."""
    if "," in token:
        return NUM_RE.findall(token)
    return [re.match(r"-?\d+(?:\.\d+)?", token).group()]


def numbers(text: str) -> list[str]:
    """Number tokens of a text, citation markers excluded, written with a point.

    A comma between digits is the decimal separator unless the group after it is thousands:
    exactly three digits with another `,ddd` or `.ddd` beside it. `0,087` is 0.087 and
    `1,234,567` is 1234567. In `12.345,6` the point groups are thousands and the comma is the
    decimal (12345.6). A point with no comma stays the decimal (`1.234`). A lone group of three
    is a decimal, as es/pt write it (`71,378` is 71.378); gold never uses a comma for thousands.
    A comma followed by a space is a list separator (`3, 4` is 3 and 4).
    """
    out = []
    for m in SPAN_RE.finditer(strip_citations(text)):
        token = m.group()
        got = _comma_token(token)
        out.extend(_point_tokens(token) if got is None else got)
    return out


def segments(text: str) -> list[str]:
    return [s for s in SEGMENT_RE.split(text) if s and s.strip()]


def matches(token: str, value: Fraction) -> bool:
    return Decimal(token) == round_half_away(value, dec_places(token))


def json_numbers(obj) -> list[Fraction]:
    """Every number in a JSON value: ints, and strings that are whole decimals or `p/q`."""
    out = []
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, int):
        out.append(Fraction(obj))
    elif isinstance(obj, str):
        if EXACT_RE.fullmatch(obj):
            try:
                out.append(Fraction(obj))
            except (ValueError, ZeroDivisionError):
                pass
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(json_numbers(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(json_numbers(v))
    return out


def cited_records(obj) -> list[tuple[frozenset, list[Fraction]]]:
    """(ids, numbers) for every object carrying `cite`: its own numbers, nested cited objects excluded.

    A figure is supported by a citation when the cited id belongs to a record holding that figure.
    """
    out = []

    def own_numbers(o):
        if isinstance(o, dict):
            if "cite" in o:
                return []
            return [n for v in o.values() for n in own_numbers(v)]
        if isinstance(o, list):
            return [n for v in o for n in own_numbers(v)]
        return json_numbers(o)

    def walk(o):
        if isinstance(o, dict):
            if "cite" in o and isinstance(o["cite"], list):
                ids = frozenset(c["id"] for c in o["cite"] if isinstance(c, dict) and "id" in c)
                nums = [n for k, v in o.items() if k != "cite" for n in own_numbers(v)]
                out.append((ids, nums))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(obj)
    return out


def uncited_numbers(obj) -> list[Fraction]:
    """Numbers outside any cited record (coverage years, echoed arguments)."""
    if isinstance(obj, dict):
        if "cite" in obj:
            return []
        return [n for v in obj.values() for n in uncited_numbers(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in uncited_numbers(v)]
    return json_numbers(obj)


def returned_ids(obj) -> set[str]:
    out = set()
    for ids, _ in cited_records(obj):
        out |= ids
    return out


def short_core(cid: str) -> str:
    """`core:<first 16 hex>` for a core id, anything else unchanged."""
    return cid[:5 + CORE_PREFIX] if cid.startswith("core:") else cid


def resolve_id(cid: str, returned: set[str]) -> tuple[str | None, str]:
    """(full id, status) of a cited id against the ids an item's tools returned.

    status: "ok"; "unknown" (nothing returned matches); "ambiguous" (a core prefix two returned ids share)."""
    if cid in returned:
        return cid, "ok"
    if cid.startswith("core:") and len(cid) == 5 + CORE_PREFIX:
        hits = sorted(r for r in returned if r.startswith(cid))
        if len(hits) == 1:
            return hits[0], "ok"
        if len(hits) > 1:
            return None, "ambiguous"
    return None, "unknown"


def check_answer(answer: str, question: str, results: list) -> dict:
    """Per-number grounding and figure citation of a final answer against its question and tool results.

    Returns counts and the offending tokens:
      ungrounded: tokens matching nothing in the question or the results;
      uncited: figures (tokens that only a cited record supports) whose segment cites no record holding them;
      unknown_ids: cited ids no tool result returned.
    """
    q_nums = [Fraction(t) for t in numbers(question)]
    plain = [n for r in results for n in uncited_numbers(r)]
    records = [rec for r in results for rec in cited_records(r)]
    returned = set().union(*(ids for ids, _ in records)) if records else set()
    out = {"numbers": 0, "grounded": 0, "figures": 0, "figures_cited": 0,
           "ungrounded": [], "uncited": [], "unknown_ids": [], "ambiguous_ids": [], "cited": []}
    ambiguous = set()
    for seg in segments(answer):
        seg_ids = set()
        for cid in citations(seg):
            full, status = resolve_id(cid, returned)
            if status == "ok":
                seg_ids.add(full)
            elif status == "ambiguous":
                ambiguous.add(cid)
            else:
                out["unknown_ids"].append(cid)
        out["cited"].extend(sorted(seg_ids))
        for tok in numbers(seg):
            out["numbers"] += 1
            free = any(matches(tok, v) for v in q_nums) or any(matches(tok, v) for v in plain)
            holders = [ids for ids, nums in records if any(matches(tok, v) for v in nums)]
            if not free and not holders:
                out["ungrounded"].append(tok)
                continue
            out["grounded"] += 1
            if free:
                continue
            out["figures"] += 1
            if any(ids & seg_ids for ids in holders):
                out["figures_cited"] += 1
            else:
                out["uncited"].append(tok)
    out["unknown_ids"] = sorted(set(out["unknown_ids"]))
    out["ambiguous_ids"] = sorted(ambiguous)
    out["cited"] = sorted(set(out["cited"]))
    return out


def resolved_citations(answer: str, returned: set[str]) -> tuple[set[str], set[str]]:
    """(full ids the answer cites, cited markers that resolve to no single returned id)."""
    good, bad = set(), set()
    for cid in citations(answer):
        full, status = resolve_id(cid, returned)
        (good.add(full) if status == "ok" else bad.add(cid))
    return good, bad
