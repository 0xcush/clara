"""Static tax-transfer microsimulation in exact rational arithmetic.

The account is first-round incidence on a fixed household sample. Nothing here
responds: hours, consumption and take-up stay at the values in the input, and
a transfer does not change the income that means-tests another transfer.
``verify_microsim`` rebuilds every figure on a second path (the Gini from the
weighted mean absolute difference, rather than from the sorted formula below)
and does not call ``microsim``.

Household market income ``Y`` is the given amount, or that amount times
``members`` when ``income_unit`` is ``member``. Children are ``members`` minus
``adults``. Taxable income is ``max(0, Y - allowance * adults)``: the allowance
is per adult. Brackets run from zero, contiguous, the last of them open; the
top of a bracket belongs to that bracket. Tax is the sum of rate times the
slice of taxable income in the bracket.

Each transfer pays ``amount`` per household, per member, per child or per
adult, and only to a household whose number of children is at least
``children_at_least`` when that field is set. The means test reads per-capita
market income, before tax and before any transfer. At or below
``threshold_per_capita`` the payment is the full amount. Above it, an omitted
``taper`` is a cliff (the payment is zero) and a present ``taper``, including
zero, withdraws that much per unit of household market income above
``threshold_per_capita * members``, floored at zero.

VAT is ``vat_rate * vat_consumption_share * max(Y - income_tax + transfers, 0)``.
The base is floored at zero so a household taxed past its income is not paid a
VAT refund. Disposable income is ``Y - income_tax + transfers - VAT``.

``population_unit`` is ``person`` or ``household``. It chooses the analysis
weight ``w_i`` in the Gini, in FGT0 and FGT1, and in the decile ranking and
means. ``person``, the default when the field is omitted, sets
``w_i = weight * members``: a household counts once per member, which is how
the figures are published. The default used to be household weighting;
``household`` still sets ``w_i = weight`` and reproduces those earlier results.
The result records the unit. ``fiscal_cost`` does not use ``w_i``. It stays
the sampling weight times income tax plus VAT minus transfers, a sum over
households, under either unit.

The Gini is of per-capita disposable income. With households ordered so
``y_1 <= ... <= y_n`` (ties by id), analysis weights ``w_i``,
``W = sum w_i``, ``W_i = sum_{j<=i} w_j`` and ``Q = sum w_i y_i``,

    G = sum_i w_i y_i (2 W_i - w_i) / (W Q) - 1

when the ``y_i`` are not all equal and ``Q`` is not zero. All equal, including
all zero, gives 0. ``Q = 0`` with unequal incomes gives null: the ratio is
undefined. Negative incomes are left as they are, so ``G`` need not lie in
``[0, 1]``.

FGT0 is the analysis-weighted share of households with per-capita disposable
income strictly below ``poverty_line``. FGT1 is the analysis-weighted mean of
``max(0, (poverty_line - y) / poverty_line)``. A household on the line is not
poor; its gap is zero either way.

Deciles are ten groups of the baseline per-capita disposable ranking, poorest
first, ties broken by id. Walking that order, each household is placed wholly
in the decile that contains the midpoint of its analysis-weight interval, so a
heavy household is not split. ``mean_gain`` is the analysis-weighted mean of
the household's net transfer, disposable minus market income. On the
difference, which is the reform figure minus the baseline figure, the gain is
the change in disposable income. ``share`` is the decile's weighted gain over
the population's. Both zero gives 0. A zero population total with a nonzero
decile gives null, and so does the mean of an empty decile.

The difference of the Gini, of FGT0 and of FGT1 is the reform statistic minus
the baseline statistic, not the statistic of the change in income.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from clara_core import canonical

INPUT_SCHEMA_VERSION = "clara.core.microsim/0"
RESULT_SCHEMA_VERSION = "clara.core.microsim.result/0"
MODEL = "static tax-transfer microsimulation; no behavioural response; first-round incidence"
DIFFERENCE = "reform minus baseline"
GINI = (
    "sum_i w_i*y_i*(2*W_i - w_i)/(W*Q) - 1 on per-capita disposable income sorted ascending, "
    "ties by id; w_i is weight times members when population_unit is person, and weight when it is household; "
    "0 when every y is equal; null when Q = 0 and they are not"
)
POVERTY = (
    "FGT0 is the weighted share with per-capita disposable strictly below poverty_line; "
    "FGT1 is the weighted mean of max(0, (poverty_line - y)/poverty_line); "
    "w_i is weight times members when population_unit is person, and weight when it is household"
)
DECILES = (
    "deciles of baseline per-capita disposable income, ties by id, poorest first; "
    "a household lies wholly in the decile that contains the midpoint of its weight interval; "
    "w_i is weight times members when population_unit is person, and weight when it is household"
)
FISCAL_COST = (
    "weight times (income_tax + vat - transfers), summed: revenue minus transfer spending; "
    "the sampling weight, not multiplied by members"
)
VAT_RULE = "vat_rate * vat_consumption_share * max(market income - income_tax + transfers, 0)"
_UNITS = ("household", "member", "child", "adult")


class InputError(ValueError):
    pass


@dataclass(frozen=True)
class _Bracket:
    up_to: Fraction | None
    rate: Fraction


@dataclass(frozen=True)
class _Transfer:
    id: str
    amount: Fraction
    unit: str
    threshold_per_capita: Fraction
    taper: Fraction | None
    children_at_least: int | None


@dataclass(frozen=True)
class _Household:
    id: str
    weight: Fraction
    members: int
    adults: int
    market_income: Fraction
    income_unit: str
    vat_share: Fraction

    @property
    def children(self) -> int:
        return self.members - self.adults

    def total_income(self) -> Fraction:
        if self.income_unit == "member":
            return self.market_income * self.members
        return self.market_income


@dataclass(frozen=True)
class _Policy:
    allowance: Fraction
    brackets: tuple[_Bracket, ...]
    vat_rate: Fraction
    transfers: tuple[_Transfer, ...]


@dataclass(frozen=True)
class _Input:
    poverty_line: Fraction
    households: tuple[_Household, ...]
    baseline: _Policy
    reform: _Policy
    population_unit: str
    sha256: str


def _keys(obj: Any, where: str, required: set[str], optional: set[str]) -> None:
    if not isinstance(obj, dict):
        raise InputError(f"{where}: expected an object")
    missing = required - obj.keys()
    extra = obj.keys() - required - optional
    if missing:
        raise InputError(f"{where}: missing {sorted(missing)}")
    if extra:
        raise InputError(f"{where}: unknown {sorted(extra)}")


def _num(obj: dict, key: str, where: str) -> Fraction:
    try:
        return canonical.parse_number(obj[key])
    except (TypeError, ValueError, ZeroDivisionError) as e:
        raise InputError(f"{where}.{key}: {e}") from None


def _at_least(q: Fraction, bound: int, where: str) -> Fraction:
    if q < bound:
        raise InputError(f"{where}: must be >= {bound}")
    return q


def _integer(q: Fraction, where: str) -> int:
    if q.denominator != 1:
        raise InputError(f"{where}: expected an integer")
    return q.numerator


def _ident(v: Any, where: str) -> str:
    if not isinstance(v, str) or not v:
        raise InputError(f"{where}: expected a non-empty string")
    return v


def _brackets(raw: Any, where: str) -> tuple[_Bracket, ...]:
    if not isinstance(raw, list) or not raw:
        raise InputError(f"{where}: expected a non-empty list")
    out = []
    prev = Fraction(0)
    last = len(raw) - 1
    for i, row in enumerate(raw):
        at = f"{where}[{i}]"
        _keys(row, at, {"up_to", "rate"}, set())
        rate = _at_least(_num(row, "rate", at), 0, f"{at}.rate")
        if i == last:
            if row["up_to"] is not None:
                raise InputError(f"{at}.up_to: the last bracket must be open")
            out.append(_Bracket(None, rate))
            continue
        if row["up_to"] is None:
            raise InputError(f"{at}.up_to: only the last bracket is open")
        top = _num(row, "up_to", at)
        if top <= prev:
            raise InputError(f"{at}.up_to: must exceed the previous bracket")
        out.append(_Bracket(top, rate))
        prev = top
    return tuple(out)


def _transfers(raw: Any, where: str) -> tuple[_Transfer, ...]:
    if not isinstance(raw, list):
        raise InputError(f"{where}: expected a list")
    out = []
    seen: set[str] = set()
    for i, row in enumerate(raw):
        at = f"{where}[{i}]"
        _keys(row, at, {"id", "amount", "unit", "threshold_per_capita"}, {"taper", "children_at_least"})
        tid = _ident(row["id"], f"{at}.id")
        if tid in seen:
            raise InputError(f"{at}.id: duplicate {tid!r}")
        seen.add(tid)
        unit = row["unit"]
        if unit not in _UNITS:
            raise InputError(f"{at}.unit: expected one of {', '.join(_UNITS)}")
        children = None
        if "children_at_least" in row:
            children = _integer(_num(row, "children_at_least", at), f"{at}.children_at_least")
            if children < 1:
                raise InputError(f"{at}.children_at_least: must be >= 1")
        taper = _at_least(_num(row, "taper", at), 0, f"{at}.taper") if "taper" in row else None
        out.append(_Transfer(
            tid,
            _at_least(_num(row, "amount", at), 0, f"{at}.amount"),
            unit,
            _at_least(_num(row, "threshold_per_capita", at), 0, f"{at}.threshold_per_capita"),
            taper,
            children,
        ))
    return tuple(out)


def _policy(raw: Any, where: str) -> _Policy:
    _keys(raw, where, {"allowance", "brackets", "vat_rate", "transfers"}, set())
    return _Policy(
        _at_least(_num(raw, "allowance", where), 0, f"{where}.allowance"),
        _brackets(raw["brackets"], f"{where}.brackets"),
        _at_least(_num(raw, "vat_rate", where), 0, f"{where}.vat_rate"),
        _transfers(raw["transfers"], f"{where}.transfers"),
    )


def _household(raw: Any, where: str) -> _Household:
    _keys(raw, where,
          {"id", "weight", "members", "adults", "market_income", "income_unit", "vat_consumption_share"}, set())
    members = _integer(_num(raw, "members", where), f"{where}.members")
    if members < 1:
        raise InputError(f"{where}.members: must be >= 1")
    adults = _integer(_num(raw, "adults", where), f"{where}.adults")
    if adults < 0:
        raise InputError(f"{where}.adults: must be >= 0")
    if adults > members:
        raise InputError(f"{where}.adults: exceeds members")
    unit = raw["income_unit"]
    if unit not in ("household", "member"):
        raise InputError(f"{where}.income_unit: expected household or member")
    share = _at_least(_num(raw, "vat_consumption_share", where), 0, f"{where}.vat_consumption_share")
    if share > 1:
        raise InputError(f"{where}.vat_consumption_share: must be <= 1")
    weight = _num(raw, "weight", where)
    if weight <= 0:
        raise InputError(f"{where}.weight: must be > 0")
    return _Household(
        _ident(raw["id"], f"{where}.id"), weight, members, adults,
        _at_least(_num(raw, "market_income", where), 0, f"{where}.market_income"), unit, share,
    )


def _population_unit(doc: dict) -> str:
    # Omitted means person. Household weighting is the earlier behaviour, kept as an explicit choice.
    if "population_unit" not in doc:
        return "person"
    unit = doc["population_unit"]
    if unit not in ("person", "household"):
        raise InputError("input.population_unit: expected person or household")
    return unit


def parse_microsim(doc: Any) -> _Input:
    if not isinstance(doc, dict):
        raise InputError("input: expected an object")
    if doc.get("schema_version") != INPUT_SCHEMA_VERSION:
        raise InputError(f"input.schema_version: expected {INPUT_SCHEMA_VERSION!r}")
    _keys(doc, "input", {"schema_version", "poverty_line", "households", "baseline", "reform"},
          {"comment", "population_unit"})
    if "comment" in doc:
        c = doc["comment"]
        if not (isinstance(c, str) or (isinstance(c, list) and all(isinstance(s, str) for s in c))):
            raise InputError("input.comment: expected a string or a list of strings")
    line = _num(doc, "poverty_line", "input")
    if line <= 0:
        raise InputError("input.poverty_line: must be > 0")
    raw_households = doc["households"]
    if not isinstance(raw_households, list) or not raw_households:
        raise InputError("input.households: expected a non-empty list")
    households = []
    seen: set[str] = set()
    for i, row in enumerate(raw_households):
        hh = _household(row, f"input.households[{i}]")
        if hh.id in seen:
            raise InputError(f"input.households[{i}].id: duplicate {hh.id!r}")
        seen.add(hh.id)
        households.append(hh)
    return _Input(line, tuple(households), _policy(doc["baseline"], "input.baseline"),
                  _policy(doc["reform"], "input.reform"), _population_unit(doc), canonical.sha256(doc))


def _certificate() -> dict[str, Any]:
    return {
        "method": "exact",
        "verified": True,
        "reason": None,
        "model": MODEL,
        "difference": DIFFERENCE,
        "gini": GINI,
        "poverty": POVERTY,
        "deciles": DECILES,
        "fiscal_cost": FISCAL_COST,
        "vat": VAT_RULE,
    }


def _tax_from_brackets(taxable: Fraction, brackets: tuple[_Bracket, ...]) -> Fraction:
    tax = Fraction(0)
    lower = Fraction(0)
    for bracket in brackets:
        if taxable <= lower:
            break
        if bracket.up_to is None:
            return tax + bracket.rate * (taxable - lower)
        upper = bracket.up_to if bracket.up_to < taxable else taxable
        tax += bracket.rate * (upper - lower)
        if taxable <= bracket.up_to:
            break
        lower = bracket.up_to
    return tax


def _entitlement(hh: _Household, total: Fraction, transfer: _Transfer) -> Fraction:
    if transfer.children_at_least is not None and hh.children < transfer.children_at_least:
        return Fraction(0)
    count = {"household": 1, "member": hh.members, "child": hh.children, "adult": hh.adults}[transfer.unit]
    full = transfer.amount * count
    excess = total - transfer.threshold_per_capita * hh.members
    if excess <= 0:
        return full
    if transfer.taper is None:
        return Fraction(0)
    reduced = full - transfer.taper * excess
    return reduced if reduced > 0 else Fraction(0)


def _account(hh: _Household, policy: _Policy) -> dict[str, Any]:
    total = hh.total_income()
    taxable = max(Fraction(0), total - policy.allowance * hh.adults)
    tax = _tax_from_brackets(taxable, policy.brackets)
    lines = [{"id": t.id, "amount": _entitlement(hh, total, t)} for t in policy.transfers]
    paid = sum((line["amount"] for line in lines), Fraction(0))
    resources = total - tax + paid
    # A negative resource base is not a VAT refund.
    vat = policy.vat_rate * hh.vat_share * (resources if resources > 0 else Fraction(0))
    disposable = resources - vat
    return {
        "id": hh.id,
        "weight": hh.weight,
        "members": hh.members,
        "market_income": total,
        "taxable_income": taxable,
        "income_tax": tax,
        "transfers": lines,
        "transfer_total": paid,
        "vat": vat,
        "disposable": disposable,
        "per_capita": disposable / hh.members,
    }


def _stat_weight(account: dict[str, Any], population_unit: str) -> Fraction:
    if population_unit == "person":
        return account["weight"] * account["members"]
    return account["weight"]


def _gini_sorted(pairs: list[tuple[Fraction, Fraction]]) -> Fraction | None:
    """``pairs`` are ``(weight, per-capita)`` sorted by per-capita income ascending."""
    head = pairs[0][1]
    if all(y == head for _, y in pairs):
        return Fraction(0)
    total_w = sum((w for w, _ in pairs), Fraction(0))
    total_y = sum((w * y for w, y in pairs), Fraction(0))
    if total_y == 0:
        return None
    cum = Fraction(0)
    acc = Fraction(0)
    for w, y in pairs:
        cum += w
        acc += w * y * (2 * cum - w)
    return acc / (total_w * total_y) - 1


def _fgt(pairs: list[tuple[Fraction, Fraction]], line: Fraction) -> tuple[Fraction, Fraction]:
    total_w = sum((w for w, _ in pairs), Fraction(0))
    headcount = Fraction(0)
    gap = Fraction(0)
    for w, y in pairs:
        if y < line:
            headcount += w
            gap += w * (line - y) / line
    return headcount / total_w, gap / total_w


def _decile_table(ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``ranked`` is in baseline per-capita order. Each row carries ``id``, ``weight`` and ``gain``."""
    total_w = sum((row["weight"] for row in ranked), Fraction(0))
    total = sum((row["weight"] * row["gain"] for row in ranked), Fraction(0))
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(10)]
    cum = Fraction(0)
    for row in ranked:
        w = row["weight"]
        mid = cum + w / 2
        cum += w
        d = 1
        while d < 10 and mid > d * total_w / 10:
            d += 1
        buckets[d - 1].append(row)
    table = []
    for i, bucket in enumerate(buckets, start=1):
        wt = sum((row["weight"] for row in bucket), Fraction(0))
        net = sum((row["weight"] * row["gain"] for row in bucket), Fraction(0))
        if total == 0:
            share = Fraction(0) if net == 0 else None
        else:
            share = net / total
        table.append({
            "decile": i,
            "weight": wt,
            "households": [row["id"] for row in bucket],
            "mean_gain": None if wt == 0 else net / wt,
            "net_transfer": net,
            "share": share,
        })
    return table


def _policy_block(accounts: list[dict[str, Any]], baseline_pc: dict[str, Fraction], line: Fraction,
                  population_unit: str) -> dict[str, Any]:
    by_own = sorted(accounts, key=lambda a: (a["per_capita"], a["id"]))
    ranked = sorted(accounts, key=lambda a: (baseline_pc[a["id"]], a["id"]))
    weighted = [(_stat_weight(a, population_unit), a["per_capita"]) for a in accounts]
    f0, f1 = _fgt(weighted, line)
    gains = [{
        "id": a["id"],
        "weight": _stat_weight(a, population_unit),
        "gain": a["disposable"] - a["market_income"],
    } for a in ranked]
    # Fiscal cost sums the sampling weight over households, under either population unit.
    cost = sum((a["weight"] * (a["income_tax"] + a["vat"] - a["transfer_total"]) for a in accounts), Fraction(0))
    return {
        "fiscal_cost": cost,
        "gini": _gini_sorted([(_stat_weight(a, population_unit), a["per_capita"]) for a in by_own]),
        "fgt0": f0,
        "fgt1": f1,
        "households": accounts,
        "deciles": _decile_table(gains),
    }


def _difference_block(baseline: dict[str, Any], reform: dict[str, Any],
                      base_accounts: list[dict[str, Any]], reform_accounts: list[dict[str, Any]],
                      population_unit: str) -> dict[str, Any]:
    other = {a["id"]: a for a in reform_accounts}
    households = [{
        "id": a["id"],
        "disposable": other[a["id"]]["disposable"] - a["disposable"],
        "per_capita": other[a["id"]]["per_capita"] - a["per_capita"],
    } for a in base_accounts]
    ranked = sorted(base_accounts, key=lambda a: (a["per_capita"], a["id"]))
    gains = [{
        "id": a["id"],
        "weight": _stat_weight(a, population_unit),
        "gain": other[a["id"]]["disposable"] - a["disposable"],
    } for a in ranked]
    g_b, g_r = baseline["gini"], reform["gini"]
    return {
        "fiscal_cost": reform["fiscal_cost"] - baseline["fiscal_cost"],
        "gini": None if g_b is None or g_r is None else g_r - g_b,
        "fgt0": reform["fgt0"] - baseline["fgt0"],
        "fgt1": reform["fgt1"] - baseline["fgt1"],
        "households": households,
        "deciles": _decile_table(gains),
    }


def _document(inp: _Input) -> dict[str, Any]:
    base_accounts = [_account(h, inp.baseline) for h in inp.households]
    reform_accounts = [_account(h, inp.reform) for h in inp.households]
    baseline_pc = {a["id"]: a["per_capita"] for a in base_accounts}
    baseline = _policy_block(base_accounts, baseline_pc, inp.poverty_line, inp.population_unit)
    reform = _policy_block(reform_accounts, baseline_pc, inp.poverty_line, inp.population_unit)
    return canonical.with_hashes({
        "schema_version": RESULT_SCHEMA_VERSION,
        "problem_class": "microsim",
        "input_sha256": inp.sha256,
        "poverty_line": inp.poverty_line,
        "population_unit": inp.population_unit,
        "baseline": baseline,
        "reform": reform,
        "difference": _difference_block(
            baseline, reform, base_accounts, reform_accounts, inp.population_unit),
        "certificate": _certificate(),
    })


def microsim(doc: Any) -> dict[str, Any]:
    """Run the baseline and the reform. The difference is reform minus baseline."""
    return _document(parse_microsim(doc))


def _v_tax(taxable: Fraction, brackets: tuple[_Bracket, ...]) -> Fraction:
    lowers = [Fraction(0)]
    for bracket in brackets[:-1]:
        lowers.append(bracket.up_to if bracket.up_to is not None else Fraction(0))
    tax = Fraction(0)
    for bracket, lower in zip(brackets, lowers):
        if taxable <= lower:
            break
        hi = taxable if bracket.up_to is None else min(bracket.up_to, taxable)
        tax += bracket.rate * (hi - lower)
    return tax


def _v_entitlement(hh: _Household, total: Fraction, transfer: _Transfer) -> Fraction:
    children = hh.members - hh.adults
    if transfer.children_at_least is not None and children < transfer.children_at_least:
        return Fraction(0)
    units = {"household": 1, "member": hh.members, "child": children, "adult": hh.adults}[transfer.unit]
    gross = transfer.amount * units
    ceiling = transfer.threshold_per_capita * hh.members
    if total <= ceiling or transfer.taper == 0:
        return gross
    if transfer.taper is None:
        return Fraction(0)
    withdrawn = transfer.taper * (total - ceiling)
    return gross - withdrawn if gross > withdrawn else Fraction(0)


def _v_account(hh: _Household, policy: _Policy) -> dict[str, Any]:
    total = hh.total_income()
    taxable = total - policy.allowance * hh.adults
    if taxable < 0:
        taxable = Fraction(0)
    tax = _v_tax(taxable, policy.brackets)
    lines = [{"id": t.id, "amount": _v_entitlement(hh, total, t)} for t in policy.transfers]
    paid = sum((line["amount"] for line in lines), Fraction(0))
    resources = total - tax + paid
    if resources > 0:
        vat = policy.vat_rate * hh.vat_share * resources
    else:
        vat = Fraction(0)
    disposable = resources - vat
    return {
        "id": hh.id,
        "weight": hh.weight,
        "members": hh.members,
        "market_income": total,
        "taxable_income": taxable,
        "income_tax": tax,
        "transfers": lines,
        "transfer_total": paid,
        "vat": vat,
        "disposable": disposable,
        "per_capita": disposable / hh.members,
    }


def _v_stat_weight(account: dict[str, Any], population_unit: str) -> Fraction:
    sampled = account["weight"]
    if population_unit == "household":
        return sampled
    return sampled * account["members"]


def _v_gini(pairs: list[tuple[Fraction, Fraction]]) -> Fraction | None:
    """Weighted Gini as the mean absolute difference. Order does not matter."""
    head = pairs[0][1]
    if all(y == head for _, y in pairs):
        return Fraction(0)
    total_w = sum((w for w, _ in pairs), Fraction(0))
    total_y = sum((w * y for w, y in pairs), Fraction(0))
    if total_y == 0:
        return None
    gap = Fraction(0)
    for w1, y1 in pairs:
        for w2, y2 in pairs:
            diff = y1 - y2
            gap += w1 * w2 * (diff if diff >= 0 else -diff)
    return gap / (2 * total_w * total_y)


def _v_fgt(pairs: list[tuple[Fraction, Fraction]], line: Fraction) -> tuple[Fraction, Fraction]:
    total_w = sum((w for w, _ in pairs), Fraction(0))
    headcount = Fraction(0)
    gap = Fraction(0)
    for w, y in pairs:
        shortfall = line - y
        if shortfall > 0:
            headcount += w
            gap += w * shortfall / line
    return headcount / total_w, gap / total_w


def _v_decile_table(ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    total_w = sum((row["weight"] for row in ranked), Fraction(0))
    total = sum((row["weight"] * row["gain"] for row in ranked), Fraction(0))
    placed: list[list[dict[str, Any]]] = [[], [], [], [], [], [], [], [], [], []]
    seen = Fraction(0)
    for row in ranked:
        w = row["weight"]
        mark = seen + w / 2
        seen += w
        slot = 0
        while slot < 9 and mark > (slot + 1) * total_w / 10:
            slot += 1
        placed[slot].append(row)
    table = []
    for slot, bucket in enumerate(placed):
        wt = sum((row["weight"] for row in bucket), Fraction(0))
        net = sum((row["weight"] * row["gain"] for row in bucket), Fraction(0))
        share: Fraction | None
        if total == 0:
            share = Fraction(0) if net == 0 else None
        else:
            share = net / total
        table.append({
            "decile": slot + 1,
            "weight": wt,
            "households": [row["id"] for row in bucket],
            "mean_gain": None if wt == 0 else net / wt,
            "net_transfer": net,
            "share": share,
        })
    return table


def _v_policy(accounts: list[dict[str, Any]], baseline_pc: dict[str, Fraction], line: Fraction,
              population_unit: str) -> dict[str, Any]:
    by_own = sorted(accounts, key=lambda a: (a["per_capita"], a["id"]))
    ranked = sorted(accounts, key=lambda a: (baseline_pc[a["id"]], a["id"]))
    weighted = [(_v_stat_weight(a, population_unit), a["per_capita"]) for a in accounts]
    f0, f1 = _v_fgt(weighted, line)
    gains = []
    for a in ranked:
        gains.append({
            "id": a["id"],
            "weight": _v_stat_weight(a, population_unit),
            "gain": a["disposable"] - a["market_income"],
        })
    cost = Fraction(0)
    for a in accounts:
        cost += a["weight"] * (a["income_tax"] + a["vat"] - a["transfer_total"])
    return {
        "fiscal_cost": cost,
        "gini": _v_gini([(_v_stat_weight(a, population_unit), a["per_capita"]) for a in by_own]),
        "fgt0": f0,
        "fgt1": f1,
        "households": accounts,
        "deciles": _v_decile_table(gains),
    }


def _v_difference(baseline: dict[str, Any], reform: dict[str, Any],
                  base_accounts: list[dict[str, Any]], reform_accounts: list[dict[str, Any]],
                  population_unit: str) -> dict[str, Any]:
    reform_by_id = {a["id"]: a for a in reform_accounts}
    households = []
    for a in base_accounts:
        b = reform_by_id[a["id"]]
        households.append({
            "id": a["id"],
            "disposable": b["disposable"] - a["disposable"],
            "per_capita": b["per_capita"] - a["per_capita"],
        })
    ranked = sorted(base_accounts, key=lambda a: (a["per_capita"], a["id"]))
    gains = []
    for a in ranked:
        gains.append({
            "id": a["id"],
            "weight": _v_stat_weight(a, population_unit),
            "gain": reform_by_id[a["id"]]["disposable"] - a["disposable"],
        })
    g_b, g_r = baseline["gini"], reform["gini"]
    return {
        "fiscal_cost": reform["fiscal_cost"] - baseline["fiscal_cost"],
        "gini": None if g_b is None or g_r is None else g_r - g_b,
        "fgt0": reform["fgt0"] - baseline["fgt0"],
        "fgt1": reform["fgt1"] - baseline["fgt1"],
        "households": households,
        "deciles": _v_decile_table(gains),
    }


def _recompute(inp: _Input) -> dict[str, Any]:
    base_accounts = [_v_account(h, inp.baseline) for h in inp.households]
    reform_accounts = [_v_account(h, inp.reform) for h in inp.households]
    baseline_pc = {a["id"]: a["per_capita"] for a in base_accounts}
    baseline = _v_policy(base_accounts, baseline_pc, inp.poverty_line, inp.population_unit)
    reform = _v_policy(reform_accounts, baseline_pc, inp.poverty_line, inp.population_unit)
    return canonical.with_hashes({
        "schema_version": RESULT_SCHEMA_VERSION,
        "problem_class": "microsim",
        "input_sha256": inp.sha256,
        "poverty_line": inp.poverty_line,
        "population_unit": inp.population_unit,
        "baseline": baseline,
        "reform": reform,
        "difference": _v_difference(
            baseline, reform, base_accounts, reform_accounts, inp.population_unit),
        "certificate": _certificate(),
    })


def verify_microsim(doc: Any, out: Any) -> dict[str, Any]:
    """Re-derive the result. ``problems`` is empty only when the rebuild matches."""
    inp = parse_microsim(doc)
    if not isinstance(out, dict):
        raise InputError("result: expected an object")
    rebuilt = _recompute(inp)
    mismatch = sorted(
        k for k in set(rebuilt) | set(out) if canonical.dumps(rebuilt.get(k)) != canonical.dumps(out.get(k))
    )
    problems = [f"mismatch: {k}" for k in mismatch]
    return {
        "verified": not problems,
        "status": "verified" if not problems else "rejected",
        "problems": problems,
        "mismatch": mismatch,
        "reason": None if not problems else "; ".join(problems),
        "input_sha256": inp.sha256,
    }
