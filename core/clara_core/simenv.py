"""Seeded multi-year fiscal policy environment in exact rational arithmetic.

A caller sets a primary-balance target and a spending composition each year.
The transition uses the debt identity in ``fiscal.py``:

    d_t = d_{t-1} * (1 + i_t) / ((1 + pi_t) * (1 + g_t)) - pb_t + sfa_t

Interest is known from last year's debt, so the identity stays explicit.
``i_t = i_baseline_t + slope * max(d_{t-1} - threshold, 0) + shock_i``.
``slope`` is the extra nominal rate per unit of debt/GDP above ``threshold``.

Real growth, as a ratio, is

    g_t = g_baseline_t
        + m_inv * (investment_t - investment_{t-1})
        + m_pb * (pb_t - pb_{t-1})
        + shock_g

``investment`` is public investment over GDP. The levels come from the year's
revenue and the realised primary balance: primary spending is ``revenue - pb``,
and the action's shares split it. The shares sum to 1, so the levels sum to
primary spending.

Documented multiplier defaults, both from IMF, Regional Economic Outlook:
Western Hemisphere, April 2018, Chapter 4
(https://www.imf.org/-/media/files/publications/reo/whd/2018/may/wreo0518-chp4.pdf):

* ``m_pb = -9/10``. A consolidation that raises the primary balance by 1 percent
  of GDP contracts output by 0.9 percent after two years (14 LAC economies,
  narrative identification). The sign is on the change in the primary balance.
* ``m_inv = 3/2``. The same chapter says the public-investment multiplier
  "reaches almost 1.5 after two years". ``3/2`` is that phrase as a rational.
  It is not a digit read off Figure 4.4.

Both published figures are two-year cumulative multipliers (the chapter cites
the Ramey-Zubairy integral multiplier). Applying them as one-year coefficients
on the growth rate is a modelling choice of this environment.

The parser does not fill these in. A config states every coefficient it uses.

Shocks are additive and come from one specified generator, so another
implementation can replay a seed without importing this module. The generator
is the 64-bit linear congruential generator with the MMIX constants:

    state <- (6364136223846793005 * state + 1442695040888963407) mod 2^64

The seed is a non-negative integer. The state starts at ``seed mod 2^64``.
Each draw advances the state once and takes the high 32 bits,

    u = (state >> 32) / (2^32 - 1)

which lies in ``[0, 1]``. The shock is ``scale * (2*u - 1)``, so it lies in
``[-scale, scale]``, and a zero scale still consumes its draw. Each projection
year draws four times, in this order: growth, inflation, interest, primary
balance. An action that fails validation does not draw and does not change
the state.

Reward components are the running totals after the step. ``terminal_debt`` is
the debt stock after the step, which is the episode's terminal debt once
``done`` is true. ``cumulative_real_output`` sums the real-output index over
projection years only; the opening index is 1 and is not included.
``violations`` counts debt above the ceiling, a social share below the
minimum, and a realised primary-balance increase above the consolidation cap.
Equality with a ceiling or a minimum is within the constraint. ``smoothness``
sums absolute changes of the primary balance and of the three shares.
``weighted`` sits beside the four components:

    - w_violations * violations
    - w_terminal_debt * terminal_debt
    + w_output * cumulative_real_output
    - w_smoothness * smoothness

Unit weights are the documented default. They are a convention for combining
the four components, not an estimated welfare function.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from clara_core import canonical
from clara_core.fiscal import IDENTITY

INPUT_SCHEMA_VERSION = "clara.core.simenv/0"
EPISODE_SCHEMA_VERSION = "clara.core.simenv.episode/0"

# MMIX / Knuth. Specified here in full; replay does not depend on a library.
_LCG_A = 6364136223846793005
_LCG_C = 1442695040888963407
_LCG_MASK = (1 << 64) - 1
_DRAW_DEN = (1 << 32) - 1

# IMF WHD REO April 2018, Chapter 4. See the module docstring.
DEFAULT_INVESTMENT_MULTIPLIER = Fraction(3, 2)
DEFAULT_PRIMARY_BALANCE_MULTIPLIER = Fraction(-9, 10)
DEFAULT_WEIGHT = Fraction(1)

_SHARES = ("investment", "social", "other")
_SHOCKS = ("growth", "inflation", "interest", "primary_balance")
_COMPONENTS = ("violations", "terminal_debt", "cumulative_real_output", "smoothness")
_HITS = ("debt_ceiling", "minimum_social_share", "maximum_annual_consolidation")


class InputError(ValueError):
    pass


@dataclass(frozen=True)
class _Bounds:
    lo: Fraction
    hi: Fraction


@dataclass
class _State:
    year: int
    debt: Fraction
    growth: Fraction
    inflation: Fraction
    interest: Fraction
    primary_balance: Fraction
    revenue: Fraction
    shares: dict[str, Fraction]
    real_output: Fraction
    sfa: Fraction

    def investment(self) -> Fraction:
        return self.shares["investment"] * (self.revenue - self.primary_balance)

    def copy(self) -> _State:
        return _State(
            self.year, self.debt, self.growth, self.inflation, self.interest,
            self.primary_balance, self.revenue, dict(self.shares), self.real_output, self.sfa,
        )


@dataclass(frozen=True)
class _Config:
    horizon: int
    initial: _State
    growth: tuple[Fraction, ...]
    inflation: tuple[Fraction, ...]
    interest: tuple[Fraction, ...]
    revenue: tuple[Fraction, ...]
    sfa: tuple[Fraction, ...]
    m_inv: Fraction
    m_pb: Fraction
    threshold: Fraction
    slope: Fraction
    shock_scale: dict[str, Fraction]
    debt_ceiling: Fraction
    minimum_social_share: Fraction
    maximum_annual_consolidation: Fraction
    pb_bounds: _Bounds
    share_bounds: dict[str, _Bounds]
    weights: dict[str, Fraction]
    sha256: str


def _keys(obj: Any, where: str, required: set[str], optional: set[str] | None = None) -> None:
    if not isinstance(obj, dict):
        raise InputError(f"{where}: expected an object")
    optional = optional or set()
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


def _year(obj: dict, key: str, where: str) -> int:
    q = _num(obj, key, where)
    if q.denominator != 1:
        raise InputError(f"{where}.{key}: expected an integer year")
    return q.numerator


def _bounds(obj: Any, where: str) -> _Bounds:
    _keys(obj, where, {"lo", "hi"})
    lo, hi = _num(obj, "lo", where), _num(obj, "hi", where)
    if lo > hi:
        raise InputError(f"{where}: lo above hi")
    return _Bounds(lo, hi)


def _share_map(obj: Any, where: str) -> dict[str, Fraction]:
    _keys(obj, where, set(_SHARES))
    return {name: _num(obj, name, where) for name in _SHARES}


def _hold_shares(shares: dict[str, Fraction], bounds: dict[str, _Bounds], where: str) -> None:
    for name in _SHARES:
        b = bounds[name]
        if not b.lo <= shares[name] <= b.hi:
            raise InputError(f"{where}.{name}: outside [{b.lo}, {b.hi}]")
    if sum(shares.values(), start=Fraction(0)) != 1:
        raise InputError(f"{where}: shares must sum to 1")


def _series(obj: dict, key: str, where: str, n: int) -> tuple[Fraction, ...]:
    raw = obj[key]
    if not isinstance(raw, list) or len(raw) != n:
        raise InputError(f"{where}.{key}: expected {n} numbers")
    out = []
    for i, item in enumerate(raw):
        if not isinstance(item, str):
            raise InputError(f"{where}.{key}[{i}]: number must be a string")
        try:
            out.append(canonical.parse_number(item))
        except (TypeError, ValueError, ZeroDivisionError) as e:
            raise InputError(f"{where}.{key}[{i}]: {e}") from None
    return tuple(out)


def parse_config(doc: Any) -> _Config:
    if not isinstance(doc, dict):
        raise InputError("config: expected an object")
    if doc.get("schema_version") != INPUT_SCHEMA_VERSION:
        raise InputError(f"config.schema_version: expected {INPUT_SCHEMA_VERSION!r}")
    _keys(doc, "config", {
        "schema_version", "horizon", "initial", "baseline", "multipliers",
        "interest_response", "shocks", "constraints", "bounds", "weights",
    }, {"comment"})
    if "comment" in doc:
        c = doc["comment"]
        if not (isinstance(c, str) or (isinstance(c, list) and all(isinstance(s, str) for s in c))):
            raise InputError("config.comment: expected a string or a list of strings")
    horizon = _year(doc, "horizon", "config")
    if horizon < 1:
        raise InputError("config.horizon: expected a positive integer")

    initial = doc["initial"]
    _keys(initial, "config.initial", {
        "year", "debt", "growth", "inflation", "interest", "primary_balance", "revenue", "shares",
    })
    bounds = doc["bounds"]
    _keys(bounds, "config.bounds", {"primary_balance", "shares"})
    share_bounds_doc = bounds["shares"]
    _keys(share_bounds_doc, "config.bounds.shares", set(_SHARES))
    share_bounds = {name: _bounds(share_bounds_doc[name], f"config.bounds.shares.{name}") for name in _SHARES}
    shares = _share_map(initial["shares"], "config.initial.shares")
    _hold_shares(shares, share_bounds, "config.initial.shares")

    baseline = doc["baseline"]
    _keys(baseline, "config.baseline", {"growth", "inflation", "interest", "revenue", "sfa"})
    multipliers = doc["multipliers"]
    _keys(multipliers, "config.multipliers", {"investment", "primary_balance"})
    response = doc["interest_response"]
    _keys(response, "config.interest_response", {"threshold", "slope"})
    shocks = doc["shocks"]
    _keys(shocks, "config.shocks", set(_SHOCKS))
    constraints = doc["constraints"]
    _keys(constraints, "config.constraints", set(_HITS))
    weights = doc["weights"]
    _keys(weights, "config.weights", set(_COMPONENTS))

    where = "config.initial"
    return _Config(
        horizon,
        _State(
            _year(initial, "year", where),
            _num(initial, "debt", where),
            _num(initial, "growth", where),
            _num(initial, "inflation", where),
            _num(initial, "interest", where),
            _num(initial, "primary_balance", where),
            _num(initial, "revenue", where),
            shares,
            Fraction(1),
            Fraction(0),
        ),
        _series(baseline, "growth", "config.baseline", horizon),
        _series(baseline, "inflation", "config.baseline", horizon),
        _series(baseline, "interest", "config.baseline", horizon),
        _series(baseline, "revenue", "config.baseline", horizon),
        _series(baseline, "sfa", "config.baseline", horizon),
        _num(multipliers, "investment", "config.multipliers"),
        _num(multipliers, "primary_balance", "config.multipliers"),
        _num(response, "threshold", "config.interest_response"),
        _num(response, "slope", "config.interest_response"),
        {name: _num(shocks, name, "config.shocks") for name in _SHOCKS},
        _num(constraints, "debt_ceiling", "config.constraints"),
        _num(constraints, "minimum_social_share", "config.constraints"),
        _num(constraints, "maximum_annual_consolidation", "config.constraints"),
        _bounds(bounds["primary_balance"], "config.bounds.primary_balance"),
        share_bounds,
        {name: _num(weights, name, "config.weights") for name in _COMPONENTS},
        canonical.sha256(doc),
    )


def _seed(seed: Any) -> int:
    if isinstance(seed, bool) or isinstance(seed, float):
        raise InputError("seed: expected a non-negative integer")
    if isinstance(seed, int):
        n = seed
    elif isinstance(seed, str) and seed.isdecimal():
        n = int(seed)
    else:
        raise InputError("seed: expected a non-negative integer")
    if n < 0:
        raise InputError("seed: expected a non-negative integer")
    return n


def _lcg(state: int) -> int:
    return (_LCG_A * state + _LCG_C) & _LCG_MASK


def shock_uniform(seed: int, index: int) -> Fraction:
    """Uniform in ``[0, 1]`` for draw ``index`` (0-based) of ``seed``.

    The recurrence and the high-32-bit map are the ones in the module docstring.
    """
    if isinstance(seed, bool) or isinstance(index, bool):
        raise InputError("shock_uniform: expected non-negative integers")
    if not isinstance(seed, int) or not isinstance(index, int) or seed < 0 or index < 0:
        raise InputError("shock_uniform: expected non-negative integers")
    state = seed & _LCG_MASK
    for _ in range(index + 1):
        state = _lcg(state)
    return Fraction(state >> 32, _DRAW_DEN)


def _shock(uniform: Fraction, scale: Fraction) -> Fraction:
    return scale * (2 * uniform - 1)


def _view(state: _State) -> dict[str, Any]:
    primary_spending = state.revenue - state.primary_balance
    return {
        "year": state.year,
        "debt": state.debt,
        "growth": state.growth,
        "inflation": state.inflation,
        "interest": state.interest,
        "primary_balance": state.primary_balance,
        "revenue": state.revenue,
        "primary_spending": primary_spending,
        "spending": {name: state.shares[name] * primary_spending for name in _SHARES},
        "shares": {name: state.shares[name] for name in _SHARES},
        "real_output": state.real_output,
        "sfa": state.sfa,
    }


def _weighted(weights: dict[str, Fraction], components: dict[str, Any]) -> Fraction:
    return (
        -weights["violations"] * components["violations"]
        - weights["terminal_debt"] * components["terminal_debt"]
        + weights["cumulative_real_output"] * components["cumulative_real_output"]
        - weights["smoothness"] * components["smoothness"]
    )


def _debt(where: str, d_prev: Fraction, i: Fraction, pi: Fraction, g: Fraction,
          pb: Fraction, sfa: Fraction) -> Fraction:
    den_pi = 1 + pi
    den_g = 1 + g
    if den_pi == 0 or den_g == 0:
        raise InputError(f"{where}: 1+inflation and 1+growth must be nonzero")
    return d_prev * (1 + i) / (den_pi * den_g) - pb + sfa


class Env:
    """One episode. ``reset`` starts it; ``step`` advances one year."""

    def __init__(self) -> None:
        self._cfg: _Config | None = None
        self._seed = 0
        self._rng = 0
        self._state: _State | None = None
        self._t = 0
        self._violations = 0
        self._smoothness = Fraction(0)
        self._output = Fraction(0)
        self._steps: list[dict[str, Any]] = []

    def reset(self, config: Any, seed: Any) -> dict[str, Any]:
        self._cfg = parse_config(config)
        self._seed = _seed(seed)
        self._rng = self._seed & _LCG_MASK
        self._state = self._cfg.initial.copy()
        self._t = 0
        self._violations = 0
        self._smoothness = Fraction(0)
        self._output = Fraction(0)
        self._steps = []
        return _view(self._state)

    def step(self, action: Any) -> tuple[dict[str, Any], dict[str, Any], bool]:
        cfg, prev = self._cfg, self._state
        if cfg is None or prev is None:
            raise InputError("step: reset before step")
        if self._t >= cfg.horizon:
            raise InputError("step: episode is done")
        parsed = self._parse_action(action)
        # A rejected transition leaves the generator where it was, so a retry
        # replays the same draws. The draw is committed only with the step.
        shocks, rng = self._peek_shocks()
        nxt, detail = self._transition(parsed, shocks)
        self._rng = rng
        self._state = nxt
        self._t += 1
        done = self._t == cfg.horizon
        components = self._components(nxt)
        record = {
            "action": {
                "primary_balance": parsed["primary_balance"],
                "shares": {name: parsed["shares"][name] for name in _SHARES},
            },
            "shocks": shocks,
            "interest_premium": detail["interest_premium"],
            "growth_parts": detail["growth_parts"],
            "state": _view(nxt),
            "increments": detail["increments"],
            "constraint_hits": detail["hits"],
            "reward_components": components,
            "weighted": _weighted(cfg.weights, components),
            "done": done,
        }
        self._steps.append(record)
        return _view(nxt), dict(components), done

    def episode(self) -> dict[str, Any]:
        cfg = self._cfg
        if cfg is None or self._state is None:
            raise InputError("episode: reset before reading an episode")
        if self._t != cfg.horizon:
            raise InputError("episode: the horizon is not finished")
        last = self._steps[-1]
        doc = {
            "schema_version": EPISODE_SCHEMA_VERSION,
            "problem_class": "simenv",
            "config_sha256": cfg.sha256,
            "seed": str(self._seed),
            "identity": IDENTITY,
            "initial": _view(cfg.initial),
            "steps": self._steps,
            "reward_components": last["reward_components"],
            "weighted": last["weighted"],
        }
        doc["trajectory_sha256"] = canonical.sha256(doc)
        return doc

    def _parse_action(self, action: Any) -> dict[str, Any]:
        cfg = self._cfg
        if cfg is None:
            raise InputError("step: reset before step")
        where = "action"
        _keys(action, where, {"primary_balance", "shares"})
        pb = _num(action, "primary_balance", where)
        bounds = cfg.pb_bounds
        if not bounds.lo <= pb <= bounds.hi:
            raise InputError(f"action.primary_balance: outside [{bounds.lo}, {bounds.hi}]")
        shares = _share_map(action["shares"], "action.shares")
        _hold_shares(shares, cfg.share_bounds, "action.shares")
        return {"primary_balance": pb, "shares": shares}

    def _peek_shocks(self) -> tuple[dict[str, Fraction], int]:
        cfg = self._cfg
        if cfg is None:
            raise InputError("step: reset before step")
        rng = self._rng
        out = {}
        for name in _SHOCKS:
            rng = _lcg(rng)
            out[name] = _shock(Fraction(rng >> 32, _DRAW_DEN), cfg.shock_scale[name])
        return out, rng

    def _transition(self, action: dict[str, Any], shocks: dict[str, Fraction]):
        cfg, prev = self._cfg, self._state
        if cfg is None or prev is None:
            raise InputError("step: reset before step")
        t = self._t
        pb = action["primary_balance"] + shocks["primary_balance"]
        shares = action["shares"]
        revenue = cfg.revenue[t]
        primary_spending = revenue - pb
        inv = shares["investment"] * primary_spending
        g_inv = cfg.m_inv * (inv - prev.investment())
        g_pb = cfg.m_pb * (pb - prev.primary_balance)
        g = cfg.growth[t] + g_inv + g_pb + shocks["growth"]
        pi = cfg.inflation[t] + shocks["inflation"]
        premium = cfg.slope * max(prev.debt - cfg.threshold, Fraction(0))
        i = cfg.interest[t] + premium + shocks["interest"]
        sfa = cfg.sfa[t]
        where = f"year {prev.year + 1}"
        debt = _debt(where, prev.debt, i, pi, g, pb, sfa)
        output = prev.real_output * (1 + g)
        hits = {
            "debt_ceiling": 1 if debt > cfg.debt_ceiling else 0,
            "minimum_social_share": 1 if shares["social"] < cfg.minimum_social_share else 0,
            "maximum_annual_consolidation": 1 if (pb - prev.primary_balance) > cfg.maximum_annual_consolidation else 0,
        }
        count = sum(hits.values())
        smoothness = abs(pb - prev.primary_balance) + sum(
            (abs(shares[name] - prev.shares[name]) for name in _SHARES), start=Fraction(0)
        )
        self._violations += count
        self._smoothness += smoothness
        self._output += output
        nxt = _State(
            prev.year + 1, debt, g, pi, i, pb, revenue, dict(shares), output, sfa,
        )
        detail = {
            "interest_premium": premium,
            "growth_parts": {
                "baseline": cfg.growth[t],
                "investment": g_inv,
                "primary_balance": g_pb,
                "shock": shocks["growth"],
            },
            "increments": {"violations": count, "real_output": output, "smoothness": smoothness},
            "hits": hits,
        }
        return nxt, detail

    def _components(self, state: _State) -> dict[str, Any]:
        return {
            "violations": self._violations,
            "terminal_debt": state.debt,
            "cumulative_real_output": self._output,
            "smoothness": self._smoothness,
        }


def replay(config: Any, seed: Any, actions: Any) -> dict[str, Any]:
    """Run ``actions`` from ``reset`` and return the trajectory, including its hash."""
    if not isinstance(actions, list):
        raise InputError("actions: expected a list")
    env = Env()
    env.reset(config, seed)
    cfg = env._cfg
    if cfg is None:
        raise InputError("replay: reset did not keep the config")
    if len(actions) != cfg.horizon:
        raise InputError(f"actions: expected {cfg.horizon}, got {len(actions)}")
    for action in actions:
        env.step(action)
    return env.episode()


def _diff(got: Any, exp: Any, path: str, out: list[str]) -> None:
    if isinstance(got, dict) and isinstance(exp, dict):
        for key in sorted(set(got) | set(exp)):
            child = f"{path}.{key}" if path else key
            if key not in got or key not in exp:
                out.append(child)
            else:
                _diff(got[key], exp[key], child, out)
        return
    if isinstance(got, list) and isinstance(exp, list):
        if len(got) != len(exp):
            out.append(path or "$")
            return
        for i, (a, b) in enumerate(zip(got, exp)):
            _diff(a, b, f"{path}[{i}]", out)
        return
    if canonical.dumps(got) != canonical.dumps(exp):
        out.append(path or "$")


def verify_episode(config: Any, seed: Any, actions: Any, claimed: Any) -> dict[str, Any]:
    """Re-run the episode and compare every field of ``claimed`` with the replay."""
    if not isinstance(claimed, dict):
        raise InputError("episode: expected an object")
    rebuilt = replay(config, seed, actions)
    mismatch: list[str] = []
    _diff(claimed, rebuilt, "", mismatch)
    return {
        "verified": not mismatch,
        "status": "verified" if not mismatch else "rejected",
        "mismatch": mismatch,
        "reason": None if not mismatch else "mismatch: " + ", ".join(mismatch),
        "trajectory_sha256": rebuilt["trajectory_sha256"],
    }
