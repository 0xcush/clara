"""Seeded fiscal episodes: replay, tamper rejection, and the debt identity.

The three-year debt path is the one worked in test_fiscal.py. With both
multipliers at zero and every shock scale at zero, the environment's debt
equals fiscal()'s baseline projection of the same interest, inflation, growth,
primary balance and stock-flow adjustment.

The first two shock draws for seed 1 are the MMIX generator from the module
docstring, evaluated below as integers:

    state_1 = 6364136223846793005 + 1442695040888963407 = 7806831264735756412
    u_1 = 7806831264735756412 // 2**32 = 1817669548
    shock_1 = (2*u_1 - (2**32 - 1)) / (2**32 - 1) = -659628199/4294967295

    state_2 = (6364136223846793005*state_1 + 1442695040888963407) mod 2**64
            = 9396908728118811419
    u_2 = 2187888307
    shock_2 = 80809319/4294967295
"""

import json
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest

from clara_core import canonical
from clara_core.fiscal import IDENTITY, fiscal
from clara_core.simenv import (
    DEFAULT_INVESTMENT_MULTIPLIER,
    DEFAULT_PRIMARY_BALANCE_MULTIPLIER,
    EPISODE_SCHEMA_VERSION,
    INPUT_SCHEMA_VERSION,
    Env,
    InputError,
    replay,
    shock_uniform,
    verify_episode,
)

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"
# A subdirectory, as with microsim_child_vat: top-level fixtures/*.json are solved as budgets.
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "simenv_latam" / "config.json"
_SHARES = ("investment", "social", "other")
F = Fraction

# state_2 is checked against this residue so the second step is not only a copy of the code.
_STATE_2 = 9396908728118811419


def _schema(name):
    return json.loads((SCHEMAS / name).read_text())


def _keys_match(schema_obj, record):
    assert set(schema_obj["required"]) == set(record) == set(schema_obj["properties"])


def _shares(a="1/3", b="1/3", c="1/3"):
    return {"investment": a, "social": b, "other": c}


def _action(pb, shares=None):
    return {"primary_balance": pb, "shares": shares or _shares()}


def _config(horizon, initial, baseline, **kw):
    n = int(horizon)
    def series(key, default):
        got = baseline.get(key, [default] * n)
        assert len(got) == n
        return got
    doc = {
        "schema_version": INPUT_SCHEMA_VERSION,
        "horizon": horizon,
        "initial": initial,
        "baseline": {
            "growth": series("growth", "0"),
            "inflation": series("inflation", "0"),
            "interest": series("interest", "0"),
            "revenue": series("revenue", "1"),
            "sfa": series("sfa", "0"),
        },
        "multipliers": kw.get("multipliers", {"investment": "0", "primary_balance": "0"}),
        "interest_response": kw.get("interest_response", {"threshold": "0", "slope": "0"}),
        "shocks": kw.get("shocks", {"growth": "0", "inflation": "0", "interest": "0", "primary_balance": "0"}),
        "constraints": kw.get("constraints", {
            "debt_ceiling": "10", "minimum_social_share": "0", "maximum_annual_consolidation": "10",
        }),
        "bounds": {
            "primary_balance": {"lo": "-1", "hi": "1"},
            "shares": {name: {"lo": "0", "hi": "1"} for name in _SHARES},
        },
        "weights": {name: "1" for name in (
            "violations", "terminal_debt", "cumulative_real_output", "smoothness")},
    }
    return doc


def _initial(**kw):
    base = {
        "year": "2023", "debt": "0.4", "growth": "0", "inflation": "0", "interest": "0",
        "primary_balance": "0", "revenue": "1", "shares": _shares(),
    }
    base.update(kw)
    return base


def _three_year():
    """The hand path in test_fiscal.py, as an environment with inert multipliers and shocks."""
    return _config(
        "3",
        _initial(),
        {
            "growth": ["0", "0", "0.25"],
            "inflation": ["0", "0", "0"],
            "interest": ["0.2", "0.1", "0"],
            "sfa": ["0", "0.02", "0"],
        },
    )


def _three_actions():
    return [_action("0"), _action("0"), _action("0.2")]


def _leaves(obj, path=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _leaves(value, f"{path}.{key}" if path else key)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _leaves(value, f"{path}[{i}]")
    else:
        yield path, obj


def _put(obj, path, value):
    cur = obj
    parts = path.replace("]", "").split("[")
    tokens = []
    for part in parts:
        tokens.extend(piece for piece in part.split(".") if piece)
    for token in tokens[:-1]:
        cur = cur[int(token)] if token.isdecimal() else cur[token]
    last = tokens[-1]
    if last.isdecimal() and isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def _spoiled(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, str):
        return "1" if value == "0" else "0"
    raise AssertionError(type(value))


def test_replay_is_deterministic_and_the_seed_changes_the_shocks():
    cfg = _three_year()
    cfg["shocks"] = {"growth": "1", "inflation": "1", "interest": "1", "primary_balance": "1"}
    actions = _three_actions()
    a = replay(cfg, 1, actions)
    b = replay(cfg, 1, actions)
    assert canonical.dumps(a) == canonical.dumps(b)
    assert verify_episode(cfg, 1, actions, canonical.loads(canonical.dumps(a)))["verified"]
    other = replay(cfg, 2, actions)
    assert canonical.dumps(other) != canonical.dumps(a)
    assert [step["shocks"] for step in other["steps"]] != [step["shocks"] for step in a["steps"]]
    # The same seed through reset/step matches replay, byte for byte.
    env = Env()
    env.reset(cfg, 1)
    for action in actions:
        env.step(action)
    assert canonical.dumps(env.episode()) == canonical.dumps(a)


def test_verify_refuses_every_tampered_field():
    cfg = _three_year()
    actions = _three_actions()
    episode = canonical.loads(canonical.dumps(replay(cfg, 7, actions)))
    assert verify_episode(cfg, 7, actions, episode)["verified"]
    leaves = list(_leaves(episode))
    assert len(leaves) > 40
    for path, value in leaves:
        claimed = deepcopy(episode)
        _put(claimed, path, _spoiled(value))
        out = verify_episode(cfg, 7, actions, claimed)
        assert out["verified"] is False
        assert path in out["mismatch"]
        assert out["status"] == "rejected"
    added = deepcopy(episode)
    added["steps"][0]["note"] = "x"
    assert "steps[0].note" in verify_episode(cfg, 7, actions, added)["mismatch"]
    removed = deepcopy(episode)
    del removed["steps"][0]["state"]["sfa"]
    assert "steps[0].state.sfa" in verify_episode(cfg, 7, actions, removed)["mismatch"]


def test_zero_shock_zero_multiplier_matches_fiscal():
    cfg = _three_year()
    episode = replay(cfg, 0, _three_actions())
    debts = [episode["initial"]["debt"]] + [step["state"]["debt"] for step in episode["steps"]]
    assert debts == [F(v) for v in ("2/5", "12/25", "137/250", "149/625")]
    fiscal_doc = {
        "schema_version": "clara.core.fiscal/0",
        "initial": {"year": "2023", "debt": "0.4"},
        "years": [
            {"year": "2024", "interest": "0.2", "inflation": "0", "growth": "0", "primary_balance": "0", "sfa": "0"},
            {"year": "2025", "interest": "0.1", "inflation": "0", "growth": "0", "primary_balance": "0", "sfa": "0.02"},
            {"year": "2026", "interest": "0", "inflation": "0", "growth": "0.25", "primary_balance": "0.2", "sfa": "0"},
        ],
        "shocks": {"growth": "0", "interest": "0", "primary_balance": "0"},
    }
    path = [point["debt"] for point in fiscal(fiscal_doc)["scenarios"][0]["path"]]
    assert path == debts
    # g is 0, 0, 1/4, so the output index is 1, 1, 5/4 and the cumulative sum is 13/4.
    assert [step["state"]["real_output"] for step in episode["steps"]] == [F(1), F(1), F(5, 4)]
    assert episode["reward_components"]["cumulative_real_output"] == F(13, 4)
    assert episode["reward_components"]["smoothness"] == F(1, 5)
    assert episode["reward_components"]["violations"] == 0
    assert episode["identity"] == IDENTITY


def test_debt_follows_fiscal_when_interest_depends_on_debt():
    """Slope is not zero, so the fiscal document has to use the realised rate.

    fiscal.py takes interest as exogenous. The comparison builds that rate from
    the environment's transition and checks the debt identity against fiscal().
    """
    cfg = _config(
        "2",
        _initial(debt="1/2"),
        {"interest": ["1/5", "1/5"], "growth": ["0", "0"], "inflation": ["0", "0"], "sfa": ["0", "0"]},
        interest_response={"threshold": "0", "slope": "1/5"},
    )
    actions = [_action("0"), _action("0")]
    episode = replay(cfg, 4, actions)
    years = []
    previous = episode["initial"]["debt"]
    for step in episode["steps"]:
        state = step["state"]
        assert step["interest_premium"] == F(1, 5) * max(previous - F(0), F(0))
        assert state["interest"] == F(1, 5) + step["interest_premium"]
        previous = state["debt"]
        years.append({
            "year": str(state["year"]),
            "interest": canonical.fraction_str(state["interest"]),
            "inflation": "0", "growth": "0", "primary_balance": "0", "sfa": "0",
        })
    # Premium uses the previous stock. Year 1: (1/5)*max(1/2 - 0, 0) = 1/10, so i = 1/5 + 1/10 = 3/10.
    assert episode["steps"][0]["interest_premium"] == F(1, 10)
    assert episode["steps"][0]["state"]["interest"] == F(3, 10)
    doc = {
        "schema_version": "clara.core.fiscal/0",
        "initial": {"year": "2023", "debt": "1/2"},
        "years": years,
        "shocks": {"growth": "0", "interest": "0", "primary_balance": "0"},
    }
    path = [point["debt"] for point in fiscal(doc)["scenarios"][0]["path"]]
    got = [episode["initial"]["debt"]] + [step["state"]["debt"] for step in episode["steps"]]
    assert got == path


def test_constraint_violations_on_a_hand_built_action():
    """Opening debt 1/2, pb 0, social share 1/2. One action: pb 1/10, social share 1/10.

    i = pi = g = sfa = 0, so debt falls to 1/2 - 1/10 = 2/5.
    The ceiling is 3/10, and 2/5 is above it. The social share 1/10 is below 2/5.
    The primary balance rises by 1/10, above the cap of 1/100. Three hits.
    Smoothness is |1/10| + |1/10 - 1/2| + |7/10 - 3/10| = 9/10, shares of investment unchanged.
    """
    cfg = _config(
        "1",
        _initial(debt="1/2", shares=_shares("1/5", "1/2", "3/10")),
        {"interest": ["0"], "growth": ["0"], "inflation": ["0"], "sfa": ["0"], "revenue": ["1/2"]},
        constraints={
            "debt_ceiling": "3/10",
            "minimum_social_share": "2/5",
            "maximum_annual_consolidation": "1/100",
        },
    )
    action = _action("1/10", _shares("1/5", "1/10", "7/10"))
    episode = replay(cfg, 0, [action])
    step = episode["steps"][0]
    assert step["state"]["debt"] == F(2, 5)
    assert step["constraint_hits"] == {
        "debt_ceiling": 1, "minimum_social_share": 1, "maximum_annual_consolidation": 1,
    }
    assert step["increments"]["violations"] == 3
    assert episode["reward_components"]["violations"] == 3
    assert episode["reward_components"]["smoothness"] == F(9, 10)
    assert episode["reward_components"]["terminal_debt"] == F(2, 5)
    assert episode["reward_components"]["cumulative_real_output"] == F(1)
    assert episode["weighted"] == -F(3) - F(2, 5) + F(1) - F(9, 10)
    assert episode["weighted"] == F(-33, 10)


def test_first_draws_match_the_hand_evaluation():
    den = 2**32 - 1
    state = 6364136223846793005 + 1442695040888963407
    assert state == 7806831264735756412
    assert state < 2**64
    u1 = state // 2**32
    assert u1 == 1817669548
    shock1 = F(2 * u1 - den, den)
    assert shock1 == F(-659628199, 4294967295)
    state = (6364136223846793005 * state + 1442695040888963407) % 2**64
    assert state == _STATE_2
    u2 = state // 2**32
    assert u2 == 2187888307
    shock2 = F(2 * u2 - den, den)
    assert shock2 == F(80809319, 4294967295)
    assert shock_uniform(1, 0) == F(u1, den)
    assert shock_uniform(1, 1) == F(u2, den)
    cfg = _config(
        "1", _initial(),
        {"interest": ["0"]},
        shocks={"growth": "1", "inflation": "1", "interest": "0", "primary_balance": "0"},
    )
    step = replay(cfg, 1, [_action("0")])["steps"][0]
    # Draw order is growth, then inflation, then interest, then the primary balance.
    assert step["shocks"]["growth"] == shock1
    assert step["shocks"]["inflation"] == shock2
    assert step["shocks"]["interest"] == 0
    assert step["shocks"]["primary_balance"] == 0


def test_a_rejected_action_does_not_consume_a_draw():
    cfg = _config(
        "1", _initial(), {"interest": ["0"]},
        shocks={"growth": "1", "inflation": "0", "interest": "0", "primary_balance": "0"},
    )
    env = Env()
    env.reset(cfg, 1)
    with pytest.raises(InputError, match="sum to 1"):
        env.step(_action("0", _shares("1", "1", "1")))
    state, components, done = env.step(_action("0"))
    fresh = replay(cfg, 1, [_action("0")])
    assert state["growth"] == fresh["steps"][0]["state"]["growth"]
    assert components["terminal_debt"] == fresh["reward_components"]["terminal_debt"]
    assert done is True


def test_latam_fixture_five_year_path():
    cfg = json.loads(FIXTURE.read_text())
    schema = _schema("simenv_config.schema.json")
    assert set(cfg) == set(schema["properties"])
    assert cfg["schema_version"] == schema["$id"]
    assert F(cfg["multipliers"]["investment"]) == DEFAULT_INVESTMENT_MULTIPLIER
    assert F(cfg["multipliers"]["primary_balance"]) == DEFAULT_PRIMARY_BALANCE_MULTIPLIER
    # 1/300 is the background paper's "about 1/3 percent of GDP", held for all five years.
    shares = cfg["initial"]["shares"]
    actions = [_action("1/300", shares) for _ in range(5)]
    episode = replay(cfg, 2024, actions)
    out_schema = _schema("simenv_episode.schema.json")
    defs = out_schema["$defs"]
    _keys_match(out_schema, canonical.loads(canonical.dumps(episode)))
    assert episode["schema_version"] == EPISODE_SCHEMA_VERSION
    loaded = canonical.loads(canonical.dumps(episode))
    _keys_match(defs["state"], loaded["initial"])
    _keys_match(defs["step"], loaded["steps"][0])
    _keys_match(defs["components"], loaded["reward_components"])
    assert [step["state"]["year"] for step in episode["steps"]] == [2025, 2026, 2027, 2028, 2029]
    assert verify_episode(cfg, 2024, actions, loaded)["verified"]

    # Year 1, worked from the fixture. Opening investment/GDP is 0.1 * (0.2 - (-0.005)) = 41/2000.
    # At pb 1/300 it is 0.1 * (0.2 - 1/300) = 59/3000. The change is -1/1200.
    # g = 0.02 + (3/2)*(-1/1200) + (-9/10)*(1/120) = 9/800.
    first = episode["steps"][0]
    assert first["state"]["growth"] == F(9, 800)
    assert sum(first["growth_parts"].values(), start=F(0)) == first["state"]["growth"]
    assert first["growth_parts"]["primary_balance"] == F(-9, 10) * F(1, 120)
    assert first["growth_parts"]["investment"] == F(3, 2) * F(-1, 1200)
    pb = F(1, 300)
    pi, g, i = F("0.033"), F(9, 800), F("0.08")
    debt = F("0.55") * (1 + i) / ((1 + pi) * (1 + g)) - pb
    assert first["state"]["debt"] == debt
    fiscal_doc = {
        "schema_version": "clara.core.fiscal/0",
        "initial": {"year": "2024", "debt": "0.55"},
        "years": [{
            "year": "2025",
            "interest": canonical.fraction_str(i),
            "inflation": canonical.fraction_str(pi),
            "growth": canonical.fraction_str(g),
            "primary_balance": canonical.fraction_str(pb),
            "sfa": "0",
        }],
        "shocks": {"growth": "0", "interest": "0", "primary_balance": "0"},
    }
    assert fiscal(fiscal_doc)["years"][0]["debt"] == debt
    # The whole path, with the realised rates, is the same identity.
    years = []
    for step in episode["steps"]:
        state = step["state"]
        spend = state["spending"]
        assert sum(spend.values(), start=F(0)) == state["primary_spending"]
        assert sum(state["shares"].values(), start=F(0)) == 1
        assert sum(step["constraint_hits"].values()) == step["increments"]["violations"]
        assert sum(step["growth_parts"].values(), start=F(0)) == state["growth"]
        years.append({
            "year": str(state["year"]),
            "interest": canonical.fraction_str(state["interest"]),
            "inflation": canonical.fraction_str(state["inflation"]),
            "growth": canonical.fraction_str(state["growth"]),
            "primary_balance": canonical.fraction_str(state["primary_balance"]),
            "sfa": "0",
        })
    whole = {
        "schema_version": "clara.core.fiscal/0",
        "initial": {"year": "2024", "debt": "0.55"},
        "years": years,
        "shocks": {"growth": "0", "interest": "0", "primary_balance": "0"},
    }
    fiscal_debts = [row["debt"] for row in fiscal(whole)["years"]]
    assert fiscal_debts == [step["state"]["debt"] for step in episode["steps"]]
    # First-year consolidation is 1/120, under the 0.01 cap. Shares do not move.
    # Later years hold the primary balance, so smoothness of the episode is 1/120.
    assert episode["reward_components"]["violations"] == 0
    assert episode["reward_components"]["smoothness"] == F(1, 120)
    totals = episode["reward_components"]
    assert totals == episode["steps"][-1]["reward_components"]
    assert sum((step["increments"]["real_output"] for step in episode["steps"]), start=F(0)) == totals["cumulative_real_output"]
    assert episode["weighted"] == (
        -totals["violations"] - totals["terminal_debt"] + totals["cumulative_real_output"] - totals["smoothness"]
    )


def test_step_after_done_and_a_short_action_list_are_refused():
    cfg = _config("1", _initial(), {"interest": ["0"]})
    env = Env()
    env.reset(cfg, 0)
    env.step(_action("0"))
    with pytest.raises(InputError, match="done"):
        env.step(_action("0"))
    with pytest.raises(InputError, match="actions"):
        replay(cfg, 0, [])
