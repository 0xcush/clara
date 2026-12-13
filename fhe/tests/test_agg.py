from fractions import Fraction

import numpy as np
import pytest
from conftest import FIXTURES

from clara_fhe import agg, backend
from clara_fhe.backend import DecryptionError
from clara_fhe.bounds import Terms

SEED, BATCH = 1234, 3
WORKLOADS = {w.name: w for w in agg.workloads(FIXTURES)}


@pytest.fixture(scope="module")
def runs():
    """One keyed backend per (backend, workload), shared by the tests of this module."""
    cache = {}
    yield cache
    for be, _ in cache.values():
        be.close()


def keyed(runs, backend_name, wl):
    key = (backend_name, wl.name)
    if key not in runs:
        be = backend.make(backend_name, wl.params())
        be.keygen()
        runs[key] = (be, Terms(be.noise_model()))
    return runs[key]


@pytest.mark.parametrize("name", sorted(WORKLOADS))
def test_within_predicted_bound(runs, backend_name, name):
    wl = WORKLOADS[name]
    be, t = keyed(runs, backend_name, wl)
    for inst in wl.instances(SEED, BATCH):
        c = agg.check(wl, be, inst, agg.run_one(wl, be, inst), t)
        assert c.ok, c


@pytest.mark.parametrize("name", sorted(WORKLOADS))
def test_float64_reference_matches_exact(name):
    wl = WORKLOADS[name]
    for inst in wl.instances(SEED, BATCH):
        exact = np.array([float(e) for e in inst.exact])
        np.testing.assert_allclose(wl.numpy(inst), exact, rtol=1e-12, atol=1e-12)


def test_budget_totals_match_core(runs, backend_name):
    """Fixture optima spend the whole budget (see each fixture's comment); the encrypted total agrees."""
    from clara_core import canonical

    wl = WORKLOADS["budget"]
    be, t = keyed(runs, backend_name, wl)
    insts = {i.tag: i for i in wl.instances(SEED, 0)}
    # fixtures without an optimal, verified LP certificate (infeasible, milp_*) are dropped
    assert set(insts) == {"budget_bounds", "budget_groups", "budget_small", "degenerate", "lp_ranging"}
    for tag, inst in insts.items():
        doc = canonical.loads((FIXTURES / f"{tag}.json").read_bytes())
        assert inst.exact[0] == Fraction(doc["budget"])
        got = agg.run_one(wl, be, inst)[0]
        assert abs(Fraction(float(got)) - inst.exact[0]) <= Fraction(float(wl.bound(t, inst)[0]))


def test_budget_takes_only_budget_fixtures():
    from clara_core import canonical
    from clara_core.lp.schema import INPUT_SCHEMA_VERSIONS

    tags = {i.tag for i in WORKLOADS["budget"].instances(SEED, 0)}
    assert tags
    versions = {p.stem: canonical.loads(p.read_bytes()).get("schema_version") for p in FIXTURES.glob("*.json")}
    assert tags <= set(versions)
    assert all(versions[t] in INPUT_SCHEMA_VERSIONS for t in tags)


def test_wrong_key_does_not_decrypt(runs, backend_name):
    wl = WORKLOADS["wsum_plain"]
    be, t = keyed(runs, backend_name, wl)
    inst = wl.instances(SEED, 1)[0]
    ct = wl.evaluate(be, wl.encrypt(be, inst), inst)
    try:
        got = wl.decrypt(be, ct, be.other_secret_key())
    except DecryptionError:
        return
    assert abs(float(got[0]) - float(inst.exact[0])) > float(wl.bound(t, inst)[0])


def test_neumann_truncation_is_bounded():
    for inst in WORKLOADS["io_neumann"].instances(SEED, BATCH):
        assert inst.extra["truncation_max_abs"] <= inst.extra["truncation_bound"]


def test_inverse_is_exact():
    g = np.random.default_rng(3)
    a = agg.frac(agg.leontief(g, 5, 0.3, 0.6))
    m = [[Fraction(int(i == j)) - a[i][j] for j in range(5)] for i in range(5)]
    inv = agg.finverse(m)
    for i in range(5):
        for j in range(5):
            assert sum(m[i][k] * inv[k][j] for k in range(5)) == int(i == j)


def test_inputs_are_seeded():
    for wl in WORKLOADS.values():
        a, b = wl.instances(SEED, 2), wl.instances(SEED, 2)
        assert [i.exact for i in a] == [i.exact for i in b]
