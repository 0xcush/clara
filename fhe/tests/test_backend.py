"""Each primitive against numpy on every installed backend, loose tolerance (bounds: test_agg)."""

import numpy as np
import pytest

from clara_fhe import backend
from clara_fhe.backend import Params

TOL = 1e-4


@pytest.fixture(params=backend.available() + sorted(backend.OPT_IN))
def be(request):
    if request.param in backend.OPT_IN:
        if request.param not in request.config.getoption("--opt-in-backend"):
            pytest.skip(f"{request.param} is opt-in: --opt-in-backend {request.param}")
        if not backend.importable(request.param):
            pytest.skip(f"{request.param} not installed")
    b = backend.make(request.param, Params(depth=2, slots=16, rotations=(1, 2, 4, 8, 3, -5)))
    b.keygen()
    yield b
    b.close()


def test_primitives(be):
    g = np.random.default_rng(7)
    x, y = g.uniform(-4, 4, 16), g.uniform(-4, 4, 16)
    cx, cy = be.encrypt(x), be.encrypt(y)
    np.testing.assert_allclose(be.decrypt(cx, 16), x, atol=TOL)
    np.testing.assert_allclose(be.decrypt(be.add(cx, cy), 16), x + y, atol=TOL)
    np.testing.assert_allclose(be.decrypt(be.add_plain(cx, y), 16), x + y, atol=TOL)
    np.testing.assert_allclose(be.decrypt(be.mul_plain(cx, y), 16), x * y, atol=TOL)
    np.testing.assert_allclose(be.decrypt(be.mul(cx, cy), 16), x * y, atol=TOL)
    # Depth 2, and an add across levels and scales.
    sq = be.mul(be.mul(cx, cy), cy)
    np.testing.assert_allclose(be.decrypt(sq, 16), x * y * y, atol=1e-3)
    np.testing.assert_allclose(be.decrypt(be.add(sq, cx), 16), x * y * y + x, atol=1e-3)


def test_rotate_and_sum(be):
    x = np.arange(1.0, 9.0)
    c = be.encrypt(x)
    np.testing.assert_allclose(be.decrypt(be.rotate(c, 3), 5), x[3:], atol=TOL)
    # Right rotation by 5 within 16 slots: slot 5 now holds x[0].
    np.testing.assert_allclose(be.decrypt(be.rotate(c, -5), 13)[5:], x, atol=TOL)
    assert be.decrypt(be.sum(c, 8), 1)[0] == pytest.approx(36.0, abs=TOL)


def test_info_reports_128_bit(be):
    info = be.info()
    if be.name != "desilofhe":  # DESILO reports no security level
        assert "128" in info.security
    assert info.ring_dim >= max(2 * info.slots, backend.RING_DIM)
    assert info.depth == 2


def test_sizes_exclude_secret_key(be):
    sizes = be.key_bytes()
    assert set(sizes) == {"public", "relin", "rotation"}
    assert all(v > 0 for v in sizes.values())
    assert be.ciphertext_bytes(be.encrypt([1.0])) > 0
