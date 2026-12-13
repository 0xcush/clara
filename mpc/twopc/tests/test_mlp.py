"""End-to-end MLP logits match plaintext poly forward within the fixed-point bound."""

from __future__ import annotations

import numpy as np
import pytest

from clara_fhe import data
from clara_fhe.models import mlp
from clara_fhe.poly import Approx, cheb_fit, gelu
from clara_twopc.fixed import FRAC_BITS
from clara_twopc.session import run_mlp_session

# Horner degree d → d elementwise truncs; plus affine mul_const trunc; plus 2 matmul
# truncs. Each SecureML success contributes ≤ 1 ulp = 2^{-FRAC}.
_GELU_DEGREE = 4
_N_TRUNCS = _GELU_DEGREE + 1 + 2
FIXED_POINT_BOUND = _N_TRUNCS * (2.0 ** (-FRAC_BITS)) * 8  # margin for encode + matmul sum


@pytest.fixture(scope="module")
def mlp_bundle():
    params = mlp.init(11)
    acts = {
        "gelu": Approx("gelu", -1.7, 1.7, cheb_fit(gelu, -1.7, 1.7, _GELU_DEGREE)),
    }
    x, _ = data.eval_subset(data.QUICK_EVAL)
    return params, acts, x


def test_mlp_logits_within_fixed_point_bound(mlp_bundle):
    params, acts, x = mlp_bundle
    plain, _ = mlp.forward(params, x, acts, "poly")
    out = run_mlp_session(params, acts, x, seed=42)
    err = float(np.max(np.abs(out["logits"] - plain)))
    assert err <= FIXED_POINT_BOUND, f"max abs {err} > bound {FIXED_POINT_BOUND}"
