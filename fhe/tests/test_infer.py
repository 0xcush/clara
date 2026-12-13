"""Encrypted inference: training reproduces the model card's hashes, the eval subset is fixed, the encrypted
logits match the plaintext poly model, and the trainer's gradients are right."""

import math
import re
from pathlib import Path

import numpy as np
import pytest

import bench_infer
from clara_fhe import backend, data, infer, poly, train
from clara_fhe.models import arrays, block, digest, mlp

CARD = (Path(__file__).resolve().parents[1] / "MODEL_CARD.md").read_text()
MODELS = {"mlp": mlp, "block": block}


def card(key: str) -> str:
    m = re.search(rf"{re.escape(key)}: `([0-9a-f]{{64}})`", CARD)
    assert m, f"MODEL_CARD.md has no `{key}`"
    return m.group(1)


@pytest.fixture(scope="session")
def trained():
    return {name: train.train(name, log=lambda m: None) for name in train.MODELS}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_training_reproduces_model_card(trained, name):
    params, acts, summary = trained[name]
    assert summary["weights_sha256"] == digest(arrays(params, acts)) == card(f"weights sha256 ({name})")


def test_training_is_bit_reproducible(trained):
    params, acts, summary = train.train("mlp", log=lambda m: None)
    assert summary["weights_sha256"] == trained["mlp"][2]["weights_sha256"]
    for k, v in trained["mlp"][0].items():
        assert np.array_equal(params[k], v)


def test_eval_subset_is_fixed():
    x, y = data.eval_subset(data.QUICK_EVAL)
    assert data.digest(x, y) == card(f"eval sha256 (n = {data.QUICK_EVAL})")
    xf, yf = data.eval_subset(data.N_EVAL)
    assert data.digest(xf, yf) == card(f"eval sha256 (n = {data.N_EVAL})")
    assert np.array_equal(xf[:data.QUICK_EVAL], x) and np.array_equal(yf[:data.QUICK_EVAL], y)
    assert data.digest(*data.splits()["train"]) == card("train sha256")


@pytest.mark.parametrize("name", sorted(MODELS))
def test_encrypted_logits_match_poly(trained, name):
    params, acts, _ = trained[name]
    x, _ = data.eval_subset(4)
    plain, _ = MODELS[name].forward(params, x, acts, "poly")
    pl = infer.plan(name, x, params, acts)
    np.testing.assert_allclose(pl.shadow_logits, plain, rtol=0, atol=1e-10)
    be = backend.make("tenseal", infer.ckks_params(pl))
    be.keygen()
    enc, _, _ = infer.run(name, be, x, params, acts)
    assert np.max(np.abs(enc - plain)) <= bench_infer.TOLERANCE[name]
    assert np.array_equal(np.argmax(enc, 1), np.argmax(plain, 1))


@pytest.mark.parametrize("name", sorted(MODELS))
def test_factored_form_matches_coefficients(trained, name):
    t = np.linspace(-1.0, 1.0, 1001)
    for a in trained[name][1].values():
        f = poly.factor(a.coef)
        np.testing.assert_allclose(f(t), poly.horner(a.coef, t), rtol=0, atol=1e-9)
        assert f.depth == poly.depth(a.degree)


def test_deterministic_functions_match_libm():
    x = np.linspace(-7.0, 7.0, 2001)
    assert np.max(np.abs(poly.erf(x) - np.vectorize(math.erf)(x))) < 1e-13
    assert np.max(np.abs(poly.exp(x) / np.exp(x) - 1)) < 1e-14
    th = np.linspace(0.0, math.pi, 101)
    assert np.max(np.abs(poly.cos(th) - np.cos(th))) < 1e-14


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("mode", ["exact", "poly"])
def test_gradients_match_finite_differences(name, mode):
    model = MODELS[name]
    x, y = data.glyphs(5, 6)
    p = model.init(3)
    acts = {"gelu": poly.fit("gelu", -2.0, 2.0, 4, 0.05), "exp": poly.fit("exp", -1.0, 1.0, 2, 0.05),
            "inv": poly.fit("inv", 5.0, 12.0, 2, 0.05)}
    target = train.onehot(y)

    def loss(q):
        lg, cache = model.forward(q, x, acts, mode)
        return float(np.sum((lg - target) ** 2)) / len(x), lg, cache

    _, lg, cache = loss(p)
    g = model.backward(p, cache, 2.0 * (lg - target) / len(x), acts, mode)
    for k in p:
        idx = np.unravel_index(5 % p[k].size, p[k].shape)
        h = 1e-6
        q = {a: b.copy() for a, b in p.items()}
        q[k][idx] += h
        up = loss(q)[0]
        q[k][idx] -= 2 * h
        num = (up - loss(q)[0]) / (2 * h)
        assert abs(num - g[k][idx]) <= 1e-6 * max(1.0, abs(num)), k


def test_tc128_table_matches_seal():
    import tenseal.sealapi as s
    for n, bits in bench_infer.TC128_MAX_BITS.items():
        assert s.CoeffModulus.MaxBitCount(n, s.SEC_LEVEL_TYPE.TC128) == bits


def _seeded_context(seed):
    import tenseal.sealapi as s
    p = s.EncryptionParameters(s.SCHEME_TYPE.CKKS)
    p.set_poly_modulus_degree(8192)
    p.set_coeff_modulus(s.CoeffModulus.Create(8192, [60, 40, 40, 60]))
    if seed is not None:
        p.set_random_generator(s.Blake2xbPRNGFactory([seed] * 8))
    return s, s.SEALContext(p, True, s.SEC_LEVEL_TYPE.TC128)


def _bytes(obj, tmp_path):
    f = tmp_path / "obj"
    obj.save(str(f))
    return f.read_bytes()


@pytest.mark.parametrize("seed", [7, None], ids=["seeded", "csprng"])
def test_seal_seeding_reuses_one_stream(seed, tmp_path):
    # Why bench_infer does not seed (SEEDING): a seeded factory repeats its stream on every draw.
    s, ctx = _seeded_context(seed)
    kg = s.KeyGenerator(ctx)
    pk = s.PublicKey()
    kg.create_public_key(pk)
    pt = s.Plaintext()
    s.CKKSEncoder(ctx).encode([1.0] * 8, ctx.first_parms_id(), 2.0 ** 40, pt)
    enc = s.Encryptor(ctx, pk)
    a, b = s.Ciphertext(ctx), s.Ciphertext(ctx)
    enc.encrypt(pt, a)
    enc.encrypt(pt, b)
    rk = s.RelinKeys()
    kg.create_relin_keys(rk)
    comps = [k.data().dyn_array() for k in rk.data()[0]]
    half = comps[0].size() // 2
    masks = [[d.at(half + i) for i in range(0, half, 97)] for d in comps]
    reused = seed is not None
    assert (_bytes(a, tmp_path) == _bytes(b, tmp_path)) is reused
    assert (masks[0] == masks[1]) is reused


def test_bench_refuses_seed(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["bench_infer.py", "--out", "unused", "--seed", "0"])
    with pytest.raises(SystemExit):
        bench_infer.main()
    assert "cannot be seeded" in capsys.readouterr().err


def test_encryption_error_summary():
    errs = [{"max_abs": m, "mean_abs": m / 10, "argmax_agreement": 1.0} for m in (3e-7, 5e-7, 4e-7, 9e-7, 2e-7)]
    e = bench_infer.enc_summary(errs, 1e-6)
    assert e["max_abs"] == 9e-7 and e["mean_abs"] == 9e-8 and e["within"]
    assert e["median_max_abs"] == 4e-7 and e["range_max_abs"] == [2e-7, 9e-7] and e["runs"] == 5
    assert not bench_infer.enc_summary(errs, 5e-7)["within"]
