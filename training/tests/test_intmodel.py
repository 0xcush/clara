"""Integer Gemma 4: exactness of the primitives, backend/thread/batch determinism, commitment, tables, fidelity,
clamping. CPU only, tiny random configs built from transformers, no downloads."""

import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from transformers.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.models.gemma4_unified import Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig

from clara_train.intmodel import (
    IntModel,
    NumpyOps,
    QuantConfig,
    TorchOps,
    extract,
    fidelity,
    float_forward,
    quantize,
    tables,
)
from clara_train.intmodel.ops import lim

V = 512
PATTERN = ["sliding_attention"] * 5 + ["full_attention"]
COMMON = dict(vocab_size=V, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
              head_dim=16, global_head_dim=32, sliding_window=8, final_logit_softcapping=30.0,
              max_position_embeddings=256)


def e_style():
    """E4B's layout in miniature: per-layer embeddings, 5:1 local/global, the second half sharing KV."""
    return Gemma4TextConfig(**COMMON, num_hidden_layers=12, layer_types=PATTERN * 2, num_kv_shared_layers=6,
                            hidden_size_per_layer_input=16, vocab_size_per_layer_input=V)


def g12_style():
    """12B's layout in miniature: no per-layer embeddings, 5:1, k = v on global layers with one global KV head."""
    return Gemma4UnifiedTextConfig(**COMMON, num_hidden_layers=6, layer_types=PATTERN, attention_k_eq_v=True,
                                   num_global_key_value_heads=1)


def build(kind):
    torch.manual_seed(0)
    if kind == "e":
        m = Gemma4ForCausalLM(e_style())
    else:
        m = Gemma4UnifiedForCausalLM(g12_style())
    # Gemma 4 attends with scaling 1.0 and leaves the temperature to the trained q/k norm gains. Random init sets
    # those gains to 1, so scores have standard deviation ~sqrt(head_dim) and the softmax is nearly one-hot: any
    # perturbation flips it. Gains of head_dim^-1/4 on q and k restore the usual 1/sqrt(head_dim) temperature.
    with torch.no_grad():
        for layer in m.model.layers:
            at = layer.self_attn
            at.q_norm.weight.mul_(at.head_dim ** -0.25)
            if not at.is_kv_shared_layer:
                at.k_norm.weight.mul_(at.head_dim ** -0.25)
    return m.eval().float()


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(scope="module", params=["e", "g12"])
def tiny(request):
    m = build(request.param)
    return request.param, m, quantize(m, QuantConfig(weight_bits=8, act_bits=16))


def seqs(n, t=32, seed=100):
    rng = np.random.default_rng(seed)
    return rng.integers(0, V, size=(n, t), dtype=np.int64)


# --- primitives ---------------------------------------------------------------------------------------------------


def test_rounding_and_isqrt_exact_on_both_backends():
    a = np.arange(-9, 10, dtype=np.int64)
    # Python's round of a Fraction is round-half-to-even
    want_shift = np.array([round(Fraction(x, 2)) for x in a.tolist()], dtype=np.int64)
    want_div = np.array([round(Fraction(x, 6)) for x in a.tolist()], dtype=np.int64)
    rng = np.random.default_rng(0)
    v = np.concatenate([np.arange(0, 300), rng.integers(0, 1 << 62, 2000),
                        np.array([(1 << 31) ** 2 - 1, (1 << 31) ** 2 - 1 + 0, 4611686014132420609, (1 << 62) - 1])])
    v = v.astype(np.int64)
    sq = np.array([k * k for k in rng.integers(0, 1 << 31, 500).tolist()], dtype=np.int64)
    v = np.concatenate([v, sq, sq - 1, sq + 1]).clip(0, (1 << 62) - 1)
    want_sqrt = np.array([math.isqrt(int(x)) for x in v.tolist()], dtype=np.int64)
    for o in (NumpyOps(), TorchOps()):
        assert np.array_equal(o.numpy(o.rne_shift(o.asarray(a), 1)), want_shift)
        assert np.array_equal(o.numpy(o.rne_div(o.asarray(a), o.asarray(np.full_like(a, 6)))), want_div)
        assert np.array_equal(o.numpy(o.requant(o.asarray(a), -3)), a * 8)
        k = o.asarray(np.array([1, -2] * 9 + [1]))
        assert np.array_equal(o.numpy(o.requant(o.asarray(a), k)),
                              np.where(np.arange(19) % 2 == 0, want_shift, a * 4))
        assert np.array_equal(o.numpy(o.isqrt(o.asarray(v))), want_sqrt)


def test_f64_matmul_is_exact_at_the_bound():
    """The chunked float64 product equals the int64 product where one unchunked float64 GEMM would round."""
    rng = np.random.default_rng(1)
    amax, bmax = (1 << 20) - 1, (1 << 20) - 1
    a = rng.integers(-amax, amax + 1, size=(3, 70000)).astype(np.int64)
    a[:, :] = np.where(a >= 0, amax, -amax)
    b = np.where(rng.integers(0, 2, size=(70000, 2)) == 1, bmax, -bmax).astype(np.int64)
    b[:, 0] = np.sign(a[0]) * bmax  # entry (0, 0) sums 70000 terms of ~2^40: past 2^53
    exact = a @ b
    assert abs(int(exact[0, 0])) > 1 << 53
    for o in (NumpyOps("f64"), TorchOps()):
        assert np.array_equal(o.numpy(o.matmul(o.asarray(a), o.asarray(b), amax, bmax)), exact)


# --- architecture ---------------------------------------------------------------------------------------------------


def test_float_mirror_matches_transformers(tiny):
    """The graph the integer model follows, run in float64, is the transformers module."""
    _, m, _ = tiny
    s = seqs(2, 24, seed=5)
    with torch.no_grad():
        hf = m(input_ids=torch.as_tensor(s), use_cache=False).logits.double().numpy()
    arch, p = extract(m)
    _, capped, _, _ = float_forward(arch, p, s)
    assert np.abs(capped - hf).max() < 1e-4


# --- determinism ----------------------------------------------------------------------------------------------------


def test_numpy_and_torch_logits_identical(tiny):
    _, _, im = tiny
    s = seqs(2, 32, seed=7)
    ref = im.forward(s, backend="numpy")
    for backend in ("numpy-f64", "torch"):
        r = im.forward(s, backend=backend)
        assert np.array_equal(r.lam, ref.lam) and np.array_equal(r.logits, ref.logits)
        assert np.array_equal(r.tokens, ref.tokens) and r.saturation == ref.saturation


def test_torch_threads_and_batch_identical(tiny):
    _, _, im = tiny
    s = seqs(3, 32, seed=11)
    torch.set_num_threads(1)
    one = im.forward(s, backend="torch")
    torch.set_num_threads(4)
    try:
        four = im.forward(s, backend="torch")
    finally:
        torch.set_num_threads(1)
    assert np.array_equal(one.lam, four.lam) and np.array_equal(one.logits, four.logits)
    for b in range(3):
        single = im.forward(s[b:b + 1], backend="torch")
        assert np.array_equal(single.lam[0], one.lam[b]) and np.array_equal(single.logits[0], one.logits[b])


def test_four_bit_and_power_of_two_scales_run_exactly():
    m = build("g12")
    s = seqs(1, 16, seed=3)
    for cfg in (QuantConfig(weight_bits=4), QuantConfig(weight_bits=4, weight_scale="pow2", weight_granularity="matrix"),
                QuantConfig(weight_bits=8, act_bits=12, weight_scale="pow2")):
        im = quantize(m, cfg)
        qmax = max(int(np.abs(v).max()) for k, v in im.arrays.items() if k.endswith(".w"))
        # integer scales reach the full range; a power-of-two scale may stop below it
        assert qmax == lim(cfg.weight_bits) if cfg.weight_scale == "int" else 0 < qmax <= lim(cfg.weight_bits)
        a, b = im.forward(s), im.forward(s, backend="torch")
        assert np.array_equal(a.lam, b.lam) and np.array_equal(a.logits, b.logits)


# --- commitment -----------------------------------------------------------------------------------------------------


def test_commitment_stable_across_save_load_and_bound_to_weights(tiny, tmp_path):
    _, _, im = tiny
    c = im.commitment()
    assert c == im.commitment() and c.startswith("sha256:")
    assert im.save(tmp_path / "a") == c
    back = IntModel.load(tmp_path / "a")
    assert back.commitment() == c
    s = seqs(1, 16, seed=13)
    assert np.array_equal(back.forward(s).logits, im.forward(s).logits)

    arrays = {k: v.copy() for k, v in im.arrays.items()}
    w = arrays["L0.q.w"]
    w.flat[5] = w.flat[5] + (1 if w.flat[5] < lim(8) else -1)
    assert IntModel(im.arch, im.cfg, im.sites, im.kinds, im.consts, arrays).commitment() != c
    sites = dict(im.sites, **{"L0.q": im.sites["L0.q"] + 1})
    assert IntModel(im.arch, im.cfg, sites, im.kinds, im.consts, im.arrays).commitment() != c

    tampered = {k: v.copy() for k, v in im.arrays.items()}
    tampered["final_norm.g"][0] += 1
    np.savez(tmp_path / "a" / "arrays.npz", **tampered)
    with pytest.raises(ValueError, match="commitment"):
        IntModel.load(tmp_path / "a")


# --- tables ---------------------------------------------------------------------------------------------------------

# sha256 of each table's little-endian int64 bytes; a change here is a change of the model's arithmetic
PINNED = {
    "exp(15,8)": "0c397d1b1f54c0f43ae25781b7c54f2d3792625787611182931dc63c9ba1a573",
    "gelu(12)": "8782a02bedbaf6f738aea3bda16fa63806a6e758f74bafae6e710ba0cd4016ae",
    "softcap(30,8)": "7eda77084fb2e6be74192d817b9f1056550aae81e7716e0dfd4f1e647caf6d5b",
    "rope": "ab9ce30468dac5a86983f1d5058d122ac946b409909c8c01f8bd05bbb26ede47",
}
ROPE_FREQ = tuple(int(b) for b in (1.0 / 10000.0 ** (np.arange(0, 16, 2) / 16)).astype(np.float32).view(np.uint32))


def fresh_tables():
    return {
        "exp(15,8)": tables.exp_table.__wrapped__(15, 8),
        "gelu(12)": tables.gelu_table.__wrapped__(12, tables.gelu_span(12, lim(16))),
        "softcap(30,8)": tables.softcap_table.__wrapped__(30.0, 8),
        "rope": np.concatenate(tables.rope_tables.__wrapped__(ROPE_FREQ, 64, 14), axis=1),
    }


def test_tables_reproduce_the_same_bytes():
    a, b = fresh_tables(), fresh_tables()
    for k in a:
        assert a[k].tobytes() == b[k].tobytes()
        assert tables.digest(a[k]) == PINNED[k], k


def test_tables_within_half_a_unit_of_the_real_function():
    tol = 0.5 + 1e-6  # the float64 reference itself carries ~1e-12 error
    ex = tables.exp_table(15, 8)
    u = np.arange(len(ex))
    assert ex[-1] == 0 and ex[-2] > 0 and ex[0] == 1 << 15
    assert np.abs(ex - 2.0 ** 15 * np.exp(-u / 256)).max() <= tol

    f = 12
    span = tables.gelu_span(f, lim(16))
    g = tables.gelu_table(f, span)
    x = np.arange(-span, span) / 2.0 ** f
    ref = 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
    assert np.abs(g - ref * 2.0 ** f).max() <= tol
    # outside the table the rule is the identity above and zero below; both within half a unit there too
    for c in (span, span + 100, -span - 1, -span - 100):
        xc = c / 2.0 ** f
        gc = 0.5 * xc * (1 + math.tanh(math.sqrt(2 / math.pi) * (xc + 0.044715 * xc ** 3))) * 2.0 ** f
        assert abs((c if c >= span else 0) - gc) <= tol

    t = tables.softcap_table(30.0, 8)
    sp = tables.softcap_span(30.0, 8)
    z = np.arange(-sp, sp + 1)
    assert np.abs(t - 256 * 30 * np.tanh(z / (256 * 30))).max() <= tol
    assert t[0] == -t[-1] == -(256 * 30)

    c, s = tables.rope_tables(ROPE_FREQ, 64, 14)
    w = np.array(ROPE_FREQ, dtype=np.uint32).view(np.float32).astype(np.float64)
    ang = np.arange(64)[:, None] * w[None, :]
    assert np.abs(c - 2.0 ** 14 * np.cos(ang)).max() <= tol
    assert np.abs(s - 2.0 ** 14 * np.sin(ang)).max() <= tol


# --- fidelity and clamping ------------------------------------------------------------------------------------------


def test_fidelity_8bit_weights_16bit_activations(tiny):
    kind, m, im = tiny
    rep = fidelity(im, m, list(seqs(64, 32, seed=1000)))
    s = rep.summary()
    print(f"\n[{kind}] agree {s['agree_rate']:.4f} over {s['positions']} positions; by margin "
          + ", ".join(f"[{b['margin'][0]},{b['margin'][1]}): {b['disagree']}/{b['n']}" for b in s["by_margin"])
          + f"; saturated {s['saturated']}/{s['activations']}")
    assert s["positions"] == 64 * 32
    assert s["agree_rate"] >= 0.90
    wide = [b for b in s["by_margin"] if b["margin"][0] >= 0.1]
    assert sum(b["disagree"] for b in wide) <= 0.01 * max(1, sum(b["n"] for b in wide))


def test_width_parameters_clamp_and_count():
    m = build("g12")
    im = quantize(m, QuantConfig(weight_bits=8, act_bits=12))
    s = seqs(1, 16, seed=17)
    base = im.forward(s, trace=True)
    assert base.saturation["L0.gate"][0] == 0
    # four more fraction bits on one site: its values overflow 12 bits and must saturate at +-2047
    hot = IntModel(im.arch, im.cfg, dict(im.sites, **{"L0.gate": im.sites["L0.gate"] + 4}), im.kinds, im.consts,
                   im.arrays)
    r = hot.forward(s, trace=True)
    vals, _ = r.trace["L0.gate"]
    n_sat = int(np.sum(np.abs(vals) == lim(12)))
    assert r.saturation["L0.gate"][0] > 0 and np.abs(vals).max() == lim(12)
    assert r.saturation["L0.gate"][0] <= n_sat
    assert r.saturation["L0.gate"][1] == vals.size
    rt = hot.forward(s, backend="torch")
    assert rt.saturation == r.saturation and np.array_equal(rt.logits, r.logits)
    # the residual width clamps the same way
    narrow = quantize(m, QuantConfig(weight_bits=8, act_bits=12, resid_bits=12))
    hot = IntModel(narrow.arch, narrow.cfg, dict(narrow.sites, **{"L0.resid_ff": narrow.sites["L0.resid_ff"] + 4}),
                   narrow.kinds, narrow.consts, narrow.arrays)
    assert hot.forward(s).saturation["L0.resid_ff"][0] > 0
