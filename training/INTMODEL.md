# Integer Gemma 4 (`clara_train/intmodel`)

A pure-integer prefill of the Gemma 4 text decoder, for two later uses: deterministic replay (an auditor re-runs the
open model on a CPU and checks an answer token by token) and a zero-knowledge proof of inference in the style of
FlashProve (https://github.com/anthropics/FlashProve, `docs/model.md`, Apache-2.0). It covers the Gemma 4 text
decoders as transformers 5.19 implements them: `Gemma4ForCausalLM` (E2B/E4B: per-layer embeddings, KV sharing) and
`Gemma4UnifiedForCausalLM` (12B: k = v on global layers), as well as the language model inside a
`*ForConditionalGeneration` checkpoint. E4B is the deliverable and 12B the reference.

```python
from clara_train.intmodel import QuantConfig, quantize, fidelity, IntModel

im = quantize(hf_model_or_dir, QuantConfig(weight_bits=8, act_bits=16, calib=eval_token_lists))
res = im.forward(tokens, backend="torch:cuda")   # or "numpy" (reference), "numpy-f64", "torch"
im.commitment()                                  # "sha256:..." over the canonical serialisation
im.save(dir); IntModel.load(dir)                 # load re-derives and checks the commitment
fidelity(im, hf_model, token_lists).summary()   # integer vs float greedy agreement by float margin
```

## Arithmetic

Every value is an int64 integer `a` standing for `a * 2^-f`. The exponent `f` belongs to a named *site* (`L3.q`,
`L3.resid_ff`, ...) and is fixed when the model is quantised. Each site has a width, and its values are clamped to
`+-(2^(w-1) - 1)`. Every clamp is counted in `IntResult.saturation[site] = [saturated, total]`. Accumulators are
int64, and every product and sum below is bounded statically under 2^62. A linear layer checks its bound at run time
and raises before it could overflow.

Rounding has one rule: **round half to even**, both for `rne(a * 2^-k)` (a right shift) and for `rne(a / b)`. A
rescale by `2^-k` with `k <= 0` is an exact left shift. Nothing else rounds.

| Op | Integer formula | Widths | Rounding | Table / rule |
|---|---|---|---|---|
| Weight | `W ~ Wq * m_r * 2^-s_r`: `Wq` symmetric, `+-(2^(b-1)-1)`; per row (default) or per matrix; `m_r` an integer of 16 bits (`"int"`), or the scale is a power of two (`"pow2"`) | `b` = 8 by default, 2..16 (4 tested) | `Wq = rne(W / scale)` | constant multipliers (embedding `sqrt(d)`, PLE scales) folded into `m_r` |
| Embedding | `x = rne(Wq[tok] * m_tok * 2^-(s_tok - f))` | resid | rne | tied embedding: one `Wq`, two scale sets (`embed`, `head`) |
| Linear | `acc = x @ Wq^T` (exact), `y = rne(acc * m_r * 2^-(s_r + f_x - f_y))` | inputs act, output per site | rne | |
| RMSNorm | `V = sum x^2 + E`, `E = max(1, rne(eps * n * 2^(2 f_x)))`; `sigma = isqrt(V * 4^t)` with `t = floor((62 - bitlen(Vmax)) / 2)` from the static bound; `R = rne(2^60 / sigma)`; `u = rne(x R 2^-(60 - t - 30))`; `y = rne(u G 2^-(30 + e_g - f_y))` | `u` at 2^-30 relative to `sqrt(V)`; gains `G` 16 bits | rne; `isqrt` exact floor | `G = rne(w * sqrt(n) * c * 2^e_g)`: the gain, `sqrt(n)` and any folded constant `c`; `v_norm` has `w = 1` |
| RoPE | `(x1, x2) -> rne((C x1 - S x2, S x1 + C x2) * 2^-(14 + f_x - f_y))`, rotate-half pairs `(i, i + D/2)` | act | rne | `rope/v1`: `C = rne(2^14 cos(t w_i))`, `S = rne(2^14 sin(t w_i))`; `w_i` the float32 inverse frequencies of the module, read exactly; Taylor series and angle-addition recurrence in Q100 |
| Scores | `s_ij = q_i . k_j` (exact), scaling 1.0 as in Gemma 4 | int64 | none | |
| Softmax | over allowed `j` (causal, and `j > i - W` on sliding layers): `m_i = max s_ij`; `u = min(rne((m_i - s_ij) 2^-(f_q + f_k - 8)), U0)`; `e = EX[u]`; `Z = sum e`; `o = rne(sum e v / Z)` | `e` <= 2^15, `o` at `f_v` | rne | `exp/v1`: `EX[u] = rne(2^15 exp(-u / 2^8))` for `u < U0 = 2840`, `EX[U0] = 0` |
| GQA | query head `h` reads KV head `floor(h / (H / H_kv))` | | | |
| GELU-tanh | `y = G_f[x + L]` for `-L <= x < L`, `y = x` above and `0` below; output at the input's exponent | act | rne | `gelu-tanh/v1`: `L = min(ceil(8 * 2^f), lim + 1)`, `G_f[c + L] = rne(2^f gelu_tanh(c / 2^f))`; outside `[-8, 8)` the identity and zero are each within half a unit |
| Gated product | `rne(a b 2^-(f_a + f_b - f))` | act | rne | |
| Residual add | `rne(a 2^-(f_a - f)) + rne(b 2^-(f_b - f))` | resid, 24 bits | rne | |
| `layer_scalar`, constants | `rne(x m 2^-(s + f_x - f))`, `c ~ m 2^-s`, `m` 16 bits | resid | rne | |
| Logits | head linear into `lam` | 24 bits | rne | |
| Soft-capping | `z = rne(lam 2^-(f - 8))`, `T[clip(z, -L, L) + L]` | output at 2^-8 | rne | `softcap/v1`: `T[z + L] = rne(2^8 s tanh(z / (2^8 s)))`, `L = ceil(8 s 2^8)` |
| Greedy token | argmax of `lam`, lowest id on ties; `tanh` is monotone, so it is also an argmax of the capped logits | | | |

Table values are computed in Python `decimal` at 50 significant digits, where `exp` is correctly rounded. They are
then rounded half to even to integers, so a table does not depend on the platform's libm. The generators are
committed and the tables are never stored. Their texts are `tables.RULES` and go into the commitment. The tests pin
the sha256 of the exp, GELU (f = 12), soft-cap (s = 30) and RoPE tables. Every table entry is within 0.5 of its real
function times its scale (`test_tables_within_half_a_unit_of_the_real_function`).

### Exponents and widths

Defaults: weights 8 bits per row with integer scales, activations 12 bits (as in FlashProve; `act_bits` 4..16),
residual stream 24 bits, logits 24 bits, gains 16, RoPE 14, softmax table 2^15 at input resolution 2^-8.

Each site's exponent is the largest `f` with `absmax * 2^f <= 2^(w-1) - 1`, minus `headroom_bits` (1 by default). Here
`absmax` is the site's absolute maximum over the calibration sequences, run through the float64 mirror of the same
graph (`graph.FloatArith`). Without `calib`, calibration uses 4 seeded uniform sequences of 32 tokens. A run on real
data should pass representative token lists, such as the eval transcripts. In a development run on
earlier tiny fixtures (8 sequences), one bit of headroom took the saturated values from 35 and 14 to 0, and agreement did
not drop.

Sites whose exponent follows from their input are not calibrated: attention output (`f_v`, a convex combination of
`v`), GELU (input exponent) and scores (`f_q + f_k`).

### Backends

`numpy` (reference) multiplies int64 natively. `torch` (CPU or CUDA) and `numpy-f64` multiply in float64. They split
the contraction dimension into chunks of `floor((2^53 - 1) / (amax * bmax))`, where `amax` and `bmax` are the static
operand bounds. Every partial sum of a chunk is then an integer below 2^53, and an IEEE double GEMM computes it
exactly in any order, blocking or thread count. This assumes a GEMM made of IEEE double multiplies and adds. We assume, but have not
verified, that MKL, OpenBLAS and cuBLAS DGEMM on A100 qualify; the A100 job should check torch against numpy on its
own runs. Strassen-type or emulated-FP64 GEMMs do not qualify. At 16-bit activations and 8-bit
weights the chunk length is `2^53 / (2^15 * 127)`, about 2^31, so no real contraction is split. Reductions (sum, max), shifts, gathers and the integer square root's
correction steps are exact on every backend. Results are therefore identical across backend, device, thread count and
batch size. The tests check numpy int64 against numpy-f64 and torch CPU, 1 against 4 threads, and batch 3 against
batch 1.

### Commitment

`sha256` over the canonical JSON header and the arrays. The header (sorted keys, no whitespace) holds the
architecture with floats as hex, the config, every site exponent and width class, the constants, the table rule
texts, and the name, little-endian dtype and shape of every array. The arrays (integer weights, `m`, `s`, gains)
follow in name order as C-order little-endian bytes. It is the hash a receipt will bind. It changes with any weight,
scale, exponent, width or table rule. `save` writes `intmodel.json` and an uncompressed `arrays.npz`. `load`
recomputes the hash and refuses a mismatch.

## Departures from FlashProve's integer model

| FlashProve (`docs/model.md`) | Here | Why |
|---|---|---|
| `rq` rounds half up; the softmax key shift floors; attention divides rounding half up | round half to even everywhere | one rule, unbiased in the residual stream; the task fixed one rule |
| Weights 13 bits (-4096..4095) with a per-tensor power-of-two exponent; embedding entries 32 bits | 8 bits by default (4 works), per-row integer multiplier and shift; embedding quantised like any matrix; `pow2` and `matrix` reproduce the per-tensor power-of-two scheme | the target is low-end hardware and a proof over small integers; a per-row multiplier costs one 16-bit product per output |
| Shifts fitted per layer (`kq, kk, ...`) | one power-of-two exponent per site from float calibration, with one bit of headroom | the same idea, kept generic over Gemma's extra sites |
| Norm has no gains (they are folded into the next matrix); `sigma = isqrt(Vx + eps)`, `Rc = floor((2^M + floor(sigma/2)) / sigma)` | gains kept as 16-bit integers after normalisation; `sigma` taken on `V * 4^t` for static extra precision; reciprocal `rne(2^60 / sigma)` | Gemma 4 sandwiches every block between norms whose output goes straight into the residual, and q/k norms sit before RoPE: their gains cannot be folded |
| Residual unclamped (defined while `|x| < 2^39`) | residual clamped at 24 bits and counted | saturation instead of an undefined result; the count is in every report |
| `1/sqrt(dh)` folded into `Wq`; causal mask only | scaling 1.0 (Gemma 4's); causal plus sliding window on local layers | Gemma 4's attention |
| RoPE `cs = 12`, angles `pow(theta0, -2i/dh) t` evaluated in floating point | `B = 14`; the module's float32 inverse frequencies (default and proportional RoPE per layer type) read exactly; cos/sin in Q100 integers | platform-independent tables; Gemma 4's per-type RoPE |
| `EX` with `expS = 12`, `rx = 8` | `2^15`, `2^-8` | 16-bit activation widths |
| SiLU table keyed by `256 clamp(gh) + low8(gw)` | GELU-tanh table indexed by the input itself at its own exponent, identity and zero outside `[-8, 8)` | Gemma's activation; one table per input exponent, at most `2^act_bits` entries |
| No soft-capping | final soft-capping by table | Gemma 4 caps logits at 30 |
| MoE routing with a sigmoid table | not modelled | Gemma 4 26B-A4B is out of scope; E4B and 12B are dense |
| — | per-layer embeddings, KV sharing, k = v, `layer_scalar` | Gemma 4 specific |

## Fidelity on the tiny models

The tiny models use hidden size 64, vocabulary 512 and `head_dim` 16/32, with sliding window 8. E-style has 12 layers
in a 5:1 pattern, per-layer embeddings and KV shared by the last 6. 12B-style has 6 layers with k = v and one global
KV head. Both are random-init from transformers with q/k norm gains scaled by `head_dim^-1/4`; the next paragraph
says why. Agreement is measured on 64 uniform random sequences of 32 tokens (2,048 positions). Calibration uses
the default 4 x 32 seeded tokens, a different seed. All quantised models had zero saturations.

| model | weights / activations | agree | disagree, margin < 0.1 | disagree, margin >= 0.1 |
|---|---|---|---|---|
| E-style | 8 / 16 | 93.02% | 143 / 1787 | 0 / 261 |
| E-style | 8 / 12 | 91.50% | 174 / 1787 | 0 / 261 |
| E-style | 16 / 16 | 99.61% | 8 / 1787 | 0 / 261 |
| E-style | 4 / 16 | 21.34% | 1470 / 1787 | 141 / 261 |
| 12B-style | 8 / 16 | 94.09% | 121 / 1771 | 0 / 277 |
| 12B-style | 8 / 12 | 93.90% | 125 / 1771 | 0 / 277 |
| 12B-style | 16 / 16 | 99.76% | 5 / 1771 | 0 / 277 |
| 12B-style | 4 / 16 | 32.03% | 1286 / 1771 | 106 / 277 |
| E-style, unit q/k gains | 8 / 16 | 74.51% | 518 / 1802 | 4 / 246 |
| 12B-style, unit q/k gains | 8 / 16 | 80.27% | 402 / 1800 | 2 / 248 |

Random models have flat logits: the float logits have standard deviation about 0.16, and 86-87% of positions have a
top-1/top-2 margin under 0.1. All disagreements at 8 bits fall there. The 16-bit-weight rows show that the integer
arithmetic itself costs under 0.4%: in development runs at 16/16 the logits were within 0.2-0.3%
(relative RMS) of the float mirror. The remaining
error comes from weight quantisation. Gemma 4 attends with scaling 1.0 and leaves the temperature to the trained q/k
norm gains, so random init (gains 1) gives scores with standard deviation `~sqrt(head_dim)` and a nearly one-hot
softmax. That amplifies every perturbation. The unit-gain rows show it, and the test fixture scales the gains for
that reason. The test asserts agreement >= 90% and <= 1% disagreement at margins >= 0.1. These tiny-model numbers say
nothing about E4B or 12B, whose margins and activation statistics must be measured on the A100 over our eval
transcripts. 4 bits works arithmetically (the backends agree bit for bit), but per-row 4-bit weights do not preserve
the greedy token of these random models.

## Not modelled

- Incremental decoding with a KV cache. Prefill over prompt and reply gives every position's greedy token in one
  pass, and that is what replay checks. Positions run 0..T-1, batches hold equal-length sequences, and there is no
  padding mask.
- Sampling, vision and audio towers, MoE (26B-A4B), bidirectional text attention, attention bias.
- FlashProve's range conditions as rejections: here out-of-range values saturate and are counted.
- Memory planning for full-size models. The head materialises `[B, T, vocab]` int64 logits, and torch casts each
  weight to float64 per matmul. Running E4B on the A100 needs position chunking of the head; that belongs to the job
  that runs it.
- Anything proven. The commitment is a hash that binds weights, scales and arithmetic. It is not a proof that a
  given output came from them.
