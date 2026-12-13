"""Quantise a transformers Gemma 4 text model into an `IntModel`, run it, save it, commit to it."""

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import graph, tables
from .ops import get_ops, lim

FORMAT = "clara-intmodel/v1"
FAMILIES = {"gemma4_text": "gemma4", "gemma4_unified_text": "gemma4_unified"}


@dataclass(frozen=True)
class QuantConfig:
    weight_bits: int = 8            # signed integer weights, symmetric, +-(2^(b-1) - 1)
    weight_granularity: str = "row"  # "row" (per output channel) or "matrix"
    weight_scale: str = "int"       # "int": scale = m * 2^-s, m an integer of mult_bits; "pow2": scale = 2^-e
    mult_bits: int = 16
    gain_bits: int = 16             # RMSNorm gains (times sqrt(n)), signed
    act_bits: int = 12              # every matmul operand and every non-residual site
    resid_bits: int = 24            # the residual stream and the norms feeding it
    logit_bits: int = 24            # pre-cap logits
    rope_bits: int = 14             # cos/sin tables: rne(2^B cos)
    exp_bits: int = 15              # softmax table: EX[0] = 2^E
    exp_in_frac: int = 8            # softmax table input resolution 2^-R in logit units
    softcap_frac: int = 8           # soft-cap table input and output resolution
    headroom_bits: int = 1          # site exponent = floor(log2(lim / absmax)) - headroom
    calib_seed: int = 0
    calib_n: int = 4
    calib_len: int = 32
    calib: tuple = field(default=None, compare=False)  # token sequences; None: calib_n seeded uniform sequences

    def header(self):
        d = dataclasses.asdict(self)
        d.pop("calib")
        return d

    def check(self):
        if not 2 <= self.weight_bits <= 16:
            raise ValueError("weight_bits must be in 2..16")
        if not 4 <= self.act_bits <= 16:
            raise ValueError("act_bits must be in 4..16")
        if not self.act_bits <= self.resid_bits <= 26 or self.logit_bits > 40:
            raise ValueError("resid_bits must be in act_bits..26, logit_bits <= 40")
        if self.weight_granularity not in ("row", "matrix") or self.weight_scale not in ("int", "pow2"):
            raise ValueError("weight_granularity row|matrix, weight_scale int|pow2")


# --- extraction ---------------------------------------------------------------------------------------------------


def _np(t):
    return t.detach().to("cpu").double().numpy()


def _f32bits(t):
    return [int(b) for b in t.detach().to("cpu").float().numpy().astype(np.float32).view(np.uint32)]


def text_parts(model):
    """(text config, text model, lm_head weight) of a Gemma 4 CausalLM or ConditionalGeneration model."""
    base = model.model
    tm = getattr(base, "language_model", base)
    head = model.lm_head.weight if hasattr(model, "lm_head") else tm.embed_tokens.weight
    return tm.config, tm, head


def extract(model):
    """Architecture (JSON-able, floats as hex) and float64 parameters of the text decoder."""
    cfg, tm, head = text_parts(model)
    if cfg.model_type not in FAMILIES:
        raise ValueError(f"not a Gemma 4 text config: {cfg.model_type}")
    if getattr(cfg, "enable_moe_block", False):
        raise NotImplementedError("MoE blocks (26B-A4B) are not modelled")
    if getattr(cfg, "use_bidirectional_attention", None) == "all":
        raise NotImplementedError("bidirectional text attention is not modelled")
    if cfg.hidden_activation != "gelu_pytorch_tanh":
        raise NotImplementedError(cfg.hidden_activation)
    if getattr(cfg, "attention_bias", False):
        raise NotImplementedError("attention bias")
    for lt in set(cfg.layer_types):
        if getattr(tm.rotary_emb, f"{lt}_attention_scaling") != 1.0:
            raise NotImplementedError("RoPE attention scaling != 1")
    p = {}
    tied = head.data_ptr() == tm.embed_tokens.weight.data_ptr()
    p["embed"] = _np(tm.embed_tokens.weight)
    if not tied:
        p["head"] = _np(head)
    layers = []
    first_shared = cfg.num_hidden_layers - getattr(cfg, "num_kv_shared_layers", 0)
    for i, layer in enumerate(tm.layers):
        at = layer.self_attn
        n = f"L{i}."
        lt = cfg.layer_types[i]
        shared = at.is_kv_shared_layer
        src = i
        if shared:
            src = max(j for j in range(first_shared) if cfg.layer_types[j] == lt)
        if at.scaling != 1.0:
            raise NotImplementedError("attention scaling != 1")
        layers.append({
            "type": lt, "head_dim": at.head_dim, "kv_heads": cfg.num_attention_heads // at.num_key_value_groups,
            "window": at.sliding_window, "k_eq_v": bool(not shared and at.v_proj is None), "kv_source": src,
        })
        p[n + "q"] = _np(at.q_proj.weight)
        p[n + "o"] = _np(at.o_proj.weight)
        p[n + "q_norm"] = _np(at.q_norm.weight)
        if not shared:
            p[n + "k"] = _np(at.k_proj.weight)
            if at.v_proj is not None:
                p[n + "v"] = _np(at.v_proj.weight)
            p[n + "k_norm"] = _np(at.k_norm.weight)
            p[n + "v_norm"] = np.ones(at.head_dim)
        for k in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                  "post_feedforward_layernorm"):
            short = {"input_layernorm": "in_norm", "post_attention_layernorm": "post_attn_norm",
                     "pre_feedforward_layernorm": "pre_ff_norm", "post_feedforward_layernorm": "post_ff_norm"}[k]
            p[n + short] = _np(getattr(layer, k).weight)
        for k in ("gate", "up", "down"):
            p[n + k] = _np(getattr(layer.mlp, k + "_proj").weight)
        if getattr(layer, "hidden_size_per_layer_input", 0):
            p[n + "ple_gate"] = _np(layer.per_layer_input_gate.weight)
            p[n + "ple_proj"] = _np(layer.per_layer_projection.weight)
            p[n + "ple_norm"] = _np(layer.post_per_layer_input_norm.weight)
        p[n + "layer_scalar"] = float(layer.layer_scalar.item())
    p["final_norm"] = _np(tm.norm.weight)
    ple = None
    if getattr(cfg, "hidden_size_per_layer_input", 0):
        P = cfg.hidden_size_per_layer_input
        ple = {"dim": P, "embed_scale": float(tm.embed_tokens_per_layer.scalar_embed_scale).hex(),
               "input_scale": float(tm.per_layer_input_scale).hex(),
               "proj_scale": float(tm.per_layer_model_projection_scale).hex()}
        p["ple.embed"] = _np(tm.embed_tokens_per_layer.weight)
        p["ple.proj"] = _np(tm.per_layer_model_projection.weight)
        p["ple.norm"] = _np(tm.per_layer_projection_norm.weight)
    arch = {
        "family": FAMILIES[cfg.model_type], "d": cfg.hidden_size, "n_layers": cfg.num_hidden_layers,
        "n_heads": cfg.num_attention_heads, "vocab": cfg.vocab_size, "tied": tied,
        "head_weight": "embed" if tied else "head",
        "embed_scale": float(tm.embed_tokens.scalar_embed_scale).hex(), "eps": float(cfg.rms_norm_eps).hex(),
        "softcap": None if cfg.final_logit_softcapping is None else float(cfg.final_logit_softcapping).hex(),
        "layers": layers, "ple": ple,
        "rope": {lt: _f32bits(getattr(tm.rotary_emb, f"{lt}_inv_freq")) for lt in sorted(set(cfg.layer_types))},
    }
    return arch, p


def float_forward(arch, params, tokens):
    """The float64 mirror: (pre-cap logits, capped logits, per-site absmax, site kinds)."""
    A = graph.FloatArith(arch, params)
    lam, capped = graph.run(arch, A, np.asarray(tokens))
    return lam, capped, A.stats, A.kinds


# --- quantisation -------------------------------------------------------------------------------------------------


def _exp2_fit(x, limit):
    """Largest integer f with x * 2^f <= limit (x > 0)."""
    f = math.floor(math.log2(limit / x))
    while x * 2.0 ** (f + 1) <= limit:
        f += 1
    while x * 2.0 ** f > limit:
        f -= 1
    return f


def _mult(scale, mbits):
    """scale ~= m * 2^-s with 2^(mbits-1) <= m < 2^mbits; per element of a float array."""
    s = np.array([mbits - 1 - math.floor(math.log2(v)) for v in scale.tolist()], dtype=np.int64)
    m = np.rint(scale * np.exp2(s.astype(np.float64))).astype(np.int64)
    top = m >= 1 << mbits
    m = np.where(top, m >> 1, m)
    s = np.where(top, s - 1, s)
    return m, s


def quantize_matrix(w, cfg, fold=1.0, extra=()):
    """Integer weights and recorded scale sets: {name: (m, s)} for fold and each (name, fold) in `extra`."""
    qmax = lim(cfg.weight_bits)
    a = np.abs(w)
    amax = a.max(axis=1) if cfg.weight_granularity == "row" else np.full(w.shape[0], a.max())
    amax = np.where(amax > 0, amax, 1.0)
    if cfg.weight_scale == "int":
        scale = amax / qmax
    else:
        e = np.array([_exp2_fit(v, qmax) for v in amax.tolist()], dtype=np.int64)
        scale = np.exp2(-e.astype(np.float64))
    wq = np.clip(np.rint(w / scale[:, None]), -qmax, qmax).astype(np.int8 if cfg.weight_bits <= 8 else np.int16)
    sets = {None: _mult(scale * fold, cfg.mult_bits)}
    for name, f in extra:
        sets[name] = _mult(scale * f, cfg.mult_bits)
    return wq, sets


def calib_tokens(arch, cfg):
    if cfg.calib is not None:
        return [np.asarray(c, dtype=np.int64) for c in cfg.calib]
    rng = np.random.default_rng(cfg.calib_seed)
    return [rng.integers(0, arch["vocab"], size=cfg.calib_len, dtype=np.int64) for _ in range(cfg.calib_n)]


def calibrate(arch, params, cfg):
    stats, kinds = {}, {}
    for seq in calib_tokens(arch, cfg):
        _, _, st, kd = float_forward(arch, params, seq[None, :])
        for k, v in st.items():
            stats[k] = max(stats.get(k, 0.0), v)
        kinds.update(kd)
    width = {graph.ACT: cfg.act_bits, graph.RESID: cfg.resid_bits, graph.LOGIT: cfg.logit_bits}
    sites = {}
    for k, v in stats.items():
        limit = lim(width[kinds[k]])
        sites[k] = (_exp2_fit(v, limit) if v > 0 else width[kinds[k]] - 1) - cfg.headroom_bits
    return sites, kinds


def load_hf(src):
    if not isinstance(src, (str, Path)):
        return src
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(str(src), dtype=torch.float32)


def quantize(model_dir_or_hf_model, cfg=None):
    cfg = cfg or QuantConfig()
    cfg.check()
    arch, params = extract(load_hf(model_dir_or_hf_model))
    sites, kinds = calibrate(arch, params, cfg)
    fold = graph.folds(arch)
    arrays, consts = {}, {}
    for name, w in params.items():
        if isinstance(w, float):
            m, s = _mult(np.array([abs(w) or 1.0]), cfg.mult_bits)
            consts[name] = [int(np.sign(w)) * int(m[0]), int(s[0])]
        elif w.ndim == 1:
            g = w * math.sqrt(w.shape[0]) * fold.get(name, 1.0)
            gmax = float(np.abs(g).max()) or 1.0
            eg = _exp2_fit(gmax, lim(cfg.gain_bits))
            arrays[name + ".g"] = np.rint(g * 2.0 ** eg).astype(np.int64)
            consts[name] = [0, eg]
        else:
            extra = [("head", 1.0)] if name == "embed" and arch["tied"] else []
            wq, sets = quantize_matrix(w, cfg, fold.get(name, 1.0), extra)
            arrays[name + ".w"] = wq
            for set_name, (m, s) in sets.items():
                arrays[(set_name or name) + ".m"] = m
                arrays[(set_name or name) + ".s"] = s
    return IntModel(arch, cfg, sites, kinds, consts, arrays)


# --- the integer model --------------------------------------------------------------------------------------------


@dataclass
class IntResult:
    tokens: np.ndarray         # [B, T] greedy next token at every position
    logits: np.ndarray         # [B, T, V] capped logits, integers at 2^-softcap_frac (pre-cap ones if no cap)
    lam: np.ndarray            # [B, T, V] pre-cap logits, integers at 2^-lam_exp
    lam_exp: int
    saturation: dict           # site -> [saturated, total]
    trace: dict | None = None  # site -> (integers, exponent)

    def saturated(self):
        return sum(v[0] for v in self.saturation.values())


class IntModel:
    def __init__(self, arch, cfg, sites, kinds, consts, arrays):
        self.arch, self.cfg, self.sites, self.kinds, self.consts = arch, cfg, dict(sites), dict(kinds), consts
        self.arrays = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
        self.meta = {}
        for k, v in self.arrays.items():
            base, kind = k.rsplit(".", 1)
            if kind == "w":
                self.meta.setdefault(base, {})["qmax"] = int(np.abs(v).max()) if v.size else 0
                self.meta[base]["rowabs"] = int(np.abs(v.astype(np.int64)).sum(axis=1).max())
            elif kind == "m":
                self.meta.setdefault(base, {})["mmax"] = int(np.abs(v).max())

    # tables and constants derived from the header
    def exp_table(self):
        return tables.exp_table(self.cfg.exp_bits, self.cfg.exp_in_frac)

    def rope(self, ltype, n_pos):
        return tables.rope_tables(tuple(self.arch["rope"][ltype]), n_pos, self.cfg.rope_bits)

    def norm_eps(self, n, f):
        v = Fraction(graph.hexf(self.arch["eps"])) * n * Fraction(2) ** (2 * f)
        return max(1, round(v))

    # serialisation
    def header(self):
        return {
            "format": FORMAT, "arch": self.arch, "cfg": self.cfg.header(), "sites": dict(sorted(self.sites.items())),
            "kinds": dict(sorted(self.kinds.items())), "consts": dict(sorted(self.consts.items())),
            "rules": tables.RULES,
            "arrays": [[k, self.arrays[k].dtype.str.replace("|", "<").replace("=", "<"), list(self.arrays[k].shape)]
                       for k in sorted(self.arrays)],
        }

    def commitment(self):
        h = hashlib.sha256()
        h.update(json.dumps(self.header(), sort_keys=True, separators=(",", ":")).encode())
        for k in sorted(self.arrays):
            a = self.arrays[k]
            h.update(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes(order="C"))
        return "sha256:" + h.hexdigest()

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.savez(path / "arrays.npz", **self.arrays)
        doc = {"commitment": self.commitment(), "header": self.header()}
        (path / "intmodel.json").write_text(json.dumps(doc, sort_keys=True, indent=1) + "\n")
        return doc["commitment"]

    @classmethod
    def load(cls, path):
        path = Path(path)
        doc = json.loads((path / "intmodel.json").read_text())
        h = doc["header"]
        if h["format"] != FORMAT:
            raise ValueError(h["format"])
        if h["rules"] != tables.RULES:
            raise ValueError("table rules differ from this code's")
        with np.load(path / "arrays.npz") as z:
            arrays = {k: z[k] for k in z.files}
        im = cls(h["arch"], QuantConfig(**h["cfg"]), h["sites"], h["kinds"],
                 {k: list(v) for k, v in h["consts"].items()}, arrays)
        if im.commitment() != doc["commitment"]:
            raise ValueError("commitment mismatch")
        return im

    # inference
    def forward(self, tokens, backend="numpy", trace=False):
        ops = get_ops(backend)
        tokens = np.atleast_2d(np.asarray(tokens, dtype=np.int64))
        A = graph.IntArith(self, ops, trace=trace)
        lam, capped = graph.run(self.arch, A, tokens)
        lam_np = ops.numpy(lam.t)
        cap_np = ops.numpy(capped.t)
        # greedy token: argmax of the pre-cap logits, lowest id on ties; tanh is monotone, so it is also an
        # argmax of the capped logits
        nxt = np.argmax(lam_np, axis=-1)
        return IntResult(nxt, cap_np, lam_np, lam.f, A.sat, A.trace)


def forward(int_model, tokens, backend="numpy", trace=False):
    return int_model.forward(tokens, backend, trace)
