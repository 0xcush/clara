"""One CKKS interface over SEAL (through TenSEAL's `sealapi`), OpenFHE and, optionally, DESILO FHE.

TenSEAL is the primary backend: it is the one measured to install and import on the BELLA II node (Python 3.11).
OpenFHE's PyPI wheels do not import there; DESILO is opt-in because of its licence. All backends hold every key in process memory only. Nothing here serialises a secret key; public material
(public, relinearisation and rotation keys, ciphertexts) is serialised in memory or to a private temporary
file outside the repository, only to measure its size.
"""

from __future__ import annotations

import importlib.metadata
import math
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np

K_TAIL = 6.0  # tail multiplier on every CLT-heuristic standard deviation; a heuristic, not a guarantee (bounds.py)
# The only security text a desilofhe row may carry: the library exposes no parameters to check a level against.
NO_CLAIM = "not reported by the library; not verified against the HomomorphicEncryption.org tables"
RING_DIM = 1 << 14  # default N; a backend goes higher only when the modulus chain needs it at 128-bit


class DecryptionError(RuntimeError):
    """The library refused to decode (OpenFHE does this when the error estimate swamps the scale)."""


@dataclass(frozen=True)
class Params:
    depth: int                       # multiplicative levels the circuit consumes
    slots: int                       # slots the workload touches; OpenFHE batch size, power of two
    rotations: tuple[int, ...] = ()  # rotation steps (left, may be negative) that need keys
    scale_bits: int = 40
    first_bits: int = 60             # last prime left after all rescales; bounds the decrypted magnitude
    ring_dim: int = RING_DIM         # minimum; raised if the chain does not fit at 128-bit classical


@dataclass
class NoiseModel:
    """Inputs to the error bound; see bounds.py for the derivation."""

    ring_dim: int
    sigma: float
    scale: float          # fresh-encryption scale Delta
    ks_ratios: list[float]  # digit modulus / special modulus P, one per key-switching digit
    decode_slots: int     # slots the decoder spreads OpenFHE's decode noise over
    openfhe_decode_noise: bool


@dataclass
class Info:
    backend: str
    library: str
    version: str
    ring_dim: int
    log2_q: float | None
    moduli_bits: list[float] | None
    special_bits: list[float] | None
    scale_bits: int
    first_bits: int
    depth: int
    slots: int
    security: str
    extra: dict[str, Any] = field(default_factory=dict)


def _pow2(n: int) -> int:
    return 1 << max(0, math.ceil(math.log2(max(1, n))))


def sum_rotations(n: int) -> tuple[int, ...]:
    out, k = [], 1
    while k < _pow2(n):
        out.append(k)
        k *= 2
    return tuple(out)


class Backend:
    """`add_const`, `lincomb` and `dot` have generic forms here; SEAL overrides them with lazy rescaling."""

    name = "abstract"
    has_gpu = False

    def __init__(self, params: Params, gpu: bool = False):
        if gpu and not self.has_gpu:
            raise ValueError(f"{self.name} has no GPU path")
        self.params = params

    def keygen(self) -> None: ...
    def encrypt(self, values) -> Any: ...
    def decrypt(self, ct, n: int, secret_key: Any = None) -> np.ndarray: ...
    def add(self, a, b): ...
    def add_plain(self, a, values): ...
    def mul_plain(self, a, values): ...
    def mul(self, a, b): ...
    def rotate(self, a, k: int): ...
    def other_secret_key(self) -> Any: ...
    def ciphertext_bytes(self, ct) -> int: ...
    def key_bytes(self) -> dict[str, int]: ...
    def info(self) -> Info: ...
    def noise_model(self) -> NoiseModel | None:
        """None when the library does not expose what the bound needs; errors are then reported, not bounded."""
    def close(self) -> None: ...

    def add_const(self, a, c: float):
        return self.add_plain(a, [c] * self.params.slots)

    def lincomb(self, cts: list, coeffs) -> Any:
        """sum_i coeffs[i] * cts[i] for public scalars: one level."""
        acc = None
        for ct, w in zip(cts, coeffs):
            term = self.mul_plain(ct, [float(w)] * self.params.slots)
            acc = term if acc is None else self.add(acc, term)
        return acc

    def dot(self, xs: list, ys: list) -> Any:
        """sum_i xs[i] * ys[i] slotwise: one level."""
        acc = None
        for a, b in zip(xs, ys):
            term = self.mul(a, b)
            acc = term if acc is None else self.add(acc, term)
        return acc

    def sum(self, a, n: int):
        """Slot 0 gets the sum of slots 0..n-1 (n rounded up to a power of two; extra slots must be zero)."""
        for k in sum_rotations(n):
            a = self.add(a, self.rotate(a, k))
        return a

    def _pad(self, values) -> list[float]:
        v = [float(x) for x in values]
        if len(v) > self.params.slots:
            raise ValueError(f"{len(v)} values for {self.params.slots} slots")
        return v + [0.0] * (self.params.slots - len(v))


# ---------------------------------------------------------------------------------------------------------
class OpenFHEBackend(Backend):
    """RNS-CKKS, FLEXIBLEAUTO scaling (exact scale tracking, automatic rescale), hybrid key switching."""

    name = "openfhe"

    def __init__(self, params: Params, gpu: bool = False):
        super().__init__(params, gpu)
        import openfhe as o

        self.o = o
        p = o.CCParamsCKKSRNS()
        p.SetMultiplicativeDepth(params.depth)
        p.SetScalingModSize(params.scale_bits)
        p.SetFirstModSize(params.first_bits)
        p.SetBatchSize(params.slots)
        p.SetSecurityLevel(o.SecurityLevel.HEStd_128_classic)
        p.SetScalingTechnique(o.ScalingTechnique.FLEXIBLEAUTO)
        p.SetRingDim(params.ring_dim)  # GenCryptoContext rejects it if too small for the chain at 128-bit
        self.cparams = p
        self.cc = o.GenCryptoContext(p)  # throws if the parameters miss HEStd_128_classic
        for f in (o.PKESchemeFeature.PKE, o.PKESchemeFeature.KEYSWITCH, o.PKESchemeFeature.LEVELEDSHE):
            self.cc.Enable(f)
        self.kp = None

    def keygen(self) -> None:
        cc = self.cc
        self.kp = cc.KeyGen()
        cc.EvalMultKeyGen(self.kp.secretKey)
        if self.params.rotations:
            cc.EvalRotateKeyGen(self.kp.secretKey, list(self.params.rotations))

    def _pt(self, values):
        return self.cc.MakeCKKSPackedPlaintext(self._pad(values))

    def encrypt(self, values):
        return self.cc.Encrypt(self.kp.publicKey, self._pt(values))

    def decrypt(self, ct, n, secret_key=None):
        sk = self.kp.secretKey if secret_key is None else secret_key
        try:
            pt = self.cc.Decrypt(sk, ct)
        except RuntimeError as e:
            raise DecryptionError(str(e).splitlines()[0][-160:]) from None
        pt.SetLength(n)
        return np.asarray(pt.GetRealPackedValue()[:n], dtype=np.float64)

    def add(self, a, b):
        return self.cc.EvalAdd(a, b)

    def add_plain(self, a, values):
        return self.cc.EvalAdd(a, self._pt(values))

    def mul_plain(self, a, values):
        return self.cc.EvalMult(a, self._pt(values))

    def mul(self, a, b):
        return self.cc.EvalMult(a, b)

    def rotate(self, a, k):
        return self.cc.EvalRotate(a, k)

    def other_secret_key(self):
        return self.cc.KeyGen().secretKey

    def ciphertext_bytes(self, ct) -> int:
        return len(self.o.Serialize(ct, self.o.BINARY))

    def key_bytes(self) -> dict[str, int]:
        o, tag = self.o, self.kp.secretKey.GetKeyTag()
        out = {"public": len(o.Serialize(self.kp.publicKey, o.BINARY)),
               "relin": len(o.SerializeEvalMultKeyString(o.BINARY, tag))}
        out["rotation"] = len(o.SerializeEvalAutomorphismKeyString(o.BINARY, tag)) if self.params.rotations else 0
        return out

    def info(self) -> Info:
        cc, p = self.cc, self.cparams
        log2_q = math.log2(int(cc.GetElementParams().GetModulus()))
        return Info(
            backend=self.name, library="openfhe", version=importlib.metadata.version("openfhe"),
            ring_dim=cc.GetRingDimension(), log2_q=round(log2_q, 3), moduli_bits=None, special_bits=None,
            scale_bits=self.params.scale_bits, first_bits=self.params.first_bits, depth=self.params.depth,
            slots=self.params.slots,
            security=f"{p.GetSecurityLevel().name} (enforced by GenCryptoContext)",
            extra={"towers": self.params.depth + 1,
                   "scaling": p.GetScalingTechnique().name, "key_switching": p.GetKeySwitchTechnique().name,
                   "num_large_digits": p.GetNumLargeDigits() or "auto", "secret_dist": p.GetSecretKeyDist().name,
                   "sigma": round(p.GetStandardDeviation(), 4), "decryption_noise": p.GetDecryptionNoiseMode().name,
                   "scale_real_log2": round(math.log2(cc.GetScalingFactorReal(0)), 9),
                   "note": "OpenFHE does not expose the individual primes or the special modulus P"},
        )

    def noise_model(self) -> NoiseModel:
        p = self.cparams
        return NoiseModel(ring_dim=self.cc.GetRingDimension(), sigma=p.GetStandardDeviation(),
                          scale=self.cc.GetScalingFactorReal(0),
                          ks_ratios=[1.0] * (self.params.depth + 1), decode_slots=self.params.slots,
                          openfhe_decode_noise=True)

    def close(self) -> None:
        # Evaluation keys live in process-wide static maps keyed by the secret key's tag.
        self.o.ClearEvalMultKeys()
        self.cc.ClearEvalAutomorphismKeys()
        self.o.ReleaseAllContexts()


# ---------------------------------------------------------------------------------------------------------
class SEALBackend(Backend):
    """Microsoft SEAL through TenSEAL's bundled `sealapi`; manual rescaling with exact scale bookkeeping."""

    name = "tenseal"

    def __init__(self, params: Params, gpu: bool = False):
        super().__init__(params, gpu)
        import tenseal.sealapi as s

        self.s = s
        bits = [params.first_bits] + [params.scale_bits] * params.depth + [params.first_bits]
        n = params.ring_dim
        while sum(bits) > s.CoeffModulus.MaxBitCount(n, s.SEC_LEVEL_TYPE.TC128):
            n *= 2
        if 2 * params.slots > n:
            n = 2 * params.slots
        parms = s.EncryptionParameters(s.SCHEME_TYPE.CKKS)
        parms.set_poly_modulus_degree(n)
        parms.set_coeff_modulus(s.CoeffModulus.Create(n, bits))
        self.ctx = s.SEALContext(parms, True, s.SEC_LEVEL_TYPE.TC128)
        if not self.ctx.parameters_set():
            raise ValueError(f"SEAL rejected parameters: {self.ctx.parameters_error_message()}")
        self.n, self.bits = n, bits
        self.scale = float(2 ** params.scale_bits)
        self.encoder = s.CKKSEncoder(self.ctx)
        self.ev = s.Evaluator(self.ctx)
        self.sk = None

    def keygen(self) -> None:
        s = self.s
        kg = s.KeyGenerator(self.ctx)
        self.sk = kg.secret_key()
        self.pk = s.PublicKey()
        kg.create_public_key(self.pk)
        self.rk = s.RelinKeys()
        kg.create_relin_keys(self.rk)
        self.gk = s.GaloisKeys()
        steps = sorted({k % self.encoder.slot_count() for k in self.params.rotations} - {0})
        if steps:
            # The Python overload taking a list reads Galois elements, not steps.
            tool = self.ctx.key_context_data().galois_tool()
            kg.create_galois_keys([tool.get_elt_from_step(k) for k in steps], self.gk)
        self.encryptor = s.Encryptor(self.ctx, self.pk)
        self.decryptor = s.Decryptor(self.ctx, self.sk)

    def _encode(self, values, parms_id, scale):
        pt = self.s.Plaintext()
        self.encoder.encode(self._pad(values), parms_id, scale, pt)
        return pt

    def _prime(self, ct) -> int:
        """The prime the next rescale divides by."""
        return self.ctx.get_context_data(ct.parms_id()).parms().coeff_modulus()[-1].value()

    def _level(self, ct) -> int:
        return self.ctx.get_context_data(ct.parms_id()).chain_index()

    def encrypt(self, values):
        ct = self.s.Ciphertext(self.ctx)
        self.encryptor.encrypt(self._encode(values, self.ctx.first_parms_id(), self.scale), ct)
        return ct

    def decrypt(self, ct, n, secret_key=None):
        dec = self.decryptor if secret_key is None else self.s.Decryptor(self.ctx, secret_key)
        pt = self.s.Plaintext()
        dec.decrypt(ct, pt)
        return np.asarray(self.encoder.decode_double(pt)[:n], dtype=np.float64)

    def _copy(self, ct):
        out = self.s.Ciphertext(self.ctx)
        self.ev.mod_switch_to(ct, ct.parms_id(), out)  # sealapi binds no copy constructor
        return out

    def _down_to(self, ct, level: int):
        out = self._copy(ct)
        while self._level(out) > level:
            self.ev.mod_switch_to_next_inplace(out)
        return out

    def _rescale_to(self, ct, scale: float):
        """One level down, scale set exactly to `scale`: multiply by 1 encoded at scale * q / ct.scale."""
        t = scale * self._prime(ct) / ct.scale
        out = self._copy(ct)
        self.ev.multiply_plain_inplace(out, self._encode([1.0] * self.params.slots, out.parms_id(), t))
        self.ev.rescale_to_next_inplace(out)
        out.scale = scale
        return out

    def _match(self, a, b):
        la, lb = self._level(a), self._level(b)
        if math.isclose(a.scale, b.scale, rel_tol=1e-12):
            lvl = min(la, lb)
            a, b = self._down_to(a, lvl), self._down_to(b, lvl)
            b.scale = a.scale
            return a, b
        # Bring the higher operand onto the lower one's level and scale with one rescale; at equal levels
        # both lose one.
        if la > lb:
            return self._rescale_to(self._down_to(a, lb + 1), b.scale), b
        if lb > la:
            return a, self._rescale_to(self._down_to(b, la + 1), a.scale)
        return self._down_to(a, la - 1), self._rescale_to(b, a.scale)

    def add(self, a, b):
        a, b = self._match(a, b)
        out = self.s.Ciphertext(self.ctx)
        self.ev.add(a, b, out)
        return out

    def add_plain(self, a, values):
        out = self.s.Ciphertext(self.ctx)
        self.ev.add_plain(a, self._encode(values, a.parms_id(), a.scale), out)
        return out

    def mul_plain(self, a, values):
        # Encoding at the prime about to be dropped keeps the scale exactly where it was.
        out = self.s.Ciphertext(self.ctx)
        self.ev.multiply_plain(a, self._encode(values, a.parms_id(), float(self._prime(a))), out)
        self.ev.rescale_to_next_inplace(out)
        out.scale = a.scale
        return out

    def mul(self, a, b):
        lvl = min(self._level(a), self._level(b))
        a, b = self._down_to(a, lvl), self._down_to(b, lvl)
        out = self.s.Ciphertext(self.ctx)
        self.ev.multiply(a, b, out)
        self.ev.relinearize_inplace(out, self.rk)
        self.ev.rescale_to_next_inplace(out)
        return out

    def rotate(self, a, k):
        out = self.s.Ciphertext(self.ctx)
        self.ev.rotate_vector(a, k, self.gk, out)
        return out

    def add_const(self, a, c):
        pt = self.s.Plaintext()
        self.encoder.encode(float(c), a.parms_id(), a.scale, pt)
        out = self.s.Ciphertext(self.ctx)
        self.ev.add_plain(a, pt, out)
        return out

    def lincomb(self, cts, coeffs):
        # Each term is encoded at Delta * q / ct.scale, so the products share the scale Delta * q whatever the
        # operands' scales were, and one rescale serves the whole sum. Terms whose weight rounds to zero at that
        # scale are dropped (SEAL refuses a transparent product); their contribution is below 2^-scale_bits.
        lvl = min(self._level(c) for c in cts)
        acc = None
        for ct, w in zip(cts, coeffs):
            c = ct if self._level(ct) == lvl else self._down_to(ct, lvl)
            target = self.scale * self._prime(c)
            pscale = target / c.scale
            if abs(float(w)) * pscale < 0.5:
                continue
            pt = self.s.Plaintext()
            self.encoder.encode(float(w), c.parms_id(), pscale, pt)
            prod = self.s.Ciphertext(self.ctx)
            self.ev.multiply_plain(c, pt, prod)
            c = prod
            c.scale = target
            if acc is None:
                acc = c
            else:
                self.ev.add_inplace(acc, c)
        if acc is None:
            raise ValueError("every weight rounds to zero")
        self.ev.rescale_to_next_inplace(acc)
        acc.scale = self.scale
        return acc

    def dot(self, xs, ys):
        # Products stay unrelinearised until the sum: one relinearisation and one rescale per dot product.
        lvl = min(self._level(c) for c in [*xs, *ys])
        acc = None
        for a, b in zip(xs, ys):
            m = self.s.Ciphertext(self.ctx)
            self.ev.multiply(self._down_to(a, lvl), self._down_to(b, lvl), m)
            if acc is None:
                acc = m
            else:
                if not math.isclose(m.scale, acc.scale, rel_tol=1e-12):
                    raise ValueError("dot: operands at different scales")
                m.scale = acc.scale
                self.ev.add_inplace(acc, m)
        self.ev.relinearize_inplace(acc, self.rk)
        self.ev.rescale_to_next_inplace(acc)
        return acc

    def other_secret_key(self):
        return self.s.KeyGenerator(self.ctx).secret_key()

    def _saved_size(self, obj) -> int:
        fd, path = tempfile.mkstemp(prefix="clara-fhe-size-")
        os.close(fd)
        try:
            obj.save(path)
            return os.path.getsize(path)
        finally:
            os.unlink(path)

    def ciphertext_bytes(self, ct) -> int:
        return self._saved_size(ct)

    def key_bytes(self) -> dict[str, int]:
        return {"public": self._saved_size(self.pk), "relin": self._saved_size(self.rk),
                "rotation": self._saved_size(self.gk) if self.params.rotations else 0}

    def info(self) -> Info:
        cd = self.ctx.key_context_data()
        moduli = [m.value() for m in cd.parms().coeff_modulus()]
        maxbits = self.s.CoeffModulus.MaxBitCount(self.n, self.s.SEC_LEVEL_TYPE.TC128)
        return Info(
            backend=self.name, library="tenseal (SEAL via sealapi)",
            version=importlib.metadata.version("tenseal"), ring_dim=self.n,
            log2_q=round(sum(math.log2(q) for q in moduli[:-1]), 3),
            moduli_bits=[round(math.log2(q), 3) for q in moduli[:-1]],
            special_bits=[round(math.log2(moduli[-1]), 3)],
            scale_bits=self.params.scale_bits, first_bits=self.params.first_bits, depth=self.params.depth,
            slots=self.params.slots,
            security=f"{cd.qualifiers().sec_level.name} (SEALContext check passed; log2 QP = {sum(self.bits)} "
                     f"<= MaxBitCount(N, TC128) = {maxbits})",
            extra={"scaling": "manual rescale, exact scale bookkeeping",
                   "key_switching": "one special prime, one digit per data prime",
                   "secret_dist": "uniform ternary", "sigma": 3.2, "decryption_noise": "none"},
        )

    def noise_model(self) -> NoiseModel:
        # SEAL samples a clipped normal with sigma = seal_he_std_parms_error_std_dev = 3.2 (seal/util/hestdparms.h).
        moduli = [m.value() for m in self.ctx.key_context_data().parms().coeff_modulus()]
        return NoiseModel(ring_dim=self.n, sigma=3.2, scale=self.scale,
                          ks_ratios=[q / moduli[-1] for q in moduli[:-1]], decode_slots=self.n // 2,
                          openfhe_decode_noise=False)

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------------------------------------
class DesiloBackend(Backend):
    """DESILO FHE (RNS-CKKS, closed-source binary). Rescaling and level matching are the library's.

    It exposes neither the moduli, the scale, the error distribution nor a security level, so `info` reports
    only what the engine does expose and `noise_model` is None. `gpu=True` selects `mode="gpu"`, which the CPU
    wheel refuses ("Not supported mode"); the CUDA builds (`desilofhe-cu128` and siblings) are untested.
    """

    name = "desilofhe"
    has_gpu = True

    def __init__(self, params: Params, gpu: bool = False):
        super().__init__(params, gpu)
        import desilofhe as d

        self.d, self.gpu = d, gpu
        # N follows from max_level alone (wheel 2.0.1: levels 1-2 give N = 8192, 3-7 give 16384, 8 gives 32768).
        level = params.depth
        while True:
            self.engine = d.Engine(max_level=level, mode="gpu" if gpu else "cpu")
            if 2 * self.engine.slot_count >= params.ring_dim or level >= 64:
                break
            level += 1
        if self.engine.slot_count < params.slots:
            raise ValueError(f"{params.slots} slots needed, engine has {self.engine.slot_count}")
        self.max_level = level
        self.sk = None

    def keygen(self) -> None:
        e = self.engine
        self.sk = e.create_secret_key()
        self.pk = e.create_public_key(self.sk)
        self.rk = e.create_relinearization_key(self.sk)
        self.rot = {k: e.create_fixed_rotation_key(self.sk, k) for k in sorted(set(self.params.rotations))}

    def _arr(self, values) -> np.ndarray:
        return np.asarray(self._pad(values), dtype=np.float64)

    def encrypt(self, values):
        return self.engine.encrypt(self._arr(values), self.pk)

    def decrypt(self, ct, n, secret_key=None):
        out = self.engine.decrypt(ct, self.sk if secret_key is None else secret_key)
        return np.asarray(np.real(out[:n]), dtype=np.float64)

    def add(self, a, b):
        return self.engine.add(a, b)

    def add_plain(self, a, values):
        return self.engine.add(a, self.engine.encode(self._arr(values)))

    def mul_plain(self, a, values):
        return self.engine.multiply(a, self.engine.encode(self._arr(values)))

    def mul(self, a, b):
        return self.engine.multiply(a, b, self.rk)

    def rotate(self, a, k):
        return self.engine.rotate(a, self.rot[k])

    def other_secret_key(self):
        return self.engine.create_secret_key()

    def ciphertext_bytes(self, ct) -> int:
        return int(ct.serialized_nbytes)

    def key_bytes(self) -> dict[str, int]:
        return {"public": int(self.pk.serialized_nbytes), "relin": int(self.rk.serialized_nbytes),
                "rotation": sum(int(k.serialized_nbytes) for k in self.rot.values())}

    def info(self) -> Info:
        e = self.engine
        return Info(
            backend=self.name, library="desilofhe", version=importlib.metadata.version("desilofhe"),
            ring_dim=2 * e.slot_count, log2_q=None, moduli_bits=None, special_bits=None,
            scale_bits=0, first_bits=0, depth=self.params.depth, slots=self.params.slots,
            security=NO_CLAIM,
            extra={"max_level": self.max_level, "mode": "gpu (untested)" if self.gpu else "cpu",
                   "build": e.build_hash,
                   "note": "N = 2 x slot_count; scale, moduli and error distribution not exposed, so no "
                           "predicted bound"},
        )

    def noise_model(self) -> None:
        return None

    def close(self) -> None:
        pass


BACKENDS = {"tenseal": SEALBackend, "openfhe": OpenFHEBackend, "desilofhe": DesiloBackend}
MODULES = {"tenseal": "tenseal.sealapi", "openfhe": "openfhe", "desilofhe": "desilofhe"}
OPT_IN = {"desilofhe"}  # never picked by default: non-commercial binary licence, no derivable bound


def importable(name: str) -> bool:
    try:
        __import__(MODULES[name])
    except ImportError:
        return False
    return True


def available() -> list[str]:
    """Default backends that import here, primary first."""
    return [n for n in BACKENDS if n not in OPT_IN and importable(n)]


def make(name: str, params: Params, gpu: bool = False) -> Backend:
    return BACKENDS[name](params, gpu)
