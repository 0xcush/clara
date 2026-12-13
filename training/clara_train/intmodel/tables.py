"""Lookup tables for the integer model's non-linearities, generated from stated rules, never stored.

Every entry is an exact function of its index: the real value is evaluated in Python's `decimal` at 50 significant
digits (exp is correctly rounded there, so the result does not depend on the platform's libm) or, for RoPE, in
Q100 fixed-point integers, and then rounded to an integer half-to-even. `RULES` is the text of each rule; it is part
of the model header and so of the commitment, and its version changes whenever a generator's output would.
"""

import hashlib
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
from functools import cache

import numpy as np

PREC = 50
ROPE_Q = 100
GELU_SPAN = 8
SOFTCAP_SPAN = 8

RULES = {
    "exp": "exp/v1: EX[u] = rne(2^E * exp(-u / 2^R)) for 0 <= u < U0, U0 = least u with EX[u] = 0, EX[U0] = 0; "
           "decimal at 50 digits",
    "gelu": "gelu-tanh/v1: for input exponent f, L = min(ceil(8 * 2^f), lim+1); G[c + L] = rne(2^f * gelu_tanh(c / 2^f)) "
            "for -L <= c < L; c >= L maps to c, c < -L to 0; gelu_tanh(x) = x/2 (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))); "
            "decimal at 50 digits",
    "softcap": "softcap/v1: for cap s and input resolution 2^-R, L = ceil(8 s 2^R); T[z + L] = rne(2^R s tanh(z / (2^R s))) "
               "for -L <= z <= L; |z| > L saturates at T[0] / T[2L]; decimal at 50 digits",
    "rope": "rope/v1: C(t, i) = rne(2^B cos(t w_i)), S(t, i) = rne(2^B sin(t w_i)), w_i the float32 inverse frequency "
            "read exactly; cos/sin of w_i by Taylor series in Q100, t w_i by the angle-addition recurrence in Q100 "
            "(floor), then rne to B bits",
    "isqrt": "isqrt/v1: floor(sqrt(v)), exact",
    "round": "round/v1: every rescale is round-half-to-even of a * 2^-k or a / b",
}


def _rne(x):
    return int(x.to_integral_value(rounding=ROUND_HALF_EVEN))


def rne_py(a, k):
    """round(a / 2^k), ties to even, Python ints, k >= 1."""
    q = a >> k
    r = a - (q << k)
    h = 1 << (k - 1)
    return q + (1 if r > h or (r == h and q & 1) else 0)


def _pi():
    # Machin: pi = 16 atan(1/5) - 4 atan(1/239), each by its alternating series
    def atan_inv(n):
        x = Decimal(1) / n
        x2 = x * x
        total, term, k = x, x, 1
        while True:
            term = -term * x2
            nxt = total + term / (2 * k + 1)
            if nxt == total:
                return total
            total, k = nxt, k + 1

    return 16 * atan_inv(5) - 4 * atan_inv(239)


def _tanh(y):
    if y > 60:
        return Decimal(1)
    if y < -60:
        return Decimal(-1)
    e = (2 * y).exp()
    return (e - 1) / (e + 1)


@cache
def exp_table(e_bits, r_bits):
    """EX[u] = rne(2^E exp(-u/2^R)) up to and including the first zero."""
    out = []
    with localcontext() as ctx:
        ctx.prec = PREC
        scale, step = Decimal(2) ** e_bits, Decimal(2) ** r_bits
        u = 0
        while True:
            v = _rne(scale * (-Decimal(u) / step).exp())
            out.append(v)
            if v == 0:
                break
            u += 1
    return np.array(out, dtype=np.int64)


def gelu_span(f, limit):
    """L = min(ceil(8 * 2^f), limit + 1)."""
    span = GELU_SPAN << f if f >= 0 else -((-GELU_SPAN) >> (-f))
    return min(span, limit + 1)


@cache
def gelu_table(f, span):
    out = []
    with localcontext() as ctx:
        ctx.prec = PREC
        k = (2 / _pi()).sqrt()
        scale = Decimal(2) ** f
        for c in range(-span, span):
            x = Decimal(c) / scale
            g = x / 2 * (1 + _tanh(k * (x + Decimal("0.044715") * x * x * x)))
            out.append(_rne(scale * g))
    return np.array(out, dtype=np.int64)


def softcap_span(cap, r_bits):
    v = Fraction(cap) * SOFTCAP_SPAN * (1 << r_bits)
    return -((-v.numerator) // v.denominator)


@cache
def softcap_table(cap, r_bits):
    """cap is the float soft-capping constant, read exactly."""
    span = softcap_span(cap, r_bits)
    out = []
    with localcontext() as ctx:
        ctx.prec = PREC
        s = Decimal(Fraction(cap).numerator) / Decimal(Fraction(cap).denominator)
        scale = Decimal(2) ** r_bits
        for z in range(-span, span + 1):
            out.append(_rne(scale * s * _tanh(Decimal(z) / (scale * s))))
    return np.array(out, dtype=np.int64)


def _cos_sin_q(x, q):
    """cos and sin of x / 2^q, 0 <= x / 2^q <= 1, by Taylor series in Q`q` (floor)."""
    c, s = 0, 0
    term, k = 1 << q, 0
    while term:
        r = k % 4
        if r == 0:
            c += term
        elif r == 1:
            s += term
        elif r == 2:
            c -= term
        else:
            s -= term
        k += 1
        term = ((term * x) >> q) // k
    return c, s


@cache
def rope_tables(inv_freq_bits, n_pos, b_bits):
    """C, S as int64 [n_pos, len(inv_freq)]; inv_freq given as float32 bit patterns (uint32 ints)."""
    q = ROPE_Q
    one = 1 << q
    cols_c, cols_s = [], []
    for bits in inv_freq_bits:
        w = Fraction(float(np.array([bits], dtype=np.uint32).view(np.float32)[0]))
        if not 0 <= w <= 1:
            raise ValueError(f"inverse frequency {float(w)} outside [0, 1]")
        x = w * one
        if x.denominator != 1:
            raise ValueError("inverse frequency not exact in Q100")
        cw, sw = _cos_sin_q(int(x), q)
        c, s = one, 0
        col_c, col_s = [], []
        for _ in range(n_pos):
            col_c.append(rne_py(c, q - b_bits))
            col_s.append(rne_py(s, q - b_bits))
            if sw:
                c, s = (c * cw - s * sw) >> q, (s * cw + c * sw) >> q
        cols_c.append(col_c)
        cols_s.append(col_s)
    return (np.array(cols_c, dtype=np.int64).T.copy(), np.array(cols_s, dtype=np.int64).T.copy())


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<i8").tobytes()).hexdigest()
