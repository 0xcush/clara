"""Deterministic arithmetic, range-fitted Chebyshev approximations and their factored CKKS form.

Bit-reproducibility across machines is the point of the first half. BLAS kernels and libm transcendental
functions differ by CPU (summation order, FMA, SIMD exp), so everything that feeds the trained weights uses
only IEEE-754 operations that are correctly rounded (+, -, *, /, sqrt) in a fixed order: `mm` and `tsum`
accumulate left to right or by explicit halving, and `exp`, `erf`, `cos` are evaluated by fixed-length series. Within one numpy
version the weights are then a function of the seed alone.

Approximations: f on [lo, hi] is mapped to t in [-1, 1] and projected on Chebyshev polynomials at M
Chebyshev-Gauss nodes, truncated at degree d (near-minimax for smooth f), then converted to monomials in t.
For CKKS the monomial form is factored into quadratics (t - m)^2 + c and at most one linear factor: each
quadratic costs one squaring, so degree d costs 1 + ceil(log2 ceil(d / 2)) levels when the affine map into
each factor is folded into the plaintext operand that produces it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

LN2 = 0.6931471805599453
PI = 3.141592653589793
SQRT2 = 1.4142135623730951
SQRT_2PI = 2.5066282746310002
TWO_OVER_SQRT_PI = 1.1283791670955126
NODES = 512
GRID = 4001  # uniform grid on [-1, 1] for reported errors


# --- deterministic arithmetic --------------------------------------------------------------------------------
def tsum(a: np.ndarray, axis: int = 0) -> np.ndarray:
    """Sum along `axis` by repeated halving: elementwise adds only, order fixed by the length."""
    a = np.moveaxis(np.asarray(a, dtype=np.float64), axis, 0)
    while a.shape[0] > 1:
        if a.shape[0] % 2:
            a = np.concatenate([a, np.zeros((1,) + a.shape[1:])])
        h = a.shape[0] // 2
        a = a[:h] + a[h:]
    return a[0] if a.shape[0] else np.zeros(a.shape[1:])


SEQUENTIAL = 64  # contractions up to this length accumulate left to right; longer ones by halving


def mm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a @ b over the last axis of a and the first of b (b is 2-D), without BLAS."""
    k = a.shape[-1]
    if k > SEQUENTIAL:
        return tsum(a[..., :, None] * b, axis=-2)
    acc = a[..., 0:1] * b[0]
    for i in range(1, k):
        acc = acc + a[..., i:i + 1] * b[i]
    return acc


def bmm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Batched a @ b: (..., n, k) x (..., k, m), without BLAS."""
    k = a.shape[-1]
    if k > SEQUENTIAL:
        return tsum(a[..., :, :, None] * b[..., None, :, :], axis=-2)
    acc = a[..., :, 0:1] * b[..., 0:1, :]
    for i in range(1, k):
        acc = acc + a[..., :, i:i + 1] * b[..., i:i + 1, :]
    return acc


def exp(x) -> np.ndarray:
    """e^x = 2^n e^r, |r| <= ln2 / 2, e^r by a 16-term Taylor series."""
    x = np.asarray(x, dtype=np.float64)
    n = np.floor(x / LN2 + 0.5)
    r = x - n * LN2
    acc = np.ones_like(r)
    for k in range(16, 0, -1):
        acc = 1.0 + acc * r / k
    return np.ldexp(acc, n.astype(np.int64))


def erf(x) -> np.ndarray:
    """Taylor series for |x| <= 2.5, Laplace continued fraction for erfc beyond, +-1 past 6."""
    x = np.asarray(x, dtype=np.float64)
    z = np.minimum(np.abs(x), 6.0)
    zs = np.minimum(z, 2.5)
    term, acc = zs.copy(), zs.copy()
    for n in range(1, 40):
        term = -term * zs * zs / n
        acc = acc + term / (2 * n + 1)
    small = TWO_OVER_SQRT_PI * acc
    zl = np.maximum(z, 2.5)
    frac = zl.copy()
    for k in range(50, 0, -1):
        frac = zl + (k / 2) / frac
    large = 1.0 - exp(-zl * zl) / (frac * math.sqrt(PI))
    out = np.where(z <= 2.5, small, large)
    return np.sign(x) * out


def cos(x) -> np.ndarray:
    """cos on [0, pi] by a 30-term Taylor series."""
    x = np.asarray(x, dtype=np.float64)
    x2, acc = x * x, np.ones_like(x)
    for k in range(30, 0, -1):
        acc = 1.0 - acc * x2 / ((2 * k) * (2 * k - 1))
    return acc


def gelu(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + erf(x / SQRT2))


def gelu_grad(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + erf(x / SQRT2)) + x * exp(-0.5 * x * x) / SQRT_2PI


def inv(x) -> np.ndarray:
    return 1.0 / np.asarray(x, dtype=np.float64)


FUNCTIONS = {"gelu": gelu, "exp": exp, "inv": inv}


# --- range-fitted polynomials --------------------------------------------------------------------------------
def horner(coef, t) -> np.ndarray:
    """sum_k coef[k] t^k."""
    acc = np.zeros_like(np.asarray(t, dtype=np.float64)) + coef[-1]
    for c in coef[-2::-1]:
        acc = acc * t + c
    return acc


def derivative(coef) -> np.ndarray:
    return np.array([k * coef[k] for k in range(1, len(coef))] or [0.0])


def cheb_to_mono(c: np.ndarray) -> np.ndarray:
    d = len(c) - 1
    t_prev, t_cur = np.zeros(d + 1), np.zeros(d + 1)
    t_prev[0] = 1.0
    out = c[0] * t_prev
    if d >= 1:
        t_cur[1] = 1.0
        out = out + c[1] * t_cur
    for k in range(2, d + 1):
        t_next = -t_prev.copy()
        t_next[1:] = t_next[1:] + 2.0 * t_cur[:-1]
        out = out + c[k] * t_next
        t_prev, t_cur = t_cur, t_next
    return out


def cheb_fit(f, lo: float, hi: float, degree: int, nodes: int = NODES) -> np.ndarray:
    """Monomial coefficients in t = (x - mid) / half of the degree-`degree` Chebyshev truncation of f."""
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    theta = PI * (np.arange(nodes) + 0.5) / nodes
    x = cos(theta)
    g = f(mid + half * x)
    tk_prev, tk = np.ones(nodes), x
    c = np.zeros(degree + 1)
    for k in range(degree + 1):
        tk_k = tk_prev if k == 0 else tk
        c[k] = 2.0 * tsum(g * tk_k) / nodes
        if k >= 1:
            tk_prev, tk = tk, 2.0 * x * tk - tk_prev
    c[0] = c[0] / 2
    # Exactly zero what is rounding noise (GELU's odd terms above t^1), so the factored degree is the real one.
    c = np.where(np.abs(c) < 1e-13 * np.max(np.abs(c)), 0.0, c)
    return cheb_to_mono(c)


@dataclass
class Approx:
    """A polynomial standing in for `fn` on the input range [lo, hi]; inputs are scaled to t in [-1, 1]."""

    fn: str
    lo: float
    hi: float
    coef: np.ndarray  # monomial, in t

    @property
    def mid(self) -> float:
        return (self.lo + self.hi) / 2

    @property
    def half(self) -> float:
        return (self.hi - self.lo) / 2

    @property
    def degree(self) -> int:
        nz = np.nonzero(self.coef)[0]
        return int(nz[-1]) if len(nz) else 0

    def t(self, x):
        return (np.asarray(x) - self.mid) / self.half

    def __call__(self, x):
        return horner(self.coef, self.t(x))

    def grad(self, x):
        return horner(derivative(self.coef), self.t(x)) / self.half

    def errors(self) -> dict:
        t = np.linspace(-1.0, 1.0, GRID)
        e = np.abs(horner(self.coef, t) - FUNCTIONS[self.fn](self.mid + self.half * t))
        return {"max_abs": float(np.max(e)), "mean_abs": float(np.mean(e))}

    def outside(self, x) -> float:
        x = np.asarray(x)
        return float(np.mean((x < self.lo) | (x > self.hi)))

    def to_dict(self) -> dict:
        return {"fn": self.fn, "lo": self.lo, "hi": self.hi, "coef": [float(c) for c in self.coef]}

    @classmethod
    def from_dict(cls, d) -> "Approx":
        return cls(d["fn"], float(d["lo"]), float(d["hi"]), np.asarray(d["coef"], dtype=np.float64))


def fit(fn: str, observed_lo: float, observed_hi: float, degree: int, margin: float) -> Approx:
    w = observed_hi - observed_lo
    lo, hi = observed_lo - margin * w, observed_hi + margin * w
    return Approx(fn, lo, hi, cheb_fit(FUNCTIONS[fn], lo, hi, degree))


def depth(degree: int) -> int:
    """Levels of the factored evaluation, input affine map folded upstream."""
    if degree <= 1:
        return 0
    return 1 + math.ceil(math.log2(math.ceil(degree / 2)))


def tradeoff(fn: str, observed_lo: float, observed_hi: float, margin: float, degrees=range(2, 9)) -> list[dict]:
    rows = []
    for d in degrees:
        a = fit(fn, observed_lo, observed_hi, d, margin)
        rows.append({"degree": d, "effective_degree": a.degree, "depth": depth(a.degree), **a.errors()})
    return rows


def lowest_degree(rows: list[dict], target: float) -> int | None:
    ok = [r["degree"] for r in rows if r["max_abs"] <= target]
    return min(ok) if ok else None


# --- factored form for CKKS (inference only; not part of the trained weights) ---------------------------------
@dataclass
class Factored:
    """p(t) = lead * prod_i f_i(t); quadratic f = (t - m)^2 + c, linear f = t - m; peak = max |f| on [-1, 1].

    Roots come from np.roots (LAPACK), so the factors may differ across machines in the last bits; they only
    reorganise the evaluation of the fixed coefficients, and tests bound the difference.
    """

    lead: float
    factors: list[tuple[str, float, float, float]] = field(default_factory=list)  # (kind, m, c, peak)

    @property
    def depth(self) -> int:
        quad = any(k == "quad" for k, *_ in self.factors)
        return int(quad) + math.ceil(math.log2(len(self.factors))) if self.factors else 0

    def __call__(self, t):
        t = np.asarray(t, dtype=np.float64)
        out = np.full_like(t, self.lead)
        for kind, m, c, _ in self.factors:
            out = out * ((t - m) ** 2 + c if kind == "quad" else t - m)
        return out


def factor(coef: np.ndarray) -> Factored:
    nz = np.nonzero(coef)[0]
    d = int(nz[-1]) if len(nz) else 0
    coef = np.asarray(coef[: d + 1], dtype=np.float64)
    if d == 0:
        raise ValueError("constant polynomial")
    roots = np.roots(coef[::-1])
    cplx = sorted((r for r in roots if r.imag > 1e-12), key=lambda r: r.real)
    real = sorted(float(r.real) for r in roots if abs(r.imag) <= 1e-12)
    grid = np.linspace(-1.0, 1.0, GRID)
    factors = []

    def add(kind, m, c):
        f = (grid - m) ** 2 + c if kind == "quad" else grid - m
        factors.append((kind, float(m), float(c), float(np.max(np.abs(f)))))

    for r in cplx:
        add("quad", r.real, r.imag ** 2)
    while len(real) >= 2:
        r1, r2 = real.pop(0), real.pop(0)
        add("quad", (r1 + r2) / 2, -((r1 - r2) / 2) ** 2)
    if real:
        add("lin", real[0], 0.0)
    return Factored(float(coef[d]), factors)
