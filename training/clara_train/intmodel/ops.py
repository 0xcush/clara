"""Exact int64 primitives over two array backends: numpy (CPU reference) and torch (CPU or CUDA).

Every primitive is written once against `Ops`, so both backends run the same sequence of integer operations; the
only backend-specific pieces are the matmul and a handful of reductions. Rounding is round-half-to-even everywhere
(`rne_shift`, `rne_div`); there is no other rounding mode in the integer model.

Matmul. numpy multiplies int64 arrays natively (no BLAS, exact by construction). torch has no int64 GEMM on CUDA, so it
multiplies in float64 and splits the contraction dimension into chunks small enough that every partial sum is an
integer below 2^53: then every product and every addition the GEMM performs is exact in IEEE double whatever the
summation order, blocking or thread count, and the result converts back to int64 without loss. The chunk length is
floor((2^53 - 1) / (amax * bmax)) from static bounds on the operands, so the check never depends on the data. It
assumes a GEMM built from IEEE double multiplies and adds (true of MKL, OpenBLAS and cuBLAS DGEMM on A100); it does
not hold for Strassen-type or emulated-FP64 GEMMs.
"""

import numpy as np

EXACT = (1 << 53) - 1


def lim(bits):
    """Largest magnitude of a signed `bits`-wide value under symmetric clamping: 2^(bits-1) - 1."""
    return (1 << (bits - 1)) - 1


class Ops:
    name = "?"

    # backend hooks ------------------------------------------------------------------------------------------------
    def asarray(self, a):
        raise NotImplementedError

    def numpy(self, t):
        raise NotImplementedError

    def matmul(self, a, b, amax, bmax):
        raise NotImplementedError

    def where(self, c, a, b):
        raise NotImplementedError

    def clip(self, a, lo, hi):
        raise NotImplementedError

    def floordiv(self, a, b):
        raise NotImplementedError

    def sum(self, a, axis, keepdims=False):
        raise NotImplementedError

    def amax(self, a, axis, keepdims=False):
        raise NotImplementedError

    def count(self, mask):
        raise NotImplementedError

    def sqrt_guess(self, v):
        raise NotImplementedError

    def repeat(self, a, n, axis):
        raise NotImplementedError

    def swap(self, a, i, j):
        raise NotImplementedError

    def concat(self, xs, axis):
        raise NotImplementedError

    def minimum(self, a, b):
        raise NotImplementedError

    def argmax(self, a, axis):
        raise NotImplementedError

    def arange(self, n):
        raise NotImplementedError

    # exact integer arithmetic, backend-neutral ---------------------------------------------------------------------
    def rne_shift(self, a, k):
        """round(a / 2^k), ties to even; k >= 1 (int or array broadcastable to a)."""
        q = a >> k
        r = a - (q << k)
        half = 1 << (k - 1) if isinstance(k, int) else (k * 0 + 1) << (k - 1)
        up = (r > half) | ((r == half) & ((q & 1) == 1))
        return self.where(up, q + 1, q)

    def requant(self, a, k):
        """round(a * 2^-k) for any integer k, ties to even: an exact left shift when k <= 0."""
        if isinstance(k, int):
            if k <= 0:
                return a << (-k)
            return self.rne_shift(a, k)
        left = self.clip(-k, 0, 63)
        right = self.clip(k, 0, 63) + 1
        return self.rne_shift(a << (left + 1), right)

    def rne_div(self, a, b):
        """round(a / b) for b > 0, ties to even."""
        q = self.floordiv(a, b)
        r2 = (a - q * b) * 2
        up = (r2 > b) | ((r2 == b) & ((q & 1) == 1))
        return self.where(up, q + 1, q)

    def isqrt(self, v):
        """floor(sqrt(v)) for 0 <= v < 2^62, exact: a float64 guess, then integer correction until r^2 <= v < (r+1)^2."""
        r = self.sqrt_guess(v)
        for _ in range(8):
            hi = r * r > v
            lo = (r + 1) * (r + 1) <= v
            if not (self.count(hi) or self.count(lo)):
                return r
            r = self.where(hi, r - 1, self.where(lo, r + 1, r))
        raise AssertionError("isqrt did not converge")

    def clamp(self, a, bits):
        """Saturate to +-lim(bits); returns (clamped, number of saturated elements)."""
        m = lim(bits)
        n = self.count((a > m) | (a < -m))
        return (self.clip(a, -m, m) if n else a), n


def chunk_len(amax, bmax):
    return max(1, EXACT // max(1, amax * bmax))


class NumpyOps(Ops):
    """CPU reference. `matmul="int64"` (default) multiplies int64 natively; `"f64"` uses the chunked float64 method,
    which is BLAS-fast and must give the same integers."""

    name = "numpy"

    def __init__(self, matmul="int64"):
        assert matmul in ("int64", "f64")
        self.mm = matmul

    def asarray(self, a):
        return np.asarray(a, dtype=np.int64)

    def numpy(self, t):
        return np.asarray(t, dtype=np.int64)

    def matmul(self, a, b, amax, bmax):
        if self.mm == "int64":
            return np.matmul(a, b)
        k = a.shape[-1]
        step = chunk_len(amax, bmax)
        out = None
        for s in range(0, k, step):
            part = np.matmul(a[..., s:s + step].astype(np.float64), b[..., s:s + step, :].astype(np.float64))
            part = part.astype(np.int64)
            out = part if out is None else out + part
        return out

    def where(self, c, a, b):
        return np.where(c, a, b)

    def clip(self, a, lo, hi):
        return np.clip(a, lo, hi)

    def floordiv(self, a, b):
        return np.floor_divide(a, b)

    def sum(self, a, axis, keepdims=False):
        return np.sum(a, axis=axis, keepdims=keepdims, dtype=np.int64)

    def amax(self, a, axis, keepdims=False):
        return np.max(a, axis=axis, keepdims=keepdims)

    def count(self, mask):
        return int(np.count_nonzero(mask))

    def sqrt_guess(self, v):
        return np.floor(np.sqrt(v.astype(np.float64))).astype(np.int64)

    def repeat(self, a, n, axis):
        return np.repeat(a, n, axis=axis) if n > 1 else a

    def swap(self, a, i, j):
        return np.swapaxes(a, i, j)

    def concat(self, xs, axis):
        return np.concatenate(xs, axis=axis)

    def minimum(self, a, b):
        return np.minimum(a, b)

    def argmax(self, a, axis):
        return np.argmax(a, axis=axis)

    def arange(self, n):
        return np.arange(n, dtype=np.int64)


class TorchOps(Ops):
    """torch int64 tensors on `device`; matmul by the chunked float64 method on every device."""

    name = "torch"

    def __init__(self, device="cpu"):
        import torch

        self.torch = torch
        self.device = torch.device(device)

    def asarray(self, a):
        t = self.torch
        if isinstance(a, t.Tensor):
            return a.to(device=self.device, dtype=t.int64)
        return t.as_tensor(np.asarray(a, dtype=np.int64), device=self.device)

    def numpy(self, a):
        return a.detach().cpu().numpy().astype(np.int64)

    def matmul(self, a, b, amax, bmax):
        t = self.torch
        k = a.shape[-1]
        step = chunk_len(amax, bmax)
        out = None
        for s in range(0, k, step):
            part = t.matmul(a[..., s:s + step].to(t.float64), b[..., s:s + step, :].to(t.float64)).to(t.int64)
            out = part if out is None else out + part
        return out

    def where(self, c, a, b):
        t = self.torch
        if not isinstance(a, t.Tensor):
            a = t.tensor(a, dtype=t.int64, device=self.device)
        if not isinstance(b, t.Tensor):
            b = t.tensor(b, dtype=t.int64, device=self.device)
        return t.where(c, a, b)

    def clip(self, a, lo, hi):
        return self.torch.clamp(a, lo, hi)

    def floordiv(self, a, b):
        return self.torch.div(a, b, rounding_mode="floor")

    def sum(self, a, axis, keepdims=False):
        return self.torch.sum(a, dim=axis, keepdim=keepdims, dtype=self.torch.int64)

    def amax(self, a, axis, keepdims=False):
        return self.torch.amax(a, dim=axis, keepdim=keepdims)

    def count(self, mask):
        return int(self.torch.count_nonzero(mask).item())

    def sqrt_guess(self, v):
        t = self.torch
        return t.floor(t.sqrt(v.to(t.float64))).to(t.int64)

    def repeat(self, a, n, axis):
        return self.torch.repeat_interleave(a, n, dim=axis) if n > 1 else a

    def swap(self, a, i, j):
        return a.transpose(i, j)

    def concat(self, xs, axis):
        return self.torch.cat(xs, dim=axis)

    def minimum(self, a, b):
        t = self.torch
        if not isinstance(b, t.Tensor):
            b = t.tensor(b, dtype=t.int64, device=self.device)
        return t.minimum(a, b)

    def argmax(self, a, axis):
        # first maximal index, as numpy
        return self.torch.argmax(a, dim=axis)

    def arange(self, n):
        return self.torch.arange(n, dtype=self.torch.int64, device=self.device)


def get_ops(backend):
    if isinstance(backend, Ops):
        return backend
    if backend in (None, "numpy"):
        return NumpyOps()
    if backend == "numpy-f64":
        return NumpyOps("f64")
    if backend == "torch":
        return TorchOps("cpu")
    if isinstance(backend, str) and backend.startswith("torch:"):
        return TorchOps(backend.split(":", 1)[1])
    raise ValueError(f"unknown backend {backend!r}")
