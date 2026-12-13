"""Encrypted aggregates and indicators, each with float64 and exact `Fraction` references and a predicted bound.

A workload splits into what the key holder does (`encrypt`, later decrypt) and what the evaluator does
(`evaluate`), which sees ciphertexts plus the public plaintext operands named in `roles`. Inputs are seeded;
the ciphertext randomness comes from the library's own entropy source and is not seeded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from .backend import Backend, Params, sum_rotations
from .bounds import Terms


def frac(a) -> Any:
    """float64 array -> exact Fractions (nested lists)."""
    if np.ndim(a) == 0:
        return Fraction(float(a))
    return [frac(x) for x in a]


def fdot(w, x) -> Fraction:
    return sum((wi * xi for wi, xi in zip(w, x)), Fraction(0))


def fmatvec(m, x) -> list[Fraction]:
    return [fdot(row, x) for row in m]


def finverse(a: list[list[Fraction]]) -> list[list[Fraction]]:
    """Gauss-Jordan over Fraction with partial pivoting on nonzero."""
    n = len(a)
    m = [row[:] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        p = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[p] = m[p], m[c]
        inv = 1 / m[c][c]
        m[c] = [v * inv for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [vr - f * vc for vr, vc in zip(m[r], m[c])]
    return [row[n:] for row in m]


def pow2(n: int) -> int:
    return 1 << math.ceil(math.log2(n))


def diagonals(m: np.ndarray, n: int) -> list[np.ndarray]:
    """Generalised diagonals of an r x n matrix (r <= n): d_k[i] = m[i, (i + k) mod n]."""
    r = m.shape[0]
    return [np.array([m[i, (i + k) % n] for i in range(r)]) for k in range(n)]


@dataclass
class Instance:
    tag: str
    data: dict[str, Any]          # float64 operands
    exact: list[Fraction]         # exact reference outputs
    extra: dict[str, Any] | None = None


class Workload:
    name = ""
    summary = ""
    roles = ""
    n_out = 1

    def params(self) -> Params: ...
    def instances(self, seed: int, batch: int) -> list[Instance]: ...
    def encrypt(self, be: Backend, inst: Instance) -> dict[str, Any]: ...
    def evaluate(self, be: Backend, enc: dict[str, Any], inst: Instance): ...
    def bound(self, t: Terms, inst: Instance) -> np.ndarray: ...

    def numpy(self, inst: Instance) -> np.ndarray: ...

    def decrypt(self, be: Backend, ct, secret_key=None) -> np.ndarray:
        return be.decrypt(ct, self.n_out, secret_key)

    def rng(self, seed: int, i: int) -> np.random.Generator:
        return np.random.default_rng([seed, sum(map(ord, self.name)), i])


# ---------------------------------------------------------------------------------------------------------
class WeightedSum(Workload):
    """w^T x: x encrypted; w public (`plain`) or encrypted under the same key (`enc`)."""

    n = 64

    def __init__(self, w_encrypted: bool):
        self.w_encrypted = w_encrypted
        self.name = "wsum_enc" if w_encrypted else "wsum_plain"
        self.summary = (f"weighted sum w^T x, n = {self.n}, x in [0, 100), w in [0, 1)"
                        + (", w and x encrypted" if w_encrypted else ", x encrypted, w public"))
        self.roles = ("key holder encrypts x and w; evaluator sees only ciphertexts"
                      if w_encrypted else "key holder encrypts x; evaluator holds w in the clear")

    def params(self):
        return Params(depth=1, slots=pow2(self.n), rotations=sum_rotations(self.n))

    def instances(self, seed, batch):
        out = []
        for i in range(batch):
            g = self.rng(seed, i)
            x, w = g.uniform(0, 100, self.n), g.uniform(0, 1, self.n)
            out.append(Instance(f"seed{seed}/{i}", {"x": x, "w": w}, [fdot(frac(w), frac(x))]))
        return out

    def numpy(self, inst):
        return np.array([inst.data["w"] @ inst.data["x"]])

    def encrypt(self, be, inst):
        enc = {"x": be.encrypt(inst.data["x"])}
        if self.w_encrypted:
            enc["w"] = be.encrypt(inst.data["w"])
        return enc

    def evaluate(self, be, enc, inst):
        prod = be.mul(enc["x"], enc["w"]) if self.w_encrypted else be.mul_plain(enc["x"], inst.data["w"])
        return be.sum(prod, self.n)

    def bound(self, t, inst):
        p = pow2(self.n)
        x, w = np.zeros(p), np.zeros(p)
        x[: self.n], w[: self.n] = inst.data["x"], inst.data["w"]
        if self.w_encrypted:
            e = t.mul(t.fresh, x, t.fresh, w)
        else:
            e = t.mul_plain(t.fresh, x, w)
        return t.finish([t.sum_slots(e)], self.n, float(np.abs(w) @ np.abs(x)))


# ---------------------------------------------------------------------------------------------------------
class BudgetTotal(Workload):
    """cost^T x for the certified optimum x that clara_core returns: spend audited without revealing x."""

    name = "budget"
    roles = ("planner holds x (clara_core optimum) and encrypts it; auditor holds the public cost vector and "
             "returns the encrypted total; only the planner decrypts")
    n_max = 16

    def __init__(self, fixtures: Path):
        self.fixtures = Path(fixtures)
        self.summary = (f"budget total cost^T x, x = clara_core optimum on {self.fixtures.name}/ fixtures "
                        "plus seeded synthetic budgets")

    def params(self):
        return Params(depth=1, slots=self.n_max, rotations=sum_rotations(self.n_max))

    @staticmethod
    def _solve(doc: dict, tag: str) -> Instance | None:
        from clara_core.lp.schema import parse_budget
        from clara_core.lp.solve import solve_document

        out = solve_document(doc)
        if out["status"] != "optimal" or not out["certificate"]["verified"]:
            return None
        cost = [p.cost for p in parse_budget(doc).programs]
        x_exact = list(out["certificate"]["exact"]["x"])
        x_rep = np.array([float(Fraction(v)) for v in out["x"]])  # the solver's doubles, as reported
        return Instance(tag, {"x": x_rep, "cost": np.array([float(c) for c in cost])},
                        [fdot(cost, x_exact)],
                        {"cost": cost, "x_exact": x_exact, "objective_exact": out["objective_exact"]})

    def _synthetic(self, g: np.random.Generator) -> dict:
        n = int(g.integers(3, self.n_max + 1))
        progs = []
        for j in range(n):
            progs.append({"id": f"p{j}", "benefit": str(int(g.integers(1, 20))), "cost": str(int(g.integers(1, 10))),
                          "lo": "0", "hi": str(int(g.integers(1, 12)))})
        total = sum(int(p["cost"]) * int(p["hi"]) for p in progs)
        return {"schema_version": "clara.core.lp.budget/0", "budget": str(int(g.integers(total // 4, total))),
                "programs": progs}

    def instances(self, seed, batch):
        from clara_core import canonical
        from clara_core.lp.schema import INPUT_SCHEMA_VERSIONS

        out = []
        for path in sorted(self.fixtures.glob("*.json")):
            doc = canonical.loads(path.read_bytes())
            # core's fixtures dir also holds inputs for its other tools (appraisal, ...): not budgets
            if not isinstance(doc, dict) or doc.get("schema_version") not in INPUT_SCHEMA_VERSIONS:
                continue
            inst = self._solve(doc, path.stem)
            if inst is not None:
                out.append(inst)
        for i in range(batch):
            inst = self._solve(self._synthetic(self.rng(seed, i)), f"seed{seed}/{i}")
            if inst is not None:
                out.append(inst)
        return out

    def numpy(self, inst):
        return np.array([inst.data["cost"] @ inst.data["x"]])

    def encrypt(self, be, inst):
        return {"x": be.encrypt(inst.data["x"])}

    def evaluate(self, be, enc, inst):
        return be.sum(be.mul_plain(enc["x"], inst.data["cost"]), self.n_max)

    def bound(self, t, inst):
        x, c = np.zeros(self.n_max), np.zeros(self.n_max)
        n = len(inst.data["x"])
        x[:n], c[:n] = inst.data["x"], inst.data["cost"]
        # The encrypted doubles differ from the certified vertex and exact costs; that gap is plaintext and exact.
        gap = float(abs(fdot(frac(inst.data["cost"]), frac(inst.data["x"])) - inst.exact[0]))
        b = t.sum_slots(t.mul_plain(t.fresh, x, c)) + gap
        return t.finish([b], n, float(np.abs(c) @ np.abs(x)))


# ---------------------------------------------------------------------------------------------------------
class MatVec(Workload):
    """y = M x (+ b) by generalised diagonals: x is packed twice, [x, x], so a left rotation by k is cyclic."""

    def __init__(self, name, summary, roles, rows, cols):
        self.name, self.summary, self.roles = name, summary, roles
        self.rows, self.cols, self.n_out = rows, cols, rows

    def params(self):
        return Params(depth=1, slots=pow2(2 * self.cols), rotations=tuple(range(1, self.cols)))

    def matrix(self, inst) -> np.ndarray: ...
    def offset(self, inst) -> np.ndarray | None:
        return None

    def numpy(self, inst):
        y = self.matrix(inst) @ inst.data["x"]
        b = self.offset(inst)
        return y if b is None else y + b

    def encrypt(self, be, inst):
        x = inst.data["x"]
        return {"x": be.encrypt(np.concatenate([x, x]))}

    def evaluate(self, be, enc, inst):
        acc = None
        for k, d in enumerate(diagonals(self.matrix(inst), self.cols)):
            if not np.any(d):
                continue
            term = be.mul_plain(enc["x"] if k == 0 else be.rotate(enc["x"], k), d)
            acc = term if acc is None else be.add(acc, term)
        b = self.offset(inst)
        return acc if b is None else be.add_plain(acc, b)

    def bound(self, t, inst):
        m, x, n = self.matrix(inst), inst.data["x"], self.cols
        b = np.zeros(self.rows)
        for k, d in enumerate(diagonals(m, n)):
            if not np.any(d):
                continue
            e = t.fresh + (t.keysw if k else 0.0)
            xs = np.array([x[(i + k) % n] for i in range(self.rows)])
            b += t.mul_plain(e, xs, d)
        mag = float(np.max(np.abs(m) @ np.abs(x)))
        if self.offset(inst) is not None:
            b += t.encode
            mag += float(np.max(np.abs(self.offset(inst))))
        return t.finish(b, n, mag)


class LinearModel(MatVec):
    def __init__(self):
        super().__init__("linear", "linear model y = W x + b, W 8 x 16 ~ N(0, 1/16), b, x in [-1, 1)",
                         "key holder encrypts x; evaluator holds W and b in the clear", 8, 16)

    def matrix(self, inst):
        return inst.data["W"]

    def offset(self, inst):
        return inst.data["b"]

    def instances(self, seed, batch):
        out = []
        for i in range(batch):
            g = self.rng(seed, i)
            W = g.normal(0, 0.25, (self.rows, self.cols))
            b, x = g.uniform(-1, 1, self.rows), g.uniform(-1, 1, self.cols)
            exact = [y + bi for y, bi in zip(fmatvec(frac(W), frac(x)), frac(b))]
            out.append(Instance(f"seed{seed}/{i}", {"W": W, "b": b, "x": x}, exact))
        return out


def leontief(g: np.random.Generator, n: int, lo: float, hi: float) -> np.ndarray:
    """Synthetic technical-coefficient matrix with every column sum drawn in [lo, hi) and row sums < 1."""
    a = g.uniform(0, 1, (n, n))
    return a / a.sum(axis=0) * g.uniform(lo, hi, n)


class IOMultiplier(MatVec):
    """x = L f, L = (I - A)^{-1}: gross output needed to meet final demand f."""

    sectors = 8

    def __init__(self):
        super().__init__("io", f"input-output multiplier x = (I - A)^-1 f, {self.sectors} sectors, synthetic A "
                         "(column sums in [0.3, 0.6)), f in [0, 100)",
                         "statistics office publishes A and L; a ministry encrypts its final-demand scenario f; "
                         "the evaluator returns encrypted gross output; only the ministry decrypts",
                         self.sectors, self.sectors)

    def matrix(self, inst):
        return inst.data["L"]

    def instances(self, seed, batch):
        out = []
        for i in range(batch):
            g = self.rng(seed, i)
            A = leontief(g, self.sectors, 0.3, 0.6)
            Aq = frac(A)
            L = finverse([[Fraction(int(r == c)) - Aq[r][c] for c in range(self.sectors)]
                          for r in range(self.sectors)])
            f = g.uniform(0, 100, self.sectors)
            out.append(Instance(f"seed{seed}/{i}", {"A": A, "L": np.array([[float(v) for v in row] for row in L]),
                                                    "f": f, "x": f}, fmatvec(L, frac(f))))
        return out


# ---------------------------------------------------------------------------------------------------------
class IONeumann(Workload):
    """Stretch: A encrypted too. x_K = sum_{k <= K} A^k f by Horner, v <- f + A v, depth K."""

    sectors = 8
    K = 4
    name = "io_neumann"
    roles = ("key holder encrypts A (by diagonals) and f; evaluator sees only ciphertexts and the public "
             "truncation order K")

    def __init__(self):
        self.n_out = self.sectors
        self.summary = (f"truncated Neumann series sum_(k<={self.K}) A^k f with A and f encrypted, "
                        f"{self.sectors} sectors, synthetic A (column sums in [0.1, 0.2))")

    def params(self):
        n = self.sectors
        return Params(depth=self.K, slots=pow2(2 * n), rotations=tuple(range(1, n)) + (-n,))

    def instances(self, seed, batch):
        n, out = self.sectors, []
        for i in range(batch):
            g = self.rng(seed, i)
            A, f = leontief(g, n, 0.1, 0.2), g.uniform(0, 100, n)
            Aq, fq = frac(A), frac(f)
            v = fq[:]
            for _ in range(self.K):
                v = [fi + y for fi, y in zip(fq, fmatvec(Aq, v))]
            L = finverse([[Fraction(int(r == c)) - Aq[r][c] for c in range(n)] for r in range(n)])
            full = fmatvec(L, fq)
            norm = max(sum(abs(a) for a in row) for row in Aq)
            out.append(Instance(f"seed{seed}/{i}", {"A": A, "f": f}, v, {
                "truncation_max_abs": float(max(abs(a - b) for a, b in zip(v, full))),
                "truncation_bound": float(norm ** (self.K + 1) / (1 - norm) * max(abs(x) for x in fq)),
            }))
        return out

    def numpy(self, inst):
        A, f = inst.data["A"], inst.data["f"]
        v = f.copy()
        for _ in range(self.K):
            v = f + A @ v
        return v

    def encrypt(self, be, inst):
        return {"f": be.encrypt(inst.data["f"]),
                "diag": [be.encrypt(d) for d in diagonals(inst.data["A"], self.sectors)]}

    def evaluate(self, be, enc, inst):
        n, f = self.sectors, enc["f"]
        v = f
        for _ in range(self.K):
            rep = be.add(v, be.rotate(v, -n))  # slots [n, 2n) of v hold only noise, so this packs [v, v]
            acc = None
            for k, d in enumerate(enc["diag"]):
                term = be.mul(d, rep if k == 0 else be.rotate(rep, k))
                acc = term if acc is None else be.add(acc, term)
            v = be.add(acc, f)
        return v

    def bound(self, t, inst):
        A, f, n = inst.data["A"], inst.data["f"], self.sectors
        amax = [float(np.max(np.abs(d))) for d in diagonals(A, n)]
        v, e = f.copy(), t.fresh
        for _ in range(self.K):
            e_rep = 2 * e + t.keysw
            m = float(np.max(np.abs(v)))
            acc = sum(t.mul(e_rep + (t.keysw if k else 0.0), m, t.fresh, a) for k, a in enumerate(amax))
            e = acc + t.fresh + float(np.max(np.abs(f))) * t.encode + t.rescale  # f brought to acc's level
            v = f + A @ v
        return t.finish(np.full(n, e), n * self.K, float(np.max(np.abs(v))))


def workloads(fixtures: Path | None) -> list[Workload]:
    out: list[Workload] = [WeightedSum(False), WeightedSum(True)]
    if fixtures is not None:
        out.append(BudgetTotal(fixtures))
    out += [LinearModel(), IOMultiplier(), IONeumann()]
    return out


@dataclass
class Check:
    workload: str
    backend: str
    tag: str
    max_abs: float
    max_rel: float
    bound_abs: float      # nan when the backend gives no noise model
    ratio: float          # max over outputs of |error| / bound; <= 1 means within the predicted bound
    ok: bool | None       # None: no bound to check against


def check(wl: Workload, be: Backend, inst: Instance, got: np.ndarray, t: Terms | None) -> Check:
    """Errors against the exact reference, computed exactly then rounded once."""
    err = np.array([float(abs(Fraction(float(g)) - e)) for g, e in zip(got, inst.exact)])
    ref = max(float(abs(e)) for e in inst.exact)
    rel = float(err.max() / ref) if ref else math.inf
    if t is None:
        return Check(wl.name, be.name, inst.tag, float(err.max()), rel, math.nan, math.nan, None)
    b = wl.bound(t, inst)
    return Check(wl.name, be.name, inst.tag, float(err.max()), rel, float(b.max()), float(np.max(err / b)),
                 bool(np.all(err <= b)))


def run_one(wl: Workload, be: Backend, inst: Instance) -> np.ndarray:
    return wl.decrypt(be, wl.evaluate(be, wl.encrypt(be, inst), inst))
