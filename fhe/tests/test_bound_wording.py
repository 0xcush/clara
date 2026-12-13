"""The error bound is described as a heuristic high-probability bound everywhere in fhe/, never as a guarantee."""

import re
from pathlib import Path

FHE = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache"}
TEXT = {".md", ".py", ".txt", ".toml"}
NEGATED = re.compile(r"\b(not a|neither as a|nor as a|no) guarantee\b", re.I)


def _sentences(text):
    flat = re.sub(r"\s+", " ", text)
    return re.split(r"(?<=[.!?;:])\s+", flat)


def _files():
    for p in sorted(FHE.rglob("*")):
        if p.is_file() and p.suffix in TEXT and not SKIP_DIRS & set(p.relative_to(FHE).parts):
            if p.name not in {"uv.lock", "requirements-bella.txt"} and p != Path(__file__).resolve():
                yield p


def test_every_guarantee_mention_is_negated():
    offenders = []
    for p in _files():
        for s in _sentences(p.read_text()):
            if re.search(r"guarant", s, re.I) and not NEGATED.search(s):
                offenders.append(f"{p.relative_to(FHE)}: {s[:160]}")
    assert not offenders, "\n".join(offenders)


OVERCLAIM = re.compile(r"\b(rigorous(ly)? bound|provabl[ey] bound|error is bounded by)\b", re.I)


def test_error_bound_stays_labelled_heuristic():
    import bench
    from clara_fhe import bounds
    section = (FHE / "README.md").read_text().split("## Error bounds", 1)[1].split("\n## ", 1)[0]
    for name, text in (("README Error bounds", section), ("bounds.py docstring", bounds.__doc__),
                       ("bench.py", Path(bench.__file__).read_text())):
        assert re.search(r"heuristic", text, re.I), f"{name} no longer calls the bound heuristic"


def test_no_rigorous_bound_wording():
    offenders = [f"{p.relative_to(FHE)}: {s[:160]}" for p in _files()
                 for s in _sentences(p.read_text()) if OVERCLAIM.search(s)]
    assert not offenders, "\n".join(offenders)


def _row(backend_name, **params):
    return {"backend": backend_name, "model": "mlp", "params": params}


TENSEAL = dict(ring_dim=16384, moduli_bits=[60.0] + [40.0] * 5, special_bits=[60.0],
               security="TC128 (SEALContext check passed; log2 QP = 320 <= MaxBitCount(N, TC128) = 438)")


def test_inference_label_follows_the_backend_that_ran():
    import bench_infer
    from clara_fhe import backend
    label = bench_infer.security_label
    assert label(_row("tenseal", **TENSEAL)).startswith("proven (IND-CPA)")
    not_proven = {
        "openfhe, nothing measured": {"backend": "openfhe", "model": "mlp"},
        "openfhe, primes not exposed": _row("openfhe", ring_dim=16384, log2_q=220.0, moduli_bits=None,
                                            special_bits=None, security="HEStd_128_classic"),
        "tenseal, fails TC128": _row("tenseal", **{**TENSEAL, "moduli_bits": [60.0] + [40.0] * 10}),
        "tenseal, N off the table": _row("tenseal", **{**TENSEAL, "ring_dim": 12288}),
        "tenseal, library check not reported": _row("tenseal", **{**TENSEAL, "security": "unknown"}),
        "desilofhe": _row("desilofhe", **TENSEAL),
    }
    for case, row in not_proven.items():
        assert label(row) == backend.NO_CLAIM, case
    # The prose explains the label; no sentence of it awards one to a named backend.
    assert not [x for x in _sentences(bench_infer.SECURITY) if "proven" in x and re.search(r"tenseal|openfhe", x)]
