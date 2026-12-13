# clara_twopc — 2PC inference of the `fhe/` MLP

Additive secret sharing over `Z_2^64` fixed-point (`FRAC_BITS = 16`), matrix
Beaver triples from a trusted dealer, SecureML local truncation. Three processes
(dealer, P0 weights, P1 input) talk over TCP on `127.0.0.1`.

**Security label:** `proven (semi-honest, trusted dealer; implementation not audited)`.
See [`../THREAT_MODEL.md`](../THREAT_MODEL.md).

## Setup

```bash
uv sync --project mpc/twopc --python 3.11 --group dev
```

## Tests

```bash
uv run --project mpc/twopc --python 3.11 pytest -q mpc/twopc/tests
```

## Bench

```bash
# 32 eval inputs, 1 run; trains weights into a temp dir
uv run --project mpc/twopc --python 3.11 python mpc/twopc/bench.py --quick

# full: 512 inputs, 5 runs; write report.json / report.md
uv run --project mpc/twopc --python 3.11 python mpc/twopc/bench.py --out /tmp/twopc-bench
```

`--seed` is refused (dealer must use a CSPRNG). Attention-block 2PC is not in
this prototype; MLP end-to-end is.
