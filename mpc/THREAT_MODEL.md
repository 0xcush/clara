# 2PC threat model (claim C18)

Label: **proven (semi-honest, trusted dealer; implementation not audited)**.

## Adversary

- Semi-honest (honest-but-curious): corrupted parties follow the protocol but may
  try to infer secrets from their view.
- Static corruption of **at most one** of the two online parties P0 and P1.
- The **trusted dealer** that samples Beaver triples is assumed not to collude
  with either party. If the dealer colludes with a party, that party's view plus
  the triples can open the other party's inputs.

## Roles and holdings

| Role   | Holds privately                         | Learns at the end        |
|--------|-----------------------------------------|--------------------------|
| P0     | Model weights (and biases)              | Output logits; public shapes |
| P1     | Input glyphs                            | Output logits; public shapes |
| Dealer | Nothing from the parties (offline RNG)  | Nothing about inputs/weights |

Public circuit parameters (layer shapes, activation polynomial degree and
coefficients used as the Approx stand-in for GELU) are treated as part of the
public circuit description, not as protected weight material.

## Security inheritance

Online multiplication uses Beaver triples
([Beaver, CRYPTO'91, doi:10.1007/3-540-46766-1_34](https://doi.org/10.1007/3-540-46766-1_34)):
each multiply opens only masked values `e = a−u`, `f = b−v` that are simulatable
given the triple when at most one party is corrupt and the dealer is honest.

Fixed-point truncation is SecureML local truncation
([Mohassel & Zhang, IEEE S&P 2017, doi:10.1109/SP.2017.12](https://doi.org/10.1109/SP.2017.12),
Theorem 1): in `Z_2^l` with value bit-width `l_x` and truncation by `l_D` bits,
with probability `1 − 2^{l_x+1−l}` the reconstructed truncated value lies in
`{⌊x⌋−1, ⌊x⌋, ⌊x⌋+1}` (at most one least-significant bit of the remaining
fractional part). This implementation uses `l = 64`, `l_x = 40`, `l_D = 16`
(`FRAC_BITS`), so the per-truncation failure probability is `2^{-23}` and the
success-case absolute real error is at most `2^{-16}`.

Security of the composed MLP circuit is the protocol's simulation argument under
the assumptions above; it is **inherited, not re-proven**. The implementation is
**not audited**.

## What loopback numbers are not

All benches in `mpc/twopc` run three processes on `127.0.0.1`. Latency, bytes and
rounds measured there say **nothing about WAN** (claim C29): no wide-area delay,
loss, or bandwidth figure may be read from them.
