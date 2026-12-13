# clara_fhe

CKKS encrypted aggregates and indicators. v0: weighted sums, budget totals over `clara_core` optima, a linear
model and input-output multipliers, each evaluated under encryption and checked against a float64 reference, an
exact `Fraction` reference and an error bound predicted from the parameters. Python 3.11 (the BELLA II node's),
TenSEAL as the primary backend, N = 2^14 by default, CPU only.

## On the node (Clara's measurements, BELLA II compute-0-1, 2026-10-30)

Reported by Clara from her testbed session; not re-measured here.

- Python 3.11.17, no compiler.
- `tenseal`: works. CKKS N = 2^14: encrypt 4096 slots 21 ms, dot product 210 ms.
- `openfhe` (openfhe-python): installs, does not import on 3.11.
- `desilofhe`: works on CPU (mult 81 ms); GPU path untested.
- Phantom and `liberate-fhe`: need a compiler, fail to install.

## Workloads

`clara_fhe/agg.py`. Inputs are synthetic and seeded; nothing private is processed.

| name | computes | who knows what | depth |
|---|---|---|---|
| `wsum_plain` | `w^T x`, n = 64 | key holder encrypts `x`; evaluator holds `w` in the clear | 1 |
| `wsum_enc` | `w^T x`, n = 64 | key holder encrypts `x` and `w`; evaluator sees ciphertexts only | 1 |
| `budget` | `cost^T x`, `x` = certified optimum from `clara_core` on `core/tests/fixtures/` plus seeded synthetic budgets | planner encrypts `x`; auditor holds `cost`; only the planner decrypts | 1 |
| `linear` | `y = W x + b`, W 8 x 16 | key holder encrypts `x`; evaluator holds `W`, `b` | 1 |
| `io` | `x = L f`, `L = (I - A)^-1`, 8 sectors | statistics office publishes `A`, `L`; a ministry encrypts its final-demand scenario `f`; only the ministry decrypts gross output | 1 |
| `io_neumann` | `sum_{k<=4} A^k f` by Horner | key holder encrypts `A` (by diagonals) and `f`; evaluator sees ciphertexts and `K` | 4 |

Matrix-vector products use generalised diagonals (`d_k[i] = M[i, (i+k) mod n]`) on `x` packed as `[x, x]`, so
`n - 1` rotations and one plaintext-multiplication level. Sums are rotate-and-add (`log2 n` rotations).
`io_neumann` re-packs `[v, v]` each step with one rotation by `-n`; its reference is the truncated series,
and the truncation error against the exact `L f` is reported separately with the a priori bound
`||A||_inf^(K+1) / (1 - ||A||_inf) ||f||_inf`.

Cross-check against the deterministic core: `budget` takes `x` from `clara_core.lp.solve.solve_document`
(certificate verified, exact vertex), encrypts the solver's doubles, and compares the decrypted total to
`cost^T x` at the exact vertex. On the five feasible LP fixtures the optimum spends the whole budget, and the
tests assert that too. `clara_core` v0 has no IO or indicator module yet, so the other workloads are checked
only against this lane's own `Fraction` references. `clara_core` pins Python 3.12, so it cannot be a path
dependency of this 3.11 project; `tests/conftest.py` and `bench.py` import it from `../core`, and `highspy` is
in the dev group.

## Backends

`clara_fhe/backend.py`, one interface: `keygen`, `encrypt`, `decrypt`, `add`, `add_plain`, `mul_plain`, `mul`,
`rotate`, `sum`. `Params.ring_dim` defaults to 2^14; a backend goes higher only if the modulus chain does not fit
at 128-bit classical security.

- `tenseal` (`tenseal==0.3.18`, SEAL through `tenseal.sealapi`; primary, the only required backend): chain
  `[60, 40 x depth]` plus a 60-bit special prime; `N` is 2^14 unless `log2 QP` exceeds
  `CoeffModulus.MaxBitCount(N, TC128)`; the `SEALContext` is built with `sec_level_type::tc128`. Rescaling is
  manual. Multiplying by a plaintext encoded at the prime about to be dropped keeps the scale exact. Adds across
  levels and scales go through a multiply-by-one at a computed scale, so scales never need to be forced equal.
- `openfhe` (BSD-2-Clause): RNS-CKKS, `FLEXIBLEAUTO` (exact scale tracking), hybrid key switching,
  `HEStd_128_classic`, ring dimension set to 2^14. **Not available on the node** and not in this project's
  lock: the `*.22.4` wheels bundle only `openfhe.cpython-310-x86_64-linux-gnu.so` (read from the
  `1.6.1.0.22.4` wheel), so they install on 3.11 but do not import; the `*.24.4` wheels require Python >= 3.12.
  The backend is kept for comparisons under Python 3.12 (`openfhe==1.6.1.0.24.4`); no test or check
  depends on it, and the tests run it only when it imports.
- `desilofhe` (`desilofhe==2.0.1`, extra `desilo`; opt-in): DESILO's closed-source RNS-CKKS. Its licence (the
  DESILO FHE Library Binary Software License Agreement, in the wheel) is **non-commercial only**, forbids
  redistribution and requires a citation. Used only when named (`bench.py --backend desilofhe`), never by
  default, because of that licence and because it exposes neither its moduli, scale, error distribution nor a
  security level: its rows report measured error with no predicted bound and carry no security claim.
  `bench.check_claims` refuses to write a report in which a `desilofhe` row carries any security text other
  than `backend.NO_CLAIM`. GPU use beyond v0 is out of scope until its licence is settled. The engine fixes `N` from
  `max_level` (wheel 2.0.1 on this box: levels 1-2 give N = 8192, 3-7 give 16384, 8 gives 32768, read from
  `Engine.slot_count`), so depth-1 workloads run at `max_level = 3` to get N = 2^14. `--gpu` selects
  `mode="gpu"`: untested. The CPU wheel refuses it with `RuntimeError: Not supported mode`; a GPU run needs a
  `desilofhe-cu*` build.

`backend.available()` lists the default backends that import (tenseal, then openfhe); `desilofhe` is never
included, so neither `bench.py` without `--backend` nor the test suite's backend list selects it.
`tests/test_desilo_optin.py` asserts all three with every backend made to look installed.

Parameters (`bench.py` writes them per run, from the libraries):

| workload | backend | N | log2 Q | primes | special | scale | depth | security reported |
|---|---|---|---|---|---|---|---|---|
| depth-1 workloads | tenseal | 16384 | 100 | 60 40 | 60 | 2^40 | 1 | `TC128`, log2 QP 160 <= 438 |
| `io_neumann` | tenseal | 16384 | 220 | 60 40 40 40 40 | 60 | 2^40 | 4 | `TC128`, log2 QP 280 <= 438 |
| depth-1 workloads | openfhe | 16384 | 100 | 60 + 40 requested; primes not exposed | not exposed | 2^40 | 1 | `HEStd_128_classic` |
| `io_neumann` | openfhe | 16384 | 220 | 60 + 4 x 40 requested | not exposed | 2^40 | 4 | `HEStd_128_classic` |
| all | desilofhe | 16384 | not exposed | not exposed | not exposed | not exposed | 1 or 4 | none reported |

SEAL's `MaxBitCount` follows its table of the HomomorphicEncryption.org standard for ternary secrets at
128-bit classical security: N 8192: 218 bits, N 16384: 438 bits
(https://github.com/microsoft/SEAL/blob/main/native/src/seal/util/hestdparms.h). At depth 1 SEAL would accept
N = 8192; N = 2^14 is the default chosen for the node, not a security minimum.

## Security statement

Label: **proven**, for IND-CPA, for the `tenseal` and `openfhe` backends, under these assumptions (the
`desilofhe` backend reports no parameters or security level; its results carry no security label):

- decision-RLWE is hard at the reported (N, Q, P), uniform ternary secret, error sigma 3.19 (OpenFHE) or
  3.2 (SEAL), at the 128-bit classical level of the HomomorphicEncryption.org tables as each library enforces
  them (OpenFHE in `GenCryptoContext`, SEAL in `SEALContext` with `tc128`);
- the parties are honest-but-curious. Nothing authenticates the evaluator's output: a malicious evaluator can
  return any ciphertext. Evaluation keys are public, and circuit privacy is not claimed;
- IND-CPA covers ciphertexts that cross a boundary. In `bench.py` and the tests, key holder and
  evaluator share one process. That measures cost and error; it does not protect anything from whoever
  controls the machine. On the testbed, a key generated in the session is readable by the node's admins while
  the session runs.

**IND-CPA^D caveat.** CKKS decryption returns the message plus noise that depends on the secret key. Li and
Micciancio (EUROCRYPT 2021, https://doi.org/10.1007/978-3-030-77870-5_23) show that decrypted results, once
shared with an adversary, can reveal the key, so IND-CPA does not cover that setting. **This implementation
does not apply provable noise flooding.** SEAL adds no decryption noise. OpenFHE's default
`FIXED_NOISE_DECRYPT` adds Gaussian noise of sqrt(2) times an error estimate taken from the imaginary
parts during `Decode`
(https://github.com/openfheorg/openfhe-development/blob/main/src/pke/lib/encoding/ckkspackedencoding.cpp);
that is a heuristic. OpenFHE's `NOISE_FLOODING_DECRYPT` mode with its two-phase noise estimation is the
countermeasure analysed for this attack
(https://github.com/openfheorg/openfhe-development/blob/main/src/pke/examples/CKKS_NOISE_FLOODING.md), and
v0 does not use it. Until it does, decrypted outputs go only to the key holder.

Keys are generated at run time and held in memory only. Nothing serialises a secret key. Public keys and
ciphertexts are serialised only to measure their size: in memory for OpenFHE, and for SEAL to a temporary file
under the system temp directory, deleted immediately.

## Error bounds

`clara_fhe/bounds.py` derives each workload's per-output bound from N, sigma, the scale, the key-switching
digits and the circuit. It is a heuristic high-probability bound, not a guarantee: it rests on the CLT
independence heuristic and the two assumptions marked below, none of which is proven for these circuits. The
evidence that it holds is the measured error divided by the bound, reported for every run. Its terms:

- zero-mean noise polynomials have independent coefficients (the usual CLT heuristic); a slot's real part then
  has variance `N V / 2`, and each term is 6 standard deviations, over the scale;
- fresh encryption takes the encryption randomness as wide as the error (sigma^2 rather than 2/3), which
  covers a Gaussian or ternary `u`;
- key switching adds a mean term besides the zero-mean one. Digits on `[0, q_j)` have mean `q_j / 2`, and a
  floored mod-down has mean -1/2. Both multiply `J = 1 + X + ... + X^(N-1)`, and `|J(z)|` reaches `2N/pi` at the
  slot whose root is nearest 1. SEAL rotations show this as a per-key error of about 5e-7 in slot 0 at scale
  2^40, about 50 times the per-slot standard deviation. OpenFHE exposes neither its primes nor P, so its
  `q_j / P` is taken as 1 for every tower (an assumption); its bounds are correspondingly looser;
- OpenFHE's decoder noise is added as `sqrt(2) max(B, floor)` on top of the circuit bound `B`. This assumes its
  imaginary-part estimate tracks the real-part error (an assumption);
- float64 rounding in the plaintext pipeline (encode/decode FFT, `L` rounded from its exact value) adds
  `2^-53 (n + 8 log2 N sqrt(slots)) max(1, |y|)`.

In a quick benchmark (Oct 2026, Python 3.11.17, this lock), observed error divided by the
bound ranged from 7e-4 to 7e-2 for SEAL (largest on the rotation-heavy `io` and `linear`). OpenFHE, run
earlier on a Python 3.12 venv with `openfhe==1.6.1.0.24.4`, ranged from 2e-5 to 6e-4. Report the observed
error as the measurement and the ratio as the evidence for the heuristic; report the bound neither as a
guarantee nor as an expected precision. `bench.py` exits non-zero when any ratio exceeds 1. `desilofhe` has
no bound; its error is measured only.

## Run

Here (CPU, uv, Python 3.11; `core/` is imported from the tree for `budget`):

    uv run --project fhe pytest fhe -q
    uv run --project fhe python fhe/bench.py --quick --out runs/fhe-agg-bench    # 3 timed runs, batch 4
    uv run --project fhe python fhe/bench.py --out runs/fhe-agg-bench-full       # 10 runs, batch 32
    uv run --project fhe --extra desilo python fhe/bench.py --quick --backend desilofhe --out runs/fhe-desilo
    uv run --project fhe --extra desilo pytest fhe -q --opt-in-backend desilofhe

The system Python may differ; uv fetches its managed CPython 3.11.17 for this project. The pytest header (and,
under `-q`, the summary) prints the interpreter each run used.

`bench.py` runs each (backend, workload) pair in a child process, so peak RSS is per pair. It writes
`report.json` and `report.md`, and refuses an `--out` that git would track. `--backend` (alias `--backends`)
takes one or more of `tenseal openfhe desilofhe`; the default is every default backend that imports. SEAL
and OpenFHE use OpenMP; set `OMP_NUM_THREADS` to pin them. The report records the variable and the thread count
observed. Inputs are seeded (`--seed`). Key and ciphertext randomness comes from each library's CSPRNG and is
not seeded.

On a BELLA II node (CPU path, Python 3.11):

    pip install --require-hashes --no-deps --target "$PIP_TARGET" -r fhe/requirements-bella.txt
    PYTHONPATH="$PIP_TARGET:fhe" python fhe/bench.py --quick --out "$OUT"

`requirements-bella.txt` is `uv.lock` exported for cp311 with every wheel hash: the runtime dependencies
(`tenseal`, `numpy`) plus the `node` group (`highspy`, for `budget`); `pytest` and `desilofhe` are not in it.
`--no-deps` is safe because the export is the full closure. The target gets its own pinned `numpy`, which
shadows the preinstalled one for processes that put `$PIP_TARGET` first. Regenerate after `uv lock` with

    uv export --project fhe --frozen --no-dev --group node --no-emit-project --python 3.11 > fhe/requirements-bella.txt

`tests/test_export.py` re-exports and fails if the file differs. `desilofhe` is not staged for the node; a run
there waits on the licence question above.

`$PIP_TARGET` and `$OUT` must be outside the synced home repo, or git-ignored. Encrypt the report with
`bella/pack.py` before the session ends, so nothing leaves the testbed in plaintext. `bench.py` finds `core/` next to `fhe/`;
without it `budget` is skipped and listed in the report.

## Encrypted inference

Two models, defined so the `mpc` lane runs the same weights on the same inputs: `MODEL_CARD.md` has the data,
seeds, weight hashes and the eval subset. `clara_fhe/models/` holds the MLP (64-32-10) and the attention
block (8 tokens, d = 8, no layernorm), each with a polynomial and an original-activation forward pass.
`clara_fhe/train.py` trains both, pure numpy and bit-reproducible. `clara_fhe/infer.py` is the encrypted
forward pass, `bench_infer.py` the benchmark.

Errors are reported in two parts on the same weights: approximation (poly plaintext vs GELU, exp, 1/x) and
encryption (decrypted vs poly plaintext). Each polynomial is a Chebyshev truncation on its site's observed
input range plus 5%, scaled to [-1, 1]. The report gives max and mean error against the true function on that
range, the share of eval inputs outside it, and degree 2 to 8 against error and depth. GELU meets 1e-2 at
degree 6 (mlp) and 7 (block). exp and 1/x stay at degree 2 (max error 0.27 and 0.053): degree 4 would bring
exp to 7e-3 for one more level.

Packing, folding and levels are documented in `infer.py`. In short: one ciphertext per input feature,
samples in slots. Affine maps and polynomial leading coefficients fold into the plaintext weights. Each
polynomial is a product of quadratic factors, one squaring each. Depth: mlp 5, block 10. A numpy shadow
backend runs the same circuit without noise: it counts the levels (which then set `Params.depth`), records
the largest slot value, and matches the poly model to 1e-14. Parameters: N = 2^14 and the largest scale up to
2^40 whose chain `[s + 20, s x depth, s + 20]` fits SEAL's 128-bit limit: 2^40 for mlp, 2^33 for block (log2
QP 436 <= 438).

No error bound is predicted for inference. `bounds.py` covers the aggregate circuits only. The tolerance on
encrypted vs poly logits, 3e-6 (mlp) and 4.5e-3 (block), is set from measurement, not derived: about 5x the
worst per-run maximum of the ten runs below. `bench_infer.py` exits non-zero above it.

Key and encryption randomness is not seeded. tenseal 0.3.18 does expose SEAL's seeded factory
(`EncryptionParameters.set_random_generator(Blake2xbPRNGFactory(seed))`), but SEAL then restarts the same
stream on every draw in that context: two encryptions of one plaintext are byte-identical, and the components
of a relinearisation key share their mask and error, which exposes s^2. A run seeded that way has neither the
noise distribution nor the security of a real run, and per-draw seeds are not reachable from Python, so
`bench_infer.py` uses SEAL's CSPRNG and refuses `--seed`. `tests/test_infer.py` checks both effects on the
pinned wheel. The stable figure for the paper is therefore the median of the per-run maxima over K runs (K is
in the report), not a bit-reproducible number; the spread over those runs is reported beside it as measured,
not as a bound. A real deployment never seeds key generation in any case.

The ten runs behind the tolerance (2026-10-31, AMD EPYC, 16 CPUs, Python 3.11.17, tenseal 0.3.18, commit
fc9ad62 plus this change, n = 512, fresh keys each run):

    uv run --project fhe python fhe/bench_infer.py --runs 10 --n-eval 512 --out <dir>

| model | per-run max abs encryption error, runs 1-10 | median | max | tolerance |
|---|---|---|---|---|
| mlp | 5.87e-7 4.13e-7 4.34e-7 5.52e-7 4.84e-7 5.14e-7 4.89e-7 4.16e-7 3.99e-7 3.92e-7 | 4.59e-7 | 5.87e-7 | 3e-6 |
| block | 2.02e-4 2.86e-4 3.51e-4 3.21e-4 8.64e-4 3.05e-4 7.99e-5 1.52e-4 2.26e-4 4.34e-4 | 2.95e-4 | 8.64e-4 | 4.5e-3 |

Security: as above (IND-CPA under RLWE, honest-but-curious, the IND-CPA^D caveat, no noise flooding), but the
claim is per row: `bench_infer.security_label` gives a row the proven (IND-CPA) label only when the backend
that ran reported N and every prime and log2 QP is within the 128-bit classical table (`TC128_MAX_BITS`,
checked against SEAL's `MaxBitCount`); any other row, including every `openfhe` row (OpenFHE does not expose
its primes) and every `desilofhe` row, carries `backend.NO_CLAIM`. The data owner holds the key and alone
decrypts the logits. The model owner holds the weights and polynomials in plaintext. Weights are therefore not
protected from the evaluator, the logits allow query-based model extraction, and the circuit shape is public.
Full statement in `bench_infer.SECURITY` and each report.

Two quick runs (Oct 2026, AMD EPYC, 16 CPUs, tenseal 0.3.18, n = 32 in one forward pass;
key randomness is not seeded, so the encryption error varies):

| model | acc original / poly / encrypted | approx max | enc max | eval | keygen | input cts | rotation keys | peak RSS |
|---|---|---|---|---|---|---|---|---|
| mlp | 0.969 / 0.969 / 0.969 | 0.32 | 3.2e-7 to 4.9e-7 | 6.3 to 6.5 s | 0.15 s | 64 (80 MB) | none | 364 MiB |
| block | 0.781 / 0.906 / 0.906 | 0.37 | 3.7e-4 to 5.5e-4 | 11.5 to 12.0 s | 1.6 s | 8 (15 MB) | 7 (161 MB) | 1360 MiB |

A forward pass costs the same for 1 sample as for a full batch: up to 8192 (mlp) or 512 (block) samples at
N = 2^14.

    uv run --project fhe python fhe/bench_infer.py --quick --out runs/fhe-infer-bench      # trains, n = 32, 2 runs
    uv run --project fhe python fhe/bench_infer.py --out runs/fhe-infer-bench-full         # n = 512, 5 runs
    PYTHONPATH="$PIP_TARGET:fhe" python fhe/bench_infer.py --quick --out "$OUT"           # on a BELLA II node

The A100 run uses the same script with `--backend desilofhe --gpu`. That path is untested: it needs a
`desilofhe` CUDA build, and using one waits on the licence question above. The report's device field records CPU
or GPU and the backend.

## GPU CKKS on PyPI (survey, not integrated)

Read from PyPI's JSON API on 2026-10-30 (`https://pypi.org/pypi/<name>/json`, plus wheel metadata and the
bundled LICENSE where noted).

| package | scheme | licence | CUDA | wheels | source |
|---|---|---|---|---|---|
| `desilofhe` 2.0.1 | RNS-CKKS, CPU and NVIDIA GPU per its description | DESILO FHE Library Binary Software License Agreement (in the wheel): non-commercial use only, no redistribution, mandatory citation; commercial use needs a separate licence | classifier `Environment :: GPU :: NVIDIA CUDA`; whether this wheel enables the GPU is not verified | cp311-cp315 manylinux_2_34 | https://pypi.org/project/desilofhe/ |
| `desilofhe-cu124` / `-cu128` / `-cu130` 1.17.0 | as above | same agreement (read from the `desilofhe_cu128` wheel) | CUDA 12.4 / 12.8 / 13.0 by suffix (an assumption); the testbed's torch is cu128 | cp310-cp314 manylinux_2_34 | https://pypi.org/project/desilofhe-cu128/ |
| `liberate-fhe` 0.9.1 | RNS-CKKS, multi-GPU, Python and CUDA on torch | BSD-3-Clause-Clear (metadata also carries an "Other/Proprietary" classifier) | through torch; pins `numpy<2`, `torch>=2,<3` | cp310, cp311 manylinux_2_35 only, Python < 3.12 | https://pypi.org/project/liberate-fhe/, https://github.com/desilo/liberate-fhe |
| `orion-fhe` 1.0.2 | CKKS for neural networks on Lattigo (Go) | not stated in metadata | none (CPU) | cp39-cp312 | https://pypi.org/project/orion-fhe/ |
| `nufhe` 0.0.3 | TFHE, not CKKS | GPLv3 | optional `pycuda` | py3 | https://pypi.org/project/nufhe/ |
| `concrete-python` 2.11.0 | TFHE (Zama), not CKKS | BSD-3-Clause per metadata | not checked | cp310+ | https://pypi.org/project/concrete-python/ |

On the node (Clara, 2026-10-30): `desilofhe` runs on CPU, its GPU path untested; Phantom and `liberate-fhe`
need a compiler and fail to install.

No PyPI project exists under `phantom-fhe`, `openfhe-gpu`, `tenseal-gpu`, `heaan-sdk`, `cheddar-fhe` or `cufhe`
(404 from the JSON API). For a GPU v1, `desilofhe-cu128` matches the node's CUDA, but its licence forbids
redistribution and commercial use and requires a citation, so it is not used by default; v0 wires the CPU
wheel in as the opt-in `desilofhe` backend with an untested `--gpu` switch, and keeps it out of every default
run and check. `liberate-fhe` is open but needs Python <= 3.11, numpy < 2 and, on the node, a compiler.

## Tests

`tests/test_backend.py`: every primitive on every default backend that imports, and on `desilofhe` only with
`--opt-in-backend desilofhe` and the `desilo` extra, including a depth-2 add across levels. Collection fails if
`tenseal` does not import. `tests/test_agg.py` (default backends only): every workload decrypts within its
predicted bound; float64 references agree with the `Fraction` ones; budget totals equal the fixture budgets
and decrypt within the bound; a wrong secret key does not decrypt within the bound (SEAL returns noise, OpenFHE
refuses to decode); the Neumann truncation stays within its a priori bound; the exact inverse is exact; inputs
are reproducible from the seed.
`tests/test_desilo_optin.py`: no default path selects `desilofhe`, and a `desilofhe` row carrying a security
label is refused. `tests/test_infer.py`: training reproduces the model card's hashes, twice in one process
for the mlp; the eval subset is fixed; encrypted logits on four seeded inputs match the poly model within the
tolerance and the shadow pass within 1e-10; factored polynomials match their coefficients; the trainer's
gradients match finite differences; a seeded SEAL factory repeats its stream (so `--seed` is refused) and the
CSPRNG does not; the 128-bit table matches SEAL's. `tests/test_bound_wording.py` also checks the per-row
security label on passing, failing and unmeasured rows. `tests/test_export.py`: `requirements-bella.txt` matches a fresh export of `uv.lock` and every
pin carries hashes.
