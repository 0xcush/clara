# VIPR certificates

Status: implemented for completed exact branch-and-bound trees. Cutting planes and exact SCIP
export remain out of scope.

## Why

The exact branch-and-bound in `clara_core/milp/exact_bb.py` proves MILP optimality only up to 30 integer columns
and 20 000 nodes, without cutting planes. VIPR (Verifying Integer Programming Results) is a solver-independent
file format for LP-based branch-and-cut proofs, checkable in exact rational arithmetic. We export a VIPR 1.1
file from a completed exact-B&B tree and check it with a verifier that shares no code with the producer.

## Sources

- Format spec, version 1.1: https://github.com/scipopt/vipr/blob/master/cert_spec_v1_1.md (read at blob
  `097bbe85a605ddc7fae4c89309bcbef2bb18211f`, 2026-10-31).
- K. K. H. Cheung, A. Gleixner, D. E. Steffy, "Verifying Integer Programming Results", IPCO 2017, LNCS,
  pp. 148-160, doi:10.1007/978-3-319-59250-3_13.
- Upstream checker: https://github.com/scipopt/vipr at commit `99eec197a49b2bd9ad33c1f4c7afabe93caa6511`.

## What is implemented

### Producer (`clara_core/milp/vipr.py`)

Writes VIPR 1.1 from a completed, already-verified exact-B&B tree:

- `VAR` / `INT` / `OBJ min` / `CON` (finite bounds first, then rows in `lower()` order);
- `RTP range z z` with the verified incumbent, or `RTP infeas`;
- `SOL` with that incumbent (empty for infeasibility);
- `DER`: one `asm` per branching bound, `lin` from each node's exact dual (or Farkas ray), `uns` to close each
  branching disjunction, ending in a constraint with an empty assumption set that matches `RTP`.

Rationals are spelled as integers or `p/q` (no decimals: GMP/`viprchk` rejects some decimal forms). No floats.

### Checker, ours (`clara_core/milp/vipr_check.py`)

Independent exact replay of `asm`, `lin`, `rnd`, `uns`. Rejects `sol`, `lin weak`, `lin incomplete`. Imports
only `fractions`, the standard library and `clara_core.canonical` (enforced by the independence test; it does
not import the producer, exact B&B, or HiGHS).

### Checker, upstream (`viprchk`)

A required second judge. `tools/build_viprchk.sh OUTDIR` fetches the pinned commit's GitHub tarball, checks its
sha256, builds `viprchk` alone from the unmodified upstream source (its own minimal CMakeLists outside the source
tree: no `viprchk_parallel`/TBB, no `viprcomp`/SoPlex/Boost), and copies every upstream example `.vipr` next to it.
Nothing is vendored or committed.

| item | value |
|---|---|
| commit | `99eec197a49b2bd9ad33c1f4c7afabe93caa6511` |
| tarball | `https://github.com/scipopt/vipr/archive/<commit>.tar.gz`, sha256 `239e0310b28c897ad2c188980f17bbcd68fb36fca960d70e0868d217a870696f` |
| output | `OUTDIR/viprchk`, `OUTDIR/COMMIT`, `OUTDIR/BUILD_INFO` (toolchain, binary sha256), `OUTDIR/examples/` |
| binary | `VIPRCHK=OUTDIR/viprchk`; default `~/.cache/clara/vipr/viprchk` |
| GMP | system `libgmp-dev` (CI), or `GMP_DIR=<prefix>` with `include/gmpxx.h` and `lib/libgmpxx.so` |
| CI | build `viprchk`, export `VIPRCHK`, run `CI=true pytest core -q` |

Verdict: accepted iff `viprchk` exits 0 and prints `Successfully verified`. Agreement tests (`test_vipr.py`,
`test_vipr_upstream.py`, `test_vipr_property.py`) fail under `CI=true` when the binary is missing and skip,
printing the reason, elsewhere. They require:

- our exports and the documented tampers: same verdict from both;
- every upstream example at the pin (listed with sha256 and `viprchk`'s verdict in
  `tests/vipr_upstream_examples.txt`; 5 accepted, 8 rejected): same verdict from both;
- a seeded property test (seed and case count printed in the test output): random bounded MILPs with 2 to 6
  integer columns, some integer-infeasible by construction, exact B&B, export, both accept; then one mutation per
  certificate (a `lin` multiplier, a `CON` bound or branching `asm`, a row right-hand side, the `RTP` range, a
  `SOL` value), each built so the certificate states something false, and both reject.

The upstream examples found one bug in our checker: `rnd` rounded `G` right-hand sides with floor division, so
`ceil(-1/2)` came out as `-1` and the valid `cg.vipr` was rejected. Fixed with an exact `math.ceil`; a unit test
pins negative cases.

Known differences, none reachable from our producer: `viprchk` gives `sol` a meaning (an `L` cut-off on `OBJ` at
the best `SOL` objective, minus 1 when the objective is integral) where we reject it; `viprchk` stops at the
first derivation with no assumptions that proves `RTP`, while we check every line and require the last one to;
`viprchk` honours the free-after index (constraints referenced after it is freed fail), which we ignore. The sealed
result records our checker only (`vipr_checker: clara_core.milp.vipr_check`), so the output hash does not depend on
whether `viprchk` is installed.

### Result fields

On every MILP result: `vipr_sha256`, `vipr_check` (`passed` | `failed: <reason>` | `not run: <why>`),
`vipr_checker` (`clara_core.milp.vipr_check` when a check ran). CLI:
`python -m clara_core.lp solve --vipr OUT.vipr IN.json`.

### Honest HiGHS labels

Any MIP solve with a finite `mip.time_limit` or a nonzero `mip.mip_rel_gap` / `mip.mip_abs_gap` records those
keys under `solver_claims.heuristic_knobs` and sets `solver_claims.label` to `heuristic, not certified`. When our
own certificate proves the result anyway (`proven_optimal` / `infeasible_certified` with a named `proof`), the knobs
stay listed and the label is `solver claim unused; result proven by exact_bb` (or `by relaxation`): the HiGHS bound
is never the proof.

## What VIPR proves here (and what it does not)

A passed VIPR check on our export proves, in exact rational arithmetic under the VIPR 1.1 rules, the same claim
the completed exact B&B already made: either infeasibility (`RTP infeas`) or that no feasible integer point beats
the verified incumbent (`RTP range z z` in minimisation form). Security label: `proven` under the assumption that
the checker implements the spec correctly (cross-checked with upstream `viprchk`, required in CI).

It does **not** prove results outside the exact-B&B limits, does not cover cutting planes, does not certify
HiGHS's own tree, and does not replace the LP certificates for the relaxation / fixed LP. Incomplete VIPR 1.1
reasons (`lin weak`, `lin incomplete`) are rejected; we never emit them.

## Mapping

| situation | `proof` | `vipr_check` |
|---|---|---|
| exact B&B completed, VIPR export checks | `exact_bb` | `passed` |
| exact B&B off / skipped / not needed | `relaxation` or none | `not run: …` |
| VIPR export or check fails | unchanged from exact B&B | `failed: …` |

A rejected VIPR never downgrades a status the relaxation or exact B&B already proved; it is reported.

## Format notes (version 1.1)

See the upstream spec. Reasons we accept: `asm`, `lin`, `rnd`, `uns`. We reject `{ sol }`; `viprchk` at the pin
accepts it as an objective cut-off (see Known differences above), but our producer never emits it.
