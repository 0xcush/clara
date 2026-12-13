# clara_core

Deterministic decision core: LP and MILP budget allocation solved with HiGHS, returned with certificates that an
independent checker verifies in exact rational arithmetic, plus sensitivity, a budget trade-off table,
public-investment appraisal (NPV, benefit-cost ratio, payback, IRR) and a static tax-transfer microsimulation,
whose figures a checker re-derives with no solver.

## Model

Programs `i` with per-unit `benefit_i`, `cost_i >= 0` and bounds `lo_i <= x_i <= hi_i` (`lo` defaults to 0,
`hi` absent means unbounded). Groups `g` with `sum_{i in g} cost_i x_i <= cap_g` and/or `>= floor_g`.
Total budget `sum_i cost_i x_i <= B`. Maximise `sum_i benefit_i x_i`.

Input `clara.core.lp.budget/1` adds, per program, `kind`: `continuous` (default), `integer` (indivisible units;
integral `lo`, `hi`) or `binary` (a go/no-go project: `x in {0, 1}`, `cost` is its fixed cost, `benefit` its whole
benefit); any non-continuous program makes the instance a MILP. It also adds `budget_sweep`, a list of budgets for
the trade-off table. Version 0 documents are accepted unchanged.

The budget model lowers to one general form, which is all the solver and checker see:

    min c^T x   s.t.   A_ub x <= b_ub,   A_eq x = b_eq,   l <= x <= u

with `c = -benefit`, rows `budget`, then `cap:<g>` / `floor:<g>` (floors negated) in input order.
Input and output are canonical JSON (`clara_core/canonical.py`), every number a string. Inputs are decimals or
`p/q`; solver floats are written as their shortest round-trip decimal, so a reader recovers the exact double.
Schemas: `schemas/budget_input.schema.json`, `schemas/lp_result.schema.json` (`clara.core.lp.result/2`),
`schemas/milp_result.schema.json` (`clara.core.milp.result/2`), `schemas/bb_tree.schema.json`.

## Canonical JSON and hashes

The canonical bytes are RFC 8785 (JCS) for the value types core emits (objects, arrays, strings, booleans, null):
members sorted by the UTF-16 code units of their names, no whitespace, UTF-8, strings escaping only `"`, `\` and
U+0000..U+001F (`\b \t \n \f \r`, otherwise `\u00xx`). There are no JSON numbers, so JCS number
formatting never applies; `loads` rejects them. Tested against the reference vectors in `tests/fixtures/jcs/`.

Every result carries

- `input_sha256`: SHA-256 of the canonical input document;
- `certificate_sha256`: SHA-256 of the canonical bytes of the `certificate` member;
- `output_sha256`: SHA-256 of the canonical bytes of the whole result with the `output_sha256` member removed
  (`certificate_sha256` included).

MILP results also carry `bb_tree_sha256` (the exact B&B tree, null when none ran). Each trade-off point carries
the `certificate_sha256` of its own certificate. These are the hashes receipts bind.

## Certificate

`clara_core/lp/certify.py` imports only numpy, fractions and the standard library. Duals follow HiGHS:
`A^T y + r = c`; `y_i <= 0` on `<=` rows, free on `=` rows; `r_j <= 0` if `l_j = -inf`, `r_j >= 0` if
`u_j = +inf`. With `r+ = max(r, 0)`, `r- = max(-r, 0)` the dual objective is
`D = b^T y + sum_{l_j finite} l_j r+_j - sum_{u_j finite} u_j r-_j`.

Tolerance check: every reported float `v` becomes `Fraction(v)` exactly, and against the exact input data:

| residual | definition | bound |
|---|---|---|
| primal violation | max of `(A_ub x - b_ub)+`, `\|A_eq x - b_eq\|`, `(l - x)+`, `(x - u)+` | `tol * S_data` |
| dual violation | max violation of the sign conditions above | `tol * S_data` |
| stationarity | `max \|c - A^T y - r\|` | `tol * S_data` |
| complementarity | max of `\|y_i (b_i - A_i x)\|` (`<=` rows), `\|r+_j (x_j - l_j)\|`, `\|r-_j (u_j - x_j)\|` | `tol * S_obj` |
| duality gap | `\|c^T x - D\|` | `tol * S_obj` |

`S_data = max(1, |A|, |b|, |c|, finite |l|, |u|)`, `S_obj = max(1, |c^T x|, |D|)`, `tol = 1e-9` exactly.

Exact check (when `n + m <= 200`): from the reported basis, nonbasic columns sit at their bound and nonbasic
rows at their right-hand side; the square basis system and its transpose are solved by Gaussian elimination
over `Fraction`. The exact vertex must be primal feasible, the exact duals dual feasible, the gap exactly 0,
and the reported `x`, `y`, `r` within `tol * max(1, |exact|)` of the exact ones. A singular basis or an
infeasible exact point fails; there is no fallback to the tolerance verdict.

Infeasible: a Farkas ray `y` (`y_i <= 0` on `<=` rows) is checked exactly:
`y^T b > sum_j max_{l_j <= x_j <= u_j} (A^T y)_j x_j`.

`mode` is `exact` when the exact or Farkas check ran, `tolerance` when the instance was above the exact limit,
`unverified` when there was nothing to check (solver error, infeasible without a ray, malformed report).
`verified` is true only if every check that ran passed.

The checker also gives `safe_dual_bound`: any reported row duals, clipped to the right signs, with `r = c - A^T y`
recomputed exactly, give a rigorous lower bound `D(y)` on `min c^T x` by weak duality (none if it needs an infinite
variable bound).

## MILP certificate

HiGHS's branch-and-bound tree is not checkable, so its dual bound is reported under `solver_claims` (`bound` and
`gap`) and is never used. The claim label is `unverified` by default. If the MIP ran with a finite `time_limit` or a
nonzero `mip_rel_gap` / `mip_abs_gap`, those keys are listed under `heuristic_knobs` and the label is
`heuristic, not certified`; when our own certificate proves the result anyway, the knobs stay listed and the label
is `solver claim unused; result proven by exact_bb` (or `by relaxation`), so the HiGHS bound is never read as the
proof. `clara_core/milp/certify.py` checks, in exact arithmetic:

1. Incumbent. Each integer column of the reported point must be within `1e-9` of an integer; it is snapped (every
   snap listed under `certificate.incumbent.snaps`) and any other value fails. Integer columns are then fixed and
   the remaining LP is certified; its exact vertex supplies the continuous columns (`continuous_source:
   fixed_lp_exact`, or `reported` above the exact limit). The point must satisfy every row and bound with zero
   violation and be integral. `x_exact` and `incumbent_value` are that point and its benefit.
2. Bound. The LP relaxation is certified with the LP certificate. In exact mode its exact optimum is
   `relaxation_bound` (`exact_relaxation`); in tolerance mode the safe dual bound of its reported duals
   (`safe_dual`). A failed relaxation certificate makes the result `unverified`.
3. Exact branch-and-bound (below), when the first two leave a gap or an unwitnessed infeasibility.

`certified_gap = relaxation_bound - incumbent_value`, exact, or 0 under `proof: exact_bb`. `status`, `proof`, and
what each proves:

| status | proof | proves |
|---|---|---|
| `proven_optimal` | `relaxation` | incumbent verified and `certified_gap` exactly 0: no integer point is better |
| `proven_optimal` | `exact_bb` | incumbent verified and the exact B&B completed without a strictly better point |
| `measured_gap` | none | incumbent verified; the optimum lies in `[incumbent_value, relaxation_bound]` (exact B&B off or skipped) |
| `feasible` | none | incumbent verified, no finite certified bound |
| `infeasible_certified` | `relaxation` | HiGHS found no integer point and the relaxation's Farkas ray verifies exactly: no point exists at all |
| `infeasible_certified` | `exact_bb` | the relaxation is feasible but every leaf of the exact B&B tree is infeasible by an exact Farkas ray |
| `infeasible_unverified` | none | HiGHS reports no integer point; the relaxation is feasible and cannot witness it (exact B&B off or skipped) |
| `incumbent_not_optimal` | none | the solver output is rejected: the exact B&B found a strictly better integer point (`certificate.exact_bb.best_x`) |
| `unverified` | none | anything else: incumbent or relaxation check failed, inconsistent bound, a rejected B&B tree, or an integer point found where the solver claimed none |

`certificate.verified` is true for `proven_optimal`, `measured_gap`, `feasible` and `infeasible_certified`. A MILP
result uses the word "optimal" only in the statuses `proven_optimal` and `incumbent_not_optimal` (nested LP
reports and tree nodes say `solved`, HiGHS's own status text is not copied). Tests enforce this, and that
`proven_optimal` always has `certified_gap` 0 with a named proof.

## Exact branch-and-bound

`clara_core/milp/exact_bb.py`, checker side (fractions, the standard library and other checker modules only).
It runs on `measured_gap` and `infeasible_unverified` when the instance has at most 30 integer columns
(`max_integer_columns`) and `n + m <= 200` (the exact limit), and stops at 20 000 nodes (`node_cap`) or at
10 000 simplex iterations in one node LP (`node_pivot_cap`, also in the tree's `rules`). Outside those limits
`certificate.exact_bb` is `skipped` with the reason and the status stays as it was; nothing is claimed from a
partial tree.

`completed` means proven optimal (or infeasible) in exact arithmetic within `exact_limit` and `node_cap`; beyond
those limits the answer is HiGHS's plus the LP certificates, and no branch-and-bound proof is claimed.

Search, in the checker's minimisation form `min -benefit^T x`: depth first, down child first, starting from the
verified incumbent's objective (none when the solver reported infeasibility). Node LPs are solved by
`clara_core/lp/simplex.py`, an exact bounded-variable primal simplex over `Fraction` (Bland's rule; phase 1 on
artificials, whose duals give the Farkas ray when the node is infeasible). At each node: infeasible LP:
`pruned_infeasible`; LP bound `>=` best objective so far: `pruned_bound`; LP vertex integral on every integer
column: `integral` (a strictly better one becomes the best point); otherwise `branched` on the lowest-index
fractional integer column `j` at value `v`, children `x_j <= floor(v)` and `x_j >= floor(v) + 1`.

The tree is emitted as `bb_tree` (canonical JSON, `schemas/bb_tree.schema.json`) with `bb_tree_sha256`, also
recorded as `certificate.exact_bb.tree_sha256` and so bound by `certificate_sha256`. Sweep points carry their own
`bb_tree`. Tree fields: `format`, `rules` (the three rules above and `node_pivot_cap`), `start_objective`, and `nodes` in visit order,
each with `id`, `parent`, `side` (`root | down | up`), `lp` (`solved | infeasible`), `bound` (exact node LP
optimum), `basis` (`n + m` statuses in the extended form of `lp/basis.py`), `farkas` (exact ray), `outcome`,
`branch_column`, `branch_value`, and `x` (leaf solution of an `integral` node).

`exact_bb.verify_tree` replays the rules over a given tree without calling the simplex: each node's bounds come
from its path; a solved node's basis is factorised exactly by `lp/basis.py` and must be primal and dual feasible
for that node's LP, which fixes the bound, the vertex, the branching column and value and the outcome; an
infeasible node's ray must pass the exact Farkas check; the node list must be exactly the replayed visit order
(no dropped or added node) within the node cap. `verify` checks the recorded trees instead of searching again,
and searches only where OUT records none. Every field of the tree schema is tampered with in the tests and each
change is rejected.

## VIPR certificates

When exact B&B completes with `proof: exact_bb`, `clara_core/milp/vipr.py` exports a VIPR 1.1 file from the tree
(`asm` per branching bound, `lin` from each node's exact dual or Farkas ray, `uns` to close each disjunction).
`clara_core/milp/vipr_check.py` replays the VIPR rules in exact `Fraction` arithmetic and imports nothing from the
producer or the solver; that is the checker sealed into `vipr_checker`. The upstream `viprchk`, built at a pinned
commit by `tools/build_viprchk.sh DIR` (`VIPRCHK=DIR/viprchk`, default `~/.cache/clara/vipr/viprchk`), is a required
second judge: the agreement tests fail under `CI=true` without it and skip with the reason locally. Both checkers
must agree on our exports, on every example `.vipr` upstream ships (`tests/vipr_upstream_examples.txt`, accepted
and rejected ones), and on a seeded property test (random bounded MILPs with 2 to 6 integer columns, both accept;
one mutation per certificate, both reject). With `viprchk` built and on `PATH`,
`CI=true pytest core -q` runs all of it; without it those tests skip. The result carries
`vipr_sha256`, `vipr_check` (`passed` | `failed: …` | `not run: …`) and `vipr_checker`. CLI:
`python -m clara_core.lp solve --vipr OUT.vipr IN.json`. VIPR here confirms the exact-B&B claim; it does not extend
past the B&B limits and does not cover cuts. Details: `docs/vipr-plan.md`.

## Sensitivity

LP results carry `sensitivity`, in the budget model's maximisation terms:

- `shadow_prices[i]`: benefit gained per unit of row `i`'s limit (budget and caps per unit of spend allowed; floors
  per unit of spend required, so usually negative);
- `reduced_costs[j]`: benefit lost per unit of program `j` moved off its bound (0 on basic columns);
- `benefit_ranging[j]`, `rhs_ranging[i]`: intervals of `benefit_j` and of the row's limit over which the reported
  basis stays optimal; `null` ends are infinite. A non-binding row's interval is `[activity, +inf)` for a budget
  or cap and `(-inf, activity]` for a floor.

Labels: `exact` when the LP certificate passed in exact mode (`n + m <= 200`): every value is recomputed from the
exact basis (`clara_core/lp/basis.py`), and HiGHS's `getRanging` output (kept verbatim in `solver_ranging`) is
compared entry by entry within `1e-9 * max(1, |exact|)` (`comparison`). Rows whose slack is basic are listed in
`not_compared`: HiGHS reports a different quantity for them. `solver_reported` otherwise: HiGHS's floats as
reported. MILP results carry `fixed_integer_lp` sensitivity: shadow prices and reduced costs of the LP with every
integer variable fixed at the incumbent (exact when that LP's certificate is), no ranging.

## Trade-off table

With `budget_sweep`, `tradeoff.points` lists one independent solve per budget, ascending, each certified like the
main result (`value` exact, `marginal_value` the budget row's shadow price; MILP points carry status, bound and gap).

For an LP, `tradeoff.breakpoints` traces `V(B)`, which is concave and piecewise linear, over the range spanned by
the sweep and the input budget. From the first exactly certified optimal basis, exact parametric right-hand-side
analysis on the budget row (dual simplex pivots over `Fraction`, ties to the lowest index) yields segments with
exact ends, values and `marginal_value` (benefit per unit of budget); each segment is re-checked exactly at both
ends (`verified`). Bases with equal slope are merged, so `breakpoints` are the budgets where the marginal value
changes. `feasible_from` is the smallest feasible budget when the walk meets infeasibility. MILP values are step
functions of `B` with no basis to follow, so a MILP reports the sweep only.

    uv run --project core python -m clara_core.lp solve IN.json > OUT.json
    uv run --project core python -m clara_core.lp solve --vipr OUT.vipr IN.json > OUT.json
    uv run --project core python -m clara_core.lp verify IN.json OUT.json

`verify` needs no solver: it rebuilds the whole result from IN and the solver-reported fields of OUT
(`x`, duals, basis, ray, ranging, MILP incumbent and sub-reports, sweep reports, solver block) plus the recorded
exact B&B settings and trees, and exits 0 only if the certificate verifies and the rebuild matches OUT byte for
byte.

## Project appraisal

`clara_core/appraisal.py` appraises one or more projects. Each project has yearly benefits and costs (year 0
first, decimal strings) and the document has one real discount rate. For each project the result carries, all
exact:

- NPV at the rate, and the present values of benefits and of costs;
- the benefit-cost ratio (present value of benefits over present value of costs), null when the cost present
  value is 0;
- simple and discounted payback: the earliest year index at which the cumulative flow is >= 0, or null if the
  project never pays back. The discounted sum uses the same rate as the NPV. This is the year index, not a
  fractional interpolation between years;
- the IRR. The sign count is Descartes' rule on the net-flow sequence (zeros skipped). `irr_unique` is true only
  when that count is 1; otherwise the verdict is `multiple or none` and no rate is reported, which is the case of
  several positive roots and the case of none. A unique root that is rational is reported exactly. Otherwise the
  result carries a bracket `[lo, hi]` of rationals, width at most `1e-9` (`certificate.irr_width_max`), inside
  which NPV changes sign.

The sensitivity table is NPV at the rate ±1 and ±2 percentage points, and with every benefit and every cost scaled
by 1±10% and 1±20%. `sensitivity.rate_points`, `benefit_shifts` and `cost_shifts` replace those defaults.

With `select: true` and a `budget`, the NPV-maximising subset of projects whose year-0 costs fit the budget is a
binary knapsack: one binary program per project, benefit equal to its NPV, cost equal to its year-0 cost. That
program is the existing certified MILP. The selection embeds that MILP result, including its certificate.
`verify_appraisal` rebuilds it from the recorded reports and does not import a solver.

Input `clara.core.appraisal/0` (`schemas/appraisal_input.schema.json`). Result `clara.core.appraisal.result/0`
(`schemas/appraisal_result.schema.json`), canonical JSON, with `input_sha256`, `certificate_sha256` and
`output_sha256` as on a budget result.

    uv run --project core python -m clara_core.cli appraise IN.json
    uv run --project core python -m clara_core.cli appraise IN.json -o OUT.json
    uv run --project core python -m clara_core.cli verify-appraisal IN.json OUT.json

`verify-appraisal` exits 0 only when every figure re-derives, the IRR brackets have opposite signs and legal
width, and, if a selection was requested, the MILP certificate verifies and the rebuild matches byte for byte.

## Tax-transfer microsimulation

`clara_core/microsim.py` accounts a household sample under two policies. It is static. Labour supply, the
consumption share and take-up do not respond, and the figures are first-round incidence: the means test reads
per-capita market income before tax and before transfers, so one transfer does not change another's entitlement.

Household market income `Y` is the given amount, or that amount times `members` when `income_unit` is `member`.
Children are `members` minus `adults`. Taxable income is `max(0, Y - allowance * adults)`; the allowance is per
adult. Brackets run from zero, contiguous, and the last is open. The top of a bracket belongs to that bracket.
Tax is the sum of each rate times the slice of taxable income inside it.

A transfer pays `amount` per household, per member, per child or per adult. `children_at_least` withholds it
from a household with fewer children. At or below `threshold_per_capita` the payment is the full amount. Above
that line an omitted `taper` is a cliff, and a recorded `taper` (zero included) withdraws that much per unit of
household market income above `threshold_per_capita * members`, floored at zero.

VAT is `vat_rate * vat_consumption_share * max(Y - income_tax + transfers, 0)`. The base is floored at zero, so
a household taxed past its income is not paid a VAT refund. Disposable income is
`Y - income_tax + transfers - VAT`. A rate above one can leave disposable income negative; negative incomes are
not recoded.

`population_unit` is `person` or `household`. The default, when the field is omitted, is `person`. That is a
change from the earlier behaviour, which weighted households only; `household` still does that and reproduces
those results. Under `person` the analysis weight is `weight * members`, so a household counts once per member
in the Gini, in FGT0 and FGT1, and in the decile ranking and means. Under `household` the analysis weight is
the sampling weight. The result records the unit. `fiscal_cost` does not follow it: either way it is the
sampling weight times income tax plus VAT minus transfers, a sum over households.

For the baseline, the reform, and the reform minus the baseline, the result carries:

- `fiscal_cost`, the sampling-weighted sum of income tax plus VAT minus transfers (revenue minus transfer spending);
- disposable income of each household, in input order;
- the Gini of per-capita disposable income. Order households so `y_1 <= ... <= y_n`, ties by id. With analysis
  weights `w_i`, `W = sum w_i`, cumulative weight `W_i` and `Q = sum w_i y_i`,

      G = sum_i w_i y_i (2 W_i - w_i) / (W Q) - 1

  when the `y_i` are not all equal and `Q` is not zero. All equal, including all zero, gives 0. `Q = 0` with
  unequal incomes gives null. Because negatives are kept, `G` need not lie in `[0, 1]`. The difference of
  Ginis is the reform coefficient minus the baseline coefficient, not the Gini of the change in income;
- FGT0 and FGT1 at `poverty_line`, per capita. FGT0 is the analysis-weighted share with per-capita disposable
  income strictly below the line. FGT1 is the analysis-weighted mean of `max(0, (line - y) / line)`. A
  household on the line is not counted; its gap is zero either way;
- ten deciles of the baseline per-capita disposable ranking, poorest first, ties by id. Walking that order, a
  household is placed wholly in the decile that contains the midpoint of its analysis-weight interval, and is
  not split when its weight crosses a boundary. `mean_gain` is the analysis-weighted mean net transfer
  (disposable minus market income; on the difference, the change in disposable income). `share` is that
  decile's weighted gain over the population's. Both zero gives 0. A zero population total with a nonzero
  decile gives null, and so does the mean of an empty decile.

`verify_microsim` does not call `microsim`. It recomputes the Gini as the weighted mean absolute difference,
`sum_i sum_j w_i w_j |y_i - y_j| / (2 W Q)`, which equals the sorted formula, and rebuilds the other figures
from the same definitions. `problems` is empty only when the rebuild matches.

Input `clara.core.microsim/0` (`schemas/microsim_input.schema.json`). Result `clara.core.microsim.result/0`
(`schemas/microsim_result.schema.json`), canonical JSON, with `input_sha256`, `certificate_sha256` and
`output_sha256` as on a budget result.

The worked sample is `tests/fixtures/microsim_child_vat/households.json`: twenty households and a reform that
adds a child transfer and raises VAT. It is not a top-level file in `tests/fixtures/`, because the budget
determinism and repeatability suites solve every `tests/fixtures/*.json` except `appraisal_*`. The arithmetic
of its cost, Gini, FGT0, FGT1 and poorest decile is in `tests/test_microsim.py`.

    uv run --project core python -m clara_core.cli microsim IN.json
    uv run --project core python -m clara_core.cli microsim IN.json -o OUT.json
    uv run --project core python -m clara_core.cli verify-microsim IN.json OUT.json

`verify-microsim` exits 0 only when the independent re-derivation matches the result byte for byte.

## Knobs

Every option that can change the output is recorded in it, since receipts bind the output hash. `solver.options`
holds every option handed to HiGHS, as strings, prefixed `lp.` (LP solves, including a MILP's relaxation and
fixed LP) or `mip.` (the MILP solve); `solver.version` is the HiGHS version. A test compares the dict each HiGHS
instance receives with the recorded one.

| knob | LP (`lp.*`) | MILP (`mip.*`) |
|---|---|---|
| `threads` | `solve --threads N`, default 1 | same |
| `time_limit` | `solve --time-limit S`, default `inf` | same; the relaxation and fixed LPs always run with `inf` |
| `presolve` | `off` | `choose` (HiGHS default, set explicitly) |
| `random_seed` | `0` | `0` |
| `primal_feasibility_tolerance`, `dual_feasibility_tolerance` | `1e-10` | `1e-10` |
| `mip_feasibility_tolerance`, `mip_rel_gap`, `mip_abs_gap` | | `1e-10`, `0`, `0` (nonzero gaps via `--mip-rel-gap` / `--mip-abs-gap`) |
| `solver`, `simplex_strategy`, `parallel`, `output_flag` | `simplex`, `1` (dual), `off`, `false` | `parallel off`, `output_flag false` |

Checker knobs, recorded in `certificate.exact_bb`: `enabled` (`solve --exact-bb on|off`), `node_cap`
(`--bb-node-cap`, default 20 000), `max_integer_columns` (30), `node_pivot_cap` (`--bb-pivot-cap`, default
10 000). The LP checker's `tol = 1e-9` is recorded in each
tolerance record.

The repeatability test runs every fixture and a 40-program generated MILP 3 times in fresh processes at each of
`threads = 1` and `4`: runs are byte-identical, and the two thread settings differ exactly in `lp.threads`,
`mip.threads` and the hashes over them. No instance has shown any other thread-count dependence; one that did
would be listed in `tests/test_repeatability.py` as `xfail` with the observed difference.

## Certificate and determinism tables

`bench/run.py` generates paper table T2 and the per-machine record that T3 compares. The instances are the
determinism suite: every `tests/fixtures/*.json` except `appraisal_*`, solved with `solve_document`. Each
instance is solved K times in process (`--runs`, default 5) and once in a fresh subprocess with
`PYTHONHASHSEED` pinned, the same subprocess check as `tests/test_determinism.py`. The record carries
status, `certificate.verified`, the gap and bound fields the result has, the residuals of the strongest
check that passed, the median in-process solve time in milliseconds, and the distinct `output_sha256` values. The
platform block is `platform.machine()`, `platform.platform()`, the Python, numpy and highspy versions, and
the git commit when git can report one.

Stdout is the T2 markdown table, or the LaTeX table with `--latex`. `--out FILE` writes the JSON. The last
line is `bench: N instances, M certified, D with more than one output hash`. The process exits non-zero
when any instance has more than one output hash, or an unverified certificate whose status claims
optimality (`optimal`, `proven_optimal`).

`bench/compare.py` reads two or more of those JSON files and prints T3, one column per machine, and whether
the instance's output hashes agree. `--latex` prints the table as LaTeX. It exits non-zero when an instance
is missing from a record or the hashes differ.

    uv run --project core python core/bench/run.py --runs 5 --out vps.json
    uv run --project core python core/bench/run.py --latex
    uv run --project core python core/bench/compare.py vps.json a100.json
    uv run --project core python core/bench/compare.py --latex cpu.json a100.json

## HiGHS on aarch64

Results record HiGHS's floats as reported, and `certificate_sha256` and `output_sha256` cover them, so every pinned
hash depends on the last bit of HiGHS's arithmetic. The pins are x86_64 values (the manylinux x86_64 highspy wheel,
which the RedCLARA/CEDIA BELLA II testbed also installs). The manylinux aarch64 wheel of highspy 1.15.1 is compiled with GCC's default
`-ffp-contract=fast`, which turns `a*b+c` into fused multiply-adds (2,989 `fmadd`-family instructions in its
`libhighs`; the x86_64 wheel has none). That moves duals and ranging by an ulp on 36 of training's 48 fixture budget
documents and changes every hash over them; core's own fixtures happen not to move.

On `platform_machine == 'aarch64'`, `pyproject.toml` therefore points highspy at its PyPI sdist (the same file and
sha256 as the registry entry, `[tool.uv.sources]`) and builds it with `CFLAGS=CXXFLAGS=-ffp-contract=off`
(`[tool.uv.extra-build-variables]`). That build has no fused instructions and matches x86_64 bit for bit. Every other
platform keeps the registry wheel: in `uv.lock` the registry `highspy` entry carries
`resolution-markers = ["platform_machine != 'aarch64'"]` and the sdist entry `platform_machine == 'aarch64'`.
training and evals reach highspy through this package and inherit the source, but build variables are a project
setting, so their `pyproject.toml` repeat them; bella and fhe lock highspy from the registry directly and are not
covered. uv keys its built-wheel cache on the variables, so a build with other flags is never reused.

A cold build costs about 12 CPU-minutes: 280 s wall on a 12-core x86_64 server at load average 45, 572 s at 55. It runs once
per uv cache and Python version; every later sync, in any of the three projects, reuses the cached wheel. scikit-build-core
fetches cmake and ninja from PyPI when the cmake on PATH does not run. Never re-pin a hash to the aarch64 wheel's
values. The guard pins the unfused ranging bits of one budget document and its x86_64 `output_sha256`, once per
project that resolves highspy, since each builds its own: `core/tests/test_highs_platform.py` and
`evals/tests/test_highs_platform.py` run in those suites, and `training/tests/test_highs_platform.py` also checks
that `clara_train.tools.core_solve` records the same result:

    uv run --project core --python 3.11 pytest -q core/tests/test_highs_platform.py

## Tests

    make -C core test          # or: uv run --project core pytest core -q
    uv run --project core --python 3.11 pytest core -q

`requires-python` is `>=3.11,<3.13`; `.python-version` makes 3.12 the default and `--python 3.11` selects the
other. The suite runs under both (the summary line prints `sys.version`), and the pinned output hashes are the
same under both. numpy is pinned to 2.4.6, the last
release supporting 3.11.

Hand-worked fixtures in `tests/fixtures/` (arithmetic in each file's `comment`), Hypothesis property tests
(derandomised), brute-force vertex enumeration for `n <= 4` and integer enumeration for pure-integer MILPs and
binary knapsacks up to 12 items (exact B&B against enumeration in `Fraction`; a beaten incumbent is never
`proven_optimal`), the schema-derived tamper suite for `bb_tree`, byte-for-byte determinism and repeatability
across processes and thread counts, the knob-recording test, pinned output hashes per fixture, and import checks
that keep every checker module (`canonical`, `lp/certify`, `lp/basis`, `lp/simplex`, `lp/sensitivity`,
`milp/certify`, `milp/exact_bb`, `milp/vipr`, `milp/vipr_check`, `tradeoff`) and the verify path independent of the
solver. The tree verifier is also checked never to call the simplex; `vipr_check` imports neither the VIPR
producer nor the search. `docs/vipr-plan.md` records what VIPR proves here and how `viprchk` is built.
