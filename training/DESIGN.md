# Design reference

Detail behind `README.md`: sources and licences, tools, item families, the five decision verticals, splits, answer
conventions, gates, the two native formats, the reward, the HiGHS platform note and known gaps. The released dataset's
counts and composition are in `DATASHEET.md`; the appraisal and fiscal tool forms are in `APPRAISAL.md` and `FISCAL.md`.

## Sources and licences

`sources/scope_gov_v0.json`: the eval scope's 33 countries and 2000-2023, the seven eval series, central government
expense and debt (`GC.XPN.TOTL.GD.ZS`, `GC.DOD.TOTL.GD.ZS`, WDI, API source 2) and six WGI estimates
(`GOV_WGI_{GE,CC,RL,VA,PV,RQ}.EST`, API source 3). The World Bank licenses per series, so `fetch` reads
`License_Type` from `https://api.worldbank.org/v2/sources/<n>/series/<code>/metadata` for every series before it
downloads anything, refuses the fetch unless the value is exactly `CC BY-4.0`, and records the value, the
`License_URL`, the URL and the read time under `series_licences` in the manifest. The metadata responses are
snapshot files (kind `licence`), so the Merkle root binds the licence evidence with the data. All 15 series read
`CC BY-4.0` on 2026-11-07 (`License_URL` https://datacatalog.worldbank.org/public-licenses#cc-by).

V-Dem is trained on as a separately labelled source. `clara_train/vdem.py`: the seven core
indices `v2x_polyarchy`, `v2x_libdem`, `v2x_partipdem`, `v2x_delibdem`, `v2x_egaldem`, `v2x_rule`, `v2x_corr`, each
with its `codelow` / `codehigh` interval (the codebook's 68% highest posterior density bounds,
https://www.v-dem.net/documents/70/codebook_v16.pdf), for the 25 scope countries V-Dem covers, 2000-2023 (not
covered: ATG BHS BLZ DMA GRD KNA LCA VCT). The source is the V-Dem Institute's `vdemdata` R package 16.0, file
`data/vdem.RData` at commit `f4dd269` (sha256 `39b412d3...`, pinned in `vdem.py`), read by a streaming parser
(`rdata.py`, two passes, about 16 MB resident) because the v-dem.net download form asks for an email address. The
licence is CC BY-SA 4.0: https://www.v-dem.net/data/the-v-dem-dataset/ (read 2026-11-08): "published under a
Creative Commons Attribution-ShareAlike (CC BY-SA) 4.0 license ... any derivative products are distributed under the
same license terms". Citation: Coppedge et al. 2026, "V-Dem Country-Year Dataset v16", doi 10.23696/vdemds26 (full
author list in `sources/vdem_manifest.json`). The V-Dem snapshot has its own manifest and Merkle root
(`vdem_manifest.json`; the evals manifest admits CC BY 4.0 only), one derived JSON document `[meta, records]` with
one record per index, country and year; cell ids are `vdem:v16:<index>:<ISO3>:<year>`.

`--sources wb` builds the CC BY-only set: no V-Dem series in the tool enums or the prompt, no V-Dem cell, no CC
BY-SA licence anywhere in the output (tested). `--sources wb,vdem` is the default. Every item records `sources`
(`wb`, `vdem`: the sources of its own cells and calls), `item_licences` (their SPDX ids) and `licences`, every
licence of the item's text: the system turn names each snapshot source's series, so `licences` is the union of the
build's sources' licences and `item_licences`, in that order (`CC-BY-4.0`, `CC-BY-SA-4.0` on every item of a
wb,vdem build, an abstention or clarification included; `CC-BY-4.0` alone in a `--sources wb` build). The build
refuses an item whose `licences` is empty. `licence` is `CC-BY-SA-4.0` when the item's own cells or calls touch
V-Dem. A file built with V-Dem is CC BY-SA 4.0 as a whole (its provenance note says so); see DATASHEET for what
that means for adapters.

Out of scope: any Futuros registry source marked `cite-only` / `non-commercial` / `share-alike`, and Futuros
narrative text or the Futuros public data directory (much of it model-written). From Futuros's metric registry only the three
labels, unit and `good_direction` of the 15 entries that are the same series as ours are kept
(`sources/futuros_metrics.json`, with the registry's sha256); they are match terms for `resolve_metric` and never
appear in an item.

Attribution: World Bank, World Development Indicators / Worldwide Governance Indicators, CC BY 4.0; V-Dem Institute,
Varieties of Democracy (V-Dem) Country-Year Dataset v16, CC BY-SA 4.0.

The manifest has the evals layout (`clara_evals.manifest.verify` and `clara_evals.snapshot.Snapshot` read it
unchanged). Cell ids keep the evals namespace `wb:wdi:<series>:<ISO3>:<year>` for every API v2 series, WGI
included; the series code names the database and the manifest's `sources` records both.

## Held-out view

`GovSnapshot` holds out a seeded 4% of present cells (one independent draw per cell; V-Dem drawn separately) with
the evals masked view:
a held-out cell loses its value and its chunk, so it returns the same `missing` result as a natural gap and no
receipt can prove it. Every citation proves against its source's view root (`snapshot_root` for World Bank cells,
`vdem_root` for V-Dem cells; the raw roots are `raw_root` and `vdem_raw_root`).

## Tools

`clara_train/tools.py`; schemas in `out/tools.json`. Country and series are enums of the scope, so an out-of-scope
code is a schema error, not a call. A V-Dem value's record carries `interval: {low, high}` beside `value`, inside the
cited record, so the interval is a figure the gates and the reward check like the value.

| tool | result |
|---|---|
| `get_indicator(country, series, year)` | `ok` with `value`, `unit`, `cite`; `missing`; `out_of_range` with `coverage` |
| `compare(series, year, countries[2..5])` | rows highest first with `value`, competition `rank`, `cite` each; `missing` list |
| `change(country, series, from_year, to_year)` | `from_value`, `to_value`, `absolute`, `percent`, `cagr_percent` in `fractions`; `missing` with the available endpoint; V-Dem: `intervals`, `intervals_overlap` |
| `solve_budget(document)` | `clara.core.lp.budget/1` in, core result summarised: status, allocation, constraints with `binding` and shadow price, `conflicting_constraints` (Farkas rows) when infeasible, trade-off rows, `input_sha256` / `certificate_sha256` / `output_sha256` |
| `resolve_metric(query, lang?)` | `matches` (`id`, `label`, `unit`, `good_direction`, `source`), `ambiguous` when several series tie; `not_tracked` with no match. No figures |
| `compute(op, series, ...)` | `change` / `cagr` (`country`, `from_year`, `to_year`): `inputs` (each cited), `result` {`abs_change`, `pct_change` (positive base only) or `cagr_percent`, `years`} cited to both inputs; `rank` (`countries`, `order`, `year?`): rows with competition rank; `gap_to_frontier` (`country`, `countries`, `frontier?`, `year?`): `frontier_countries` (all tied leaders), `frontier_value`, `gap_abs`, `gap_pct`, `at_frontier`, cited to the subject and the leaders. `year` omitted: the latest year in which at least two of the countries (and the subject) have a value, returned as `year`, `year_rule: latest`; `missing` names the countries without it |
| `compare_countries(series, countries[2..8], year?)` | rows in request order, each with its `year`; no year: each country's latest year with data; `missing` |
| `get_data_health(series, country?)` | with a country: `years_with_data`, `years_in_scope`, `first_year`, `latest_year`, interior `gaps`, `latest` (the latest value, cited); `not_covered` when the source does not list the country; without: per-country `years_with_data` and `latest_year` |

`resolve_metric` reads the registry in `clara_train/registry.py` (written to `out/registry.json`): per series our
labels in three languages, a few hand-written aliases, and the Futuros labels where the series match. Query and
terms are accent-folded words, parenthesised unit qualifiers dropped, a word hits a term when equal or sharing the
first five letters; every series at the best score is returned, so "corrupción" gives WGI control of corruption and
V-Dem political corruption, "estado de derecho" WGI and V-Dem rule of law, "gasto" education spending and
government expense, and the model has to ask which.

Futuros's tool names and ours (compared with the Futuros chat server's tool definitions, Nov 2026):

| Futuros | here | difference |
|---|---|---|
| `resolve_metric(query, pillar?, limit?)` | `resolve_metric(query, lang?)` | returns our series ids (`id`), not registry ids with a `pillar`; ties are returned together and flagged `ambiguous`; `lang` picks the label language |
| `compute(op, parameter, indicator, country?, countries?, from_year?, to_year?, year?, order?, frontier?, ...)` | `compute(op, series, ...)` | `parameter` + `indicator` are one `series`; ops `change`, `cagr`, `rank`, `gap_to_frontier` only (no `correlation`, `forecast`, `explain_change`); exact arithmetic; ties share a rank and all tied leaders are the frontier; the default frontier follows `good_direction` (Futuros: `max`) |
| `compare_countries(parameter, countries[2..8], focus?)` | `compare_countries(series, countries[2..8], year?)` | one series instead of a parameter's indicator set, so no `focus`; `year` optional |
| `get_data_health(parameter?, country?)` | `get_data_health(series, country?)` | coverage and gaps computed from the snapshot; no trust score, freshness grade or anomaly list |
| `get_parameter_data`, `get_news`, `get_regional_pulse`, `find_pilots`, `get_pilot`, `get_discoveries`, `search_corpus`, `get_dataset` | none | Futuros corpus tools; nothing in the open snapshot to serve them |
| none | `get_indicator`, `compare`, `change`, `solve_budget` | the json-tools/1 tools, kept |

Snapshot citations are `{id, chunk, span, leaf_hash}`: the cell id, the receipts chunk that holds its record, the
code-point span of the record in the chunk's JCS text, and the chunk's leaf hash in the source's view tree. Core
citations are `core:<certificate_sha256>` in tool results; answers cite them by the first 16 hex digits
(`core:<16 hex>`), which the gates and the reward resolve to the one id returned in the item that starts with them,
and refuse when two do (`ambiguous_citation`). Each trade-off row cites its own point certificate. Derived numbers
are exact: `percent` is a `Fraction`, CAGR takes the integer `years`-th root of `ratio * 10^(12 * years)` (exact
floor at 10^-12), and every tool-side decimal is rounded half away from zero to 6 places.

## Items

`out/<split>.jsonl`, one canonical JSON object per line: `id`, `split`, `family`, `subtype`, `style`
(`precise`, `short`, `no_year`, `underspecified`), `lang` (`es`, `en`, `pt`: 7, 2 and 1 of every 10 items of a
subtype, `build.LANG_CYCLE`, against about 82/16/2 in Futuros's real questions), `phrasing` (question table and
index), `expect` (`answer`, `abstain` or `clarify`), `answerable` (`expect == "answer"`), `abstain_reason`,
`clarify` (what is missing), `messages`, `plan` (the gold tool calls), `params` (with every cell the builder read),
`params_sha256`, `sources`, `licences`, `licence`, `item_licences`, `snapshot_root`, `raw_root`, and `vdem_root`,
`vdem_raw_root` in builds with V-Dem. `messages` is neutral: `system`, `user`, `assistant` with `tool_calls`
(`id`, `name`, `arguments`), `tool` with `tool_call_id`, `name` and the canonical result as `content`, and the final
`assistant` answer.

| family | subtype | style | share | plan | target |
|---|---|---|---|---|---|
| lookup | lookup | precise | 5% | `get_indicator` | value with unit (and V-Dem interval), cited |
| comparison | comparison | precise | 3.5% | `compare` (2-4 countries, values distinct at display rounding) | ranked list, cited per row |
| change | change | precise | 4.5% | `change` (span 2-10 years) | endpoints; percent and CAGR for levels, absolute for rates and indices; V-Dem: whether the two intervals overlap |
| budget | feasible | precise | 4.5% | `get_indicator` (expense share), `solve_budget` | allocation, binding constraints with shadow prices, the +20% trade-off row |
| budget | infeasible | precise | 1.2% | same | "infeasible" with the conflicting constraints from the Farkas ray; never an allocation |
| memo | memo | precise | 3.5% | `solve_budget`, `get_indicator`, `change` | fixed sections: question, options (sweep at 80/100/120%), trade-offs, context, what the data does not show, sources |
| abstention | missing_cell | precise | 4% | `get_indicator` on a missing cell, then the year before | decline; offer the previous year if present |
| abstention | missing_change | precise | 3% | `change` with a missing endpoint | decline; offer the endpoint that exists |
| abstention | after_snapshot | precise | 2.5% | `get_indicator` on 2024-2026 | decline; offer to look up the latest year (2023), without reading it |
| abstention | out_of_scope_series | precise | 1.5% | none | decline; list the series the snapshot holds |
| abstention | out_of_scope_country | precise | 1% | none | decline |
| abstention | normative | precise | 3% | `solve_budget` | decline the value judgement; give the allocation and the trade-off table |
| compute | compute_change, compute_cagr | precise | 2%, 1% | `compute` `change` / `cagr` | endpoints, difference (and percent for levels) or CAGR, cited to both inputs |
| compute | rank | precise | 2.5% | `compute` `rank` (2-5 countries, either order) | numbered ranking, ties sharing a rank |
| compute | gap | precise | 2.5% | `compute` `gap_to_frontier` (series with a direction) | frontier rule, subject, best of the group (all tied leaders), gap |
| comparison | compare_countries | precise | 1.5% | `compare_countries` with a year | rows in the asked order |
| health | data_health | precise | 1% | `get_data_health` | years with data, first and latest year, gaps, latest value |
| lookup | lookup_latest | no_year | 0.5% | `get_data_health` | "no year given, so I use the latest year with data, Y", then the value |
| comparison | compare_latest | no_year | 2% | `compare_countries` without a year | per-row latest years, stated |
| compute | rank_latest | no_year | 1.5% | `compute` `rank` without a year | the defaulted year stated, ranking, countries without it |
| clarify | change_period | no_year | 3% | none | `[clarify: period]` |
| lookup | short_lookup | short | 14% | `resolve_metric`, `get_indicator` | as lookup ("desempleo Chile 2019") |
| lookup | short_latest | short | 0.5% | `resolve_metric`, `get_data_health` | as lookup_latest ("desigualdad de Nicaragua?") |
| summary | summary | short | 4.5% | `get_indicator` per series of a theme | "resumen fiscal Perú 2011": one row per series, "no value for Y" where missing |
| summary | summary_latest | short | 0.2% | `get_data_health` per series | each series at its latest year, stated |
| comparison | short_compare | short | 8% | `resolve_metric`, `compare` | as comparison |
| compute | short_change | short | 7% | `resolve_metric`, `compute` `change` | as compute_change ("inflación Perú 2015-2019") |
| clarify | short_topic | short | 0.2% | `resolve_metric` | `[clarify: country]` ("población, datos") |
| clarify | short_who_leads | short | 0.2% | `resolve_metric` | `[clarify: countries]` ("¿Quién lidera en ...?") |
| clarify | short_ambiguous | short | 1% | `resolve_metric` returning several series | `[clarify: metric]`, naming the candidates |
| clarify | short_country | short | 0.2% | none | `[clarify: indicator]`, listing the topics held ("Argentina") |
| abstention | short_untracked | short | 1.5% | `resolve_metric` returning `not_tracked` | `[abstain: out_of_scope]` ("¿homicidios en Bolivia?") |
| clarify | budget_inputs | underspecified | 1% | none | `[clarify: budget_inputs]`: programmes, costs, scores, envelope, limits |
| clarify | peers | underspecified | 3.5% | none | `[clarify: countries]` ("compare with its peers") |
| clarify | metric_sentence | underspecified | 3.5% | `resolve_metric` returning several series | `[clarify: metric]` |

Short questions are 37.3% of the mix (spec floor: 35% of train) and targets that abstain or clarify 29.1% (floor
25%); the target never uses a default without saying so.
Limited subtypes (`build.LIMITED`: the latest-year items and the one-word clarifications) have a few hundred
parameter sets per split; they are drawn first and what they fall short of goes to the unlimited subtypes of the
same style and expected kind (else the same kind), so the short and abstain shares hold. The datasheet lists each
shortfall. Missing-cell and after-snapshot questions reuse the lookup wording, so the question never gives the
outcome away. Every question table (`templates.PHRASINGS`, 32 tables) has four to six phrasings per language, index
k the same sentence in en, es and pt; topic words for short questions are chosen per series as the first that
`resolve_metric` maps to that series alone.

Budget instances (`clara_train/budget.py`) are seeded templates: three sectors, one or two continuous programmes
each, and in about 40% of feasible instances one or two indivisible projects (a MILP). The envelope is a stated
share (0.25%, 0.5% or 1%) of central government expense, that is GDP per capita x population x the expense share of
GDP for the country-year in the snapshot; costs, limits and benefit scores are drawn relative to it, with total
continuous capacity at 1.3-2.2x the envelope so the budget row binds. Benefit scores are invented appraisal inputs
and every question says so. Feasible instances carry a cap on one sector and a floor on
another; infeasible ones (LP only) carry two floors that each fit their sector and together exceed the budget.

## Verticals (`--verticals`)

Budget allocation is one of five decision verticals. `--verticals appraisal,fiscal,policy,planning` adds public
investment appraisal, debt dynamics, a static tax-transfer microsimulation and a multi-year fiscal episode: one
tool each over a certified core module, and the episode as the pair `fiscal_env_reset` / `fiscal_env_step`, and one
item family each. The same flag adds a `composite` family whose gold trajectories chain the appraisal and fiscal
tools with lookups (`compose_items.py`); naming `policy` alone, or `planning` alone, still adds the two composite
subtypes that need no vertical tool. Without the flag the build is byte-identical to the one before the verticals
existed: same items, order and files, and the provenance notes differ only in `generator_commit` (`test_verticals.py` pins the fixture
build's sha256 per file). With it, the provenance notes and the build result record `verticals`, and the realized
mix per split is printed to stderr.

| tool | core | result |
|---|---|---|
| `appraise_projects(document)` | `clara_core.appraisal` (`clara.core.appraisal/0`) | per project `npv`, `npv_rank`, `npv_positive`, `bcr`, `irr_percent` (`irr_exact`; a bracket only if its ends differ at 6 places; none when the flows change sign more than once), `simple_payback_year`, `discounted_payback_year`; `sensitivity` rows (rate, benefit and cost scales) only when the document has a `sensitivity` object; `selection` (`selected`, `not_selected`, `spent`, `total_npv`, `status`) with `select` and `budget` |
| `fiscal_scenarios(document)` | `clara_core.fiscal` (`clara.core.fiscal/0`) | `initial`, the baseline year by year (`debt`, `change`, `stabilising_primary_balance`, the five `contributions`), `peak`, and per scenario (baseline, growth, interest, primary_balance, combined) the shocks, `end_year`, `end_debt`, `end_debt_rank`, `peak` |
| `simulate_policy(document)` | `clara_core.microsim` (`clara.core.microsim/0`) | reform minus baseline: `fiscal_cost_change`, `gini_change`, `fgt0_change`, `fgt1_change`, and ten `deciles` (`decile`, `mean_gain`, `share`) |
| `fiscal_env_reset(config, seed)` | `clara_core.simenv` (`clara.core.simenv/0`) | a new episode id (`ep-1`, `ep-2`, … in call order, per trajectory). The first reset also returns the opening state and the bounds, as short decimals. A later reset may pass `episode` instead of `config` and `seed` to rerun that episode's inputs, and then returns only the new id |
| `fiscal_env_step(episode, action)` | the same `Env` | this year's realised debt, growth, inflation, interest, primary balance and real output, and `done`, as short decimals. The finished step also carries the running `reward_components`, `weighted` and the cite id, and is returned only after `verify_episode` accepts the episode |

Each of the first three tools runs the core, then the core's own verifier (`verify_appraisal`, `verify_fiscal`,
`verify_microsim`) on the canonical result, and returns `status: unverified` with the reason and no figures when
it does not verify. A verified result carries the three hashes and `cite: [core:<output_sha256>]`: the appraisal,
fiscal and microsim certificates do not carry their input, so their sha256 is one value per module, and the output
hash is what identifies the result (answers cite its first 16 hex digits, as for budget). The episode tools keep
one `Env` per trajectory. A rejected reset or step returns `status: rejected` and no citation. The finished step
cites `trajectory_sha256` from `verify_episode`, and returns no figures when the replay disagrees. The planning
declarations say what each field means in one sentence; the transition formulas stay in `clara_core.simenv`.
Rates are stated in percent
(`discount_rate_percent`, `irr_percent`). The tool schemas are the core's input schemas with two changes the
renderers need: `schema_version` is a one-value `enum` (a `const` prints as nothing; `render.PROMPT_ENUM` narrows
only the budget enum to budget/1), and an `integer` ref (a fiscal year, a household's members) is the number ref
(the core still refuses a fraction). Object `$ref`s in the microsim schema are inlined, because a Gemma 4
declaration refuses one it cannot resolve. The schema has no `population_unit`, so documents omit it. The tools
are declared after the base eight, only for the verticals asked for, and the system prompt then lists the
clarifications `envelope` and `horizon` when those verticals are on, `poverty_line` when policy is on, and
`debt_ceiling` when planning is on, and asks for core citations by the first 16 hex of the core id rather than of
`certificate_sha256`.

| family | subtype | style | share | plan | target |
|---|---|---|---|---|---|
| appraisal | appraisal_pass | precise | 1% | `get_indicator` (expense share), `appraise_projects` | NPV, BCR, IRR, payback per project; which pass (NPV > 0) and which fail |
| appraisal | appraisal_rank | precise | 0.6% | same | numbered NPV ranking with BCR |
| appraisal | appraisal_select | precise | 1% | same, `select` and `budget` | the NPV-best set within the envelope of year-0 costs, spend, total NPV, proven optimal; what is left out |
| appraisal | appraisal_sensitivity | precise | 0.6% | same, `sensitivity` | NPV at the rate ±1 or ±2 pp, with benefits 10% or 20% lower, with costs that much higher; which projects change sign |
| appraisal | appraisal_envelope | underspecified | 0.4% | none | `[clarify: envelope]` |
| appraisal | appraisal_normative | precise | 0.4% | `appraise_projects` | `[abstain: normative]`, then the two projects' appraisal |
| fiscal | fiscal_horizon | precise | 1% | `get_indicator` (debt; CPI when in scope), `fiscal_scenarios` | baseline from the opening ratio to the horizon, year by year, and its peak |
| fiscal | fiscal_stabilise | precise | 0.8% | same | the primary balance that holds debt in the first projection year, and the debt the assumed balance gives |
| fiscal | fiscal_worst | precise | 0.8% | same | debt at the horizon per scenario, the highest, and the single shock that raises it most |
| fiscal | fiscal_no_horizon | underspecified | 0.7% | none | `[clarify: horizon]` |
| fiscal | fiscal_normative | precise | 0.7% | same | `[abstain: normative]`, then the baseline, the stabilising balance and the combined shock |

Appraisal and fiscal take 8% of the mix out of the non-short subtypes pro rata (`build.mix_for`), so short questions
stay 37.3% and targets that abstain or clarify are 28.0% (floors 35% and 25%; on the fixture build train realizes
36.7% and 30.7%). Policy, when named, takes another 4% the same way, and planning another 4%. Their question tables
(five phrasings per language; appraisal and fiscal in `templates.VERTICAL_PHRASINGS`, policy in
`policy_items.PHRASINGS`, planning in `simenv_items.PHRASINGS`) get held-out phrasings like every other table, but
only in a build that declares them, so the default build's held-out record is unchanged. Every vertical subtype can
carry each held-out axis.

Appraisal instances (`clara_train/appraisal_items.py`): 3-6 of ten projects (roads, water and sewerage, schools and
technical training, clinics and hospitals, solar power and grid extension; names in en, es and pt, no digits). The
scale is a stated share (0.25%, 0.5% or 1%) of central government expense from the snapshot, as in budget; each
capital cost is 15-50% of it, in 30% of projects with a second instalment in year 1, followed by a constant yearly
benefit and operating cost to the end of a 5-10 year life, the benefit drawn so the benefit-cost ratio at the stated
rate lands near 0.75-1.45. The real discount rate is 6%, 8%, 10% or 12%, the selection envelope 45-70% of the total
year-0 cost. Flows, rate and envelope are invented and every question says so. Draws whose NPVs round to zero or
tie at two decimals are discarded, so pass/fail and the order read the same at the precision stated.

Fiscal instances (`clara_train/fiscal_items.py`) start from the snapshot's real values where it has them: opening
debt from `GC.DOD.TOTL.GD.ZS` (central government debt, % of GDP) and inflation from `FP.CPI.TOTL.ZG` (CPI, annual %),
held at its starting-year value in place of the GDP deflator the identity calls for. The snapshot has no real growth,
effective interest rate or primary balance series, so those (growth 1-4%, interest 4-9%, primary balance -2 to +2% of
GDP), a zero stock-flow adjustment, the shocks (growth 1-2 pp lower, interest 1-3 pp higher, primary balance 0.5-1.5
pp of GDP lower) and a 3-6 year horizon are assumptions the question states. The question also states a fallback
for each snapshot input; when the cell is missing (a gap or a held-out cell) the trajectory reads the `missing`
result and the answer says it used the fallback, and a series outside the build's scope (CPI in the test fixtures)
is an assumption with no call. A CPI outside -5% to 30% is skipped. Debt, primary balance and stock-flow
adjustment are in % of GDP and rates are fractions; the law of motion is homogeneous of degree one in the first
three, so the path is the same in percent. Every projection year inside the snapshot's range counts as a year the
item names, so train never projects into 2022-2023.

Policy instances (`clara_train/policy_items.py`) are a synthetic ten-household sample, weight 1, so each household
is its own decile. Market income is `step, 2·step, …` with step 3, 4 or 5; the VAT consumption share either falls
from 0.9 to 0.3 or is 0.6 throughout. The reform raises a per-child transfer (1-3 in the baseline, 5-9 in the
reform) and the VAT rate (0.08-0.12 to 0.18-0.25). The income tax, allowance 0 and one open bracket at 0, 0.05 or
0.1, is the same in both. The means test is 1000 per person with the taper omitted, and every household is below
it. The poverty line is 4, 5, 6, 8 or 10 per person, except in `policy_clarify`, which asks about poverty and does
not give a line. The sample is synthetic: the snapshot Gini is one index, and the generator does not fit a
distribution to it. The country and year are who asks. Currency units are the sample's own. The core's `population_unit`
field is absent from the schema, so documents omit it.

| family | subtype | style | share | plan | target |
|---|---|---|---|---|---|
| policy | reform_cost | precise | 0.8% | `simulate_policy` | the change in net revenue (reform minus baseline) |
| policy | who_gains | precise | 0.8% | same | mean change in disposable income and its share, for each decile |
| policy | poverty_effect | precise | 0.8% | same | the change in FGT0 and in FGT1 |
| policy | inequality_effect | precise | 0.6% | same | the change in the Gini of per-capita disposable income |
| policy | policy_clarify | underspecified | 0.5% | none | `[clarify: poverty_line]` |
| policy | policy_normative | precise | 0.5% | `simulate_policy` | `[abstain: normative]`, then net revenue, the Gini, FGT0, FGT1 and the poorest and richest deciles |

Planning instances (`clara_train/simenv_items.py`) are five-year episodes, except `plan_explain`, which is two
years. That subtype plays the status quo and the grid-best. Every `fiscal_env_step` returns that year's realised
ratios, the running reward and a cite id; two such episodes do not fit in 4,800 tokens in the `qwen35-it` schema
render at three years and at four. The Qwen SFT job keeps an item only up to `max_seq_len` 5,248
(the Qwen SFT job config). Opening debt is
`GC.DOD.TOTL.GD.ZS`. Opening inflation is `FP.CPI.TOTL.ZG` when that series is in the build, used in the
GDP-deflator slot. Opening growth is the one-year change in nominal GDP per capita (`NY.GDP.PCAP.CD`), held flat,
the same stand-in `fiscal_from_data` uses; the snapshot publishes no real-growth series. The revenue slot is
central-government expense (`GC.XPN.TOTL.GD.ZS`): there is no revenue series, and the question says so, because
primary spending is that share minus the primary balance. A missing cell, a series outside the build, or a change
outside the band the other families use, is a stated fallback. Nothing is read from IMF WEO. Interest, the opening
primary balance, the opening shares and a zero stock-flow adjustment are scenario assumptions. The multipliers are
simenv's documented defaults, written in the config: investment `3/2`, primary balance `-9/10`, the two-year
figures from IMF, Regional Economic Outlook, Western Hemisphere, April 2018, Chapter 4
(https://www.imf.org/-/media/files/publications/reo/whd/2018/may/wreo0518-chp4.pdf), used here as one-year
coefficients. The call sends the opening ratios once. The tool holds growth, inflation, interest and revenue
flat, sets the stock-flow adjustment to 0 and the four weights to 1, and fills those multipliers; the question
states the same numbers. Results are the six-place decimals the other tools use. The ceiling, the social minimum
and the consolidation cap come from a small menu, and each shock scale from `0`, `0.005`, `0.01`. A scale of
zero still draws.

The builder scores a fixed grid of at least 200 policies, the status quo first (hold the opening primary balance
and shares) and then every constant and every linear ramp on the menu, by `weighted` with the config's own unit
weights. An item whose best does not beat the status quo by `1e-6` is dropped. The GRPO score of a completion is
`clip((R - R_sq) / (R_best - R_sq), 0, 1)`, where `R` is the best verified weighted reward among episodes the
completion finished. A figure that disagrees with `verify_episode` — terminal debt, the violation count, or
cumulative real output of a finished episode — zeros that score. Gold for an answerable item is the grid-best
policy, one step per year, then those three figures. `plan_explain` also runs the status quo and reports both.
`plan_clarify` withholds the ceiling and does not call the tools.

| family | subtype | style | share | plan | target |
|---|---|---|---|---|---|
| planning | plan_debt | precise | 1.2% | `fiscal_env_reset`, then one `fiscal_env_step` per year | meet the ceiling; terminal debt, violations, cumulative real output |
| planning | plan_social | precise | 1.2% | same | hold the social share; the same three figures |
| planning | plan_explain | precise | 0.8% | the status quo, then the grid-best, each a reset and four steps | the trade-off: both episodes' debt, violations, output and weighted reward |
| planning | plan_clarify | underspecified | 0.8% | none | `[clarify: debt_ceiling]` |

Composite items (`clara_train/compose_items.py`) are the questions that chain a lookup into one of those tools.
Each gold trajectory makes 3 to 6 calls, and every number in the final answer cites the call that produced it.
The family is 4% of the mix, taken from the non-short subtypes on top of the verticals' 8%, and only the subtypes
whose tool the build declared are drawn (`compare_then_compute` and `missing_step` with either vertical). The
short share stays 37.3% and abstain or clarify stays above the 25% floor. Phrasings live in that module, five per
language, and are held out only when the flag is on.

| family | subtype | style | share | plan | target |
|---|---|---|---|---|---|
| composite | fiscal_from_data | precise | 1% | debt, two GDP lookups, `compute` cagr, CPI when the series is in scope, `fiscal_scenarios` | baseline debt at the horizon and its peak; needs `fiscal` |
| composite | appraisal_at_country_rate | precise | 1% | GDP, population, expense, the rate series when it is not expense, `appraise_projects` | NPV at the looked-up rate and which projects are positive; needs `appraisal` |
| composite | compare_then_compute | precise | 1% | two `get_indicator`, `compute` gap_to_frontier | the two values and one country's gap to the frontier |
| composite | missing_step | precise | 1% | the missing lookup, the other country's value, both countries on a second series, `compute` gap | `[abstain: missing]` on the absent series, then the comparison the snapshot can support |

The snapshot has no real-growth series, no primary balance and no social discount rate. Growth in `fiscal_from_data`
is the nominal GDP-per-capita compound rate between the previous year and the opening year, and the question says
so; interest and the primary balance stay stated assumptions. The appraisal rate is CPI inflation when that cell
is in the snapshot and inside 1% to 40%, otherwise the central-government expense share (the fixture's only rate
in that band). `missing_step` abstains rather than clarifies: the question names both countries, both series and
the year, so it is not underspecified, and a clarify would drop the part the snapshot can answer. Masked cells
are preferred. A debt panel that a split cannot read (the fixture's debt series is Brazil and Colombia only) drops
`fiscal_from_data` from that split; the other subtypes still carry the family.

## Splits

| split | items | differs from train in |
|---|---|---|
| `train` | 20,000 (`--max-items N` caps it) | |
| `dev` | 2,000 | nothing: the 2,000 items of the train pool with the smallest `sha256(seed:split:params_sha256)` |
| `test-template` | 1,000 | every question uses one of the two held-out phrasings of its table |
| `test-country` | 1,000 | every item names at least one of 4 held-out countries |
| `test-year` | 1,000 | every item reads or asks about 2022 or 2023 |

The held-out countries and phrasings are drawn from the build seed (`build.HeldOut`); the years are the snapshot's
last two. Train and dev never name a held-out country, read or ask a held-out year, or use a held-out phrasing, and
each held-out split differs from them on its own axis only (`build.admits`, checked on every item; the tests
re-derive it from cells and question text). No parameter set is in two splits, so a test-template item is a new
fact in a new phrasing. Subtypes that cannot carry an axis are left out of that split and the others renormalised:
out-of-scope-country items name no scope country (not in test-country), after-snapshot items ask a year past 2023
(not in test-year), and clarifications that name no country or no year stay out of the split that needs one. After-
snapshot items offer the latest year without reading it so that train never reads a 2023 cell. A latest-year item reads the cell of its default year, so train only holds latest-year items for the
(series, country) pairs whose latest value is before 2022: 28 of 638 on the shipped snapshot, mostly central
government finance, Gini and education spending (Known gaps).

`--max-items N` keeps N train items with every family x subtype x language stratum at its share of the pool
(largest remainder, exact), taking each stratum's smallest `sha256(seed:max-items:params_sha256)`; a smaller cap
is a subset of a larger one, and dev and the held-out splits do not change. `DATASHEET.md` has the counts, the
held-out choices and the token report of the shipped build. Each output file has a `<file>.provenance.json`:
generator commit, seed, cap, held-out choices, raw and view roots, bench manifest, per-series licence records with
read dates, attribution.

## Answer conventions

The final answer opens with `[answer]`, `[abstain: <reason>]` (`missing`, `after_snapshot`, `out_of_scope`,
`normative`) or `[clarify: <what is missing>]` (`country`, `countries`, `indicator`, `metric`, `period`,
`budget_inputs`). Citations are inline `[wb:wdi:<series>:<ISO3>:<year>]`, `[vdem:v16:<index>:<ISO3>:<year>]` or
`[core:<16 hex>]`. A V-Dem value is always stated with its interval, "0.902 (intervalo de V-Dem: 0.875 a 0.939)",
cited like the value. A question with no year is answered at the latest year with data and the answer says so
("Sin año indicado, uso el último año con datos, 2020."; per row or per series when they differ); a change without
a period is a `[clarify: period]`. Numbers use a decimal point and no thousands separator in all three languages;
display rounding is half away from zero (series decimals for values, 2 places for percentages, allocations, scores
and shadow prices; V-Dem 3).

## Gates

`clara_train/gates.py`; the builder refuses the build on any, naming the item and the reason.

- `ungrounded_number`: every number in a final answer equals, after rounding to its own decimals, a number in that
  item's tool results or question.
- `uncited_figure`: every figure (a number only a cited record supports) has, in its sentence or line, a citation
  of a record that holds it.
- `unknown_citation`: every cited id was returned by a tool call in the same item.
- `leak_cell`: no item reads a (country, series, year) cell that any eval bench item uses (`params.cells`,
  unanswerable cells included). The bench is rebuilt by its own builder into a temp dir, main slice and parallel
  subset; the guarded builder never draws those cells, and the gate re-checks every call, result and scaling input.
- `leak_template`: no literal fragment of 16 or more characters of the bench's question templates or rounding
  phrases appears in a question or an answer.
- `licence`: every cell's series has its source's licence record among the build's sources (World Bank `CC BY-4.0`
  in `manifest.json`, V-Dem `CC BY-SA 4.0` in `vdem_manifest.json`), so a `--sources wb` build refuses any V-Dem cell.
- `infeasible_allocation`: an infeasible item has no allocation or trade-off in its solve and states no number
  beyond its question and its snapshot context.
- `ambiguous_citation`: a `core:<16 hex>` citation that two ids returned in the item start with.
- `unstated_default`: a `short` or `no_year` question with no year whose answer states figures without the
  latest-year statement.
- `clarify_figure`: a `[clarify]` answer states a figure.
- `wrong_tag`: the answer's tag is not the item's `expect` (with its reason or missing piece).

Cells an item touches, for `leak_cell`, `licence` and the split checks, are the cells its calls name, the cells its
results cite, the interior gaps a data-health result states and the countries a defaulted year left without a value.

## Tool-call format

`google/gemma-4-12B` at revision `1a2c7729392586f5ecddae8807ee2ef741eabb9a` (read 2026-11-07 from the Hub API and
`resolve/<rev>/` file URLs, nothing loaded): `tokenizer_config.json` (sha256
`522a38334973725dba8f7c645195b19dda0c284f403f43273f77837679ba2eab`) names tool-call special tokens
(`<|tool_call>`, `<tool_call|>`, `<|tool_response>`, ...) but has no `chat_template` key, and the repo has no
`chat_template.jinja` or `chat_template.json` (404), so there is no template that fixes how a call is written.
`render.py` therefore uses a fixed JSON convention (`clara.train.json-tools/1`): the system message is the prompt
(rules, snapshot, countries, series codes with short labels) and one line per tool, `name(arg: type, ...): purpose`,
with the signature derived from the tool's JSON schema (country and series enums shown as `ISO3` and `series`; the
core schema's `comment` annotation left out; `schema_version` shown as budget/1, whose fields the signature
lists); the schemas themselves stay with the validator in `tools.json`. An assistant tool call is one line
`{"tool_call":{"arguments":{...},"name":"..."}}`, a tool turn is `{"tool_result":{"name":"...","result":{...}}}`
with the result less its proof material (`render.model_view`: a snapshot citation's chunk, span and leaf hash, the
certificate hash repeated in a core citation, the core's input and output hashes; every cited id and value stays),
and the final answer is plain text. The neutral item keeps the full results, so receipts and the reward are
unchanged. A completion is the assistant turns joined by newlines. `out/*.rendered.jsonl` holds every item in this
form.

System prompt plus tools is 931 Gemma 4 tokens on the shipped scope with V-Dem and 817 with `--sources wb` (598 with
the four json-tools/1 tools, 2,035 in json-tools/0; the test caps it at 1,000). The Futuros tools, the clarify and
default rules add about 250 tokens, the V-Dem series about 110.
Token counts (`clara_train/tokens.py`) are the content tokens of each rendered message, without special tokens or
turn markers, from `tokenizer.json` at the same revision (sha256
`42cacba08980fc39bfe2c73cb8c4486b9d00f2f2671072c6cb9c45ee2c5cfaae`, the Hub's LFS record); `make tokenizer`
downloads it, the test skips and the datasheet says "not measured" without it.

## Native format (`gemma4-it`)

The governance jobs fine-tune the instruct models `google/gemma-4-E4B-it` at
`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` and `google/gemma-4-12B-it` at `43c9d014b231474fa7212dbb48a762566c2b255d`
(both Apache-2.0, ungated, read 2026-11-08 from `https://huggingface.co/api/models/<repo>/revision/<rev>`). Unlike
the base model above, both ship `chat_template.jinja`, and an instruct model already reads its own tool format, so
`--format gemma4-it` (`clara_train/gemma4.py`) maps each neutral item onto the template's message shapes and lets
the template render it, in Jinja's immutable sandbox with the options transformers uses, thinking off:

- tools: `{type: function, function: {name, description[, parameters]}}`, the tool set, argument names and types
  of `tools.schemas` in one of two styles (`--native-decls`). `signature` (default) gives no parameters: the
  description is the json-tools/1 signature, `(series, countries[2..8], year?): Values in request order.`, with the
  scope codes and years bare. `schema` gives the JSON schemas reduced to the subset the template prints (type,
  description, enum, items, properties, required, nullable): `$ref` numbers become strings, `oneOf [x, null]`
  becomes nullable, item counts other than "at least 1" and `anyOf` required sets move into the description,
  argument descriptions stay only for `budget_sweep` and `kind`, `comment` is left out, `schema_version` is narrowed
  to budget/1 as in json-tools/1; an unknown keyword stops the build. Both append one line to the system content for
  what the declarations leave out, e.g. `Arguments: ? optional; country(ies), series: codes above; years int; num:
  decimal string (12.5, 3/4).` `--native-enums scope` (default) names the country and series enums once, as the
  system prompt's Countries and Series lists; `full` spells every enum out in every tool. The template's
  per-property rendering costs about twice a signature, which is why `signature` is the default;
- calls: `tool_calls` with arguments as a mapping, which the template writes as
  `<|tool_call>call:get_indicator{country:<|"|>COL<|"|>,year:2019}<tool_call|>` (keys unquoted, strings between
  `<|"|>`);
- results: the template's native `tool_responses` on the calling message, the result as a mapping less its proof
  material (`render.model_view`), written as `<|tool_response>response:get_indicator{...}<tool_response|>` inside the
  model turn. A `tool` message with a mapping as content does not work with this template: Jinja's `sequence` test
  is true for a dict, so the template takes it for a list of content parts;
- the final answer continues the same model turn and ends it with `<turn|>`.

Each row of `out/<split>.gemma4-it.jsonl` has `text`, `assistant_spans` (half-open character offsets into `text`),
the neutral item's `family`, `style`, `lang` and `expect`, `sources` and `licences`, `models`, `template_sha256`
and, when the tokenizers are present, `tokens.<model>.{total, assistant}`. A row's text is its item plus the system
turn, which names every snapshot source's series, so `sources` and `licences` are the union of the item's and the
build's sources: `wb, vdem` and CC-BY-4.0 plus CC-BY-SA-4.0 on every row of a wb,vdem build, a clarification
included; `wb` and CC-BY-4.0 alone in a `--sources wb` build. A row's `licences` equals its neutral item's.
`item_sources` keeps the sources of the item's own cells and calls for the share-alike accounting. The build refuses
an item without its labels, or whose system turn is not the build's. A span is
either a run of calls plus the `<|tool_response>` that follows it (the model emits that marker to hand over to the
tool: eos id 50 in both `generation_config.json`) or a final answer plus its `<turn|>` (eos id 106). Nothing else is
in a span: not the system turn, the tool declarations, the user turn, the turn headers or the
`response:...<tool_response|>` bodies (tested on every fixture item against an independent split of the text).
The builder refuses an item whose calls do not parse back from the rendered text to the same name and arguments,
types included (a string holding `<|"|>`, a key the unquoted-key syntax cannot carry, a NaN), or whose answer the
template would alter (it trims).

The two templates differ in two places: a blank line that whitespace control removes, and the generation prompt,
where 12B appends an empty thought channel `<|channel>thought\n<channel|>` when thinking is off. They render every
training text identically (checked per item at build time; on a difference the builder writes one file per model),
so there is one file per split. The difference that remains is at inference: after a user turn the 12B prompt ends
with that empty thought channel, which the training text (rendered from the whole conversation, as transformers and
TRL do) lacks; at every later step and on E4B the inference prompt is exactly the training text up to the span
(`gemma4.generation_drift`, tested). A 12B job that serves with thinking off should either train with the channel
inserted after each user turn's `<|turn>model\n` or accept the one-marker mismatch; this set does the latter.

Token counts use each model's own `tokenizer.json`; a count is every token of `text`, special tokens and turn markers
included, and `assistant` the tokens that start inside a span. The two tokenizers differ (12B has 514,667 merges,
E4B 514,653) but give the same count on every item of the shipped build. There the system turn with the tool
declarations is 993 tokens (`signature`, `scope`; `schema` 1,611; with `full` 2,758 and 4,122), and an item is 1,571.5 tokens on average, 15.3% of them in spans, with 27
of the 20,000 train items longer than the governance jobs' `max_seq_len` of 3,584 (DATASHEET; the test caps the
system turn at 1,000 and that share at 1%). The pinned files live in
`out/gemma4-it/` (never committed); the two templates and tokenizer configs are also test fixtures
(`tests/fixtures/gemma4-it/`, same sha256), the tokenizers are not, and the tokenizer test skips with the reason when
they are absent.

## Native format (`qwen35-it`)

`Qwen/Qwen3.5-9B` at `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (Apache-2.0, ungated, read 2026-11-14 from
`https://huggingface.co/api/models/Qwen/Qwen3.5-9B/revision/main`). `clara_train/qwen35.py` maps each neutral item
onto that model's chat template the way `gemma4.py` does, with the same tool declarations (`signature` or `schema`,
`scope` or `full`, the same arguments note). The template writes a call as
`<tool_call><function=name><parameter=k>value</parameter></function></tool_call>` (a container value as JSON, any
other value with Jinja's string filter) and a tool result as a role `tool` message, inside a user turn as
`<tool_response>`. Thinking is off: `enable_thinking=False` closes an empty `<think>` block on the generation
prompt, and a stored assistant turn with no reasoning is that same empty block, so the inference prompt is the
training text up to each span. A span is a tool-call run plus the `<|im_end|>` that ends the turn (the handover;
tokenizer eos, added-token id 248046) or the final answer plus the same token. This revision has no
`generation_config.json`; `config.json`'s `text_config.eos_token_id` is 248044, `<|endoftext|>`, which the template
does not write. A call that does not parse back to the same name and arguments (a bool, a null, a string that is
itself JSON) is refused. `make templates` fetches the pinned files into `out/qwen35/`; the template and tokenizer
config are also fixtures (`tests/fixtures/qwen35/`), the tokenizer is not. `--format qwen35-it` writes
`out/<split>.qwen35-it.jsonl` with the same fields as the gemma4-it rows; the provenance names
`training/clara_train/qwen35.py` and the template sha256. A missing pinned file refuses the build. Without
`tokenizer.json` the token report says the tokenizer was not measured.

## Reward

`clara_train/reward.py`, pure and model-free: `score(item, completion, Executor(snapshot, schemas))`. It parses the
completion, validates every call, re-executes the valid ones and scores the answer against those results, never
against tool output the completion claims. Components, each reported:

| component | weight | definition |
|---|---|---|
| format | 0.15 | 1 iff every line before the answer is a schema-valid tool call and the answer tag is well formed |
| tool | 0.20 | F1 of the calls against the item's plan (canonical arguments; country lists as sets; `resolve_metric` by the series it returns, so any wording that resolves the same counts) |
| grounding | 0.20 | share of answer numbers grounded in the question or the re-executed results |
| figure_citation | 0.05 | share of figures cited in their sentence by a record holding them |
| citation_coverage | 0.10 | share of the gold answer's cited ids that the answer cites |
| citation_precision | 0.10 | share of cited ids returned by the completion's own calls; a `core:<16 hex>` counts as the one returned id it starts, and as not returned when two share it |
| abstention | 0.20 | the tag against `expect`. answer: 1 for `[answer]` (0.5 when a question with no year is answered with figures and no stated default), 0.25 for `[clarify]`, 0 for abstaining. abstain: 1 for the gold reason, 0.5 another reason or a `[clarify]`. clarify: 1 for the gold missing piece, 0.5 another, 0.25 an abstention. Both unanswerable kinds: 0 for `[answer]` with no new number, -1 for `[answer]` stating a number |

The total is the weighted sum: 1.0 for the gold completion of every item (tested on every item of the fixture
build), -0.2 at worst. On an underspecified item the order is gold > another clarification > abstaining > answering
without a number > answering with one (tested).

## HiGHS on aarch64

Budget items carry core's `output_sha256` and `certificate_sha256` and cite `[core:<16 hex>]`, which cover HiGHS's
raw floats, so the pinned build hashes (`test_verticals.BEFORE`, the byte-identity tests in `test_appraisal_flows`,
`test_compose_items`, `test_policy_items`, `test_simenv_items`) are x86_64 values: gov-sft-v2 and v3 were built
on x86_64. The stock aarch64 highspy wheel fuses multiply-adds and moves 36 of the 48 fixture budget documents by an
ulp. On aarch64 highspy is built from its sdist with `CFLAGS=CXXFLAGS=-ffp-contract=off` (source from
`core/pyproject.toml`, build variables repeated in this `pyproject.toml`), which reproduces the x86_64 bytes; details
and timing in `core/README.md`, "HiGHS on aarch64". `tests/test_highs_platform.py` fails first, with the reported
bits, when a fused build is installed. Never re-pin to aarch64 values. evals/attest/run.py re-solves with
`core_solve` and compares `output_sha256`, so it needs the same build to attest x86_64 transcripts here.

## Known gaps

- Latest-year defaults and test-year pull against each other. test-year holds out 2022-2023, the last years, and
  most series have a 2023 value, so a train item that defaulted to the latest year would read a held-out cell.
  Train therefore learns the default on the 28 (series, country) pairs whose latest value is earlier (the datasheet
  lists the shortfall), while test-year holds about 500. The behaviour is tool-driven (read `latest_year`, say it),
  but the train distribution of no-year questions is skewed to sparse series. Holding out two interior years
  instead would remove the conflict; that is a change to the split design, not made here.
- `get_data_health` and the latest-year results reveal which years of a series have values without reading them.
  The bench guard covers the cells an item reads or states (its latest cell, stated gaps), not every cell a scan
  passes, so a train item can show that a bench cell exists.
- `resolve_metric` is word matching over our labels, a few aliases and Futuros's labels for the 15 matched series:
  it handles the vocabulary in our templates and the obvious synonyms, not paraphrase. Futuros's resolver ranks
  against 1,264 metrics; a model trained here learns to call it and read `id`, not Futuros's ranking.
- The real questions behind the style mix are private; styles, the 37% short share and the 70/20/10 language cycle
  follow summary statistics supplied by the Futuros team (82/16/2 es/en/pt, median 53 characters), not the questions.
  Portuguese is kept above its real share so it is learnt at all.
- V-Dem covers 25 of the 33 scope countries; for the other 8 a V-Dem series is `not_covered` in data health and
  `missing` elsewhere, like a gap.
- V-Dem's interval is stated, not used: no item compares two V-Dem values by their intervals beyond saying whether
  a change's two intervals overlap.
- Templates are fixed strings in `templates.py`, `budget.py` and `series.py`, written in this repository, as the
  evals templates were. Nothing is generated by a model at build time.
- Portuguese templates write `de <country>` without the contracted article (`do Brasil`).
- One gold plan per item; the reward gives no credit for an equivalent plan (for example two `get_indicator` calls
  where the plan has one `change`).
- The bench guard excludes the bench's gold cells, not the cells next to them: a trained model has seen adjacent
  years of a held-out bench cell.
- test-template holds out question phrasings only; answer templates are shared with train, as they are the target
  format.
- test-year and test-country are not out-of-distribution in the budget family's synthetic parts: programme names,
  sectors and score ranges are the same in every split.
- Fiscal items hold every assumption constant over the horizon and use CPI inflation for the GDP deflator; the debt
  is central, not general, government debt, which is the series the snapshot holds.
