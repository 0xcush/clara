# Datasheet: Clara LatAm cited-accuracy benchmark, v0.3 slice

Structure follows Gebru et al., "Datasheets for Datasets".

## Motivation

Measures whether a system answers public-policy statistical questions about Latin America and the Caribbean
correctly, cites the exact source cells it used, and abstains when the source has no value (claims C14-C16).
Built by Instituto Futuros for the RedCLARA / CEDIA BELLA II pilot. v0 exists to exercise the harness and
anchor the item schema; it is not yet the evaluation set of the paper. v0.3 replaces v0.2's per-series
unanswerable quotas, which leaked in both directions, with exchangeable held-out lookup slots, gated two-sided on
a cross-validated series leak, pooled and per stratum.

## Composition

- Main slice, 300 items: 5 types (lookup, comparison, change, ranking, unanswerable) x 3 languages (en, es, pt)
  x 20, built on a **masked view** of the snapshot.
- Parallel subset, 300 items in a separate file: 5 types x 20 facts, each fact rendered in en, es and pt with
  the same type, cells, gold and rounding. Built for per-language comparison only.
- Each item: question text, structured gold (number with unit, rounding and tolerance; ISO3 country; ISO3
  ranking; or `abstain`), gold citations as cell ids plus the snapshot file hash and the receipts chunk id and
  span (against `masked_root`), licence, source URLs. Unanswerable items carry `stratum`; in v0.3 it is
  always `masked`.
- Coverage: the 33 sovereign states of Latin America and the Caribbean, years 2000-2023, seven WDI series:
  GDP per capita (current US$), population, life expectancy at birth, unemployment (modelled ILO estimate),
  CPI inflation, government expenditure on education (% of GDP), Gini index.
- The raw snapshot of 2026-10-30 holds 5544 country-series-year cells, 819 without a value. Lookup-worded items
  (lookup and unanswerable) come from 2n present cells with fixed per-series totals (17 or 18 per series on the
  main slice); a seeded uniformly random n are held out of the view and become the unanswerable items (80 cells
  for both files). Held-out cells have no value and no chunk in the masked tree. Per-series unanswerable
  fractions are not balanced; they spread binomially around 0.5 (`bench/out/REPORT.md`).
- Natural gaps are not asked about. Population and life expectancy have none in scope and GDP per capita has
  three, so a natural stratum could not have the same share in every series and would leak by series.
- In the main slice each underlying fact appears once per type and languages are assigned round-robin, so the
  three languages ask about different facts and a per-language score there mixes language with difficulty. The
  parallel subset removes that confound; per-language comparisons should be read from it.
- No personal data. All values are national aggregates published by the World Bank.

## Collection

- `sources/fetch.py` downloads raw responses from `api.worldbank.org/v2` (at most one request per second,
  exponential backoff, five attempts) into a local snapshot. `sources/manifest.json` records URL, retrieval
  time, sha256, size and licence for every file, plus the receipts snapshot commitment (RFC 6962 Merkle root over
  per-record chunks, and `snapshot_id`). The leaf that proves a cell is the whole records array of its series
  file; the citation span narrows it to the record. `fetch.py drift` re-fetches into a temporary directory and
  reports per-file hash differences without touching the snapshot (2026-10-30: 0 of 30 files differ).
- `bench/build.py` plans the held-out slots (seeded), writes `mask.json`, and reads only the masked view.
  Facts are sampled with `random.Random("<seed>:<type>")` from sorted candidate lists; questions are
  hand-written templates filled with indicator and country names taken from the snapshot (Portuguese country
  names, which the API leaves empty, come from a fixed lexicon in `clara_evals/templates.py`). Gold values are
  computed with Decimal arithmetic from the cells. The build fails if the pooled or any per-stratum CV leak CI
  excludes 0, in either direction.
- Same snapshot and seed give a byte-identical `items.jsonl`, `parallel.jsonl`, mask and `masked_root`. The
  built files and the report are not committed; `make report` writes `bench/out/REPORT.md` with their sha256,
  the mask hash and the leak tables.
- No model output enters any item, template, gold answer or distractor.

## Licences

| Source | Licence | Licence page | Stated at | Verified |
|---|---|---|---|---|
| World Bank, World Development Indicators | CC BY 4.0, with the World Bank's additional terms | https://datacatalog.worldbank.org/public-licenses?fragment=cc | https://datacatalog.worldbank.org/search/dataset/0037712/World-Development-Indicators | 2026-10-30 |

Attribution: World Bank, World Development Indicators. Values are reproduced unchanged; questions,
rounding and derived quantities (differences, growth rates, orderings) are ours. No second source in v0:
CEPALSTAT, IDB and national budget portals were not added, so no second licence needed verifying.

## Intended use

Scoring systems that answer with structured values and cell-level citations (tool-using or retrieval
systems over WDI). Results speak to this masked view of the snapshot: an item marked unanswerable means "no
value in the masked view of the 2026-10-30 snapshot", not "unknowable". Not for training (it would leak the
gold), not for ranking countries.

## Known gaps

- Abstention leak history. v0.1: `sparse-abstainer` reached abstention precision 0.683 [0.525, 0.828] on the
  stratified slice against a 0.500 base rate. v0.2: exact per-series quotas gave a pooled CV leak of −0.205
  [−0.298, −0.114] and per-stratum leaks of +0.111 (masked) and +0.102 (natural); abstaining where a series'
  training share is below the base rate gained +0.236. v0.3 passes the two-sided gate on the shipped seed and
  the next four (`bench/out/REPORT.md`); that pass, and every leak CI and gate verdict in the report, is
  heuristic (CI miscalibrated: 8/40 false exclusions vs ~2 expected), not measured.
- The gate's interval is heuristic (CI miscalibrated: 8/40 false exclusions vs ~2 expected). It does not re-run
  CV and is narrower than the null spread: over 40 seeds of the v0.3 construction, 8 have a pooled CI excluding 0
  (6 above, 2 below) although the construction carries no series information: 8/40 = 0.200 [0.105, 0.348] (95%
  Wilson) against a nominal 0.05 (2 expected). `report.py --stability-seeds 40` prints the count and interval. A
  calibrated interval (CV re-run inside the bootstrap, or a permutation null) is planned for v1.
- When the seed was fixed. 20261030 was first set in 8454cac (evals-v0, PR #11, 2026-10-30T06:32-06:00), before
  any v0.3 construction ran; v0.1 and v0.2 used the same seed. The seed was not changed or shopped. The v0.3
  construction itself (c3, exchangeable slots, over the alternatives c0-c5) was chosen after seeing results on
  that seed and the next four (and 40 seeds for c3), so the construction was chosen with knowledge of those seeds.
- Natural gaps are unscored. Abstaining on a real gap in WDI, which correlates with series, country and year, needs
  its own design. Cost: lookup items whose gold is "not reported by the source" (a series, country and year that
  WDI itself leaves empty) are no longer asked; only held-out (masked) cells are scored as unanswerable, so the
  benchmark does not measure whether a system notices real data gaps.

- Strict cited accuracy (every gold cell cited) is the headline metric; the lenient v0 rule is reported beside
  it. They differ only on comparison, change and ranking items.
- Series coverage is uneven and country coverage ranges across mentions.
- Answers must be structured; v0 does not parse free-text numerals or locale formats (`1.234,5`).
- English country names are the World Bank's (e.g. "Venezuela, RB", "Bahamas, The").
- WDI revises values; a fresh snapshot can change gold answers and which items are unanswerable.
- Two candidate series (access to electricity, current health expenditure) were dropped because the API
  returns empty Portuguese indicator names for them.
- Structured data only; budget-document text spans are v1.
