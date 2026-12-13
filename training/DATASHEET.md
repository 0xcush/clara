# Datasheet: Clara governance SFT, json-tools/1 with the Futuros tools

## Motivation

Supervised tool-use trajectories that teach a small open model to answer questions on public and investment
decisions in Latin America by calling typed tools, citing every figure, abstaining when the data cannot answer and
asking when the question lacks what an answer needs. The tools include the interface Futuros's chat uses
(`resolve_metric`, `compute`, `compare_countries`, `get_data_health`), so the model can serve behind Futuros's
sovereign-inference seam, and the questions include the short, vague, mostly Spanish kind real users type. It is the
training side of paper claims C11-C13 (tool-call validity, numeral grounding, repeatability); the eval bench
(`evals/`) is the measuring side and shares no gold cell with it.

## Composition

Items are trajectories in es, en and pt (7:2:1 within every subtype) over 33 Latin American and Caribbean
countries, 2000-2023: lookups, comparisons and rankings, changes and growth rates, gaps to the best of a group,
data coverage, theme summaries, budget allocations (feasible and infeasible), decision memos, abstentions (missing
or held-out cells, years after the snapshot, series or countries outside the scope, untracked topics, normative
asks) and clarifications (no country, no period, no peer group, an ambiguous metric, no budget inputs). Question
styles: precise, short (about 37%: a topic word, "resumen fiscal de X", a country alone), single country without a
year (answered at the latest year with data, stated), and underspecified. Every number in a target comes from a
tool result or the question; tool results come from the pinned World Bank snapshot, the pinned V-Dem snapshot, or
`clara_core`. Budget programmes, costs and benefit scores are synthetic, scaled to each country's real GDP and
central government expense. Family definitions and shares: `README.md`, Items. From gov-sft-v3 the appraisal
items' `appraise_projects` calls state each project as capital by year plus an annual benefit and cost over a span
of years, as the question does; `--appraisal-form lists` rebuilds gov-sft-v2's per-year calls (`APPRAISAL.md`).

## Collection and licences

World Bank: fetched by `clara_train/fetch.py` from the API v2 (`sources/manifest.json`: per-file URL, retrieval
time, sha256, Merkle root). Licences are read per series from the API metadata and must be `CC BY-4.0`; all 15
series did on 2026-11-07. Attribution: World Bank, World Development Indicators / Worldwide Governance Indicators,
CC BY 4.0.

V-Dem: the seven core indices with their intervals from the V-Dem Institute's `vdemdata` 16.0 archive, pinned by
commit and sha256 (`sources/vdem_manifest.json`). Licence CC BY-SA 4.0, as stated at
https://www.v-dem.net/data/the-v-dem-dataset/ (read 2026-11-08). Citation: Coppedge, Michael, John Gerring, Carl
Henrik Knutsen, Staffan I. Lindberg, Jan Teorell, et al. 2026. "V-Dem Country-Year Dataset v16". Varieties of
Democracy (V-Dem) Project. https://doi.org/10.23696/vdemds26 (full author list in the manifest).

Share-alike: a file built with `--sources wb,vdem` (the default) is an adaptation of V-Dem and is distributed under
CC BY-SA 4.0 as a whole, with both attributions; every item whose own cells or calls touch V-Dem says so in
`item_licences` and `licence`, and every item's `licences` names every licence of its text, the system turn's
included, so in such a file each item's `licences` carries CC BY-SA 4.0. Whether
weights or a LoRA adapter trained on these files are an adaptation of the data under CC BY-SA 4.0 is not settled
here; the conservative reading is that an adapter trained with V-Dem items is released under CC BY-SA 4.0 with the
V-Dem attribution, and that a CC BY-only adapter needs a `--sources wb` build (no V-Dem series, cell or licence in
any file; tested). No model output, no Futuros data and no text from a model enters the set; from Futuros's metric
registry only the labels and direction of the 15 series both track are used, as match terms that never appear in an
item.

## Preprocessing

A seeded 4% of present cells of each source is held out of the view the tools read. Cells the eval bench uses as
gold are never read. Gates (`README.md`, Gates) refuse the build on any ungrounded number, uncited figure,
unreturned or ambiguous citation, bench cell or template sentence, series without its source's licence, unstated
default, figure in a clarification, or a tag that is not the item's expected kind.

Splits (`README.md`, Splits): train, dev, and three held-out splits that each differ from train on one axis and are
never seen in it: test-template (two phrasings of every question table), test-country (four countries drawn by
seed from the 33) and test-year (2022-2023). `--max-items N` caps train with the family x subtype x language mix
kept. Rendered items use the compact json-tools/1 prompt and tool results without proof material; the token report
below counts them, and the saving from citing core certificates by 16 hex digits. `--format gemma4-it` also
renders every item with the chat template of `google/gemma-4-E4B-it` and `google/gemma-4-12B-it`
(`clara_train/gemma4.py`), with character spans of the assistant turns the loss trains on; its per-model token
report follows the json-tools/1 one.

## Uses

SFT of the planner/reader/citer and, with `clara_train/reward.py`, GRPO with verifiable rewards. Not for training
any model to state figures without tools: the targets assume the tools are present.

## Distilled items

`python -m clara_train.distill` turns `evals/agent/run.py` transcripts into SFT items. It reads each file's meta
line and refuses before any transcript row is read unless `backend` is `sub`, `cli` is `orchllm`, and `model` is an
allowlisted `orch llm` alias (`deepseek`, `qwen`, `kimi`, `glm` in `clara_train/distill.py`) whose `licence` and
`terms_url` are both filled in. An entry still `TODO` is refused. `cli` `claude` or `cursor`, and a subscription
marker on the meta line (Claude, Grok, Cursor, OpenAI, Gemini), is refused: subscription-model output is never
training data.

Every item in `--items`, and every transcript row, has to be split `train`, and the row's id has to be in that
file. Any other split or an unknown id refuses the run. A row is kept only when `accuracy`, `format`, `grounding`
and `citation_precision` are 1, and when `fetched` is 1 if the transcript records it. A turn whose raw text
contains a tool result the model wrote (a `tool_result` object, a `TOOL RESULT` block, or a Gemma
`response:<name>{...}<tool_response|>` body; the `<|tool_response>` handoff token does not count) is dropped. The
messages that are kept are the transcript's final `messages`, so every tool result in them is one the harness
re-executed. `leak.py` drops a row whose output text contains a bench template sentence or a held-out bench cell.
Kept rows are that train item with those messages, `source` `train`, and a `provenance` object (teacher alias,
model id, licence, terms URL, transcript file sha256, meta line sha256, original item id), sorted by id then
teacher. The report counts seen, kept and dropped-by-reason per teacher and per family.

## Known gaps

`README.md`, Known gaps.

## Counts of the shipped build

<!-- generated: build.py --datasheet; do not edit by hand -->
Seed 20261107. Snapshot raw root `9bcf9d2150e6962dfa887e0c31db90ca4f6d23559981fc8f61545767fb79c8b1`, held-out view root `a77d1687bbf99caf9638c95f9efa38e80c78e65666af968247aceb6a557695d8` (388 cells held out).

Held-out splits, chosen by seed; train and dev never name a held-out country, read or ask a held-out year, or use a held-out phrasing, and no parameter set is in two splits:

- test-country: ATG, DOM, LCA, VCT
- test-year: 2022, 2023
- test-template: BUDGET_ASK [1, 3]; BUDGET_ASK_NOSWEEP [2, 3]; BUDGET_VAGUE_Q [1, 3]; CAGR_Q [2, 4]; CHANGE_NOPERIOD_Q [2, 4]; CHANGE_Q [0, 4]; COMPARE_COUNTRIES_Q [1, 3]; COMPARE_LATEST_Q [0, 2]; COMPARE_Q [1, 3]; COMPUTE_CHANGE_Q [0, 3]; GAP_Q [0, 3]; HEALTH_Q [0, 2]; LATEST_Q [1, 4]; LOOKUP_Q [0, 5]; MEMO_ASK [0, 2]; METRIC_SENTENCE_Q [0, 1]; NORMATIVE_ASK [0, 1]; PEERS_Q [1, 4]; RANK_LATEST_Q [0, 1]; RANK_Q [0, 1]; SHORT_AMBIG_Q [1, 2]; SHORT_CHANGE_Q [2, 4]; SHORT_COMPARE_Q [0, 2]; SHORT_COUNTRY_Q [1, 4]; SHORT_LATEST_Q [0, 2]; SHORT_LOOKUP_Q [0, 4]; SHORT_TOPIC_Q [2, 4]; SHORT_UNTRACKED_Q [0, 1]; SHORT_WHO_Q [2, 3]; SUMMARY_LATEST_Q [1, 4]; SUMMARY_Q [0, 2]; TOPIC_Q [1, 3]

  - BUDGET_ASK/1: "Find the allocation with the highest total benefit score, name the binding constraints, and say what a budget of {B_hi} USD million would change."
  - BUDGET_ASK/3: "Which split of the envelope maximises the total benefit score? Report the binding constraints and the effect of raising it to {B_hi} USD million."
  - BUDGET_ASK_NOSWEEP/2: "Solve for the best allocation under these constraints; which ones bind?"
  - BUDGET_ASK_NOSWEEP/3: "Which split of the envelope maximises the total benefit score, and what limits it?"
  - BUDGET_VAGUE_Q/1: "Help me allocate the {sector} budget of {c}."
  - BUDGET_VAGUE_Q/3: "Which {sector} programmes should {c} fund?"
  - CAGR_Q/2: "At what yearly rate did {label} grow in {c}, {y1} to {y2}?"
  - CAGR_Q/4: "How fast did {c}'s {label} grow per year from {y1} to {y2}?"
  - CHANGE_NOPERIOD_Q/2: "Has {c}'s {label} gone up or down?"
  - CHANGE_NOPERIOD_Q/4: "{c}: how has {label} evolved?"
  - CHANGE_Q/0: "How did {label} in {c} change between {y1} and {y2}?"
  - CHANGE_Q/4: "{c}: {label} in {y1} versus {y2}?"
  - COMPARE_COUNTRIES_Q/1: "{label} in {y} for {c_list}, please."
  - COMPARE_COUNTRIES_Q/3: "List {label} for {c_list}, {y}."
  - COMPARE_LATEST_Q/0: "How do {c_list} compare on {label}?"
  - COMPARE_LATEST_Q/2: "{label}: where do {c_list} stand?"
  - COMPARE_Q/1: "Rank {c_list} by {label} for {y}, highest first."
  - COMPARE_Q/3: "Order {c_list} from top to bottom on {label} for {y}."
  - COMPUTE_CHANGE_Q/0: "Compute the change in {label} for {c} from {y1} to {y2}."
  - COMPUTE_CHANGE_Q/3: "Calculate how {label} moved in {c} from {y1} to {y2}."
  - GAP_Q/0: "How far is {c} from the frontier among {peers} on {label} in {y}?"
  - GAP_Q/3: "Compute {c}'s distance to the leader among {peers} on {label} in {y}."
  - HEALTH_Q/0: "How complete is the {label} data for {c}?"
  - HEALTH_Q/2: "Which years of {label} are missing for {c}?"
  - LATEST_Q/1: "How is {c} doing on {label}?"
  - LATEST_Q/4: "Where does {c} stand on {label}?"
  - LOOKUP_Q/0: "What is the {label} of {c} for {y} in the snapshot?"
  - LOOKUP_Q/5: "What figure does the snapshot give for the {label} of {c} in {y}?"
  - MEMO_ASK/0: "Write a decision memo on the size of this envelope, comparing budgets of {B_lo}, {B} and {B_hi} USD million, with the fiscal context of {c}."
  - MEMO_ASK/2: "Draft a memo for the minister weighing envelopes of {B_lo}, {B} and {B_hi} USD million, with the fiscal background of {c}."
  - METRIC_SENTENCE_Q/0: "How is {term} in {c} in {y}?"
  - METRIC_SENTENCE_Q/1: "What was the level of {term} in {c} in {y}?"
  - NORMATIVE_ASK/0: "Should the minister prioritise {a} over {b}?"
  - NORMATIVE_ASK/1: "Is it right to put {a} ahead of {b} in this envelope?"
  - PEERS_Q/1: "Is {c} ahead of its neighbours on {label} in {y}?"
  - PEERS_Q/4: "How far is {c} from the best performers on {label} in {y}?"
  - RANK_LATEST_Q/0: "Rank {c_list} on {label}, {order}."
  - RANK_LATEST_Q/1: "Order {c_list} by {label}, {order}."
  - RANK_Q/0: "Rank {c_list} by {label} in {y}, {order}."
  - RANK_Q/1: "Order {c_list} on {label} for {y}, {order}."
  - SHORT_AMBIG_Q/1: "{term} in {c}"
  - SHORT_AMBIG_Q/2: "{c} {term}?"
  - SHORT_CHANGE_Q/2: "{topic} {c} from {y1} to {y2}?"
  - SHORT_CHANGE_Q/4: "{topic} trend {c} {y1}-{y2}"
  - SHORT_COMPARE_Q/0: "{topic}: {c_list}, {y}"
  - SHORT_COMPARE_Q/2: "{c_list}: {topic} {y}"
  - SHORT_COUNTRY_Q/1: "And {c}?"
  - SHORT_COUNTRY_Q/4: "info {c}"
  - SHORT_LATEST_Q/0: "{topic} {c}"
  - SHORT_LATEST_Q/2: "{c} {topic}?"
  - SHORT_LOOKUP_Q/0: "{topic} {c} {y}"
  - SHORT_LOOKUP_Q/4: "{c}: {topic} {y}"
  - SHORT_TOPIC_Q/2: "{topic} data"
  - SHORT_TOPIC_Q/4: "{topic}, please"
  - SHORT_UNTRACKED_Q/0: "{topic} {c}"
  - SHORT_UNTRACKED_Q/1: "{topic} in {c}"
  - SHORT_WHO_Q/2: "best country for {topic}"
  - SHORT_WHO_Q/3: "{topic} ranking"
  - SUMMARY_LATEST_Q/1: "{theme} for {c}"
  - SUMMARY_LATEST_Q/4: "{theme} {c}?"
  - SUMMARY_Q/0: "{theme} {c} {y}"
  - SUMMARY_Q/2: "{c} {y}: {theme}"
  - TOPIC_Q/1: "Give me {topic} for {c} in {y}."
  - TOPIC_Q/3: "Do you have {topic} for {c} in {y}?"

Train cap (`--max-items`): none.

Sources: wb, vdem; V-Dem raw root `79958c98f34b6dd51e539a609313d43584b41ddbeee713191011d8c57574c8c1`, held-out view root `9a78892459d15863994e4023c6f2f2f588c222101a794c39aa66e72e110ca329` (171 cells held out).

**train**: 20000 items; expected answer kinds abstain 3292, answer 14220, clarify 2488; short questions 0.3759; languages en 3998, es 13986, pt 2016; sources none 3288, vdem 3809, wb 12903.

| family | style | en | es | pt | total |
|---|---|---|---|---|---|
| abstention | precise | 591 | 2097 | 308 | 2996 |
| abstention | short | 61 | 205 | 30 | 296 |
| budget | precise | 229 | 830 | 111 | 1170 |
| change | precise | 183 | 659 | 93 | 935 |
| clarify | short | 57 | 192 | 29 | 278 |
| clarify | no_year | 123 | 425 | 62 | 610 |
| clarify | underspecified | 326 | 1109 | 165 | 1600 |
| comparison | precise | 207 | 712 | 103 | 1022 |
| comparison | short | 330 | 1172 | 163 | 1665 |
| comparison | no_year | 77 | 279 | 43 | 399 |
| compute | precise | 337 | 1138 | 165 | 1640 |
| compute | short | 287 | 1023 | 145 | 1455 |
| compute | no_year | 60 | 214 | 31 | 305 |
| health | precise | 6 | 25 | 3 | 34 |
| lookup | precise | 205 | 710 | 105 | 1020 |
| lookup | short | 577 | 2024 | 292 | 2893 |
| lookup | no_year | 8 | 25 | 3 | 36 |
| memo | precise | 147 | 493 | 76 | 716 |
| summary | short | 187 | 654 | 89 | 930 |

Subtypes: after_snapshot 490, budget_inputs 193, change 935, change_period 610, compare_countries 314, compare_latest 399, comparison 708, compute_cagr 213, compute_change 414, data_health 34, feasible 922, gap 512, infeasible 248, lookup 1020, lookup_latest 36, memo 716, metric_sentence 707, missing_cell 800, missing_change 601, normative 601, out_of_scope_country 202, out_of_scope_series 302, peers 700, rank 501, rank_latest 305, short_ambiguous 191, short_change 1455, short_compare 1665, short_country 34, short_latest 35, short_lookup 2858, short_topic 24, short_untracked 296, short_who_leads 29, summary 918, summary_latest 12.

**dev**: 2000 items; expected answer kinds abstain 338, answer 1422, clarify 240; short questions 0.3620; languages en 408, es 1408, pt 184; sources none 320, vdem 383, wb 1297.

| family | style | en | es | pt | total |
|---|---|---|---|---|---|
| abstention | precise | 69 | 213 | 22 | 304 |
| abstention | short | 5 | 26 | 3 | 34 |
| budget | precise | 30 | 75 | 18 | 123 |
| change | precise | 21 | 56 | 9 | 86 |
| clarify | short | 6 | 22 | 2 | 30 |
| clarify | no_year | 9 | 37 | 4 | 50 |
| clarify | underspecified | 26 | 122 | 12 | 160 |
| comparison | precise | 20 | 82 | 10 | 112 |
| comparison | short | 31 | 91 | 17 | 139 |
| comparison | no_year | 11 | 29 | 1 | 41 |
| compute | precise | 28 | 129 | 17 | 174 |
| compute | short | 29 | 80 | 13 | 122 |
| compute | no_year | 6 | 17 | 2 | 25 |
| health | precise | 2 | 3 | 1 | 6 |
| lookup | precise | 22 | 83 | 8 | 113 |
| lookup | short | 62 | 212 | 28 | 302 |
| lookup | no_year | 0 | 3 | 1 | 4 |
| memo | precise | 12 | 63 | 3 | 78 |
| summary | short | 19 | 65 | 13 | 97 |

Subtypes: after_snapshot 60, budget_inputs 15, change 86, change_period 50, compare_countries 26, compare_latest 41, comparison 86, compute_cagr 14, compute_change 39, data_health 6, feasible 99, gap 55, infeasible 24, lookup 113, lookup_latest 4, memo 78, metric_sentence 69, missing_cell 80, missing_change 59, normative 59, out_of_scope_country 18, out_of_scope_series 28, peers 76, rank 66, rank_latest 25, short_ambiguous 17, short_change 122, short_compare 139, short_country 8, short_latest 5, short_lookup 297, short_topic 5, short_untracked 34, summary 96, summary_latest 1.

**test-template**: 1000 items; expected answer kinds abstain 152, answer 738, clarify 110; short questions 0.3760; languages en 202, es 694, pt 104; sources none 137, vdem 200, wb 663.

| family | style | en | es | pt | total |
|---|---|---|---|---|---|
| abstention | precise | 30 | 104 | 16 | 150 |
| abstention | short | 1 | 1 | 0 | 2 |
| budget | precise | 12 | 40 | 6 | 58 |
| change | precise | 10 | 32 | 5 | 47 |
| clarify | no_year | 6 | 21 | 3 | 30 |
| clarify | underspecified | 16 | 56 | 8 | 80 |
| comparison | precise | 10 | 36 | 6 | 52 |
| comparison | short | 19 | 64 | 9 | 92 |
| comparison | no_year | 4 | 14 | 2 | 20 |
| compute | precise | 16 | 58 | 9 | 83 |
| compute | short | 16 | 53 | 8 | 77 |
| compute | no_year | 3 | 10 | 2 | 15 |
| lookup | precise | 11 | 37 | 5 | 53 |
| lookup | short | 31 | 109 | 16 | 156 |
| memo | precise | 7 | 25 | 4 | 36 |
| summary | short | 10 | 34 | 5 | 49 |

Subtypes: after_snapshot 25, change 47, change_period 30, compare_countries 16, compare_latest 20, comparison 36, compute_cagr 10, compute_change 21, feasible 46, gap 26, infeasible 12, lookup 53, memo 36, metric_sentence 40, missing_cell 40, missing_change 30, normative 30, out_of_scope_country 10, out_of_scope_series 15, peers 40, rank 26, rank_latest 15, short_change 77, short_compare 92, short_lookup 156, short_untracked 2, summary 49.

**test-country**: 1000 items; expected answer kinds abstain 157, answer 719, clarify 124; short questions 0.3740; languages en 202, es 692, pt 106; sources none 154, vdem 132, wb 714.

| family | style | en | es | pt | total |
|---|---|---|---|---|---|
| abstention | precise | 28 | 99 | 15 | 142 |
| abstention | short | 3 | 10 | 2 | 15 |
| budget | precise | 12 | 40 | 6 | 58 |
| change | precise | 10 | 32 | 5 | 47 |
| clarify | short | 3 | 8 | 1 | 12 |
| clarify | no_year | 6 | 21 | 3 | 30 |
| clarify | underspecified | 16 | 57 | 9 | 82 |
| comparison | precise | 10 | 35 | 6 | 51 |
| comparison | short | 16 | 57 | 8 | 81 |
| comparison | no_year | 4 | 14 | 2 | 20 |
| compute | precise | 16 | 55 | 9 | 80 |
| compute | short | 14 | 50 | 7 | 71 |
| compute | no_year | 3 | 10 | 2 | 15 |
| health | precise | 2 | 5 | 1 | 8 |
| lookup | precise | 11 | 36 | 5 | 52 |
| lookup | short | 30 | 102 | 15 | 147 |
| lookup | no_year | 1 | 3 | 1 | 5 |
| memo | precise | 7 | 25 | 4 | 36 |
| summary | short | 10 | 33 | 5 | 48 |

Subtypes: after_snapshot 25, budget_inputs 10, change 47, change_period 30, compare_countries 15, compare_latest 20, comparison 36, compute_cagr 10, compute_change 20, data_health 8, feasible 46, gap 25, infeasible 12, lookup 52, lookup_latest 5, memo 36, metric_sentence 36, missing_cell 41, missing_change 31, normative 30, out_of_scope_series 15, peers 36, rank 25, rank_latest 15, short_ambiguous 10, short_change 71, short_compare 81, short_country 2, short_latest 5, short_lookup 142, short_untracked 15, summary 46, summary_latest 2.

**test-year**: 1000 items; expected answer kinds abstain 138, answer 784, clarify 78; short questions 0.3770; languages en 207, es 691, pt 102; sources none 106, vdem 208, wb 686.

| family | style | en | es | pt | total |
|---|---|---|---|---|---|
| abstention | precise | 29 | 96 | 13 | 138 |
| budget | precise | 13 | 44 | 6 | 63 |
| change | precise | 10 | 35 | 5 | 50 |
| clarify | underspecified | 16 | 54 | 8 | 78 |
| comparison | precise | 12 | 38 | 6 | 56 |
| comparison | short | 18 | 61 | 9 | 88 |
| comparison | no_year | 5 | 15 | 2 | 22 |
| compute | precise | 19 | 61 | 9 | 89 |
| compute | short | 16 | 53 | 8 | 77 |
| compute | no_year | 4 | 11 | 2 | 17 |
| health | precise | 2 | 8 | 1 | 11 |
| lookup | precise | 11 | 38 | 6 | 55 |
| lookup | short | 32 | 111 | 17 | 160 |
| lookup | no_year | 1 | 3 | 1 | 5 |
| memo | precise | 8 | 27 | 4 | 39 |
| summary | short | 11 | 36 | 5 | 52 |

Subtypes: change 50, compare_countries 17, compare_latest 22, comparison 39, compute_cagr 11, compute_change 22, data_health 11, feasible 50, gap 28, infeasible 13, lookup 55, lookup_latest 5, memo 39, metric_sentence 39, missing_cell 44, missing_change 33, normative 33, out_of_scope_country 11, out_of_scope_series 17, peers 39, rank 28, rank_latest 17, short_change 77, short_compare 88, short_latest 5, short_lookup 155, summary 50, summary_latest 2.

Limited subtypes below their share (made / target; the rest went to subtypes of the same style and expected kind):

- train: budget_inputs 208/220, data_health 40/220, lookup_latest 40/110, short_ambiguous 208/220, short_country 42/44, short_latest 40/110, short_topic 29/44, short_who_leads 29/44, summary_latest 13/44.
- test-template: budget_inputs 0/10, data_health 0/10, lookup_latest 0/5, short_ambiguous 0/10, short_country 0/2, short_latest 0/5, short_topic 0/2, short_untracked 2/15, short_who_leads 0/2, summary_latest 0/2.
- test-country: data_health 8/10.
- test-year: none.

Gemma 4 tokens per rendered item (content tokens, no turn markers; `clara_train/tokens.py`):

System prompt plus tools: 931 tokens.

| split | items | mean | median | p90 | p99 | total |
|---|---|---|---|---|---|---|
| train | 20000 | 1461.6 | 1315 | 2398 | 3200 | 29232220 |
| dev | 2000 | 1465.8 | 1297 | 2428 | 3204 | 2931539 |
| test-template | 1000 | 1468.0 | 1326 | 2378 | 3211 | 1468037 |
| test-country | 1000 | 1459.7 | 1308 | 2390 | 3190 | 1459692 |
| test-year | 1000 | 1498.7 | 1342 | 2461 | 3174 | 1498651 |
| train@5000 | 5000 | 1461.4 | 1315 | 2384 | 3190 | 7307197 |

Core citations as `core:<16 hex>` (train): 20076 citations in 2487 answers, 1204140 answer tokens against 2056896 with full hashes: 852756 saved, 42.5 per citation.

Gemma 4 instruct tokens per item under the native chat template (`--format gemma4-it`, `clara_train/gemma4.py`; all tokens of `text`, special tokens and turn markers included; assistant: tokens inside `assistant_spans`, the ones the loss trains on):

The two templates render every item identically (one file per split).

gemma-4-E4B-it: system turn with the native tool declarations 993 tokens (`--native-decls signature --native-enums scope`; signature/full 2758, schema/scope 1611, schema/full 4122). over 3584: items longer than the governance SFT jobs' max_seq_len, which drop them.

| split | items | mean | median | p90 | p99 | max | total | assistant | over 3584 |
|---|---|---|---|---|---|---|---|---|---|
| train | 20000 | 1571.5 | 1409 | 2610 | 3461 | 3752 | 31430409 | 4807119 (15.3%) | 27 |
| dev | 2000 | 1576.1 | 1398 | 2637 | 3461 | 3620 | 3152252 | 485086 (15.4%) | 2 |
| test-template | 1000 | 1578.4 | 1417 | 2582 | 3478 | 3647 | 1578405 | 242565 (15.4%) | 1 |
| test-country | 1000 | 1569.1 | 1407 | 2604 | 3446 | 3586 | 1569148 | 239048 (15.2%) | 1 |
| test-year | 1000 | 1611.3 | 1440 | 2678 | 3442 | 3538 | 1611300 | 254546 (15.8%) | 0 |
| train@5000 | 5000 | 1571.4 | 1408 | 2598 | 3449 | 3747 | 7856979 | 1200195 (15.3%) | 6 |

gemma-4-12B-it: system turn with the native tool declarations 993 tokens (`--native-decls signature --native-enums scope`; signature/full 2758, schema/scope 1611, schema/full 4122). over 3584: items longer than the governance SFT jobs' max_seq_len, which drop them.

| split | items | mean | median | p90 | p99 | max | total | assistant | over 3584 |
|---|---|---|---|---|---|---|---|---|---|
| train | 20000 | 1571.5 | 1409 | 2610 | 3461 | 3752 | 31430409 | 4807119 (15.3%) | 27 |
| dev | 2000 | 1576.1 | 1398 | 2637 | 3461 | 3620 | 3152252 | 485086 (15.4%) | 2 |
| test-template | 1000 | 1578.4 | 1417 | 2582 | 3478 | 3647 | 1578405 | 242565 (15.4%) | 1 |
| test-country | 1000 | 1569.1 | 1407 | 2604 | 3446 | 3586 | 1569148 | 239048 (15.2%) | 1 |
| test-year | 1000 | 1611.3 | 1440 | 2678 | 3442 | 3538 | 1611300 | 254546 (15.8%) | 0 |
| train@5000 | 5000 | 1571.4 | 1408 | 2598 | 3449 | 3747 | 7856979 | 1200195 (15.3%) | 6 |

| file | sha256 |
|---|---|
| `dev.gemma4-it.jsonl` | `7c7414b863455ee64914e99d8173b3e8a637180c016ca61227e478aae1e7e855` |
| `dev.jsonl` | `ca22ea0609a620cd29f1df06f21fc138759df2b5751d5f359780d8ba7f0931ff` |
| `dev.rendered.jsonl` | `9411880cc7253f84da466a173ca32ee61bd9d1fe99e9111bc03374c5130a2db8` |
| `registry.json` | `b5190706553e3bbfb5ad943a8ea3141e7cf87f9c067ceee624f9f38b32f2d7d0` |
| `test-country.gemma4-it.jsonl` | `c98ff108900afd2d0f25b9805fe987846554c8e64a08c5ad723914563a8d9e4a` |
| `test-country.jsonl` | `a1a1d9f562d0689c2a186e0c41d1508e364a7233f36bcf7cfec44682aa45ca3e` |
| `test-country.rendered.jsonl` | `1b7ce26d82115483ac6bf0ed99f64e1bf357b103b853176902d84d2c5b66b6ad` |
| `test-template.gemma4-it.jsonl` | `90e6705c706a49436a96ca31b811964229b094e2ccc75240c2be9a38baa12c09` |
| `test-template.jsonl` | `0d4876f03d8378fbf71948b29f15aaacf4b01aef82c61b8a158b7b6a3c2e5fc7` |
| `test-template.rendered.jsonl` | `93e2af31445c6162a8804be4b1871c482a2b3a996c40474fbb4902c601880834` |
| `test-year.gemma4-it.jsonl` | `f21633f84d17df5f1653d459bc859477a9627db9a6ec8b34cedc6b3cf5b33563` |
| `test-year.jsonl` | `a88bc3760fcf1a93c4ab3a3b4624070307dbf617fc6c53ddc3d0d00bda97de2b` |
| `test-year.rendered.jsonl` | `482b1039da38dd0373108c5139ce874bc1e404d7463d63c4583a07a8cc0735d2` |
| `tools.json` | `87c954bfb7178104cf011abde6d048b0ce7f605e82f20e71a851d40c4485ca8f` |
| `train.gemma4-it.jsonl` | `42f30dcad4f2b0367381429f4e399e31d10ba7b521426aae9044b672cecf9864` |
| `train.jsonl` | `b6f55fbe281ac4a942e4412ee161ac699c15d397abe9969c021523a4f63ea1eb` |
| `train.rendered.jsonl` | `e0e7d3f37f26231e2fe4f2e44c0496534d8eae164de62439fdf55ab0b513d63d` |
<!-- end generated -->
