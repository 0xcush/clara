# training

Training data and reward for Clara's governance model. The model plans, calls typed tools, cites, abstains and asks
when a question is underspecified; the tools do every number. This directory builds the supervised tool-use
trajectories (SFT), holds the verifiable reward the GRPO stage uses, and contains the integer-arithmetic Gemma 4 used
to commit to a model's forward pass (paper claims C11-C13, and the numeral-grounding metric C12).

Every byte of every training target is written by code in this directory from open-licensed data. There is no
model output and no Futuros text in the set. The tool set includes the interface Futuros's chat uses
(`resolve_metric`, `compute`, `compare_countries`, `get_data_health`), so a trained model can sit behind Futuros's
sovereign-inference seam, and the questions include the short, vague, Spanish-first kind real users type.

Requires Python 3.11 or 3.12 and `uv`. `clara_evals` (snapshot, Merkle tree, canonical JSON, bench), `clara_core`
(LP/MILP with certificates) and `clara_receipts` are path dependencies; nothing is copied from them.

## Quick start

```
make restore        # rebuild both pinned snapshots (World Bank, V-Dem); writes a file only if its sha256 matches
make bench-restore  # the eval bench's pinned snapshot, for the leak gate
make templates      # pinned Gemma 4 and Qwen3.5 chat templates into out/
make build          # out/<split>.jsonl and the rendered SFT files; rewrites the generated part of DATASHEET.md
make test           # offline, tests/fixtures only, sockets blocked
```

From the repository root the tests are `uv run --project training --python 3.11 pytest -q training/tests`. Only
`fetch.py` imports a network library (a test enforces it). `out/` is generated output and is never committed.

The other targets:

| target | what it does |
|---|---|
| `make fetch`, `make fetch-vdem` | download the snapshots and write the manifests; `fetch` exits 2 naming any series that is not CC BY-4.0 |
| `make futuros-registry` | `sources/futuros_metrics.json` from a local copy of Futuros's metric registry (`FUTUROS_REGISTRY`) |
| `make tokenizer` | the Gemma 4 `tokenizer.json`, sha256-checked, for the token report |
| `make build-wb` | the CC BY-only variant into `out-wb/` (no V-Dem) |
| `make build-verticals` | adds the appraisal and fiscal verticals into `out/verticals/` |
| `make build-qwen35` | Qwen3.5-9B rows into `out/qwen35-sft/` |
| `make reform-v3`, `make reform-v4` | rewrite a built set into the flows form (`APPRAISAL.md`) and the unit-named form (`FISCAL.md`) |

## What the dataset is

The governance dataset teaches a model to answer public-finance and governance questions about 33 countries from a
fixed snapshot, with every number coming from a tool call and cited.

- **Data.** Seven World Bank series for 2000-2023, the central-government expense and debt series, six Worldwide
  Governance Indicators, and seven V-Dem indices with their uncertainty intervals. World Bank data is CC BY 4.0;
  V-Dem is CC BY-SA 4.0 and is kept as a separately labelled source, so a build with V-Dem is CC BY-SA 4.0 as a whole.
  The fetch refuses any series whose licence is not exactly the one the build admits.
- **Tools.** Eight: `get_indicator`, `compare`, `change`, `solve_budget` (certified LP/MILP), `resolve_metric`,
  `compute`, `compare_countries` and `get_data_health`. With `--verticals` it adds appraisal, debt dynamics, a
  tax-transfer microsimulation and a multi-year fiscal episode, each over a certified core module.
- **Items.** Dozens of subtypes in families: lookup, comparison, change, compute, budget, memo, summary, health,
  abstention and clarification. Questions come in Spanish, English and Portuguese (7, 2 and 1 of every 10), in four
  styles (`precise`, `short`, `no_year`, `underspecified`). Short questions are 37% of the mix; targets that abstain
  or clarify are at least 25%.
- **Answers.** Each final answer opens with `[answer]`, `[abstain: <reason>]` or `[clarify: <what is missing>]` and
  cites every figure inline with the id of the record that holds it.
- **Splits.** `train` (20,000 items), `dev`, and three held-out test splits that each differ from train on one axis:
  `test-template` (unseen question phrasings), `test-country` (4 unseen countries) and `test-year` (2022-2023). No
  parameter set appears in two splits.

`DATASHEET.md` has the composition, the counts and the token report of the shipped build. `DESIGN.md` has the full
reference for sources, tools, item families, splits, answer conventions and the reward.

## How the dataset is built

`clara_train/build.py` draws each item from seeded templates over the snapshot, runs the gold plan through the real
tools, and writes the neutral item (`messages`, `plan`, `params`, provenance) as canonical JSON. Renderers turn it into
the training text of a model family: `json-tools/1` (a plain JSON convention), `gemma4-it` and `qwen35-it` (the
models' own chat templates, with the tool calls and results in their native format).

The build refuses an item that fails any gate in `clara_train/gates.py`:

- every number in an answer is in the item's tool results or question (`ungrounded_number`);
- every figure is cited in its sentence by a record that holds it (`uncited_figure`, `unknown_citation`,
  `ambiguous_citation`);
- no item reads a cell that an eval bench item uses, and no bench question template appears in a question or answer
  (`leak_cell`, `leak_template`);
- every cell's licence is among the build's sources (`licence`);
- abstentions and clarifications state no figures, and the answer tag matches the item's expected outcome.

Each output file has a `<file>.provenance.json` with the generator commit, seed, held-out choices, snapshot roots,
per-series licence records and attribution.

## How SFT runs

SFT trains on `out/<split>.gemma4-it.jsonl` or `out/<split>.qwen35-it.jsonl`. Each row has the full `text` and
`assistant_spans`, the character ranges the loss covers: the model's tool calls (up to the hand-over to the tool) and
its final answer. The system turn, tool declarations, user turn and tool results are context only. The builder checks
that every rendered call parses back to the same name and arguments.

Training jobs filter on `tokens.<model>.total` against their sequence limit (3,584 tokens for Gemma 4 and 5,248 for
Qwen3.5-9B in the governance jobs). Job configuration lives with the testbed, outside this directory.

`clara_train/distill.py` adds items from open-weight teacher transcripts. It keeps a transcript row only when the
deterministic core scored it fully correct, and refuses any run that used a subscription model (Claude, Grok, Cursor,
OpenAI, Gemini) as teacher, so such output never becomes training data.

## How GRPO runs

GRPO needs three pieces, all pure Python with no model in the loop:

- **Prompts** (`clara_train/sample.py`). A draw is a pure function of `(seed, step, member)`, so a resumed run needs no
  saved state. Only `train` items are admitted. Budget, memo and summary items are weighted 0.35, 0.30 and 0.20 by
  default, and the remaining families share the rest.
- **Reward** (`clara_train/reward.py`). `score(item, completion, Executor(snapshot, schemas))` parses the completion,
  validates every call, re-executes the valid ones and scores the answer against those results, never against tool
  output the completion claims. Seven components are reported:

  | component | weight |
  |---|---|
  | format | 0.15 |
  | tool (F1 of calls against the plan) | 0.20 |
  | grounding | 0.20 |
  | figure_citation | 0.05 |
  | citation_coverage | 0.10 |
  | citation_precision | 0.10 |
  | abstention (tag against expected outcome) | 0.20 |

  The gold completion of every item scores 1.0; the worst case is -0.2. For planning episodes the score is the
  completion's best verified reward relative to the status-quo and grid-best policies (`DESIGN.md`, "Verticals").
- **Update** (`clara_train/grpo.py`). Group-relative advantages, a PPO clip, and a k3 KL estimate to the SFT policy
  (the model with the new adapter disabled). It takes plain floats, so the training job passes `.tolist()` values.

## Other documents

| file | contents |
|---|---|
| `DATASHEET.md` | composition, collection, licences, uses and counts of the shipped build |
| `DESIGN.md` | full reference: sources, tools, items, verticals, splits, conventions, gates, formats, reward, known gaps |
| `APPRAISAL.md` | the flows form of `appraise_projects` (gov-sft-v3) |
| `FISCAL.md` | the unit-named form of `fiscal_scenarios` (gov-sft-v4) |
| `INTMODEL.md` | the integer Gemma 4 in `clara_train/intmodel` and its fidelity on the tiny models |

## Platform note

Budget items carry the core's `output_sha256` and `certificate_sha256`, which cover HiGHS's raw floats. The pinned
build hashes in the tests are x86_64 values, and the stock aarch64 `highspy` wheel fuses multiply-adds and changes
them. On aarch64, build `highspy` from its sdist with `-ffp-contract=off` (see `core/README.md`). On other machines,
`tests/test_highs_platform.py` reports which hashes differ. `tests/test_intmodel.py` needs torch and runs on
Linux x86_64.
