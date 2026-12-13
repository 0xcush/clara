# `appraise_projects`: the flows form (gov-sft-v3)

## The form

A project in an `appraise_projects` document is given either way:

    {"id": "urban_bypass", "capital": ["219", "96"],
     "annual": {"from": 2, "to": 10, "benefit": "66.9", "cost": "5.6"}}

    {"id": "urban_bypass", "benefits": ["0", "0", "66.9", ...], "costs": ["219", "96", "5.6", ...]}

`capital[i]` is the capital cost in year i, from year 0. `annual` is a constant benefit and operating cost each year
from `from` to `to` inclusive. The tool layer (`clara_train/tools.py`, `expand_appraisal`) expands a flows project to
the core's per-year lists over years 0..`to`: cost is `capital[y]` plus the annual cost in years where both fall,
benefit is the annual benefit in `from`..`to`, and every other year is `"0"`. A value that is not a sum keeps its
string, so a project whose capital years end before operation starts expands to the lists one would write by hand,
character for character. Forms may mix across projects in one document.

Refused, each with an error naming the field (`appraise_projects: projects[i].annual.to: ...`): both forms in one
project, neither form, a flows project missing `capital` or `annual`, an unknown key in the project or in `annual`,
an empty or non-list `capital`, `from` or `to` that is not an integer (`1.0`, `"1"`, `true`), `from` < 0, `to` <
`from`, `capital` longer than `to` + 1, and a number that is not a decimal or p/q string.

The core (`core/clara_core/appraisal.py`) is unchanged. It runs and verifies the expanded document, and the summary
is computed from it, so a project has the same `input_sha256`, `output_sha256` and every certified figure in either
form (`tests/test_appraisal_flows.py`).

## Why

On the 300 gov-sft-v2 held-out items the Qwen3.5-9B adapter with the vertical tools declared scores 0.214 strict on
appraisal against 0.929 for Claude Opus with nine examples (paper, results section). In every appraisal transcript that calls the tool, the first call drops the leading zeros of
the benefits list, the core refuses the length mismatch, and the retry shifts the flows. The questions state flows the
way an appraisal sheet does ("capital cost 219 in year 0 and 96 in year 1; benefits 66.9 and operating costs 5.6 a
year in years 2 to 10"); the per-year form asks the model to turn that into two aligned lists. The flows form is the
question's own shape, so the wrong choice is no longer there to make.

## Declaration

`schemas(..., appraisal_form="flows")` declares each project as
`{id, capital?, annual?: {from, to, benefit, cost}, benefits?, costs?}` with `anyOf` the two required pairs, and the
tool description states the flows form first and that per-year lists are also accepted. `appraisal_form="lists"` is
the gov-sft-v2 declaration, unchanged, and the library default of `schemas`, `vertical_schemas` and
`appraisal_schema`: a caller that names no form (`evals/agent/env.py`) keeps declaring what gov-sft-v2 was trained
on. The executor accepts both forms whichever is declared.

## Builds

The gold calls of `appraisal_items.py` and `compose_items.py` (`appraisal_at_country_rate`) carry the flows form,
built from the instance metadata (`k0`, `k1`, `start`, `life`, `benefit`, `om`). The item's `params.document` keeps
the per-year document, which is what the flows call expands to. Questions, answers, tool results, sensitivity and
selection are unchanged: on the same seed a flows build and a lists build differ only in the `appraise_projects`
arguments (in `messages` and `plan`), the `appraise_projects` entry of `tools.json`, its line in every rendered system
turn, and `appraisal_form` in the provenance files.

gov-sft-v3 is gov-sft-v2's command; `--appraisal-form` defaults to `flows`:

    uv run --project training --python 3.11 python -m clara_train.build \
      --max-items 5000 --seed 20261107 --verticals appraisal,fiscal --format json-tools/1,<E4B format>,qwen35-it ...

`--appraisal-form lists` rebuilds gov-sft-v2 byte for byte (pinned on a small build in
`tests/test_appraisal_flows.py`). The library default of `build()` and `Builder` is `lists`, so existing callers and
the fixture builds keep their bytes.

## gov-sft-v3 from gov-sft-v2's items (`clara_train/reform.py`)

The command above draws a new item set: since v2 (5839cb0) the builder gained the composite, policy and planning
families, which move the draw. To pair item for item with the v2 results, v3 is made from v2's own items:

    make reform-v3 V2_DIR=<gov-sft-v2 dir> V3_DIR=<out dir>
    # python -m clara_train.reform --in <build dir> --out <dir> --appraisal-form flows|lists
    #   [--format ...] [--templates ...] [--qwen-templates ...] [--native-enums ...] [--native-decls ...]

It reads the json splits and rewrites every `appraise_projects` call, in `plan` and in the assistant turns. lists ->
flows: `from` is the first year with a nonzero benefit, `capital` the costs before it, `annual` the constant
benefit and cost from there to the last year; a project of any other shape is refused with the item's id, and each
converted project must expand back to its lists string for string. flows -> lists is `expand_appraisal`. Questions,
tool results, answers, ids and `params` (the per-year document) are untouched. It then writes what the build writes
for those items, through build.py's rendering (`render_item`, `native_rows`, `qwen_rows`): the json splits,
`tools.json` in the new form, `registry.json` (copied), `*.rendered.jsonl`, `*.gemma4-it*.jsonl`,
`*.qwen35-it*.jsonl`. Formats and `--native-enums`/`--native-decls` default to what the input holds. DATASHEET.md is
not rewritten.

Before writing it refuses an input this code would not have written: verticals that the split provenance and
`tools.json` do not agree on, a `tools.json` that `schemas` no longer gives for that scope and form, or input
renderings (`*.rendered.jsonl`, gemma4-it and qwen35-it text and spans) that it no longer reproduces. qwen35-it
prints each call's arguments in the builder's key order, which the sorted json splits lose, so that order is read
back from the input's qwen35-it rows; qwen35-it output needs them in the input.

Each output file's provenance note is the input's, with the file's hash and the form, plus `reform`: the input
directory and the sha256 of every file in it, the source and target forms, the number of calls rewritten and the
command. `tests/test_reform.py` pins it on a fixture build: lists -> lists gives the build back byte for byte, lists
-> flows gives the flows build, and lists -> flows -> lists round-trips (provenance equal but for `reform`).
