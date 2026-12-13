# `fiscal_scenarios`: the unit-named form (gov-sft-v4)

## The form

A `fiscal_scenarios` document is given either way:

    {"schema_version": "clara.core.fiscal/0",
     "initial": {"year": "2019", "debt_pct_gdp": "54.2"},
     "years": [{"year": "2020", "interest_pct": "6", "inflation_pct": "3.5", "growth_pct": "2.5",
                "primary_balance_pct_gdp": "-1.5", "sfa_pct_gdp": "0"}, ...],
     "shocks": {"growth_pct": "-1.5", "interest_pct": "2", "primary_balance_pct_gdp": "-1"}}

    {"schema_version": "clara.core.fiscal/0",
     "initial": {"year": "2019", "debt": "54.2"},
     "years": [{"year": "2020", "interest": "0.06", "inflation": "0.035", "growth": "0.025",
                "primary_balance": "-1.5", "sfa": "0"}, ...],
     "shocks": {"growth": "-0.015", "interest": "0.02", "primary_balance": "-1"}}

In the first, every field's unit is in its name: `_pct` is percent (2.5 for 2.5 %), `_pct_gdp` percent of GDP, and a
shock is a change in its field's unit (`growth_pct: "-1.5"` is 1.5 points lower growth). The second is the core's own
document, where rates are fractions and balances percent of GDP side by side. `year`, `schema_version` and `comment`
are the same in both.

The tool layer (`clara_train/tools.py`, `expand_fiscal`) expands a unit-named document to the core's: each `_pct`
value divided by 100 with exact Fraction arithmetic and written in the core's canonical string (`fraction_str`:
`"2.5"` -> `"0.025"`, `"1/3"` -> `"1/300"`), each `_pct_gdp` value kept as given, keys renamed in place so the order
is the caller's. A document with no unit-named field is passed to the core as it is.

Refused, each with an error naming the field (`fiscal_scenarios: years[1].growth: ...`):

- a key in `initial`, a year or `shocks` that is neither form's (`growth_rate`, `shocks.year`), in either form;
- both names of one quantity in one object (`growth` and `growth_pct`);
- a core-form name anywhere in a document that has a unit-named field anywhere (a year in the other form, a shock, or
  `initial.debt` beside unit-named years): one form per document, so no field's unit is read off another;
- a unit-named field missing from an object in a unit-named document;
- a unit-named value that is not the core's decimal or p/q string (`"1e3"`, `"2,5"`, `"2.5%"`, `2.5`, `"1/0"`).

The core (`core/clara_core/fiscal.py`) is unchanged. It runs and verifies the expanded document, and the summary is
computed from it, so a scenario has the same `input_sha256`, `certificate_sha256`, `output_sha256` and every figure
in either form (`tests/test_fiscal_units.py`).

`initial.debt_pct_gdp` is in the form beside the fields the task named: the opening stock is the one remaining field
whose unit would otherwise be inferred from its neighbours.

## Why

On the 300 held-out items the Qwen3.5-9B adapter on gov-sft-v3 scores fiscal 6 of 13 strict against 9 of 13 for the
gov-sft-v2 adapter (paper, results section). In 5 of the 13 it writes the primary
balance and its shock as fractions (0.02, -0.015) where the tool takes percent of GDP (2.0, -1.5); the core accepts
that document and certifies a projection of the wrong balance. In the core's form the same object holds growth,
interest and inflation as fractions and the primary balance and sfa as percent of GDP, so the unit of a balance is
one the model has to remember against its neighbours. In the unit-named form the name carries it, and the question's
own numbers (growth 2.5 %, primary balance -1.5 % of GDP) are the values to write.

The fiscal training items are identical in v2 and v3. v3's flows form gives the appraisal discount rate as a
fraction; that this taught the fraction convention to the balance is a hypothesis, untested (no ablation). Nothing
here depends on it: the unit-named form removes the choice whatever its cause.

## Declaration

`schemas(..., fiscal_form="units")` declares `initial`, each year and `shocks` with the unit-named fields first, then
the core's, and `anyOf` the two required sets, and the tool description states the unit-named form first and that
the core form is also accepted, not mixed. `fiscal_form="core"` is the gov-sft-v3 declaration, unchanged, and the
library default of `schemas`, `vertical_schemas` and `fiscal_schema`: a caller that names no form
(`evals/agent/env.py`, `build.py`) keeps declaring what v3 was trained on. The executor accepts both forms whichever
is declared. Under the units declaration the schema validator already refuses an object that mixes the forms;
a document that mixes them across objects passes it and the executor refuses it.

`fiscal_items.units_document` writes an item's scenario in the unit-named form from the question's strings; it
expands to `fiscal_items.document` exactly. The builder's gold calls stay in the core form: a fresh build declares
and calls the core form, and gov-sft-v4 is made only by the reform below.

## gov-sft-v4 from gov-sft-v3's items (`clara_train/reform.py`)

    make reform-v4 V3_DIR=<gov-sft-v3 dir> V4_DIR=<out dir>
    # python -m clara_train.reform --in out/gov-sft-v3 --out out/gov-sft-v4 --fiscal-form units \
    #   --templates out/gemma4-it --qwen-templates out/qwen35

`--fiscal-form` and `--appraisal-form` each default to the input's form, and a tool whose form is not given keeps its
calls as they are, so v4's appraisal calls are v3's flows calls untouched. core -> units renames each field to its
unit-named key and multiplies a rate by 100 exactly; each rewritten document must expand back to the one it replaces,
string for string, or the item is refused by id. units -> core is `expand_fiscal`. Questions, tool results, answers,
ids and `params` (the core document) are unchanged; every item without a `fiscal_scenarios` call is byte-identical in
the json splits. `tools.json` differs only in the `fiscal_scenarios` entry, and the rendered files in every system
turn (that declaration and, in gemma4-it, the note line naming the number arguments) and in the fiscal calls.

Provenance as for v3 (APPRAISAL.md), plus `fiscal_form: units` on every file and, in the reform note,
`from_fiscal_form`, `fiscal_form`, `fiscal_calls` and `input_reform` (v3's own note, so v4 records v3 from v2).
`tests/test_fiscal_units.py` pins it on a fixture made the way v3 was (a lists build reformed to flows): non-fiscal
items byte for byte, fiscal items equal but for the call documents, and v4 reformed back with `--fiscal-form core`
gives the v3 fixture file for file.

v2 and v3 stay rebuildable: `make reform-v3` is unchanged, and `--appraisal-form lists` on a v3 directory gives v2
back as before.

To evaluate a v4 adapter the eval prompt must declare `fiscal_form="units"`; `evals/agent/env.py` does not pass it
yet.
