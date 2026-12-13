Fixture snapshot for offline tests: World Bank World Development Indicators and Worldwide Governance Indicators,
CC BY 4.0 per series (each `wb/metadata/<series>.json` is the API's own `License_Type` record, read 2026-11-07).
Attribution: World Bank, World Development Indicators / Worldwide Governance Indicators. Files are the raw API
responses listed in `manifest.json`, unmodified, fetched by `clara_train.fetch` with `scope.json` (5 countries,
8 series, 2014-2021). Regenerate with
`uv run --project training --python 3.11 python -m clara_train.fetch fetch --scope training/tests/fixtures/scope.json --out training/tests/fixtures/snapshot --manifest training/tests/fixtures/manifest.json`.

`gemma4-it/<model>/chat_template.jinja` and `tokenizer_config.json`: the files of `google/gemma-4-E4B-it` at
`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` and `google/gemma-4-12B-it` at `43c9d014b231474fa7212dbb48a762566c2b255d`
(Apache-2.0), unmodified, with the sha256 pinned in `sources/gemma4_it.json`; `make templates` fetches the same
bytes. The tokenizers are not fixtures.
