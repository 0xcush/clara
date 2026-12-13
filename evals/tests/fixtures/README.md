Fixture snapshot for offline tests: World Bank World Development Indicators, CC BY 4.0
(https://datacatalog.worldbank.org/public-licenses?fragment=cc, stated at
https://datacatalog.worldbank.org/search/dataset/0037712/World-Development-Indicators).
Attribution: World Bank, World Development Indicators. Files are the raw API responses listed in `manifest.json`,
unmodified. `mask.json` and `items.jsonl` are built from them by `bench/build.py --per-cell 2 --per-fact 2`
(seed 20261030); a test checks that rebuilding gives the same bytes. Regenerate with `make fixture`.
