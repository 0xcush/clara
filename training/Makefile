.PHONY: test lock fetch fetch-vdem restore bench-restore tokenizer templates futuros-registry build build-wb build-verticals build-qwen35 reform-v3 reform-v4

MANIFEST = sources/manifest.json
VDEM_MANIFEST = sources/vdem_manifest.json
# Futuros's metric registry, read only for the labels of the series both track (clara_train/registry.py).
FUTUROS_REGISTRY ?= $(HOME)/futuros/public/data/metrics/registry.json
BENCH_DIR = out/bench-src
# google/gemma-4-12B tokenizer.json at revision 1a2c772..., sha256 from the Hub's LFS record (clara_train/tokens.py).
TOKENIZER = out/gemma4-tokenizer.json
TOKENIZER_URL = https://huggingface.co/google/gemma-4-12B/resolve/1a2c7729392586f5ecddae8807ee2ef741eabb9a/tokenizer.json
TOKENIZER_SHA256 = 42cacba08980fc39bfe2c73cb8c4486b9d00f2f2671072c6cb9c45ee2c5cfaae
# google/gemma-4-E4B-it and -12B-it chat templates, tokenizer configs and tokenizers, pinned in the manifest.
GEMMA4_IT_MANIFEST = sources/gemma4_it.json
GEMMA4_IT = out/gemma4-it
# Qwen/Qwen3.5-9B chat template, tokenizer config and tokenizer, pinned in the manifest (clara_train/qwen35.py).
QWEN35_MANIFEST = sources/qwen35.json
QWEN35 = out/qwen35
# gov-sft-v2 as built at 5839cb0 (restored from the released checkpoint repository, data/gov-sft-v2/), and where gov-sft-v3 and v4 go.
V2_DIR = out/gov-sft-v2
V3_DIR = out/gov-sft-v3
V4_DIR = out/gov-sft-v4

test:
	uv run --project . --python 3.11 pytest -q tests

lock:
	uv lock --python 3.11

# Network: fetch, fetch-vdem, restore, bench-restore, tokenizer and templates are the only targets that touch it.
fetch:
	uv run --project . --python 3.11 python -m clara_train.fetch fetch --scope sources/scope_gov_v0.json --out sources/snapshot --manifest $(MANIFEST)

fetch-vdem:
	uv run --project . --python 3.11 python -m clara_train.fetch fetch-vdem --scope sources/scope_gov_v0.json --out sources/snapshot --manifest $(VDEM_MANIFEST)

restore:
	uv run --project . --python 3.11 python -m clara_train.fetch restore --manifest $(MANIFEST)
	uv run --project . --python 3.11 python -m clara_train.fetch restore --manifest $(VDEM_MANIFEST)

futuros-registry:
	uv run --project . --python 3.11 python -m clara_train.registry extract --futuros-registry $(FUTUROS_REGISTRY)

# The eval bench's pinned snapshot, restored beside a copy of its manifest (gitignored), for the leak gate.
bench-restore:
	mkdir -p $(BENCH_DIR) && cp ../evals/sources/manifest.json $(BENCH_DIR)/manifest.json
	uv run --project . --python 3.11 python -c "import sys; from pathlib import Path; from clara_evals.fetch import Fetcher, restore; sys.exit(1 if restore(Path('$(BENCH_DIR)/manifest.json'), Fetcher()) else 0)"

# For the datasheet's token report and the prompt-size test; both say "not measured" / skip without it.
tokenizer:
	mkdir -p out && curl -fsSL -o $(TOKENIZER).part $(TOKENIZER_URL)
	echo "$(TOKENIZER_SHA256)  $(TOKENIZER).part" | sha256sum -c - && mv $(TOKENIZER).part $(TOKENIZER)

# For gemma4-it (clara_train/gemma4.py) and qwen35-it (clara_train/qwen35.py): pinned chat templates into out/.
templates:
	uv run --project . --python 3.11 python -m clara_train.fetch templates --manifest $(GEMMA4_IT_MANIFEST) --out $(GEMMA4_IT)
	uv run --project . --python 3.11 python -m clara_train.fetch templates --manifest $(QWEN35_MANIFEST) --out $(QWEN35)

build:
	uv run --project . --python 3.11 python -m clara_train.build --manifest $(MANIFEST) --vdem-manifest $(VDEM_MANIFEST) --bench-manifest $(BENCH_DIR)/manifest.json --out out --datasheet DATASHEET.md --tokenizer $(TOKENIZER) --format json-tools/1,gemma4-it --templates $(GEMMA4_IT)

# The CC BY-only variant: World Bank series alone, no share-alike licence on the output.
build-wb:
	uv run --project . --python 3.11 python -m clara_train.build --sources wb --manifest $(MANIFEST) --bench-manifest $(BENCH_DIR)/manifest.json --out out-wb --tokenizer $(TOKENIZER)

# Budget plus the appraisal and fiscal verticals (--verticals): their tools and families, into out/verticals/.
# DATASHEET.md stays the default build's; the realized mix is printed to stderr.
build-verticals:
	uv run --project . --python 3.11 python -m clara_train.build --verticals appraisal,fiscal --manifest $(MANIFEST) --vdem-manifest $(VDEM_MANIFEST) --bench-manifest $(BENCH_DIR)/manifest.json --out out/verticals --tokenizer $(TOKENIZER) --format json-tools/1,gemma4-it --templates $(GEMMA4_IT)

# Qwen3.5-9B SFT rows with the appraisal and fiscal verticals. Pinned templates stay in out/qwen35/;
# the rows go to out/qwen35-sft/ so they do not sit on those files. DATASHEET.md stays the default build's.
build-qwen35:
	uv run --project . --python 3.11 python -m clara_train.build --verticals appraisal,fiscal --manifest $(MANIFEST) --vdem-manifest $(VDEM_MANIFEST) --bench-manifest $(BENCH_DIR)/manifest.json --out out/qwen35-sft --tokenizer $(TOKENIZER) --format json-tools/1,qwen35-it --qwen-templates $(QWEN35)

# gov-sft-v3: gov-sft-v2's own items with the appraise_projects calls and declaration in the flows form (APPRAISAL.md).
# Formats and native declarations default to those V2_DIR holds; the templates must be the ones v2 was rendered with.
reform-v3:
	uv run --project . --python 3.11 python -m clara_train.reform --in $(V2_DIR) --out $(V3_DIR) --appraisal-form flows --templates $(GEMMA4_IT) --qwen-templates $(QWEN35)

# gov-sft-v4: gov-sft-v3's items with the fiscal_scenarios calls and declaration in the unit-named form (FISCAL.md).
# The appraisal calls and every other item stay v3's; the templates must be the ones v3 was rendered with.
reform-v4:
	uv run --project . --python 3.11 python -m clara_train.reform --in $(V3_DIR) --out $(V4_DIR) --fiscal-form units --templates $(GEMMA4_IT) --qwen-templates $(QWEN35)
