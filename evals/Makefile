.PHONY: test lock fetch drift restore build check report fixture

SNAPSHOT_MANIFEST = sources/manifest.json

test:
	uv run --project . pytest tests -q

lock:
	uv lock --python 3.11

# Network: fetch and drift are the only targets that touch it.
fetch:
	uv run --project . python sources/fetch.py fetch --scope sources/scope_v0.json --manifest $(SNAPSHOT_MANIFEST) --out sources/snapshot

drift:
	uv run --project . python sources/fetch.py drift --manifest $(SNAPSHOT_MANIFEST)

# Network, read-only against the pin: rebuilds a missing snapshot, refusing any file whose hash moved.
restore:
	uv run --project . python sources/fetch.py restore --manifest $(SNAPSHOT_MANIFEST)

build:
	uv run --project . python bench/build.py --manifest $(SNAPSHOT_MANIFEST) --out bench/out/items.jsonl --parallel-out bench/out/parallel.jsonl --mask-out bench/out/mask.json

check:
	uv run --project . python bench/check_manifest.py --bench bench/out/items.jsonl --manifest $(SNAPSHOT_MANIFEST)
	uv run --project . python bench/check_manifest.py --bench bench/out/parallel.jsonl --manifest $(SNAPSHOT_MANIFEST)

report:
	uv run --project . python bench/report.py --manifest $(SNAPSHOT_MANIFEST) --out bench/out/REPORT.md

# Regenerates the committed test fixture (network for the fetch step).
fixture:
	uv run --project . python sources/fetch.py fetch --scope tests/fixtures/scope.json --manifest tests/fixtures/manifest.json --out tests/fixtures/snapshot
	uv run --project . python bench/build.py --manifest tests/fixtures/manifest.json --per-cell 2 --per-fact 2 --out tests/fixtures/items.jsonl --mask-out tests/fixtures/mask.json --skip-leak-gate
