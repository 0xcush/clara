.PHONY: test lock reqs bench bench-infer

test:
	uv run --project . pytest tests -q

lock:
	uv lock --python 3.11

# Run from the repo root so the header uv writes matches tests/test_export.py.
reqs:
	cd .. && uv export --project fhe --frozen --no-dev --group node --no-emit-project --python 3.11 > fhe/requirements-bella.txt

bench:
	uv run --project . python bench.py --quick --out ../runs/fhe-agg-bench

bench-infer:
	uv run --project . python bench_infer.py --quick --out ../runs/fhe-infer-bench
