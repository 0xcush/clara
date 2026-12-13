.PHONY: test lock

test:
	uv run --project . pytest tests -q
	uv run --project . --python 3.11 pytest tests -q

lock:
	uv lock --python 3.12
