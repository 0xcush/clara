# Contributing

Each package has its own `pyproject.toml` and `uv.lock`. Use [uv](https://docs.astral.sh/uv/) and never the
system Python. Run each command from the package directory, as its Makefile does (`make test` in core, receipts,
evals, training, and fhe). The same commands run in CI.

## Tests

| Package | Directory | Command |
| --- | --- | --- |
| core | `core` | `uv run --project . --python 3.12 pytest tests -q` |
| receipts | `receipts` | `uv run --project . --python 3.12 pytest tests -q` and again with `--python 3.11` |
| evals | `evals` | `uv run --project . --python 3.12 pytest tests -q` |
| training | `training` | `uv run --project . --python 3.11 pytest -q tests` |
| fhe | `fhe` | `uv run --project . --python 3.11 pytest tests -q` |
| mpc/twopc | repository root | `uv run --project mpc/twopc --python 3.11 pytest -q mpc/twopc/tests` |
| bella (CPU contract tests) | `bella` | `uv run --project . --python 3.11 pytest -q -m contract` |
| paper | `paper` | `uv run --python 3.12 python check.py structure` |

Some suites depend on the platform. The core HiGHS platform tests and the torch tests in training pass on
Linux x86_64. The `bella` lock file is Linux-only. GPU-only suites are not part of CI.

## Style

- Keep changes small and focused. A test change accompanies every behaviour change.
- Name tests for the behaviour they check (`test_age_structure_checked`), not for the change that added them.
- Write comments to explain a non-obvious reason, not to narrate history.
- Prose is short and concrete. No marketing adjectives.
- Do not commit secrets, private keys, `.env` files, or age identities.
- Do not change pinned hashes, versions, or published numbers without updating their source and the paper.
