# Clara

Clara is a reference system for auditable public and investment decisions in Latin America. A small open model
(Qwen3.5-9B with a LoRA adapter) writes no figure of its own: it plans typed tool calls over a content-addressed
snapshot of open World Bank and V-Dem data and cites what the calls returned. Budget allocations, project appraisals
and fiscal and policy simulations come from a deterministic core that solves LP/MILP and returns an optimality
certificate, which an independent checker verifies in exact rational arithmetic. Every answer can carry a signed receipt (Ed25519, DSSE)
that binds the question, the cited sources (an RFC 9162 Merkle snapshot), the model and adapter, the code commit
and the core's inputs, outputs and certificates; a verifier that shares no code with the producer checks it. The
repository also holds the governance training and evaluation code, encrypted (CKKS) and two-party inference
experiments, and the job scripts used to train on the RedCLARA / CEDIA BELLA II A100 testbed.

Paper: [A Small Open Model for Public and Investment Decisions in Latin America: Cited, Auditable Answers over a Certified Deterministic Core](https://www.ladp.io/papers/a-small-open-model-for-public-decisions.pdf)
(Marcus Alburez, 2026).

## Headline results

From the paper: on 300 held-out items the adapter reached **0.880** strict accuracy, 95% interval
[0.840, 0.917], against **0.597** for its base model given nine examples. With the same tools and examples,
**Claude Opus** and **Grok 4.7** scored **0.893** and **0.857**. The interval of each paired difference included
zero, so the test detected no difference and does not establish equivalence.

## Models and data

| What | Where |
|---|---|
| Ten LoRA adapters (Qwen3.5-9B and 4B, Gemma 4 E4B and 12B) with model cards | [`kux42/clara`](https://huggingface.co/kux42/clara) |
| Governance benchmark gov-sft v1 to v4 (train and three held-out splits, sha256 per file) | [`kux42/clara-gov-sft`](https://huggingface.co/datasets/kux42/clara-gov-sft) |

The job configs in `bella/jobs/` record the testbed runs. They pin the item files by sha256, so the public benchmark
files can be checked against them directly. The encrypted run checkpoints and the data snapshot they also refer to are
kept in a private checkpoint repository, whose name appears in the configs as `futuros/clara`; the public adapters are
the decrypted weights.

## Verify a receipt in three commands

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/0xcush/clara && cd clara
cd examples/receipts/budget-lp
uv run --project ../../../receipts python -m clara_receipts_verify receipt.json \
    --pubkey ../example-pubkey.pem --snapshot manifest.json \
    --artefact question=question.txt --artefact answer=answer.txt \
    --artefact weights=model-weights-placeholder.txt \
    --artefact 'core[0].input=core-input.json' --artefact 'core[0].output=core-output.json' \
    --artefact 'core[0].certificate=core-certificate.json' --require-artefacts
```

The verifier prints every check as JSON and exits 0 only if all of them hold. Change one byte of
`core-output.json` and it exits 1. The example is a real solve of `core/tests/fixtures/budget_small.json`, signed
with a key made for this example (only its public key is in the repository); its model field binds a stated
placeholder file instead of weights, because the example shows the format, not a model answer. `examples/make_examples.py` regenerates it
with your own key.

## Run the tests

Each component is its own uv project:

```bash
uv run --project core pytest core/tests -q
uv run --project receipts pytest receipts/tests -q
uv run --project evals pytest evals/tests -q
uv run --project training --python 3.11 pytest training/tests -q
uv run --project fhe --python 3.11 pytest fhe/tests -q
uv run --project mpc/twopc --python 3.11 pytest mpc/twopc/tests -q
uv run --project bella --python 3.11 pytest bella/tests -q
```

The GPU jobs in `bella/` run on an A100; their tests run on CPU.

## Layout

| Path | What it is |
|---|---|
| [`core/`](core/) | Deterministic core: LP/MILP budget allocation with certificates and an exact checker, appraisal (NPV, BCR, IRR), microsimulation, canonical JSON (RFC 8785) |
| [`receipts/`](receipts/) | Receipt producer (`clara_receipts`) and the independent verifier (`receipts/verify`), Merkle snapshots, JSON schemas. Also published on its own as [clara-receipts](https://github.com/0xcush/clara-receipts) |
| [`training/`](training/) | Governance dataset builders (World Bank WDI/WGI, V-Dem), SFT and GRPO code, reward and leak filters |
| [`evals/`](evals/) | Agent evaluation harness, cited-accuracy bench, paired bootstrap tables, receipt overhead |
| [`bella/`](bella/) | Job scripts for the A100 testbed: launcher, bundle gate, encrypted checkpoints and outputs, job configs |
| [`fhe/`](fhe/) | CKKS encrypted aggregates and encrypted inference |
| [`mpc/`](mpc/) | Two-party inference and the FlashProve port to sm_80 |
| [`paper/`](paper/) | LaTeX sources, figures and the number checks |
| [`examples/`](examples/) | Signed example receipt with all its inputs |

## Licence

Code is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). The governance benchmark files and the adapters are
CC BY-SA 4.0 because they derive from V-Dem (Coppedge et al. 2026, doi:10.23696/vdemds26); World Bank data is
CC BY 4.0. See [`training/DATASHEET.md`](training/DATASHEET.md).

## Acknowledgements

Training and evaluation ran on the BELLA II AI testbed of RedCLARA and CEDIA.
