# bella

Job scripts for the RedCLARA/CEDIA BELLA II testbed: rebuild the session lib, probe the GPU, run a
resumable LoRA smoke test (Qwen/Qwen2.5-0.5B, Apache-2.0, on databricks/databricks-dolly-15k,
CC BY-SA 3.0; both pinned by revision in `lora_smoke.py`), and write a report. Everything a job
produces is age-encrypted on the node and decrypted only on the operator host.

Everything in this directory is uploaded to a machine platform staff can read and whose work folder
is pushed to the testbed's remote store. Only open-licensed or synthetic content belongs here (data rule 1).
`RUN_CONTRACT.md` lists the testbed constraints and the test enforcing each; `THREAT_MODEL.md` says
what the encryption does and does not protect.

The code refers to the project's data rules by number. Rule 1: only open-licensed or synthetic content goes to the
testbed. Rule 2: data and model outputs are used only under their licences (for example the outputs of an
open-weights teacher that a job runs itself). Rule 4: the private set of real questions never goes to the testbed.
Rule 6: everything a job writes is encrypted at rest.

## Before upload (locally)

```
uv run --project bella python bella/manifest.py check     # must exit 0
uv run --project bella python bella/manifest.py list      # path, size, sha256 of every file
uv run --project bella bash bella/run.sh all --dry-run    # CPU drill, throwaway keys, a kill and resume
uv run --project bella python bella/manifest.py bundle /tmp/bella.tar.gz
```

Upload `bella.tar.gz`, not the directory: it holds exactly the checked files plus `BUNDLE.json`.
`keys/recipient.txt` holds the operator recipient; `manifest.py check` refuses to cut a bundle without a
valid one, or with any private key material, and `run.sh` exits 8 on a bundle whose recipient is
the placeholder. Per job, see "Key entry".

## In a testbed session

Run everything from notebook cells, never `nohup` or `tmux`: the 45-min idle cull counts those as
idle. Every long step prints a heartbeat line at least every 60 s. Upload `bella.tar.gz` and
`bella-launcher.ipynb` to `~/proyectos/<project>/`; the launcher's one cell does steps 1, 3 and 4,
in the order: unpack, bundle check, secrets blob (exit 5 on a malformed one), session lib, run. The
cell names its job (`BELLA_JOB = "lora-gemma-2-2b-dolly"`) and prompts for nothing: the testbed's
JupyterLab runs cells without stdin. The home's `.gitignore` must ignore `.cache/` (env.sh refuses a
synced cache).

1. The launcher cell, when `bella.tar.gz` sits next to it: records the tarball's sha256 in
   `~/.cache/clara/bundle.sha256`, removes `/tmp/clara-<uid>/bella`, extracts the tarball there (local disk,
   outside the synced tree, beside the session venv; `BELLA_VENV_ROOT` moves both) and deletes it (left there it
   would be pushed, and preflight exits 6). The bundle runs from local disk because the network-mounted home is slow on small
   files (a testbed launch: the contract suite did not finish in 1 h 55 min there). `/tmp/clara-<uid>` must be this
   user's own 0700 dir, as env.sh holds it for the venv, or the cell refuses before extracting
   (`(refuse:bundle-place)`). A rerun without the tarball reuses the unpacked bundle. Every launch then runs `gate.py verify-bundle` on it with the kernel's
   interpreter and prints `launch: bundle sha256 <hex> verified`, the uploaded tarball's sha256, to compare
   with the READY post. A bundle that differs from its BUNDLE.json, or no record, exits 3 with one line: Stop,
   and upload a fresh bundle in a new session; nothing re-extracts. launch.py rebuilds the session lib when
   it is missing (every session; Python 3.11, wheels only, 900 s budget); by hand:
   ```
   !bash /tmp/clara-$(id -u)/bella/session_setup.sh    # or --wheelhouse URL_OR_DIR if PyPI is slow
   ```
2. Turn the code assistant off for the session (see "Code assistants").
3. Paste the secrets blob in the box under the cell, Submit, and run the cell again (see "Key entry").
4. The image interpreter needs no step. While `image.toml` has `python = ""`, run.sh resolves it at
   start (the session venv's base, then `candidates`; each must report the pinned series, sit
   outside $HOME and the temp dirs, and be root-owned with no writable dir above it), prints
   `run: image interpreter PATH (REALPATH), Python X.Y.Z, resolved` and writes the same into the
   encrypted run record: trust on first use (heuristic). No candidate matching exits 5; that is a
   first-session finding, recorded. A resume on another interpreter than the job's record names
   exits 9; earlier encrypted state with no such record (the record deleted) exits 10. The observed path is then committed to `image.toml` on the operator host in a reviewed change;
   from then on only that path is tried (`recorded`), with the existing checks and not yet the
   ownership check. run.sh checks the bundle, the session venv and the node
   with that interpreter, never with the venv's own. To see what the GPU variables hold:
   ```
   !echo "$CUDA_VISIBLE_DEVICES|$NVIDIA_VISIBLE_DEVICES|$LD_LIBRARY_PATH"; ldconfig -p | grep -c libcuda
   ```
   A real run keeps the two device lists (indices or UUIDs only) and keeps `LD_LIBRARY_PATH` only
   if every entry resolves to a system GPU library dir (`_bella_gpu_libs` in run.sh, plus
   `/usr/local/cuda-12*/{lib64,compat}`); anything else exits 3 naming the entry. If the count is 0
   and libcuda sits only in a dir `LD_LIBRARY_PATH` names that is not on that list, stop and send
   the path to the maintainer: the list changes in run.sh with review, never by widening it on the node.
   Then run the launcher cell. It calls, in the kernel (so the sealed blob is opened in kernel memory with a key only
   this kernel holds):
   ```
   launch.main(["lora", "--secrets", "--setup", "--assistant-disabled-confirmed", "--config", _config,
                "--max-minutes", "40"], sealed=BELLA_SEALED)
   ```
   Real runs start only through `launch.py`, never `bash run.sh` by hand: launch.py hands bash an
   environment built from run.sh's keep list, while a hand-started bash imports exported functions
   (one named `builtin`, `exec` or `set` included) before run.sh's first line, and no check inside
   run.sh can then be relied on (RUN_CONTRACT.md).
   Before any key entry, run 1 runs `a100_check.py` (the image's packages, tokenless network reach, disk, driver,
   GPU, memory, one bf16 step; 120 s at most) and checks the session's time left against the rerun margin; any
   refusal is one `(refuse:<tag>)` cell line and exit 5 with nothing sealed (TESTBED.md step 12).
   `launch.py` runs `run.sh`, which checks the session interpreter, the bundle against BUNDLE.json,
   the keys, the assistant, the contract suite (`pytest -m contract` on CPU, including the dry-run
   drills), `node_check.py` and `preflight.py`, then runs `bench`, `lora`, `report`. `lora` stops
   after `--max-minutes` (default 40) with exit 75: run the same cell again to continue. After a
   killed session, run the same cell again.
5. Before the session ends: clear the sealed paste out of `BELLA_SEALED` (back to empty, as shipped), clear the
   launcher cell's output (Edit, Clear All Outputs) and save, so the push carries the launcher as shipped (preflight
   without `--live` refuses a filled slot or any output, in the launcher and in its checkpoint). Then
   `!/tmp/clara-$(id -u)/venv/bin/python -B /tmp/clara-$(id -u)/bella/preflight.py` must report 0 problems.
   Under the synced home it admits only age files, the launcher, the bundle's
   own files at their BUNDLE.json hashes, the home's `.gitignore` and JupyterLab's
   checkpoint of the launcher, held to the same check. Under `--live` (run.sh's checks before and after a run) the launcher may hold
   what the running cell writes: progress lines, launch.py's panel display, exactly the
   bundle's `launch_panel.js` with only its kernel id filled in and a fixed text, and a `BELLA_SEALED` slot holding
   one age-armored file (never a clear blob), and fails when the image's cryptography 50.x does not load. Saved
   widget state is
   refused either way. In a kernel launch.py prints only progress lines as cell output; everything else
   goes to the panel's log (last 2,000 lines), sent over a kernel comm, which lives in kernel and
   browser memory and is never saved.

`run.sh` wipes `/dev/shm/clara-<job>/`, including `job.key`, every time it exits; enter the key
again before the next run. A hard kill (SIGKILL, OOM, node crash) skips the wipe: tmpfs contents
stay until the node clears them.

## Jobs

Two job configs (`jobs/`): `lora-gemma-2-2b-dolly` and `lora-gemma-4-12b-dolly` (google/gemma-4-12B,
Apache-2.0, same data and LoRA), both on the 16 GB preset with the A100 (the custom 32 GB + GPU profile failed to start
3 of 3 times on 2026-11-08). The 12B weight file loads mmapped straight to the GPU; the node's cgroup charges the
download's page cache to the job, so `lora.py` downloads over plain HTTP (hf_xet off) and drops the cache of the
model's blobs every 10 s. The 12B job runs its whole epoch in one 270-min launch (a session cannot resume another's
run; a checkpoint every 10 min bounds what a kill loses). `lora.py` refuses a job that does not fit before any
download (memory gate, exit 2, `refuse:memory`); `RUN_CONTRACT.md` "Jobs and host presets" has the figures.

Two governance SFT jobs, `sft-gemma-4-e4b-gov` (google/gemma-4-E4B-it, the model to ship) and `sft-gemma-4-12b-gov`
(google/gemma-4-12B-it, the reference), both Apache-2.0 and ungated, train LoRA on the language model only over
training/'s governance set rendered in each model's chat template (`[data] format = "gemma4-it-spans"`), with the loss
on the assistant tool calls and answers only. The data is open (World Bank CC BY-4.0, V-Dem v16 CC BY-SA-4.0) and
built by our own code; the adapter's labels carry CC-BY-SA-4.0 when it trained on V-Dem items. Each runs one 270-min
launch on the 16 GB preset with the A100. Neither runs until the maintainer has uploaded the pinned build, filled
the `TODO-maintainer` data fields and made the job's key (`RUN_CONTRACT.md` "Governance SFT jobs").

One eval job, `eval-gemma-4-e4b-gov` (`eval_job.py`, reached through the lora stage: `lora_smoke.py` hands it any
config with an `[eval]` section), runs the agent harness of evals/agent/ on the E4B base and on the base with the SFT
adapter over training/'s held-out splits: closed-book, with tools, and with tools and the adapter. The harness travels
in the bundle as `evalpack/`, copied at cut time from the same commit (`manifest.py`, `EVALPACK_SOURCES`) and held to
BUNDLE.json's `evalpack` record by gate.py on every run. Its outputs are age files under `$CLARA_OUT/lora/<job>/`
(`RUN_CONTRACT.md` "Eval job").

### Integer-replay fidelity

On the operator host, after a `fidelity-gemma-4-*` run is decrypted (`record.json`, `rows.jsonl`, `summary.json`, and
`transcript-<phase>.jsonl` for each width), `python3 bella/tools/fidelity_check.py DIR` recomputes every rate in
`summary.json` from the non-skipped rows: overall, on prompt positions, on reply positions (`t >= n_prompt - 1`,
the last prompt token predicts the first reply token), and with the calibration ids left out, bucketed at margins
0, 0.1, 0.5, 1, 2 and above. Integers must match and each rate must equal its disagreements over its positions.
Each phase's commitment and the determinism probe are held to `record.json`; saturation, activations and saturated
sites are held to the phase transcript when that file is present. The tool prints one line per phase (positions,
disagree, rate, reply rate, saturated, the commitment's first 12 hex digits) and `fidelity_check: ok`, or the
findings and exit 1. A probe with `identical` false is a finding. `--items SPLIT_FILE...` names the held-out split
files: every row id must occur in them under the same split. `--json PATH` writes the same result. Standard library
only; it does not decrypt.

### Qwen3.5-9B

`sft-qwen3-5-9b-gov` and `eval-qwen3-5-9b-gov` run the E4B pair's recipe on `Qwen/Qwen3.5-9B` at
`c202236235762e1c871ad0ccb60c8ee5ba337b9a` (Apache-2.0, ungated, no use policy beyond the licence), the base preferred
for government deployments since 2026-11-14 (Gemma's use policy section 3.4 bars automated decisions in finance and
social welfare). Data: `[data] format = "qwen35-it-spans"`, training/'s set rendered by `clara_train/qwen35.py`
(format `qwen35-it`); eval: `[eval] format = "qwen35-it"`, template key `qwen3.5-9b`. The spans loader is the same for
both formats: text, character spans and the tokenizer's offsets, with a BOS put in front only when the tokenizer has
one (Qwen's `tokenizer_config.json` at the pin has `bos_token` null and `add_bos_token` false). The eval job loads the
template from the model's own files, held to `training/sources/qwen35.json`, and generation stops on `<|im_end|>`
(the template's turn end, added-token id 248046) as well as the model's eos, `<|endoftext|>` (248044): the harness's
`HF(stop_tokens=Qwen35.STOPS)`. A harness without `agent.formats.Qwen35` and `HF` stop_tokens refuses the format
before the model is fetched. The SFT job's `[data]` is pinned to gov-sft-v2 (built 2026-11-14 from training/ at
5839cb0, `--max-items 5000 --seed 20261107 --verticals appraisal,fiscal`; `futuros/clara` at 3ad7a558,
`data/gov-sft-v2/train.qwen35-it.jsonl` and `dev.qwen35-it.jsonl`). The eval job's held-out splits and shot pool are
that build's json-tools/1 files, pinned by the maintainer on 2026-11-15 at `futuros/clara` revision
`57f84fd55e5e95587bf12ab0f76c639a793f432d` (same bytes as the local build, seed 20261107). `[adapter] step` and
`sha256` stay `PIN-BY-MAINTAINER` until that SFT run records its final checkpoint; the job refuses those two keys
by name (exit 2). `keys/jobs/sft-qwen3-5-9b-gov.recipient` is committed, and `eval-qwen3-5-9b-gov.recipient` repeats
its line.

Text-only load. The hub checkpoint is `Qwen3_5ForConditionalGeneration` (four shards, 19,306,216,416 B of tensors:
`model.language_model.*`, `model.visual.*`, `mtp.*`, `lm_head`). Under transformers 5.19, `AutoModelForCausalLM` on
its `qwen3_5` config builds `Qwen3_5ForCausalLM` on the text config (`modeling_auto.py`: `("qwen3_5",
"Qwen3_5ForCausalLM")  # VLM compatibility`; `auto_factory.py` swaps in `get_text_config()` when the class's
config is the text config), maps `model.language_model.*` to `model.*` (`conversion_mapping.py`, `"qwen3_5_text":
PrefixChange(prefix_to_remove="language_model")`), and skips `^model.visual.*` and `^mtp.*`
(`_keys_to_ignore_on_load_unexpected`). `lora.load_model` needs no change. The text model is 8,953,803,264 parameters,
17,907,606,528 B in bf16 (`lora.meta_counts` on the pinned `config.json`); the 1,398,609,888 B (1.30 GiB) of vision
tower and MTP head are downloaded with the shards but never reach the GPU. `tests/test_qwen35_jobs.py` saves a tiny
random `Qwen3_5ForConditionalGeneration` and checks that `lora.load_model` reads back exactly its language-model
tensors and no visual one.

LoRA targets, read from `modeling_qwen3_5.py`. Every layer has an MLP: `gate_proj`, `up_proj`, `down_proj`. The 8
full-attention layers (`Qwen3_5Attention`): `q_proj` (4096 -> 8192: the query and its output gate,
`attn_output_gate`), `k_proj`, `v_proj` (4096 -> 1024), `o_proj`. The 24 linear-attention layers
(`Qwen3_5GatedDeltaNet`): `in_proj_qkv` (4096 -> 8192), `in_proj_z` (the output gate, 4096 -> 4096), `in_proj_b`,
`in_proj_a` (4096 -> 32, beta and decay per value head) and `out_proj`; `conv1d` is a depthwise `Conv1d`. The job
targets the MLP, the four attention projections and `in_proj_qkv`, `in_proj_z`, `out_proj`, under `model.layers`;
`in_proj_a` and `in_proj_b` are left out (a rank-16 update of a 32-row matrix is most of the matrix). r 16:
40,108,032 LoRA parameters (3,932,160 in the attention layers, 11,010,048 in the linear-attention mixers, 25,165,824
in the MLPs).

Kernels. transformers binds the Gated DeltaNet kernels when it imports the modeling file
(`integrations/hub_kernels.py`, `use_kernel_func_from_hub_with_fallback`): `fla` (flash-linear-attention) for
`chunk_gated_delta_rule` and `fused_recurrent_gated_delta_rule`, `causal_conv1d` for the convolution, else its torch
reference code, which its own warning calls "correct but much slower" (more than an order of magnitude for
`chunk_gated_delta_rule` on an H100, per the comment beside it). Neither installs here:
- `causal-conv1d` 1.7.0 is an sdist only on PyPI (no wheel); building it needs nvcc.
- `flash-linear-attention` 0.6.0 and `fla-core` 0.6.0 are pure-Python wheels, but their kernels are Triton (`fla-core`
  requires `triton>=3.3`; torch 2.11 on Linux pins `triton==3.6.0`). Triton 3.6 compiles its CUDA driver and kernel
  launcher stubs with a host C compiler at first use (`triton/runtime/build.py`, `_build`: `CC`, else `gcc` or
  `clang` on PATH, else `RuntimeError: Failed to find C compiler`). The node has no gcc (measured on the node),
  so the first linear-attention forward would fail.
So `requirements-bella.txt` does not change and the Qwen jobs run the torch reference path; `lora.py` prints which
path a model with linear-attention layers is on (`lora: linear-attention layers on ...`). A compiler shipped as a
wheel (`CC` pointed at one) or transformers' hub kernels (`kernels`, prebuilt binaries fetched at run time) are
the ways out; neither is tried or pinned. Throughput on the torch path is not measured: the first chunk's tok/s sets
the epoch's chunk count.

Length: `max_seq_len` is 5,248, not the E4B job's 3,584. gov-sft-v2's longest train item is 5,141 Qwen3.5-9B tokens
(p99 4,148; `data/gov-sft-v2/DATASHEET.md`), and at 3,584 the job would drop every memo item, 133 of 195 fiscal,
85 of 205 appraisal and 27 of 254 budget. Memory, `lora.memory_estimate` at micro-batch 1, 5,248 tokens, gradient
checkpointing, loss in 1,024-token chunks: weights 16.68 GiB, LoRA and AdamW 0.60, logits 2.37, checkpointed layer
inputs 1.28, the live recomputed layer 4.24 (eager attention scores 3.28 of it): 25.17 GiB. The torch Gated DeltaNet
path adds about 1.0 GiB in its recomputed layer (fp32 copies of q, k, v and their products at 82 MiB each, and
164 MiB of per-chunk states kept for backward), and the CUDA context about 0.5 GiB: about 26.6 GiB of the
A100-40GB's 39.4 GiB less the gate's 2 GiB, 10.8 GiB to spare. The arithmetic is in `jobs/sft-qwen3-5-9b-gov.toml`.

The preflight sizes both jobs from `a100_check.py`'s `Qwen/Qwen3.5-9B` entries: `MODEL_CONFIGS` from the pinned
`config.json`, `RECORDED_PARAMS` from `lora.meta_counts` (8,953,803,264 parameters, 2,506,752 LoRA parameters per unit
of rank on the job's ten targets) and `MODEL_BYTES` 19,306,216,416 (the index's `total_size`). The evalpack carries
`training/sources/qwen35.json` beside `gemma4_it.json` (`manifest.py`, `EVALPACK_SOURCES`); an evalpack without it
refuses `qwen35-it` by name.

### Teacher trajectories

`teacher_job.py` with `jobs/teacher-qwen35-27b-gov.toml` distils from Qwen3.5-27B on the A100: the teacher runs the
eval's agent loop (`agent.loop.run_item`, imported from the evalpack) on training/'s train-split prompts, its tool
calls run on the reward's executor over the pinned snapshot, and a trajectory is kept only when `agent.scoring.score`
gives total 1.0 and accuracy 1 and its outcome, with its reason for abstain and clarify items, is the item's
`expect`. Kept trajectories leave as training items in `train.jsonl`'s schema with `source` `teacher` and the
teacher's repo and revision in `provenance` (`kept.jsonl.age`), with `summary.json.age` beside them (kept/total per
family, drop reasons, tokens/s, the sha256 of each kept trajectory).

Data rule 2 allows this data: the teacher is Apache-2.0 open weights that the job runs itself, never a
subscription model. Licence at the pins: `https://huggingface.co/Qwen/Qwen3.5-27B-GPTQ-Int4/blob/8f0c09f227ae570e79617c6d9172b59df9c16081/LICENSE`
and `https://huggingface.co/Qwen/Qwen3.5-27B/blob/fc05daec18b0a78c049392ed2e771dde82bdf654/LICENSE` (the same
Apache 2.0 text; card `license: apache-2.0`, ungated). Neither the licence nor the card has a sentence
on training another model on the outputs. The kept rows carry their prompt rows' licences (CC-BY-4.0,
CC-BY-SA-4.0).

Loading, chosen by a probe at job start and recorded with its evidence: (1) `gptq`, `Qwen/Qwen3.5-27B-GPTQ-Int4`
through transformers' GPTQ quantizer, which needs `optimum` >= 1.24.0 and `gptqmodel` >= 1.4.3; (2) `bnb-nf4`,
`Qwen/Qwen3.5-27B` in bf16 quantized to NF4 at load (double quantization, bf16 compute), which needs `bitsandbytes`
>= 0.46.1; (3) refuse, exit 5 `(refuse:teacher-loader)`, before any download. vllm is never tried: it pins its own
torch. As of 2026-11-15 path 1 cannot install on the node: none of gptqmodel's 68 PyPI releases ships a wheel (it
builds CUDA kernels from its sdist, and 7.10.0 requires torch >= 2.14.1 and transformers >= 5.20.2), and the node has
no compiler. `optimum` 2.3.0 is a pure-Python wheel. Path 2 is the node's, with `bitsandbytes` 0.50.2: the
`py3-none-manylinux_2_24_x86_64` wheel (sha256 `55348a9a...ec283`). It declares `torch<3,>=2.4`, `numpy>=1.17` and
`packaging>=20.9`, all met by the image, and `install.py` installs with `--no-deps`, so pip would never touch the
image's torch. The wheel carries one native library per CUDA runtime (`libbitsandbytes_cuda118` to `cuda132`) and
loads the one `torch.version.cuda` names: under torch 2.11+cu128 that is `libbitsandbytes_cuda128.so`, whose only
CUDA dependencies are the 12.x sonames `libcudart.so.12`, `libcublas.so.12` and `libcublasLt.so.12` (the ones torch
has already loaded) and which holds an sm_80 (A100) cubin (derived: its EM_CUDA ELF headers), so it loads on CUDA
12.x. It has not been imported on the node yet. `requirements-bella.txt` locks it, and `pyproject.toml` and `uv.lock`
carry the same pin (the re-lock left torch unchanged), so the CPU tests run the version the node installs. Both paths share the 9B's template pin: the 27B repos' `chat_template.jinja`, `tokenizer_config.json` and
`tokenizer.json` have the 9B's sha256.

Memory at batch 1 and 12,288 tokens (the arithmetic is in the config): gptq 33.40 GiB (int4 MLPs, every attention
and Gated DeltaNet layer bf16: 26.51 GiB of weights), bnb-nf4 23.33 GiB (16.44 GiB of weights), each with a 0.75 GiB
KV cache, 0.14 GiB of linear-attention state, 5 GiB of prefill activations and 1 GiB of context. The job refuses a
path whose estimate exceeds the GPU less 2 GiB.

`bash run.sh lora --config jobs/teacher-qwen35-27b-gov.toml` runs the job: `lora_smoke.py` hands a `[teacher]`
config to `teacher_job.main` as it hands `[eval]` and `[fidelity]` configs to theirs, inside run.sh's gate, stage
token, heartbeat and seal; the job takes run.sh's lora arguments (`--kill-at-step` is `--kill-after-prompts`,
`--dry-steps` is refused by name). `[prompts]` is pinned to gov-sft-v2's `train.jsonl`. The job recipient is
`keys/jobs/teacher-qwen35-27b-gov.recipient`; another identity is refused before any download. The dry run checks the rest: `python bella/teacher_job.py --config jobs/teacher-qwen35-27b-gov.toml
--dry-run --out DIR` samples a tiny random Qwen3.5 (keeps nothing), `--dry-backend oracle` replays each prompt's own
gold turns through the same loop (keeps one row per prompt). `tests/test_teacher_job.py` runs both, a kill and resume,
and opens the sealed `kept.jsonl` with the operator identity through `pack.py`, and one dry `run.sh lora --config` run.

### LoRA sweep

`sweep-qwen35-gov` (`sweep_job.py`) runs many short LoRA experiments in one attended A100 session and ranks them on
one held-out score, so the 9B run starts from the winners. The base is `Qwen/Qwen3.5-4B` at
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (Apache-2.0, ungated; card https://huggingface.co/Qwen/Qwen3.5-4B), the
smallest Qwen3.5 instruct checkpoint whose `chat_template.jinja`, `tokenizer_config.json` and `tokenizer.json` are
the 9B's pinned files byte for byte, so the 9B job's `qwen35-it` rows and template key apply unchanged. The 0.8B and 2B
share the tokenizer but not the template. The data are the 9B SFT job's gov-sft-v2 pins.

A sweep config is a whole lora.py config (the shared recipe) plus `[sweep]`, `[items]`, `[snapshot]` and `[eval]`.
Each `[[sweep.run]]` row has an `id` and may set `lr`, `r`, `alpha`, `epochs`, `max_seq_len` and `family_weights`.
Per run:
- training is `lora.run_job` itself, with the SFT job's memory gate, checkpoints, resume, SIGTERM and chunk handling,
  under `$CLARA_OUT/lora/sweep-qwen35-gov/runs/<id>/` and the hub's `runs/sweep-qwen35-gov-<id>/`;
- its train rows are the pinned file resampled. Rows are drawn with replacement, each row's odds being its family's
  weight (1 when the row leaves the family unnamed, 0 drops it). The draw is seeded by `[sweep] seed`, and it stops
  once the rows hold `[sweep] tokens` input tokens, rounded up to whole optimizer steps. Every run therefore costs the
  same compute, and runs with the same weights train on the same rows;
- the dev loss is lora.py's, on the whole dev file, before and after training, and the same forward pass gives
  each family's token-weighted loss (`train.micro_batch` is held to 1, so every pass is one row of one family). The
  "before" pass is the base model's (an untrained adapter adds zero) and the same for every run on the same dev
  rows: the first run computes it, the encrypted sweep record keeps it (`base_dev_loss`), and every later run and
  resumed session reuses it;
- scoring is eval_job's generation and the harness's scripted scoring (tools, zero-shot, greedy), on `[items]
  per_family` items of each family of training/'s json-tools/1 dev split. They are fixed by
  `sha256("<sample_seed>:dev:<id>")`, and the run's final checkpoint is merged into the base.

Launch (the job recipient is `keys/jobs/sweep-qwen35-gov.recipient`; another identity is refused before any download):

    bash bella/run.sh lora --config bella/jobs/sweep-qwen35-gov.toml --max-minutes 450 --assistant-disabled-confirmed

`run.sh lora` reaches the sweep only once `lora_smoke.py` hands a `[sweep]` config to `sweep_job.main` (as it does
`[eval]` configs to eval_job.py) and `a100_check.py` sizes `Qwen/Qwen3.5-4B`. Until then lora.py refuses the
config (`unknown section [sweep]`, exit 2).

Resuming. The sweep's record (`record.json.age`, uploaded to `runs/sweep-qwen35-gov/`) marks each run `trained`, then
`done`. Rerun the same command in a new session:
- done runs are skipped;
- a trained run is scored from its final checkpoint, held to its recorded sha256, without training again;
- scoring restarts after the last row in `scored-<id>.jsonl.age` when that file matches the record;
- an unfinished run goes back to `lora.run_job`, which resumes it from its newest checkpoint.

A run trained under an edited row refuses the job (`refuse:lora-fingerprint`). So do rows scored on another item set
or harness. Move the output dir aside to start over.

Results. `results.json.age` in the job's output dir, rewritten after every run and uploaded beside the record, holds
per run:
- its knobs and family weights, the draw (rows, steps, input and trained tokens, rows per family);
- dev loss before and after, overall and per family, and their macro means over families;
- accuracy and every reward component overall and per family, with bootstrap CIs, and macro accuracy;
- median tok/s, wall time for training and scoring, peak GPU memory, the final checkpoint.

The ranking is by the macro mean of the per-family dev loss after training, lower first; then macro scripted accuracy,
then id. The loss covers every dev row, about 2,000; the scripted accuracy covers 4 items a family and is reported
beside it, too coarse to order runs alone. Like every output it is age-encrypted
to the operator host and the job recipient and sealed with the run dir by run.sh (`pack.py`); open it on the operator host with
`pack.py unpack`.

The dry run (`python bella/sweep_job.py --config bella/jobs/sweep-qwen35-gov.toml --dry-run --out DIR`) trains lora.py's
tiny random model on synthetic span records of every family and scores the dev items training/'s build writes from its
committed fixture snapshot; `tests/test_sweep_job.py` runs two runs straight through, and killed after the first run
and resumed.

## Key entry

Default: operator-delivered, one paste (THREAT_MODEL.md, "Key entry"). The maintainer can swap the
mechanism by replacing `launch.key_entry`; nothing else reads the blob.

1. On the operator's machine, in a terminal, per job: `python make_blob.py new-job JOB --self-check
   MAKE_BLOB_SHA256 BLOB_SHA256` (bella/keys/, standard library only; no the operator host step; the hashes are those of the
   commit the bundle is cut from, keys/README.md). It generates the job identity there, writes
   it to `KEYDIR/jobs/JOB.key` (O_EXCL, 0600, 0700 dir; a reused JOB is refused), prints
   the job recipient and key id, asks for the HF token at a hidden prompt and prints one base64
   blob: versioned JSON with the job key and the token. It refuses to print the blob into a file or
   a pipe unless `--force`; `make_blob.py JOB_KEY_FILE` makes it later from the kept key file.
2. Keep the key file on that machine, outside any repo: it decrypts this job's outputs, nothing
   else. The operator host never needs it (outputs are encrypted to the operator recipient too). Its X25519 is pure
   Python: not constant-time, operator machine only, never runs on the node. Optionally commit the
   printed recipient as `keys/jobs/JOB.recipient`: the run then refuses a blob for another job
   (exit 8); the bundle gate admits it only as one age recipient line under `keys/jobs/`.
3. Run the launcher cell with `BELLA_SEALED` empty. launch.py takes the secrets in this order: what the panel
   already holds for this job (used once); a hidden `secrets blob:` prompt (`getpass`) on a terminal; in any
   kernel, the **sealed paste**, which needs nothing but cell execution (the testbed's kernel has no stdin and no
   ipywidgets, the server no terminals, and the panel's websocket has never connected there). The run makes an
   X25519 identity in kernel memory, prints
   `launch: seal the blob to age1... (key id <16 hex>); paste it into BELLA_SEALED and run this cell again`
   and runs nothing; a rerun shows the same key until a paste uses it. On the operator's machine:
   `python3 make_blob.py --self-check MAKE_BLOB_SHA256 BLOB_SHA256 seal KEYDIR/jobs/JOB.key --to age1...`
   prints the key id it seals to (compare it with the cell's), reads the HF token at a hidden prompt and prints
   the sealed blob, a standard ASCII-armored age file, to a terminal only (`--force` otherwise). `age -r age1... -a`
   writes the same format. Paste it between the quotes of `BELLA_SEALED = """` and run the cell again: launch.py
   opens it in memory, checks that it names this job and this key, drops the key, removes `BELLA_SEALED` from the
   kernel's namespace and launches. Malformed, tampered, another key, another job, a restarted kernel or a second
   use: exit 5 with `launch: sealed blob refused: <check>; nothing ran` (never the paste) and a fresh seal line.
   A set slot always takes the sealed path. The panel is still shown (secondary; v1 subprotocol first, legacy
   if the server picks none) and a kernel logging at DEBUG exits 5 before it. TESTBED.md step 0 checks the sealed
   path's primitives and diagnoses the panel's channel in each session before the bundle is touched. At a hidden
   prompt a malformed blob exits 5 before the session lib is built or any stage starts. The job key goes only to
   `/dev/shm/clara-<job>/job.key` (0600, in a 0700 dir), the token only into a pipe that run.sh inherits and lora
   reads once (`crypto.py job`): never an argv, an environment, a file or the notebook in the clear.

Fallback, opt-in (TESTBED.md, "Fallback: terminal launch"; unavailable on the testbed, which offers no terminals,
`terminals no` measured 2026-11-02): on a server that offers terminals, the cell runs once to unpack the bundle and launch.py then runs by hand in a JupyterLab
Terminal of the same session with `--terminal`, reading the blob at its `getpass` prompt on that terminal's pty.
The job is the config's (`--config` must be a `jobs/<job>.toml` of the bundle); no stdin terminal, a kernel, another
config or another `BELLA_JOB` exits 5 before key entry. The flag never reaches run.sh, and without it nothing changes.
Whether CEDIA's idle cull counts terminal output as activity is unmeasured (RUN_CONTRACT.md).

Never paste the clear blob or a key into a cell's source: only the sealed blob goes there. The paste passes through
CEDIA's JupyterHub, and whoever controls the page can show another recipient (THREAT_MODEL.md, "Recipient
substitution"). launch.py and `run.sh` wipe `/dev/shm/clara-<job>/` on every exit (done, failed or stopped), and a
sealed paste or the panel's secrets serve one launch, so seal again before the next run. Tests and dry runs
may still pass the job identity in `BELLA_AGE_KEY` or a 0600 file under `/dev/shm` (`BELLA_AGE_KEYFILE`).

## Code assistants

The portal's built-in assistant and the JupyterLab code assistant must not read the repo or notebooks: their contents leave
the testbed. Turn the assistant off for the session and close its panels before the first cell. Then
pass `--assistant-disabled-confirmed`; `assistant.py` refuses every real run without it, refuses
any run while it detects an assistant extension, package or variable, and logs the flag. This is
procedural, not a technical guarantee. Notebooks we ship hold only a launcher cell, no data or results.

## What lands where

| Path | Contents |
|---|---|
| `/tmp/clara-<uid>/bella` | the unpacked bundle (public code), on local disk, 0700 dir; removed after a finished job |
| `$PYLIB` (`~/.cache/clara/pylib`) | session lib from `requirements-bella.txt`, rebuilt each session |
| `$HF_HOME` | Qwen2.5-0.5B and the Dolly jsonl, public, fetched anonymously; the eval job's open held-out item files |
| `~/.cache/clara/eval/<job>/` | the eval job's World Bank and V-Dem snapshot (CC BY-4.0, CC BY-SA-4.0), each file at its pinned sha256 |
| `$CLARA_OUT/env-summary.txt` | the only cleartext output: version strings |
| `$CLARA_OUT/**/*.age` | everything else: `bench.json`, `lora/ckpt/step-*`, `lora/log.jsonl`, `lora/summary.json`, `lora/adapter/*`, `lora/<eval job>/{part-*,transcript-*,REPORT.md,summary.json,record.json}`, `report.{md,json}`, `commands.log`, `node/run-record-*.json`, `state/*.done`, `index.json` |

Plaintext exists only in process memory and `/dev/shm/clara-<job>/`. With `--hub hf` (pending
the maintainer's decision, RUN_CONTRACT.md) each checkpoint is also pushed to the private HF repo
`futuros/clara`, token from the secrets blob, over the token pipe into lora's memory under the name
`CLARA_HF_TOKEN_ENV` gives (default `HF_TOKEN`), and
`--resume-from hf` starts a fresh session from the newest one.

## Copy back

```
!mkdir -p ~/proyectos/<project>/reports/<yyyy-mm-dd> && cp ~/.cache/clara/out/report.md.age ~/.cache/clara/out/report.json.age ~/proyectos/<project>/reports/<yyyy-mm-dd>/
```

copies the encrypted report only. On the operator host:

```
python bella/pack.py unpack RUN_DIR --identity KEYDIR/age-identity.txt --dest DIR --bundle /tmp/bella.tar.gz
python bella/manifest.py check --staged RUN_DIR --identity KEYDIR/age-identity.txt
```

`unpack` checks every file against the encrypted index `run.sh` seals on exit, and the BUNDLE.json
hash the node logged and sealed against the tarball that was uploaded: keep that tarball.

Regenerate the hash pins after changing a version, locally (needs uv and PyPI; keeps only the
node's cp311 manylinux x86_64 wheels): `uv run --project bella python bella/install.py pin`.
Every local check runs on Python 3.11, like the node.
