# bella/jobs

Job configs for `lora.py`. One file per job, validated before anything runs: unknown sections or
keys, a revision that is not a 40-hex commit, a dataset without a licence, or a model missing from
the file's own `[job] allowed_models` are refused (exit 2).

| File | What |
|---|---|
| `lora-gemma-2-2b-dolly.toml` | First A100 job: LoRA on `google/gemma-2-2b` @ `c5ebcd40d208330abc697524c919956e692655cf` over `databricks/databricks-dolly-15k` @ `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` |
| `lora-gemma-4-12b-dolly.toml` | Second A100 job: LoRA on `google/gemma-4-12B` @ `1a2c7729392586f5ecddae8807ee2ef741eabb9a` (Apache-2.0, ungated, read 2026-11-07) over the same dataset, split, seeds and LoRA targets; micro-batch 1 x 16, chunked loss (`loss_chunk_tokens = 1024`), host preset 16 CPU / 32 GB |
| `sft-gemma-4-e4b-gov.toml` | Governance SFT: LoRA on the language model of `google/gemma-4-E4B-it` @ `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (Apache-2.0, ungated, read 2026-11-08) over training/'s governance set in its chat template (`format = "gemma4-it-spans"`, loss on the assistant spans only); max_seq_len 3584, lr 1e-4, micro-batch 1 x 16, one 270-min launch. Its `[data]` pins the gov-sft-v1 build in `futuros/clara` @ `77a450e39d85fc6cc49ba2602f0e850968530477` (5,000 train / 2,000 dev items) |
| `sft-gemma-4-12b-gov.toml` | The same on `google/gemma-4-12B-it` @ `43c9d014b231474fa7212dbb48a762566c2b255d` (Apache-2.0, ungated, read 2026-11-08), the reference and later teacher |
| `eval-gemma-4-e4b-gov.toml` | Governance evals (claims C11-C16): `eval_job.py`, the agent harness's hf backend on `google/gemma-4-E4B-it` @ the SFT pin, conditions `closed-book-base`, `tools-base`, `tools-base-k9` (9 in-context train items, one per family, from `[items.shots]` `data/gov-sft-v1/train.jsonl` @ `2c6de87b9250109dd49144d06219c81a3df089c1`), `tools-lora` (the `sft-gemma-4-e4b-gov` final checkpoint), greedy, max 6 turns, over training/'s test-template, test-country and test-year splits of the gov-sft-v1 build in `futuros/clara` @ `500f2998db272d659fdbac34b64c387b94d047f5` (1,000 items each; 100 evaluated per split, a stratified family x lang sample, `[items] sample_seed` 20261109), adapter `step-000312`; its key is the SFT job's own identity (`keys/README.md`) |
| `eval-gemma-4-12b-gov.toml` | The same evals on `google/gemma-4-12B-it` @ the SFT pin `43c9d014b231474fa7212dbb48a762566c2b255d` and the `sft-gemma-4-12b-gov` final checkpoint (`step-000312`): items, sample, shot pool, conditions and decoding equal to the E4B job's, `[eval] template_key` the 12B's, so both sizes score the same 300 items (both SFT jobs trained on the same gov-sft-v1 build); its key is the 12B SFT job's own identity |
| `fidelity-gemma-4-e4b.toml` | Integer-replay fidelity (training/INTMODEL.md): `fidelity_job.py` on `google/gemma-4-E4B-it` @ the eval pin, no adapter. The eval's `tools-base` first-turn prompts and the bf16 model's own greedy replies (256 tokens) are run through bf16 and through the integer model at widths 8/12 and 8/16 (weights / activations); per position the bf16 argmax, its top-1/top-2 margin and each integer argmax. Items, sample rule and seed, snapshot and template are `eval-gemma-4-e4b-gov.toml`'s at 34 per split (102 items); no bound job key |
| `fidelity-gemma-4-12b.toml` | The same on `google/gemma-4-12B-it` @ the eval pin, with `eval-gemma-4-12b-gov.toml`'s items, sample, snapshot (repo transport) and template |
| `precheck.py` | Gated-access check at the pinned revision; `lora.py` and `eval_job.py` call it first on every real run |

Exact command on the node:

```
bash bella/run.sh lora --config bella/jobs/lora-gemma-2-2b-dolly.toml --max-minutes 40 --assistant-disabled-confirmed
```

Exit 75 means the 40-min chunk ended with a checkpoint written: rerun the same command.

The first job ran 844/844 steps on CEDIA on 2026-11-07 (bundle 1355934). The second runs its whole epoch in one
270-min chunk (its `chunk_minutes`; RUN_CONTRACT.md "Jobs and host presets"), on the 16 GB preset:

```
bash bella/run.sh lora --config bella/jobs/lora-gemma-4-12b-dolly.toml --max-minutes 270 --assistant-disabled-confirmed
```

Its launcher is `bella-launcher-gemma-4-12b.ipynb`, uploaded to the testbed as `bella-launcher.ipynb` (TESTBED.md,
"Which launcher"). It is bound to `keys/jobs/lora-gemma-4-12b-dolly.recipient` (key id b5be8ff0ab7ecbcf, made on the operator host 2026-11-07 with
make_blob.py new-job); a paste of any other job key refuses before any download (exit 8). Its 23.9 GB of bf16 weights
are one safetensors file: on CUDA `lora.py` loads it straight to the GPU (`device_map`), and the memory gate refuses
(exit 2, `refuse:memory`) before any download when the GPU estimate is over the device's memory less 2 GiB, or the
host overhead measured on the first job (5.73 GiB) plus the largest tensor (the 1.88 GiB tied embedding) is over
MemAvailable less 2 GiB. The mmapped file's pages are file-backed and reclaimable, so the shard itself is not counted.
The job's own figures: GPU 26.4 of 38.0 GiB, host 7.6 GiB, under the 16 GiB cgroup less 2 GiB;
`host_max_rss_after_load_bytes` in the first chunk entry measures the real host figure.

## Fidelity jobs

`fidelity-gemma-4-e4b` and `fidelity-gemma-4-12b` measure how often the pure-integer Gemma 4 of
`training/clara_train/intmodel` (an auditor replays its greedy token on a CPU) picks another token than the bf16 model,
and what its prefill costs on the A100. Exact commands on the node, the 16 GB preset with the A100, one 270-min launch:

```
bash bella/run.sh lora --config bella/jobs/fidelity-gemma-4-e4b.toml --max-minutes 270 --assistant-disabled-confirmed
bash bella/run.sh lora --config bella/jobs/fidelity-gemma-4-12b.toml --max-minutes 270 --assistant-disabled-confirmed
```

run.sh's lora stage runs `lora_smoke.py`, which hands a config with a `[fidelity]` section to `fidelity_job.py`. In
order: stage token, precheck, the memory gate, then the eval job's item path (split files held to sha256, every row
checked, the stratified sample, the snapshot restored and the items' roots held to it), the model files over HTTP
under page-cache drops and the weights straight to the GPU in bf16.

- Phase `bf16`, per item: the eval's `tools-base` first-turn prompt (the harness's own gemma4-it format, tool
  declarations, the model's chat template held to training/'s pins, the HF backend's encoding), greedy generation of up
  to 256 tokens, one prefill of prompt + reply with the head in 256-position chunks: the bf16 argmax and the top-1
  minus top-2 soft-capped logit at every position. An item whose prompt plus 256 is over `max_tokens` (4096) is
  skipped and listed in the summary.
- The integer models: site exponents from the float64 mirror of training's graph over the first 4 items' prompts, on
  the GPU, the absmax per site recorded; weights quantised per row from the same bf16 tensors, each float matrix freed
  once quantised; one IntModel per widths pair, its commitment recorded. The bf16 model is gone before the first
  integer prefill.
- One determinism probe: the first item's first 64 tokens through the integer model on torch-CPU (chunked float64, 4
  threads) and on CUDA. Unequal logit integers are reported in the summary and the job exits 13 once every output is
  sealed and uploaded.
- Phase `int-w8-a12`, then `int-w8-a16`, per item: the integer prefill over the same tokens on the GPU, integer
  weights held int8 and cast per matmul, attention in query-row blocks, the head in 1,024-position
  blocks of 8,192 vocabulary ids; the integer argmax and the saturations per site.

Outputs under `$CLARA_OUT/lora/<job>/`, all age-encrypted to the operator recipient and the pasted job key, uploaded to
`futuros/clara` under `runs/<job>/` as the eval job's: `part-<phase>-NNNNNN.age` every 10 items or 5 min,
`transcript-<phase>.jsonl.age` per finished phase, `record.json.age` (config and code identity, the sample, the
calibration statistics, each commitment, the probe, the peaks), and at the end `rows.jsonl.age` (per item: token ids,
bf16 argmax, margin, the integer argmax per widths pair) and `summary.json.age`: per widths pair the disagreement
rate overall, by bf16 margin (<0.1, 0.1-0.5, 0.5-1, 1-2, >=2), on prompt and on reply positions (a reply position's
argmax is a generation decision: the last prompt position and every reply position), without the calibration items,
the saturations per site and the commitment; bf16 generation and prefill and integer prefill seconds and tokens/s,
peak GPU memory per phase, the probe. A kill resumes from the parts; the integer models are re-derived from the
recorded calibration and a commitment that differs from the record's refuses (exit 2, `refuse:eval-fingerprint`).
Exits: 0, 75 (rerun), 143, 12 as the eval job's; 13 the probe found a CPU/CUDA difference (`refuse:fidelity-probe`,
heartbeat.EXIT_REASONS: the cell names it).

Memory (`fidelity_job.memory_estimate`, at 4,096 tokens; a100_check prints the same): E4B 20.0 GiB, 12B 31.9 GiB on
the GPU. Both bind at calibration: the bf16 weights beside the float64 mirror's k and v, which training's graph keeps
for every layer (12B: 4.9 GiB at 3,840 prompt tokens). Plus a100_check's 4 GiB headroom, both are under the 36 GiB
limit and the device's 38. Host: lora.py's 5.73 GiB overhead plus the largest bf16 tensor (E4B's per-layer embedding,
5.25 GiB; 12B's tied embedding, 1.88 GiB), under the 16 GB preset less 2 GiB. (assumed) Not measured; the record
holds each phase's `max_memory_allocated`.

What the bf16 side is: the model as transformers 5.19 runs it in bf16, including its bf16-rounded embedding scales
(`embed_scale.to(dtype)`); the integer model quantises the same bf16 weights with the module's exact float
constants. The difference between the two is part of what is measured.

`--dry-run --out DIR` on CPU: a tiny random Gemma 4 (`[dry_run] pattern`: E4B-style for the e4b config, 12B-style for
the 12b one), hashed-word tokens, 2 items per split from training/'s fixture snapshot, 8 reply tokens, the whole path
through sealed outputs; the probe compares torch-CPU with the numpy int64 reference.

## Licences

Second job: `google/gemma-4-12B` is Apache-2.0 (https://ai.google.dev/gemma/docs/gemma_4_license, the licence link on
the model card) and ungated: no terms to accept (`terms_accepted` empty, no prohibited-use policy), and the model,
tokenizer and config are downloaded without the token, which serves only the checkpoint repo. Its adapter is a
Derivative Work under Apache-2.0, kept age-encrypted and private. The bullets below are the first job's.

Governance SFT jobs: `google/gemma-4-E4B-it` and `google/gemma-4-12B-it` are Apache-2.0 and ungated, as the second
job's base. Their data is training/'s governance set, generated by our own code from World Bank WGI (CC BY-4.0,
https://datacatalog.worldbank.org/public-licenses#cc-by) and V-Dem v16 (CC BY-SA-4.0,
https://www.v-dem.net/data/the-v-dem-dataset/; Coppedge et al. 2026, doi 10.23696/vdemds26), no model output (data
rule 2). Every item names its licences and the run refuses one off `allowed_licences`. The adapter's labels list the
licences it trained on and, with a V-Dem item among them, `adapter_licence = CC-BY-SA-4.0`: share-alike binds any
distribution of the adapter. It stays age-encrypted and private.

- Model: Gemma Terms of Use (https://ai.google.dev/gemma/terms) and the Gemma Prohibited Use Policy
  (https://ai.google.dev/gemma/prohibited_use_policy), not an OSI licence; both URLs are linked from
  the model card at the pinned revision. The adapter this job trains is a Model Derivative under
  those terms. It stays age-encrypted and private, and nothing is distributed. The run record holds both URLs
  and the date the token's account accepted the terms (`terms_accepted`, 2026-10-31).
- Data: CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/). Written by Databricks
  employees, not model output (data rule 2). Split 90/10 with `split_seed`; item ids are 0-based
  line numbers in `databricks-dolly-15k.jsonl`, and both id lists go into the run record.

## What the job does

1. Reads `HF_TOKEN` once, removes it from `os.environ` and overwrites it in the process's initial
   environment block (`/proc/self/environ`) before any thread, uploader or child starts. A
   malformed value exits 5.
2. Real run: consumes the stage token (`gate.py`), then runs the precheck. 401 and 403 exit 5 with
   "gemma-2-2b is gated: the token's account must accept the Gemma licence at
   https://huggingface.co/google/gemma-2-2b, and a fine-grained token also needs read access to
   public gated repos". 404 also exits 5. A hub that cannot be asked (5xx, 429, timeout, refused connection, DNS),
   after 3 attempts 2 s and 4 s apart, exits 12 (hub-unreachable): not a refusal. Nothing has been downloaded then.
   Only a 200 with `X-Repo-Commit` equal to the pin is access: config.json is a regular git file the hub serves
   itself, so any redirect (a renamed or moved repo) exits 5 (access-redirect) and is never followed.
   Nothing in the environment skips or moves the check: the access HEAD is stdlib to a fixed huggingface.co url
   (HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE, HF_DATASETS_OFFLINE and HF_ENDPOINT in the kernel change nothing), run.sh's
   clean re-exec keeps none of them, env.sh sets none, the config schema has no place for them, and precheck refuses
   any of them that is set (exit 5, hub-env).
   The file check is a live authenticated HEAD of `config.json` at the pinned sha, never `hf_hub_download`: at a
   commit sha that returns a snapshot already in `HF_HOME` without asking the hub, so a cache from an earlier
   licensed run passed a token whose account had not accepted the licence. `launch.py`
   runs the same live check (`precheck.live_access`) right after the sealed blob opens, before the assistant check,
   the contract suite or any key is placed: a refusal there is `launch: exit 5 at access: ...`. `session_setup.sh`
   has run by then: it runs before key entry (step 4).
3. Loads the run record and uploads any `local-only` checkpoint from an earlier session whose
   ciphertext still matches its recorded sha256. Then it picks the newest checkpoint whose sha256
   matches the record, trying the local copy first and the hub second. A mismatch, or a checkpoint
   with no recorded sha256, is logged and skipped, never decrypted.
4. Prints the memory estimate from the model's own config (exact parameter counts from a
   meta-device model) and refuses with exit 2 above `[memory] limit_gib` (36). Then it loads the
   weights in bf16 with eager attention.
5. Trains with micro-batch 4 x accumulation 4 and gradient checkpointing, with deterministic
   algorithms and seeds fixed and recorded. It checkpoints every 100 optimizer steps or every 10 min
   of wall clock since the last checkpoint, whichever comes first, at the 40-min chunk end (exit
   75), at the epoch end (exit 0) and on SIGTERM (exit 143). The progress line carries the mean
   seconds per optimizer step over the last 10 steps (`s_step`); at the end of every chunk (0, 75,
   143) the encrypted run record gets that chunk's mean s/step and `max_memory_reserved` /
   `max_memory_allocated` (reset at the chunk start; null on CPU), under a header of sequence
   length, micro-batch, accumulation, gradient checkpointing, optimizer and dtypes. Each
   checkpoint is written to `$CLARA_OUT/lora/lora-gemma-2-2b-dolly/ckpt/` first, then its sha256
   goes into the record, then it is queued for upload to `futuros/clara` under
   `runs/lora-gemma-2-2b-dolly/`. With no token, or on a 401, 403 or network error, the job logs
   `hub: upload skipped (<reason>)`, keeps training, and leaves the checkpoint `local-only`.
6. At every end: final checkpoint, encrypted run record (`record.json.age`, also uploaded),
   per-step log (`log.jsonl.age`). At the epoch end it also writes `summary.json.age` (eval loss
   before and after, median tok/s, peak memory) and `adapter/*.age`. The tmpfs scratch is wiped.

The run record holds the config sha256, the model and dataset revisions and licences, the split
ids, the seeds, the exact command line of every session, the code commit and the bundle sha256, the
memory estimate, and every checkpoint's step, ciphertext sha256 and status (`local-only` or `uploaded`).

Output lines are `lora: step N/M loss L tok/s T`, heartbeats (`hb lora job=none t=Ns phase=P
step=N loss=L tok_s=T`), or fixed messages naming a checkpoint file. They never contain a path,
sample text or token material. Library warnings print their category only. A crash prints its
exception class and writes the traceback to `crash.txt.age`.

`--dry-run`: tiny random Gemma-2, byte tokenizer, 3,200 synthetic records (180 steps), same LoRA,
optimizer, schedule, accumulation and checkpoint cadence. The job sends itself SIGTERM after step
150, checkpoints, and resumes in the same process to the end of the epoch. The tests also kill a
run with SIGKILL inside an optimizer step and check that the resumed per-step losses are
bit-identical to an uninterrupted run.

## Throughput and wall time (estimate)

(derived) The node measured about 54k tok/s on a 300M-parameter train step. LoRA with gradient checkpointing costs about the same FLOPs per token per parameter as
that step (forward, recompute, activation backward), so scaling by parameters gives
54,000 x 0.3 / 2.6 = about 6,200 tok/s for gemma-2-2b. A step is at most 16 x 1024 = 16,384 tokens,
since micro-batches pad to their longest sequence and truncate at 1024. That puts a step at no more
than about 2.6 s, so a 40-min chunk holds at least about 800 optimizer steps after load and the
first eval. (assumed) Dolly has about 15,000 records (the exact count goes into the run record).
That makes 90% / 16 = about 840 steps per epoch: one or two chunks. Confirm on the first chunk from
the `tok/s` lines.

Memory estimate at micro-batch 4 x 1024 (the job prints the exact figure from the model config at
start): about 5.2 GB of bf16 weights; LoRA weights and AdamW state in fp32, well under 0.5 GB;
logits over the 256k vocabulary in bf16 plus their fp32 upcast and fp32 gradient, about 10 GB; the
checkpointed layer inputs plus one recomputed layer, about 1 GB. That totals well inside the 36 GiB
refusal threshold.

## Hub token: the single secret on the node (for THREAT_MODEL.md)

| Asset | Protection | Label |
|---|---|---|
| `HF_TOKEN` (v0, fine-grained: read+write on the model repo `futuros/clara`, which also holds the governance SFT data under `data/gov-sft-v1/`, gated read for Gemma; no user or org scope, which precheck refuses) | The only secret on the node. `launch.py` writes it into a pipe and passes only the descriptor number (`BELLA_HF_TOKEN_FD`) to `run.sh`; `crypto.py job`, which wraps the lora stage alone, reads the pipe once to EOF, closes it, and puts the value under the variable `CLARA_HF_TOKEN_ENV` names (default `HF_TOKEN`) in the lora process only. It is never in an argv or an exec'd environment. `lora.py` reads it once and removes it from `os.environ`, from its own initial environment block and from every child's environment. The checkpoint store holds it in memory only, and no output line, log, record field, file or exception text carries it (tests/test_token_scrub.py, tests/test_precheck.py, tests/test_heartbeat_content.py). It still lives in the launcher kernel's memory and in the lora process; `run.sh` carries only the descriptor number and the variable name (`BELLA_HF_TOKEN_FD`, `CLARA_HF_TOKEN_ENV` in `_bella_keep`) across its `env -i` re-exec, never the value. Anything running as our uid, and platform staff, can read it there for the life of the session. v1 splits it into a read token (gated read, checkpoint download) and a write token (checkpoint upload) | `procedural` |
| Hub copies of checkpoints | Ciphertext only, each checked against the sha256 in the run record before decryption. A stolen write token can delete or replace hub files, which costs availability, not confidentiality. The hub copy of `record.json.age` is trusted only because it decrypts under the job key; age does not authenticate the sender, so anyone holding the job's public recipient could forge one. The local record is used first | `obfuscation` (hub record integrity) |

## First launch: gemma-2-2b LoRA on dolly-15k

Facts marked
(measured) are node measurements from 2026-10-29 and 2026-10-30.

### Preconditions (all must hold; any missing one is a no-go)
1. A READY record for this bundle: two cuts of the same merged main commit with matching sha256,
   `bash bella/tools/rehearse.sh <commit> <out>` in full mode printing REHEARSAL: PASS (the CPU drill resumed from
   step 150), the job spec naming google/gemma-2-2b and no other model, and `manifest.py check` and
   `preflight.py` green. The bundle is public code in the clear (data rule 1); everything the job writes is
   age-encrypted before it touches disk.
2. The job key is made on the operator's machine, never on the operator host: `python3 bella/keys/make_blob.py new-job
   lora-gemma-2-2b-dolly --self-check MAKE_BLOB_SHA256 BLOB_SHA256` (the two files' sha256 at the commit the bundle
   is cut from; keys/README.md) writes the job identity (0600, in a 0700 dir) and prints the job's public recipient
   and key id, then the one-paste blob (job key plus HF token, read at a hidden prompt) to the terminal only. The
   printed `make_blob: sha256` line, the recipient and the key id are recorded; the recipient is committed as
   `bella/keys/jobs/lora-gemma-2-2b-dolly.recipient` before the cut, and the job config's `bound_recipient = true`
   makes the job refuse a key for any other job (exit 8). This job's key exists (key id 6d2e802e171917cf; its
   provenance is recorded in keys/README.md); a new job runs the command above. The token (clara-ckpt read+write, gated read) belongs to an account that accepted the Gemma terms; the
   precheck proves it on every real run (exit 5 on 401/403: **needs the maintainer: licence click**).
3. The operator recipient is in `bella/keys/recipient.txt`.
4. The home auto-commits to the testbed remote store on session stop (measured). Preflight refuses anything under the
   synced home other than `*.age`, the launcher notebook with cleared outputs, and the bundle manifest's files.
5. The operator is present for the whole session. Budget 60 min for setup plus chunk 1.

### Rules for the whole session
- Platform UI only, for start and stop. No tunnels, no SSH or port forwarding, no keepalive tricks against the 45-min
  idle cull: the heartbeat prints only while the job runs, and an idle session is meant to be culled.
- Exit 75 means rerun the cell in the same session only. A session that ends any other way before exit 0 (143, a
  kill, a cull, any doubt): Stop and record it. The next session resumes from the newest verified hub checkpoint.
  Never restart the job from scratch (see the exit-code table).

### Start
1. Portal: the custom profile, **4 h** (16 CPU, 32 GB RAM, 1x A100-SXM4-40GB; about 3 min to active;
   measured 2026-10-30). Before starting, confirm an A100 slot is free and no other pilot user is waiting for one.
   If the portal queues, shows no free A100, or someone is waiting: cancel within 2 min and retry after 10, 20 and
   40 min; after three misses, record it and stop for the day.
2. Upload `bella.tar.gz` and `bella-launcher.ipynb` to `~/proyectos/<project>/`; `sha256sum bella.tar.gz` must equal
   the READY record's.
3. Turn the code assistants off for the session (bella/README.md, "Code assistants").
4. First, TESTBED.md step 0: its probe cell prints `bella js ok config` and `bella comm ok` (JavaScript output
   renders and the page reaches this kernel's websocket and comm); otherwise stop the server. Then run the launcher
   cell. It names its job
   (`BELLA_JOB = "lora-gemma-2-2b-dolly"`) and prompts for nothing: the testbed's kernel has no stdin. It records
   the tarball's sha256, unpacks the bundle outside the synced tree and deletes the tarball (a rerun reuses the
   unpacked bundle), refuses if the job config is missing, and every start runs `gate.py verify-bundle` and prints
   `launch: bundle sha256 <hex> verified`; a mismatch or no record exits 3: Stop, and upload a fresh bundle in a new
   session. The first run then shows the launch panel under the cell and prints
   `launch: panel shown; nothing ran; if it does not show connected stop the server (TESTBED.md step 0)`. Once the
   panel shows `connected`, paste the secrets blob and Submit: it crosses the kernel comm once, is decoded in kernel
   memory, never written, and the status shows `held` (a malformed blob shows `refused` and why, with a fresh field).
   Before any secrets are taken (on a real run, after the preflight), launch.py runs session_setup.sh if the venv is
   missing (wheels only, 900 s budget): the hash lock, the hub stack among it (huggingface-hub 2.4.0, httpx2 and
   httpcore2 2.16.0, truststore 0.10.5 and their closure, at the test image's versions) in front of the image,
   one `install: <name>==<version> in <s> s, wheel <bytes> bytes` line per package, then node_check.py's hub smoke
   (huggingface_hub, httpx2 and transformers imported from the session lib) and its Requires-Dist guard; a refusal
   is `launch: exit 5 at session_setup: ...` with nothing decrypted.
   Run the cell again: it takes the held secrets once, takes the node lock, reaps stale /dev/shm job dirs, and runs
   `launch.py lora --assistant-disabled-confirmed --config bella/jobs/lora-gemma-2-2b-dolly.toml --max-minutes 40`.
   The cell prints progress lines only; everything else is in the panel's log under it, never saved.
5. The image interpreter is resolved on the first run (`run: image interpreter PATH (REALPATH), Python X.Y.Z,
   resolved`, trust on first use, heuristic). Record that line.

### During the run
- Keep the tab open. The cell prints a heartbeat (step, loss, tok/s, elapsed only) at least every
  60 s; the 45-min idle cull counts silent cells as idle even with a busy GPU (measured).
- Chunk length is 40 min (`--max-minutes 40`), so a chunk plus its checkpoint fits well inside the
  cull and leaves the 8 h session room for about 10 chunks. Estimated throughput is in "Throughput
  and wall time" above; confirm it on the first chunk.

### Exit codes (the cell's last line)
On any exit but 0 and 75 the cell first prints `launch: exit N at PHASE: REASON` (PHASE one of bundle, preflight, sealed,
secrets, access, assistant, check-job, env, session_setup, run.sh). REASON is fixed text for the refusal tag the step printed
(`(refuse:TAG)` on its stderr line; heartbeat.EXIT_REASONS), or `reason not tagged; see the launch log; exit row: ROW`
with this table's row for N. Below it, in a kernel, come up to 20 `launch: log: ...` lines: the step's last stderr
lines, redacted, a line that trips the secret scan withheld (heuristic; THREAT_MODEL.md). Record both.

| exit | meaning | operator action |
|---|---|---|
| 0 | epoch finished; final encrypted checkpoint and run record written; scratch wiped | go to Finish |
| 75 | chunk end (`--max-minutes`); encrypted checkpoint written | run the same cell again **in the same session**; it resumes from the newest verified local checkpoint |
| 143 | SIGTERM (portal stop, 48 h wall, admin), or the kernel died under the run (`(refuse:reader-gone)`, in the encrypted commands log: the run stopped itself); checkpoint written within the 90 s grace | Stop and record it; rerun the same cell in a new session and the job resumes from the newest verified hub checkpoint. Never restart from scratch |
| 137 | recorded only, never shown in a cell: the kernel died under the run and the run's group outlived the 90 s grace after `(refuse:reader-gone)`; the output filter's watchdog SIGKILLed it, then logged the reason, sealed the launch receipt (`stop_reason` reader-gone) and the outputs, and wiped the job key | Stop and record it, as for 143; no checkpoint of this stop is promised: a relaunch resumes from the newest one that verifies |
| 1 | launch.py raised, env.sh refused a cache path, run.sh has no keep list, or the dry-run drill failed | stop; record the cell's `launch: exit` line and log lines |
| 2 | config refused, memory estimate over 36 GiB, a run record or checkpoint written under another config, a run.sh usage error, or session_setup.sh found too little free space in CLARA_TMP | stop; record the output |
| 3 | gate refused (bundle, environment, contract suite), or launch.py's bundle check: the unpacked bundle differs from its BUNDLE.json or the cell's sha256 record is missing | stop; record the cell output and the launch log; do not retry by hand; a bundle mismatch needs a fresh bundle uploaded in a new session |
| 5 | node or interpreter check refused (also before every staged launch, dry runs too, an informative orphan reaper line only: `launch: preflight reaper: orphans go to pid <n> (<comm>), reaped yes|no in <ms> ms; the subreaper takes them from here`, or `launch: preflight reaper: orphans already come to this process; the subreaper takes them from here`, or `launch: preflight reaper: could not tell (<why>); the subreaper takes them from here`; never refuses; then `(refuse:subreaper)`: launch.py could not become the child subreaper that reaps the run's orphans; `launch: preflight subreaper: prctl PR_SET_CHILD_SUBREAPER failed: errno <n> (<name>); nothing ran; stop the server`, on every staged launch, dry runs too, before the sealed open and any decrypt; also `(refuse:kernel-python)`: the notebook kernel's interpreter is not image.toml's `session_venv`; `launch: preflight kernel-python: <why>: kernel python <exe> prefix <prefix>, image.toml session_venv <venv>; nothing ran; stop the server`, the same as TESTBED.md step 0's stop), session_setup.sh could not build the session venv (venv, seal-venv, install.py), node_check's hub check refused before key entry (`(refuse:hub-check)`: the session lib is not the lock's, or the hub smoke or the Requires-Dist guard failed; its `node: FAIL` lines say which), malformed secrets blob or token, the launch panel never connected (`launch: panel never connected; nothing ran; stop the server (TESTBED.md step 0)`: no JavaScript output, or the page never reached the kernel's websocket), a kernel logging at DEBUG or without a kernel id (`launch: kernel log at DEBUG; ...`, `launch: no kernel id; ...`), a terminal launch refused (`launch: refusing: ...; nothing ran`: `--terminal` without a terminal on stdin, a config outside the bundle's `jobs/`, another `BELLA_JOB`; then the exit line `launch: exit 5 at env: --terminal refused ...`), or gated-model access refused by the hub (401/403/404 at `access` or precheck; a redirect of config.json, a renamed or moved repo; the hub serving another sha) | stop; record the output (for 401/403: the token's account or scope) |
| 4 | assistant check refused: an assistant detected, or a real run without `--assistant-disabled-confirmed` | stop; record the output |
| 6 | preflight failed after the run: something under the synced home would be pushed in the clear | stop; do not push; record the output |
| 7 | a stage lacks its LONG_JOB or HEARTBEAT declaration (launch.py check-job) | stop; record the output |
| 8 | keys: the operator recipient missing or a placeholder, the job key not placed, a pasted key for the wrong job, or another launch holds the node lock; or a live run of this job holds its run lock (`(refuse:job-live)`: a launch beside a live kernel's run, or within the 90 s a run takes to stop after its kernel was killed); or the launch receipt could not be opened because the job keys did not load (`(refuse:receipt-keys)`: launch_receipt.py returned 8, a crypto fault) | stop; record the output; for `job-live`, run the stop-job command the line names (TESTBED.md step 12) and post its lines |
| 9 | a resume on another image interpreter than the job's run record names; also a resume from the hub on a new node, whose run record names the interpreter's path, realpath, full version and binary sha256 (`lora: image interpreter changed since this run's record: was ..., now ...; refusing to resume (refuse:resume-image)`, before any checkpoint is decrypted) | stop; record the output |
| 10 | earlier encrypted state here but no run record naming the image interpreter (fail closed) | stop; record the output |
| 11 | the launch receipt could not be opened because it would hold a secret (`(refuse:receipt)`, launch_receipt.py exit 11), or open returned any other non-zero code except 8 (run.sh still exits 11 and the line names that code); or (after a successful job) it could not be sealed because it would hold a secret (`(refuse:receipt-seal)`) | stop; record the output |
| 12 | the hub could not be asked: 5xx, 429, a timeout, a refused connection or a DNS failure, at the preflight, at `access` right after the sealed open, or at precheck, after 3 attempts (`(refuse:hub-unreachable)`); nothing was refused and nothing downloaded. Or, in the eval job, an output did not reach the checkpoint repo after 3 attempts (`(refuse:eval-upload)` in the log); its local copies stand | wait a few minutes and run the cell again; if it repeats, record the output |
| 14 | lora: the newest checkpoint did not reach the checkpoint repo after the end-of-run attempts (`(refuse:lora-upload)`, the `hub:` lines above it say why); its local copy is sealed and stands until the session ends | rerun the same cell in the same session: it uploads the local-only checkpoint first; if it repeats, record the cell's log lines |
| other | crash (the traceback is in `crash.txt.age`) | stop; record the output |

A hard kill (OOM, node crash) skips the wipe. Resume still works from the last verified
checkpoint; report it. 9 means a resume on another image interpreter than the job's run record
names: stop and record the output.
The launch receipt never reads the HF token: only lora, under `crypto.py job`, reads the token pipe
(`BELLA_HF_TOKEN_FD`). The receipt is built from files and arguments, so its exit-11 scan is by pattern
(`gate.secret_findings`) and the job identity, not by token value.

Whatever the exit, the next step is Finish, in the same session: never leave a session idle.

Resume, as verified: run 2 lists `runs/<job>/` on the hub and the local ckpt dir, takes the newest
checkpoint whose ciphertext sha256 matches the sha256 run 1 recorded in its sealed run record,
checks it before decrypting, and refuses a checkpoint whose hash mismatches or was never recorded
(tests/test_lora_resume.py).

### Pull back the encrypted results
- Checkpoints come back from the hub only. Each is written to
  `~/.cache/clara/out/lora/lora-gemma-2-2b-dolly/ckpt/` (not synced) and uploaded to
  `futuros/clara/runs/lora-gemma-2-2b-dolly/`, and the operator host pulls them from there. There is
  no manual download path. An earlier checkpoint repository holds
  the intermediate checkpoints from before 2026-11-08 as read-only history that no job uses.
  A `local-only` checkpoint (upload skipped) is
  uploaded by the next session's job before training resumes. If its local copy is gone by then, it is lost, and resume
  uses the newest hub checkpoint whose sha256 verifies.
- Run record, log, summary, adapter: copy `record.json.age`, `log.jsonl.age`, `summary.json.age`
  and `adapter/*.age` from `~/.cache/clara/out/lora/lora-gemma-2-2b-dolly/` per bella/README.md
  "Copy back". They ride the remote store push. `record.json.age` is also on the hub.
- On the operator host: run `pack.py unpack` with the operator identity and the uploaded tarball. It verifies
  every file against the sealed index and the bundle hash.

### Finish (kill-on-finish), after every run, whatever the cell printed
One rule with no judgment call. A hard kill skips run.sh's wipe, so the job key
(`/dev/shm/clara-<job>/job.key`) and plaintext scratch would stay in tmpfs.
1. In a new cell: `!BELLA_JOB=<job> python -I -B /tmp/clara-$(id -u)/bella/crypto.py wipe-job` (exit 0,
   also when there is nothing to wipe), then `!ls /dev/shm`: no `clara-<job>`.
2. Clear the launcher cell's output and save, then run `preflight.py`, which must report 0 problems.
3. Stop the server from the portal. Never rely on the idle cull.
4. Record: the portal start and stop times (UTC), the exit code, the last step, the checkpoint
   sha256s, whether each was uploaded, and the preflight result.

That the session teardown clears `/dev/shm` is an assumption (a per-pod tmpfs), not documented by
CEDIA; the stop step does not rely on it. launch.py also reaps every stale `/dev/shm/clara-*` dir
at the start of each launch on the same node, under a node-wide lock (bella/README.md).
