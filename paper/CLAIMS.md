# Claims ledger

Every claim the paper makes has an id (`C<n>`), the section that argues it, the evidence that backs it (a script or
command, a test, and the artefact it reads or writes), a status, and a label. `make check` verifies that the sections
here, the claim ids and the markers in `main.tex` agree, and that every decimal number in the prose appears in a
recorded source.

Conventions:
- Claim ids are stable. `main.tex` marks where each claim is argued with `% TODO: claim C<n>`.
- Labels: `proven` (follows from a stated argument under stated assumptions), `measured` (an experiment or audit in
  this repository produces it), `obfuscation` (not a security claim; stated as such in the paper).
- A position (an argued design stance) is labelled `measured` for the evidence it rests on and says `Position:` in its
  claim text. Every `proven` claim states its assumptions in the claim.
- Status: `backed` when a committed command produced the result and the repository records it (the paper section,
  a lane README, THREAT_MODEL or MODEL_CARD, or a test for an asserted property); `in progress` when the code exists
  but the result is not recorded; `planned` when neither exists.
- A claim that opens with `Not pursued` keeps its id, stays `planned` and is not argued in the paper.
- Evidence cells name the lane, the artefact paths, and where the number is recorded.

## Section tree

### Abstract
- Problem: decision support for public and investment choices needs numbers that are reproducible and sources that
  are checkable.
- Approach: a small open model plans and cites; a deterministic core computes every number; receipts bind the two;
  aggregates and a small model's inference also run under CKKS and 2PC.
- Headline evidence: C14 (Qwen3.5-9B LoRA vs base conditions), C35 and C33 (against larger models), C2, C7, C28.
- Setting: trained and evaluated on the RedCLARA / CEDIA BELLA II testbed, open data only.
- Spanish abstract (resumen) alongside the English one.

### 1 Introduction
- Why LLM answers alone are unsuitable for public budget and investment decisions (non-determinism, unverifiable
  numbers, uncited claims).
- Design principle: the model never produces a number; it produces typed tool calls and citations.
- Goal: the smallest model that beats larger models on governance and economics evals for Latin America; found:
  within the paired interval of frontier models given nine examples, ahead of them zero-shot, on this template set.
- Contributions list, each pointing to its claim ids: core with certificates (C1-C5), receipts (C7-C10),
  governance set and released benchmark (C32), model results: Qwen3.5-9B against base, Gemma and frontier models
  (C11, C14, C33-C36, C39), encrypted computation: CKKS aggregates and inference, 2PC inference, encrypt at rest
  (C17, C18, C25-C31), testbed reproducibility (C13, C20, C24), verifiable inference on the A100 (C40, C41).
- Scope statement: what is proven, what is measured, what is obfuscation (pointer to the claims table, Table T1,
  `tab:claims`).

### 2 Related work
- Tool use and planning with language models: `schick2023toolformer`, `yao2022react`; function-calling and agent
  benchmarks `patil2025bfcl`, `yao2024taubench`; model families `gemma2026gemma4`, `qwen2026qwen35x4b`,
  `qwen2026qwen35x9b`.
- Retrieval and citation generation and their evaluation: `lewis2020rag`, `gao2023alce`, `min2023factscore`,
  `lin2021truthfulqa`.
- Certified optimisation and input-output analysis: LP duality certificates and exact verification
  `applegate2007exactlp`; solver `huangfu2018highs`; MILP certificates `cheung2017vipr`; IO multipliers
  `leontief1936io`; multiplier defaults of the policy environment `imf2018reowhd`.
- Provenance and transparency logs: `merkle1987signature`, `rfc6962`, its successor `rfc9162`, Go reference
  `transparencydev-merkle`, `newman2022sigstore`; statements and envelopes `intoto-attestation`, `dsse`;
  canonical JSON `rfc8785`; signatures: `bernstein2012ed25519`, `rfc8032`.
- Homomorphic encryption: CKKS approximate arithmetic `cheon2017ckks` on RLWE `lyubashevsky2010rlwe`;
  libraries `albadawi2022openfhe`, `benaissa2021tenseal`; passive key-recovery attack on CKKS when decryptions are
  shared, motivating the IND-CPA^D notion `li2021indcpad`; parameter bounds `albrecht2021hestandard`; prior
  encrypted inference under CKKS `lee2022fhednn`, FHE transformers `zhang2025nexus`, two-party transformers
  `hao2022iron`, `pang2024bolt`; file encryption at rest `age-v1`.
- Secure multi-party computation for ML: `knott2021crypten` (semi-honest), `keller2020mpspdz` (protocol suite
  spanning semi-honest and malicious, honest and dishonest majority); ours is a minimal Beaver-triple protocol
  (`beaver1991circuit`, local truncation `mohassel2017secureml`, `mpc/THREAT_MODEL.md`); proof of inference
  `flashprove`.
- Training privacy: `dwork2006calibrating`, `abadi2016dpsgd`, `carlini2019secretsharer`, `carlini2021extracting`;
  documentation practice: `gebru2021datasheets`, `mitchell2019modelcards`; open training data
  `worldbank-wdi`, `kaufmann2011wgi`, `coppedge2026vdem16`.

### 3 System overview
- End-to-end flow: question -> model plan -> typed tool calls -> core outputs -> cited answer -> receipt.
- Trust boundary: which components are deterministic, which are stochastic, which are signed.
- Threat model in one place: what an auditor can verify from a receipt alone, and what they cannot; the
  confidentiality settings (who holds keys, weights, inputs) are in §5.
- Figure F1 (architecture).
- Trust boundaries: what the node, the key host and an auditor each hold and trust (C21, C30, C31).
- Extending the scope: a new country or series through the source manifests and scope file, a rebuilt set and
  retrained adapter; a new core computation with its verifier and the attest re-solve list (C22, C32).

### 4 Deterministic core
- Interfaces: LP/MILP budget allocation, seeded policy simulation, project appraisal, tax-transfer
  microsimulation, trade-off tables; canonical JSON (RFC 8785) of inputs and outputs. No IO module (C6 planned).
- LP optimality certificate: primal feasibility, dual feasibility, zero gap, checked in exact rational arithmetic
  by an independent checker (C2, C3).
- MILP: verified incumbent plus certified relaxation bound; the solver's bound is never used as proof (C4).
- Determinism: same input bytes give the same output bytes on the key host; cross-machine comparison not recorded (C1);
  byte identity holds only for the same HiGHS build flags, unfused on aarch64 (C47); seeded simulation (C5).
- Table T2 (certificates), Table T3 (determinism).

### 5 Encrypted computation
- Motivation, argued as a position from measured cost: fiscal and investment inputs are sensitive, shared public
  compute such as BELLA II is readable by its admins, and sovereignty favours keeping keys with the data owner
  (C25).
- Threat model per setting, one table: plaintext (testbed sees inputs and weights); CKKS (data owner holds the
  secret key, the evaluator holds ciphertexts and the model in the clear); 2PC (semi-honest, trusted dealer, at
  most one party corrupted) (C26, C18). Figure F4.
- Encrypt at rest: every testbed output packed with `bella/pack.py` to the key-host recipient and a per-job recipient;
  protects storage, the hub and the push to the remote store, not a live session (C30, C31).
- CKKS aggregates and indicators checked against the plaintext core and exact references, with a heuristic error
  bound (C27); Table T11.
- CKKS inference of a poly-activation MLP and a layernorm-free attention block on key-host CPU (TenSEAL): accuracy
  delta vs plaintext, latency, ciphertext and key size (C28). The A100 run is dropped this month.
- 2PC inference of the same MLP over loopback and the three-way comparison, network setting stated with every MPC
  number (C17, C29); Table T7, Table T10.

### 6 Provenance and receipts
- Content-addressed source snapshots with a Merkle root; inclusion proofs per cited source (C9).
- Receipt contents: question, snapshot root, model weights hash, code commit, core input/output hashes, signature.
- Tamper-evidence argument and its assumptions, and the signer-asserted fields it does not cover (C7); mutation
  test suite (C8).
- Receipts on every answered eval item and their cost: size and sign/verify latency (C10); Figure F2, Table T4.

### 7 Model and tool calling
- Model choice: Qwen3.5-9B (headline, lr 2e-4) with Gemma 4 E4B and 12B as the comparison set, LoRA (`hu2021lora`)
  on open-licensed and synthetic data only (C22, C32); citations `gemma2026gemma4`, `qwen2026qwen35x9b`,
  predecessors `gemma2025gemma3`, `yang2025qwen3`.
- Tool-call schema and the rule that numerals must come from core outputs or cited spans (C11, C12).
- Decoding configuration and repeatability on the fixed testbed stack (C13).
- Recipe search: the Qwen3.5-4B sweep (C37) and the lr 2e-4 rerun of the 9B (C36).
- A GRPO variant with a cross-prompt baseline and verifiable rewards (`shao2024deepseekmath`) on E4B: 51 steps, no
  accuracy change (C38); appendix.

### 8 Verifiable inference
- The zkVM proof of the LP check is dropped (C19). This section reports FlashProve, a ZK proof of inference ported
  to the A100, measured on its own test model only; soundness is the program's own accounting, hiding is void on
  the shared testbed (C40).
- Integer-model fidelity, the precondition for proving our own models: token disagreement of 8-bit integer
  replays with bf16 (C41).
- Table T8.

### 9 Testbed and reproducibility
- BELLA II (`redclara-bella2`) testbed constraints that shaped the design: JupyterLab-only sessions, no scheduler, session time limits,
  idle shutoff, work folder synced to a remote store at session end.
- Checkpoint/resume protocol and its verification (C20).
- Upload bundle contents and the open-data-only rule (C21); outputs packed before session end (C30).
- Session accounting: A100 hours, sessions, resumes, throughput (C24); Table T6.

### 10 Evaluation
- Released benchmark: the governance held-out splits (test-template, test-country, test-year), construction,
  licences, per-item licence records (C32); Table T9. The cited-accuracy bench in `evals/bench` goes to an
  appendix unless it is run (C16).
- Metrics: strict accuracy (every figure of the gold answer), core accuracy and figure recall (C14), citation
  coverage and precision (C15), numeral grounding (C12), format (C11).
- Conditions: base closed-book, base + tools zero-shot, base + tools 9-shot, LoRA + tools; frontier models
  zero-shot and 9-shot (C33).
- Main results: Qwen3.5-9B (C14), frontier models paired on gov-sft-v2 (C33), the tool-declaration fix in the
  testbed eval (C42), E4B vs 12B (C34), Qwen vs Gemma paired on matched items (C35), lr 2e-4 vs 1e-4 (C36), E4B
  at lr 2e-4, paired differences from Opus and Grok 9-shot on v1 that include zero (C43), budget and memo by
  subtype, memo strict as a guess of an unnamed context indicator (C39); appraisal targets rewritten in gov-sft-v3:
  appraisal 3 to 12 of 14, fiscal balance written in the wrong unit (C46). Table T5, Table T12.
- Weak and negative results to the appendix: 4B sweep (C37), GRPO (C38).

### 11 Limitations
- Determinism measured on the key host only; decoding repeatability on 28 items and confounded by a code change; no
  claim across hardware (C1, C13). The stock aarch64 highspy wheel fuses multiply-adds, moves a ranging value by one
  ulp and changes the hashes; an unfused sdist build restores the x86_64 bytes (C47).
- MILP gap not always closed; LP certificates above the exact limit carry tolerances (C3, C4).
- Encrypt at rest does not protect a live session: plaintext and the job key sit in node memory and tmpfs,
  readable by an admin with access during the session (C31).
- CKKS is approximate and IND-CPA only: not IND-CPA^D, so decrypted results are not returned to the evaluator
  without further countermeasures (C26); the aggregate error bound is a heuristic (C27).
- Encrypted inference covers a small poly-activation MLP and one attention block on CPU, not the planner LLM;
  poly activations cost accuracy that is reported, not hidden (C28).
- MPC security is the protocol's under its stated adversary model, implementation not audited (C18); loopback
  numbers say nothing about WAN latency (C29).
- The case for encrypted inference is a position supported by measurements, not a proof (C25); FlashProve
  proves a test model only and its soundness figures are the program's own (C40).
- One-month pilot: five governance LoRA SFT runs on two data versions (C14, C34-C36, C43), one 51-step GRPO run
  (C38), a sweep scored on 48 dev items (C37); one benchmark family built from templates over open data (C32);
  the Qwen and Gemma runs used different item sets, so their comparison is paired on 259 matched items only (C35);
  memo strict needs a guess of the context indicator (C39); the two E4B runs differ in code commit as well as learning rate
  (C43); with the tools declared, the v2 adapter builds the appraisal tool's input wrongly (C42); the v3 targets fix
  appraisal and the same adapter writes the fiscal balance as a fraction, a cause not isolated by ablation (C46).

### 12 Ethics and data governance
- Data used where: open/synthetic on the testbed (C21); training data provenance and the no-model-output
  rule (C22); frontier outputs are eval-only (C33).
- Memorization and canary tests dropped: the released adapters trained only on open or synthetic data (C23).
- Public-room property of the testbed (testbed administrators can read everything) and what that excludes; only public or
  synthetic data in the clear on the testbed GPUs, outputs encrypted at rest (C30).
- Datasheets for the governance set and the bench (`gebru2021datasheets`), model cards for the adapters and the
  encrypted-inference models (`mitchell2019modelcards`); licence of adapters trained on V-Dem items (C32).

### 13 Implications and opportunities
- Opens each part with the result it rests on; every forward-looking statement is marked as a direction, not a
  finding.
- Public institutions: a small open model whose paired differences from frontier models include zero on these
  tasks (C14, C33, C43) trains and
  runs on one A100 a research network already has (C24); figures come from the certified core and carry receipts,
  so an auditor checks the number, not the model (C2, C4, C9, C10); where it still fails: input construction,
  appraisal on v2 (C42) and the fiscal balance's unit on v3 (C46), and memo (C39).
- Regional research networks: what fit the testbed's constraints (C20, C21, C30) and what did not (C38, private
  data); a second phase on RedCLARA / BELLA: more countries and series, consented Spanish and Portuguese
  real-question sets, private data with DP on an institution's own GPU only (C31, C23), longer sessions.
- Investment and policy analysis: certified allocation, appraisal and debt paths as auditable building blocks
  (C1, C4, C5); the deterministic-core pattern confines model error to the call and its input (C12, C42, C46); IO
  multipliers as the next interface (C6).
- Verifiable and encrypted computation: what is measured (C17, C25-C29, C40, C41) with its labels as in the
  claims table (C18, C26), and what would make it practical: CKKS on GPU, IND-CPA^D, dealer-free WAN 2PC, 16-bit
  activations in FlashProve.
- Decisions this supports and does not support, each tied to a measured family score or failure (C5, C39, C42,
  C46).
- Opportunities: five next experiments, each with what it needs and the result that would change our view
  (input unit checks, real questions, cross-machine determinism, WAN 2PC, DP training).

### 14 Conclusion
- Restate what is proven vs measured vs obfuscation, by claim id: proven under stated assumptions (C2, C7, C9,
  C18, C26, C31), measured (C14, C27, C28, C29, C33-C36), position (C25); no claim is currently labelled
  obfuscation.
- Next steps: a governance set that names the memo context indicator and states divisibility, a unit check on core
  inputs (C46), longer GRPO,
  cross-machine determinism, private-data training on own GPU with DP, WAN MPC numbers, encrypted inference of
  larger blocks and on GPU.

### 15 Code, data and model availability
- Unnumbered (`\section*`), after the conclusion. What each artefact is and its licence as §12 states it: benchmark
  files CC BY-SA 4.0 (WB series CC BY 4.0, V-Dem CC BY-SA 4.0), `evals/bench` CC BY 4.0, adapters CC BY-SA 4.0
  beside the base model's Apache-2.0; code licence Apache-2.0; code on GitHub (`0xcush/clara`), benchmark on Hugging Face
  (`kux42/clara-gov-sft`), adapters on Hugging Face (`kux42/clara`), checked by sha256 against the pins in
  `bella/jobs/eval-*.toml`; frontier transcripts scored, not released (C22, C30, C32, C33).

### 16 Acknowledgements
- Unnumbered, before the bibliography. The RedCLARA / CEDIA BELLA II testbed (A100 sessions, at most two at once
  across the pilot's users, operator read access as disclosed in §12); no other party is named.

### Appendix: Additional results
- Weak and negative results moved from Evaluation: the Qwen3.5-4B sweep (C37), GRPO on E4B (C38); the
  appendix rows of Table T12.

### Appendix: Operating the system
- For operators and auditors: the request path as a numbered procedure with the artefact and digest each step emits
  (Table T13), offline re-verification of a receipt and of a core certificate (C7, C9, C2, C47), failure modes and
  the system's response (Table T14; C4, C10, C39, C42, C46), measured costs (C3, C10, C24, C28, C29, C48), hardware
  and licence constraints (C22, C32, C47), and the checks to run before relying on an answer (Table T15).

### Appendix: Reproduction
- Per table of the paper: experiment id, host, entry point and command; data and model pins by revision (Table
  T16); seeds and determinism conditions (C1, C5, C13, C20, C47); recorded runtime on the BELLA II A100 and the key host
  (C24, C48).

### Appendix: Error analysis
- The 36 strict misses of the Qwen3.5-9B lr 2e-4 adapter (gov-sft-v2, every tool declared) by cause, from Table
  `tab:app-family-qwen` and the paper only: input construction (C42), the memo's unnamed context (C39),
  declined answerable items (C44), unclassified; errors strict does not count (C10, C11, C12); how gov-sft-v3 moves
  them (C46); what each type means for a decision maker. Table T17.

### Appendix: Claims table
- Table T1 (`tab:claims`), generated by `paper/scripts/claims_table.py` into `paper/build/t1.tex` and input by
  `main.tex` when present.
## Claims table

| id | claim | section | evidence (lane, artefact path, experiment) | status | label |
|---|---|---|---|---|---|
| C1 | Core outputs are byte-identical for identical inputs on the key host (x86_64, Python 3.11.17, numpy 2.4.6, highspy 1.15.1): each of the 12 instances of the determinism suite has one output hash over 5 in-process solves and a fresh subprocess. The suite has run on the key host only. Across machines: the 114 core calls the gov-sft-v2 adapters made on the BELLA II node during evaluation re-solve on the key host to the same output hash (receipts, C10). | 4 | core; `core/bench/run.py`, `core/bench/compare.py`, `core/tests/test_determinism.py`, `core/tests/test_repeatability.py`, `core/tests/fixtures/`; result: paper Sec. 4; E1 | backed | measured |
| C2 | A certificate the checker accepts implies the LP allocation is optimal: in exact mode (n + m <= 200, reported basis) the exact vertex and duals are primal and dual feasible in rational arithmetic with gap exactly 0; above that limit (tolerance mode) primal, dual-sign and stationarity residuals are within tol = 1e-9 of the data scale and complementarity and gap residuals within tol of the objective scale, which gives optimality up to those residuals only; no bound on the gap to the true optimum is derived. Assumes the checker implements these conditions as written. Argument: LP duality. | 4 | core; `core/clara_core/lp/certify.py`, `core/tests/test_certify.py`, `core/tests/test_independence.py`; definitions: `core/README.md`, Certificate; argument in §4 | backed | proven |
| C3 | Every instance of the determinism suite (12 hand-worked LP and MILP budget fixtures; none from open budget data) returns a certificate the independent checker accepts: 12 of 12 certified on the key host; residuals and gap per instance are in the T2 output. | 4 | core; `core/bench/run.py`, `core/tests/fixtures/`, `core/tests/test_bench.py`; result: paper Sec. 4; E2 | backed | measured |
| C4 | MILP outputs carry a checker-verified incumbent (integer columns snapped and listed, zero violation in exact arithmetic) and a bound from the certified LP relaxation; HiGHS's own bound and gap are reported under `solver_claims` and never used as proof; a nonzero certified gap is stated. | 4 | core; `core/clara_core/milp/certify.py`, `core/tests/test_milp.py`, `core/bench/run.py`; definitions: `core/README.md`, MILP certificate; result: paper Sec. 4; E2 | backed | measured |
| C5 | The seeded policy environment replays an identical trajectory for a fixed seed and input, and a different seed changes the shocks. | 4 | core; `core/clara_core/simenv.py`, `core/tests/test_simenv.py::test_replay_is_deterministic_and_the_seed_changes_the_shocks`; E3 | backed | measured |
| C6 | Input-output multipliers computed by the core match a published open reference table within stated tolerance. | 4 | core; no IO module in `core/clara_core/` (a core IO module and reference test do not exist yet); the `fhe` lane's `io` workload checks CKKS against its own exact reference, not a published table (`fhe/README.md`, Workloads); E3 | planned | measured |
| C7 | Assuming Ed25519 is EUF-CMA secure, SHA-256 is collision resistant and the verifier holds the signer's real public key, changing any bound field of a receipt (every statement and predicate field is in the DSSE-signed payload bytes) makes verification fail; argued on paper, not machine-checked. Fields only the signer asserts (model name, code commit, which chunks are cited) are bound but checked against nothing outside the receipt. | 6 | receipts; `receipts/clara_receipts/receipt.py`, `receipts/clara_receipts/dsse.py`, `receipts/verify/clara_receipts_verify/check.py`; argument: `receipts/THREAT_MODEL.md`, Proven (1) and Not proven | backed | proven |
| C8 | Every single-field mutation the receipt schemas generate, and every re-signed proof mutation, is rejected by the verifier, which shares no code with the producer. | 6 | receipts; `receipts/tests/test_tamper.py`, `receipts/tests/mutations.py`, `receipts/tests/test_independence.py`; `receipts/THREAT_MODEL.md`, Proven; E4 | backed | measured |
| C9 | Each cited chunk's inclusion proof, checked strictly by RFC 9162 section 2.1.3.2 against the signed snapshot root and signed tree size, verifies only if the chunk is the leaf at that index of the tree the signer committed to, up to a SHA-256 collision. | 6 | receipts; `receipts/clara_receipts/merkle.py`, `receipts/verify/clara_receipts_verify/merkle.py`, `receipts/tests/test_merkle.py`, `receipts/tests/test_strict_inclusion.py`, `receipts/tests/vectors/merkle/`; argument: `receipts/THREAT_MODEL.md`, Proven (2) | backed | proven |
| C10 | Receipts on the three gov-sft-v2 tools-lora runs (Qwen3.5-9B lr 2e-4, Qwen3.5-4B, Gemma 4 E4B; a throwaway signing key): every answer receipted and verified (224, 222, 203), 0 multi_root, 0 core mismatch over 114 bound core outputs; 3 and 1 unresolved citation tokens (9B, E4B), left unbound; receipt median / p95 2908 / 5120 B, 2908 / 5124 B, 2872 / 5124 B; sign median 1.652, 1.622, 1.623 ms; verify median 45.054, 46.923, 45.504 ms. | 6 | receipts + evals; `evals/attest/run.py`, `evals/tests/test_attest.py`; result: paper Sec. 6; E5 | backed | measured |
| C11 | Format rate of the LoRA adapters on the 300 held-out items (format = every pre-answer line is a tool call that parses and validates against the tool schemas, and the final answer opens with a known tag): E4B 0.98 and 12B 0.93 (gov-sft-v1), Qwen3.5-9B 0.970 at lr 1e-4 and 0.980 at lr 2e-4 (gov-sft-v2, earlier tool declaration) and 0.940 at lr 2e-4 with the vertical tools declared (C42), E4B after GRPO 0.993. Base-model format rates are not recorded. | 7 | evals + training; `training/clara_train/reward.py`, `evals/agent/scoring.py`, `evals/agent/report.py`; result: paper Sec. 7; Qwen3.5-9B governance eval; Qwen3.5-9B at lr 2e-4; Qwen3.5-9B with the vertical tools declared; GRPO E4B eval; E7 | backed | measured |
| C12 | Citation faithfulness, the share of cited numbers that equal the cited record (`python -m agent.trust` on each system's transcript, the same 300 gov-sft-v2 items as C14 and C33): Qwen3.5-9B tools-lora 0.986 (1731 of 1756; 8 of 299 answers with an unfaithful number), 9B base nine-shot 0.929 (1598 of 1721; 37 of 276), Qwen3.5-4B 0.987 (1642 of 1664; 4 of 299), Gemma 4 E4B v2 0.815 (1149 of 1410; 22 of 300), Opus zero-shot 0.969 (1713 of 1768; 22 of 292), Opus nine-shot 0.972 (1975 of 2031; 19 of 298), Grok zero-shot 0.993 (2585 of 2603; 9 of 295), Grok nine-shot 0.996 (1941 of 1949; 6 of 297). Measured on cited numbers only, not on every number in an answer. Training targets pass the `ungrounded_number` gate by construction. | 7 | evals; `training/clara_train/reward.py`, `evals/agent/trust.py`, `training/clara_train/gates.py`; result: paper Sec. 7; E8 | backed | measured |
| C13 | Repeated greedy decoding on the A100: two E4B eval sessions on different days (code b4bb43a and bd2c06d) share 28 items; messages are identical on 28 of 28 for tools-lora and closed-book and on 4 of 28 for tools-base, whose differences all start at message 2 (a code change between the commits, not decoding noise); accuracy is equal on 28 of 28 in all three. Confounded by code_commit; no cross-hardware claim. | 7 | bella + evals; `evals/tables/repeat.py`, `evals/tests/test_tables_repeat.py`, `bella/eval_job.py`; result: paper Sec. 7; E9 | backed | measured |
| C14 | Strict accuracy (every figure of the gold answer; citations not checked, see C15) of Qwen3.5-9B on the 300 held-out gov-sft-v2 items, greedy, with the appraisal and fiscal tools declared (C42): LoRA + tools at lr 2e-4 0.880 [0.840, 0.917] (core 0.903, format 0.940, figure recall 0.922); base + tools 9-shot 0.597 [0.540, 0.650] (core 0.643); paired LoRA - base 9-shot +0.283 [+0.230, +0.340]. From the earlier run, whose tool declaration lacked appraisal and fiscal: base + tools zero-shot 0.020 [0.007, 0.037] (not re-run); base closed book 0.030 [0.013, 0.050] (no tools, so unaffected); LoRA + tools at lr 1e-4 0.813 [0.767, 0.857]. The held-out splits are the released benchmark. | 10 | evals + bella; `bella/jobs/eval-qwen3-5-9b-gov.toml`, `bella/jobs/eval-qwen3-5-9b-gov-lr2.toml`, `bella/jobs/eval-qwen3-5-9b-gov-lr2v.toml`, `bella/eval_job.py`, `evals/agent/run.py`, `evals/agent/rescore.py`, `evals/tables/compare.py`; result: paper Sec. 10; Qwen3.5-9B at lr 2e-4; Qwen3.5-9B with the vertical tools declared; Scope decisions; E8 | backed | measured |
| C15 | Citation coverage and precision per system on the same held-out items, mean over the 300 gov-sft-v2 items of the per-item scorer components (node scorer for testbed runs, the local runner's for the frontier runs; same `evals/agent/scoring.py`): Qwen3.5-9B LoRA lr 2e-4 0.924 / 0.992, Qwen3.5-4B LoRA 0.936 / 0.997, Gemma 4 E4B LoRA gov-sft-v2 0.824 / 0.970, Qwen3.5-9B base 9-shot 0.818 / 0.902, Opus 9-shot 0.953 / 0.993, Grok 9-shot 0.941 / 0.990, Opus zero-shot 0.887 / 0.973, Grok zero-shot 0.877 / 0.983. Also recorded for the Qwen3.5-4B sweep's 48 dev items (C37). | 10 | evals; `training/clara_train/reward.py`, `evals/agent/scoring.py`, `evals/agent/report.py`; result: paper Sec. 10; E8 | backed | measured |
| C16 | Every item of the cited-accuracy bench (`evals/bench`, an appendix benchmark unless it is run) is open-licensed or synthetic and carries a source URL and licence record. The checker exists; no audit of a built bench is recorded. | 10 | evals; `evals/bench/check_manifest.py`, `evals/bench/DATASHEET.md`, `evals/tests/test_check_manifest.py`; E13 | in progress | measured |
| C17 | 2PC inference of the `fhe/` polynomial MLP (the weights of C28's MLP) on 512 inputs matches the plaintext polynomial model: argmax agreement 1.0000, accuracy 0.9629 for both, max abs logit error 1.87e-4 (mean 1.52e-5), 5 runs. The attention block is not run under 2PC. | 5 | mpc; `mpc/twopc/bench.py`, `mpc/twopc/clara_twopc/protocol.py`, `mpc/twopc/tests/test_mlp.py`; result: paper Sec. 5; E10 | backed | measured |
| C18 | Under semi-honest, static corruption of at most one of the two online parties (P0 holds the weights, P1 the inputs), with Beaver triples from a trusted dealer assumed not to collude with either party, additive sharing over Z_2^64 and SecureML local truncation (per-truncation failure probability 2^-23), one party's view of the 2PC MLP inference reveals nothing about the other's inputs or weights beyond the output logits and public shapes. Security is the protocols' simulation argument, inherited, not re-proven; the implementation is not audited. | 5 | mpc; `mpc/THREAT_MODEL.md`, `mpc/twopc/clara_twopc/beaver.py`, `mpc/twopc/clara_twopc/truncate.py`, `mpc/twopc/tests/test_truncate.py`; argument in §5 citing Beaver (CRYPTO 1991) and Mohassel and Zhang (S&P 2017) | backed | proven |
| C19 | Not pursued: a zkVM proof that the LP certificate check ran on committed inputs. §8 reports FlashProve instead (C40). | 8 | mpc; no zkVM code; paper Sec. 8; E11 dropped | planned | measured |
| C20 | BELLA II runs start from committed job configs and resume across sessions. In the CPU drills, resuming after a SIGKILL inside an optimizer step or after the SIGTERM drill is bit-identical to the uninterrupted run, and a checkpoint whose sha256 mismatches the record is skipped. On the A100, lora-gemma-4-12b-dolly (3 sessions, 4.0 h of step time) and sft-qwen3-5-9b-gov (3 sessions, 4.4 h of step time) finished across session boundaries, and the 12B governance eval resumed from the hub after a session dropped on the testbed side. No bit-identical comparison against an uninterrupted A100 run. | 9 | bella + training; `bella/lora.py`, `bella/hub.py`, `bella/jobs/`, `bella/tests/test_lora_resume.py`, `bella/RUN_CONTRACT.md`; result: paper Sec. 9; Governance eval: E4B and 12B done (Delivery); E6 | backed | measured |
| C21 | Every bundle uploaded to the testbed is cut from a clean git commit and passes the bundle gate (`bella/gate.py`, enforcing the open-data-only upload rule) file by file (plain source or config text, size limit, secret-pattern scan, no symlinks, a real recipient), re-checked on the node. The gate does not check licences, and a secret spelled in an encoding the scan cannot see is not caught. | 9 | bella; `bella/manifest.py`, `bella/gate.py`, `bella/tests/test_manifest.py`, `bella/tests/test_bundle_cut.py`; limits: `bella/THREAT_MODEL.md`, Not protected; every run in paper Sec. 9; E13 | backed | measured |
| C22 | The governance training sets are written by our own code from open data (World Bank WDI/WGI series, CC BY 4.0; V-Dem v16, CC BY-SA 4.0) and synthetic budget programmes, each output file with a provenance record; the build refuses any cell without its source's licence record, and no model output enters the set. | 12 | training; `training/clara_train/build.py`, `training/clara_train/gates.py`, `training/clara_train/fetch.py`, `training/sources/manifest.json`, `training/sources/vdem_manifest.json`, `training/DATASHEET.md`, `training/tests/test_gates.py`; result: paper Sec. 12 | backed | measured |
| C23 | Not pursued: canary exposure and extraction tests on the fine-tuned weights. Not applicable: the released adapters trained only on open or synthetic data. | 12 | training; none; paper Sec. 12; E12 dropped | planned | measured |
| C24 | Testbed accounting per run: sessions, A100 hours, throughput and GPU memory (e.g. sft-qwen3-5-9b-gov-lr2: 1 session, 4.3 h of step time, median 721 tok/s, GPU 27.5 GB). Numbers are recorded per run from the decrypted run records; no generator for Table T6 exists. | 9 | bella; `bella/report.py`, `bella/lora.py`; numbers: paper Sec. 9; no T6 generator; E6 | in progress | measured |
| C25 | Position: for public budget and investment decisions in LatAm, sensitive fiscal inputs, shared public compute (testbed administrators can read everything) and data sovereignty justify computing on encrypted data; argued from the costs measured in C27-C29 (key-host CPU and loopback only) against plaintext, not a security result. | 5 | paper + fhe + mpc; measurements in `fhe/README.md` and paper Sec. 5; no T10 generator; E14, E15, E10 | in progress | measured |
| C26 | Under decision-RLWE at the TenSEAL 0.3.18 (SEAL) parameters, N = 2^14 with the modulus chain within the 128-bit classical HomomorphicEncryption.org bound (SEALContext built with tc128), and honest-but-curious parties, CKKS is IND-CPA: an evaluator holding ciphertexts and evaluation keys but not the secret key learns nothing about the encrypted inputs beyond their size. Not IND-CPA^D: no noise flooding is applied, so decrypted outputs go only to the key holder. In the measured runs key holder and evaluator share one process, so those runs measure cost and error, not protection. | 5 | fhe; `fhe/clara_fhe/backend.py`, `fhe/bench_infer.py` (per-row `security_label`), `fhe/tests/test_backend.py`; argument: `fhe/README.md`, Security statement, citing `cheon2017ckks`, `lyubashevsky2010rlwe`, `li2021indcpad` | backed | proven |
| C27 | CKKS aggregates and indicators (weighted sums, budget totals over certified `clara_core` optima, a linear model, IO multipliers as L f and as a truncated Neumann series) on key-host CPU with TenSEAL decrypt within an error bound predicted from the parameters; the bound is a heuristic (CLT independence plus two stated assumptions), so the measured error over the bound is reported per run (1.01e-3 to 7.20e-2 in the recorded key host benchmark, Table T11) and the bench fails above 1. Budget totals are checked against the core's exact vertex. | 5 | fhe; `fhe/clara_fhe/agg.py`, `fhe/clara_fhe/bounds.py`, `fhe/bench.py`, `fhe/tests/test_agg.py`; result: `fhe/README.md`, Error bounds; E14 | backed | measured |
| C28 | CKKS encrypted inference on key-host CPU with TenSEAL (N = 2^14) of the polynomial-activation MLP (64-32-10) and the layernorm-free attention block (8 tokens, d = 8): accuracy original / poly / encrypted 0.9648 / 0.9629 / 0.9629 (MLP) and 0.7617 / 0.8262 / 0.8262 (block) on 512 inputs, 5 runs with fresh keys; median per-run max abs encryption error 4.23e-7 (MLP, range 3.88e-7 to 5.45e-7) and 2.63e-4 (block, range 1.37e-4 to 6.40e-4); one pass over the 512-input batch takes a median 10.7 s for the MLP (20.8 ms per input amortised) and 16.0 s for the block at a key-host load of 13 to 18, against 3.6 ms and 15.7 ms for the plaintext polynomial pass. The A100 run is dropped this month. | 5 | fhe; `fhe/clara_fhe/infer.py`, `fhe/clara_fhe/models/`, `fhe/clara_fhe/train.py`, `fhe/bench_infer.py`, `fhe/MODEL_CARD.md`, `fhe/tests/test_infer.py`; result: paper Sec. 5; `fhe/README.md`, Encrypted inference; scope: paper Sec. 5; E15 | backed | measured |
| C29 | 2PC inference of the same MLP, three processes (dealer, P0, P1) on the key host over loopback, one batch of 512 inputs: 1.20 ms per input median amortised over the batch (p95 1.45), 17 rounds for the batch, bytes sent dealer 5,889,884, P0 2,046,577, P1 2,289,066. Loopback numbers say nothing about WAN; no WAN run. | 5 | mpc; `mpc/twopc/bench.py`, `mpc/twopc/clara_twopc/net.py`, `mpc/twopc/tests/test_counts.py`; result: paper Sec. 5; `mpc/THREAT_MODEL.md`, What loopback numbers are not; E10 | backed | measured |
| C30 | Every file a testbed run leaves is either an age file with the two X25519 stanzas bella writes (key host and job recipient) or on the cleartext policy list, checked file by file: on the node by the preflight before the push to the remote store (structure only) and on the key host by the staged check with the identity. The checks exist; running the preflight before a push is procedural, and no per-run audit result is recorded. | 5 | bella; `bella/pack.py`, `bella/pack-policy.toml`, `bella/preflight.py`, `bella/manifest.py`, `bella/tests/test_pack.py`, `bella/tests/test_preflight.py`, `bella/tests/test_plaintext_scan.py`; E16 | in progress | measured |
| C31 | Packed outputs are confidential in storage, on Hugging Face and in the push to the remote store: age (X25519, HKDF-SHA-256, ChaCha20-Poly1305; pyrage 1.4.0) to two recipients, the key-host identity, which never leaves the key host, and a per-job identity made on the operator's machine and present on the node only in tmpfs and process memory during the session. Proven for file content under age's assumptions. No sender authentication (anyone with the public recipients can write a valid file), and no protection against root or an admin during a live session. | 5 | bella; `bella/crypto.py`, `bella/pack.py`, `bella/hub.py`, `bella/keys/recipient.txt`, `bella/tests/test_crypto.py`; argument: `bella/THREAT_MODEL.md`, Protected and Not protected; draft: `paper/drafts/threat-model-at-rest.md` | backed | proven |
| C32 | Governance set: 15 World Bank WDI/WGI series (CC BY 4.0) and V-Dem v16 (CC BY-SA 4.0, vdemdata commit f4dd269), so files and adapters trained on them are CC BY-SA 4.0. v1: 5,000 train / 2,000 dev items plus three held-out test splits of 1,000 each: test-template (unseen phrasings), test-country (ATG, DOM, LCA, VCT), test-year (2022-2023). Every target is written by our code from tool results, and every item's `licences` names every licence of its text. gov-sft-v2 (revision 57f84fd5) adds the appraisal and fiscal verticals. The held-out splits are the released benchmark. | 10 | training; `training/clara_train/build.py`, `training/clara_train/gates.py`, `training/clara_train/templates.py`, `training/tests/test_splits.py`, `training/DATASHEET.md`; result: paper Sec. 10; Since 2026-11-16; Scope decisions | backed | measured |
| C33 | Frontier baselines on the 300 gov-sft-v2 held-out items with the tools declared, the same 9 shots, current scorer, strict, paired with the Qwen3.5-9B LoRA lr 2e-4 (0.880, C42): Claude Opus 9-shot 0.893 [0.860, 0.927] (core 0.937), Opus - Qwen +0.013 [-0.030, +0.060]; Grok 4.7 high 9-shot 0.857 [0.813, 0.897] (core 0.900), -0.023 [-0.063, +0.017]; Opus zero-shot 0.760 [0.710, 0.807] (core 0.817), -0.120 [-0.170, -0.070]; Grok zero-shot 0.733 [0.683, 0.783] (core 0.787), -0.147 [-0.197, -0.093]; Opus 9-shot - Grok 9-shot +0.037 [-0.007, +0.083]; Grok 9-shot - Grok zero-shot +0.123 [+0.083, +0.163]. Given nine examples, the 9B adapter's paired differences from both include zero at n = 300 (no equivalence is claimed); zero-shot it is above both. On the 267 items of the nine families that had a shot the 9B adapter scores 0.929 against 0.888 (Opus 9-shot) and 0.876 (Grok 9-shot), paired -0.041 [-0.082, -0.004] and -0.052 [-0.094, -0.011]; on the three families without a shot (appraisal, fiscal, health) the frontier models lead (paper Sec. 10; Grok 4.7 high (Cursor CLI 2026.11.13) 0.773 [0.727, 0.820] zero-shot and 0.870 [0.830, 0.907] 9-shot; zero-shot through orch llm (OpenRouter, ZDR): Kimi K3 0.690, DeepSeek V4 Pro 0.620, Qwen 3.8 0.520, GLM 5.3 0.440. The E4B LoRA (0.807) is close to the frontier models zero-shot and behind them with 9 examples; budget is where they lead most (Opus 9-shot 0.833 strict against E4B 0.000). Frontier outputs are eval-only. | 10 | evals; `evals/agent/backends.py`, `evals/agent/run.py`, `evals/agent/rescore.py`, `evals/tables/compare.py`, `evals/tests/test_agent_sub_backends.py`, `bella/jobs/eval-qwen3-5-9b-gov-lr2v.toml`; result: paper Sec. 10; Qwen3.5-9B with the vertical tools declared; E17 | backed | measured |
| C34 | Gemma 4 E4B against 12B, same SFT recipe, the same 300 gov-sft-v1 held-out items (three splits, 100 each, stratified by family x language), greedy, current scorer, strict: LoRA + tools 0.807 [0.763, 0.850] (`evals/tables/compare.py`, 2000 resamples, seed 0) vs 0.777 [0.730, 0.823], paired 12B - E4B -0.030 [-0.073, +0.010]; base + tools 9-shot 0.563 vs 0.200; zero-shot 0.007 vs 0.003; closed book 0.053 vs 0.010. The 12B is not ahead of E4B, which has about two thirds of the 12B's parameters (7.94B against about 12B total parameters). The 12B's 9-shot score is a format failure: its base model opens Gemma's thought channel on 290 of 300 items. | 10 | evals + bella; `bella/jobs/sft-gemma-4-e4b-gov.toml`, `bella/jobs/sft-gemma-4-12b-gov.toml`, `bella/jobs/eval-gemma-4-e4b-gov.toml`, `bella/jobs/eval-gemma-4-12b-gov.toml`, `evals/agent/rescore.py`; result: paper Sec. 10; E8 | backed | measured |
| C35 | Qwen3.5-9B LoRA (lr 1e-4) against the Gemma adapters, paired strict on the 259 of 300 items whose question and gold answer match between gov-sft-v1 and v2: tools-lora Qwen - E4B +0.066 [+0.031, +0.104] and Qwen - 12B +0.104 [+0.062, +0.151]; tools-base-k9 +0.081 [+0.019, +0.139] and +0.463 [+0.394, +0.533]. | 10 | evals; `evals/tables/compare.py`, `evals/tests/test_tables_compare.py`; result: paper Sec. 10; E8 | backed | measured |
| C36 | Qwen3.5-9B at lr 2e-4 against lr 1e-4 (all else the 9B recipe; the 4B sweep winner's change), the same 300 gov-sft-v2 items, tools-lora, sdpa in both: strict 0.843 [0.800, 0.883] vs 0.813 [0.767, 0.857], paired +0.030 [+0.003, +0.057], an interval that only just excludes zero; core 0.880 vs 0.857; format 0.980 vs 0.970. The gain comes from budget, summary and lookup. Both runs used the earlier tool declaration, which lacked appraisal and fiscal (C42), so this is a paired comparison within that environment and their appraisal and fiscal scores measure the prompt, not the model. | 10 | bella + evals; `bella/jobs/sft-qwen3-5-9b-gov-lr2.toml`, `bella/jobs/eval-qwen3-5-9b-gov-lr2.toml`, `bella/eval_job.py`, `evals/tables/compare.py`; result: paper Sec. 10; E8 | backed | measured |
| C37 | Qwen3.5-4B LoRA sweep: eight runs at a 2M-token budget each, scored on 48 dev items (4 per family), ranked by the pre-registered key (macro dev loss): lr-double (lr 2e-4) first at 0.1023, baseline 0.1281. On 48 items the accuracy spread (0.417 to 0.500) is inside the 95% interval of any one run (baseline 0.354 to 0.646), so the scripted metrics do not separate the configs; lr-double has the lowest citation precision (0.833). Weak result, appendix. | 7 | bella + training; `bella/sweep_job.py`, `bella/jobs/sweep-qwen35-gov.toml`, `bella/tests/test_sweep_job.py`; result: paper Sec. 7; E18 | backed | measured |
| C38 | A GRPO variant with a cross-prompt baseline on E4B from the SFT adapter (step 312): 51 steps, each drawing four prompts with one rollout per prompt (`training/clara_train/sample.py`, on seed, step and member), advantages standardised across the four prompts; mean reward by thirds 0.652, 0.662, 0.711 (least-squares slope 0.0014 per step, noisy at four rollouts per step; 3 steps with zero reward spread; 36 of 204 rollouts dropped as too long). On the same 300 gov-sft-v1 items strict 0.800 [0.757, 0.843] against SFT 0.807 [0.763, 0.850], paired -0.007 [-0.030, +0.013]; the policy answers more (232 against 213) and abstains or clarifies less. No accuracy change for this variant at this length; the run drew one sample from each of four prompts, so the baseline is a mean across prompts; weak result, appendix. | 7 | training + bella; `training/clara_train/grpo.py`, `training/clara_train/reward.py`, `bella/grpo_job.py`, `bella/jobs/grpo-gemma-4-e4b-gov.toml`, `bella/jobs/eval-gemma-4-e4b-grpo.toml`, `evals/tables/compare.py`; result: paper Sec. 7; GRPO E4B eval; E19 | backed | measured |
| C39 | Budget and memo by subtype (tools-lora): budget strict is reachable (12B 0.556; Qwen3.5-9B 9 of 14 feasible items at lr 1e-4 and 14 of 14 at lr 2e-4), so E4B's 0 of 13 feasible items strict (7 core) at lr 1e-4 is a model gap at that learning rate; at lr 2e-4 E4B's budget family reaches 0.389 strict (C43). Memo strict needs a guess: the memo builder draws its context indicator at random from four series (`MEMO_CONTEXT`) among those with data for that country and year, and the question does not name it, so strict credit needs the model to guess the series, helped only by which series have data; core does not depend on the draw (Qwen3.5-9B lr 2e-4: memo 0 of 12 strict and 11 of 12 core). The Qwen3.5-4B's memo strict, 7 of 12, is above a one-in-four guess, consistent with the model having learnt which series the builder can draw. The paper reports both, strict as pre-registered. | 10 | evals + training; `evals/tables/subtype.py`, `evals/tests/test_tables_subtype.py`, `training/clara_train/build.py` (MEMO_CONTEXT); result: paper Sec. 10; Qwen3.5-9B at lr 2e-4 | backed | measured |
| C40 | FlashProve (ZK proof of inference, Apache-2.0, built for H100 sm_90) ported to the testbed A100 (sm_80): on FlashProve's own test model (made-up weights, test-only build) commit passed, prove took about 1.5 s for a 4.2 MB proof and the verifier accepted it. Soundness by the program's own accounting, 126 bits with proof-of-work and 96.5 without, is not a security level; hiding is void on the shared testbed. No model of ours is proved. | 8 | mpc; `mpc/flashprove/UPSTREAM`, `mpc/flashprove/sm80.patch`, `mpc/flashprove/build.sh`, `mpc/flashprove/cells/smoke_cell.py`, `mpc/flashprove/cells/`; result: paper Sec. 8; `mpc/flashprove/README.md`, Results and Security labels | backed | measured |
| C41 | Integer-model fidelity against bf16, token disagreement on reply positions: E4B 0.019 at w8/a16 and 0.162 at w8/a12; 12B 0.007 and 0.337. 8-bit weights with 16-bit activations keep the greedy reply token in at least 98% of reply positions (0.055 and 0.227 over prompt and reply positions at w8/a16); 12-bit activations are too coarse. The fidelity check confirms commitments equal the records and the determinism probe is identical. | 8 | training + bella; `training/clara_train/intmodel/fidelity.py`, `training/INTMODEL.md`, `bella/fidelity_job.py`, `bella/jobs/fidelity-gemma-4-e4b.toml`, `bella/jobs/fidelity-gemma-4-12b.toml`, `bella/tools/fidelity_check.py`; result: paper Sec. 8 | backed | measured |
| C42 | The testbed eval omitted the appraisal and fiscal tools until the tool declaration was fixed; re-run with them (eval-qwen3-5-9b-gov-lr2v, the same 300 gov-sft-v2 items and 9 shots), the lr 2e-4 adapter gains +0.037 [+0.013, +0.063] strict over its earlier run (0.843 to 0.880) and base 9-shot +0.003 [-0.023, +0.030] (0.593 to 0.597); fiscal moves from 0.154 to 0.692 and appraisal stays at 0.214, 3 of 14: the three envelope items, and none of the 11 that need `appraise_projects`. Appraisal is a model error in building the tool input: on all 11 appraisal items that need `appraise_projects` the adapter's first call drops the leading year-0 benefit, the core refuses the length mismatch, and the retry shifts the flows, so the certified output is computed on wrong inputs. | 10 | bella + evals; `bella/eval_job.py`, `bella/jobs/eval-qwen3-5-9b-gov-lr2v.toml`, `evals/agent/rescore.py`, `evals/tables/compare.py`; result: paper Sec. 10; E8 | backed | measured |
| C43 | Gemma 4 E4B retrained at lr 2e-4 (all else the E4B recipe on gov-sft-v1; sft-gemma-4-e4b-gov-lr2, 312 steps in one session, final loss 0.0008), evaluated tools-lora on the same 300 gov-sft-v1 held-out items as the lr 1e-4 run (eval-gemma-4-e4b-gov-lr2, adapter step 312, eager attention, no vertical tools declared, which v1 does not have), paired with `evals/tables/compare.py` (2000 resamples, seed 0, 300 of 300 items): strict 0.863 [0.823, 0.903] (core 0.890, format 0.983) against lr 1e-4 0.807 [0.763, 0.850] (core 0.853, format 0.980), paired +0.057 [+0.030, +0.087]. Against the frontier models on v1 (C33's v1 transcripts): Opus 9-shot -0.027 [-0.070, +0.020], Grok 4.7 high 9-shot -0.007 [-0.053, +0.040], Opus zero-shot +0.083 [+0.037, +0.133], Grok zero-shot +0.090 [+0.040, +0.143]: the nine-shot differences include zero (no equivalence claimed) and it is above both zero-shot. Per family, strict, lr 2e-4 against lr 1e-4: budget 0.389 against 0.000 (n 18), summary 0.812 against 0.500 (16), abstention 1.000 against 0.955 (44), clarify 1.000 against 0.966 (29), compute 0.941 against 0.922 (51), memo 0.077 against 0.000 (13); change 0.933, comparison 0.804, health 0.833 and lookup 0.984 unchanged. Outcomes answered / abstained / clarified 218 / 52 / 30 against 213 / 51 / 33. The learning-rate change that helped the 9B (C36) helps the E4B more. The two E4B runs differ in code commit (bc9ed5e against bd2c06d) as well as learning rate; across an earlier pair of commits messages repeated on two of three conditions on 28 shared items (C13), but the eval code changed between these runs. | 10 | bella + evals; `bella/jobs/sft-gemma-4-e4b-gov-lr2.toml`, `bella/jobs/eval-gemma-4-e4b-gov-lr2.toml`, `evals/tables/compare.py`; result: paper Sec. 10; E8 | backed | measured |
| C44 | Gemma 4 E4B trained on gov-sft-v2 at lr 2e-4 (sft-gemma-4-e4b-gov-v2, 312 steps in one session) and evaluated tools-lora on the 300 gov-sft-v2 items of eval-qwen3-5-9b-gov-lr2v with every vertical tool declared (eval-gemma-4-e4b-gov-v2, adapter step 312), paired item for item with `evals/tables/compare.py` (2000 resamples, seed 0, 300 of 300 items): strict 0.790 [0.743, 0.837] (core 0.793, format 0.900) against the Qwen3.5-9B lr 2e-4 adapter's 0.880, paired E4B minus Qwen -0.090 [-0.127, -0.053]; against Opus 9-shot -0.103 [-0.153, -0.053], Grok 9-shot -0.067 [-0.117, -0.017], Opus zero-shot +0.030 [-0.020, +0.080], Grok zero-shot +0.057 [+0.007, +0.110]. The gap is concentrated: budget 0.062 against 1.000 (n 16), memo 0.000 against 0.250 (12), health 0.167 against 0.667 (6), summary 0.800 against 1.000 (15), comparison 0.791 against 0.860 (43), fiscal 0.615 against 0.692 (13); appraisal 0.214, 3 of 14, for both. E4B abstains on 59 items against Qwen's 44: both abstain on the same 37 abstention items and on 4 comparison items, and E4B also abstains on 12 of 16 budget items, 4 memo and 2 appraisal items, where Qwen abstains on no budget item and 1 memo item; of the 4 budget items E4B does not decline, 1 is correct, 2 wrong and 1 malformed. On v1 without the vertical tools the E4B lr 2e-4 adapter's differences from the frontier 9-shot runs included zero (C43); on v2 they do not. | 10 | bella + evals; `bella/jobs/sft-gemma-4-e4b-gov-v2.toml`, `bella/jobs/eval-gemma-4-e4b-gov-v2.toml`, `evals/tables/compare.py`; result: paper Sec. 10; E8 | backed | measured |
| C45 | Qwen3.5-4B trained with the 9B's lr 2e-4 recipe on gov-sft-v2 (sft-qwen3-5-4b-gov-lr2, 312 steps in one session, 4.0 h of step time, dev loss 0.220 to 0.00032) and evaluated tools-lora on the same 300 gov-sft-v2 items with every vertical tool declared (eval-qwen3-5-4b-gov-lr2, adapter step 312, sdpa), paired with `evals/tables/compare.py` (2000 resamples, seed 0, 300 of 300 items): strict 0.877 [0.837, 0.913] (core 0.887, format 0.980); 4B minus 9B -0.003 [-0.037, +0.030]; minus Opus 9-shot -0.017 [-0.063, +0.023]; minus Grok 9-shot +0.020 [-0.023, +0.067]; minus Opus zero-shot +0.117 [+0.063, +0.167]; minus Grok zero-shot +0.143 [+0.090, +0.197]; minus E4B gov-sft-v2 +0.087 [+0.043, +0.130]. Per family against the 9B: compute 0.841 against 0.932 (44), health 0.333 against 0.667 (6), change 0.933 against 1.000 (15), summary 0.933 against 1.000 (15), fiscal 0.846 against 0.692 (13), memo 0.583 against 0.250 (12), comparison 0.884 against 0.860 (43); budget 1.000 and appraisal 0.214 (3 of 14) for both. Outcomes answered / abstained / clarified 222 / 45 / 30 against 224 / 44 / 31. | 10 | bella + evals; `bella/jobs/sft-qwen3-5-4b-gov-lr2.toml`, `bella/jobs/eval-qwen3-5-4b-gov-lr2.toml`, `evals/tables/compare.py`; result: paper Sec. 10; E8 | backed | measured |
| C46 | Qwen3.5-9B trained with the lr 2e-4 recipe on gov-sft-v3, which is gov-sft-v2 with only the `appraise_projects` calls and declaration rewritten in the flows form (`training/APPRAISAL.md`; 187 of 5,000 train items changed), 312 of 312 steps over two testbed sessions (resumed from step 10, dev loss 0.245 to 0.00035), evaluated on the same 300 items (eval-qwen3-5-9b-gov-v3, tools-lora and tools-base-k9 with the same 9 shots), paired with `evals/tables/compare.py` (2000 resamples, seed 0, 300 of 300 items): strict 0.910 [0.877, 0.940] (core 0.937, format 0.990, figure recall 0.952); minus the v2 adapter (lr2v, 0.880) +0.030 [-0.010, +0.070]; minus its base 9-shot (0.593 [0.537, 0.647]) +0.317 [+0.263, +0.373]. Appraisal 0.857 against 0.214 (12 of 14 against 3 of 14; all 9 gains need `appraise_projects`); fiscal 0.462 against 0.692 (6 against 9 of 13): in 5 of the 13 fiscal items the v3 adapter writes the primary balance and its shock as a fraction (0.02 / -0.015) where the tool takes percent of GDP, and the core certifies a projection of the wrong balance; fiscal training items are unchanged, and that the flows form's fractional discount rate taught the convention is a hypothesis (no ablation). Frontier re-run on the v3 items with the v3 declaration: Opus 9-shot 0.900 [0.863, 0.933], minus v3 -0.010 [-0.053, +0.030]; Grok 9-shot 0.853 [0.810, 0.893], minus v3 -0.057 [-0.100, -0.010], the first frontier difference whose interval excludes zero in the adapter's favour; Opus zero-shot 0.733 [0.683, 0.780], -0.177 [-0.230, -0.123]; Grok zero-shot 0.740 [0.690, 0.787], -0.170 [-0.227, -0.117]. Outcomes answered / abstained / clarified 226 / 41 / 33 against 224 / 44 / 31. | 10 | bella + training + evals; `bella/jobs/sft-qwen3-5-9b-gov-v3.toml`, `bella/jobs/eval-qwen3-5-9b-gov-v3.toml`, `training/APPRAISAL.md`, `evals/agent/run.py`, `evals/tables/compare.py`; result: paper Sec. 10; E8 | backed | measured |
| C47 | Core byte identity across architectures holds only for one HiGHS build. The manylinux aarch64 highspy 1.15.1 wheel is compiled with GCC's default `-ffp-contract=fast` (2,989 fused multiply-add instructions in its libhighs; the x86_64 wheel has none) and moves HiGHS's reported duals and ranging by one ulp: on the guard budget document the floor row's lower range is `-0x1.fdea3d70a3d71p+11` against the x86_64 `-0x1.fdea3d70a3d70p+11`, which changes `certificate_sha256`, `output_sha256` and the `[core:...]` citations, and broke five byte-identity tests pinned on x86_64 (36 of training's 48 fixture budget documents move; core's own fixtures do not). Built from the PyPI sdist with `-ffp-contract=off` on aarch64 only, highspy reproduces the x86_64 bytes; the x86_64 pins were never re-pinned. Guard tests assert the unfused float and the x86_64 output sha256 on either architecture. | 4 | core + training + evals; `core/pyproject.toml` (`[tool.uv.sources]`, `[tool.uv.extra-build-variables]`), `core/tests/test_highs_platform.py`, `training/tests/test_highs_platform.py`, `evals/tests/test_highs_platform.py`; result: `core/README.md`, HiGHS on aarch64; `training/README.md`, HiGHS on aarch64; PR #322 | backed | measured |
| C48 | Testbed operating costs outside step time: always 8 h sessions (a 4 h session is refused `session-short`); a rerun in the same session needs ~305 min left; every launch runs the contract suite on the node before real work (28-min suite in one sweep chunk, 3,660 s on a slow node). Inference of Qwen3.5-9B on the A100 under sdpa peaked at 21.3 GB of 40 GB on tools-base-k9. The evaluation records carry no per-item timing, so question-to-answer latency is not reported. | B | bella; `bella/launch.py`, `bella/gate.py`, `bella/RUN_CONTRACT.md` (Jobs and host presets: launch cost before step 1), `bella/tests/test_launcher.py`; result: paper Appendix B; Qwen3.5-9B governance eval, Run notes; Qwen3.5-4B sweep, Run notes | backed | measured |
| C49 | Qwen3.5-9B trained with the lr 2e-4 recipe on gov-sft-v4, which is gov-sft-v3 with only the `fiscal_scenarios` calls and declaration rewritten in the unit-named fiscal form (`training/FISCAL.md`), 312 of 312 steps over two testbed sessions, evaluated on the same 300 items (eval-qwen3-5-9b-gov-v4, tools-lora and tools-base-k9 with the same 9 shots; one A100 session, resumed from hub parts), paired with `evals/tables/compare.py` (2000 resamples, seed 0, 300 of 300 items, items sha256 c9a58fb7): strict 0.913 [0.880, 0.943] (core 0.943 [0.917, 0.967], format 0.987); outcomes answered / abstained / clarified 223 / 45 / 32; minus the v3 adapter (0.910) +0.003 [-0.030, +0.037], which includes zero; minus its base 9-shot (0.583 [0.527, 0.637], core 0.643, 25 no_final) +0.330 [+0.277, +0.390]; base minus its v3 run -0.010 [-0.027, +0.007]. Fiscal 9 of 13 (0.692) against 6 of 13 (0.462) for v3, equal to the v2 adapter's 9 of 13: the unit-named form repairs the fractions (the fix is measured; the cause of the v3 loss stays a hypothesis, no ablation); appraisal 12 of 14 (0.857), unchanged; memo 4 of 12 (0.333), low for every system tested (Opus 9-shot 1 of 12, Grok 9-shot 2 of 12). Frontier on the same items (fv4), minus the v4 adapter: Opus 9-shot 0.880 [0.840, 0.913], -0.033 [-0.073, +0.007]; Grok 9-shot 0.847 [0.803, 0.887], -0.067 [-0.113, -0.020] (interval excludes zero in the adapter's favour, the second time); Opus zero-shot 0.763 [0.713, 0.813], -0.150 [-0.200, -0.097]; Grok zero-shot 0.753 [0.703, 0.800], -0.160 [-0.213, -0.110]. Frontier appraisal / fiscal: Opus 9-shot 0.786 / 1.000, Grok 9-shot 0.357 / 0.846. One seed, one adapter, 300 items; families hold 12 to 60 items. | 10 | bella + training + evals; `bella/jobs/sft-qwen3-5-9b-gov-v4.toml`, `bella/jobs/eval-qwen3-5-9b-gov-v4.toml`, `training/FISCAL.md`, `evals/tables/compare.py`; result: paper Sec. 10; E8 | backed | measured |
## Figures and tables

| id | content | generator | claims |
|---|---|---|---|
| F1 | System architecture and trust boundary | `paper/figures/architecture.tex` (TikZ source) | C1, C7 |
| F2 | Receipt structure and Merkle snapshot | `paper/figures/receipt.tex` (TikZ source) | C7, C9 |
| F3 | Dropped: the run records keep no per-step loss log (losses live only inside the encrypted checkpoints), so no loss curve is drawn | -- | C20, C24 |
| F4 | Confidentiality settings: who holds keys, weights and inputs for plaintext, CKKS, 2PC and packed outputs | `paper/figures/threat_model.tex` (TikZ source) | C18, C26, C31 |
| T1 | Claims (first sentence), labels and status | `paper/scripts/claims_table.py` (reads this file, writes `paper/build/t1.tex`) | all |
| T2 | LP/MILP certificate results per instance: status, residuals, gap, solve time, checker verdict | `core/bench/run.py --latex` | C3, C4 |
| T3 | Determinism matrix: instances x machines, distinct output hashes | `core/bench/compare.py --latex` over one `core/bench/run.py --out` record per machine (key host only so far) | C1 |
| T4 | Receipt overhead: bytes, sign ms, verify ms (median, p95) | `python -m attest --latex` (`evals/attest/run.py`, writes `t4.tex`) | C10 |
| T5 | Governance results per model and condition: strict, core, figure recall, format; paired differences | `python -m tables.compare` (`evals/tables/compare.py`; markdown and JSON, LaTeX future) | C11, C14, C33, C34, C35, C36, C38, C42, C43, C46 |
| T6 | Testbed session accounting | `paper/scripts/sessions_table.py` | C24 |
| T7 | 2PC inference per run: network setting, latency, bytes exchanged, rounds, error vs plaintext | `mpc/twopc/bench.py --out` (markdown and JSON) | C17, C29 |
| T8 | FlashProve on the A100: prove time, proof size, verifier result, lookup bench; integer-model fidelity | `mpc/flashprove/cells/smoke_cell.py`, `mpc/flashprove/cells/unit2_cell.py`; `bella/tools/fidelity_check.py`; no table assembly script | C40, C41 |
| T9 | Benchmark statistics: items by split, family, language, licence | `training/clara_train/build.py --datasheet` (counts in `training/DATASHEET.md`) | C32 |
| T10 | FHE vs MPC vs plaintext on the same model and inputs: rows plaintext CPU, CKKS CPU, 2PC (loopback); columns accuracy delta, latency, ciphertext or communication bytes, key/weight/input holders, security label and assumptions | `paper/scripts/compare_encrypted.py --latex` (not written; would read the `fhe/bench_infer.py` and `mpc/twopc/bench.py` reports) | C17, C25, C28, C29 |
| T11 | CKKS aggregates vs plaintext core: operation, input size, depth, scale, max abs/rel error, error over bound, latency | `fhe/bench.py --out` (`report.md`, `report.json`) | C27 |
| T12 | Frontier baselines, budget and memo by subtype, 4B sweep ranking (appendix rows marked) | `evals/tables/subtype.py`, `evals/agent/rescore.py`; frontier and sweep tables assembled from the paper (no assembly script) | C33, C37, C39 |
| T13 | Request path: artefact and digest per step (`tab:ops-artefacts`) | hand-written from `receipts/README.md`, `core/README.md`, `evals/README.md` | C10 |
| T14 | Failure modes, response and observed counts (`tab:ops-failures`) | assembled from Tables T4, T5 and the paper | C4, C10, C11, C39, C42, C46 |
| T15 | Checks before relying on an answer (`tab:ops-checklist`) | hand-written | C7, C9, C12, C42, C46 |
| T16 | Data and model pins by revision (`tab:repro-pins`) and table-to-experiment map (`tab:repro-map`) | read from `bella/jobs/*.toml` | C14, C22, C32 |
| T17 | Strict misses of the 9B adapter by cause (`tab:err-taxonomy`) | n times the strict rates of `tab:app-family-qwen`; causes from the paper | C39, C42, C44 |

Generated `.tex` tables land in `paper/generated/` (git-ignored in `paper/.gitignore`); generators are committed.

## Experiments

Outputs go to `runs/` (git-ignored). Testbed jobs are launched from the job's launcher notebook
(`bella/bella-launcher-<job>.ipynb`); their sealed outputs are decrypted on the key host before scoring.

| id | claims | lane | what | metric | baseline | command |
|---|---|---|---|---|---|---|
| E1 | C1 | core | Run the determinism suite K times per machine | distinct SHA-256 of canonical output per instance (expected 1) | fresh-subprocess solve | `uv run --project core python core/bench/run.py --runs 5 --out <machine>.json`, then `core/bench/compare.py` over the records |
| E2 | C3, C4 | core | Solve the LP/MILP fixtures, check certificates independently | residuals, gap, checker verdict, solve time | solver-reported status without independent check | `uv run --project core python core/bench/run.py --latex` |
| E3 | C5, C6 | core | Seeded environment replays; IO multipliers vs a published open table (C6 planned) | trajectory equality; max abs/rel error vs reference | reference table values | `uv run --project core pytest core/tests/test_simenv.py` |
| E4 | C8 | receipts | Mutate each receipt field and each snapshot leaf | rejection rate (expected 100%) | none (exhaustive mutation set) | `uv run --project receipts pytest receipts/tests/test_tamper.py` |
| E5 | C10 | receipts + evals | Sign and verify receipts for every answered eval item | bytes per receipt, ms sign, ms verify (median, p95); unresolved citations | unsigned answer | `uv run --project evals --python 3.11 python -m attest --transcripts <dir> ... --out runs/E5 --latex` |
| E6 | C20, C24 | bella + training | LoRA SFT on BELLA II across sessions with checkpoints and resume | completion across sessions, A100 hours, tok/s; bit-identical resume in the CPU drills | uninterrupted CPU drill | job `bella/jobs/sft-qwen3-5-9b-gov-lr2.toml` (and the other `sft-*`, `lora-*` jobs); `uv run --project bella pytest bella/tests/test_lora_resume.py` |
| E7 | C11 | evals | Tool-call format on the held-out items | format rate | base model, same prompt (not recorded) | as E8; format from `python -m agent.report` |
| E8 | C12, C14, C15, C34, C35, C36, C42, C43, C46, C49 | evals + bella | Eval job per model: closed book, tools zero-shot, tools 9-shot, LoRA + tools; rescored on the key host | strict, core, figure recall, citation coverage/precision, grounding | base closed-book; base + tools | job `bella/jobs/eval-qwen3-5-9b-gov-lr2v.toml` (and the other `eval-*` jobs); `python -m agent.rescore --items <items> --transcripts <dir>`; `python -m tables.compare --run ...` |
| E9 | C13 | bella + evals | Two sessions' transcripts of the same model and condition | identical messages, equal accuracy, confounders | none | `python -m tables.repeat --pair A100 <a> <b>` |
| E10 | C17, C29 | mpc | 2PC vs plaintext inference of the `fhe/` MLP, three processes on loopback | argmax agreement, max abs error, latency, bytes, rounds | plaintext polynomial model, same weights and inputs | `uv run --project mpc/twopc --python 3.11 python mpc/twopc/bench.py --out <dir>` |
| E11 | C19 | mpc | zkVM proof of the LP check: dropped | none | none | none |
| E12 | C23 | training | Canary exposure and extraction: dropped | none | none | none |
| E13 | C16, C21, C22 | evals, bella, training | Audit manifests and gates file by file | files without licence/provenance record or failing the gate (expected 0) | none | `python evals/bench/check_manifest.py`; `python bella/manifest.py check`; training gates run inside `training/clara_train/build.py` |
| E14 | C27 | fhe | CKKS aggregates and indicators on key-host CPU, compared to the core and exact references | max abs/rel error, error over bound, latency | plaintext and `Fraction` references | `uv run --project fhe python fhe/bench.py --out <dir>` |
| E15 | C28 | fhe | CKKS inference of the MLP and the attention block on key-host CPU | accuracy delta, max abs logit error, latency, ciphertext and key bytes | plaintext inference, same weights and inputs | `uv run --project fhe python fhe/bench_infer.py --runs 10 --n-eval 512 --out <dir>` |
| E16 | C30 | bella | Audit a staged run against the cleartext policy | files neither packed nor on the policy list (expected 0) | none | `python bella/manifest.py check --staged <run dir> --identity <key-host identity>` |
| E17 | C33 | evals | Frontier models through vendor command-line clients, zero-shot and 9-shot | strict, core | the governance adapters on the same items | `python -m agent.run --backend sub --cli claude\|cursor --model <alias> ...` |
| E18 | C37 | bella + training | Qwen3.5-4B LoRA sweep, eight configs, 48 dev items | macro dev loss (pre-registered key), accuracy, citation coverage/precision | the 9B recipe (baseline config) | job `bella/jobs/sweep-qwen35-gov.toml` |
| E19 | C38 | training + bella | GRPO on E4B from the SFT adapter, then the eval job | mean reward per third, strict, paired difference | the SFT adapter, same items | jobs `bella/jobs/grpo-gemma-4-e4b-gov.toml`, `bella/jobs/eval-gemma-4-e4b-grpo.toml`; `python -m tables.compare` |
| E20 | C40, C41 | mpc, training + bella | FlashProve smoke and unit checks on the A100; integer replay vs bf16 | prove time, proof size, verifier result; token disagreement | bf16 greedy reply | the cell scripts under `mpc/flashprove/cells/`; jobs `bella/jobs/fidelity-gemma-4-*.toml`, then `bella/tools/fidelity_check.py` |
