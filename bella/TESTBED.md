# Running a job on the testbed

How to run one bella job in a session on the RedCLARA/CEDIA BELLA II testbed: a shared JupyterHub whose home
directory is synced to a remote store that platform staff can read. The bundle (`bella.tar.gz`) is public code.
Everything a job writes is age-encrypted before it touches disk, so nothing readable is left in the synced home.

The steps are numbered, and other files refer to them (for example "step 23"). `jobs/README.md` ("First launch")
has the exit-code table, `THREAT_MODEL.md` the reasons behind the checks and `README.md` the layout of the code.
Numbers marked (measured) come from runs on the testbed in Oct-Nov 2026.

## What is uploaded, and what it is

`bella.tar.gz` is public code in the clear: no keys, no tokens, no data, no weights. Its identity is
the **deterministic bundle sha256**: the sha256 of the tarball, equal across two independent cuts of one merged
commit (manifest.py, tools/ready.sh). Only what the job writes is encrypted: checkpoints, adapter, log, run record,
report and the launch receipt are age-encrypted to the operator host and job recipients before they touch disk.

## READY: the values the operator checks before opening a session

The READY output (output of `bash bella/tools/ready.sh lora-gemma-2-2b-dolly COMMIT` on the operator host) carries:

- the commit, and the deterministic bundle sha256 of cut 1 and of cut 2, which must be equal;
- the job key id `6d2e802e171917cf` (sha256 of `keys/jobs/lora-gemma-2-2b-dolly.recipient`'s line, first 16 hex);
- the operator recipient key id `50264c1d0797b9eb` (sha256 of `keys/recipient.txt`'s recipient line, first 16 hex);
- the job recipient as embedded in the cut, checked against its BUNDLE.json entry and the record at the commit;
- the CPU drill line (`resumed from step 150`) and `READY: PASS` last.

1. Check the READY output's job key id and embedded recipient against the job identity you hold on your own machine
   (`make_blob.py` printed both when it made the key), and the operator recipient key id against the one you hold. Any
   difference is a no-go.
2. The two cuts are byte-identical and every file is listed with its sha256 in the tarball's `BUNDLE.json`; a
   change to any committed file changes the deterministic bundle sha256.
3. Upload `bella.tar.gz` and the job's launcher (one cell, outputs cleared; "Which launcher" below) to
   `~/proyectos/<project>/` as `bella-launcher.ipynb`; run `sha256sum bella.tar.gz` and compare with the READY output.
   Under the synced home, preflight admits only `*.age`, the launcher with cleared outputs and the bundle's own files.

## Which launcher

One launcher per job, each naming its own `BELLA_JOB`; they differ in that line and the chunk only. On the testbed the launcher
is always `~/proyectos/<project>/bella-launcher.ipynb`, the only launcher path pack-policy.toml admits: upload the
job's file under that name (rename it before upload or in the file browser before opening it). Never edit
`BELLA_JOB` by hand: preflight admits only the cells of a launcher the bundle ships.

| Job | Launcher in the repo and bundle |
|---|---|
| `lora-gemma-2-2b-dolly` | `bella/bella-launcher.ipynb` |
| `lora-gemma-4-12b-dolly` | `bella/bella-launcher-gemma-4-12b.ipynb` |
| `sft-gemma-4-e4b-gov` | `bella/bella-launcher-gemma-4-e4b-gov.ipynb` |
| `sft-gemma-4-12b-gov` | `bella/bella-launcher-gemma-4-12b-gov.ipynb` |
| `eval-gemma-4-e4b-gov` | `bella/bella-launcher-gemma-4-e4b-gov-eval.ipynb` |
| `eval-gemma-4-12b-gov` | `bella/bella-launcher-gemma-4-12b-gov-eval.ipynb` |
| `eval-qwen3-5-9b-gov` | `bella/bella-launcher-qwen3-5-9b-gov-eval.ipynb` |
| `fidelity-gemma-4-e4b` | `bella/bella-launcher-gemma-4-e4b-fidelity.ipynb` |
| `fidelity-gemma-4-12b` | `bella/bella-launcher-gemma-4-12b-fidelity.ipynb` |
| `sft-qwen3-5-9b-gov` | `bella/bella-launcher-qwen3-5-9b-gov.ipynb` |
| `grpo-gemma-4-e4b-gov` | `bella/bella-launcher-gemma-4-e4b-grpo.ipynb` |
| `teacher-qwen35-27b-gov` | `bella/bella-launcher-qwen35-27b-teacher.ipynb` |
| `sweep-qwen35-gov` | `bella/bella-launcher-qwen35-sweep.ipynb` |

This guide is written for the first job, `lora-gemma-2-2b-dolly`. For another job, use its name in every command
and its key id from `keys/README.md`.

The 12B job (`lora-gemma-4-12b-dolly`) needs the 16 GB preset with the A100: the custom 32 GB profile failed to
start in 3 of 3 attempts (measured, Nov 2026). Its launcher runs the whole epoch in one 270-minute chunk, so start it
at the start of a session. Run 1 refuses it (`session-short`) with less than about 305 minutes left
(`RUN_CONTRACT.md`, "Jobs and host presets").

The governance SFT jobs (`sft-gemma-4-e4b-gov`, `sft-gemma-4-12b-gov`) run like the 12B job: the 16 GB preset with
the A100, one 270-minute launch at the start of a session. Before the first session the maintainer uploads the pinned
training build to `data/gov-sft-v1/` in the checkpoint repository, fills the `TODO-maintainer` fields of the job's
`[data]` table and makes the job key (`keys/jobs/<job>.recipient`). Until then the job refuses (exit 2,
`refuse:lora-config`, or exit 8 without the recipient). The data is downloaded with the hub token (the repository is
private; `[data] repo_type = "model"`). It is open-licensed (World Bank CC BY-4.0, V-Dem v16 CC BY-SA-4.0) and built
by `training/`'s own code: nothing else is in the clear on the node (`RUN_CONTRACT.md`, "Governance SFT jobs").

### Eval job

`eval-gemma-4-e4b-gov` runs like the governance SFT jobs: the 16 GB preset with the A100, one 270-minute launch at the
start of a session, the same Start and Stop steps, its own launcher. It needs the final checkpoint of the
`sft-gemma-4-e4b-gov` run on the checkpoint repository. Before its first session the maintainer:

- uploads the three held-out split files of the gov-sft-v1 build (json-tools/1 items: `test-template.jsonl`,
  `test-country.jsonl`, `test-year.jsonl`) to the checkpoint repository and fills `[items] revision` and each
  `[items.split.<name>] file` and `sha256`. Never a gold evaluation set or the real-question private set: a row
  flagged `private` refuses the job before any model loads (exit 5, `refuse:eval-private`);
- reads the SFT run's decrypted `record.json` on the operator host and fills `[adapter] step` (the last checkpoint's
  step) and `sha256` (its ciphertext sha256 there);
- gives the job a key whose identity opens that checkpoint. The checkpoint is addressed to the operator recipient and
  the SFT job's recipient. Either `keys/jobs/eval-gemma-4-e4b-gov.recipient` holds the SFT job's own recipient line,
  and the operator seals this job's blob with the SFT job's identity, or a new job key is made and the checkpoint is
  re-addressed on the operator host to the operator recipient and the new recipient (`age -d` with the operator
  identity, `age -r` both) and uploaded at the same path, its new sha256 in `[adapter] sha256`. A checkpoint that
  does not open exits 8 (`refuse:eval-adapter`).

The shipped eval configs use the first option: each `keys/jobs/<eval job>.recipient` is the recipient line of the SFT
job it evaluates (`keys/README.md`).

The `tools-base-k9` condition takes its shots from `[items.shots]`: the train split of the same build
(`data/gov-sft-v1/train.jsonl`, 5,000 json-tools/1 items, none private, every item licensed CC-BY-4.0 and
CC-BY-SA-4.0). The job fetches it at a pinned revision, holds it to its sha256 and row-checks it (split train,
allowlisted licences, none private) before the snapshot or the model; the shots are chosen against the evaluated
items (`RUN_CONTRACT.md`, "Eval job").

`eval-gemma-4-12b-gov` is the same job on `google/gemma-4-12B-it` and the `sft-gemma-4-12b-gov` run's final
checkpoint (`step-000312.age`, its ciphertext sha256 in `[adapter] sha256`). Its items, sample, shot pool, conditions
and decoding equal the E4B job's (`tests/test_eval_job.py` holds them equal), so both sizes score the same items.
A 12B turn is slower than an E4B turn: if the 270-minute chunk ends before the four conditions do, the job exits 75
with its progress uploaded and the next launch resumes it.

The job downloads the World Bank and V-Dem snapshot from the manifests' pinned URLs (api.worldbank.org and
raw.githubusercontent.com; (assumed) reachable from the node, not yet measured) into `~/.cache/clara/eval/<job>/`,
each file written only when its bytes hash to the pin; `[snapshot] source = "repo"` reads the same files from the
checkpoint repo instead. Each split runs 100 of its 1,000 items, a stratified sample by family x lang (largest
remainder, seeded hash within a stratum; RUN_CONTRACT.md, "Eval job"), so every family the split holds is measured;
the log prints `eval: <split> 100 of 1000 items, <k> family x lang strata` per split. The four conditions run in order
(closed-book-base, tools-base, tools-base-k9, tools-lora); the log prints `eval: tools-base-k9 <n> shots (k=9) from
the train pool, clear of every evaluated item` before the model loads. Each condition's progress is
saved every 25 items or 5 min; exit 75 or 143 resumes at the next unfinished item on a rerun, finished conditions
left as written. Parts upload in the background: after each heartbeat the log prints `eval: upload idle, 0 waiting`
or `eval: upload uploading <s>s, <n> waiting`; a seconds count that keeps growing is a stalled upload, not a stalled
model (the heartbeat's step still moves). An upload that fails three attempts stops the job at its next item with
exit 12 (`eval: not every file reached the checkpoint repo ... (refuse:eval-upload)` in the log): rerun the cell in
the same session; it uploads the local parts first and resumes. In a new session it resumes from the last part on the
hub, after a kill too: the run record follows every part to the hub (`hub: uploaded record.json.age (after part-...)`). The adapter condition runs on the base with the adapter merged in (`eval: adapter ... loaded, merged into the
base weights`); a run record from before this change refuses with exit 2 (`refuse:eval-fingerprint`): move its
output dir aside (RUN_CONTRACT.md, "Eval job").

### Fidelity jobs

`fidelity-gemma-4-e4b` and `fidelity-gemma-4-12b` (jobs/README.md, "Fidelity jobs"; RUN_CONTRACT.md, "Fidelity
jobs") run as the eval jobs do: the 16 GB preset with the A100, one 270-min launch at the start of a session, the same
Start and Stop steps. They need nothing new on the checkpoint repo: the eval jobs' held-out splits at their pinned
revision (34 items per split, the eval's sample rule and seed), the base model at the eval pin, no adapter. The 12B
job restores the snapshot from the repo transport as its eval does; the E4B job from the manifests' URLs, as its eval
does. Neither has a bound job key (`[job] bound_recipient = false`, no `keys/jobs/<job>.recipient`): the operator seals
the blob with any job identity and keeps that identity for every session of the job, since the outputs are sealed to
the operator host and to it and a resume decrypts its parts. Commands the launcher runs, as the eval launchers do:

    bash bella/run.sh lora --config bella/jobs/fidelity-gemma-4-e4b.toml --max-minutes 270 --assistant-disabled-confirmed
    bash bella/run.sh lora --config bella/jobs/fidelity-gemma-4-12b.toml --max-minutes 270 --assistant-disabled-confirmed

Their launchers, `bella/bella-launcher-gemma-4-e4b-fidelity.ipynb` and `bella/bella-launcher-gemma-4-12b-fidelity.ipynb`
(the eval launchers with only `BELLA_JOB` changed), are in `preflight.LAUNCHERS` and manifest.py's `ALLOWED_PATHS`;
the one for the job is uploaded as `bella-launcher.ipynb`, as for every other job.

The log prints `fidelity: <split> 34 of 1000 items, ...` per split, `fidelity: bf16 item N/102`, then
`fidelity: calibrated on 4 prompts (...)`, one `fidelity: int-w8-a12 integer model sha256:...` line per widths pair,
`fidelity: determinism probe over 64 tokens: identical` (or `MISMATCH`, which ends the run with exit 13 after every
output is sealed and uploaded), the two integer phases' items, and per widths pair its disagreement rate. Exit 75 or
143 resumes on a rerun at the item after the last part; exit 12 as the eval job's. An item whose prompt and 256 reply
tokens exceed 4,096 is skipped and listed in the summary.

## Secrets

The Hugging Face token is fine-grained: read and write on the checkpoint repository (checkpoints, run records and,
under `data/gov-sft-v1/`, the governance SFT data), read on the gated base model (`google/gemma-2-2b` for job 1;
precheck requires it), and no other repository and no user or organisation scope. Its account has accepted the Gemma
licence.

`jobs/precheck.py` proves the gated read on every real run before anything is downloaded (exit 5 on 401 or 403). It
then asks the hub's whoami for the token's own scopes and refuses (exit 5) a token that reports write anywhere but
the checkpoint repository, or any user, organisation or global write (`tests/test_precheck.py::test_token_scope_node_token_shapes`).
Read scopes on other repositories pass. The second check trusts the hub's report of the token's scopes, so it is a
heuristic, not a proof: when the hub does not report scopes, precheck prints "token scope: not checked (heuristic)"
and goes on.

The token and the job identity travel only inside the secrets blob. The blob reaches the node only sealed: encrypted,
as a standard age file, to an X25519 key the launcher's kernel made in its own memory for this one paste (step 12),
and pasted into the launcher cell's `BELLA_SEALED` slot. The kernel opens it in memory and drops that key. The paste
left in the cell, the autosave, IPython's history or the remote store is ciphertext to a key that no longer exists
(`THREAT_MODEL.md`, "Sealed paste").

In the job, the token reaches `run.sh` only through a pipe, and the job key is placed 0600 under
`/dev/shm/clara-<job>`: never an argument, an environment variable or a file outside tmpfs. `crypto.py wipe-job`
removes that directory, and `preflight.py --after-wipe` checks that no token or identity is left anywhere it scans.
Nothing secret is written in the clear to the synced home, to `~/.cache/clara` outside tmpfs or to a notebook cell.

4. The blob is made and sealed on your own machine, never on the operator host or the testbed, by `make_blob.py seal`
   (step 12) with the `--self-check` hashes from `keys/README.md`. It prints its own sha256 line, then the recipient
   and key id it seals to, and shows the sealed blob in your terminal only.

## Resuming in a new session

Exit 75 means: rerun the cell in the same session. A session that ends any other way before exit 0 (143, a kill, a
cull, a platform stop, any doubt) is resumed in a new session from the newest verified checkpoint on the checkpoint
repository (`jobs/README.md`, exit-code table). Never restart a job from scratch.

## Slot check (before every start)

5. Before clicking start, take a screenshot of the platform's slot/queue view **on your own
   machine**, age-encrypt it there to the operator recipient (`age -R recipient.txt`, the file `keys/recipient.txt` at
   the READY commit), delete the plaintext, and keep the `.age` file with that session's record. It is never
   written to the testbed or the synced home.
6. Take the slot only if that view shows a free GPU and no visible waiting request. Anything unclear, absent or contradictory means do not start.
7. A launch that queues is cancelled at once, then retried after 10, 20
   and 40 min, each retry with its own screenshot (step 5); after the third miss, hold the job for the next
   scheduled run and record it.

## Step 0: what this session's page and kernel can do

Step 0 runs in the launch session itself, after the server starts (step 8) and before the bundle is touched. There is no standalone session. On the
testbed the only channel that works is plain cell execution: the kernel has no stdin and no ipywidgets, the server
offers no terminals (`terminals no`), and the launch panel's websocket can open and close without a reply. The secrets
therefore travel by the sealed paste (step 12), which needs only cell execution. Step 0 checks that path and
diagnoses the panel's channel in one cell.

The cell first checks that the kernel runs image.toml's `session_venv`. The bundle is not unpacked yet, so the cell
carries that path as a constant (`_venv`, held equal to image.toml by `tests/test_kernel_python.py`). A venv's
`bin/python` is a symlink to its base interpreter (or a copy), so the cell matches when the realpath of `sys.prefix`
is the venv's, `sys.executable` is named in the venv's `bin/`, and it resolves to what the venv's `bin/python`
resolves to (or to a file inside the venv). `launch.py`'s run 1 holds the kernel to the same rule before the seal
line (`kernel-python`). The Python half then does a dry run of the sealed path on the image's `cryptography` (an
ephemeral X25519 key made and dropped, an age X25519 wrap and one STREAM chunk of a random nonce, sealed and opened)
and registers the comm probe target. The JavaScript half runs the panel's own connect code, verbatim, under both
kernel websocket subprotocols, legacy (none offered) and `v1.kernel.websocket.jupyter.org`. Each probe sends
`kernel_info_request` first: a reply there and no comm answer means a missing comm target, no reply a dead channel.
The cell prints one summary line within 6 s; every probe has a hard timeout.

0. In a new cell below the launcher cell (not a new notebook: it would be pushed), type this cell from this file
   (nothing from the bundle) and run it:
   ```python
   import hashlib, json, os, re, sys
   from IPython.display import Javascript, display
   from ipykernel.connect import get_connection_file
   _venv = "/tmp/venv-sesion"  # image.toml session_venv
   _r, _exe, _pre = os.path.realpath, sys.executable or "", sys.prefix
   _why = ("sys.prefix is not session_venv" if not _pre or _r(_pre) != _r(_venv) else
           "sys.executable is not in session_venv/bin" if not os.path.isabs(_exe) or
           _r(os.path.dirname(_exe)) != os.path.join(_r(_venv), "bin") else
           "sys.executable resolves to another interpreter than session_venv/bin/python" if
           _r(_exe) != _r(os.path.join(_venv, "bin", "python")) and not _r(_exe).startswith(_r(_venv) + "/") else "")
   print(f"bella step0: kernel python {_exe} prefix {_pre} venv {_venv} " + (f"mismatch: {_why}" if _why else "ok"))
   if _why:
       raise SystemExit(f"bella step0: stop: the kernel is not image.toml's session_venv ({_why}); stop the server")
   _py, _step = [], "import cryptography"
   try:
       from cryptography.hazmat.primitives import hashes
       from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey as _X, X25519PublicKey as _P
       from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305 as _C
       from cryptography.hazmat.primitives.kdf.hkdf import HKDF
       _h = lambda ikm, salt, info: HKDF(hashes.SHA256(), 32, salt or None, info).derive(ikm)
       _w = b"age-encryption.org/v1/X25519"
       _step = "ephemeral key"
       _k = _X.generate()
       _pub = _k.public_key().public_bytes_raw()
       _step = "seal"
       _e = _X.generate()
       _share = _e.public_key().public_bytes_raw()
       _fk, _n, _msg = os.urandom(16), os.urandom(16), os.urandom(32)
       _body = _C(_h(_e.exchange(_P.from_public_bytes(_pub)), _share + _pub, _w)).encrypt(bytes(12), _fk, None)
       _ct = _C(_h(_fk, _n, b"payload")).encrypt(bytes(11) + b"\x01", _msg, None)
       _step = "open"
       _fk2 = _C(_h(_k.exchange(_P.from_public_bytes(_share)), _share + _pub, _w)).decrypt(bytes(12), _body, None)
       if _C(_h(_fk2, _n, b"payload")).decrypt(bytes(11) + b"\x01", _ct, None) != _msg:
           raise ValueError("round trip")
       _py.append("sealed ok")
   except Exception as _x:
       _py.append(f"sealed failed at {_step}: {type(_x).__name__}")
   finally:
       _k = _e = _fk = _fk2 = None
   def _bella_probe(comm, msg):
       nonce = str(msg["content"]["data"].get("nonce", ""))[:64]
       comm.send({"sha256": hashlib.sha256(nonce.encode()).hexdigest()})
   try:
       get_ipython().kernel.comm_manager.register_target("bella_probe", _bella_probe)
       _py.append("probe registered")
   except Exception as _x:
       _py.append(f"probe not registered: {type(_x).__name__}")
   print("bella " + "; ".join(_py))
   _kid = re.fullmatch(r"kernel-([0-9a-f-]{36})\.json", os.path.basename(get_connection_file())).group(1)
   display(Javascript("const KID = " + json.dumps(_kid) + ";\nconst PY = " + json.dumps("; ".join(_py)) + ";\n" + r'''
   // <bella-connect> TESTBED.md step 0 runs this section verbatim (tests/test_launch_panel.py pins it).
   // Both kernel websocket framings: legacy JSON text frames, and jupyter_server's binary v1.kernel.websocket.jupyter.org
   // (little-endian uint64 offset count, offsets, then channel, header, parent_header, metadata, content). The framing
   // follows ws.protocol, the subprotocol the server selected; a server that selects none speaks legacy.
   const BELLA_V1 = "v1.kernel.websocket.jupyter.org";
   function bellaUid() {
     const b = crypto.getRandomValues(new Uint8Array(16));
     return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
   }
   function bellaBase() {
     const cfg = document.getElementById("jupyter-config-data");
     let base = "/";
     try {
       const v = cfg ? JSON.parse(cfg.textContent).baseUrl : "";
       if (typeof v === "string" && v !== "") base = v;
     } catch (e) {
       base = "/";
     }
     if (!base.startsWith("/")) base = "/" + base;
     return base.endsWith("/") ? base : base + "/";
   }
   function bellaChannelsUrl(kernelId, sid) {
     const scheme = window.location.protocol === "https:" ? "wss://" : "ws://";
     return scheme + window.location.host + bellaBase() + "api/kernels/" + encodeURIComponent(kernelId) +
       "/channels?session_id=" + sid;
   }
   function bellaFrame(v1, sid, type, content) {
     const header = {msg_id: bellaUid(), msg_type: type, username: "", session: sid, date: new Date().toISOString(),
       version: "5.3"};
     if (!v1) {
       return JSON.stringify({header: header, parent_header: {}, metadata: {}, content: content, channel: "shell",
         buffers: []});
     }
     const enc = new TextEncoder();
     const parts = [enc.encode("shell"), ...[header, {}, {}, content].map((p) => enc.encode(JSON.stringify(p)))];
     const n = parts.length + 1;
     const offsets = [8 * (n + 1)];
     for (const p of parts) offsets.push(offsets[offsets.length - 1] + p.length);
     const out = new Uint8Array(offsets[offsets.length - 1]);
     const view = new DataView(out.buffer);
     view.setBigUint64(0, BigInt(n), true);
     offsets.forEach((o, i) => view.setBigUint64(8 * (i + 1), BigInt(o), true));
     parts.forEach((p, i) => out.set(p, offsets[i]));
     return out;
   }
   function bellaParse(data) {
     try {
       if (typeof data === "string") return JSON.parse(data);
       const buf = new Uint8Array(data);
       const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
       const n = Number(view.getBigUint64(0, true));
       if (n < 6 || n > 64 || buf.length < 8 * (n + 1)) return null;
       const off = [];
       for (let i = 0; i < n; i++) off.push(Number(view.getBigUint64(8 * (i + 1), true)));
       const dec = new TextDecoder();
       const part = (i) => dec.decode(buf.subarray(off[i], off[i + 1]));
       return {channel: part(0), header: JSON.parse(part(1)), parent_header: JSON.parse(part(2)),
         metadata: JSON.parse(part(3)), content: JSON.parse(part(4))};
     } catch (e) {
       return null;
     }
   }
   function bellaConnect(kernelId, protocols, target, data, on) {
     const sid = bellaUid();
     const commId = bellaUid();
     let v1 = false;
     let opened = 0;
     on.state("connecting");
     const url = bellaChannelsUrl(kernelId, sid);
     const ws = protocols.length ? new WebSocket(url, protocols) : new WebSocket(url);
     ws.binaryType = "arraybuffer";
     const send = (type, content) => ws.send(bellaFrame(v1, sid, type, content));
     ws.onopen = () => {
       v1 = ws.protocol === BELLA_V1;
       opened = Date.now();
       on.state("connected", ws.protocol);
       send("kernel_info_request", {});
       send("comm_open", {comm_id: commId, target_name: target, data: data});
     };
     ws.onmessage = (ev) => {
       const m = bellaParse(ev.data);
       if (!m || !m.header || !m.content) return;
       if (m.channel === "shell" && m.header.msg_type === "kernel_info_reply") {
         on.state("kernel_info_reply");
         return;
       }
       if (m.channel !== "iopub") return;
       const own = m.content.comm_id === commId;
       if (m.header.msg_type === "comm_msg" && m.content.data && typeof m.content.data === "object") {
         on.data(own, m.content.data);
       } else if (m.header.msg_type === "comm_close" && own) {
         on.state("closed by the kernel");
       }
     };
     ws.onclose = (ev) => on.state("closed", {code: ev.code, reason: String(ev.reason || "").slice(0, 60),
       clean: !!ev.wasClean, ms: opened ? Date.now() - opened : -1});
     ws.onerror = () => on.state("error");
     return {
       send: (d) => send("comm_msg", {comm_id: commId, data: d}),
       open: () => ws.readyState === 1,
       close: () => ws.close(),
     };
   }
   // </bella-connect>
   const t0 = Date.now();
   const out = document.createElement("pre");
   element.appendChild(out);
   const R = [];
   const cfgEl = document.getElementById("jupyter-config-data");
   let cfg = {};
   try {
     cfg = cfgEl ? JSON.parse(cfgEl.textContent) : {};
   } catch (e) {
     cfg = {};
   }
   const clip = (v) => (["string", "boolean", "number"].includes(typeof v) ?
     String(v).replace(/[^\w.+-]/g, "_").slice(0, 40) : "absent");
   const path = window.location.pathname;
   const ui = /\/lab(\/|$)/.test(path) ? "lab" : (/\/(notebooks|tree)(\/|$)/.test(path) ? "notebook" : "unknown");
   R.push("js ok " + (cfgEl ? "config" : "noconfig"));
   R.push("app " + clip(cfg.appName) + " " + clip(cfg.appVersion) + " " + ui);
   R.push("globals " + ["jupyterapp", "jupyterlab", "IPython", "require"].map(
     (n) => n + "=" + (window[n] === undefined ? "no" : "yes")).join(","));
   R.push("rtc collaborative=" + clip(cfg.collaborative));
   R.push("python " + PY);
   const hex = (b) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, "0")).join("");
   const within = (p, ms, v) => Promise.race([p, new Promise((d) => setTimeout(() => d(v), ms))]);
   function bellaProbe(protocols) {
     return new Promise((done) => {
       const nonce = bellaUid();
       const r = {open: "no", proto: "-", info: "no", comm: "no", close: "-"};
       let finished = false;
       let c = null;
       const finish = () => {
         if (finished) return;
         finished = true;
         clearTimeout(timer);
         if (c) c.close();
         done(r);
       };
       const timer = setTimeout(finish, 5000);
       c = bellaConnect(KID, protocols, "bella_probe", {nonce: nonce}, {
         state: (s, x) => {
           if (s === "connected") {
             r.open = "yes";
             r.proto = JSON.stringify(x);
           } else if (s === "kernel_info_reply") {
             r.info = "yes";
             if (r.comm !== "no") finish();
           } else if (s === "closed" && !finished) {
             r.close = x.code + "/" + JSON.stringify(x.reason) + "/" + (x.clean ? "clean" : "unclean") + "/" + x.ms + "ms";
             finish();
           }
         },
         data: (own, d) => {
           if (!own || typeof d.sha256 !== "string") return;
           crypto.subtle.digest("SHA-256", new TextEncoder().encode(nonce)).then((h) => {
             r.comm = hex(h) === d.sha256 ? "ok" : "mismatch";
             if (r.info === "yes") finish();
           });
         },
       });
     });
   }
   const sessions = fetch(bellaBase() + "api/sessions", {credentials: "same-origin"}).then((r) => (r.ok ?
     r.json().then((l) => (Array.isArray(l) && l.some((s) => s && s.kernel && s.kernel.id === KID) ? "listed" :
       "not-listed")) : "http-" + r.status), () => "error");
   const terminals = fetch(bellaBase() + "api/terminals", {credentials: "same-origin"}).then(
     (r) => (r.ok ? "yes" : "no"), () => "no");
   Promise.all([within(bellaProbe([]), 6000, null), within(bellaProbe([BELLA_V1]), 6000, null),
     within(sessions, 6000, "timeout"), within(terminals, 6000, "timeout")]).then(([a, b, s, t]) => {
     const ws = (name, r) => (r ? name + " open=" + r.open + " proto=" + r.proto + " info=" + r.info + " comm=" + r.comm +
       " close=" + r.close : name + " timeout");
     out.textContent = "bella step0: " + [...R, ws("legacy", a), ws("v1", b), "sessions " + s, "terminals " + t,
       "ms " + (Date.now() - t0)].join("; ");
   });
   '''))
   ```
   Expected: a Python line `bella step0: kernel python <exe> prefix <prefix> venv /tmp/venv-sesion ok`, then
   `bella sealed ok; probe registered` and, under it, one line starting `bella step0: js ok
   config; app ...`, with `legacy open=... info=... comm=... close=...`, the same for `v1`, `sessions listed|...`,
   `terminals yes|no` and `ms <n>`, within about 6 s. **A `kernel python ... mismatch: <why>` line (the cell then
   stops with `SystemExit: bella step0: stop: ...`, an error status, before the sealed check and the JavaScript;
   IPython's `To exit: use 'exit', 'quit', or Ctrl-D.` warning under it is IPython's, not bella's): stop the server
   at once and record the line; nothing else runs.** **Anything but `bella sealed ok`: stop the server at once and
   record the output; nothing else runs** (the sealed paste is the only launch path here). The JavaScript line
   decides nothing: record it as printed, with whether RTC/collaboration is on, then delete the cell and save. It
   reports which globals the page exposes, whether either subprotocol gets a `kernel_info_reply` or a comm answer,
   and how the server closes the socket. A page that shows no `bella step0:` line at all did not run the JavaScript;
   record that too. Open no terminal.

## Start

8. Profile: the A100 preset, **8 h** (4 CPU, 16 GB RAM, 1x A100-SXM4-40GB). The alternative is the custom profile,
   4 h (16 CPU, 32 GB RAM, 1x A100-SXM4-40GB; about 3 min to active; measured Oct 2026). The host RAM on the 16 GB preset is unmeasured: lora.py records the process's host peak as
   `host_max_rss_bytes` in every `chunks` entry of the encrypted run record (`record.json.age`), read on the operator host after
   the run, never in the cell. Platform UI only, for start and stop: no tunnels, no SSH or port forwarding, no keepalive
   against the 45-min idle cull. Record the session start time in UTC.
9. Turn the platform's code assistant and the JupyterLab code assistant off for the session (README.md, "Code assistants"). The launcher
   passes `--assistant-disabled-confirmed`, which launch.py logs, and launch.py refuses a stage while it detects an
   enabled assistant without that flag.
10. Give the launcher the session start and length: in a new cell, `%env BELLA_SESSION_START_UTC=<start from step 8,
    ISO 8601, with Z>` and, on the 8 h preset, a second line `%env BELLA_SESSION_HOURS=8` (launch.py counts 4 h
    without it, the custom profile's length), run it, then delete that cell. Without the start, launch.py falls back to
    the oldest process this uid owns in the container (`heuristic`), and prints `unknown` and `stop` if neither gives
    a usable start. Without the length on the 8 h preset, the time-left line and its `rerun` advice undercount by 4 h.
11. Run the launcher cell. It names its job (`BELLA_JOB = "lora-gemma-2-2b-dolly"`, set on every run, whatever the
    server holds) and prompts for nothing. It takes `jobs/<job>.toml` from the unpacked bundle; a name that is not
    `[A-Za-z0-9._-]+`, or has no such file, refuses before `import launch` with
    `launcher: unknown job <name>: no jobs/<name>.toml in the bundle`. It never falls back to a default job.
12. The cell records the tarball's sha256 in `~/.cache/clara/bundle.sha256`, removes `/tmp/clara-<uid>/bella`, unpacks
    the bundle there (local disk, outside the synced tree, beside the session venv) and deletes the tarball. It
    runs from local disk because on the network-mounted home the contract suite outran a launch (measured: still in
    `phase=test` after 1 h 55 min from the home, 707 s from /tmp). `/tmp/clara-<uid>` is the dir env.sh holds for
    the venv: made 0700 if missing, then a real dir of this user's with no group or other bits, or the cell stops
    before extracting with `launcher: refusing: the bundle's dir /tmp/clara-<uid> <why>; nothing extracted or ran
    (refuse:bundle-place)`; Stop and record it. Outputs, the HF cache and checkpoints stay in `~/.cache/clara`.
    launch.py runs `gate.py verify-bundle` on the unpacked bundle and prints `launch: bundle sha256 <64 hex>
    verified`: it must equal the deterministic bundle sha256 of the READY output. A mismatch or no record exits 3 with
    one line: Stop the server and upload a fresh bundle in a new session; nothing re-extracts. A rerun of the cell
    reuses the unpacked bundle and verifies it again.
    **Live run** (every run of the cell, first of all after the bundle line; before the preflight, any key, paste or
    decrypt). A kernel that was SIGKILLed (a restart, the OOM killer) no longer leaves the run behind: once its
    output has no reader the run checkpoints at its next step boundary, seals, wipes the job key and exits within
    90 s (SIGKILL after that), with the reason `reader gone: kernel died` in the encrypted commands log; wait that
    long before the relaunch, which then resumes from that checkpoint. A run still alive (a relaunch inside those
    90 s, or a launch from a second kernel while the first still relays) holds the GPU, the checkpoint dir and its
    run lock. The cell then prints
    `launch: exit 8 at preflight: ...` and under it the log line
    `launch: job lora-gemma-2-2b-dolly still running in process group <N> (run.sh pid <N>); nothing ran; stop it: <command> (refuse:job-live)`:
    nothing was sealed, decrypted or started, and the cell never stops the orphan by itself. To go on, run that
    command, the one kill-and-wait path, in a temporary cell, then delete the cell:
    `!BELLA_JOB=lora-gemma-2-2b-dolly /tmp/clara-$(id -u)/venv/bin/python -I -B /tmp/clara-$(id -u)/bella/crypto.py stop-job`.
    It sends SIGTERM to the group, waits up to 90 s (the platform's grace; the job checkpoints within 60 s), sends
    SIGKILL only after that, and prints `crypto: stop-job: process group <N> gone after <s> s` and
    `crypto: stop-job: newest checkpoint step-<NNNNNN>.age decrypts (<bytes> bytes, a torch archive)`, or a line
    that says the checkpoint does NOT decrypt or could not be checked (exit 1), or that the group is still alive
    (exit 8: stop the server from the platform's controls). Record its lines. Exit 0: run the launcher cell again; it resumes
    from that checkpoint. run.sh holds the same lock itself and refuses the same way if started beside a live run.
    **Preflight** (run 1 only, `BELLA_SEALED` empty; before any key, paste or decrypt). Next come one line per check,
    `launch: preflight <check> ok (<s>s)`, first `kernel-python` (step 0's rule again, on the kernel the launcher
    runs in, after a line `launch: preflight kernel-python: kernel python <exe> prefix <prefix>, image.toml
    session_venv /tmp/venv-sesion`; a mismatch is `launch: preflight kernel-python: <why>: kernel python <exe> prefix <prefix>, image.toml
    session_venv <venv>; nothing ran; ...`), then `image` (the image venv's torch, transformers, accelerate, datasets,
    numpy, cryptography, safetensors and tokenizers at image.toml's pins; huggingface-hub and its HTTP client are
    the session lock's, step 13, not image pins), `hub`, `ckpt-repo`, `pypi` (only before
    the venv is built), `disk`, `reader` (this kernel sees a closed pipe: redact.py's reader-death detection, under
    5 s; also on a dry run), `driver`, `gpu`, `gpu-memory` and `gpu-step`, then `launch: preflight passed in
    <s>s` (under 90 s expected on an idle node, 120 s at most), then
    `launch: session time left ~<h>h<mm>m of <8h|4h> (<source>); need ~<m>m for one chunk`. **Stop rule:** a line
    `launch: preflight <check>: <reason>; nothing ran; stop the server (refuse:<tag>)`, or
    `launch: session too short for one chunk; nothing ran; stop the server (refuse:session-short)`, exits 5 with no
    seal line: nothing was sealed, decrypted or built. Record the line and the `launch: exit 5 at preflight: ...` line
    under it, and stop the server; do not rerun the cell to retry in this session (an `image-drift` or
    `a100-*` line is the node, not bella).
    **Sealed paste** (the key entry; the panel the cell also shows is secondary and never waited for). With
    `BELLA_SEALED` empty, the run then prints
    `launch: seal the blob to age1... (key id <16 hex>); paste it into BELLA_SEALED and run this cell again`
    and nothing runs. The kernel made that key in its memory; a rerun shows the same one until a paste uses it.
    On your own machine, in a terminal, type this command with the recipient from that line:
    ```sh
    python3 make_blob.py --self-check <make_blob.py sha256> <blob.py sha256> seal ~/.config/clara/jobs/lora-gemma-2-2b-dolly.key --to age1...
    ```
    It prints `sealing job lora-gemma-2-2b-dolly to age1... (key id <16 hex>)`: the key id must be the cell's (a
    different one is a no-go: stop the server and record it). Type the HF token at its hidden prompt. It prints the
    sealed blob, `-----BEGIN AGE ENCRYPTED FILE-----` to `-----END AGE ENCRYPTED FILE-----`. Paste those lines
    between the two `"""` of `BELLA_SEALED = """` in the launcher cell and run the cell again. The run opens the paste
    in kernel memory, checks that it names this job and this key, drops the key and launches. A refusal prints
    `launch: sealed blob refused: <check>; nothing ran`, never the paste, then a new `launch: seal the blob to ...`
    line for a fresh key, and exits 5: a paste sealed to an earlier or another kernel's key, for another job,
    tampered or cut short, or a kernel restarted since the line was printed. Seal again to the new recipient, replace
    the paste and run the cell again. A paste that opens prints `launch: sealed blob opened for lora-gemma-2-2b-dolly
    (key id <16 hex>)`, so any later exit is visibly after the open. Blank lines around the armor, CRLF line ends and
    trailing spaces are accepted; a blank line inside the armor is refused (`not age armor`). `launch: sealed path unavailable ...` (the image's cryptography does not load):
    stop the server and record it. A key for another job exits 8 once the key is checked against the recorded
    recipient, before any stage. Only progress lines are cell output; everything else goes to the panel's log, which
    is never saved. The paste stays in the cell until step 23 clears it.
13. Before any key entry, sealed open or blob read, launch.py runs session_setup.sh (wheels only, 900 s budget) unless
    the session venv is reusable: on run 1 after the preflight and the time line, before the seal line (launch._main:
    pre_seal, then session_setup, then key entry). The session venv is `/tmp/clara-<uid>/venv` on the node's local
    tmpfs, never the home: the testbed's home is a network filesystem, where one wheel took over 240 s to install against 0.9 s into /tmp
    (measured). env.sh makes `/tmp/clara-<uid>` 0700 if it is missing and refuses one that is a symlink, another
    user's, or open to group or others: `env.sh: refusing: the session venv's dir ... (refuse:venv-place)`, exit 5,
    before anything is removed or built (record the lines and stop the server). A new session's /tmp is empty, so
    every session rebuilds the venv, now in seconds. The venv is reused only when session_setup.sh's completion marker,
    `~/.cache/clara/venv.bella-setup-ok` (written last, after node_check passed; it records the venv's path, and one
    for another path is not reused), matches this bundle's
    requirements-bella.txt, install.py, node_check.py, gate.py, session_setup.sh and env.sh and both records
    (`.bella-install.json`, `bella-venv.json`), and the venv's python runs `-I -B -c "import sys"` within 30 s; the cell
    log then shows `launch: session venv reused: complete for this bundle's lock`. Anything else (an interrupted or
    refused install, a venv from another bundle or lock, a python that fails or hangs) shows
    `launch: session venv not reusable: <reason>; rebuilding` and session_setup.sh rebuilds the venv from scratch,
    which drops the old marker before the old venv. It installs the hash lock, the hub stack among it
    (huggingface-hub 2.4.0, httpx2 and httpcore2 2.16.0, truststore 0.10.5, hf-xet, click, anyio, idna, h11,
    typing-extensions, at the test image's versions) in front of the image's site-packages, one line per package,
    `install: huggingface-hub==2.4.0 in <s> s, wheel <bytes> bytes`, then
    `install: 17 packages in <lib> in <s> s (budget 900 s), <bytes> wheel bytes: ...`. node_check.py then imports
    huggingface_hub, httpx2 and transformers from the session lib (the hub smoke) and checks every Requires-Dist of
    the lock (the guard). A refusal is `node: FAIL hub import smoke: ...` or
    `node: FAIL <package> <version> requires <requirement>: <found>`, then
    `node: refusing to run (fail closed) (refuse:node-imports)` or `(refuse:node-packages)` and
    `launch: exit 5 at session_setup: ...`, with no seal line and nothing decrypted: record the lines and stop
    the server. The seconds and wheel bytes per package go into the install record, `.bella-install.json`.
    Then, on every real start (and a dry run with --preflight), whether the venv was just built or reused,
    `node_check.py --hub-check` holds the session
    lib to the lock and runs the hub smoke and the guard again before the slot is read: `node: hub check passed: ...`,
    or its FAIL lines, `node: refusing to run (fail closed) (refuse:hub-check)` and `launch: exit 5 at session_setup:
    node_check --hub-check: the session lib, hub smoke or Requires-Dist guard refused before key entry`, with nothing
    decrypted. A rerun after a refused install rebuilds the venv (no marker) and, if the install refuses again,
    refuses again; a rerun after a hub-check refusal of a reused venv refuses again. Stop the server.
14. Before any stage, run.sh checks the image interpreter, the user-namespace ownership rules and the import pins
    (exit 5 on refusal), and the image venv's own `bin/python` (the job interpreter node_check's verdict runs under:
    it holds torch, the base does not; `job-python-*` on refusal). Record the `run: image interpreter ...` and
    `run: image venv interpreter ...` lines. A non-root image owner admitted under trust on first use adds `run: image-owner: tofu uid=N sha256=H (heuristic: a non-root owner can change it) to pin it,
    commit: owner_uid = N, accepted_sha256 entry 'H'`. That line is panel-only: the uid and sha256 to pin are recorded
    from the decrypted run record on the operator host after the session (its `image-owner:` line), not from the cell, and the
    pins go to image.toml by review. In a single-uid user namespace (every file shows as the run
    user's) the interpreter is admitted only on a read-only mount: the panel shows `run: image-owner: self-ro uid=N
    sha256=H (heuristic: immutable from inside this mount namespace; the host's platform staff can change it) ...` and
    `run: image venv interpreter /tmp/venv-sesion/bin/python (<realpath>), userns-single-uid (heuristic: any process of
    this user can change it)`, and the run record gets `image-owner: self-ro uid=N sha256=H` (`self-ro-<pins>` once
    pinned) and `image venv: userns-single-uid (heuristic: any process of this user can change it)`.
15. run.sh runs the contract suite before every real run (exit 3 on any failure), then opens the launch receipt
    (exit 11 if it would hold a secret). A failed suite names up to 10 failed or skipped tests in the log block under
    the exit line, one `gate: contract suite failed: <failed|skipped> <test id> (refuse:contract-suite)` each, then
    `+N more`: record them.

## During the run

16. Keep the tab open. The cell prints a heartbeat (step, loss, tok/s, elapsed only) at least every 120 s; the
    45-min idle cull counts silent cells as idle even with a busy GPU (measured).
17. Checkpoints are age-encrypted and written to `~/.cache/clara/out/lora/lora-gemma-2-2b-dolly/ckpt/` (not
    synced), then uploaded to `futuros/clara/runs/lora-gemma-2-2b-dolly/`. A chunk is 40 min
    (`--max-minutes 40`) and ends with a checkpoint and exit 75.

## When the cell exits

On any exit other than 0 and 75 launch.py first prints `launch: exit <n> at <phase>: <reason>`: the step that exited
(one of `preflight`, `sealed`, `secrets`, `assistant`, `check-job`, `env`, `session_setup`, `run.sh`, and `bundle` for the bundle check) and a fixed reason for the refusal it
tagged, or `reason not tagged; see the launch log; exit row: <jobs/README.md row>`. Under it come up to 20
`launch: log: ...` lines: that step's last stderr lines, redacted; lines that trip the secret scan, alone or as a key
split across lines, are withheld, each run of them shown as one `[N lines withheld: secret pattern]` (`1 line`), and a
failed contract test whose message is withheld still shows as `gate: FAIL <test id> (output withheld: secret pattern)`. Then, after every exit, one line:
`launch: exit <n>; session time left ~<h>h<mm>m of <8h|4h> (<operator|heuristic|unknown>); bundle sha256 <64 hex|none>; <rerun|stop>`.
It says `rerun` only for exit 75 with at least the rerun margin left: the launcher's chunk (`--max-minutes`: 40, or
270 for the 12B job), this session's last contract suite time (recorded by the gate; 20 min without a record), 5 min
for run 1 and the seal, and 10 min for Stop, 75 min (305 for the 12B job) with no record; run 1 prints the same margin as `need ~<m>m`. Every other case,
and an unknown session start, says `stop`.

18. Exit 75 and the line ends `rerun`: in the same session, clear `BELLA_SEALED` back to empty and run the launcher
    cell again: it prints a fresh `launch: seal the blob to ...` line (the last key was dropped when it opened the last
    paste). Seal to that recipient as in step 12, paste, and run the cell once more. The job key is wiped when each run
    ends (launch.run_with_secrets wipes the job dir on every way out) and each sealed paste serves one launch, so no
    run reuses the last one's key. It resumes from the newest verified local checkpoint.
    Exit 75 and the line ends `stop`: go to Stop.
19. Exit 0: done; go to Stop. Exit 143, a kill, a cull, or any doubt: go to Stop and record it. The job resumes in a
    new session ("Resuming in a new session" above).
20. Any other exit (1-11, a crash): before Stop, record the cell's `launch: exit N at ...` line and the
    `launch: log: ...` lines under it. If the panel shows a log, record its last 30 lines too, before Stop: the
    panel's log lives in kernel memory and dies with the server. Then go to Stop. jobs/README.md has each code's
    meaning. Do not retry by hand.
21. Record the receipt's public line: `bella: receipt sha256 <64 hex> key <16 hex> exit <n> <state>`. It
    carries no secret, and it is evidence against tampering only once it is off the node.

## Stop: 5 min, every time the cell exits

Nothing in the job stops the server, so this is the operator's part, and it has a budget of 5 min from the
cell's last line. If wipe-job or the preflight fails, or the 5 min run out, stop the server first from the platform's own controls,
then record the failure: stopping is never conditional on the cleanup passing. Steps 22-23 come before the
preflight because preflight without `--live` refuses a launcher that still holds outputs
(tests/test_preflight.py::test_launcher_outputs_and_metadata_checked).

Steps 22 and 24 run as a **temporary cell** below the launcher cell. That is the primary path, because the testbed
does not offer JupyterLab terminals. The launcher cell itself is never edited. A temporary
cell is deleted, and the notebook saved, before the next step, so that what the remote store push carries is the
launcher alone: one cell, no outputs. The preflight reads the notebook **as saved on disk**. If JupyterLab
autosaves while a temporary cell is present, the saved copy holds it, the preflight refuses it ("cells differ"),
and the operator deletes the cell, saves, and runs step 24 again.
Preferred variant, on a server that offers terminals: run the same commands in a JupyterLab terminal (File > New >
Terminal) instead. The notebook is then never touched after step 23. Record which of the two was used.

22. In a temporary cell: `!BELLA_JOB=lora-gemma-2-2b-dolly python -I -B /tmp/clara-$(id -u)/bella/crypto.py wipe-job; ls /dev/shm`
    (exit 0, also when there is nothing to wipe): no `clara-lora-gemma-2-2b-dolly` in the listing. Delete the cell.
    If it exits 8 with `crypto: wipe-job: job lora-gemma-2-2b-dolly still running in process group <N> ...
    (refuse:job-live)`, a run of the job is still alive (an orphan after a kernel kill) and nothing was wiped: run
    the stop-job command that line names, in the same temporary cell (step 12, "Live run": SIGTERM, up to 90 s,
    SIGKILL only after, then the group gone and the newest checkpoint decrypting), record its lines, then run
    this step again.
23. Clear the sealed paste: delete every line between the two `"""` of `BELLA_SEALED = """`, so the cell reads as
    shipped. Clear the launcher cell's output and save the notebook: one cell, no outputs, the launcher's text as
    shipped. The preflight of step 24 refuses the launcher and its checkpoint as a paste and a run leave them (a
    filled slot: `BELLA_SEALED is not empty`; any output, the exit line's log block of child stderr included: `outputs
    not cleared`), both naming this step; only run.sh's own `--live` checks admit that state while the cell runs. Clearing keeps the paste and the log
    block out of the remote store push. The paste may still be in IPython's history and RTC's document, as ciphertext.
24. In a temporary cell: `!/tmp/clara-$(id -u)/venv/bin/python -B /tmp/clara-$(id -u)/bella/preflight.py --after-wipe`
    (`-B`, as every command here that runs bella Python: no bytecode under the unpacked bundle; preflight lists any
    `.pyc` compiled from the bundle's own source as `bytecode under the bundle: delete it`). It prints
    a start line (files, bytes), a progress line at least every 30 s, and always ends with `preflight: N problems`
    within its 240 s budget (`--budget-s`); a budget that runs out is a problem, never a pass. It must report 0
    problems, and its launcher check must find nothing (the saved notebook is the bundle's launcher, one cell, no
    outputs: `launcher_problem` is None). Then delete the cell and save again. If a problem names the launcher
    notebook because an autosave caught this cell, delete it, save, and run step 24 once more. It scans the synced home, `~/.cache/clara` (out, tmp and the rest of the cache) and the bundle in `/tmp/clara-<uid>/bella` for a token
    or an age identity, naming the file and the pattern, never the value; it does not scan the session venv's
    `lib/python3.11/site-packages` or the HF hub blob store, and says so; any `/dev/shm/clara-*` left is a problem,
    and one a live run still holds says so with its process group and the stop-job command: run it, then step 22
    and this step again.
25. Only when the job is finished (its last launch ended `launch: exit 0` with the epoch done; never on 75 or 143,
    whose resume needs the bundle): in a temporary cell, `!rm -rf /tmp/clara-$(id -u)/bella`, then delete the cell
    and save. run.sh keeps the unpacked bundle after every run, a finished epoch included, because steps 22 and 24 run
    crypto.py and preflight.py from it; both hold it to BUNDLE.json first and refuse a changed tree
    (`(refuse:bundle-mismatch)`, nothing run). It is public code on local disk, outside the synced home, so keeping
    it until here pushes nothing. A `~/.cache/clara/bella` an earlier session left on the home (an older layout)
    is a stale copy: remove it the same way, `!rm -rf ~/.cache/clara/bella`. With a JupyterLab terminal,
    type them there instead, without the `!`.
26. Stop the server from the platform's controls right away, within the 5 min. The heartbeat stops with the
    job, so an idle session would otherwise run into the 45-min cull; never rely on the cull.
27. Record: the session start and stop times (UTC), the exit code and the launcher's `launch: exit` line, the
    last step, the receipt line, each checkpoint's sha256 and whether it was uploaded, the preflight result, and the
    `.age` name of the slot screenshot. A stopped or interrupted cell still prints its `launch: exit ...; stop`
    line (launch.py prints it on SystemExit too); record it as printed.

## Fallback: terminal launch

**Unavailable on the testbed**: it offers no terminals (`terminals no`, measured Nov 2026).
The code stays, opt-in, for a server that does. Used only when step 0's summary shows `terminals yes` and the sealed
paste cannot be used; anything else stops as step 0 says. The launch then goes on in a JupyterLab Terminal of the same
session, with no restart: launch.py runs there by hand with
`--terminal` and reads the blob with getpass on the terminal's own pty. No panel, no JavaScript renderer, no comm.
The sealed paste stays the primary path; this section changes nothing in the cell. Steps 8-10 and the exit codes hold
as above, and Stop is the same Stop.

**The cull is unmeasured here.** The 45-min idle cull counts silent cells, `nohup` and `tmux` as idle (measured). A
terminal is none of those, but nobody has measured whether the platform's cull counts terminal output as activity.
jupyter_server records terminal activity in its `last_activity` on every websocket message to or from a terminal
page, so output counts there only while a browser tab holds that terminal open; which signal the platform's culler reads is
unknown (RUN_CONTRACT.md, "Opt-in: terminal launch"). Keep the tab with the terminal open, and stop at the first
sign of a cull.

28. Run the launcher cell once (steps 11-12) with `BELLA_SEALED` empty: it unpacks the bundle, records its sha256
    and prints `launch: bundle sha256 <64 hex> verified` and the seal line; nothing runs.
29. Open a terminal (File > New > Terminal). Its first line is `unset HISTFILE`: the launch command carries no secret
    (the blob is typed at getpass, which the shell never reads), but a history file would land in the synced home,
    which is pushed at stop and which step 24 refuses. Then give it the session start, since the kernel's `%env` of
    step 10 does not reach a terminal: `export BELLA_SESSION_START_UTC=<start from step 8, ISO 8601, with Z>`, and on
    the 8 h preset `export BELLA_SESSION_HOURS=8`.
30. Type this command, verbatim:
    ```sh
    env -u HISTFILE HISTSIZE=0 /tmp/clara-$(id -u)/venv/bin/python -B /tmp/clara-$(id -u)/bella/launch.py lora --terminal --secrets --setup --assistant-disabled-confirmed --config /tmp/clara-$(id -u)/bella/jobs/lora-gemma-2-2b-dolly.toml --max-minutes 40
    ```
    When `/tmp/clara-$(id -u)/venv/bin/python` does not exist yet (the first launch of a session; `ls` it), type `python3`,
    the image interpreter, in its place: `--setup` builds the venv before the blob is asked for (step 13). The job is the
    config's, `lora-gemma-2-2b-dolly`, as the cell names it. launch.py prints
    `launch: bundle sha256 <64 hex> verified` (it must equal the READY output's) and `secrets blob:`; paste the blob
    there and press Enter: nothing is echoed. A malformed blob exits 5 before anything runs; type the command again.
    `launch: refusing: ...; nothing ran` and exit 5: no terminal on stdin, a config outside the bundle's `jobs/`, or
    a `BELLA_JOB` set to another job; Stop and record it.
31. During the run the terminal shows the cell's progress lines and the whole launch log, a line at least every 60 s
    (launch.py's own `launch: alive` when the job is silent). Keep the browser tab with the terminal open. Stop at
    the first sign of a cull: the terminal shows it lost its connection, the page asks to reconnect or log in again,
    or the platform shows the server stopping. Then Stop, and record the time and what showed: it is a
    measurement of the terminal cull.
32. When it exits, the terminal shows the same `launch: exit <n>; ...; <rerun|stop>` line as the cell. `rerun`: in
    the same terminal type the command again (the shell's in-memory history still recalls it) and paste the blob
    again. Anything else: Stop, exactly as steps 19-20 say.
33. Stop is steps 22-27, with 22 and 24 typed in this terminal (the preferred variant), without the leading `!`.
    Step 23 still clears the launcher cell's output from step 28. Type `exit` in the terminal after step 25 and
    before step 26.

## What leaves the testbed, and where it is decrypted

- The remote store push at session stop carries only `*.age` files, the cleared launcher and the bundle's own files
  (preflight enforces this). Checkpoints come back from the checkpoint repository, never from the remote store.
- Decryption happens on the operator host only: `pack.py unpack` with the operator identity, plus the hub pull.
- The launch-1 metrics (tok/s, GPU and host peaks, estimate against measured, loss, resume steps, unpinned imports)
  are read from the decrypted receipt, each labelled measured, derived or estimated.
