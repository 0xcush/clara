# keys

`recipient.txt` holds the operator recipient: a public X25519 key, `age1...`. It is the only key
material committed or uploaded. Its identity (`KEYDIR/age-identity.txt`, 0600, outside the repo) stays with the operator; nothing here reads it.
`KEYDIR` in these docs is the operator's key directory (`~/.config/clara` is the tools' default; `--out` and
`--identity-dir` override it). To use your own keys, generate an age identity with any age tool and put its `age1...` line in `recipient.txt`.

`manifest.py check` (and so `manifest.py bundle`) and `gate.py verify-bundle` refuse a bundle whose
`recipient.txt` is missing, the `PLACEHOLDER` line or not exactly one age recipient, and any private
key material anywhere in the tree: an age identity, a private key block, `HF_TOKEN` set to a value,
a file named like an age identity (`*identity*.txt`, `*.age-key`, `keys.txt`, any `.txt` in a
`keys/` directory other than exactly `keys/recipient.txt`). run.sh exits 8 on a bundle with the placeholder.

Per job (README.md, "Key entry"):

- `make_blob.py new-job JOB` (operator's machine, standard library only): a fresh job identity,
  generated there and never on the operator host, written age-keygen style to a new file
  (`KEYDIR/jobs/JOB.key`, or `--out PATH`; O_EXCL, 0600, in a 0700 dir made if missing).
  A JOB that already has a key file there is refused, never overwritten. Prints the job recipient
  and its key id (first 16 hex digits of sha256 of the recipient string) on every run, then the
  HF token at a hidden prompt and the blob, to a terminal only (`--force` for a pipe or file;
  `--no-blob` to stop after the key).
- `make_blob.py JOB_KEY_FILE`: the blob from an existing job key file and the HF token.
- `make_blob.py seal JOB_KEY_FILE --to RECIPIENT` (the launcher's key entry, TESTBED.md step 12): the
  blob as above, wrapped in the sealed envelope (`blob.seal_envelope`: the job, from the key file, and the
  key id of RECIPIENT) and encrypted to RECIPIENT, the X25519 key the launcher's kernel printed, as a
  standard ASCII-armored age file (one X25519 stanza, ChaCha20-Poly1305 STREAM). Printed to a terminal only
  (`--force` otherwise), after the recipient and key id on stderr. `age -r RECIPIENT -a` over the same
  envelope writes the same format. ChaCha20-Poly1305 and HKDF-SHA256 are pure Python here too, tested
  against the RFC 7539/5869 vectors and against pyrage and `cryptography` (`tests/test_sealed.py`).
- Keygen provenance: every run first prints, to stderr, `make_blob: sha256 make_blob.py <hex>
  blob.py <hex>` of the files it loaded (blob.py runs from the bytes hashed). The operator runs
  keygen with `--self-check MAKE_BLOB_SHA256 BLOB_SHA256` set to the hashes at the commit the
  bundle is cut from (`git show <commit>:bella/keys/make_blob.py | sha256sum`, same for
  `bella/keys/blob.py`); on a mismatch it exits 2 naming the file, before any key is made or read
  and before any prompt. The printed line is recorded with the recipient.
- Its X25519 is pure Python (RFC 7748 ladder, tested against the RFC 7748 section 5.2 vectors):
  not constant-time, operator machine only, never runs on the node. Nothing in bella imports it
  (`tests/test_operator_identity.py`).
- `blob.py`: the blob format (base64 of `{"version": 1, "job_key": ..., "hf_token": ...}`), the
  Bech32 encoding and checks for age recipients and identities (`parse_recipient` names a wrong
  prefix, a failed checksum or a wrong key length), the key id, age's ASCII armor and the sealed
  envelope (`{"version": 1, "job": ..., "key_id": ..., "blob": ...}`); shared by the launcher,
  sealed.py, the gate and make_blob.py. No curve arithmetic.
- `emit_job_key.py`: retired, not part of the testbed guide (it made the job key on the operator host). Kept only
  for `tests/test_blob.py`'s fixtures.

`jobs/<job>.recipient` (optional, public): the recipient line `new-job` printed for that job.
When the bundle has one, a blob whose job identity has another recipient is refused before any
stage, exit 8 (`crypto.check_job_recipient`; by launch.py's `install_job_key` when the launcher has
pyrage, else by run.sh's `crypto.py check` in the session venv). It catches a blob pasted for the
wrong job, not a tampered bundle. A malformed record (not one line, bad prefix, checksum or length)
is refused too. `manifest.py check` admits a `.recipient` only directly under `keys/jobs/` and only
as exactly one age recipient line.

Recorded job keys. Each line gives the job's key id, the first 16 hex digits of sha256 of its recipient
string. A job that shares a key id with another uses that job's identity, so one sealed blob opens both runs'
checkpoints without re-addressing (TESTBED.md, "Eval job", first option); the recipient lines in `jobs/` are
byte for byte equal.

- lora-gemma-2-2b-dolly, key id 6d2e802e171917cf
- lora-gemma-2-9b-dolly, key id c21da322291de05d
- lora-gemma-4-12b-dolly, key id b5be8ff0ab7ecbcf
- sft-gemma-4-e4b-gov, key id 463f89d4418cccb1
- sft-gemma-4-12b-gov, key id 086537ff4dec78a7
- eval-gemma-4-e4b-gov, key id 463f89d4418cccb1, the identity of sft-gemma-4-e4b-gov
- eval-gemma-4-12b-gov, key id 086537ff4dec78a7, the identity of sft-gemma-4-12b-gov
- grpo-gemma-4-e4b-gov, key id 463f89d4418cccb1, the identity of sft-gemma-4-e4b-gov
- eval-gemma-4-e4b-grpo, key id 463f89d4418cccb1, the identity of sft-gemma-4-e4b-gov
- sft-qwen3-5-9b-gov, key id f35796d3eb34566d
- eval-qwen3-5-9b-gov, key id f35796d3eb34566d, the identity of sft-qwen3-5-9b-gov
- sft-qwen3-5-9b-gov-lr2, key id f35796d3eb34566d, the identity of sft-qwen3-5-9b-gov
- sft-gemma-4-e4b-gov-lr2, key id 463f89d4418cccb1, the identity of sft-gemma-4-e4b-gov
- eval-gemma-4-e4b-gov-lr2, key id 463f89d4418cccb1, the identity of sft-gemma-4-e4b-gov
- eval-qwen3-5-9b-gov-lr2, key id f35796d3eb34566d, the identity of sft-qwen3-5-9b-gov
- eval-qwen3-5-9b-gov-lr2v, key id f35796d3eb34566d, the identity of sft-qwen3-5-9b-gov
- sft-qwen3-5-4b-gov-lr2, key id f35796d3eb34566d, the identity of sft-qwen3-5-9b-gov
- eval-qwen3-5-4b-gov-lr2, key id f35796d3eb34566d, the identity of sft-qwen3-5-9b-gov
- sft-gemma-4-e4b-gov-v2, key id 463f89d4418cccb1, the identity of sft-gemma-4-e4b-gov
- eval-gemma-4-e4b-gov-v2, key id 463f89d4418cccb1, the identity of sft-gemma-4-e4b-gov
- sft-qwen3-5-9b-gov-v3, key id f35796d3eb34566d, the identity of sft-qwen3-5-9b-gov
- eval-qwen3-5-9b-gov-v3, key id f35796d3eb34566d, the identity of sft-qwen3-5-9b-gov
- sft-qwen3-5-9b-gov-v4, key id f35796d3eb34566d, the identity of sft-qwen3-5-9b-gov
- eval-qwen3-5-9b-gov-v4, key id f35796d3eb34566d, the identity of sft-qwen3-5-9b-gov
- sweep-qwen35-gov, key id 0542d1b1d5dc6cc0
- teacher-qwen35-27b-gov, key id 5af64102a20a4c83

No job identity is needed on the operator host: every output is encrypted to the operator recipient as well as
the job recipient, and the operator host decrypts and resumes with its own identity.

Replacing the recipient, should the operator identity ever be rotated: derive the public key from the
identity on the operator host with any age tool, put the `age1...` line in `recipient.txt` in place of the
old one, keep the comments, commit (`bella: set operator recipient`) and cut a new bundle.
