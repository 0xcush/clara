# clara_receipts

Provenance for answers: content-addressed source snapshots (an RFC 9162 Merkle tree with inclusion
proofs) and signed answer receipts that bind a question, its cited chunks, the model, the code commit
and the core's outputs. `verify/clara_receipts_verify` is an independent verifier. Backs claims C7-C10
in `paper/outline.md`.

## Format

A receipt is an [in-toto Statement v1](https://github.com/in-toto/attestation/blob/main/spec/v1/statement.md)
inside a [DSSE](https://github.com/secure-systems-lab/dsse/blob/master/protocol.md) envelope, signed with
Ed25519.

- DSSE signs `PAE(payloadType, payload) = "DSSEv1" SP len(type) SP type SP len(body) SP body`, the exact
  payload bytes. No JSON canonicalisation sits inside the signature, so producer and verifier cannot
  disagree about what was signed.
- Statement v1 is what SLSA provenance and Sigstore bundles carry: a receipt can later be wrapped in a
  Sigstore bundle or checked with in-toto tooling without changing its content. Fulcio/Rekor are not used
  (keyless signing needs an OIDC identity and a public transparency log, which publishes outside the signing host).
- `payloadType` is `application/vnd.in-toto+json`; `subject` is one entry, name `answer`, digest the
  SHA-256 of the answer's canonical text; `predicateType` is `https://futuros.xyz/clara/receipt/v0`.
- The payload is the JCS form of the statement, the envelope is JCS with standard padded base64 and one
  signature whose `keyid` is SHA-256 of the raw 32-byte public key. There is no timestamp: the same
  inputs and key give the same envelope bytes (Ed25519 signing is deterministic).

Schemas (JSON Schema 2020-12) in `schemas/`: `receipt-v0` (predicate), `statement-v0`,
`dsse-envelope-v0` (reaches the statement through `contentSchema`), `snapshot-v0` (manifest).

## Canonical bytes

- JSON: RFC 8785 (JCS). Members sorted by UTF-16 code units, ECMAScript string escaping and number
  serialisation over IEEE 754 doubles. Parsing is strict: UTF-8, no duplicate keys, no NaN/Infinity;
  integers beyond 2^53 become the double an RFC 8785 reader would see.
- Text: UTF-8, one leading BOM removed, CRLF and CR to LF, Unicode NFC.
- Core outputs are already canonical bytes: their SHA-256 is taken over the exact bytes, never
  re-canonicalised. For `clara_core` that is the result JSON without the trailing newline the CLI adds.
  The core's canonical form (sorted keys, no whitespace, numbers as strings, ASCII keys) coincides with
  JCS, so the `input_sha256` the core reports is the SHA-256 of the JCS input, and the bytes of the
  embedded `certificate` object are the JCS form of that object; the end-to-end test asserts both.
- Hash: SHA-256 throughout.

## Snapshots

A snapshot is a directory of documents keyed by relative POSIX path (NFC, no `#`, no control characters,
no `.`/`..`; symlinks refused).

| Document | Chunk | Chunk id | Chunk bytes |
|---|---|---|---|
| `.txt`, `.md` | paragraph: maximal run of lines that are not blank (blank = only spaces and tabs) | `<path>#p<k:06d>` | UTF-8 of the paragraph, lines joined by `\n` |
| `.json`, top-level array | element `k` | `<path>#r<k:06d>` | JCS of the element |
| `.json`, top-level object | member `name` | `<path>#k:<name>` | JCS of the value |
| `.json`, scalar | the value | `<path>#v` | JCS of the value |

Other extensions are refused. The first `#` of a chunk id separates the path. Leaf data is
`UTF8(chunk_id) || 0x00 || SHA256(chunk bytes)`; leaves are sorted by the UTF-8 bytes of their chunk ids.
The tree is RFC 6962 / RFC 9162: `leaf = SHA256(0x00 || data)`, `node = SHA256(0x01 || left || right)`,
split at the largest power of two below n, odd nodes carried up without duplication; the empty tree's
head is `SHA256("")`.

The manifest (JCS) lists documents (path, kind, SHA-256 of the raw bytes, chunk count), leaves in order
(chunk id, chunk digest, leaf hash, `chars` = length in code points), `root`, `tree_size` and
`snapshot_id` = SHA-256 of the JCS manifest without `snapshot_id`. The root binds chunk contents; the
snapshot id also binds the raw documents and the manifest itself.

## Receipt predicate

| Field | Meaning |
|---|---|
| `schema_version` | `clara.receipts.receipt/0` |
| `question_sha256` | SHA-256 of the question's canonical text |
| `answer_sha256` | SHA-256 of the answer's canonical text; equals the subject digest |
| `snapshot` | `root`, `tree_size`, `snapshot_id` of the snapshot the citations come from |
| `citations[]` | per cited chunk, in citation order: `chunk_id`, `chunk_sha256`, `leaf_hash`, `inclusion_proof` (`leaf_index`, `path` leaf to root), `span` (`start`, `end`: half-open code point range in the chunk's canonical text) or null |
| `model` | `name`, `weights_sha256`, `adapter_sha256` or null |
| `code_commit` | 40-hex git commit of the code that produced the answer |
| `core[]` | per core call: `input_sha256`, `output_sha256`, `certificate_sha256` or null |

All fields are required; absent values are null, so the shape never varies.

## Use

    uv run --project receipts python -m clara_receipts snapshot SOURCES/ --out manifest.json
    uv run --project receipts python -m clara_receipts prove manifest.json 'doc.md#p000003'
    uv run --project receipts python -m clara_receipts sign \
        --key KEYDIR/receipt-signing.pem --passphrase-env CLARA_RECEIPT_KEY_PASSPHRASE \
        --question q.txt --answer a.txt --snapshot manifest.json --cite 'doc.md#p000003' \
        [--citations cites.json] --model-name NAME --weights W | --weights-sha256 HEX \
        [--adapter A | --adapter-sha256 HEX] --code-commit SHA --core IN OUT CERT|- ... --out receipt.json
    uv run --project receipts python -m clara_receipts pubkey --key KEY --passphrase-fd 3 3<PASSFILE > pub.pem

Key options, for `sign` and `pubkey`: `--key PEM` with `--passphrase-env NAME` or `--passphrase-fd N`, or
`--ssh-agent-key PUB` (an `ssh-ed25519` public key line naming the agent key at `$SSH_AUTH_SOCK`), or
`--key PEM --allow-unencrypted-key`. There is no option that takes the passphrase itself.

    uv run --project receipts python -m clara_receipts_verify receipt.json --pubkey pub.pem \
        [--snapshot manifest.json] [--artefact question=q.txt --artefact 'core[0].output=out.json' ...] \
        [--require-artefacts]

The verifier prints a JCS verdict listing every check and exits 0 only if all hold (1 if any fails,
2 on usage errors). Checks: envelope parse and schema, payload type, keyid, signature over PAE, statement
parse and schema, payload is the JCS form of the statement, subject digest equals `answer_sha256`,
citations unique, and per citation the leaf hash recomputed from chunk id and digest, the inclusion proof
against the signed root and tree size (the algorithm of draft-ietf-trans-rfc6962-bis-42 section 2.1.3.2,
published as RFC 9162: `tree_size` 0, a negative or out-of-range index, leftover or missing path elements
and hashes that are not 32 bytes all fail; the producer applies the same check before signing) and the
span bounds. With `--snapshot`: the manifest's
schema, leaf hashes and order, recomputed root, tree size, snapshot id, and each citation against its
manifest leaf and `chars`. With `--artefact name=path`: SHA-256 recomputed from the file (question and
answer through text canonicalisation; weights, adapter, `core[i].input|output|certificate` as exact
bytes). `--require-artefacts` fails unless every digest the receipt binds has its artefact.

## Claims

Labels: `proven` holds under the stated assumptions, `measured` is a number from a run, anything else is
listed as not proven. Assumptions, adversary and argument are in `THREAT_MODEL.md`.

| Label | Claim |
|---|---|
| `proven` | Integrity and origin of every bound field: a verifying receipt was signed by the key holder over exactly these bytes, and with artefacts each bound digest pins its file. Assumes Ed25519 EUF-CMA, SHA-256 collision resistance and an authentic public key (C7, C8). |
| `proven` | Inclusion of each cited chunk in the snapshot: its leaf is at `leaf_index` of the tree whose `root` and `tree_size` the receipt signs, by RFC 9162 section 2.1.3.2 applied strictly. Same assumptions (C9). |
| `measured` | Nothing in v1. |
| not proven | That the answer is correct or follows from its citations; that the named weights, adapter or commit were run; when the receipt was made, freshness, revocation; anything after key compromise; core optimality; source authenticity. |

The proofs are arguments on paper, not machine-checked. The tamper suite and the external vectors test
the implementation of the checks; they are not separate claims.

## Key custody

The signing key exists only on the signing host. It never goes to the RedCLARA/CEDIA BELLA II testbed, into
`bella/` or anything staged for upload, or into this repository; testbed jobs do not sign. This package
never contains or generates a production key. Make one on the signing host with
`umask 077; openssl genpkey -algorithm ed25519 -aes-256-cbc -out KEYDIR/receipt-signing.pem`
(it prompts for the passphrase), or keep it in ssh-agent.

The signer takes a passphrase-encrypted PKCS#8 PEM Ed25519 key, passphrase from an environment variable
or a file descriptor, never argv; or an Ed25519 key held by ssh-agent, whose signatures are checked
against the requested public key before use; or, only with `--allow-unencrypted-key`, an unencrypted
PKCS#8 key. Key files must be regular files owned by the caller with no group or other access; symlinks
are refused. Only public keys are shared; a verifier needs nothing else. Tests use throwaway keys and
per-run passphrases in temp directories.

## Independence

`clara_receipts_verify` re-implements JCS (shortest round-trip digits by search rather than `repr`,
explicit UTF-16 code units), text canonicalisation, Merkle hashing (recursive tree head, the RFC 9162
proof walk), PAE, strict base64, Ed25519 SubjectPublicKeyInfo parsing and statement parsing. From the
outside world it uses the Python standard library (including `hashlib`, `json`, `unicodedata`), the
Ed25519 verify primitive of `cryptography` (and the `InvalidSignature` class it raises, which the
producer also catches when checking ssh-agent signatures), and `jsonschema` for the schemas, which the
producer never imports. `tests/test_independence.py` checks the imports of both packages by AST and runs the verifier
with the producer made unimportable.

## Tests

    make -C receipts test          # or: uv run --project receipts pytest receipts -q
    uv run --project receipts --python 3.11 pytest receipts -q

Supported on CPython 3.11 and 3.12 (`.python-version` selects 3.12 by default); the pytest summary
prints the interpreter version.

JCS against the reference vectors of RFC 8785's author (`tests/vectors/jcs/`, provenance in
`PROVENANCE.md`) and the draft's number serialisation table; both Merkle implementations against
transparency-dev/merkle's 98 inclusion probes and its tree constants, copied unchanged with their git
object ids (`tests/vectors/merkle/PROVENANCE.md`), a literal transcription of RFC 6962 MTH/PATH for
n = 1..64 and every proof of every leaf; each strict-inclusion rejection case, in both implementations
and in re-signed receipts; key loading (encrypted, wrong or missing passphrase, unencrypted without the
flag, group- or world-readable files, an in-process ssh-agent and, where AF_UNIX sockets are allowed, a
real one); 1000 random snapshots and receipts on which producer and verifier agree (Hypothesis,
derandomised); the schema-derived tamper suite; determinism within and across processes; and an
end-to-end receipt for a real `clara_core` solve of `core/tests/fixtures/budget_small.json`. The tamper
mutation count is printed in the pytest summary.
