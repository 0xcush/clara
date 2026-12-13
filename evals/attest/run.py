"""Sign one receipt per answered transcript row and measure its overhead.

A cite token is resolved with the same rule as the reward (`clara_train.numerals.resolve_id`):
exact id, or a `core:<16 hex>` prefix of exactly one cite id returned in that row's tool
results. Cell citations carry a chunk in one snapshot tree (the World Bank masked view, or
V-Dem). The receipt schema binds a single snapshot, so an answer that cites both trees is
`multi_root` and is not signed. Core tools are re-solved from the canonical bytes of their
`document` argument; the receipt binds that output, and a transcript `output_sha256` that
differs is `core_mismatch`. A document the solver rejects, where the transcript's tool result was
an error too, is `core_rejected`: the model sent a malformed call and saw the error, nothing
disagrees, and the call binds nothing.
"""

import argparse
import json
import re
import time
from pathlib import Path

from clara_core import canonical as core_canonical
from clara_receipts import dsse, jcs, keys
from clara_receipts.receipt import Cite, CoreCall, Model, ReceiptError, build_receipt
from clara_receipts.snapshot import SnapshotError
from clara_receipts_verify.check import verify
from clara_train.build import DEFAULT_SEED
from clara_train.numerals import citations, resolve_id

from agent.env import Env

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
# Document-shaped core tools. Episode steps are a trajectory, not one re-solvable document.
_CORE_TOOLS = ("solve_budget", "appraise_projects", "fiscal_scenarios", "simulate_policy")
_SOLVERS = None


class AttestError(ValueError):
    pass


def _solvers() -> dict:
    global _SOLVERS
    if _SOLVERS is None:
        from clara_train.tools import core_appraise, core_fiscal, core_microsim, core_solve

        _SOLVERS = {
            "solve_budget": core_solve,
            "appraise_projects": core_appraise,
            "fiscal_scenarios": core_fiscal,
            "simulate_policy": core_microsim,
        }
    return _SOLVERS


def nearest_rank(values: list, q: int):
    """Nearest-rank percentile, the same index as training's token stats."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, -(-q * len(ordered) // 100) - 1)]


def _round_ms(value):
    return None if value is None else round(value, 3)


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows or rows[0].get("kind") != "meta":
        raise AttestError(f"{path}: expected a meta line first")
    return rows


def _question(row: dict) -> str:
    for message in row["messages"]:
        if message.get("role") == "user":
            return message.get("content") or ""
    raise AttestError(f"{row.get('id')}: no user message")


def _answer(row: dict) -> str:
    for message in reversed(row["messages"]):
        if message.get("role") == "assistant" and message.get("content"):
            return message["content"]
    raise AttestError(f"{row.get('id')}: no assistant answer")


def _tool_results(row: dict) -> list:
    out = []
    for message in row["messages"]:
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except json.JSONDecodeError:
                continue
        if isinstance(content, (dict, list)):
            out.append(content)
    return out


def _index_cites(results: list) -> dict[str, dict]:
    found: dict[str, dict] = {}

    def walk(obj):
        if isinstance(obj, dict):
            cite = obj.get("cite")
            if isinstance(cite, list):
                for rec in cite:
                    if isinstance(rec, dict) and isinstance(rec.get("id"), str):
                        found.setdefault(rec["id"], rec)
            for value in obj.values():
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    for result in results:
        walk(result)
    return found


def _span(rec: dict) -> tuple[int, int] | None:
    """None when the cite names the whole chunk. A present but unusable span is an error."""
    if "span" not in rec or rec["span"] is None:
        return None
    span = rec["span"]
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        raise ValueError(f"span {span!r}")
    return int(span[0]), int(span[1])


def match_cites(answer: str, results: list, trees: dict) -> tuple[list[str], list[Cite], set[str]]:
    """Unresolved tokens, snapshot citations in answer order, and the trees those citations use.

    A core id has no chunk: it resolves (or counts as unresolved) but is not a snapshot citation.
    A cell cite whose chunk is missing from the loaded trees, or whose leaf hash is not that
    tree's leaf, is unresolved: there is nothing to prove.
    """
    records = _index_cites(results)
    unresolved: list[str] = []
    cites: list[Cite] = []
    seen: set[Cite] = set()
    used: set[str] = set()
    for token in citations(answer):
        full, status = resolve_id(token, set(records))
        if status != "ok":
            unresolved.append(token)
            continue
        rec = records[full]
        chunk = rec.get("chunk")
        if not isinstance(chunk, str):
            continue
        owners = []
        for name, tree in trees.items():
            try:
                _, leaf = tree.leaf(chunk)
            except SnapshotError:
                continue
            owners.append((name, leaf))
        if len(owners) != 1:
            unresolved.append(token)
            continue
        name, leaf = owners[0]
        if rec.get("leaf_hash") and rec["leaf_hash"] != leaf["leaf_hash"]:
            unresolved.append(token)
            continue
        try:
            cite = Cite(chunk, _span(rec))
        except (TypeError, ValueError):
            unresolved.append(token)
            continue
        if cite in seen:
            continue
        seen.add(cite)
        cites.append(cite)
        used.add(name)
    return unresolved, cites, used


def _paired(row: dict) -> list[tuple[dict, dict]]:
    pending: list[dict] = []
    pairs = []
    for message in row["messages"]:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            pending.extend(message["tool_calls"])
        elif message.get("role") == "tool" and pending:
            call = pending.pop(0)
            content = message.get("content")
            if isinstance(content, str):
                try:
                    content = json.loads(content)
                except json.JSONDecodeError:
                    content = {}
            pairs.append((call, content if isinstance(content, dict) else {}))
    return pairs


def _arguments(call: dict) -> dict | None:
    args = call.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    return args if isinstance(args, dict) else None


def core_calls(row: dict) -> tuple[list[CoreCall], int, int]:
    """Re-solved core calls, how many transcript results disagreed, and how many were rejected.

    `input_sha256` is `clara_core.canonical` of the tool's `document` argument, which is the
    bytes the core hashes. The receipt binds the re-solved output, so a tampered transcript
    hash is counted and not what gets signed. A call whose document is missing, not a dict or
    rejected by the solver binds nothing: it is `rejected` when the transcript's result was an
    error too, and a mismatch when the transcript reported success for it.
    """
    solvers = _solvers()
    calls: list[CoreCall] = []
    mismatch = rejected = 0
    for call, result in _paired(row):
        name = call.get("name")
        if name not in solvers:
            continue
        errored = result.get("status") == "error"
        args = _arguments(call)
        doc = None if args is None else args.get("document")
        solved = None
        if isinstance(doc, dict):
            try:
                solved = solvers[name](doc)
                digest = core_canonical.sha256(doc)
            except (ValueError, TypeError, KeyError):
                solved = None
        if solved is None:
            if errored:
                rejected += 1
            else:
                mismatch += 1
            continue
        if result.get("output_sha256") != solved.get("output_sha256"):
            mismatch += 1
        calls.append(CoreCall(digest, solved["output_sha256"], solved.get("certificate_sha256")))
    return calls, mismatch, rejected


def _trees(env: Env) -> dict:
    trees = {"wb": env.snap.view.tree}
    vdem = getattr(env.snap, "vdem", None)
    if vdem is not None:
        trees["vdem"] = vdem.tree
    return trees


def _safe(text: str) -> str:
    return _SAFE.sub("_", text)[:80] or "row"


def _percentile_pair(values: list, *, ms: bool) -> dict:
    median, p95 = nearest_rank(values, 50), nearest_rank(values, 95)
    if ms:
        median, p95 = _round_ms(median), _round_ms(p95)
    return {"median": median, "p95": p95}


def _markdown(report: dict) -> str:
    def cell(value, digits=None):
        if value is None:
            return "--"
        return f"{value:.{digits}f}" if digits is not None else str(value)

    byte = report["receipt_bytes"]
    sign = report["sign_ms"]
    verify_ms = report["verify_ms"]
    lines = [
        "# Receipt overhead",
        "",
        "| | median | p95 |",
        "|---|---:|---:|",
        f"| receipt bytes | {cell(byte['median'])} | {cell(byte['p95'])} |",
        f"| sign ms | {cell(sign['median'], 3)} | {cell(sign['p95'], 3)} |",
        f"| verify ms | {cell(verify_ms['median'], 3)} | {cell(verify_ms['p95'], 3)} |",
        "",
        f"n answers {report['n_answers']}, receipted {report['n_receipted']}, "
        f"unresolved {report['unresolved']}, multi_root {report['multi_root']}, "
        f"core_mismatch {report['core_mismatch']}, core_rejected {report['core_rejected']}.",
        "",
        "Nearest-rank median and p95 over receipted answers. A `[wb:...]`, `[vdem:...]` or "
        "`[core:...]` token matches a `cite` record in that row's tool results by id; "
        "`core:<16 hex>` matches the one returned id it prefixes. Anything else is unresolved "
        "and is left out of the receipt. Cell citations from both the World Bank masked tree "
        "and the V-Dem tree are multi_root and get no receipt. A core `document` is re-solved "
        "from its canonical bytes; a transcript `output_sha256` that differs, or a success the "
        "re-solve rejects, is core_mismatch, and the receipt binds the re-solved digests. A "
        "document the solver rejects where the transcript also returned an error is core_rejected "
        "(a malformed call the model saw fail) and binds nothing.",
        "",
        "A receipt proves what was cited and signed. It does not prove that the answer is correct.",
        "",
    ]
    return "\n".join(lines)


def _latex(report: dict) -> str:
    def cell(value, digits=None):
        if value is None:
            return "--"
        return f"{value:.{digits}f}" if digits is not None else str(value)

    byte, sign, verify_ms = report["receipt_bytes"], report["sign_ms"], report["verify_ms"]
    return "\n".join([
        "% T4 Receipt overhead (C10). Nearest-rank median and p95 over receipted answers.",
        "\\begin{tabular}{lrr}",
        "\\hline",
        " & median & p95 \\\\",
        "\\hline",
        f"receipt bytes & {cell(byte['median'])} & {cell(byte['p95'])} \\\\",
        f"sign ms & {cell(sign['median'], 3)} & {cell(sign['p95'], 3)} \\\\",
        f"verify ms & {cell(verify_ms['median'], 3)} & {cell(verify_ms['p95'], 3)} \\\\",
        "\\hline",
        f"\\multicolumn{{3}}{{l}}{{\\footnotesize {report['n_receipted']} of {report['n_answers']} answers "
        f"receipted; core mismatch {report['core_mismatch']}, core rejected {report['core_rejected']}}} \\\\",
        "\\end{tabular}",
        "",
    ])


def attest(transcripts: Path, env: Env, private_key, weights_sha256: str, out: Path) -> tuple[dict, int]:
    if not _HEX64.match(weights_sha256):
        raise AttestError("--weights-sha256 must be 64 lowercase hex characters")
    files = sorted(transcripts.glob("*.jsonl"))
    if not files:
        raise AttestError(f"{transcripts}: no transcript jsonl")
    trees = _trees(env)
    roots = env.roots()
    pub = dsse.public_pem(private_key.public_key())
    out.mkdir(parents=True, exist_ok=True)
    receipts = out / "receipts"
    receipts.mkdir(exist_ok=True)
    (out / "pubkey.pem").write_bytes(pub)

    answers = []
    failed = 0
    for path in files:
        loaded = _load_jsonl(path)
        meta, rows = loaded[0], loaded[1:]
        if meta.get("snapshot") != roots:
            raise AttestError(f"{path.name}: snapshot does not match the rebuilt view")
        commit = meta.get("code_commit")
        if not isinstance(commit, str) or not _COMMIT.match(commit):
            raise AttestError(f"{path.name}: code_commit must be 40 lowercase hex characters, got {commit!r}")
        model_id = meta.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise AttestError(f"{path.name}: meta line has no model_id")
        adapter = meta.get("adapter_sha256")
        for index, row in enumerate(rows):
            if row.get("kind") != "transcript" or row.get("outcome") != "answer":
                continue
            record = _one(path, index, row, trees, private_key, pub, weights_sha256, model_id, adapter, commit, receipts)
            if record.get("error"):
                failed += 1
            answers.append(record)

    receipted = [a for a in answers if a.get("verified")]
    report = {
        "n_answers": len(answers),
        "n_receipted": len(receipted),
        "unresolved": sum(len(a["unresolved"]) for a in answers),
        "multi_root": sum(1 for a in answers if a["multi_root"]),
        "core_mismatch": sum(a["core_mismatch"] for a in answers),
        "core_rejected": sum(a["core_rejected"] for a in answers),
        "receipt_bytes": _percentile_pair([a["bytes"] for a in receipted], ms=False),
        "sign_ms": _percentile_pair([a["sign_ms"] for a in receipted], ms=True),
        "verify_ms": _percentile_pair([a["verify_ms"] for a in receipted], ms=True),
        "answers": answers,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "report.md").write_text(_markdown(report), encoding="utf-8")
    return report, (1 if failed else 0)


def _one(path, index, row, trees, private_key, pub, weights, model_id, adapter, commit, receipts) -> dict:
    rid = str(row.get("id") or index)
    base = {
        "id": rid, "source": path.name, "unresolved": [], "multi_root": False, "core_mismatch": 0,
        "core_rejected": 0,
        "n_cites": 0, "n_resolved": 0, "receipt": None, "bytes": None, "sign_ms": None,
        "verify_ms": None, "verified": False, "tree": None,
    }
    try:
        question, answer = _question(row), _answer(row)
    except AttestError as exc:
        base["error"] = str(exc)
        return base
    results = _tool_results(row)
    unresolved, cites, used = match_cites(answer, results, trees)
    calls, mismatch, rejected = core_calls(row)
    tokens = citations(answer)
    base.update(unresolved=unresolved, core_mismatch=mismatch, core_rejected=rejected, n_cites=len(tokens),
                n_resolved=len(tokens) - len(unresolved))
    if len(used) > 1:
        base["multi_root"] = True
        return base
    tree_name = next(iter(used)) if used else "wb"
    tree = trees[tree_name]
    base["tree"] = tree_name
    try:
        started = time.perf_counter()
        envelope = build_receipt(
            private_key, question=question, answer=answer, snapshot=tree, cites=cites,
            model=Model(model_id, weights, adapter), code_commit=commit, core=calls,
        )
        sign_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        verdict = verify(envelope, pub, jcs.dumps(tree.manifest))
        verify_ms = (time.perf_counter() - started) * 1000
    except ReceiptError as exc:
        base["error"] = str(exc)
        return base
    dest = receipts / f"{_safe(path.stem)}-{index:04d}-{_safe(rid)}.json"
    dest.write_bytes(envelope)
    base.update(receipt=str(dest.relative_to(receipts.parent)), bytes=len(envelope),
                sign_ms=_round_ms(sign_ms), verify_ms=_round_ms(verify_ms), verified=bool(verdict["ok"]))
    if not verdict["ok"]:
        failed = [c["check"] for c in verdict["checks"] if not c["ok"]]
        base["error"] = "verify failed: " + ", ".join(failed)
    return base


def _env(args) -> Env:
    if args.bench_manifest is not None:
        if args.vdem_manifest is not None:
            raise AttestError("--vdem-manifest applies to --manifest")
        return Env.bench(args.bench_manifest, args.bench_mask)
    return Env.training(args.manifest, args.snapshot_seed, args.vdem_manifest)


def _signer(args):
    if args.passphrase_env and args.passphrase_fd is not None:
        raise AttestError("pass --passphrase-env or --passphrase-fd, not both")
    passphrase = None
    if args.passphrase_env:
        passphrase = keys.passphrase_from_env(args.passphrase_env)
    elif args.passphrase_fd is not None:
        passphrase = keys.passphrase_from_fd(args.passphrase_fd)
    return keys.load_private_key(args.key, passphrase, allow_unencrypted=args.allow_unencrypted_key)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m attest",
        description="Sign a receipt for every answered row of an agent transcript and write the overhead report.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--transcripts", type=Path, required=True, help="directory of <condition>.jsonl files from agent.run")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="training snapshot manifest")
    src.add_argument("--bench-manifest", type=Path, help="bench snapshot manifest")
    ap.add_argument("--vdem-manifest", type=Path)
    ap.add_argument("--snapshot-seed", type=int, default=DEFAULT_SEED, help="training build seed (default %(default)s)")
    ap.add_argument("--bench-mask", type=Path)
    ap.add_argument("--key", type=Path, required=True, help="Ed25519 PKCS#8 PEM, mode 600")
    pw = ap.add_mutually_exclusive_group()
    pw.add_argument("--passphrase-env", metavar="NAME", help="read the key passphrase from environment variable NAME")
    pw.add_argument("--passphrase-fd", metavar="FD", type=int, help="read the key passphrase from file descriptor FD")
    ap.add_argument("--allow-unencrypted-key", action="store_true", help="accept an unencrypted PKCS#8 key (still mode 600)")
    ap.add_argument("--weights-sha256", required=True, help="sha256 of the weights; the transcript meta line has none")
    ap.add_argument("--out", type=Path, required=True, help="receipts and the report; not a repo path")
    ap.add_argument("--latex", action="store_true", help="also write T4 as out/t4.tex")
    args = ap.parse_args(argv)
    try:
        env = _env(args)
        key = _signer(args)
        report, status = attest(args.transcripts, env, key, args.weights_sha256, args.out)
        if args.latex:
            (args.out / "t4.tex").write_text(_latex(report), encoding="utf-8")
    except (AttestError, keys.SigningKeyError, OSError) as exc:
        ap.exit(2, f"error: {exc}\n")
    print(
        f"answers {report['n_answers']}, receipted {report['n_receipted']}, "
        f"unresolved {report['unresolved']}, multi_root {report['multi_root']}, "
        f"core_mismatch {report['core_mismatch']}, core_rejected {report['core_rejected']}"
    )
    print(args.out / "report.json")
    return status
