"""Per-launch provenance receipt: opened before the first stage, sealed in run.sh's EXIT
trap, encrypted at rest to the operator host and the job recipient like every output, with a public hash-only summary.

    python bella/launch_receipt.py open --image PATH --realpath PATH --version X.Y.Z --source resolved|recorded
    python bella/launch_receipt.py seal --exit N [--reason TAG]

Fields: bundle sha256 and commit (BUNDLE.json), the image interpreter, the job name, its public recipient and key id
(never the identity), the hub repo and prefix with the first and last checkpoint and their ciphertext sha256 (the run
record, when there is one), session start and stop UTC on the node, the exit code, and the jobs/README.md exit-table row
for that code; at seal, the launch-1 metrics read from the run record and step log (tok/s percentiles, per-chunk GPU and
host peaks, memory estimate vs measured, loss every 25 steps, resume steps, train and setup seconds) and the unpinned
or trust-on-first-use imports node_check listed ("not measured" when it listed none). The public summary is one printed line, `bella: receipt sha256 <64 hex> key <16 hex> exit <n> <state>`:
nothing in it that is not already public; the rest stays inside the encrypted receipt for the operator host. The summary's hash
is evidence against the host only once that line is copied off the node (the operator's own log): on the node alone
the receipt and its line can both be rewritten, so there it catches accidents, not tampering (paper threat model). The
device is recorded at open from nvidia-smi: gpu, gpu_capability and gpu_label (`A100`, or `A100 substitute` for any
other device the preflight accepts, so a substitute's metrics never read as A100 numbers). A receipt left open by a killed session (SIGKILL or node loss skip the EXIT trap) is sealed
`unsealed: killed` by the next open. A run whose kernel died is sealed with `stop_reason` reader-gone: by run.sh's
EXIT trap (exit 143), or by the output filter's watchdog after the deadline SIGKILL (exit 137; redact.final_seal).

Before anything is written, the receipt and its summary are scanned with gate.secret_findings and checked for the job
identity by value; a hit refuses the write with exit 11, naming the pattern, never the value. The HF token never
reaches this process (it goes to the lora stage only, through a pipe), so it is covered by the patterns alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import tomllib
from pathlib import Path

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a100_check  # noqa: E402
import crypto  # noqa: E402
import gate  # noqa: E402
import heartbeat  # noqa: E402
import jobenv  # noqa: E402
import pyrage  # noqa: E402

SCHEMA = "clara.bella.launch_receipt/1"
DIR = "receipts"
REFUSED_EXIT = 11
README = HERE / "jobs" / "README.md"
# lora.py's default vault is $CLARA_OUT/lora/<job.name>, so the run record and step log are found through the same
# job config run.sh hands to lora; without one (bench, report, smoke) there is no run record to read.
LORA_DIR = "lora"
RECORD, LOG = "record.json.age", "log.jsonl.age"
PINS_ENV, PINS_FILE = jobenv.IMPORT_PINS_ENV, jobenv.IMPORT_PINS_FILE  # the job dir, and the file node_check writes in it
INSTALL_RECORD = ".bella-install.json"
GIB = 2**30
# Where each metric comes from, so an estimate is never read as a measurement: `measured on node` (read from a
# counter during this run), `derived` (computed by the seal from measured values), `estimated` (a model of the
# run, not observed), `measured on node (install.py)` for the setup time.
PROVENANCE = {
    "tok_s_median": "measured on node", "tok_s_p10": "measured on node", "tok_s_p90": "measured on node",
    "chunks": "measured on node", "gpu_peak_allocated_bytes": "measured on node (torch.cuda, per chunk max)",
    "gpu_peak_reserved_bytes": "measured on node (torch.cuda, per chunk max)",
    "host_peak_rss_bytes": "measured on node (ru_maxrss of the lora process)",
    "memory_estimate_gib": "estimated (lora.memory_estimate from the model config; not observed)",
    "estimate_over_measured": "derived (estimate / measured reserved peak)",
    "loss_every_25": "measured on node", "eval_before": "measured on node", "eval_after": "measured on node",
    "final_loss": "measured on node", "loss_log_sha256": "derived (sha256 of the decrypted step log)",
    "resumed_from": "measured on node", "train_seconds": "measured on node",
    "setup_seconds": "measured on node (install.py per-package seconds)", "chunks_run": "derived",
}


class Refused(Exception):
    pass


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def key_id(recipient: str) -> str:
    return hashlib.sha256(recipient.encode()).hexdigest()[:16]


def exit_row(code: int, readme: Path = README) -> str | None:
    """The exit-code table row for `code` in jobs/README.md, as written there, or None."""
    if not readme.is_file():
        return None
    for line in readme.read_text().splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|", line)
        if m and int(m.group(1)) == code:
            return line.strip()
    return None


def bundle_fields(bundle: Path = HERE) -> dict:
    p = bundle / "BUNDLE.json"
    if not p.is_file():
        return {"bundle_sha256": None, "commit": None}
    d = json.loads(p.read_text())
    return {"bundle_sha256": d.get("bundle_sha256"), "commit": d.get("commit")}


class ConfigError(Exception):
    def __init__(self, msg: str, kind: str):
        super().__init__(msg)
        self.kind = kind  # the error class only: the message may quote the file


def config_status(config: Path | None, err: ConfigError | None = None) -> dict:
    """Recorded in every receipt, so a missing run record or hub is never silent about why."""
    if err is not None:
        return {"status": "unreadable", "error": err.kind}
    return {"status": "none" if config is None else "read", "error": None}


def job_run(config: Path | None, hub: str | None = None) -> dict | None:
    """The job's run record and step log paths in the vault, and the hub repo and prefix lora uploads to (lora.py
    open_store and run_job: --hub when given, else checkpoint.hub_repo; prefix runs/<job.name>/). None without a config."""
    if config is None:
        return None
    try:
        cfg = tomllib.loads(config.read_text())
        name, repo = cfg["job"]["name"], hub or cfg["checkpoint"]["hub_repo"]
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, KeyError, TypeError) as e:
        raise ConfigError(f"job config {config}: {e!r}", type(e).__name__) from None
    if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+", name, re.ASCII) or name in (".", ".."):
        raise ConfigError(f"job config {config}: job.name is not a plain name", "JobNameNotPlain")
    d = f"{LORA_DIR}/{name}"
    return {"record": f"{d}/{RECORD}", "log": f"{d}/{LOG}",
            "hub": {"repo": repo, "prefix": f"runs/{name}/", "source": "--hub" if hub else "checkpoint.hub_repo"}}


def checkpoint_fields(vault: crypto.Vault, run: dict | None) -> dict:
    """Hub location and the first and last checkpoints of the run record, when there is one."""
    if run is None or not vault.path(run["record"]).exists():
        return {"hub": run and run["hub"], "checkpoints": None}
    rec = json.loads(vault.read_text(run["record"]))
    # Order: by step, an entry with no integer step first (as step -1); equal steps by file name. So with two
    # entries at one step the later name is "last", and a stepless entry is never chosen as last over a stepped one.
    def order(kv):
        step = kv[1].get("step") if isinstance(kv[1], dict) else None
        return (step if isinstance(step, int) else -1, kv[0])

    cks = sorted(rec.get("checkpoints", {}).items(), key=order)
    pick = [cks[0], cks[-1]] if cks else []
    return {"hub": run["hub"],
            "checkpoints": [{"name": n, "step": e.get("step"), "sha256": e.get("sha256")} for n, e in pick]}


def _pct(xs: list[float], q: float) -> float | None:
    """Nearest-rank percentile of a sorted list; None when empty."""
    if not xs:
        return None
    return xs[min(len(xs) - 1, max(0, -(-len(xs) * q // 100) - 1))]


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _setup_seconds() -> float | None:
    """Total per-package install seconds from install.py's record next to the session lib, when it is there."""
    lib = os.environ.get("PYLIB")
    p = Path(lib) / INSTALL_RECORD if lib else None
    if not p or not p.is_file():
        return None
    try:
        pk = json.loads(p.read_text()).get("packages", {})
        secs = [_num(d.get("seconds")) for d in pk.values() if isinstance(d, dict)]
        return round(sum(x for x in secs if x is not None), 2) if secs else None
    except (ValueError, OSError, AttributeError):
        return None


def metrics_fields(vault: crypto.Vault, run: dict | None) -> dict:
    """Launch-1 metrics: read from lora's run record and step log, never invented. Without a
    record every field is null and metrics_source says so. Step 1 is left out of the tok/s percentiles (warm-up)."""
    keys = ("tok_s_median", "tok_s_p10", "tok_s_p90", "chunks", "gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes",
            "host_peak_rss_bytes", "memory_estimate_gib", "estimate_over_measured", "loss_every_25", "eval_before",
            "eval_after", "final_loss", "loss_log_sha256", "resumed_from", "train_seconds", "setup_seconds",
            "chunks_run")
    m = dict.fromkeys(keys)
    if run is None or not vault.path(run["record"]).exists():
        return {"metrics_source": "no run record", "provenance": PROVENANCE, **m}
    rec = json.loads(vault.read_text(run["record"]))
    rows = []
    if vault.path(run["log"]).exists():
        text = vault.read_text(run["log"])
        m["loss_log_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        rows = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    rates = sorted(_num(r.get("tok_s")) for r in rows if _num(r.get("step")) and r["step"] > 1 and _num(r.get("tok_s")) is not None)
    m["tok_s_median"], m["tok_s_p10"], m["tok_s_p90"] = _pct(rates, 50), _pct(rates, 10), _pct(rates, 90)
    m["loss_every_25"] = [[r["step"], r["loss"]] for r in rows
                          if isinstance(r.get("step"), int) and r["step"] % 25 == 0 and _num(r.get("loss")) is not None]
    chunks = [c for c in rec.get("chunks", []) if isinstance(c, dict)]
    m["chunks"] = [{"exit": c.get("exit"), "first_step": c.get("first_step"), "last_step": c.get("last_step"),
                    "mean_s_per_step": _num(c.get("mean_s_per_step")),
                    "gpu_peak_allocated_bytes": _num(c.get("max_memory_allocated")),
                    "gpu_peak_reserved_bytes": _num(c.get("max_memory_reserved")),
                    "host_max_rss_bytes": _num(c.get("host_max_rss_bytes"))} for c in chunks]
    m["chunks_run"] = len(chunks)

    def peak(field):
        vals = [x[field] for x in m["chunks"] if x[field] is not None]
        return max(vals) if vals else None

    m["gpu_peak_allocated_bytes"] = peak("gpu_peak_allocated_bytes")
    m["gpu_peak_reserved_bytes"] = peak("gpu_peak_reserved_bytes")
    m["host_peak_rss_bytes"] = peak("host_max_rss_bytes")
    est = rec.get("memory_estimate_bytes")
    total = _num(est.get("total")) if isinstance(est, dict) else _num(est)
    if total is not None:
        m["memory_estimate_gib"] = round(total / GIB, 3)
        if m["gpu_peak_reserved_bytes"]:
            m["estimate_over_measured"] = round(total / m["gpu_peak_reserved_bytes"], 4)
    for k in ("eval_before", "eval_after", "final_loss", "train_seconds"):
        m[k] = _num(rec.get(k))
    m["resumed_from"] = [s.get("resumed_from") for s in rec.get("sessions", []) if isinstance(s, dict)]
    m["setup_seconds"] = _setup_seconds()
    return {"metrics_source": "run record", "provenance": PROVENANCE, **m}


def nvidia_smi_gpu(timeout: float = 10.0) -> tuple[str, str] | None:
    """(name, compute capability "8.9") of GPU 0 from nvidia-smi, or None: no nvidia-smi, no GPU, or a driver too old
    for the compute_cap field. No torch import: the receipt opens before the job and seals in run.sh's EXIT trap."""
    import subprocess  # noqa: PLC0415

    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode or not r.stdout.strip():
        return None
    name, _, cap = r.stdout.splitlines()[0].rpartition(",")
    return (name.strip(), cap.strip()) if name.strip() and re.fullmatch(r"\d+\.\d+", cap.strip()) else None


def gpu_fields(smi=nvidia_smi_gpu) -> dict:
    """gpu, gpu_capability and gpu_label (a100_check.gpu_label: `A100` or `A100 substitute`), so a substitute's
    tok/s and memory peaks in this receipt never read as A100 numbers; nulls and `not measured` without a GPU."""
    seen = smi()
    if seen is None:
        return {**a100_check.gpu_identity(None, None), "gpu_source": "not measured (no nvidia-smi answer)"}
    name, cap = seen
    return {**a100_check.gpu_identity(name, tuple(int(x) for x in cap.split("."))),
            "gpu_source": "measured on node (nvidia-smi name,compute_cap)"}


def import_pins_fields() -> dict:
    """Unpinned or trust-on-first-use distributions node_check listed, each with its label.
    Absent file: "not measured", never an empty list (an empty list would read as "all pinned")."""
    p = jobenv.import_pins_path(os.environ)
    if not p or not p.is_file():
        return {"import_pins": "not measured"}
    try:
        dists = json.loads(Path(p).read_text()).get("distributions", [])
    except (ValueError, OSError, AttributeError):
        return {"import_pins": "not measured (unreadable)"}
    keep = [{k: d.get(k) for k in ("name", "version", "class", "label")} for d in dists
            if isinstance(d, dict) and (d.get("class") == "unpinned" or d.get("label") == "heuristic / TOFU")]
    return {"import_pins": keep}


def check_clean(text: str, identity: str) -> None:
    found = [what for _, what in gate.secret_findings(text)]
    if identity and identity in text:
        found.append("the job identity")
    if found:
        raise Refused(f"launch receipt not written: it would hold {', '.join(sorted(set(found)))}")


def receipt_sha256(receipt: dict) -> str:
    return hashlib.sha256(canonical(receipt)).hexdigest()


def summary(receipt: dict) -> str:
    state = re.sub(r"[^a-z]+", "-", receipt["state"]).strip("-")
    code = "none" if receipt.get("exit") is None else receipt["exit"]
    return f"bella: receipt sha256 {receipt_sha256(receipt)} key {receipt['recipient_key_id']} exit {code} {state}\n"


def _write(vault: crypto.Vault, name: str, receipt: dict, identity: str) -> tuple[Path, str]:
    text = canonical(receipt).decode()
    summ = summary(receipt)
    check_clean(text, identity)
    check_clean(summ, identity)
    return vault.write_text(f"{DIR}/{name}.json.age", text), summ


def _open_receipts(vault: crypto.Vault) -> list[tuple[str, dict]]:
    """Receipts still open, oldest first by started_ns. One that cannot be decrypted or parsed is skipped with a note
    naming the file (never its contents): a stale or foreign file must not stop a launch."""
    d = vault.out / DIR
    out = []
    for p in sorted(d.glob("*.json.age")) if d.is_dir() else []:
        try:
            r = json.loads(vault.read_text(f"{DIR}/{p.name}"))
        except (crypto.CryptoError, pyrage.DecryptError, ValueError, OSError, UnicodeDecodeError) as e:
            print(f"launch_receipt: skipped {p.name}: unreadable ({type(e).__name__})", file=sys.stderr)
            continue
        if isinstance(r, dict) and r.get("state") == "open":
            out.append((p.name[: -len(".json.age")], r))
    return sorted(out, key=lambda nr: nr[1].get("started_ns", 0))


def open_receipt(vault: crypto.Vault, image: dict, bundle: Path = HERE, run: dict | None = None,
                 job_config: dict | None = None, gpu: dict | None = None) -> Path:
    identity = str(vault.identity)
    for name, r in _open_receipts(vault):
        r.update({"state": "unsealed: killed", "stopped_utc": None, "exit": None})
        _write(vault, name, r, identity)
    recipient = str(vault.identity.to_public())
    start, started_ns = utc(), time.time_ns()
    receipt = {"schema": SCHEMA, "started_ns": started_ns, **bundle_fields(bundle), "image": image, "job": vault.job, "recipient": recipient,
               "recipient_key_id": key_id(recipient), "started_utc": start, "stopped_utc": None, "exit": None,
               "exit_row": None, "state": "open", "job_config": job_config or config_status(None),
               **(gpu if gpu is not None else gpu_fields()), **checkpoint_fields(vault, run)}
    # Unique even for two opens in one second (a kill and an immediate relaunch): never overwrite a receipt.
    name = f"{start.replace(':', '')}-{started_ns % 10**9:09d}"
    while (vault.out / DIR / f"{name}.json.age").exists():
        name += "x"
    return _write(vault, name, receipt, identity)[0]


def seal_receipt(vault: crypto.Vault, code: int, readme: Path = README,
                 run: dict | None = None, job_config: dict | None = None,
                 reason: str | None = None) -> tuple[Path, str] | None:
    opened = _open_receipts(vault)
    if not opened:
        return None
    name, r = opened[-1]  # the newest by started_ns, whatever the file names sort as
    if reason is not None:
        r["stop_reason"] = reason
    r.update({"state": "sealed", "stopped_utc": utc(), "exit": code, "exit_row": exit_row(code, readme),
              "job_config": job_config or config_status(None),
              **checkpoint_fields(vault, run), "metrics": metrics_fields(vault, run), **import_pins_fields()})
    return _write(vault, name, r, str(vault.identity))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("open")
    for f in ("--image", "--realpath", "--version", "--source"):
        o.add_argument(f, required=True)
    s = sub.add_parser("seal")
    s.add_argument("--exit", type=int, required=True)
    s.add_argument("--reason", choices=sorted(heartbeat.EXIT_REASONS), default=None,
                   help="the stop's tag (heartbeat.EXIT_REASONS), when run.sh or the watchdog knows it")
    for p in (o, s):
        p.add_argument("--config", type=Path, default=None, help="the job config run.sh passes to lora")
        p.add_argument("--hub", default=None, help="the --hub spec run.sh passes to lora")
        p.add_argument("--out", type=Path, default=Path(os.environ.get("CLARA_OUT", ".")))
    args = ap.parse_args(argv)
    try:
        vault = crypto.Vault(args.out)
        # The job config is lora's to judge (run.sh check-job, exit 7; lora CONFIG_EXIT): an unreadable one only means
        # there is no run to read here, never a receipt that is not opened or sealed.
        try:
            run, status = job_run(args.config, args.hub), config_status(args.config)
        except ConfigError as e:
            print(f"launch_receipt: {e}; no run record or hub recorded", file=sys.stderr)
            run, status = None, config_status(args.config, e)
        if args.cmd == "open":
            open_receipt(vault, {"path": args.image, "realpath": args.realpath, "version": args.version,
                                 "source": args.source}, run=run, job_config=status)
        else:
            got = seal_receipt(vault, args.exit, run=run, job_config=status, reason=args.reason)
            if got:
                print(got[1], end="")
    except Refused as e:
        if args.cmd == "open":
            print(f"launch_receipt: {e} (refuse:receipt)", file=sys.stderr)
        else:
            print(f"launch_receipt: {e} (refuse:receipt-seal)", file=sys.stderr)
        return REFUSED_EXIT
    except crypto.CryptoError as e:
        print(f"launch_receipt: {e} (refuse:receipt-keys)", file=sys.stderr)
        return 8
    return 0


if __name__ == "__main__":
    sys.exit(main())
