"""Collect the stage outputs in $CLARA_OUT into report.md.age + report.json.age.

    python bella/report.py [--dry-run] [--copy-to DIR]

Reads the encrypted stage outputs in memory and writes the report encrypted (crypto.Vault).
--copy-to copies only report.md.age and report.json.age into DIR, e.g. the synced work folder;
checkpoints and adapters stay in $CLARA_OUT. The operator host decrypts them with pack.py unpack.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

# Before any bella import: no bytecode beside the unpacked bundle (preflight.py --after-wipe).
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import manifest  # noqa: E402
import gate  # noqa: E402
from crypto import CryptoError, Vault, exit_on_signal  # noqa: E402

LONG_JOB = False


def load(vault: Vault, rel: str):
    if not vault.path(rel).exists():
        return None
    text = vault.read_text(rel)
    if rel.endswith(".jsonl.age"):
        return [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    return json.loads(text)


def load_lines(vault: Vault, rel: str) -> list[str]:
    return vault.read_text(rel).splitlines() if vault.path(rel).exists() else []


def bundle_identity() -> dict:
    """The commit the bundle was cut from: BUNDLE.json when unpacked from `manifest.py bundle`
    (on the testbed, git HEAD is CEDIA's sync repo, not ours), else git in place."""
    es = manifest.entries(HERE)
    ident = {"bundle_sha256": manifest.bundle_digest(es), "files": [e.__dict__ for e in es]}
    b = HERE / "BUNDLE.json"
    if b.exists():
        src = json.loads(b.read_text())
        ident.update(commit=src.get("commit"), dirty=src.get("dirty"), source="BUNDLE.json",
                     bundle_sha256_at_cut=src.get("bundle_sha256"))
    else:
        ident.update(manifest.git_commit(HERE), source="git")
    return ident


def fmt_stats(s: dict | None, unit: str) -> str:
    if not s:
        return "n/a"
    return f"{s['median']:.2f} {unit} (min {s['min']:.2f}, max {s['max']:.2f}, n={s['n']})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copy-to", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="report on a dry run; no stage token needed")
    args = ap.parse_args(argv)
    if "CLARA_OUT" not in os.environ:
        ap.error("CLARA_OUT is not set: source bella/env.sh first")
    out = Path(os.environ["CLARA_OUT"])
    exit_on_signal()
    if not args.dry_run:
        gate.consume_token("report")
    try:
        vault = Vault(out)
    except CryptoError as e:
        print(f"report: {e} (refuse:report-keys)", file=sys.stderr)
        return 2

    stages = {}
    for f in sorted((out / "state").glob("*.done.age")):
        stages[f.name[: -len(".done.age")]] = vault.read_text(f).strip()
    rep = {
        "bundle": bundle_identity(),
        "env_summary": (out / "env-summary.txt").read_text() if (out / "env-summary.txt").exists() else None,
        "bench": load(vault, "bench.json.age"),
        "lora": load(vault, "lora/summary.json.age"),
        "lora_curve": [{k: r[k] for k in ("step", "loss", "tok_s")} for r in load(vault, "lora/log.jsonl.age") or []],
        "stages_done": stages,
        "commands": load_lines(vault, "commands.log.age"),
    }
    vault.write_text("report.json.age", json.dumps(rep, indent=1) + "\n")

    b, bench, lora = rep["bundle"], rep["bench"], rep["lora"]
    md = ["# bella run report", "",
          f"- bundle: commit `{b.get('commit')}` (dirty: {b.get('dirty')}, from {b['source']}), "
          f"content sha256 `{b['bundle_sha256']}`"]
    if rep["env_summary"]:
        md += ["", "## Node", "", "```", rep["env_summary"].rstrip(), "```", ""]
    if bench:
        env = bench["env"]
        md += [f"- python {env['python']}, torch {env['packages']['torch']}, CUDA {env['torch_cuda']}, "
               f"transformers {env['packages']['transformers']}",
               f"- hardware: {env.get('gpu', {}).get('name', bench['device'])}; nvidia-smi: {env['nvidia_smi']}",
               "", "## Bench", "",
               f"- matmul {bench['matmul']['dtype']} n={bench['matmul']['n']}: "
               f"{fmt_stats(bench['matmul']['tflops'], 'TFLOPS')}",
               f"- device copy {bench['bandwidth']['bytes']} B: {fmt_stats(bench['bandwidth']['gb_s'], 'GB/s')}",
               f"- train step, {bench['train']['params'] / 1e6:.1f}M params, batch {bench['train']['batch']} x "
               f"{bench['train']['seq']}: {fmt_stats(bench['train']['tok_s'], 'tok/s')}"
               + (f", peak {bench['train']['peak_memory_bytes'] / 2**30:.1f} GiB"
                  if "peak_memory_bytes" in bench["train"] else "")]
    if lora:
        md += ["", "## LoRA smoke", "",
               f"- model {lora['model']}; data {lora['data']}",
               f"- {lora['steps']} steps, {lora['trainable_params']} trainable / {lora['total_params']} params, "
               f"device {lora['device']}",
               f"- eval loss {lora['eval_before']:.4f} -> {lora['eval_after']:.4f}; final train loss "
               f"{lora['final_loss']:.4f}",
               f"- median {lora['tok_s_median']:.0f} tok/s, peak memory {lora['peak_memory_bytes'] / 2**30:.2f} GiB, "
               f"train wall time {lora['train_seconds']:.1f} s, resumed from steps {lora['resumed_from']}",
               "", "| step | loss | tok/s |", "|---:|---:|---:|"]
        md += [f"| {r['step']} | {r['loss']:.4f} | {r['tok_s']:.0f} |" for r in rep["lora_curve"]]
    md += ["", "## Stages", ""] + [f"- {k}: {v}" for k, v in stages.items()]
    md += ["", "## Commands", "", "```"] + rep["commands"] + ["```"]
    md += ["", "## Bundle files", "", "| path | bytes | sha256 |", "|---|---:|---|"]
    md += [f"| {f['path']} | {f['size']} | `{f['sha256']}` |" for f in b["files"]]
    vault.write_text("report.md.age", "\n".join(md) + "\n")
    print("report: wrote report.md.age and report.json.age")

    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for name in ("report.md.age", "report.json.age"):
            shutil.copy2(out / name, args.copy_to / name)
        print("report: copied report.md.age, report.json.age")
    return 0


if __name__ == "__main__":
    sys.exit(main())
