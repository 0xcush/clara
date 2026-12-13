"""Run one condition (a backend, a format, tools or closed-book) over an item file and write every transcript.

    uv run --project evals --python 3.11 python -m agent.run --items training/out/test-template.jsonl \
        --manifest training/sources/manifest.json --vdem-manifest training/sources/vdem_manifest.json \
        --backend hf --model google/gemma-4-E4B-it --revision <sha> --adapter <dir> --format gemma4-it \
        --condition e4b-lora-tools --out evals/agent/out

Few-shot: `--shots-file training/out/train.jsonl --k 3` puts k worked training items before each item (agent.shots).

Subscription CLIs (evaluation only, never training data): `--backend sub --cli claude|cursor|orchllm --model M`.
`orchllm` is `orch llm` (OpenRouter, key stays in that CLI); `--max-new-tokens` is its `--max-tokens`. `--parallel N`
runs that many items at once; other backends stay one item at a time. json-tools/1 system turns get the tool
protocol note (`backends.PROTOCOL_NOTE`, its sha256 in the meta line); `--no-protocol-note` leaves it out.

Bench items: `--items evals/bench/out/items.jsonl --bench-manifest evals/sources/manifest.json --bench-mask
evals/bench/out/mask.json`. `--script oracle|abstain|<file.jsonl>` picks the scripted backend's turns.

The output `<out>/<condition>.jsonl` opens with a `meta` line (backend, model id and revision, adapter sha256,
decoding, seed, item file sha256, snapshot roots, code commit, format, max turns, the verticals declared, and with
shots their k, ids and digest) followed by one `transcript` line per item with its turns, final messages,
completion, outcome, components, total and accuracy, and with shots the ids it saw.

`--verticals appraisal,fiscal` declares those tools and the matching system prompt. Omitted, the families are read
off the items. An explicit list that drops a family the items contain is refused.

`appraise_projects` is declared in the form the items' gold calls use (`env.appraisal_form_for`): flows for a
gov-sft-v3 build, lists for gov-sft-v2 and for items with no appraisal call. `--appraisal-form flows|lists` overrides
it. A flows declaration is recorded as `appraisal_form` in the meta line; lists, the only form before, adds nothing.

`fiscal_scenarios` likewise (`env.fiscal_form_for`): units for a gov-sft-v4 build, core for v2 and v3 and for items
with no fiscal call. `--fiscal-form units|core` overrides it. A units declaration is recorded as `fiscal_form`; core
adds nothing.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from clara_evals.score import Matcher
from clara_train import gemma4 as g4
from clara_train import qwen35 as q35
from clara_train.build import DEFAULT_SEED
from clara_train.tools import APPRAISAL_FORMS, FISCAL_FORMS

from . import items as it_mod
from . import shots as shot_mod
from .backends import HF, OpenAI, PrivacyError, Scripted, Subscription
from .env import Env, appraisal_form_for, fiscal_form_for, verticals_for
from .formats import FORMATS, Gemma4, JsonTools, Qwen35
from .loop import DEFAULT_MAX_TURNS, run_item
from .scoring import score
from .systems import script

HERE = Path(__file__).resolve().parent
RUN_VERSION = "clara.evals.agent/1"


def code_commit(path: Path = HERE) -> str:
    try:
        head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--", "."], capture_output=True,
                               text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


def run_condition(condition: str, items: list[dict], env: Env, backend, fmt, *, seed: int, items_path=None,
                  max_turns: int = DEFAULT_MAX_TURNS, closed_book: bool = False, shots: list[dict] | None = None,
                  k: int | None = None, parallel: int = 1) -> tuple[dict, list[dict]]:
    """(meta, transcript rows). Every item is admitted before the first request, so a refusal sends nothing.

    `shots`: training items to show as prior exchanges, at most `k` per item (default: one per `FAMILY_ORDER` family
    the pool contains, so a pool without appraisal and fiscal stays at 9), chosen per item by agent.shots.plan with
    `seed`. No shots or k=0 is the zero-shot run, unchanged. `parallel` > 1 runs items together; row order stays the
    item order."""
    if parallel < 1:
        raise ValueError(f"parallel must be >= 1, not {parallel}")
    env.check(items)
    if k is not None and k < 0:
        raise shot_mod.ShotError(f"k must be >= 0, not {k}")
    if not shots or k == 0:
        shots = None
    else:
        k = shot_mod.default_k(shots) if k is None else k
        env.check(shots)
        shot_mod.check(shots, items)
    for item in items:
        backend.admit(item)
    executor = env.executor(closed_book)
    matcher = Matcher(env.snap.view) if env.source == "bench" else None
    meta = {"kind": "meta", "version": RUN_VERSION, "condition": condition, **backend.record(), **fmt.record(),
            "closed_book": closed_book, "max_turns": max_turns, "seed": seed,
            "items_file": None if items_path is None else str(items_path),
            "items_file_sha256": None if items_path is None else it_mod.file_sha256(items_path),
            "items_sha256": it_mod.items_sha256(items), "n_items": len(items), "source": env.source,
            "verticals": list(env.verticals), **env.declaration(), "snapshot": env.roots(),
            "code_commit": code_commit()}
    if shots:
        meta["shots"] = shot_mod.record(shots, items, k, seed)

    def row_for(item: dict) -> dict:
        mine = shot_mod.plan(shots, item["lang"], k, seed) if shots else []
        # The shared executor caches solves in an unlocked dict. One executor per item when they run together.
        ex = executor if parallel <= 1 else env.executor(closed_book)
        t = run_item(item, backend, fmt, ex, env.schemas, max_turns=max_turns, closed_book=closed_book,
                     context=shot_mod.context(mine))
        s = score(item, t["completion"], ex, matcher)
        row = {"kind": "transcript", "condition": condition, "id": item["id"], "source": item["source"],
               "split": item.get("split"), "family": item.get("family"), "style": item.get("style"),
               "lang": item.get("lang"), "expect": item.get("expect"),
               "tool_dependent": it_mod.tool_dependent(item), "private": item.get("private", False),
               **t, "components": s["components"], "total": s["total"], "accuracy": s["accuracy"],
               "detail": s["detail"]}
        if shots:
            row["shots"] = [x["id"] for x in mine]
        return row

    if parallel <= 1:
        rows = [row_for(item) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            rows = list(pool.map(row_for, items))
    # record() is taken again so a counter such as failures includes the run. The meta line stays first.
    meta.update(backend.record())
    return meta, rows


def write(path: Path, meta: dict, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in [meta] + rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")


def make_format(name: str, env: Env, templates_dir: Path | None, template_key: str | None, enums: str):
    if name == "json-tools/1":
        return JsonTools(env.schemas)
    if name == q35.FORMAT:
        # `--templates-dir` is a qwen35 tree, `<dir>/<key>/`, the same layout as training/out/qwen35/.
        directory = Path(templates_dir or q35.DEFAULT_DIR)
        t = q35.Template.load(directory, template_key or q35.model_keys()[0])
        return Qwen35(env.schemas, t, enums)
    t = g4.Template.load(Path(templates_dir or g4.DEFAULT_DIR), template_key or g4.model_keys()[0])
    return Gemma4(env.schemas, t, enums)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--private", action="store_true", help="treat every item as private")
    ap.add_argument("--manifest", type=Path, help="training snapshot manifest (training items)")
    ap.add_argument("--vdem-manifest", type=Path)
    ap.add_argument("--snapshot-seed", type=int, default=DEFAULT_SEED, help="the training build's seed")
    ap.add_argument("--bench-manifest", type=Path, help="bench snapshot manifest (bench items)")
    ap.add_argument("--bench-mask", type=Path)
    ap.add_argument("--backend", choices=("scripted", "hf", "openai", "sub"), required=True)
    ap.add_argument("--cli", choices=("claude", "cursor", "orchllm"),
                    help="sub: claude, cursor-agent, or orch llm")
    ap.add_argument("--config-dir", help="sub: CLAUDE_CONFIG_DIR for --cli claude")
    ap.add_argument("--parallel", type=int, default=1, help="sub: items to run at once (default 1)")
    ap.add_argument("--no-protocol-note", action="store_true",
                    help="sub: do not append the tool protocol note to json-tools/1 system turns")
    ap.add_argument("--script", default="oracle", help="scripted: oracle, abstain or a JSONL of {id, turns}")
    ap.add_argument("--model")
    ap.add_argument("--revision")
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--base-url")
    ap.add_argument("--key-env", default="OPENAI_API_KEY")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--format", choices=FORMATS, default="json-tools/1")
    ap.add_argument("--templates-dir", type=Path)
    ap.add_argument("--template-key")
    ap.add_argument("--enums", choices=g4.ENUMS, default="scope")
    ap.add_argument("--closed-book", action="store_true")
    ap.add_argument("--shots-file", type=Path, help="training item file the in-context shots come from (train split)")
    ap.add_argument("--k", type=int, default=0, help="in-context shots per item, one per family (0: zero-shot)")
    ap.add_argument("--verticals", default=None,
                    help="appraisal,fiscal; default is whichever of those families the items contain")
    ap.add_argument("--appraisal-form", choices=APPRAISAL_FORMS, default=None,
                    help="how appraise_projects is declared; default is the form the items' gold calls use")
    ap.add_argument("--fiscal-form", choices=FISCAL_FORMS, default=None,
                    help="how fiscal_scenarios is declared; default is the form the items' gold calls use")
    ap.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    a = ap.parse_args(argv)
    if a.parallel < 1 or (a.backend != "sub" and a.parallel != 1):
        ap.error("--parallel applies to --backend sub and must be >= 1")
    if a.backend == "sub" and (not a.cli or not a.model):
        ap.error("--backend sub requires --cli and --model")
    if a.backend == "sub" and a.config_dir and a.cli != "claude":
        ap.error("--config-dir is only for --cli claude")
    if a.no_protocol_note and a.backend != "sub":
        ap.error("--no-protocol-note applies to --backend sub")

    if a.bench_manifest is not None:
        if a.verticals is not None:
            ap.error("--verticals needs --manifest")
        if a.appraisal_form is not None:
            ap.error("--appraisal-form needs --manifest")
        if a.fiscal_form is not None:
            ap.error("--fiscal-form needs --manifest")
        env = Env.bench(a.bench_manifest, a.bench_mask)
        _, items = it_mod.load(a.items, env.system, a.private)
    elif a.manifest is not None:
        _, items = it_mod.load(a.items, None, a.private)
        try:
            verticals = verticals_for(items, a.verticals)
            form = appraisal_form_for(items, a.appraisal_form)
            fiscal_form = fiscal_form_for(items, a.fiscal_form)
        except ValueError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        env = Env.training(a.manifest, a.snapshot_seed, a.vdem_manifest, verticals=verticals, appraisal_form=form,
                           fiscal_form=fiscal_form)
    else:
        ap.error("--manifest (training items) or --bench-manifest (bench items) is required")
    if a.k < 0 or (a.k > 0) != (a.shots_file is not None):
        ap.error("--k > 0 and --shots-file go together")
    try:
        shots = shot_mod.select(shot_mod.load_pool(a.shots_file), items, a.k, a.seed) if a.k else None
    except shot_mod.ShotError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    fmt = make_format(a.format, env, a.templates_dir, a.template_key, a.enums)
    if a.backend == "scripted":
        backend = Scripted(script(a.script, items, fmt, env), label=f"scripted:{Path(a.script).name}")
    elif a.backend == "hf":
        # Only qwen35-it: its template stop is not the eos id in generation_config.
        if isinstance(fmt, Qwen35):
            backend = HF(a.model, a.revision, a.adapter, a.max_new_tokens, stop_tokens=Qwen35.STOPS)
        else:
            backend = HF(a.model, a.revision, a.adapter, a.max_new_tokens)
    elif a.backend == "openai":
        backend = OpenAI(a.model, a.base_url, a.key_env, a.max_new_tokens, a.seed)
    else:
        backend = Subscription(a.cli, a.model, config_dir=a.config_dir, protocol_note=not a.no_protocol_note,
                               max_tokens=a.max_new_tokens)
    try:
        meta, rows = run_condition(a.condition, items, env, backend, fmt, seed=a.seed, items_path=a.items,
                                   max_turns=a.max_turns, closed_book=a.closed_book, shots=shots, k=a.k,
                                   parallel=a.parallel if a.backend == "sub" else 1)
    except (PrivacyError, shot_mod.ShotError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    out = a.out / f"{a.condition}.jsonl"
    write(out, meta, rows)
    print(f"{out}: {len(rows)} items, mean total {sum(r['total'] for r in rows) / len(rows):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
