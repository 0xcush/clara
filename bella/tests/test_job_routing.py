"""run.sh's lora stage hands every job config to lora_smoke.main, which picks the job module from the config's tables.
Each committed bella/jobs/*.toml must reach the module its own header names, and only that one: the Qwen3.5 sweep
(2026-11-20) fell through to eval_job because no route led to sweep_job."""

import re
import sys
from pathlib import Path

import pytest

import bella_testlib as lib

BELLA = lib.BELLA
sys.path.insert(0, str(BELLA))
sys.path.insert(0, str(BELLA / "jobs"))
import eval_job  # noqa: E402
import fidelity_job  # noqa: E402
import grpo_job  # noqa: E402
import lora  # noqa: E402
import lora_smoke  # noqa: E402
import sweep_job  # noqa: E402
import teacher_job  # noqa: E402

MODULES = {"sweep_job": sweep_job, "teacher_job": teacher_job, "grpo_job": grpo_job, "fidelity_job": fidelity_job,
           "eval_job": eval_job, "lora": lora}
# The job a config's file name promises; a new prefix has to be added here, with its route.
PREFIX = {"sweep": "sweep_job", "teacher": "teacher_job", "grpo": "grpo_job", "fidelity": "fidelity_job",
          "eval": "eval_job", "lora": "lora", "sft": "lora"}
CONFIGS = sorted((BELLA / "jobs").glob("*.toml"))
NAMED = re.compile(r"(?<![\w.])(" + "|".join(MODULES) + r")\.py\b")


def header(path: Path) -> str:
    lines = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.startswith("#"):
            break
        lines.append(ln)
    return "\n".join(lines)


def intended(path: Path) -> str:
    """The module both the file name and the header comment name. They must agree."""
    by_prefix = PREFIX.get(path.name.split("-", 1)[0])
    assert by_prefix, f"{path.name}: no route known for this prefix; add it to PREFIX and to lora_smoke.main"
    named = set(NAMED.findall(header(path)))
    assert named == {by_prefix}, f"{path.name}: header names {sorted(named)}, file name says {by_prefix}"
    return by_prefix


@pytest.fixture
def calls(monkeypatch):
    seen: list[tuple[str, list[str]]] = []
    for name, mod in MODULES.items():
        monkeypatch.setattr(mod, "main", lambda argv, name=name: seen.append((name, list(argv))) or 0)
    return seen


def test_every_committed_job_config_is_covered():
    assert len(CONFIGS) >= 14, [p.name for p in CONFIGS]
    assert {intended(p) for p in CONFIGS} == set(MODULES)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_lora_smoke_routes_each_job_config_to_its_own_module_only(path, calls):
    want = intended(path)
    argv = ["--config", str(path), "--max-minutes", "270", "--assistant-disabled-confirmed"]
    assert lora_smoke.main(argv) == 0
    assert calls == [(want, argv)]
    calls.clear()
    assert lora_smoke.main([f"--config={path}", "--dry-run"]) == 0
    assert calls == [(want, [f"--config={path}", "--dry-run"])]


def test_the_qwen35_sweep_reaches_sweep_job_main(calls):
    path = BELLA / "jobs" / "sweep-qwen35-gov.toml"
    assert sweep_job.is_sweep_config(path) and eval_job.is_eval_config(path)
    argv = ["--config", str(path), "--max-minutes", "360", "--assistant-disabled-confirmed"]
    assert lora_smoke.main(argv) == 0
    assert calls == [("sweep_job", argv)]


def test_sweep_table_sniff_matches_subtables_and_ignores_comments(tmp_path):
    p = tmp_path / "c.toml"
    for text, want in [("[sweep]\n", True), ("[[sweep.run]]\nid = 'a'\n", True), ("[ sweep.dry_run ]\n", True),
                       ("# [sweep]\n[eval]\n", False), ("[sweeper]\n", False), ("[eval.sweep]\n", False)]:
        p.write_text(text)
        assert lora_smoke._sweep_table(p) is want, text
    assert lora_smoke._sweep_table(tmp_path / "missing.toml") is False
