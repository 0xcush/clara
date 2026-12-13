"""The LoRA sweep (sweep_job.py): config validation, the seeded family resampling, and dry runs of two runs on CPU,
uninterrupted and killed after the first run then resumed, scored on the dev items training/'s build writes from
its committed fixture snapshot.

Not contract tests: the dry runs need training/tests/fixtures, which only a checkout holds."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import bella_testlib as lib
import lora
import pack
import sweep_job

BELLA = lib.BELLA
CONFIG = BELLA / "jobs" / "sweep-qwen35-gov.toml"
# Throwaway keys under a job name with no committed recipient (crypto.Vault holds a job's identity to its own).
JOB = "sweep-drill"
TWO = ('[[sweep.run]]\nid = "baseline"\n\n'
       '[[sweep.run]]\nid = "memo-x2"\nlr = 2e-4\nfamily_weights = { memo = 2.0 }\n\n')


def checkout_only() -> None:
    if lib.shipped(BELLA) or not (BELLA.parent / "training" / "tests" / "fixtures").is_dir():
        pytest.skip("needs a checkout: the dry run scores the dev items training/'s fixture build writes")


def raw() -> dict:
    return tomllib.loads(CONFIG.read_text())


def pinned() -> dict:
    """The shipped config, every pin set: the base the refusal cases edit."""
    return raw()


def two_run_config(dst: Path) -> Path:
    """The shipped config with its run list cut to two runs: the baseline, and lr x2 with memo weighted x2."""
    text = CONFIG.read_text()
    head = text[:text.index("\n[[sweep.run]]\n") + 1]
    tail = text[text.index("\n[items]\n"):]
    dst.write_text(head + TWO + tail)
    return dst


# --- config ----------------------------------------------------------------------------------------------------------

def test_shipped_config_loads_for_a_real_run_and_a_dry_run():
    assert sweep_job.validate(raw()) == [] and sweep_job.placeholder_fields(raw()) == []
    for dry in (False, True):
        cfg = sweep_job.load_config(CONFIG, dry=dry)
        assert [r["id"] for r in cfg["sweep"]["run"]] == ["baseline", "lr-half", "lr-double", "rank-8", "rank-32",
                                                           "memo-x2", "appraisal-x2", "fiscal-x2"]


def test_a_placeholder_is_refused_by_name_and_a_dry_run_tolerates_it():
    r = raw()
    r["items"]["sha256"], r["snapshot"]["seed"] = lora.PIN, lora.PIN
    problems = sweep_job.validate(r)
    assert any("items.sha256 is a placeholder" in p for p in problems)
    assert any("snapshot.seed is a placeholder" in p for p in problems)
    assert sweep_job.validate(r, dry=True) == []


def test_shipped_config_pins_the_proxy_and_the_9b_jobs_data():
    r = raw()
    assert (r["model"]["id"], r["model"]["revision"]) == ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
    assert r["job"]["allowed_models"] == ["Qwen/Qwen3.5-4B"] and r["job"]["bound_recipient"] is True
    assert r["model"]["licence_name"] == "Apache-2.0" and r["model"]["gated"] is False
    d = r["data"]
    assert (d["id"], d["revision"], d["format"]) == ("futuros/clara", "3ad7a55802c746aea49843637e6916a984e9504d",
                                                     "qwen35-it-spans")
    assert (d["file"], d["sha256"]) == ("data/gov-sft-v2/train.qwen35-it.jsonl",
                                        "ee686b171bc7a4beb0fbed6d6bfe8bb04145f51a6d5a5b601ef91187973c9749")
    assert d["dev_sha256"] == "de541a1609fe92c7cf94459fd477d5a593899f1da67aff5022b076dff72b35f2"
    it = r["items"]
    assert (it["id"], it["revision"], it["file"], it["sha256"]) == (
        "futuros/clara", "57f84fd55e5e95587bf12ab0f76c639a793f432d", "data/gov-sft-v2/dev.jsonl",
        "b1d70c26f8aeeadec74a00aa677c74057791c900d62acac81156b4ff58f18827")
    assert it["per_family"] == 4 and r["snapshot"]["seed"] == 20261107
    assert r["train"]["max_seq_len"] == 5248 and r["train"]["micro_batch"] == 1
    assert r["eval"]["template_key"] == "qwen3.5-9b" and r["eval"]["format"] == "qwen35-it"
    # The base recipe is the 9B SFT job's wherever both name the knob.
    nine = tomllib.loads((BELLA / "jobs" / "sft-qwen3-5-9b-gov.toml").read_text())
    assert r["lora"] == nine["lora"] and r["train"] == nine["train"]


def test_sweep_recipient_is_committed_and_bound():
    """The sweep identity is recorded. The shipped config accepts that recipient and refuses another key by key id."""
    from keys import blob
    from pyrage import x25519

    text = (BELLA / "keys" / "jobs" / "sweep-qwen35-gov.recipient").read_text()
    assert text.endswith("\n") and text.count("\n") == 1
    rec = text.strip()
    assert blob.key_id(rec) == "0542d1b1d5dc6cc0"

    class _Match:
        def to_public(self):
            return rec

    assert lora.bound_recipient_problem(raw(), identity=_Match()) is None
    other = x25519.Identity.generate()
    why = lora.bound_recipient_problem(raw(), identity=other)
    assert why and "0542d1b1d5dc6cc0" in why and blob.key_id(str(other.to_public())) in why
    assert str(other) not in why


def test_every_run_trains_on_the_sweeps_one_token_budget():
    cfg = pinned()
    rcs = [sweep_job.run_config(cfg, row) for row in cfg["sweep"]["run"]]
    assert {rc["sweep_run"]["tokens"] for rc in rcs} == {cfg["sweep"]["tokens"]}
    assert {rc["sweep_run"]["seed"] for rc in rcs} == {cfg["sweep"]["seed"]}
    assert len({rc["job"]["name"] for rc in rcs}) == len(rcs)
    # A run is its own lora config, and its row is in lora's fingerprint.
    for rc in rcs:
        assert lora.validate({k: v for k, v in rc.items() if k in lora.SCHEMA}) == []
    assert len({lora.fingerprint(rc, False) for rc in rcs}) == len(rcs)
    by = {rc["sweep_run"]["id"]: rc for rc in rcs}
    assert (by["lr-half"]["train"]["lr"], by["lr-double"]["train"]["lr"]) == (5e-5, 2e-4)
    assert (by["rank-8"]["lora"]["r"], by["rank-8"]["lora"]["alpha"]) == (8, 16)
    assert (by["rank-32"]["lora"]["r"], by["rank-32"]["lora"]["alpha"]) == (32, 64)
    assert by["memo-x2"]["sweep_run"]["family_weights"] == {"memo": 2.0}
    assert by["baseline"]["train"] == cfg["train"] and by["baseline"]["lora"] == cfg["lora"]


def mutate(fn) -> list[str]:
    r = pinned()
    fn(r)
    return sweep_job.validate(r)


def _set_run(i, **kw):
    def f(r):
        r["sweep"]["run"][i].update(kw)
    return f


@pytest.mark.parametrize("fn, why", [
    (_set_run(1, id="baseline"), "duplicate id"),
    (_set_run(0, tokens=10), "tokens is not a run knob; every run trains on [sweep] tokens"),
    (_set_run(0, steps=10), "steps is not a run knob"),
    (_set_run(0, family_weights={"memos": 2.0}), "names 'memos', not a family training/ builds"),
    (_set_run(0, family_weights={"memo": -1.0}), "family_weights.memo must be a finite number >= 0"),
    (_set_run(0, family_weights={f: 0 for f in sweep_job.FAMILIES}), "family_weights drop every family"),
    (_set_run(0, lr=0.0), "lr must be a positive float"),
    (_set_run(0, r=8.0), "r must be a positive int"),
    (_set_run(0, warmup=0.1), "unknown key warmup"),
    (_set_run(0, id="Base line"), "id must be a short lower-case name"),
    (lambda r: r["sweep"].update(run=[]), "sweep.run: no runs"),
    (lambda r: r["sweep"].update(tokens=0), "sweep.tokens must be positive"),
    (lambda r: r["model"].update(revision="main"), "model.revision must be a 40-hex commit hash"),
    (lambda r: r["data"].update(sha256="PIN-BY-MAINTAINER"), "data.sha256 is PIN-BY-MAINTAINER"),
    (lambda r: r["data"].update(dev_sha256="e" * 63), "data.dev_sha256 must be the file's 64-hex sha256"),
    (lambda r: r["items"].update(sha256="e" * 63), "items.sha256 must be the file's 64-hex sha256"),
    (lambda r: r["items"].update(revision="main"), "items.revision must be a 40-hex commit hash"),
    (lambda r: r["items"].update(file=r["data"]["dev_file"]), "items.file must be the json-tools/1 dev split"),
    (lambda r: r["eval"].update(format="gemma4-it"), "must be the template data.format qwen35-it-spans"),
    (lambda r: r["job"].update(allowed_models=["Qwen/Qwen3.5-9B"]), "is not in job.allowed_models"),
    (lambda r: r.update(extra={}), "unknown section [extra]"),
    (lambda r: r["sweep"]["dry_run"].update(tokens=0), "sweep.dry_run.tokens must be a positive int"),
    (lambda r: r["train"].update(micro_batch=2), "train.micro_batch must be 1"),
])
def test_config_refuses(fn, why):
    problems = mutate(fn)
    assert any(why in p for p in problems), problems


def test_a_family_weight_may_drop_some_families_and_name_every_known_one():
    assert mutate(_set_run(0, family_weights={"memo": 0, "health": 0.0, "fiscal": 3})) == []
    assert mutate(_set_run(0, family_weights={f: 1.0 for f in sweep_job.FAMILIES})) == []


def test_the_known_families_are_the_ones_training_builds():
    checkout_only()
    import eval_job

    eval_job.import_harness(*eval_job.harness_root(True))  # the checkout's training/ and the trees it imports
    from clara_train import build

    fams = {m[0] for m in build.MIX} | {m[0] for v in build.VERTICAL_MIX.values() for m in v}
    try:
        from clara_train import compose_items
    except ImportError:
        compose_items = None
    if compose_items is not None:
        fams |= {m[0] for rows in compose_items.MIX.values() for m in rows}
    assert set(sweep_job.FAMILIES) == fams


def test_is_sweep_config():
    assert sweep_job.is_sweep_config(CONFIG)
    assert not sweep_job.is_sweep_config(BELLA / "jobs" / "sft-gemma-4-e4b-gov.toml")


# --- resampling ------------------------------------------------------------------------------------------------------

FAM6 = ["lookup"] * 200 + ["memo"] * 100 + ["fiscal"] * 100


def lengths6(n: int = 400) -> list[int | None]:
    return [40 + (i * 7) % 23 for i in range(n)]


def test_resample_same_seed_same_rows_and_another_seed_others():
    a = sweep_job.resample(FAM6, lengths6(), {"memo": 2.0}, 20_000, 7, 16)
    assert a == sweep_job.resample(FAM6, lengths6(), {"memo": 2.0}, 20_000, 7, 16)
    assert a != sweep_job.resample(FAM6, lengths6(), {"memo": 2.0}, 20_000, 8, 16)
    assert a != sweep_job.resample(FAM6, lengths6(), {}, 20_000, 7, 16)


def test_resample_fills_the_budget_in_whole_steps():
    ln = lengths6()
    for tokens in (1, 999, 20_000, 123_457):
        idx = sweep_job.resample(FAM6, ln, {}, tokens, 3, 16)
        total = sum(ln[i] for i in idx)
        assert len(idx) % 16 == 0 and total >= tokens
        assert total - tokens < 16 * max(ln)


def test_resample_weight_zero_drops_a_family_and_never_draws_a_dropped_row():
    ln = lengths6()
    ln[0] = ln[1] = None  # rows lora.py drops at this max_seq_len
    idx = sweep_job.resample(FAM6, ln, {"memo": 0}, 50_000, 1, 16)
    assert not {FAM6[i] for i in idx} & {"memo"} and not {0, 1} & set(idx)
    with pytest.raises(sweep_job.ConfigError):
        sweep_job.resample(FAM6, ln, {"lookup": 0, "memo": 0, "fiscal": 0}, 100, 1, 16)


def test_resample_weight_two_doubles_a_familys_odds():
    """Equal-length rows, so the draw count is the share: memo is a quarter of the file; at weight 2 its expected
    share is 2 x 100 / (2 x 100 + 300) = 0.4, against 0.25 at weight 1, twice its odds against the rest."""
    ln = [50] * len(FAM6)
    n = 40_000
    base = Counter(FAM6[i] for i in sweep_job.resample(FAM6, ln, {}, 50 * n, 11, 16))
    dbl = Counter(FAM6[i] for i in sweep_job.resample(FAM6, ln, {"memo": 2}, 50 * n, 11, 16))
    share = {k: v / sum(c.values()) for c in (base,) for k, v in c.items()}
    share2 = {k: v / sum(dbl.values()) for k, v in dbl.items()}
    assert abs(share["memo"] - 0.25) < 0.015 and abs(share2["memo"] - 0.4) < 0.015
    odds = (share2["memo"] / (1 - share2["memo"])) / (share["memo"] / (1 - share["memo"]))
    assert 1.85 < odds < 2.15
    # The other families keep their ratio to each other.
    assert abs(share2["lookup"] / share2["fiscal"] - 2.0) < 0.15


def plan(row: dict, n: int = 240, tokens: int | None = None) -> tuple[list[int], dict]:
    cfg = pinned()
    if tokens is not None:
        cfg["sweep"]["dry_run"]["tokens"] = tokens
    rc = sweep_job.run_config(cfg, row, dry=True)
    return sweep_job.plan_rows(sweep_job.dry_train_rows(n, 1234), rc, lora.ByteTokenizer(), True)


def test_runs_with_the_same_weights_draw_the_same_rows_at_the_same_budget():
    idx_a, a = plan({"id": "baseline"})
    idx_b, b = plan({"id": "lr-half", "lr": 5e-5, "r": 8, "alpha": 16})
    idx_m, m = plan({"id": "memo-x2", "family_weights": {"memo": 2.0}})
    assert idx_a == idx_b and a["rows_sha256"] == b["rows_sha256"] and idx_m != idx_a
    budget = pinned()["sweep"]["dry_run"]["tokens"]
    for p in (a, m):
        assert p["budget_tokens"] == budget and p["input_tokens"] >= budget and p["rows"] % 16 == 0
        assert p["steps"] == p["rows"] // 16 and 0 < p["trained_tokens"] < p["input_tokens"]
    # Two epochs: half the budget drawn, passed twice.
    _, e1 = plan({"id": "one"}, tokens=8000)
    _, e2 = plan({"id": "two", "epochs": 2}, tokens=8000)
    assert e2["epochs"] == 2 and e2["input_tokens"] >= 8000 and e2["rows"] < e1["rows"]
    assert e2["steps"] == 2 * e2["rows"] // 16


def test_run_rows_hands_lora_the_draw_for_one_call_only(tmp_path):
    """Inside run_rows, lora.load_span_records reads and checks the file as ever and returns the run's draw with the
    dev rows whole; outside, even after a raise, it is lora.py's own function again."""
    orig = lora.load_span_records
    rc = sweep_job.run_config(pinned(), {"id": "memo-x2", "family_weights": {"memo": 0}}, dry=True)
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in sweep_job.dry_train_rows(96, 1)))
    got: dict = {}
    with pytest.raises(RuntimeError):
        with sweep_job.run_rows(rc, lora.ByteTokenizer(), True, got):
            assert lora.load_span_records is not orig
            train, dev = lora.load_span_records(rc, True, data, None)
            raise RuntimeError("inside")
    assert lora.load_span_records is orig
    assert len(train) == got["rows"] and got["rows"] % 16 == 0 and "memo" not in {r["family"] for r in train}
    assert len(dev) == got["dev_rows"] == 96  # [data] eval_items is above the file's length: every dev row
    idx, again = sweep_job.plan_rows(orig(rc, True, data, None)[0], rc, lora.ByteTokenizer(), True)
    assert again == {k: v for k, v in got.items() if k != "dev_rows"}


# --- per-family dev loss and the ranking ----------------------------------------------------------------------------

class FakeModel:
    def __init__(self, b: float = 0.0):
        import torch

        self.modes = []
        self.params = [("base.lora_A.default.weight", torch.ones(2, 3)),
                       ("base.lora_B.default.weight", torch.full((3, 2), b))]

    def named_parameters(self):
        return iter(self.params)

    def eval(self):
        self.modes.append("eval")

    def train(self):
        self.modes.append("train")


def fake_loss(model, batch, chunk):
    """A loss that depends on the row: its mean input id over 100."""
    import torch

    return batch["input_ids"].float().mean() / 100


def dev_rows() -> tuple[list, list[int], dict[int, str]]:
    """Five dev rows after three train rows, as lora.run_job indexes records: train first, then dev."""
    enc = [None, None, None]
    lens, fams = [5, 9, 4, 7, 3], ["memo", "lookup", "memo", "fiscal", "lookup"]
    for n, (k, f) in enumerate(zip(lens, fams)):
        ids = [10 * (n + 1) + j for j in range(k)]
        enc.append((ids, [-100] + ids[1:]))
    ids = list(range(3, 8))
    return enc, ids, {3 + n: f for n, f in enumerate(fams)}


def test_dev_loss_by_family_is_lora_evaluates_loss_binned_by_family(monkeypatch):
    import torch

    monkeypatch.setattr(lora, "lm_loss", fake_loss)
    enc, ids, fam_of = dev_rows()
    m = FakeModel()
    loss, per = sweep_job.dev_loss_by_family(m, enc, ids, 1, 0, torch.device("cpu"), None, fam_of)
    assert loss == lora.evaluate(FakeModel(), enc, ids, 1, 0, torch.device("cpu"), None)
    assert m.modes == ["eval", "train"]
    assert sorted(per) == ["fiscal", "lookup", "memo"]
    assert [per[f]["rows"] for f in ("fiscal", "lookup", "memo")] == [1, 2, 2]
    # Token-weighted within a family: the trained tokens of each row are its length less one.
    want = {}
    for i in ids:
        x, y = enc[i]
        k = len(x) - 1
        v = float(torch.tensor(x, dtype=torch.float).mean() / 100)
        s, n = want.get(fam_of[i], (0.0, 0))
        want[fam_of[i]] = (s + v * k, n + k)
    for f, (s, n) in want.items():
        assert per[f]["tokens"] == n and abs(per[f]["loss"] - s / n) < 1e-9
    # The families' tokens make up the whole, and so do their weighted losses.
    assert sum(v["tokens"] for v in per.values()) == sum(n for _, n in want.values())
    assert abs(sum(v["loss"] * v["tokens"] for v in per.values()) / sum(v["tokens"] for v in per.values())
               - loss) < 1e-9
    # The macro mean counts each family once.
    assert sweep_job.macro(per) == pytest.approx(sum(v["loss"] for v in per.values()) / 3)
    assert sweep_job.macro(None) is None and sweep_job.macro({}) is None


def test_run_rows_bins_lora_evaluate_and_puts_it_back(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(lora, "lm_loss", fake_loss)
    orig = lora.evaluate
    rc = sweep_job.run_config(pinned(), {"id": "baseline"}, dry=True)
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in sweep_job.dry_train_rows(48, 1)))
    got, calls = {}, []
    with sweep_job.run_rows(rc, lora.ByteTokenizer(), True, got, lambda loss, per: calls.append((loss, per))):
        assert lora.evaluate is not orig
        train, dev = lora.load_span_records(rc, True, data, None)
        enc = [None] * len(train) + [(list(range(1, 4 + n % 5)), [-100] + list(range(2, 4 + n % 5)))
                                     for n in range(len(dev))]
        ids = list(range(len(train), len(train) + len(dev)))
        loss = lora.evaluate(FakeModel(), enc, ids, 1, 0, torch.device("cpu"), None)
    assert lora.evaluate is orig
    assert loss == orig(FakeModel(), enc, ids, 1, 0, torch.device("cpu"), None)
    ((c_loss, per),) = calls
    assert c_loss == loss and set(per) == {r["family"] for r in dev}
    assert sum(v["rows"] for v in per.values()) == len(dev)
    assert sweep_job.loss_families([{"loss": 0.5, "families": {}}, {"loss": loss, "families": per}], loss) == per
    assert sweep_job.loss_families([{"loss": 0.5, "families": {}}], loss) is None


def test_untrained_is_an_adapter_whose_lora_b_is_zero():
    assert sweep_job.untrained(FakeModel()) and not sweep_job.untrained(FakeModel(1e-3))
    m = FakeModel()
    m.params = m.params[:1]
    assert not sweep_job.untrained(m)  # no adapter: not a base pass to share


def test_the_base_dev_pass_is_computed_once_and_reused_by_key(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(lora, "lm_loss", fake_loss)
    cfg = pinned()
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in sweep_job.dry_train_rows(48, 1)))
    base: dict = {}

    def leg(row: dict, model, enc_of=lambda n: (list(range(1, 4 + n % 5)), [-100] + list(range(2, 4 + n % 5)))):
        rc = sweep_job.run_config(cfg, row, dry=True)
        plan, calls = {}, []
        with sweep_job.run_rows(rc, lora.ByteTokenizer(), True, plan, lambda l, p: calls.append((l, p)), base):
            train, dev = lora.load_span_records(rc, True, data, None)
            enc = [None] * len(train) + [enc_of(n) for n in range(len(dev))]
            ids = list(range(len(train), len(train) + len(dev)))
            loss = lora.evaluate(model, enc, ids, 1, 0, torch.device("cpu"), None)
        return loss, plan, calls

    first, p1, c1 = leg({"id": "baseline"}, FakeModel())
    assert p1["base_dev_loss"] == "computed" and len(base) == 1
    (entry,) = base.values()
    assert entry["loss"] == first and entry["run"] == "baseline" and entry["rows"] == p1["dev_rows"]
    # Another run on the same dev rows: no forward pass at all, the same numbers.
    monkeypatch.setattr(lora, "lm_loss", lambda *a: pytest.fail("the base pass ran again"))
    again, p2, c2 = leg({"id": "rank-8", "r": 8, "alpha": 16}, FakeModel())
    assert p2["base_dev_loss"] == "reused" and again == first and c2 == c1 and len(base) == 1
    # A trained adapter is evaluated, never looked up or kept.
    monkeypatch.setattr(lora, "lm_loss", fake_loss)
    _, p3, _ = leg({"id": "baseline"}, FakeModel(0.5))
    assert "base_dev_loss" not in p3 and len(base) == 1
    # Other dev encodings (another max_seq_len cut) are another key.
    _, p4, _ = leg({"id": "baseline"}, FakeModel(), lambda n: ([1, 2, 3], [-100, 2, 3]))
    assert p4["base_dev_loss"] == "computed" and len(base) == 2


def ranked(*runs: tuple[str, float | None, float | None]) -> list[str]:
    rs = [{"id": i, "macro_dev_loss_after": l, "macro_accuracy": a} for i, l, a in runs]
    return [r["id"] for r in sorted(rs, key=sweep_job.rank_key)]


def test_runs_rank_by_macro_per_family_dev_loss_then_accuracy_then_id():
    # A lower macro dev loss wins over a higher scripted accuracy.
    assert ranked(("a", 0.40, 0.9), ("b", 0.30, 0.1)) == ["b", "a"]
    # Equal loss: accuracy, then id.
    assert ranked(("c", 0.3, 0.2), ("b", 0.3, 0.5), ("a", 0.3, 0.2)) == ["b", "a", "c"]
    # No accuracy ranks below any, no loss ranks last.
    assert ranked(("a", 0.3, None), ("b", 0.3, 0.0), ("c", None, 1.0)) == ["b", "a", "c"]


def test_the_macro_mean_weighs_families_equally_not_by_rows():
    """Run a is better on the big family, b on the two small ones: by the pooled loss a wins, by the macro mean b."""
    fam = lambda **kw: {f: {"loss": v[0], "tokens": v[1], "rows": 1} for f, v in kw.items()}  # noqa: E731
    a = fam(lookup=(0.1, 9000), memo=(0.9, 500), fiscal=(0.9, 500))
    b = fam(lookup=(0.3, 9000), memo=(0.2, 500), fiscal=(0.2, 500))
    pooled = {k: sum(v["loss"] * v["tokens"] for v in p.values()) / sum(v["tokens"] for v in p.values())
              for k, p in (("a", a), ("b", b))}
    assert pooled["a"] < pooled["b"]
    assert ranked(("a", sweep_job.macro(a), 0.5), ("b", sweep_job.macro(b), 0.5)) == ["b", "a"]


# --- dry runs --------------------------------------------------------------------------------------------------------

def sweep_cmd(config: Path, out: Path, *extra: str) -> list[str]:
    return [sys.executable, str(BELLA / "sweep_job.py"), "--config", str(config), "--dry-run", "--out", str(out),
            *extra]


def leg(keys, cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, env=lib.make_env(keys), capture_output=True, text=True, timeout=lib.T(900))


@pytest.fixture(scope="module")
def drills(tmp_path_factory):
    """Two dry sweeps of the same two runs, side by side: one straight through, one killed (SIGTERM to itself) once
    its first run is done and then run again."""
    checkout_only()
    tmp = tmp_path_factory.mktemp("sweep")
    config = two_run_config(tmp / "sweep-two.toml")
    shms = [lib.new_shm(), lib.new_shm()]
    try:
        straight = lib.make_keys(tmp / "straight", shms[0], job=JOB)
        killed = lib.make_keys(tmp / "killed", shms[1], job=JOB)

        def interrupted():
            first = leg(killed, sweep_cmd(config, killed.root / "out", "--kill-after-run", "1"))
            after_first = sorted(p.name for p in (killed.root / "out" / "runs").iterdir())
            ck = killed.root / "out" / "runs" / "baseline" / "ckpt"
            stamp = {p.name: p.stat().st_mtime_ns for p in ck.iterdir()}
            second = leg(killed, sweep_cmd(config, killed.root / "out"))
            return first, after_first, stamp, second

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_straight = pool.submit(leg, straight, sweep_cmd(config, straight.root / "out"))
            f_killed = pool.submit(interrupted)
            whole = f_straight.result()
            first, after_first, stamp, second = f_killed.result()
        yield {"config": config, "straight": straight, "whole": whole, "killed": killed, "first": first,
               "after_first": after_first, "stamp": stamp, "second": second}
    finally:
        for d in shms:
            shutil.rmtree(d, ignore_errors=True)


def results_of(keys) -> dict:
    return json.loads(keys.decrypt(keys.root / "out" / sweep_job.RESULTS, keys.operator))


def test_a_dry_run_of_two_runs_seals_one_results_file_the_operator_opens(drills, tmp_path):
    keys, r = drills["straight"], drills["whole"]
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = keys.root / "out"
    # The node seals the run dir as run.sh does; the operator identity alone unpacks it.
    index = pack.seal(out, keys.vault(out))
    assert any(e["path"] == sweep_job.RESULTS for e in index["encrypted"])
    assert not index["cleartext"] and not index["foreign"] and not index["stale"]
    assert pack.unpack(out, keys.operator, tmp_path / "operator") == []
    res = json.loads((tmp_path / "operator" / sweep_job.RESULTS.removesuffix(".age")).read_text())
    assert res == results_of(keys)
    assert sorted(res["ranking"]) == ["baseline", "memo-x2"] and res["pending"] == [] and res["dry"] is True
    budget = res["budget_tokens"]
    assert budget == tomllib.loads(drills["config"].read_text())["sweep"]["dry_run"]["tokens"]
    for run in res["runs"]:
        assert run["data"]["input_tokens"] >= budget and run["steps"] == run["data"]["steps"] >= 1
        assert run["dev_loss_before"] > 0 and run["dev_loss_after"] > 0
        for when in ("before", "after"):
            per = run[f"dev_loss_families_{when}"]
            assert set(per) == set(run["data"]["families_in_file"])  # the dry dev rows are the train file's
            assert sum(v["rows"] for v in per.values()) == run["data"]["dev_rows"]
            pooled = sum(v["loss"] * v["tokens"] for v in per.values()) / sum(v["tokens"] for v in per.values())
            assert pooled == pytest.approx(run[f"dev_loss_{when}"], rel=1e-9)
            assert run[f"macro_dev_loss_{when}"] == pytest.approx(sum(v["loss"] for v in per.values()) / len(per))
        assert run["macro_accuracy"] == run["score"]["macro_accuracy"]
        assert run["tok_s_median"] > 0 and run["wall_seconds"]["train"] > 0 and run["wall_seconds"]["score"] > 0
        assert run["peak_memory_bytes"] > 0 and run["checkpoint"]["name"].startswith("step-")
        sc = run["score"]
        fams = res["scoring"]["families"]
        assert sc["n_items"] == sum(fams.values()) and set(sc["families"]) == set(fams)
        for fam in sc["families"].values():
            assert {"accuracy", "total", "format", "grounding"} <= set(fam) and fam["n"] >= 1
        assert sc["macro_accuracy"] is not None
    assert res["ranking"] == [r_["id"] for r_ in sorted(res["runs"], key=sweep_job.rank_key)]
    # The base model's dev pass ran once, in the first run, and the second run reused it.
    out_text = r.stdout + r.stderr
    assert out_text.count("base dev loss") == 2 and out_text.count("computed on") == 1
    assert "reused from the record" in out_text
    a, b = res["runs"]
    assert (a["data"]["base_dev_loss"], b["data"]["base_dev_loss"]) == ("computed", "reused")
    assert a["dev_loss_before"] == b["dev_loss_before"]
    assert a["dev_loss_families_before"] == b["dev_loss_families_before"]
    assert res["rank_key"] == sweep_job.RANK_KEY
    by = {r_["id"]: r_ for r_ in res["runs"]}
    assert by["memo-x2"]["knobs"]["lr"] == 2e-4 and by["baseline"]["knobs"]["lr"] == 1e-4
    assert by["memo-x2"]["family_weights"] == {"memo": 2.0}
    # Nothing but age files and the index under the run dir.
    assert all(p.name.endswith(".age") for p in out.rglob("*") if p.is_file())
    assert "Traceback" not in r.stdout + r.stderr


def test_a_kill_after_the_first_run_resumes_with_the_second_only(drills):
    first, second, keys = drills["first"], drills["second"], drills["killed"]
    assert first.returncode == sweep_job.SIGNAL_EXIT, first.stdout[-3000:] + first.stderr[-3000:]
    assert "sweep: run baseline done" in first.stdout and "run memo-x2 training" not in first.stdout
    assert "refuse:stopped" in first.stderr and drills["after_first"] == ["baseline"]
    assert second.returncode == 0, second.stdout[-3000:] + second.stderr[-3000:]
    assert "sweep: run baseline already done, skipped" in second.stdout
    assert "run baseline training" not in second.stdout and "run baseline scoring" not in second.stdout
    assert "sweep: run memo-x2 training" in second.stdout and "sweep: run memo-x2 done" in second.stdout
    ck = keys.root / "out" / "runs" / "baseline" / "ckpt"
    assert {p.name: p.stat().st_mtime_ns for p in ck.iterdir()} == drills["stamp"]
    rec = json.loads(keys.decrypt(keys.root / "out" / sweep_job.RECORD, keys.operator))
    assert [s["runs"] for s in rec["sessions"]] == [["baseline"], ["memo-x2"]]
    assert [s["exit"] for s in rec["sessions"]] == [sweep_job.SIGNAL_EXIT, 0]
    # The base pass ran in the first session only; the resumed one read it from the encrypted record.
    assert "base dev loss" in first.stdout and "computed on" in first.stdout
    assert "computed on" not in second.stdout + second.stderr and "reused from the record" in second.stdout
    (entry,) = rec["base_dev_loss"].values()
    assert entry["run"] == "baseline"
    # Killed and resumed, the sweep gives the straight run's numbers: training and greedy scoring are deterministic.
    a, b = results_of(drills["straight"]), results_of(keys)
    for key in ("ranking", "budget_tokens", "scoring"):
        assert a[key] == b[key]
    for ra, rb in zip(a["runs"], b["runs"]):
        for key in ("id", "data", "steps", "dev_loss_before", "dev_loss_after", "dev_loss_families_before",
                    "dev_loss_families_after", "score"):
            assert ra[key] == rb[key], key
        assert ra["checkpoint"]["name"] == rb["checkpoint"]["name"]  # age ciphertext differs on every write


def test_a_changed_run_after_it_trained_refuses_the_job(drills, tmp_path):
    """Run memo-x2's row edited after it trained: the next session refuses instead of mixing two configs."""
    keys = drills["straight"]
    out = tmp_path / "out"
    shutil.copytree(keys.root / "out", out)
    edited = tmp_path / "edited.toml"
    edited.write_text(drills["config"].read_text().replace("lr = 2e-4\n", "lr = 3e-4\n"))
    r = leg(keys, sweep_cmd(edited, out))
    assert r.returncode == sweep_job.CONFIG_EXIT and "run memo-x2 was trained under another config" in r.stderr
    assert "refuse:lora-fingerprint" in r.stderr
