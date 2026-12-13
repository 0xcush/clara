"""The load path: on CUDA the weights go from the safetensors to the device in bf16 through
device_map, never a whole host copy first; elsewhere the host path as before. CPU only: a tiny model saved to
tmp_path, the CUDA call checked by its arguments, and the direct path forced onto the CPU to show it trains the same
adapter bit for bit. The model's files come over plain HTTP (hf_xet off) into the HF cache, with the page cache of its
blobs dropped every 10 s and once after load (CEDIA g12b: the node's cgroup charges that cache to the job)."""

import os
import types

import pytest
import torch

import bella_testlib as lib
import lora

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    from transformers import AutoModelForCausalLM, Gemma2Config

    torch.manual_seed(11)
    cfg = Gemma2Config(vocab_size=259, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=8, pad_token_id=258, bos_token_id=256, eos_token_id=257)
    d = tmp_path_factory.mktemp("tiny")
    AutoModelForCausalLM.from_config(cfg).save_pretrained(d)
    return d


class Spy:
    def __init__(self, monkeypatch, real: bool = True):
        import transformers

        self.calls = []
        orig = transformers.AutoModelForCausalLM.from_pretrained

        def from_pretrained(*a, **k):
            self.calls.append(k)
            return orig(*a, **k) if real else types.SimpleNamespace(loaded=k)

        monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", from_pretrained)


def test_cuda_loads_straight_to_the_device_in_bf16(monkeypatch):
    spy = Spy(monkeypatch, real=False)
    _, how = lora.load_model("org/model", "a" * 40, False, "eager", torch.device("cuda", 0))
    assert how == "device_map"
    assert spy.calls == [{"device_map": {"": 0}, "revision": "a" * 40, "token": False, "dtype": torch.bfloat16,
                          "attn_implementation": "eager"}]
    lora.load_model("org/model", "a" * 40, "hf_x", "eager", torch.device("cuda", 3))
    assert spy.calls[-1]["device_map"] == {"": 3} and spy.calls[-1]["token"] == "hf_x"


def test_cpu_keeps_the_host_path(monkeypatch):
    spy = Spy(monkeypatch, real=False)
    _, how = lora.load_model("org/model", "a" * 40, False, "eager", torch.device("cpu"))
    assert how == "host" and "device_map" not in spy.calls[0] and spy.calls[0]["dtype"] is torch.bfloat16


def test_build_downloads_the_snapshot_then_loads_it_with_the_drop_running_and_once_more_after(monkeypatch, tmp_path):
    """build() on a real config: the pinned snapshot is downloaded and the tokenizer and the direct-path model load
    from that local dir (no token: it is on disk), all inside the page dropper, whose final drop comes after the
    weights are loaded; the current RSS is read right after that drop."""
    import transformers

    order = []

    class FakeDropper:
        dropped = 0

        def __enter__(self):
            order.append("drop-start")
            return self

        def __exit__(self, *exc):
            order.append("drop-final")
            return False

    def fake_load(source, revision, token, attn, device, direct=None):
        order.append(("load", source, revision, token, attn, device))
        return types.SimpleNamespace(), "device_map"

    def fake_rss():
        order.append("rss")
        raise RuntimeError("stop after the current RSS")

    snap = str(tmp_path / "snapshots" / "pin")
    monkeypatch.setattr(lora, "host_rss", fake_rss)
    monkeypatch.setattr(lora, "model_dropper", lambda cfg, token: order.append(("dropper", token)) or FakeDropper())
    monkeypatch.setattr(lora, "download_model", lambda cfg, token: order.append(("download", token)) or snap)
    monkeypatch.setattr(lora, "load_model", fake_load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: order.append(("tok", a, k)))
    cfg = lora.load_config(lora.HERE / "jobs" / "lora-gemma-4-12b-dolly.toml")
    with pytest.raises(RuntimeError, match="stop after the current RSS"):
        lora.build(cfg, False, torch.device("cuda", 0), "hf_x", [], None)
    assert order == [("dropper", "hf_x"), "drop-start", ("download", "hf_x"), ("tok", (snap,), {}),
                     ("load", snap, None, False, "eager", torch.device("cuda", 0)), "drop-final", "rss"]


def test_tiny_model_loads_through_device_map_with_the_same_weights(saved, monkeypatch):
    """The direct path, forced onto the CPU: from_pretrained gets a device_map and no host model is built and moved
    afterwards; every tensor equals the host path's, bf16 both."""
    spy = Spy(monkeypatch)
    direct, how = lora.load_model(str(saved), None, False, "eager", torch.device("cpu"), direct=True)
    host, how_host = lora.load_model(str(saved), None, False, "eager", torch.device("cpu"))
    assert (how, how_host) == ("device_map", "host")
    assert spy.calls[0]["device_map"] == {"": "cpu"} and "device_map" not in spy.calls[1]
    a, b = direct.state_dict(), host.state_dict()
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].dtype == b[k].dtype == torch.bfloat16 and torch.equal(a[k], b[k]), k


def train_3_steps(model) -> dict:
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1234)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=TARGETS,
                                             task_type="CAUSAL_LM"))
    model.to(torch.device("cpu")).train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2, weight_decay=0.0)
    g = torch.Generator().manual_seed(9)
    for _ in range(3):
        seqs = [torch.randint(0, 256, (int(n),), generator=g).tolist() for n in torch.randint(8, 24, (4,), generator=g)]
        for a in range(2):
            loss = lora.lm_loss(model, lora.collate(seqs[a * 2:(a + 1) * 2], 258), None)
            (loss / 2).backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


@pytest.fixture
def few_threads():
    """bf16 on CPU with torch's default thread count stalls on a loaded shared box; the dry runs use at most 4."""
    n = torch.get_num_threads()
    torch.set_num_threads(min(2, n))
    yield
    torch.set_num_threads(n)


def test_adapter_after_3_steps_is_bit_identical_on_both_load_paths(saved, few_threads):
    direct, _ = lora.load_model(str(saved), None, False, "eager", torch.device("cpu"), direct=True)
    host, _ = lora.load_model(str(saved), None, False, "eager", torch.device("cpu"))
    a, b = train_3_steps(direct), train_3_steps(host)
    assert a and a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    # Trained, not only initialised alike: lora_B starts at zero.
    assert any(k.endswith("lora_B.default.weight") and a[k].abs().sum() > 0 for k in a)


# --- the download and the page-cache drop ---------------------------------------------------------------------------

A40, B64, C40, D40 = "a" * 40, "b" * 64, "c" * 40, "d" * 40


def fake_cache(tmp_path):
    """An HF hub cache: the model's blobs (two of its blob ids, one finished and one in progress under both names
    huggingface_hub writes), and around them everything the drop must not touch."""
    cache = tmp_path / "hf" / "hub"
    blobs = cache / "models--org--m" / "blobs"
    blobs.mkdir(parents=True)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x")
    for name in (A40, f"{B64}.1a2b3c4d.incomplete", f"{B64}.incomplete", C40, f"{A40}.lock", f"{A40}x", "README.md"):
        (blobs / name).write_bytes(b"x")
    (blobs / D40).symlink_to(outside)               # a blob name that is a link: never followed
    (blobs / f"{A40}.dir.incomplete").mkdir()
    other = cache / "models--org--other" / "blobs"
    other.mkdir(parents=True)
    (other / A40).write_bytes(b"x")                 # the same blob id in another model's cache
    snap = cache / "models--org--m" / "snapshots" / ("e" * 40)
    snap.mkdir(parents=True)
    (snap / "config.json").symlink_to(blobs / A40)
    return cache, blobs


def record_fadvise(monkeypatch):
    seen = []
    monkeypatch.setattr(lora.os, "posix_fadvise",
                        lambda fd, off, n, advice: seen.append((os.readlink(f"/proc/self/fd/{fd}"), off, n, advice)))
    return seen


def test_the_drop_advises_dontneed_on_exactly_the_pinned_models_blob_files(monkeypatch, tmp_path):
    cache, blobs = fake_cache(tmp_path)
    seen = record_fadvise(monkeypatch)
    d = lora.PageDropper(cache, "models--org--m", [A40, B64, D40, "../../outside", "not-hex"])
    assert d.drop() == 3
    want = {str(blobs.resolve() / n) for n in (A40, f"{B64}.1a2b3c4d.incomplete", f"{B64}.incomplete")}
    assert {p for p, *_ in seen} == want and len(seen) == 3
    assert all((off, n, adv) == (0, 0, os.POSIX_FADV_DONTNEED) for _, off, n, adv in seen)


@pytest.mark.parametrize("case", ["blobs-link", "folder-escape", "folder-dot", "no-dir"])
def test_the_drop_touches_nothing_when_the_blobs_dir_is_not_the_caches_own(monkeypatch, tmp_path, case):
    cache, blobs = fake_cache(tmp_path)
    seen = record_fadvise(monkeypatch)
    folder = "models--org--m"
    if case == "blobs-link":  # the model's blobs dir swapped for a link to another dir
        elsewhere = tmp_path / "elsewhere"
        blobs.rename(elsewhere)
        blobs.symlink_to(elsewhere)
    elif case == "folder-escape":
        folder = "models--org--m/../models--org--other"
    elif case == "folder-dot":
        folder = ".."
    else:
        folder = "models--org--absent"
    assert lora.PageDropper(cache, folder, [A40, B64]).drop() == 0 and seen == []


def test_the_dropper_runs_every_interval_and_once_more_on_exit(monkeypatch, tmp_path):
    import threading

    cache, blobs = fake_cache(tmp_path)
    d = lora.PageDropper(cache, "models--org--m", [A40], every_s=0.02)
    # Each call records who made it and whether stop was already set, so the count of exit drops is exact however
    # the interval thread is scheduled; a count read while the thread runs can race one more interval drop.
    calls, twice = [], threading.Event()

    def fadvise(fd, off, n, advice):
        calls.append((threading.current_thread() is d._thread, d._stop.is_set()))
        if sum(t for t, _ in calls) >= 2:
            twice.set()

    monkeypatch.setattr(lora.os, "posix_fadvise", fadvise)
    with d:
        assert twice.wait(30), "the interval thread did not drop twice"
    by_thread = [stopped for t, stopped in calls if t]
    on_exit = [stopped for t, stopped in calls if not t]
    assert len(by_thread) >= 2
    assert on_exit == [True] and calls[-1] == (False, True)
    assert d.dropped == len(calls)


def test_without_posix_fadvise_the_drop_is_a_noop_with_a_note(monkeypatch, tmp_path, capsys):
    cache, _ = fake_cache(tmp_path)
    monkeypatch.delattr(lora.os, "posix_fadvise")
    with lora.PageDropper(cache, "models--org--m", [A40], every_s=0.01) as d:
        pass
    assert d.dropped == 0 and d._thread is None
    assert "lora: page cache drop unavailable (no os.posix_fadvise)" in capsys.readouterr().out


def test_model_dropper_names_the_pinned_revisions_blobs_from_the_hub_metadata(monkeypatch):
    import huggingface_hub
    from huggingface_hub import constants

    cfg = lora.load_config(lora.HERE / "jobs" / "lora-gemma-4-12b-dolly.toml")
    rev = cfg["model"]["revision"]
    calls = []
    sib = types.SimpleNamespace
    siblings = [sib(rfilename="config.json", blob_id=A40, lfs=None),
                sib(rfilename="model.safetensors", blob_id=C40, lfs={"sha256": B64, "size": 1}),
                sib(rfilename="README.md", blob_id=D40, lfs=None),
                sib(rfilename=".gitattributes", blob_id="f" * 40, lfs=None)]

    class Api:
        def model_info(self, repo_id, revision=None, files_metadata=False, token=None):
            calls.append((repo_id, revision, files_metadata, token))
            return sib(sha=calls[-1][1] if len(calls) == 1 else "0" * 40, siblings=siblings)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    d = lora.model_dropper(cfg, "hf_x")
    assert calls == [("google/gemma-4-12B", rev, True, False)]  # ungated: no token
    assert (d.cache, d.folder, d.ids) == (lora.Path(constants.HF_HUB_CACHE), "models--google--gemma-4-12B",
                                          frozenset({A40, B64}))
    with pytest.raises(lora.ConfigError, match="resolved revision"):
        lora.model_dropper(cfg, "hf_x")


def test_the_download_is_plain_http_the_pinned_snapshot_and_its_model_files_only(monkeypatch):
    import huggingface_hub
    from huggingface_hub import constants

    seen = {}

    def snapshot_download(repo_id, revision=None, allow_patterns=None, token=None):
        seen.update(repo=repo_id, rev=revision, allow=allow_patterns, token=token,
                    env=os.environ.get("HF_HUB_DISABLE_XET"), const=constants.HF_HUB_DISABLE_XET)
        return "/cache/snap"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", False)  # a hub imported before lora set the variable
    cfg = lora.load_config(lora.HERE / "jobs" / "lora-gemma-4-12b-dolly.toml")
    assert lora.download_model(cfg, "hf_x") == "/cache/snap"
    assert seen == {"repo": "google/gemma-4-12B", "rev": cfg["model"]["revision"],
                    "allow": ["*.json", "*.safetensors", "*.model", "*.jinja"], "token": False, "env": "1",
                    "const": True}


@pytest.mark.parametrize("before", [None, "0"])
def test_importing_lora_disables_xet_before_huggingface_hub_is_imported(before, tmp_path):
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_DISABLE_XET"}
    if before is not None:
        env["HF_HUB_DISABLE_XET"] = before
    code = ("import os, sys; sys.path.insert(0, sys.argv[1]); import lora; import huggingface_hub.constants as c; "
            "print(os.environ['HF_HUB_DISABLE_XET'], c.HF_HUB_DISABLE_XET)")
    r = subprocess.run([sys.executable, "-B", "-c", code, str(lora.HERE)], env=env, capture_output=True, text=True,
                       timeout=lib.T(120), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["1", "True"]


def test_current_rss_is_vmrss_from_proc_self_status(tmp_path):
    p = tmp_path / "status"
    p.write_text("Name:\tpython\nVmPeak:\t 9000 kB\nVmRSS:\t  123456 kB\nVmHWM:\t 200000 kB\n")
    assert lora.host_rss(p) == 123456 * 1024
    for bad in ("VmRSS:\t 12 MB\n", "VmRSS:\n", "VmRSS:\t x kB\n", "Name:\tpython\n"):
        p.write_text(bad)
        assert lora.host_rss(p) is None, bad
    assert lora.host_rss(tmp_path / "absent") is None
    assert isinstance(lora.host_rss(), int) and lora.host_rss() > 50 * 2**20  # this process, torch loaded
