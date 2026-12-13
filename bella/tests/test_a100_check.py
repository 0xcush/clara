"""The pre-decrypt A100 check (a100_check.py), with torch, HTTP and the clock stubbed:
no network, no GPU, no token. launch.py's run 1 calls it before any key entry (tests/test_launcher.py)."""

from __future__ import annotations

import ast
import dataclasses
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import types
import urllib.request
from pathlib import Path

import pytest

import bella_testlib as lib
import heartbeat

sys.path.insert(0, str(lib.BELLA))
import a100_check as pf  # noqa: E402

CONFIG = lib.BELLA / "jobs" / "lora-gemma-2-2b-dolly.toml"


class FakeCuda:
    def __init__(self, available=True, cap=(8, 0), bf16=True, free_gib=39.0, step_raises=None,
                 name="NVIDIA A100-SXM4-40GB", total_gib=40.0):
        self.available, self.cap, self.bf16, self.free, self.step_raises = available, cap, bf16, free_gib, step_raises
        self.name, self.total = name, total_gib

    def is_available(self):
        return self.available

    def get_device_name(self, i):
        return self.name

    def get_device_capability(self, i):
        return self.cap

    def is_bf16_supported(self):
        return self.bf16

    def mem_get_info(self, i):
        return int(self.free * pf.GIB), int(self.total * pf.GIB)

    def synchronize(self):
        if self.step_raises:
            raise self.step_raises

    def empty_cache(self):
        pass


class FakeTorch:
    """Just enough torch for the GPU checks: cuda.*, version.cuda, and a CPU stand-in for the synthetic step."""

    def __init__(self, cuda_build="12.8", **kw):
        import torch as real

        self.cuda = FakeCuda(**kw)
        self.version = types.SimpleNamespace(cuda=cuda_build)
        self.__version__ = "2.11.0+cu128"
        self.bfloat16, self.nn, self.isfinite = real.bfloat16, real.nn, real.isfinite
        self._real = real

    def Generator(self, device):
        return self._real.Generator()

    def randn(self, *shape, device=None, dtype=None, generator=None, requires_grad=False):
        return self._real.randn(*shape[:1], 8, dtype=dtype, generator=generator, requires_grad=requires_grad) \
            if len(shape) == 2 and shape[0] == 64 else \
            self._real.randn(8, 8, dtype=dtype, generator=generator, requires_grad=requires_grad)


class FakeHttp(pf.Http):
    def __init__(self, codes: dict, raises: type | None = None,
                 body: bytes = b'{"sha": "c5ebcd40d208330abc697524c919956e692655cf"}'):
        super().__init__()
        self.codes, self.raises, self.body = codes, raises, body

    def fetch(self, url, method="GET", limit=4 << 20):
        if self.raises:
            raise self.raises("stub")
        self.log.append((method, url))
        for k, v in self.codes.items():
            if k in url:
                return v, b""
        return 200, self.body


JOB = pf.Job(model_id="google/gemma-2-2b", revision="c5ebcd40d208330abc697524c919956e692655cf",
             hub_repo="futuros/clara", limit_gib=36.0, estimate_gib=16.1, ckpt_bytes=300 << 20)


def assert_cell_line(r: pf.Result, tag: str) -> None:
    assert not r.ok and r.tag == tag, r
    line = r.line()
    assert line.startswith(f"launch: preflight {r.check}: ") and line.endswith(f"(refuse:{tag})"), line
    assert heartbeat.PROGRESS_RE.fullmatch(line), line


# -- GPU checks -------------------------------------------------------------------------------------------------------

@pytest.mark.contract
@pytest.mark.parametrize("kw,check,tag", [
    ({"available": False}, pf.check_gpu, "a100-cuda"),
    ({"cap": (7, 0)}, pf.check_gpu, "a100-device"),
    ({"cap": (7, 5)}, pf.check_gpu, "a100-device"),
    ({"bf16": False}, pf.check_gpu, "a100-device"),
    ({"free_gib": 12.0}, lambda t: pf.check_memory(t, JOB.estimate_gib, JOB.headroom_gib), "a100-memory"),
    ({"step_raises": RuntimeError("no kernel image")}, pf.check_step, "a100-step"),
])
def test_gpu_refusals_are_one_tagged_cell_line(kw, check, tag):
    assert_cell_line(check(FakeTorch(**kw)), tag)


@pytest.mark.contract
def test_gpu_checks_pass_on_an_a100():
    t = FakeTorch()
    assert [pf.check_gpu(t).ok, pf.check_memory(t, JOB.estimate_gib, JOB.headroom_gib).ok,
            pf.check_step(t).ok] == [True, True, True]


@pytest.mark.contract
@pytest.mark.parametrize("cap,name", [
    ((8, 0), "NVIDIA A100-SXM4-40GB"),
    ((8, 6), "NVIDIA RTX A6000"),
    ((8, 9), "NVIDIA RTX 6000 Ada Generation"),
    ((9, 0), "NVIDIA H100 80GB HBM3"),
])
def test_gpu_accepts_capability_8_0_or_later_with_bf16(cap, name):
    """No A100 on Vast, so the device gate is capability >= 8.0 with bf16; the A100 stays the
    sized target and memory is still checked against the job's estimate."""
    r = pf.check_gpu(FakeTorch(cap=cap, name=name))
    label = "" if cap == (8, 0) else ", A100 substitute"
    assert r.ok and r.detail == f"{name}, capability {cap[0]}.{cap[1]}, bf16{label}", r


@pytest.mark.contract
@pytest.mark.parametrize("kw,detail", [
    ({"cap": (7, 0)}, "NVIDIA Tesla T4, compute capability 7.0: needs compute capability >= 8.0"),
    ({"cap": (7, 5)}, "NVIDIA Tesla T4, compute capability 7.5: needs compute capability >= 8.0"),
    ({"cap": (8, 9), "bf16": False}, "bf16 not supported"),
])
def test_gpu_refusal_names_the_device_and_the_policy(kw, detail):
    r = pf.check_gpu(FakeTorch(name="NVIDIA Tesla T4", **kw))
    assert_cell_line(r, "a100-device")
    assert r.detail == detail, r.detail


@pytest.mark.contract
@pytest.mark.parametrize("name,cap,label", [
    ("NVIDIA A100-SXM4-40GB", (8, 0), "A100"),
    ("NVIDIA A100 80GB PCIe", (8, 0), "A100"),
    ("NVIDIA RTX 6000 Ada Generation", (8, 9), "A100 substitute"),
    ("NVIDIA A800 80GB PCIe", (8, 0), "A100 substitute"),
    ("NVIDIA H100 80GB HBM3", (9, 0), "A100 substitute"),
    ("NVIDIA A100-SXM4-40GB", (8, 6), "A100 substitute"),
    ("NVIDIA A100-SXM4-40GB", None, "A100 substitute"),
    (None, (8, 0), None),
])
def test_gpu_label_is_a100_only_for_an_a100_named_capability_8_0_device(name, cap, label):
    assert pf.gpu_label(name, cap) == label
    ident = pf.gpu_identity(name, cap)
    assert ident == {"gpu": name, "gpu_capability": f"{cap[0]}.{cap[1]}" if cap else None, "gpu_label": label}


# gpu_probe's lines on 5162702 (a testbed run's frozen cut), for an A100 of 40 and of 80 GB with bf16.
CUT_5162702 = {
    ("NVIDIA A100-SXM4-40GB", 40.0, 39.0): [
        {"check": "driver", "ok": True, "detail": "driver CUDA 12.4, torch build 12.8 (minor-version compatibility)",
         "tag": ""},
        {"check": "gpu", "ok": True, "detail": "NVIDIA A100-SXM4-40GB, capability 8.0, bf16", "tag": ""},
        {"check": "gpu-memory", "ok": True, "detail": "39.0 GiB free, need 20.1", "tag": ""},
        {"check": "gpu-step", "ok": True, "detail": "bf16 4096x4096 forward and backward", "tag": ""}],
    ("NVIDIA A100-SXM4-80GB", 80.0, 79.0): [
        {"check": "driver", "ok": True, "detail": "driver CUDA 12.4, torch build 12.8 (minor-version compatibility)",
         "tag": ""},
        {"check": "gpu", "ok": True, "detail": "NVIDIA A100-SXM4-80GB, capability 8.0, bf16", "tag": ""},
        {"check": "gpu-memory", "ok": True, "detail": "79.0 GiB free, need 20.1", "tag": ""},
        {"check": "gpu-step", "ok": True, "detail": "bf16 4096x4096 forward and backward", "tag": ""}],
}


@pytest.mark.contract
@pytest.mark.parametrize("dev", list(CUT_5162702))
def test_an_a100_gives_byte_for_byte_the_checks_of_cut_5162702(dev):
    """The CEDIA path is unchanged: an A100 of 40 or 80 GB passes every GPU check
    with the same JSON lines, byte for byte, as on 5162702; its ok detail carries no label."""
    name, total, free = dev
    out = io.StringIO()
    rc = pf.gpu_probe(FakeTorch(name=name, total_gib=total, free_gib=free), JOB.estimate_gib, JOB.headroom_gib,
                      out=out, driver=lambda: 12040)
    want = "".join(json.dumps(d) + "\n" for d in CUT_5162702[dev])
    assert rc == 0 and out.getvalue() == want, out.getvalue()


@pytest.mark.contract
def test_driver_12_4_runs_a_12_8_build_and_11_8_refuses():
    """CUDA minor-version compatibility: the node's 12.4 driver runs torch cu128 (it already has); only a driver below
    the build's major refuses, with the branch it needs."""
    r = pf.check_driver(FakeTorch(cuda_build="12.8"), driver=lambda: 12040)
    assert r.ok and "minor-version compatibility" in r.detail, r
    assert pf.check_driver(FakeTorch(cuda_build="12.8"), driver=lambda: 12080).ok
    r = pf.check_driver(FakeTorch(cuda_build="12.8"), driver=lambda: 11080)
    assert_cell_line(r, "a100-driver")
    assert "driver supports CUDA 11.8" in r.detail and "CUDA 12.8" in r.detail and ">= 525" in r.detail, r.detail

    def no_libcuda():
        raise OSError("libcuda.so.1: cannot open shared object file")
    assert_cell_line(pf.check_driver(FakeTorch(), driver=no_libcuda), "a100-driver")
    assert_cell_line(pf.check_driver(FakeTorch(cuda_build=None), driver=lambda: 12040), "a100-driver")


@pytest.mark.contract
def test_the_driver_is_checked_before_cuda_availability():
    """A driver too old for the build makes is_available() False: the probe names the driver, not a100-cuda."""
    out = io.StringIO()
    assert pf.gpu_probe(FakeTorch(available=False), 16.1, 4.0, out=out, driver=lambda: 11080) == 1
    lines = [json.loads(ln) for ln in out.getvalue().splitlines()]
    assert [(d["check"], d["ok"], d["tag"]) for d in lines] == [("driver", False, "a100-driver")], lines
    out = io.StringIO()
    assert pf.gpu_probe(FakeTorch(), 16.1, 4.0, out=out, driver=lambda: 12040) == 0
    assert [json.loads(ln)["check"] for ln in out.getvalue().splitlines()] == list(pf.GPU_CHECKS)


# -- network checks ---------------------------------------------------------------------------------------------------

@pytest.mark.contract
@pytest.mark.parametrize("codes,raises,check,ok,tag", [
    ({"api/models/futuros": 401}, None, "ckpt", True, ""),
    ({"api/models/futuros": 404}, None, "ckpt", True, ""),
    ({"api/models/futuros": 200}, None, "ckpt", False, "ckpt-public"),
    ({"api/models/futuros": 500}, None, "ckpt", False, "ckpt-unreachable"),
    ({}, OSError, "ckpt", False, "ckpt-unreachable"),
    ({}, None, "hub", True, ""),
    ({"/revision/": 404}, None, "hub", False, "gated-404"),
    ({"/revision/": 401}, None, "hub", False, "hub-unreachable"),
    ({}, TimeoutError, "hub", False, "hub-unreachable"),
    ({"pypi.org": 503}, None, "pypi", False, "pypi-unreachable"),
    ({}, OSError, "pypi", False, "pypi-unreachable"),
])
def test_network_checks_are_tagged(codes, raises, check, ok, tag):
    http = FakeHttp(codes, raises)
    r = {"ckpt": lambda: pf.check_ckpt_repo(http, JOB), "hub": lambda: pf.check_hub(http, JOB),
         "pypi": lambda: pf.check_pypi(http, venv_built=False)}[check]()
    assert r.ok is ok and r.tag == tag, r
    if not ok:
        assert_cell_line(r, tag)
    assert pf.check_pypi(FakeHttp({}, OSError), venv_built=True).ok


@pytest.mark.contract
@pytest.mark.parametrize("revision, body, ok, tag", [
    (JOB.revision, json.dumps({"sha": JOB.revision}).encode(), True, ""),
    ("main", json.dumps({"sha": JOB.revision}).encode(), False, "revision-unpinned"),
    (JOB.revision[:12], json.dumps({"sha": JOB.revision}).encode(), False, "revision-unpinned"),
    (JOB.revision.upper(), json.dumps({"sha": JOB.revision}).encode(), False, "revision-unpinned"),
    (JOB.revision, json.dumps({"sha": "0" * 40}).encode(), False, "revision-mismatch"),
    (JOB.revision, b"{}", False, "revision-mismatch"),
    (JOB.revision, b"not json", False, "revision-mismatch"),
])
def test_the_hub_check_holds_the_pin_to_a_full_sha_the_hub_resolves_to_itself(revision, body, ok, tag):
    """Tokenless, before any key: the job's revision is a full 40-hex commit sha and the revision endpoint answers
    that very sha. A branch name or a short sha refuses before any request; a mismatch or no sha after it."""
    http = FakeHttp({}, body=body)
    r = pf.check_hub(http, dataclasses.replace(JOB, revision=revision))
    assert r.ok is ok and r.tag == tag, r
    if not ok:
        assert_cell_line(r, tag)
    assert (http.log == []) is (tag == "revision-unpinned")


@pytest.mark.contract
def test_the_hub_check_refuses_a_config_outside_the_bundles_jobs(tmp_path):
    b = bundle_with(tmp_path, tmp_path / "no-image-venv")
    assert pf.job_from_config(b / "jobs" / CONFIG.name, b).in_bundle
    outside = tmp_path / CONFIG.name
    outside.write_bytes(CONFIG.read_bytes())
    job = pf.job_from_config(outside, b)
    assert not job.in_bundle
    http = FakeHttp({})
    r = pf.check_hub(http, job)
    assert_cell_line(r, "revision-unpinned")
    assert http.log == []


class Recorder(urllib.request.BaseHandler):
    """urllib's first handler for https: records each Request as urllib would send it and answers from a table."""

    handler_order = 1

    def __init__(self, answers: dict) -> None:
        self.requests: list[urllib.request.Request] = []
        self.answers = answers

    def https_open(self, req):
        self.requests.append(req)
        code, body = next((v for k, v in self.answers.items() if k in req.full_url),
                          (200, b'{"sha": "c5ebcd40d208330abc697524c919956e692655cf"}'))
        resp = urllib.request.addinfourl(io.BytesIO(body), {}, req.full_url, code)
        resp.msg = "stub"
        return resp


@pytest.mark.contract
def test_the_hub_check_is_tokenless_with_hf_token_set(monkeypatch, tmp_path):
    """HF_TOKEN in the environment and a netrc for huggingface.co: no request carries an Authorization header (or
    any header but the User-Agent); the revision endpoint is the tokenless one (N2)."""
    monkeypatch.setenv("HF_TOKEN", "hf_" + "Tk9" * 12)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_" + "Tk9" * 12)
    (tmp_path / ".netrc").write_text("machine huggingface.co login u password hf_" + "Tk9" * 12 + "\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    rec = Recorder({"/revision/": (200, json.dumps({"sha": JOB.revision,
                                                    "siblings": [{"rfilename": "a.safetensors", "size": 7},
                                                                 {"rfilename": "b.safetensors", "size": 5},
                                                                 {"rfilename": "config.json", "size": 3}]}).encode()),
                    "api/models/futuros": (401, b"")})
    http = pf.Http(opener=urllib.request.build_opener(rec))
    ctx: dict = {}
    assert pf.check_hub(http, JOB, ctx).ok and ctx["model_bytes"] == (12, "hub")
    assert pf.check_ckpt_repo(http, JOB).ok
    urls = [r.full_url for r in rec.requests]
    assert urls[1] == f"https://huggingface.co/api/models/google/gemma-2-2b/revision/{JOB.revision}?blobs=true"
    assert "/resolve/" not in " ".join(urls)
    for req in rec.requests:
        headers = {k.lower() for k in (*req.headers, *req.unredirected_hdrs)}
        assert "authorization" not in headers and headers <= {"user-agent", "host"}, (req.full_url, headers)


# -- disk -------------------------------------------------------------------------------------------------------------

def statvfs(free: int):
    return lambda p: types.SimpleNamespace(f_bavail=free, f_frsize=1)


@pytest.mark.contract
def test_disk_counts_the_model_the_venv_and_the_checkpoints_on_one_filesystem(tmp_path):
    """HF_HOME, CLARA_VENV and CLARA_OUT on one filesystem (here BELLA_VENV_ROOT is under HOME's): the need is the
    model fetch (not yet in HF_HOME), the venv build (not yet built), keep_local checkpoints twice over and 1 GiB,
    summed. The reference budgeted the checkpoints alone (0.93 GiB for this job)."""
    env = {"HOME": str(tmp_path), "BELLA_VENV_ROOT": str(tmp_path / "venvroot")}
    model = 10 * pf.GIB
    needs = pf.disk_needs(env, JOB, model, venv_built=False, cached=False)
    total = model + pf.VENV_BYTES + 2 * JOB.keep_local * JOB.ckpt_bytes + pf.DISK_SLACK
    assert [n.var for n in needs] == ["HF_HOME", "CLARA_VENV", "CLARA_OUT"]
    r = pf.check_disk(needs, usage=statvfs(total - 1))
    assert_cell_line(r, "disk-space")
    assert "HF_HOME, CLARA_VENV, CLARA_OUT" in r.detail and "model 10.00" in r.detail, r.detail
    assert str(tmp_path) not in r.line()  # variables, never paths
    assert pf.check_disk(needs, usage=statvfs(total)).ok
    # 4 GiB was enough for the reference: two checkpoints twice over.
    assert not pf.check_disk(needs, usage=statvfs(4 * pf.GIB)).ok
    # Cached model, built venv: the checkpoints and the slack only.
    small = pf.disk_needs(env, JOB, model, venv_built=True, cached=True)
    assert pf.check_disk(small, usage=statvfs(2 * JOB.keep_local * JOB.ckpt_bytes + pf.DISK_SLACK)).ok


@pytest.mark.contract
def test_disk_holds_each_filesystem_to_its_own_need(tmp_path):
    out = tmp_path / "elsewhere"
    out.mkdir()
    env = {"HOME": str(tmp_path / "home"), "CLARA_OUT": str(out)}
    needs = pf.disk_needs(env, JOB, 10 * pf.GIB, venv_built=False, cached=False)
    devs = {str(out): 2}

    def dev(p):
        return devs.get(p, 1)

    ckpt = 2 * JOB.keep_local * JOB.ckpt_bytes + pf.DISK_SLACK
    r = pf.check_disk(needs, usage=lambda p: types.SimpleNamespace(f_bavail=ckpt if p == str(out) else 1, f_frsize=1),
                      dev=dev)
    assert_cell_line(r, "disk-space")
    assert r.detail.startswith("HF_HOME, CLARA_VENV: "), r.detail


@pytest.mark.contract
def test_model_size_comes_from_the_hub_else_the_recorded_constant():
    body = json.dumps({"siblings": [{"rfilename": f"model-0000{i}-of-00003.safetensors", "size": s}
                                    for i, s in enumerate((4_988_025_760, 4_982_993_904, 481_627_800), 1)]}).encode()
    assert pf.model_bytes_from(body) == 10_452_647_464
    assert pf.model_bytes_from(b'{"siblings": [{"rfilename": "model.safetensors"}]}') is None
    assert pf.model_bytes_from(b"not json") is None
    assert pf.MODEL_BYTES["google/gemma-2-2b"] > 10 * 10 ** 9


# -- image ------------------------------------------------------------------------------------------------------------

# `run.sh image` as the image answers it on a real run with a root-owned interpreter (check_image_owner).
RUN_SH_IMAGE_OK = ("run: image interpreter /usr/bin/python3.11 (/usr/bin/python3.11), Python 3.11.17, resolved\n"
                   "run: image venv interpreter /tmp/venv-sesion/bin/python (/usr/bin/python3.11)\n"
                   "run: image checks passed; nothing else ran\n")


def query_answer(versions: dict, run_sh: tuple[int, str, str] = (0, RUN_SH_IMAGE_OK, "")) -> callable:
    """The image's answers: verify_image.QUERY's versions, and `run.sh image`'s (rc, stdout, stderr)."""
    def run(cmd, **kw):
        if cmd[:1] == ["/bin/bash"] and cmd[2:] == ["image"]:
            assert Path(cmd[1]).name == "run.sh" and kw["timeout"] > 0 and kw["cwd"] == "/", (cmd, kw)
            return subprocess.CompletedProcess(cmd, *run_sh)
        assert cmd[1:3] == ["-I", "-B"] and kw["timeout"] > 0
        pkgs = {n: ({"version": v} if v else {"error": "not in job interpreter"}) for n, v in versions.items()}
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"packages": pkgs}), "")
    return run


TOML = lib.BELLA / "image.toml"
COMMITTED = __import__("tomllib").loads(TOML.read_text())


def at_pins(pins: dict) -> dict:
    """A version for each pin that it accepts: "*" any, "X.Y.*" X.Y.0, an exact pin itself."""
    return {n: "1.0" if p == "*" else p[:-1] + "0" if p.endswith(".*") else p for n, p in pins.items()}


IMAGE = {**at_pins(COMMITTED["packages"]), "torch": "2.11.0+cu128", "transformers": "5.19.0", "accelerate": "1.15.0",
         "datasets": "5.1.0", "numpy": "2.3.4", "cryptography": "50.0.2", "safetensors": "0.7.0",
         "tokenizers": "0.22.1"}


@pytest.mark.contract
def test_image_drift_names_each_package_and_both_versions():
    pins = pf.image_pins(TOML)
    assert set(pins) == set(COMMITTED["packages"]) >= set(pf.IMAGE_NAMES)
    assert pins["torch"] == "2.11.0+cu128" and pins["cryptography"] == "50.*"
    assert pf.check_image("/img/bin/python", pins, query_answer(IMAGE)).ok
    r = pf.check_image("/img/bin/python", pins, query_answer({**IMAGE, "torch": "2.12.0+cu130",
                                                               "transformers": "5.20.1", "tokenizers": None}))
    assert_cell_line(r, "image-drift")
    for part in ("torch 2.12.0+cu130 (image.toml 2.11.0+cu128)", "transformers 5.20.1 (image.toml 5.19.*)",
                 "tokenizers missing (image.toml *)"):
        assert part in r.detail, r.detail
    dry = pf.check_image("/img/bin/python", pins, query_answer({**IMAGE, "torch": "2.11.0+cpu"}), dry=True)
    assert dry.ok and "drift not refused: torch 2.11.0+cpu" in dry.detail


@pytest.mark.contract
def test_the_attempt_6_image_passes_the_image_check():
    """a testbed run (2026-11-05, bundle 3eb8f11) refused `drift: httpx2 missing (image.toml *), httpcore2 missing
    (image.toml *), truststore missing (image.toml *)`. The same image (huggingface-hub 1.x, h11, anyio and idna
    present, no httpx2, httpcore2 or truststore) now passes: the hub stack is the session lock's, not an image pin."""
    shape = {**IMAGE, "huggingface-hub": "1.4.1", "h11": "0.14.0", "anyio": "4.9.0", "idna": "3.10",
             "httpx2": None, "httpcore2": None, "truststore": None}
    pins = pf.image_pins(TOML)
    assert not {"huggingface-hub", "httpx2", "httpcore2", "truststore", "h11", "anyio", "idna"} & set(pins)
    r = pf.check_image("/img/bin/python", pins, query_answer(shape), absent_ok=pf.image_absent_ok(TOML))
    assert r.ok and "drift" not in r.detail, r


@pytest.mark.contract
def test_absent_optional_package_passes_with_a_note_absent_imported_one_refuses():
    """A pinned distribution the image lacks is a named result before any key entry: scikit-learn (transformers
    imports it only when installed) passes with a note line; comm (launch.py imports it) refuses, as torch would."""
    pins, ok = pf.image_pins(TOML), pf.image_absent_ok(TOML)
    assert ok["scikit-learn"] == ok["scipy"] == pf.ABSENT_OPTIONAL and "comm" not in ok and "torch" not in ok
    said: list[str] = []
    check = pf.Check("image", lambda: pf.check_image("/img/bin/python", pins, query_answer(
        {**IMAGE, "scikit-learn": None, "scipy": None}), absent_ok=ok), 5.0, "image-probe")
    assert pf.run_checks([check], said.append) is None
    note = "launch: preflight image note: absent, imported only when installed: scikit-learn, scipy"
    assert note in said and said.index(note) < next(i for i, ln in enumerate(said) if ln.startswith(
        "launch: preflight image ok")), said
    assert heartbeat.PROGRESS_RE.fullmatch(note), note
    for name in ("comm", "ipykernel", "torch"):
        r = pf.check_image("/img/bin/python", pins, query_answer({**IMAGE, name: None, "scikit-learn": None}),
                           absent_ok=ok)
        assert_cell_line(r, "image-drift")
        assert f"{name} missing (image.toml " in r.detail and "scikit-learn" not in r.detail, r.detail


@pytest.mark.contract
def test_absent_cuda_only_is_a_note_only_at_first_use(tmp_path):
    pins = pf.image_pins(TOML)
    answer = query_answer({**IMAGE, "triton": None})
    r = pf.check_image("/img/bin/python", pins, answer, absent_ok=pf.image_absent_ok(TOML))
    assert r.ok and r.notes == ["launch: preflight image note: absent, cuda_only, first use: triton"], r
    assert heartbeat.PROGRESS_RE.fullmatch(r.notes[0])
    accepted = tmp_path / "image.toml"
    accepted.write_text(TOML.read_text().replace("accepted_sha256 = []", f"accepted_sha256 = [{'a' * 64!r}]"))
    r = pf.check_image("/img/bin/python", pins, answer, absent_ok=pf.image_absent_ok(accepted))
    assert_cell_line(r, "image-drift")
    assert "triton missing (image.toml *)" in r.detail, r.detail


@pytest.mark.contract
def test_image_probe_failures_are_tagged():
    def boom(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
    assert_cell_line(pf.check_image("/img/bin/python", {"torch": "*"}, boom), "image-probe")
    failed = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "Traceback")  # noqa: E731
    assert_cell_line(pf.check_image("/img/bin/python", {"torch": "*"}, failed), "image-probe")


def test_image_check_runs_under_this_interpreter_for_real():
    """verify_image.QUERY under the uv env's interpreter: the versions it reports are importlib.metadata's."""
    from importlib import metadata

    r = pf.check_image(sys.executable, {"numpy": metadata.version("numpy"), "pytest": "*"})
    assert r.ok, r


# -- the job ----------------------------------------------------------------------------------------------------------

@pytest.mark.contract
def test_job_numbers_come_from_the_config_and_loras_own_estimate():
    """2,614,341,888 parameters is gemma-2-2b's published 2.6B; the adapter is r x (in + out) on the seven projections;
    the estimate is lora.py's memory_estimate compiled alone (the kernel does not import torch)."""
    import lora

    total, lora_n = pf.gemma2_params(pf.GEMMA2_2B, 16, list(pf.PROJ))
    assert (total, lora_n) == (2_614_341_888, 20_766_720)
    job = pf.job_from_config(CONFIG)
    assert (job.model_id, job.hub_repo, job.limit_gib) == ("google/gemma-2-2b", "futuros/clara", 36.0)
    assert job.ckpt_bytes == lora_n * pf.CKPT_BYTES_PER_LORA_PARAM
    est = lora.memory_estimate(types.SimpleNamespace(**pf.GEMMA2_2B), total, lora_n, 4, 1024, 2)
    assert job.estimate_gib == est["total"] / pf.GIB and 12 < job.estimate_gib < job.limit_gib - job.headroom_gib


def test_an_eval_job_is_sized_as_inference_on_its_bf16_weights():
    """eval_job.py trains nothing: its GPU estimate is the model's safetensors bytes plus EVAL_OVERHEAD_GIB, its
    progress files are text, and the hub and disk checks read the same [checkpoint] keys as a LoRA job's."""
    job = pf.job_from_config(lib.BELLA / "jobs" / "eval-gemma-4-e4b-gov.toml")
    assert (job.model_id, job.revision, job.hub_repo) == ("google/gemma-4-E4B-it",
                                                          "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", "futuros/clara")
    assert job.estimate_gib == pf.MODEL_BYTES["google/gemma-4-E4B-it"] / pf.GIB + pf.EVAL_OVERHEAD_GIB
    assert job.estimate_gib + job.headroom_gib < 38.0 and job.ckpt_bytes == pf.EVAL_CKPT_BYTES and job.in_bundle


FIDELITY = [lib.BELLA / "jobs" / "fidelity-gemma-4-e4b.toml", lib.BELLA / "jobs" / "fidelity-gemma-4-12b.toml"]


@pytest.mark.parametrize("path", FIDELITY, ids=lambda p: p.stem)
def test_a_fidelity_job_is_sized_by_fidelity_jobs_own_estimate_without_importing_torch(path):
    """The kernel must not import torch: a100_check compiles fidelity_job.memory_estimate and the constants it reads
    alone, and gets the figure fidelity_job prints at the start of the run (E4B 20.0 GiB, 12B 31.9 GiB at 4,096
    tokens), which plus the headroom fits the A100."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import a100_check as pf; "
            "j = pf.job_from_config(pf.Path(sys.argv[2])); print(repr(j.estimate_gib), 'torch' in sys.modules)")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(lib.BELLA), str(path)], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    gib, torch_loaded = r.stdout.split()
    assert torch_loaded == "False"
    import fidelity_job

    cfg = fidelity_job.load_config(path)
    job = pf.job_from_config(path)
    assert float(gib) == job.estimate_gib == fidelity_job.estimate(cfg)["total"] / pf.GIB
    assert job.estimate_gib + job.headroom_gib < min(38.0, job.limit_gib) and job.in_bundle
    assert (job.model_id, job.hub_repo, job.ckpt_bytes) == (cfg["model"]["id"], "futuros/clara", pf.EVAL_CKPT_BYTES)


SECOND = lib.BELLA / "jobs" / "lora-gemma-4-12b-dolly.toml"


@pytest.mark.contract
def test_the_12b_job_is_sized_by_its_recorded_counts_and_the_chunked_estimate():
    """gemma-4-12B has no closed form here: its recorded counts equal lora.meta_counts on the pinned config, and the
    estimate is lora.py's with the job's loss chunk, the figure lora.py prints at the start of the run."""
    import lora
    from test_lora_memory import gemma4_12b_config

    total, lora_n, _ = lora.meta_counts(gemma4_12b_config(), list(pf.LORA_7), 16)
    assert pf.model_params("google/gemma-4-12B", 16, list(reversed(pf.LORA_7))) == (total, lora_n) == \
        (11_959_730_176, 65_568_768)
    with pytest.raises(KeyError, match="no recorded LoRA count"):
        pf.model_params("google/gemma-4-12B", 16, ["q_proj", "v_proj"])
    tc = gemma4_12b_config().get_text_config()
    assert {k: getattr(tc, k) for k in pf.GEMMA4_12B} == pf.GEMMA4_12B
    job = pf.job_from_config(SECOND)
    assert (job.model_id, job.revision) == ("google/gemma-4-12B", "1a2c7729392586f5ecddae8807ee2ef741eabb9a")
    assert job.ckpt_bytes == lora_n * pf.CKPT_BYTES_PER_LORA_PARAM
    est = lora.memory_estimate(gemma4_12b_config(), total, lora_n, 1, 1024, 2, loss_chunk_tokens=1024)
    assert job.estimate_gib == est["total"] / pf.GIB and 26 < job.estimate_gib < job.limit_gib - job.headroom_gib
    unchunked = lora.memory_estimate(gemma4_12b_config(), total, lora_n, 1, 1024, 2)
    assert est["total"] == unchunked["total"]  # one 1024-token chunk is the whole micro-batch
    assert pf.MODEL_BYTES["google/gemma-4-12B"] == 23_919_549_408
    # The first job is unchanged: no chunk key, the Gemma-2 closed form.
    assert pf.model_params("google/gemma-2-2b", 16, list(pf.PROJ)) == (2_614_341_888, 20_766_720)


GOV = {"sft-gemma-4-e4b-gov": ("google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", 15_992_595_884),
       "sft-gemma-4-12b-gov": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d", 23_919_549_408)}


@pytest.mark.parametrize("job", sorted(GOV))
def test_the_gov_jobs_are_sized_by_their_recorded_counts_at_3584_tokens(job):
    """Each instruct model's recorded counts equal lora.meta_counts on its pinned config with the LoRA on the language
    model only, and the preflight's estimate is lora.py's at the job's 3584 tokens and 1024-token loss chunk, the
    figure the run prints. The config's TODO data fields are no matter here: the preflight reads the model only."""
    import lora
    from test_lora_memory import GOV_CONFIGS, WITHIN

    model_id, rev, size = GOV[job]
    path, mc_fn = GOV_CONFIGS[job]
    total, lora_n, _ = lora.meta_counts(mc_fn(), list(pf.LORA_7), 16, WITHIN)
    assert pf.model_params(model_id, 16, list(pf.LORA_7)) == (total, lora_n)
    tc = mc_fn().get_text_config()
    assert {k: getattr(tc, k) for k in pf.MODEL_CONFIGS[model_id]} == pf.MODEL_CONFIGS[model_id]
    job_ = pf.job_from_config(path)
    assert (job_.model_id, job_.revision, job_.hub_repo, job_.in_bundle) == (model_id, rev, "futuros/clara", True)
    assert job_.ckpt_bytes == lora_n * pf.CKPT_BYTES_PER_LORA_PARAM
    est = lora.memory_estimate(mc_fn(), total, lora_n, 1, 3584, 2, loss_chunk_tokens=1024)
    assert job_.estimate_gib == est["total"] / pf.GIB < job_.limit_gib - job_.headroom_gib
    assert pf.MODEL_BYTES[model_id] == size


QWEN = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")


def qwen35_9b_config():
    """Qwen/Qwen3.5-9B's config.json at c2022362 (read 2026-11-14): the text model in full, the vision tower by every
    field that sizes it."""
    from transformers import Qwen3_5Config

    text = {"attention_bias": False, "attention_dropout": 0.0, "attn_output_gate": True, "eos_token_id": 248044,
            "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu", "hidden_size": 4096,
            "intermediate_size": 12288,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
            "mlp_only_layers": [], "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
            "num_attention_heads": 16, "num_hidden_layers": 32, "num_key_value_heads": 4, "rms_norm_eps": 1e-06,
            "vocab_size": 248320, "mamba_ssm_dtype": "float32",
            "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_type": "default",
                                "rope_theta": 10000000, "partial_rotary_factor": 0.25}}
    vision = {"deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
              "in_channels": 3, "intermediate_size": 4304, "num_heads": 16, "num_position_embeddings": 2304,
              "out_hidden_size": 4096, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2}
    return Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=False)


def pinned_qwen_jobs(dst: Path) -> list[Path]:
    """Both Qwen job configs in dst/jobs with every PIN-BY-MAINTAINER value left (the eval's) replaced by a
    well-formed pin, beside lora.py and the job modules whose functions the preflight compiles."""
    jobs = dst / "jobs"
    jobs.mkdir(parents=True)
    for name in ("lora.py", "teacher_job.py", "sweep_job.py"):
        shutil.copyfile(lib.BELLA / name, dst / name)
    hexes = {"revision": "a" * 40, "sha256": "b" * 64, "dev_sha256": "c" * 64, "step": "312"}
    out = []
    for name in ("sft-qwen3-5-9b-gov.toml", "eval-qwen3-5-9b-gov.toml"):
        text = (lib.BELLA / "jobs" / name).read_text()
        text = re.sub(r'(?m)^(\w+) = "PIN-BY-MAINTAINER"$',
                      lambda m: f"{m[1]} = {hexes[m[1]]}" if m[1] == "step" else
                      f'{m[1]} = "{hexes.get(m[1], "data/gov-sft-v2/" + m[1] + ".jsonl")}"', text)
        assert not re.search(r'= "PIN-BY-MAINTAINER"', text)
        out.append(jobs / name)
        out[-1].write_text(text)
    return out


def test_the_qwen_jobs_are_sized_by_their_recorded_counts_once_pinned(tmp_path):
    """Qwen3.5-9B's recorded counts equal lora.meta_counts on its pinned config (the text model, the job's ten
    targets under model.layers); the preflight sizes the pinned SFT job at lora.py's estimate and the pinned eval as
    inference on the safetensors bytes, both under the A100 with the gate's headroom."""
    import lora

    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj",
               "down_proj"]
    total, lora_n, _ = lora.meta_counts(qwen35_9b_config(), targets, 16, "model.layers")
    assert pf.model_params(QWEN[0], 16, targets) == (total, lora_n) == (8_953_803_264, 40_108_032)
    tc = qwen35_9b_config().get_text_config()
    assert {k: getattr(tc, k) for k in pf.MODEL_CONFIGS[QWEN[0]]} == pf.MODEL_CONFIGS[QWEN[0]]
    assert pf.MODEL_BYTES[QWEN[0]] == 19_306_216_416
    sft_path, eval_path = pinned_qwen_jobs(tmp_path)
    assert lora.load_config(sft_path)["model"]["id"] == QWEN[0]  # really pinned: lora.py accepts it
    sft = pf.job_from_config(sft_path, tmp_path)
    assert (sft.model_id, sft.revision, sft.hub_repo, sft.in_bundle) == (*QWEN, "futuros/clara", True)
    assert sft.ckpt_bytes == lora_n * pf.CKPT_BYTES_PER_LORA_PARAM
    # 5,248 tokens: every gov-sft-v2 train item fits (max 5,141, data/gov-sft-v2/DATASHEET.md).
    est = lora.memory_estimate(qwen35_9b_config(), total, lora_n, 1, 5248, 2, loss_chunk_tokens=1024)
    assert sft.estimate_gib == est["total"] / pf.GIB < sft.limit_gib - sft.headroom_gib
    assert 25.1 < sft.estimate_gib < 25.2
    # At least 6 GiB left on an A100-40GB (39.4 GiB) after lora.py's gate headroom.
    assert sft.estimate_gib + 6.0 <= 39.4 - lora.GATE_HEADROOM / pf.GIB
    ev = pf.job_from_config(eval_path, tmp_path)
    assert (ev.model_id, ev.revision, ev.hub_repo, ev.in_bundle) == (*QWEN, "futuros/clara", True)
    assert ev.estimate_gib == pf.MODEL_BYTES[QWEN[0]] / pf.GIB + pf.EVAL_OVERHEAD_GIB
    assert ev.estimate_gib + ev.headroom_gib < 38.0 and ev.ckpt_bytes == pf.EVAL_CKPT_BYTES
    # The shipped SFT config sizes the same: the preflight reads [model], [lora], [train] only.
    assert pf.job_from_config(lib.BELLA / "jobs" / sft_path.name).estimate_gib == sft.estimate_gib


QWEN_4B = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
SWEEP = lib.BELLA / "jobs" / "sweep-qwen35-gov.toml"
TEACHER = lib.BELLA / "jobs" / "teacher-qwen35-27b-gov.toml"
QWEN35_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj",
                  "up_proj", "down_proj"]


def qwen35_4b_config():
    """Qwen/Qwen3.5-4B's config.json at 851bf6e8 (read 2026-11-19): the 9B's text model at hidden 2,560 and MLP
    9,216, embeddings tied (in text_config too, which AutoModelForCausalLM reads), and a smaller vision tower."""
    from transformers import Qwen3_5Config

    text = {"attention_bias": False, "attention_dropout": 0.0, "attn_output_gate": True, "eos_token_id": 248044,
            "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu", "hidden_size": 2560,
            "intermediate_size": 9216,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
            "mlp_only_layers": [], "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
            "num_attention_heads": 16, "num_hidden_layers": 32, "num_key_value_heads": 4, "rms_norm_eps": 1e-06,
            "tie_word_embeddings": True, "vocab_size": 248320, "mamba_ssm_dtype": "float32",
            "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_type": "default",
                                "rope_theta": 10000000, "partial_rotary_factor": 0.25}}
    vision = {"deepstack_visual_indexes": [], "depth": 24, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1024,
              "in_channels": 3, "intermediate_size": 4096, "num_heads": 16, "num_position_embeddings": 2304,
              "out_hidden_size": 2560, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2}
    return Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True)


JOB_CONFIGS = sorted((lib.BELLA / "jobs").glob("*.toml"))


@pytest.mark.parametrize("path", JOB_CONFIGS, ids=lambda p: p.stem)
def test_every_committed_job_config_gives_the_preflight_its_numbers(path):
    """The node refuses a job whose config the preflight cannot size (refuse:preflight-config, the sweep and the
    teacher on 2026-11-19): every jobs/*.toml gives a positive estimate under its own [memory] limit_gib (each sets
    one) and a positive checkpoint size, and its model's safetensors bytes are recorded for the disk check."""
    import tomllib

    limit = tomllib.loads(path.read_text())["memory"]["limit_gib"]
    job = pf.job_from_config(path)
    assert 0 < job.estimate_gib < job.limit_gib == limit
    assert job.ckpt_bytes > 0 and job.in_bundle
    assert pf.MODEL_BYTES[job.model_id] > 0


def test_the_sweep_and_the_teacher_are_sized_without_importing_torch():
    """sweep_job and teacher_job import torch at their top: the preflight compiles their detectors and the functions it
    sizes with alone, so the kernel stays torch-free."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import a100_check as pf; "
            "print(*(repr(pf.job_from_config(pf.Path(p)).estimate_gib) for p in sys.argv[2:]), 'torch' in sys.modules)")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(lib.BELLA), str(SWEEP), str(TEACHER)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    sweep_gib, teacher_gib, torch_loaded = r.stdout.split()
    assert torch_loaded == "False"
    assert float(sweep_gib) == pf.job_from_config(SWEEP).estimate_gib
    assert float(teacher_gib) == pf.job_from_config(TEACHER).estimate_gib


def test_the_sweep_is_sized_as_its_largest_lora_run_on_the_4b():
    """Qwen3.5-4B's recorded counts equal lora.meta_counts on its pinned config (the sweep config's 4,205,751,296 and
    30,474,240 at r = 16). Runs are sequential, so the estimate is one run's: the largest, rank-32 at the base's
    5,248 tokens (15.85 GiB, the config's own table), and the checkpoint is that run's adapter."""
    import lora
    import sweep_job

    total, lora_n, _ = lora.meta_counts(qwen35_4b_config(), QWEN35_TARGETS, 16, "model.layers")
    assert pf.model_params(QWEN_4B[0], 16, QWEN35_TARGETS) == (total, lora_n) == (4_205_751_296, 30_474_240)
    tc = qwen35_4b_config().get_text_config()
    assert {k: getattr(tc, k) for k in pf.MODEL_CONFIGS[QWEN_4B[0]]} == pf.MODEL_CONFIGS[QWEN_4B[0]]
    assert pf.MODEL_BYTES[QWEN_4B[0]] == 9_319_737_856
    assert sweep_job.is_sweep_config(SWEEP)
    cfg = sweep_job.load_config(SWEEP)
    runs = [sweep_job.knobs(cfg, row) for row in cfg["sweep"]["run"]]
    assert {k["r"] for k in runs} == {8, 16, 32} and {k["max_seq_len"] for k in runs} == {5248}
    job = pf.job_from_config(SWEEP)
    assert (job.model_id, job.revision, job.hub_repo, job.in_bundle) == (*QWEN_4B, "futuros/clara", True)
    ests = [lora.memory_estimate(qwen35_4b_config(), total, k["r"] * lora_n // 16, 1, k["max_seq_len"], 2,
                                 loss_chunk_tokens=1024)["total"] / pf.GIB for k in runs]
    assert job.estimate_gib == max(ests) and 15.85 < job.estimate_gib < 15.86
    assert job.ckpt_bytes == 2 * lora_n * pf.CKPT_BYTES_PER_LORA_PARAM
    assert job.estimate_gib + job.headroom_gib < job.limit_gib


def test_the_teacher_is_sized_as_inference_on_the_larger_of_its_two_loading_paths():
    """teacher_job.py generates only: no LoRA estimate. The loading probe picks GPTQ ([model]) or NF4 ([fallback])
    on the node after the preflight, so the estimate is the larger of teacher_job.memory_estimate's two (the
    GPTQ path's 33.40 GiB, the config's own table) and the hub and disk checks read [model]."""
    import teacher_job

    assert teacher_job.is_teacher_config(TEACHER)
    cfg = teacher_job.load_config(TEACHER)
    est = {loader: teacher_job.memory_estimate(cfg, loader)["total"] / pf.GIB for loader in teacher_job.LOADERS}
    job = pf.job_from_config(TEACHER)
    assert (job.model_id, job.revision, job.hub_repo, job.in_bundle) == \
        ("Qwen/Qwen3.5-27B-GPTQ-Int4", "8f0c09f227ae570e79617c6d9172b59df9c16081", "futuros/clara", True)
    assert job.estimate_gib == max(est.values()) == est["gptq"] and 33.40 < job.estimate_gib < 33.41
    assert job.ckpt_bytes == pf.EVAL_CKPT_BYTES
    assert job.estimate_gib + job.headroom_gib < 39.0  # FakeCuda's free A100-40GB
    assert (pf.MODEL_BYTES["Qwen/Qwen3.5-27B-GPTQ-Int4"], pf.MODEL_BYTES["Qwen/Qwen3.5-27B"]) == \
        (30_235_043_808, 55_562_872_800)
    assert pf.MODEL_CONFIGS["Qwen/Qwen3.5-27B-GPTQ-Int4"] is pf.MODEL_CONFIGS["Qwen/Qwen3.5-27B"]
    for fb in (cfg["model"], cfg["fallback"]):
        assert fb["id"] in pf.MODEL_BYTES


def test_the_teacher_and_sweep_are_found_by_their_jobs_detectors_not_their_names(tmp_path):
    """A renamed config still routes by its sections: job_from_config asks teacher_job.is_teacher_config and
    sweep_job.is_sweep_config, which read [teacher] and [sweep]."""
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    for name in ("lora.py", "teacher_job.py", "sweep_job.py"):
        shutil.copyfile(lib.BELLA / name, tmp_path / name)
    for src, dst in ((SWEEP, "a.toml"), (TEACHER, "b.toml")):
        shutil.copyfile(src, jobs / dst)
        assert pf.job_from_config(jobs / dst, tmp_path).estimate_gib == pf.job_from_config(src).estimate_gib


# -- the runner -------------------------------------------------------------------------------------------------------

def sleeper(name: str, s: float) -> pf.Check:
    def fn():
        time.sleep(s)
        return pf.Result(name, True, "")
    return pf.Check(name, fn, 1.0, pf.TIMEOUT_TAG[name])


@pytest.mark.contract
def test_a_check_past_its_timeout_refuses_with_its_tag():
    said = []
    stopped = []
    checks = [sleeper("hub", 0.0), pf.Check("ckpt-repo", lambda: time.sleep(5) or pf.Result("ckpt-repo", True, ""),
                                            0.2, "ckpt-unreachable"), sleeper("disk", 0.0)]
    t = time.monotonic()
    r = pf.run_checks(checks, said.append, total_s=10.0, on_timeout=lambda: stopped.append(1))
    assert time.monotonic() - t < 2.0 and stopped == [1]
    assert_cell_line(r, "ckpt-unreachable")
    assert "no answer within 0.2s" in r.detail
    assert [ln for ln in said if heartbeat.PROGRESS_RE.fullmatch(ln)] == [said[0], r.line()]
    assert said[0].startswith("launch: preflight hub ok (") and not any("disk" in ln for ln in said)


@pytest.mark.contract
def test_checks_past_the_total_refuse_with_preflight_timeout():
    said = []
    checks = [sleeper(n, 0.3) for n in ("image", "hub", "ckpt-repo", "pypi")]
    t = time.monotonic()
    r = pf.run_checks(checks, said.append, total_s=0.5)
    assert time.monotonic() - t < 1.5
    assert_cell_line(r, "preflight-timeout")
    assert r.check == "hub" and "0.5s budget ran out during hub" in r.detail
    assert pf.TOTAL_S <= 120 and all(0 < t <= pf.TOTAL_S for t in pf.TIMEOUT_S.values())
    assert set(pf.TIMEOUT_S) == set(pf.TIMEOUT_TAG) == set(pf.CHECKS)


@pytest.mark.contract
def test_a_passing_run_prints_one_ok_line_per_check_and_the_total():
    said = []
    assert pf.run_checks([sleeper(n, 0.0) for n in pf.CHECKS], said.append) is None
    cell = [ln for ln in said if heartbeat.PROGRESS_RE.fullmatch(ln)]
    assert [ln.split()[2] for ln in cell[:-1]] == list(pf.CHECKS)
    assert cell[-1].startswith("launch: preflight passed in ")


@pytest.mark.contract
def test_a_check_that_raises_is_named_by_its_class():
    def boom():
        raise ValueError("secret-looking text " + "hf_" + "Zz1" * 12)
    r = pf.run_checks([pf.Check("disk", boom, 1.0, "disk-space")], lambda ln: None)
    assert_cell_line(r, "disk-space")
    assert r.detail == "raised ValueError"


# -- the GPU child ----------------------------------------------------------------------------------------------------

@pytest.mark.contract
def test_the_probe_reads_one_line_per_check_and_names_a_crash_by_class(tmp_path):
    child = tmp_path / "child.py"
    child.write_text("import json, sys\n"
                     "print(json.dumps({'check': 'driver', 'ok': True, 'detail': 'driver CUDA 12.4', 'tag': ''}),"
                     " flush=True)\n"
                     "sys.stderr.write('Traceback\\n  File x\\ntorch.AcceleratorError: CUDA error: /home/u/x\\n')\n"
                     "sys.exit(1)\n")
    probe = pf.Probe([sys.executable, "-I", str(child)], {"PATH": os.environ["PATH"]})
    try:
        assert probe.next("driver").ok
        r = probe.next("gpu")
    finally:
        probe.close()
    assert_cell_line(r, "a100-cuda")
    assert r.detail == "the GPU probe exited 1 before gpu (AcceleratorError)", r.detail


@pytest.mark.contract
def test_the_gpu_probe_kills_its_whole_group_including_a_term_ignoring_grandchild(tmp_path):
    """03027d3: proc.kill() left a setsid grandchild alive; timeout and close must killpg the session."""
    marker = tmp_path / "grandchild.pid"
    child = tmp_path / "gpu_grandchild.py"
    child.write_text(
        "import json, os, signal, sys, time\n"
        f"marker = {str(marker)!r}\n"
        "g = os.fork()\n"
        "if g == 0:\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    open(marker, 'w').write(str(os.getpid()))\n"
        "    time.sleep(300)\n"
        "    os._exit(0)\n"
        "print(json.dumps({'check': 'driver', 'ok': True, 'detail': 'ok', 'tag': 'a100-driver'}), flush=True)\n"
        "time.sleep(300)\n")
    probe = pf.Probe([sys.executable, "-I", str(child)], {"PATH": os.environ["PATH"]})
    try:
        assert probe.next("driver").ok
        for _ in range(200):  # the grandchild creates the file before it writes its pid
            if marker.is_file() and marker.read_text().strip():
                break
            time.sleep(0.01)
        kid = int(marker.read_text().strip())
        assert os.path.exists(f"/proc/{kid}")
    finally:
        probe.close()
    assert not os.path.exists(f"/proc/{kid}")


def test_the_probe_cli_refuses_without_torch(tmp_path):
    """gpu-probe under an interpreter with no torch (the base, not the image venv): one JSON line, a100-driver."""
    base = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
    if subprocess.run([base, "-I", "-c", "import torch"], capture_output=True).returncode == 0:
        pytest.skip("this base interpreter has torch")
    r = subprocess.run([base, "-I", "-B", str(lib.BELLA / "a100_check.py"), "gpu-probe", "--estimate-gib", "1",
                        "--headroom-gib", "1"], capture_output=True, text=True, timeout=lib.T(60), cwd="/")
    assert r.returncode == 1 and json.loads(r.stdout)["tag"] == "a100-driver", r.stdout + r.stderr


# -- preflight(): the whole check as launch.py runs it -----------------------------------------------------------------

def image_venv(root: Path) -> Path:
    """An image venv whose bin/python links to this interpreter's base, as the node's /tmp/venv-sesion."""
    sv = root / "venv-sesion"
    (sv / "bin").mkdir(parents=True)
    base = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
    (sv / "bin" / "python").symlink_to(base)
    (sv / "pyvenv.cfg").write_text(f"home = {os.path.dirname(base)}\nversion = 3.11.17\n")
    return sv


def bundle_with(root: Path, session_venv: Path) -> Path:
    b = root / "bundle"
    for rel in ("a100_check.py", "lora.py", "teacher_job.py", "sweep_job.py", "image.toml", "sealed.py",
                "tools/verify_image.py", "redact.py", f"jobs/{CONFIG.name}"):
        (b / rel).parent.mkdir(parents=True, exist_ok=True)
        (b / rel).write_bytes((lib.BELLA / rel).read_bytes())
    text = (b / "image.toml").read_text()
    (b / "image.toml").write_text(text.replace('session_venv = "/tmp/venv-sesion"', f'session_venv = "{session_venv}"'))
    return b


def plenty_of_disk(monkeypatch) -> None:
    """check_disk as preflight calls it, on a stub statvfs with 1 TiB free: the suite's basetemp is the job tmpfs on
    the node (4 GiB, F10), so a test about the order of the checks must not read the host's free
    space. The real statvfs is test_disk_on_the_real_filesystem_of_the_path's."""
    real = pf.check_disk
    monkeypatch.setattr(pf, "check_disk", lambda needs, **kw: real(needs, **{"usage": statvfs(1 << 40), **kw}))


@pytest.mark.contract
def test_disk_on_the_real_filesystem_of_the_path(tmp_path):
    """No stub: check_disk reads os.statvfs of the path itself. The expectation comes from the same call on the same
    path; a need 1 GiB past what is free refuses, and one 256 MiB under it passes when the filesystem has that much."""
    env = {"HOME": str(tmp_path)}
    st = os.statvfs(tmp_path)
    free = st.f_bavail * st.f_frsize
    over = [pf.Need("CLARA_OUT", str(tmp_path / "out"), free + pf.GIB, "checkpoints")]
    r = pf.check_disk(over)
    assert_cell_line(r, "disk-space")
    shown = float(re.search(r"CLARA_OUT: ([0-9.]+) GiB free", r.detail).group(1))
    assert abs(shown - free / pf.GIB) < 0.25, (r.detail, free)
    room = free - pf.DISK_SLACK - 256 * 1024 * 1024
    if room > 0:
        assert pf.check_disk([pf.Need("CLARA_OUT", str(tmp_path / "out"), room, "checkpoints")]).ok
    else:  # under DISK_SLACK + 256 MiB free: even an empty need refuses, and says how little there is
        r = pf.check_disk([pf.Need("CLARA_OUT", str(tmp_path / "out"), 0, "checkpoints")])
        assert_cell_line(r, "disk-space")
    assert pf.disk_needs(env, JOB, 1, venv_built=True, cached=True)[2].path == str(tmp_path / ".cache/clara/out")


@pytest.mark.contract
def test_a_dry_run_runs_network_disk_and_image_only_and_says_so(tmp_path, monkeypatch):
    plenty_of_disk(monkeypatch)
    # image.toml's session_venv names a dir that exists nowhere, so the image check's skip line does not depend on
    # the host: on the node /tmp/venv-sesion is there .
    b = bundle_with(tmp_path, tmp_path / "no-image-venv")
    said = []
    http = FakeHttp({"api/models/futuros": 401})
    r = pf.preflight({"HOME": str(tmp_path)}, b / "jobs" / CONFIG.name, True, said.append, bundle=b, http=http,
                     run=query_answer(IMAGE))
    assert r is None, said
    cell = [ln for ln in said if heartbeat.PROGRESS_RE.fullmatch(ln)]
    assert cell[0] in (pf.SKIP_LINE.format(why="dry run"), pf.SKIP_LINE.format(why="dry run, no GPU on this host"))
    assert [ln.split()[2] for ln in cell[1:-1]] == ["image", "hub", "ckpt-repo", "pypi", "disk", "reader"], cell
    assert any("no image venv here" in ln for ln in said)


def test_a_real_run_without_a_gpu_refuses_and_a_bad_venv_python_refuses_first(tmp_path):
    """The GPU child runs under the image venv's own interpreter; here its base has no torch, so the first GPU check
    refuses (a100-driver: torch does not import). An image venv whose bin/python is missing or links out of the
    venv refuses at `image` before anything runs."""
    base = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
    if subprocess.run([base, "-I", "-c", "import torch"], capture_output=True, timeout=lib.T(120)).returncode == 0:
        pytest.skip("this interpreter's base has torch (not the operator host layout this test stands on)")
    sv = image_venv(tmp_path)
    b = bundle_with(tmp_path, sv)
    said = []
    r = pf.preflight({"HOME": str(tmp_path)}, b / "jobs" / CONFIG.name, False, said.append, bundle=b,
                     http=FakeHttp({"api/models/futuros": 401}), run=query_answer(IMAGE))
    assert r is not None and r.check == "driver" and r.tag == "a100-driver", said
    assert [ln for ln in said if heartbeat.PROGRESS_RE.fullmatch(ln)][-1] == r.line()
    (sv / "bin" / "python").unlink()
    said.clear()
    r = pf.preflight({"HOME": str(tmp_path)}, b / "jobs" / CONFIG.name, False, said.append, bundle=b, http=FakeHttp({}))
    assert_cell_line(r, "job-python-missing")
    assert said == [r.line()]
    (sv / "bin" / "python").symlink_to("/bin/sh")
    r = pf.preflight({"HOME": str(tmp_path)}, b / "jobs" / CONFIG.name, False, lambda ln: None, bundle=b,
                     http=FakeHttp({}))
    assert_cell_line(r, "job-python-link")


@pytest.mark.contract
def test_no_config_refuses_with_its_tag(tmp_path):
    r = pf.preflight({"HOME": str(tmp_path)}, None, True, lambda ln: None, http=FakeHttp({}))
    assert_cell_line(r, "preflight-config")
    r = pf.preflight({"HOME": str(tmp_path)}, tmp_path / "missing.toml", True, lambda ln: None, http=FakeHttp({}))
    assert_cell_line(r, "preflight-config")


# -- the reader probe ------------------------------------------------------------------------------
# The filter's report of a closed reader, from redact.py --probe, as preflight runs it; and two stand-ins that never
# report it: one that writes its ready line and then sleeps, one that writes nothing.
NEVER_SEES = [sys.executable, "-c", 'import os, time\nos.write(1, b"redact: probe ready\\n")\ntime.sleep(30)\n']
SILENT = [sys.executable, "-c", "import time\ntime.sleep(30)\n"]
# redact.py --probe with every way to signal a process replaced by an exit 9: probe mode must call none of them.
NO_SIGNALS = """import os, signal, sys
sys.path.insert(0, {bella!r})
import redact
def boom(*a, **k):
    os.write(2, b"signalled\\n")
    os._exit(9)
os.kill = os.killpg = signal.pthread_kill = redact.reader_gone = redact._signal = boom
sys.exit(redact.main(["--probe"]))
"""


@pytest.mark.contract
def test_the_reader_probe_sees_a_closed_pipe_and_a_closed_pty_on_this_host():
    t = time.monotonic()
    r = pf.check_reader(True)
    assert r.ok and r.tag == "", r
    assert time.monotonic() - t < pf.READER_DETECT_S
    assert re.fullmatch(r"pipe (POLLERR|EPIPE)\S* in \d+\.\d\ds; pty (POLL\S+|EIO) in \d+\.\d\ds", r.detail), r.detail
    assert re.fullmatch(r"pipe \S+ in \d+\.\d\ds", pf.check_reader(False).detail)
    said = []
    assert pf.run_checks([pf.reader_check(False)], said.append) is None
    cell = [ln for ln in said if heartbeat.PROGRESS_RE.fullmatch(ln)]
    assert re.fullmatch(r"launch: preflight reader ok \(\d+\.\ds\)", cell[0]), said
    assert pf.TIMEOUT_TAG["reader"] == "reader-probe" and pf.READER_DETECT_S <= 5


@pytest.mark.contract
def test_the_reader_probe_never_signals_anything(tmp_path):
    wrapper = tmp_path / "no_signals.py"
    wrapper.write_text(NO_SIGNALS.format(bella=str(lib.BELLA)))
    r = pf.check_reader(True, cmd=[sys.executable, "-I", "-S", "-B", str(wrapper)])
    assert r.ok, r


@pytest.mark.contract
@pytest.mark.parametrize("cmd,why", [(NEVER_SEES, "did not see its pipe reader go within 1s"),
                                     (SILENT, "wrote no ready line over a pipe within 1s")], ids=["never-sees", "silent"])
def test_a_filter_that_does_not_see_its_reader_go_refuses_with_reader_probe(cmd, why):
    t = time.monotonic()
    r = pf.check_reader(False, cmd=cmd, detect_s=1.0)
    assert time.monotonic() - t < 4
    assert_cell_line(r, "reader-probe")
    assert why in r.detail, r.detail
    assert r.line() == (f"launch: preflight reader: the filter {why}; nothing ran; stop the server "
                        "(refuse:reader-probe)")


@pytest.mark.contract
def test_the_gpu_probe_group_is_killed_even_after_the_probe_itself_exited(tmp_path):
    """153e899 skipped the group once the probe had exited: a TERM-ignoring grandchild of a probe that ended normally
    (its line printed, then exit 0) outlived close()."""
    marker = tmp_path / "grandchild.pid"
    child = tmp_path / "gpu_exits.py"
    child.write_text(
        "import json, os, signal, time\n"
        f"marker = {str(marker)!r}\n"
        "g = os.fork()\n"
        "if g == 0:\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    os.close(1)\n"
        "    open(marker, 'w').write(str(os.getpid()))\n"
        "    time.sleep(300)\n"
        "    os._exit(0)\n"
        "print(json.dumps({'check': 'driver', 'ok': True, 'detail': 'ok', 'tag': 'a100-driver'}), flush=True)\n"
        "os._exit(0)\n")
    probe = pf.Probe([sys.executable, "-I", str(child)], {"PATH": os.environ["PATH"]})
    try:
        assert probe.next("driver").ok
        for _ in range(200):
            if marker.is_file() and marker.read_text().strip():
                break
            time.sleep(0.01)
        kid = int(marker.read_text().strip())
        probe.proc.wait(timeout=lib.T(10))  # the probe itself is gone; its grandchild is not
        assert os.path.exists(f"/proc/{kid}")
    finally:
        probe.close()
    t = time.monotonic() + 5
    while os.path.exists(f"/proc/{kid}") and time.monotonic() < t:
        time.sleep(0.02)
    assert not os.path.exists(f"/proc/{kid}")


READER_ZOMBIE_SCENARIO = """
import os, sys, time
sys.path.insert(0, sys.argv[1])
import a100_check as pf
NEVER = [sys.executable, "-c", 'import os,time\\nos.write(1,b"redact: probe ready\\\\n")\\ntime.sleep(30)\\n']

def zombies_of(ppid):
    out = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            st = open(f"/proc/{name}/stat").read().rsplit(")", 1)[1].split()
            if st[0] == "Z" and st[1] == str(ppid):
                out.append(int(name))
        except OSError:
            pass
    return out
for _ in range(2):
    pf.reader_probe("pipe", cmd=NEVER, detect_s=0.25)
    time.sleep(0.05)
print(f"ZOMBIES {len(zombies_of(1))}", flush=True)
"""


def _run_under_pid1_noreap(tmp_path, scenario: str) -> str:
    import shutil

    tool = lib.BELLA / "tools" / "pid1_noreap.py"
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        lib.node_skip("bwrap", "bwrap not installed: this test needs an unprivileged user and pid namespace")
    script = tmp_path / "scenario.py"
    script.write_text(scenario)
    cmd = [bwrap, "--unshare-user", "--unshare-pid", "--as-pid-1", "--bind", "/", "/", "--dev", "/dev", "--proc",
           "/proc", "--", sys.executable, "-I", str(tool), "-I", str(script), str(lib.BELLA)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=lib.T(120))
    if r.returncode != 0 and "ZOMBIES" not in r.stdout:
        pytest.fail(f"no unprivileged user+pid namespace here (bwrap exit {r.returncode}): {r.stderr.strip()[:300]}")
    return r.stdout + r.stderr


@pytest.mark.contract
def test_reader_probe_under_pid1_noreap_leaves_at_most_one_zombie(tmp_path):
    """Two reader-deaths that time out: killpg must not pile zombies under a non-reaping PID 1."""
    text = _run_under_pid1_noreap(tmp_path, READER_ZOMBIE_SCENARIO)
    m = re.search(r"ZOMBIES (\d+)", text)
    assert m and int(m.group(1)) <= 1, text


@pytest.mark.contract
def test_the_reader_probe_runs_on_a_dry_run_on_a_host_without_a_gpu(tmp_path, monkeypatch):
    """Not a GPU check: a dry run, here without a GPU, runs it after disk; a refusal stops the preflight there."""
    plenty_of_disk(monkeypatch)
    b = bundle_with(tmp_path, tmp_path / "no-image-venv")
    said = []
    http = FakeHttp({"api/models/futuros": 401})
    real = pf.check_reader
    monkeypatch.setattr(pf, "check_reader", lambda tty, bundle=pf.HERE, *a, **k: real(tty, bundle, NEVER_SEES, 1.0),
                        raising=False)
    r = pf.preflight({"HOME": str(tmp_path)}, b / "jobs" / CONFIG.name, True, said.append, bundle=b, http=http,
                     run=query_answer(IMAGE))
    assert r is not None and r.check == "reader", said
    assert_cell_line(r, "reader-probe")
    assert said[-1] == r.line() and not any(ln.startswith("launch: preflight passed in") for ln in said)


# -- vocabulary -------------------------------------------------------------------------------------------------------

@pytest.mark.contract
def test_every_tag_and_check_is_in_the_registry():
    """Every tag a100_check can print is a heartbeat.EXIT_REASONS key with exit 5 (launch.py's preflight exit), but
    hub-unreachable, 12 (not a refusal: launch.py exits with the tag's own code), and
    the checks PROGRESS_RE names are a100_check's."""
    tree = ast.parse((lib.BELLA / "a100_check.py").read_text())
    tags = set(pf.TIMEOUT_TAG.values()) | pf.GPU_TAGS | {"preflight-timeout"} | pf.RESOLVE_TAGS
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("Result", "fail"):
            args = node.args[3:4] if node.func.id == "Result" else node.args[2:3]
            tags |= {a.value for a in args if isinstance(a, ast.Constant)}
    assert tags and all(heartbeat.EXIT_REASONS[t][0] == (12 if t == "hub-unreachable" else 5) for t in tags), \
        tags - set(heartbeat.EXIT_REASONS)
    assert heartbeat.PREFLIGHT_CHECKS == ("subreaper", pf.KERNEL_CHECK, "config", *pf.CHECKS)
    assert heartbeat.PREFLIGHT_SEQUENCE == (heartbeat.PREFLIGHT_REAPER, *heartbeat.PREFLIGHT_CHECKS)
    import re

    printable = "".join(chr(i) for i in range(32, 127))
    assert re.fullmatch(heartbeat.PREFLIGHT_REASON, pf.clean(printable * 3))
    assert pf.clean("a;b\nc") == "a?b?c"  # never a field separator or a second line


def test_the_gpu_probe_group_contract_tests_pass_under_a_pid_1_that_never_reaps(tmp_path):
    """Review of 9b8238c (grok): the in-session contract suite runs the two GPU-probe group tests in its own pytest,
    without launch.py's child subreaper. Under a PID 1 that never reaps, the probe's TERM-ignoring grandchild stayed a
    zombie of PID 1, /proc kept it, both tests failed and the gate would refuse the run. The probes now hold the
    subreaper themselves until their group is reaped."""
    import shutil

    bwrap = shutil.which("bwrap")
    if bwrap is None:
        lib.node_skip("bwrap", "bwrap not installed: this test needs an unprivileged user and pid namespace")
    here = os.path.dirname(os.path.abspath(__file__))
    bella = os.path.dirname(here)
    ids = [f"{here}/test_a100_check.py::test_the_gpu_probe_kills_its_whole_group_including_a_term_ignoring_grandchild",
           f"{here}/test_a100_check.py::test_the_gpu_probe_group_is_killed_even_after_the_probe_itself_exited"]
    cmd = [bwrap, "--unshare-user", "--unshare-pid", "--as-pid-1", "--bind", "/", "/", "--dev", "/dev", "--proc",
           "/proc", "--", sys.executable, "-I", f"{bella}/tools/pid1_noreap.py", "-m", "pytest", "-q",
           "-p", "no:cacheprovider", "--basetemp", str(tmp_path / "t"), *ids]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=lib.T(300), cwd=bella)
    assert r.returncode == 0 and "2 passed" in r.stdout, r.stdout[-3000:] + r.stderr[-2000:]


# -- job-python-link names the layout it saw (a testbed run, 2026-11-05) --------------------------------------------

def stand_in(path: Path, answer: str) -> Path:
    """A shell script standing in for an interpreter: prints `answer` for --version and nothing else."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho '{answer}'\n")
    path.chmod(0o755)
    return path


def cedia_venv(root: Path, executable: bool = True) -> tuple[Path, Path]:
    """The suspected testbed shape: home/python3 is a 3.10, the venv was made from home/python3.11."""
    home = root / "usr" / "bin"
    stand_in(home / "python3.10", "Python 3.10.12")
    stand_in(home / "python3.11", "Python 3.11.4")
    (home / "python3").symlink_to("python3.10")
    sv = root / "venv-sesion"
    (sv / "bin").mkdir(parents=True)
    (sv / "bin" / "python").symlink_to(home / "python3.11")
    cfg = f"home = {home}\ninclude-system-site-packages = false\nversion = 3.11.4\n"
    if executable:
        cfg += f"executable = {home / 'python3.11'}\ncommand = {home / 'python3.11'} -m venv {sv}\n"
    (sv / "pyvenv.cfg").write_text(cfg)
    return sv, home


def with_candidates(bundle: Path, candidates: list[str]) -> None:
    toml = bundle / "image.toml"
    toml.write_text(re.sub(r"(?m)^candidates = \[.*\]$", f"candidates = {json.dumps(candidates)}", toml.read_text()))


def test_job_python_link_names_the_layout_it_saw(tmp_path):
    """A link refusal names bin/python's realpath, pyvenv.cfg home, home/python3's realpath, executable and version,
    the kernel's Python and the candidates entry the base matched: the earlier testbed launch's line named none of them. Paths too
    long to fit whole keep their tails."""
    n = tmp_path / "n"
    sv, home = cedia_venv(n)
    (sv / "bin" / "python").unlink()
    stand_in(n / "opt" / "python3.11", "Python 3.11.4")
    (sv / "bin" / "python").symlink_to(n / "opt" / "python3.11")
    b = bundle_with(tmp_path, sv)
    with_candidates(b, ["/nonexistent/python3.11", str(home / "python3.11")])
    r = pf.preflight({"HOME": str(tmp_path)}, b / "jobs" / CONFIG.name, False, lambda ln: None, bundle=b,
                     http=FakeHttp({}))
    assert_cell_line(r, "job-python-link")
    kernel = "%d.%d.%d" % sys.version_info[:3]
    want = (r"bin/python \S*/opt/python3\.11, home \S*/bin, home/python3 \S*/python3\.10, "
            r"executable \S*/python3\.11, version 3\.11\.4, kernel " + re.escape(kernel) +
            r", candidate \S*/python3\.11")
    assert re.search(want + "$", r.detail), r.detail
    assert len(r.detail) <= 240 and re.fullmatch(heartbeat.PREFLIGHT_REASON, r.detail), r.detail


def test_job_python_link_layout_on_the_testbed_paths():
    """The suspected testbed layout fits whole: every path as the node has it."""
    cfg = {"home": "/usr/bin", "executable": "/usr/bin/python3.11", "version": "3.11.4"}
    why = pf.link_layout("/usr/bin/python3.11", "/usr/bin", cfg, "/usr/bin/python3.10", "/usr/bin/python3")
    kernel = "%d.%d.%d" % sys.version_info[:3]
    assert why == ("bin/python is not its base or a copy in the venv: bin/python /usr/bin/python3.11, home /usr/bin, "
                   "home/python3 /usr/bin/python3.10, executable /usr/bin/python3.11, version 3.11.4, "
                   f"kernel {kernel}, candidate /usr/bin/python3"), why
    assert re.fullmatch(heartbeat.PREFLIGHT_REASON, why)


def test_job_python_link_layout_fits_the_reason_with_long_paths(tmp_path):
    """Paths too long for 240 characters are cut from the left, the same way every time; the tag stays."""
    deep = tmp_path / ("d" * 60) / ("e" * 60) / ("f" * 60)
    sv, home = cedia_venv(deep, executable=False)
    (sv / "bin" / "python").unlink()
    (sv / "bin" / "python").symlink_to("/bin/sh")
    b = bundle_with(tmp_path, sv)
    lines = []
    for _ in range(2):
        r = pf.preflight({"HOME": str(tmp_path)}, b / "jobs" / CONFIG.name, False, lambda ln: None, bundle=b,
                         http=FakeHttp({}))
        assert_cell_line(r, "job-python-link")
        lines.append(r.line())
    assert lines[0] == lines[1] and len(r.detail) <= 240, r.detail
    assert re.fullmatch(heartbeat.PREFLIGHT_REASON, r.detail) and pf.clean(r.detail) == r.detail, r.detail
    assert "executable" not in r.detail and "version 3.11.4" in r.detail and "candidate none" in r.detail, r.detail
    assert "...f" in r.detail and r.detail.count("/python3.10") == 1, r.detail


def test_job_python_link_keeps_every_label_with_worst_case_paths():
    """Only path values are trimmed. Every path at PATH_MAX less one, a long version string: the
    seven labels all survive the 240-character cut and the reason is one PREFLIGHT_REASON."""
    worst = ("/" + "p" * 254) * 16
    worst = worst[:4095]
    cfg = {"home": worst, "executable": worst, "version": "3.11.4" + "9" * 4089}
    for candidate in (worst, None):
        why = pf.link_layout(worst, worst, cfg, worst, candidate)
        assert len(why) <= 240 and re.fullmatch(heartbeat.PREFLIGHT_REASON, why), why
        for label in ("bin/python", "home", "home/python3", "executable", "version", "kernel", "candidate"):
            assert re.search(rf"(?:: |, ){re.escape(label)} \S", why), (label, why)


# -- the base-interpreter rule, on every row of the shared table (tests/python_layouts.py) ----------------------------

import python_layouts as layouts  # noqa: E402


@pytest.mark.parametrize("row", layouts.ROWS, ids=layouts.ids())
def test_job_python_on_every_layout(row, tmp_path, monkeypatch):
    vi = pf.verify_image_module()
    lay = layouts.build(tmp_path, row)
    for k, v in row.env.items():
        monkeypatch.setenv(k, v)
    if row.probe_s is not None:
        monkeypatch.setattr(vi, "VERSION_PROBE_S", row.probe_s)
    python, why, tag = pf.job_python(str(lay.venv), lay.candidates, layouts.SERIES)
    if row.expect == "ok":
        assert (python, why, tag) == (str(lay.job), "", ""), why
        return
    assert python is None and tag == ("job-python-missing" if row.expect == "no-home" else "job-python-link"), why
    assert len(why) <= 240 and re.fullmatch(heartbeat.PREFLIGHT_REASON, why), why
    got = "link" if why.startswith(pf.LINK_WHY + ": ") else layouts.kind_of(why)
    assert got == row.expect, why
    if row.expect != "no-home":  # the layout follows the disagreement
        assert ", home " in why and ", kernel " in why and ", candidate " in why, why


def test_the_testbed_shape_passes_the_image_venv_check_at_preflight(tmp_path):
    """A testbed launch's suspected layout under preflight as launch.py runs it: job_python passes, so the image check goes on
    to ask the venv's interpreter for its versions (a stand-in here, so image-probe), where 3283717 stopped at
    job-python-link."""
    lay = layouts.build(tmp_path / "n", next(r for r in layouts.ROWS if r.id == "cedia-executable"))
    b = bundle_with(tmp_path, lay.venv)
    with_candidates(b, lay.candidates)
    r = pf.preflight({"HOME": str(tmp_path)}, b / "jobs" / CONFIG.name, False, lambda ln: None, bundle=b,
                     http=FakeHttp({}), run=subprocess.run)
    assert r is not None and r.check == "image" and r.tag == "image-probe", r


def test_the_version_probe_names_its_timeout():
    vi = pf.verify_image_module()
    assert vi.VERSION_PROBE_S == 5.0 and vi.PROBE_ENV == {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
    assert vi.VENV_WHY["probe-timeout"].format(s=vi.VERSION_PROBE_S) == "the base's --version did not answer in 5 s"


def test_every_refusal_lead_keeps_every_label_with_worst_case_paths():
    """The same 240-character guarantee for each disagreement's words, the longest leads the reason can carry."""
    vi = pf.verify_image_module()
    worst = (("/" + "p" * 254) * 16)[:4095]
    cfg = {"home": worst, "executable": worst, "version": "3.11.4" + "9" * 4089}
    leads = [pf.LINK_WHY] + [w.format(got="3.10.12", s=vi.VERSION_PROBE_S, rc=255) for k, w in vi.VENV_WHY.items()
                             if k != "no-home"]
    for lead in leads:
        why = pf.link_layout(worst, worst, cfg, worst, worst, lead)
        assert why.startswith(lead + ": ") and len(why) <= 240, why
        assert re.fullmatch(heartbeat.PREFLIGHT_REASON, why), why
        for label in ("bin/python", "home", "home/python3", "executable", "version", "kernel", "candidate"):
            assert re.search(rf"(?:: |, ){re.escape(label)} \S", why), (label, why)


# -- run.sh's image rule at preflight  -----------------------------------------

from test_launcher import ARGV1, JOB1, cut, no_key_path, run1_cut  # noqa: E402,F401 - cut is a fixture

A7_SHA = "ab" * 32


@pytest.mark.parametrize("rc, out, err, ok, tag, detail", [
    (0, RUN_SH_IMAGE_OK, "", True, "", ""),
    (0, RUN_SH_IMAGE_OK + f"run: image-owner: tofu uid=1001 sha256={A7_SHA} (heuristic: a non-root owner can change "
     f"it) to pin it, commit: owner_uid = 1001, accepted_sha256 entry '{A7_SHA}'\n", "", True, "",
     "image interpreter owner uid 1001, tofu (heuristic)"),
    # a testbed run: a self-ro interpreter and a venv in a single-uid user namespace; both labels in the detail.
    (0, "run: image interpreter /usr/bin/python3.11 (/usr/bin/python3.11), Python 3.11.14, resolved\n"
     f"run: image-owner: self-ro-sha256-pinned uid=1873 sha256={A7_SHA} (heuristic: immutable from inside this mount "
     "namespace; the host's platform staff can change it) to pin it, commit: owner_uid = 1873, accepted_sha256 entry "
     f"'{A7_SHA}'\nrun: image venv interpreter /tmp/venv-sesion/bin/python (/usr/bin/python3.11), userns-single-uid "
     "(heuristic: any process of this user can change it)\nrun: image checks passed; nothing else ran\n", "", True, "",
     "image interpreter owner uid 1873, self-ro-sha256-pinned (heuristic); image venv userns-single-uid (heuristic)"),
    (5, "", "run: image interpreter candidate /usr/bin/python3.11: /usr/bin/python3.11 is not root-owned (uid 1000, "
     "mode 755): owned by this user\nrun: no image interpreter candidate matches Python 3.11 (image.toml candidates) "
     "first refused /usr/bin/python3.11: /usr/bin/python3.11 is not root-owned (uid 1000, mode 755): owned by this "
     "user (refuse:image-owner)\n", False, "image-owner",
     "a node is not root-owned (uid 1000, mode 755): owned by this user, at /usr/bin/python3.11"),
    (5, "", "run: image venv interpreter /tmp/venv-sesion/bin/python: /tmp/venv-sesion is not root-owned (refuse:"
     "job-python-place)\n", False, "job-python-place",
     "a node is not root-owned, at /tmp/venv-sesion, image venv interpreter /tmp/venv-sesion/bin/python"),
    (3, "", "run: refusing: LD_PRELOAD is set (refuse:env-inherited)\n", False, "image-probe",
     "run.sh image exited 3 with no image refusal"),
])
def test_check_image_owner_takes_run_shs_line_and_tag(rc, out, err, ok, tag, detail):
    r = pf.check_image_owner(Path("/b"), "/home/u", query_answer(IMAGE, (rc, out, err)))
    assert (r.ok, r.tag, r.detail) == (ok, tag, detail), r
    assert ok or re.fullmatch(heartbeat.PREFLIGHT_REASON, pf.clean(r.detail)), r


def test_check_image_owner_runs_run_sh_image_with_a_fixed_environment():
    seen = {}

    def run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return subprocess.CompletedProcess(cmd, 0, RUN_SH_IMAGE_OK, "")

    assert pf.check_image_owner(Path("/b"), "/home/u", run).ok
    assert seen["cmd"] == ["/bin/bash", "/b/run.sh", "image"] and seen["cwd"] == "/", seen
    assert seen["env"] == {"PATH": pf.RUN_PATH, "LC_ALL": "C", "HOME": "/home/u"} and seen["timeout"] == pf.RESOLVE_S


def test_a_pin_refusal_keeps_the_pin_lines_within_the_cell_reason():
    """The longest run.sh owner refusal at the node's paths: node, owner uid, mode and both pin lines fit 240."""
    why = (f"/usr/bin/python3.11: /usr/bin/python3.11 is not root-owned (uid 1001, mode 755): image.toml owner_uid is "
           f"1002, pins that accept it: owner_uid = 1001, accepted_sha256 entry '{A7_SHA}'")
    err = f"run: no image interpreter candidate matches Python 3.11 (image.toml candidates) first refused {why} " \
          "(refuse:image-owner-pin)\n"
    r = pf.check_image_owner(Path("/b"), "/h", query_answer(IMAGE, (5, "", err)))
    want = (f"a node is not root-owned (uid 1001, mode 755): image.toml owner_uid is 1002, pins that accept it: "
            f"owner_uid = 1001, accepted_sha256 entry '{A7_SHA}', at /usr/bin/python3.11")
    assert r.tag == "image-owner-pin" and pf.clean(r.detail) == r.detail == want and len(want) <= 240, r


LONG_NODE = "/home/jovyan/" + "proyectos-del-piloto-bella-ii/" * 6 + "uv/python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11"
LONG_CAND = "/home/jovyan/" + "venv-de-la-sesion-con-un-nombre-largo/" * 3 + "bin/python3"


@pytest.mark.parametrize("cand", [LONG_NODE, LONG_CAND])
@pytest.mark.parametrize("why, tag, tail", [
    ("is not root-owned (uid 1000, mode 755): owned by this user", "image-owner", 40),
    (f"is not root-owned (uid 1001, mode 755): image.toml owner_uid is 1002, pins that accept it: owner_uid = 1001, "
     f"accepted_sha256 entry '{A7_SHA}'", "image-owner-pin", 12),
])
def test_a_path_longer_than_the_cap_is_cut_in_its_middle_never_the_reason_or_tag(cand, why, tag, tail):
    """A testbed launch's harness red: a HOME long enough that the node's path filled the 240-character reason and the cut
    took 'is not root-owned (uid N, mode M): owned by this user' with it. The why goes first; only a path's middle is
    cut, its head and file name kept, and the line still ends with the tag. The candidate's path is shown, cut, when
    there is room beside the node's; under the pin lines there is not, and only the node's is kept."""
    assert len(LONG_NODE) > 240
    err = (f"run: no image interpreter candidate matches Python 3.11 (image.toml candidates) first refused {cand}: "
           f"{LONG_NODE} {why} (refuse:{tag})\n")
    r = pf.check_image_owner(Path("/b"), "/h", query_answer(IMAGE, (5, "", err)))
    line = r.line()
    assert r.tag == tag and len(r.detail) <= 240 and pf.clean(r.detail) == r.detail, (len(r.detail), r.detail)
    assert line == f"launch: preflight image: {r.detail}; nothing ran; stop the server (refuse:{tag})", line
    assert r.detail.startswith(f"a node {why}, at /home/"), r.detail
    assert LONG_NODE[-tail:] in r.detail and "..." in r.detail, r.detail
    if cand != LONG_NODE and tag == "image-owner":
        assert ", candidate /home/" in r.detail and r.detail.endswith(cand[-12:]), r.detail
    else:
        assert ", candidate " not in r.detail, r.detail
    assert re.fullmatch(heartbeat.PREFLIGHT_REASON, r.detail), r.detail


def test_a_dry_run_preflight_never_runs_run_sh_image(tmp_path, monkeypatch):
    plenty_of_disk(monkeypatch)
    b = bundle_with(tmp_path, tmp_path / "no-image-venv")
    answer = query_answer(IMAGE, (5, "", "run: x (refuse:image-owner)\n"))
    asked = []
    r = pf.preflight({"HOME": str(tmp_path)}, b / "jobs" / CONFIG.name, True, lambda ln: None, bundle=b,
                     http=FakeHttp({"api/models/futuros": 401}),
                     run=lambda cmd, **kw: asked.append(cmd[0]) or answer(cmd, **kw))
    assert r is None and "/bin/bash" not in asked, asked


@pytest.mark.contract
def test_the_attempt_7_shape_run_sh_refuses_is_refused_at_preflight_before_any_key(cut, tmp_path, monkeypatch,
                                                                                   capsys):
    """a testbed run sealed, opened the key, then run.sh exited 5 image-owner. The same refusal now comes from the
    preflight, before key entry: the real `run.sh image` of the cut, on an image venv whose base interpreter is owned by
    the run user (uv's 3.11 here; the rule refuses that owner), exit 5 at preflight with run.sh's line and tag (naming
    the node, its owner uid and mode), and read_secrets, open_sealed, the kernel key and session_setup.sh never run.
    On a node whose base interpreter is root's, another uid's or on a read-only mount (self-ro) there is no such
    owner to refuse: a node skip there."""
    import launch

    base = os.path.realpath(sys._base_executable)
    st = os.stat(base)
    if st.st_uid != os.getuid() or os.statvfs(base).f_flag & os.ST_RDONLY:
        lib.node_skip("image-owner", f"{base}: uid {st.st_uid}, not this user's on a writable mount")
    run1_cut(cut, tmp_path, monkeypatch)
    calls: list = []
    no_key_path(monkeypatch, calls)
    real, answer = pf.preflight, query_answer(IMAGE)

    def run(cmd, **kw):  # run.sh for real; the version query as the image would answer it
        return subprocess.run(cmd, **kw) if cmd[:1] == ["/bin/bash"] else answer(cmd, **kw)

    def recorded(environ, config, dry, say, bundle=pf.HERE, **kw):
        calls.append(("preflight", dry))
        return real(environ, Path(bundle) / "jobs" / Path(config).name, dry, say, bundle=bundle,
                    http=FakeHttp({"api/models/futuros": 401}), run=run, tty=kw.get("tty", False))

    monkeypatch.setattr(pf, "preflight", recorded)
    assert launch.main(ARGV1) == launch.BLOB_EXIT == 5
    lines = capsys.readouterr().out.splitlines()
    assert calls == [("preflight", False)], calls
    refusal = next(ln for ln in lines if ln.startswith("launch: preflight image: "))
    base = os.path.realpath(sys._base_executable)
    assert refusal.endswith("; nothing ran; stop the server (refuse:image-owner)"), refusal
    assert f"is not root-owned (uid {os.getuid()}, mode " in refusal and "owned by this user" in refusal, refusal
    assert base[-40:] in refusal, (base, refusal)
    assert lines[lines.index(refusal) + 1] == f"launch: exit 5 at preflight: {heartbeat.EXIT_REASONS['image-owner'][1]}"
    assert not any(ln.startswith("launch: seal the blob") for ln in lines) and launch._SEALED["key"] is None
    assert heartbeat.cell_problem(lines) is None, lines


@pytest.mark.contract
def test_the_venv_need_is_on_the_venv_roots_filesystem(tmp_path):
    """CLARA_VENV is BELLA_VENV_ROOT/clara-<uid>/venv (/tmp on the node, a tmpfs apart
    from the network-mounted home), so its bytes are held to that filesystem's free space, the rest to HOME's as before; and the
    preflight reads whether the venv is built there."""
    uid = os.getuid()
    assert pf.disk_needs({"HOME": "/home/u"}, JOB, 1, venv_built=False, cached=True)[1] == \
        pf.Need("CLARA_VENV", f"/tmp/clara-{uid}/venv", pf.VENV_BYTES, "venv")
    root = tmp_path / "root"
    root.mkdir()
    env = {"HOME": str(tmp_path / "home"), "BELLA_VENV_ROOT": str(root)}
    needs = pf.disk_needs(env, JOB, 10 * pf.GIB, venv_built=False, cached=False)
    assert needs[1] == pf.Need("CLARA_VENV", str(root / f"clara-{uid}" / "venv"), pf.VENV_BYTES, "venv")

    def dev(p):
        return 2 if p.startswith(str(root)) else 1

    def usage(free_root):
        return lambda p: types.SimpleNamespace(f_bavail=free_root if p.startswith(str(root)) else 10 ** 15, f_frsize=1)

    assert pf.check_disk(needs, usage=usage(pf.VENV_BYTES + pf.DISK_SLACK), dev=dev).ok
    r = pf.check_disk(needs, usage=usage(pf.VENV_BYTES + pf.DISK_SLACK - 1), dev=dev)
    assert_cell_line(r, "disk-space")
    assert r.detail.startswith("CLARA_VENV: ") and "venv 0.50" in r.detail, r.detail
    text = (lib.BELLA / "a100_check.py").read_text()
    assert 'cache / "venv"' not in text and 'os.path.join(cache, "venv")' not in text
