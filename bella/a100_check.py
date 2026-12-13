"""The pre-decrypt A100 check (R3, R3+): run by launch.py before any key entry, so a node that
cannot run the job is found before anything is sealed, decrypted, built or tested.

launch.py calls preflight() on run 1 (BELLA_SEALED empty) of a real run of a cut, after the bundle line and the
venv-layout check and before the seal line; on a dry run only with --preflight (the launcher cell never passes
--dry-run; drills opt in). No token exists on the node then, so every network check is tokenless; the token-bearing
checks stay in jobs/precheck.py, right after decrypt. In order, each under its own timeout:

    image        on a real run first `run.sh image`: run.sh's own resolution and ownership rule for the image
                 interpreter and its checks of the image venv's interpreter, with no side effect; a refusal is
                 run.sh's line and tag (image-owner, image-owner-pin, image-sha256, job-python-place, ...), so an
                 image the run would refuse after the seal is refused here (check_image_owner). Then
                 the image venv's own interpreter reports every image.toml [packages] entry at its pin
                 (cryptography: sealed.py's series). One it lacks refuses (image-drift), unless image.toml lists
                 it in `optional` (the job imports it only when installed) or, while accepted_sha256 is empty,
                 in `cuda_only`: then it passes with a note line naming it. The hub stack (huggingface-hub,
                 httpx2 and their closure) is not an image pin: the session install puts the lock's in front of
                 the image, and node_check.py checks it, the hub smoke and every Requires-Dist before key entry
    hub          HEAD huggingface.co; GET /api/models/<model>/revision/<rev>?blobs=true answers 200 (N2: the
                 tokenless endpoint; resolve/<rev>/config.json is 401 on a gated repo) with the very sha pinned, a
                 full 40-hex sha in the bundle's jobs/<job>.toml. Its siblings size the model
    ckpt-repo    anonymous GET /api/models/<hub_repo>: 401 or 404 (private or absent) passes, 200 (public) refuses
    pypi         only when the session venv is not built: pypi.org/simple/peft/ and files.pythonhosted.org reachable
    disk         per filesystem: the model (unless in HF_HOME), the venv build (unless built), keep_local
                 checkpoints twice over, plus 1 GiB
    reader       reader-death detection on this kernel: `redact.py --probe`, run.sh's output
                 filter in probe mode, writes a ready line into a pipe this process reads as launch.relay reads
                 run.sh; the read end is closed and the filter must report POLLERR/EPIPE within READER_DETECT_S. With
                 a pty as launch.py's stdout (--terminal) the same again over a fresh pty. Probe mode only reports:
                 it signals no process and no group. Not a GPU check: it runs on dry runs and GPU-less hosts too
    driver       the driver's CUDA (cuDriverGetVersion) against torch's build: only a driver below the build's major
                 refuses; CUDA minor-version compatibility runs cu128 wheels on any 12.x driver (>= 525)
    gpu          torch.cuda.is_available(), compute capability >= 8.0 (sized for the A100; any other device that
                 passes is labelled `A100 substitute`, gpu_label), bf16
    gpu-memory   free device memory against lora.py's memory_estimate for the job plus headroom
    gpu-step     one synthetic bf16 forward and backward, synchronised, finite gradient

The GPU checks run in one child under the image venv's interpreter (`a100_check.py gpu-probe`, stdlib and torch
only), so no CUDA context outlives the check in the kernel. A dry run skips them and says so in one line; a real run
on a host without a GPU refuses at `gpu`. The whole check stops at the first failure and is capped at TOTAL_S. Cell
lines (heartbeat.PROGRESS_RE):

    launch: preflight <check> ok (<s>s)
    launch: preflight <check>: <reason>; nothing ran; stop the server (refuse:<tag>)

The reason is built here from fixed words, numbers, package names and versions, never a path or a child's text.
launch.py's kernel-python check (run 1, in a kernel, before the checks above) is the exception: its reason names
the kernel's sys.executable and sys.prefix and image.toml's session_venv, which the operator records
(kernel_python_problem). So is image's job-python-link refusal: it names the image venv's layout (link_layout), and
a refusal by `run.sh image`: run.sh's own words, the why first (the node's owner uid and mode, the image.toml pin
lines that would accept it), then the node and the interpreter, whose paths alone are cut in the middle to fit
(refusal_reason).
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# Run by the image interpreter with -I next to the unpacked bundle: no bytecode there.
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
GIB = 1 << 30
LINE = "launch: preflight {check}: {reason}; nothing ran; stop the server (refuse:{tag})"
OK_LINE = "launch: preflight {check} ok ({seconds:.1f}s)"
NOTE_LINE = "launch: preflight {check} note: absent, {why}: {names}"
SKIP_LINE = "launch: preflight GPU checks skipped ({why}): network, disk and image checks only"
DONE_LINE = "launch: preflight passed in {seconds:.1f}s"
GPU_CHECKS = ("driver", "gpu", "gpu-memory", "gpu-step")
CHECKS = ("image", "hub", "ckpt-repo", "pypi", "disk", "reader", *GPU_CHECKS)
# launch.py's own check before these, in a kernel only (kernel_python_problem).
KERNEL_CHECK = "kernel-python"
# Its reasons (heartbeat.KERNEL_PYTHON_WHY, the same words TESTBED.md step 0's cell prints) and the comparison it shows.
KERNEL_PYTHON_WHY = ("image.toml names no absolute session_venv", "sys.prefix is not session_venv",
                     "sys.executable is not in session_venv/bin",
                     "sys.executable resolves to another interpreter than session_venv/bin/python")
KERNEL_SEEN = "kernel python {exe} prefix {prefix}, image.toml session_venv {venv}"
PATH_CHAR_RE = re.compile(r"[A-Za-z0-9._/+@=~-]", re.ASCII)
# The whole check; well under it on an idle node (network and disk ~0.4 s here, the torch import and CUDA init
# dominate on the node, (assumed) 10-30 s).
TOTAL_S = 120.0
# Per check. driver includes the child's torch import, the slowest step.
TIMEOUT_S = {"image": 30.0, "hub": 25.0, "ckpt-repo": 15.0, "pypi": 25.0, "disk": 10.0, "reader": 15.0, "driver": 60.0,
             "gpu": 30.0,
             "gpu-memory": 15.0, "gpu-step": 30.0}
# The tag a check refuses with when it does not answer in time.
TIMEOUT_TAG = {"image": "image-probe", "hub": "hub-unreachable", "ckpt-repo": "ckpt-unreachable",
               "pypi": "pypi-unreachable", "disk": "disk-space", "reader": "reader-probe", "driver": "a100-driver",
               "gpu": "a100-cuda",
               "gpu-memory": "a100-memory", "gpu-step": "a100-step"}
HTTP_TIMEOUT_S = 10.0
# The reader probe: the ready line, then the filter's report of the closed end, each within this (run.sh's filter
# sees a closed pipe at once; 5 s is the CTO's bound).
READER_DETECT_S = 5.0
PROBE_READY = b"redact: probe ready\n"  # redact.PROBE_READY; redact.py is not imported into the kernel
PROBE_SEEN_RE = re.compile(rb"^redact: probe: reader gone seen \(((?:POLLERR|POLLHUP|POLLNVAL)(?:\|POLL[A-Z]+)*|EPIPE|EIO)\)$",
                           re.M)
HUB = "https://huggingface.co"
UA = "bella-preflight"
# google/gemma-2-2b's architecture, from the config.json of its ungated mirror unsloth/gemma-2-2b at
# 25319945f7fd83b8b903e12081777b7eef2ba993 (read 2026-11-02; google/gemma-2-2b's own is gated).
GEMMA2_2B = {"hidden_size": 2304, "intermediate_size": 9216, "num_hidden_layers": 26, "num_attention_heads": 8,
             "num_key_value_heads": 4, "head_dim": 256, "vocab_size": 256000}
# google/gemma-4-12B's text model, from its config.json at 1a2c7729392586f5ecddae8807ee2ef741eabb9a (ungated, read
# 2026-11-07): the fields memory_estimate reads.
GEMMA4_12B = {"hidden_size": 3840, "intermediate_size": 15360, "num_hidden_layers": 48, "num_attention_heads": 16,
              "vocab_size": 262144}
# google/gemma-4-E4B-it's text model, from its config.json at 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c (read
# 2026-11-08). google/gemma-4-12B-it at 43c9d014b231474fa7212dbb48a762566c2b255d has the base model's text config.
GEMMA4_E4B = {"hidden_size": 2560, "intermediate_size": 10240, "num_hidden_layers": 42, "num_attention_heads": 8,
              "vocab_size": 262144}
# Qwen/Qwen3.5-9B's text model, from its config.json at c202236235762e1c871ad0ccb60c8ee5ba337b9a (text_config, read
# 2026-11-14): 32 layers, 24 Gated DeltaNet and 8 full attention; memory_estimate reads the first five fields.
QWEN35_9B = {"hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 32, "num_attention_heads": 16,
             "vocab_size": 248320, "num_key_value_heads": 4, "head_dim": 256}
# Qwen/Qwen3.5-4B's text model, from its config.json at 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a (text_config, read
# 2026-11-19): the 9B's layer pattern at hidden 2,560, embeddings tied. The sweep's proxy (jobs/sweep-qwen35-gov.toml).
QWEN35_4B = {"hidden_size": 2560, "intermediate_size": 9216, "num_hidden_layers": 32, "num_attention_heads": 16,
             "vocab_size": 248320, "num_key_value_heads": 4, "head_dim": 256}
# Qwen/Qwen3.5-27B's text model, the same in its config.json at fc05daec18b0a78c049392ed2e771dde82bdf654 and in
# Qwen/Qwen3.5-27B-GPTQ-Int4's at 8f0c09f227ae570e79617c6d9172b59df9c16081 (text_config, read 2026-11-19): 64 layers,
# 48 Gated DeltaNet and 16 full attention. The teacher's two loading paths (jobs/teacher-qwen35-27b-gov.toml); inference
# only, so no recorded LoRA counts.
QWEN35_27B = {"hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 64, "num_attention_heads": 24,
              "vocab_size": 248320, "num_key_value_heads": 4, "head_dim": 256}
MODEL_CONFIGS = {"google/gemma-2-2b": GEMMA2_2B, "google/gemma-4-12B": GEMMA4_12B,
                 "google/gemma-4-E4B-it": GEMMA4_E4B, "google/gemma-4-12B-it": GEMMA4_12B,
                 "Qwen/Qwen3.5-9B": QWEN35_9B, "Qwen/Qwen3.5-4B": QWEN35_4B,
                 "Qwen/Qwen3.5-27B": QWEN35_27B, "Qwen/Qwen3.5-27B-GPTQ-Int4": QWEN35_27B}
# Models whose counts have no closed form here (Gemma 4: shared-KV global layers of their own head size, the vision
# and audio embedders or towers): total parameters and LoRA parameters per unit of rank on a target set, both counted
# by lora.meta_counts on a meta-device model of the pinned config (tests/test_a100_check.py checks them against it).
# The -it jobs target the language model only ([lora] target_within): the towers' own projections are not counted.
# Qwen3.5 (Gated DeltaNet in 24 of its 32 layers): the text model only, which AutoModelForCausalLM loads; LORA_QWEN35
# adds the linear-attention mixers' in_proj_qkv, in_proj_z and out_proj to LORA_7 (jobs/sft-qwen3-5-9b-gov.toml).
LORA_7 = ("down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj")
LORA_QWEN35 = tuple(sorted(LORA_7 + ("in_proj_qkv", "in_proj_z", "out_proj")))
RECORDED_PARAMS = {"google/gemma-4-12B": (11_959_730_176, {LORA_7: 4_098_048}),
                   "google/gemma-4-E4B-it": (7_941_100_832, {LORA_7: 2_180_096}),
                   "google/gemma-4-12B-it": (11_959_730_176, {LORA_7: 4_098_048}),
                   "Qwen/Qwen3.5-9B": (8_953_803_264, {LORA_QWEN35: 2_506_752}),
                   "Qwen/Qwen3.5-4B": (4_205_751_296, {LORA_QWEN35: 1_904_640})}
# The safetensors bytes of a model at its pinned revision, for when the hub's siblings carry no sizes: the sum the
# tokenless revision endpoint gave for c5ebcd40d208 (?blobs=true, read from the operator host 2026-11-02). The hub's own figure
# wins when it answers.
MODEL_BYTES = {"google/gemma-2-2b": 10_457_400_944,
               "google/gemma-4-12B": 23_919_549_408,  # its one model.safetensors at 1a2c7729 (?blobs=true, 2026-11-07)
               # each one model.safetensors at its pin (?blobs=true, 2026-11-08)
               "google/gemma-4-E4B-it": 15_992_595_884,
               "google/gemma-4-12B-it": 23_919_549_408,
               # model.safetensors.index.json's total_size at c2022362 (2026-11-14): the tensors of the four shards,
               # vision tower and MTP head included; the shard files are 94,464 B more (their headers)
               "Qwen/Qwen3.5-9B": 19_306_216_416,
               # total_size at each pin (2026-11-19): 851bf6e8, two shards; 8f0c09f2 and fc05daec, eleven each
               "Qwen/Qwen3.5-4B": 9_319_737_856,
               "Qwen/Qwen3.5-27B-GPTQ-Int4": 30_235_043_808,
               "Qwen/Qwen3.5-27B": 55_562_872_800}
# The session venv build: the locked wheels (peft, trl, highspy, pyrage, jsonschema, jinja2, pytest, ...), downloaded to CLARA_TMP and
# installed into CLARA_VENV, both under ~/.cache/clara. (assumed) generous; install.py passes --no-cache-dir.
VENV_BYTES = 512 << 20
# One encrypted checkpoint per LoRA parameter: the fp32 adapter weight and both fp32 AdamW moments.
CKPT_BYTES_PER_LORA_PARAM = 12
DISK_SLACK = 1 * GIB
# CUDA minor-version compatibility: a cuXY wheel runs on any driver of major X from this branch on.
MIN_DRIVER_BRANCH = {12: "525", 13: "580"}
GPU_TAGS = {"a100-driver", "a100-cuda", "a100-device", "a100-memory", "a100-step"}
IMAGE_NAMES = ("torch", "transformers", "accelerate", "datasets", "numpy", "cryptography", "safetensors", "tokenizers")
REASON_RE = re.compile(r"[A-Za-z0-9 .,:='+*~<>%()/@_-]{1,240}", re.ASCII)
VERSION_RE = re.compile(r"[A-Za-z0-9.+!*_-]{1,40}", re.ASCII)
RUN_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# Passed to the GPU child as the kernel has them: device lists and the driver's library path.
GPU_ENV = ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "CUDA_VERSION", "CUBLAS_WORKSPACE_CONFIG")


def clean(text: str) -> str:
    """A reason as the cell may show it: the admitted characters only, cut to fit."""
    out = "".join(c if REASON_RE.fullmatch(c) else "?" for c in text)[:240]
    return out or "?"


def version(v) -> str:
    return v if isinstance(v, str) and VERSION_RE.fullmatch(v) else "?"


@dataclass
class Result:
    check: str
    ok: bool
    detail: str
    tag: str = ""
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    def line(self) -> str:
        if self.ok:
            return OK_LINE.format(check=self.check, seconds=self.seconds)
        return LINE.format(check=self.check, reason=clean(self.detail), tag=self.tag)


@dataclass
class Job:
    model_id: str
    revision: str
    hub_repo: str
    limit_gib: float
    estimate_gib: float          # lora.py's start-of-run estimate (memory_estimate), until a peak is measured
    ckpt_bytes: int              # projected bytes of one encrypted checkpoint
    headroom_gib: float = 4.0    # CUDA context, allocator fragmentation, the estimate's own error (assumed)
    keep_local: int = 2
    in_bundle: bool = True       # the config is a jobs/<job>.toml of the bundle (BUNDLE.json hashes it)


@dataclass
class Http:
    """Tokenless requests: a User-Agent and nothing else, whatever HF_TOKEN or a netrc holds. `opener` is
    urllib's (tests pass one with a recording handler)."""
    timeout: float = HTTP_TIMEOUT_S
    opener: object = None
    log: list = field(default_factory=list)

    def fetch(self, url: str, method: str = "GET", limit: int = 4 << 20) -> tuple[int, bytes]:
        """(status, body); an HTTP error status is returned, any other failure raises OSError."""
        opener = self.opener or urllib.request.build_opener()
        req = urllib.request.Request(url, method=method, headers={"User-Agent": UA})
        try:
            with opener.open(req, timeout=self.timeout) as r:
                code, body = r.status, (r.read(limit) if method == "GET" else b"")
        except urllib.error.HTTPError as e:
            code, body = e.code, b""
        self.log.append((method, url, code))
        return code, body

    def status(self, url: str, method: str = "GET") -> int:
        return self.fetch(url, method)[0]


# -- checks ----------------------------------------------------------------------------------------------------------

def cuda_driver_version() -> int:
    """cuDriverGetVersion (1000 * major + 10 * minor) from libcuda; needs no cuInit. OSError when it is not there."""
    import ctypes

    v = ctypes.c_int()
    if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(v)) != 0 or v.value <= 0:
        raise OSError("cuDriverGetVersion failed")
    return v.value


def check_driver(torch, driver: Callable[[], int] = cuda_driver_version) -> Result:
    """First of the GPU checks: a driver too old for torch's CUDA build would otherwise show as is_available() False.
    Only a driver below the build's major refuses; within the major, is_available() and gpu-step decide."""
    build = getattr(getattr(torch, "version", None), "cuda", None)
    m = re.fullmatch(r"(\d+)\.(\d+)", str(build))
    if not m:
        return Result("driver", False, f"torch {version(getattr(torch, '__version__', ''))} has no CUDA build",
                      "a100-driver")
    try:
        drv = int(driver())
    except OSError as e:
        return Result("driver", False, f"libcuda.so.1 gave no driver version ({type(e).__name__})", "a100-driver")
    major, minor = drv // 1000, drv % 1000 // 10
    bmaj, bmin = int(m.group(1)), int(m.group(2))
    if major < bmaj:
        branch = MIN_DRIVER_BRANCH.get(bmaj, "?")
        return Result("driver", False, f"driver supports CUDA {major}.{minor}, torch is built for CUDA {bmaj}.{bmin}: "
                                       f"minor-version compatibility needs a {bmaj}.x driver (>= {branch})",
                      "a100-driver")
    compat = " (minor-version compatibility)" if (major, minor) < (bmaj, bmin) else ""
    return Result("driver", True, f"driver CUDA {major}.{minor}, torch build {bmaj}.{bmin}{compat}")


A100, SUBSTITUTE = "A100", "A100 substitute"


def gpu_label(name: str | None, cap) -> str | None:
    """The one rule for what a run may call its device: `A100` only for an A100-named device
    of capability 8.0; any other device that passed check_gpu is an `A100 substitute`, so its timings never read as
    A100 numbers. None without a device."""
    if not name:
        return None
    try:
        exact = tuple(int(x) for x in cap) == (8, 0)
    except (TypeError, ValueError):
        exact = False
    return A100 if "A100" in str(name) and exact else SUBSTITUTE


def gpu_identity(name: str | None, cap) -> dict:
    """gpu, gpu_capability ("8.9") and gpu_label, as receipts and reports record them; nulls for what was not seen."""
    try:
        c = f"{int(cap[0])}.{int(cap[1])}"
    except (TypeError, ValueError, IndexError):
        c = None
    return {"gpu": name or None, "gpu_capability": c, "gpu_label": gpu_label(name, cap)}


def check_gpu(torch) -> Result:
    if not torch.cuda.is_available():
        return Result("gpu", False, "torch.cuda.is_available() is False", "a100-cuda")
    name = clean(str(torch.cuda.get_device_name(0)))
    cap = tuple(torch.cuda.get_device_capability(0))
    # Sized for the A100 (8.0); any capability >= 8.0 with bf16 runs the same bf16 kernels, and memory is checked
    # apart. Only a substitute's detail carries its label, so the A100's stays byte for byte what it was.
    if cap < (8, 0):
        return Result("gpu", False, f"{name}, compute capability {cap[0]}.{cap[1]}: needs compute capability >= 8.0",
                      "a100-device")
    if not torch.cuda.is_bf16_supported():
        return Result("gpu", False, "bf16 not supported", "a100-device")
    label = "" if gpu_label(name, cap) == A100 else f", {SUBSTITUTE}"
    return Result("gpu", True, f"{name}, capability {cap[0]}.{cap[1]}, bf16{label}")


def check_memory(torch, estimate_gib: float, headroom_gib: float) -> Result:
    free, total = torch.cuda.mem_get_info(0)
    need = (estimate_gib + headroom_gib) * GIB
    if free < need:
        return Result("gpu-memory", False, f"{free / GIB:.1f} GiB free of {total / GIB:.1f}, need {need / GIB:.1f} "
                                           f"(estimate {estimate_gib:.1f} + headroom {headroom_gib:.1f})",
                      "a100-memory")
    return Result("gpu-memory", True, f"{free / GIB:.1f} GiB free, need {need / GIB:.1f}")


def check_step(torch) -> Result:
    """One forward and backward of a small bf16 MLP on the GPU: kernels for this architecture load and run."""
    try:
        g = torch.Generator(device="cuda").manual_seed(0)
        w = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16, generator=g, requires_grad=True)
        x = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16, generator=g)
        loss = torch.nn.functional.gelu(x @ w).float().pow(2).mean()
        loss.backward()
        torch.cuda.synchronize()
        ok = bool(torch.isfinite(w.grad).all())
    except Exception as e:  # noqa: BLE001 - the reason is the class only
        return Result("gpu-step", False, f"synthetic step raised {type(e).__name__}", "a100-step")
    finally:
        torch.cuda.empty_cache()
    if not ok:
        return Result("gpu-step", False, "synthetic step gave a non-finite gradient", "a100-step")
    return Result("gpu-step", True, "bf16 4096x4096 forward and backward")


def model_bytes_from(body: bytes) -> int | None:
    """The sum of the *.safetensors sibling sizes in a revision answer, or None when it carries none."""
    try:
        sib = json.loads(body).get("siblings") or []
        sizes = [s.get("size") for s in sib if str(s.get("rfilename", "")).endswith(".safetensors")]
    except (ValueError, AttributeError):
        return None
    if not sizes or not all(isinstance(n, int) and n > 0 for n in sizes):
        return None
    return sum(sizes)


SHA40_RE = re.compile(r"[0-9a-f]{40}", re.ASCII)


def check_hub(http: Http, job: Job, ctx: dict | None = None) -> Result:
    # The pin is the bundle's: a full commit sha in a jobs/<job>.toml BUNDLE.json hashes, the very sha the tokenless
    # revision endpoint resolves it to. A branch name or a short sha could move under the run; refused before any key.
    if not job.in_bundle:
        return Result("hub", False, "the job config is not a jobs/<job>.toml of this bundle", "revision-unpinned")
    if not (isinstance(job.revision, str) and SHA40_RE.fullmatch(job.revision)):
        return Result("hub", False, f"the pinned revision of {job.model_id} is not a full 40-hex commit sha",
                      "revision-unpinned")
    try:
        root = http.status(HUB, "HEAD")
        meta, body = http.fetch(f"{HUB}/api/models/{job.model_id}/revision/{job.revision}?blobs=true")
    except OSError as e:
        return Result("hub", False, f"huggingface.co not reachable ({type(e).__name__})", "hub-unreachable")
    if root >= 500 or root in (0, 403):
        return Result("hub", False, f"huggingface.co answered {root}", "hub-unreachable")
    if meta == 404:
        return Result("hub", False, f"{job.model_id} has no revision {job.revision[:12]}", "gated-404")
    if meta != 200:
        return Result("hub", False, f"public metadata of {job.model_id} answered {meta}", "hub-unreachable")
    try:
        got = json.loads(body).get("sha")
    except (ValueError, AttributeError):
        got = None
    if got != job.revision:
        shown = got[:12] if isinstance(got, str) and SHA40_RE.fullmatch(got) else "no commit sha"
        return Result("hub", False, f"the hub resolves {job.model_id}@{job.revision[:12]} to {shown}",
                      "revision-mismatch")
    size = model_bytes_from(body)
    if ctx is not None and size is not None:
        ctx["model_bytes"] = (size, "hub")
    return Result("hub", True, f"huggingface.co {root}, {job.model_id}@{job.revision[:12]} metadata 200")


def check_ckpt_repo(http: Http, job: Job) -> Result:
    try:
        code = http.status(f"{HUB}/api/models/{job.hub_repo}")
    except OSError as e:
        return Result("ckpt-repo", False, f"not reachable ({type(e).__name__})", "ckpt-unreachable")
    if code == 200:
        return Result("ckpt-repo", False, f"{job.hub_repo} is readable without a token: it is public", "ckpt-public")
    if code in (401, 404):
        return Result("ckpt-repo", True, f"anonymous read {code} (private or absent, precheck checks it with the "
                                         "token after decrypt)")
    return Result("ckpt-repo", False, f"anonymous read answered {code}", "ckpt-unreachable")


def check_pypi(http: Http, venv_built: bool) -> Result:
    if venv_built:
        return Result("pypi", True, "session venv already built; not checked")
    try:
        a = http.status("https://pypi.org/simple/peft/", "HEAD")
        b = http.status("https://files.pythonhosted.org/", "HEAD")
    except OSError as e:
        return Result("pypi", False, f"not reachable ({type(e).__name__})", "pypi-unreachable")
    if a != 200 or b >= 500:
        return Result("pypi", False, f"pypi.org {a}, files.pythonhosted.org {b}", "pypi-unreachable")
    return Result("pypi", True, f"pypi.org {a}, files.pythonhosted.org {b}")


@dataclass
class Need:
    """Bytes a run will write under one path, named by its variable (the cell names variables, never paths)."""
    var: str
    path: str
    bytes: int
    what: str


def existing(p: str) -> str:
    while not os.path.exists(p):
        p = os.path.dirname(p) or "/"
    return p


def check_disk(needs: list[Need], usage=os.statvfs, dev=lambda p: os.stat(p).st_dev) -> Result:
    """Per filesystem: what every path on it will hold, plus DISK_SLACK, against its free bytes. HF_HOME and
    CLARA_OUT default to ~/.cache/clara (the network-mounted home on the node); CLARA_VENV is on /tmp's tmpfs there."""
    groups: dict[int, list[Need]] = collections.defaultdict(list)
    for n in needs:
        groups[dev(existing(n.path))].append(n)
    worst = None
    for items in groups.values():
        st = usage(existing(items[0].path))
        free = st.f_bavail * st.f_frsize
        need = sum(n.bytes for n in items) + DISK_SLACK
        names = ", ".join(dict.fromkeys(n.var for n in items))
        parts = ", ".join(f"{n.what} {n.bytes / GIB:.2f}" for n in items if n.bytes)
        if free < need:
            return Result("disk", False, f"{names}: {free / GIB:.2f} GiB free, need {need / GIB:.2f} "
                                         f"({parts + ', ' if parts else ''}slack {DISK_SLACK / GIB:.0f})", "disk-space")
        if worst is None or free - need < worst[0]:
            worst = (free - need, names, free, need)
    _, names, free, need = worst
    return Result("disk", True, f"{names}: {free / GIB:.1f} GiB free, need {need / GIB:.2f}")


# The probes' grandchildren must come back to this process to be reaped. launch.py holds PR_SET_CHILD_SUBREAPER
# around the preflight; anything else that runs a probe (the in-session contract suite's own pytest, a CLI run) takes
# it here, from before the probe starts until its group is reaped, so a PID 1 that never reaps cannot keep them. A
# count covers overlapping probes; the flag is restored only if it was off.
PR_SET_CHILD_SUBREAPER, PR_GET_CHILD_SUBREAPER = 36, 37
_SUBREAPER = {"held": 0, "prev": None}


def _subreaper_prctl(op: int, flag: int = 0) -> int | None:
    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if op == PR_GET_CHILD_SUBREAPER:
            v = ctypes.c_int(0)
            return v.value if libc.prctl(op, ctypes.byref(v), 0, 0, 0) == 0 else None
        return 0 if libc.prctl(op, flag, 0, 0, 0) == 0 else None
    except (OSError, AttributeError):
        return None


def _hold_subreaper() -> None:
    if _SUBREAPER["held"] == 0:
        _SUBREAPER["prev"] = _subreaper_prctl(PR_GET_CHILD_SUBREAPER)
        if _SUBREAPER["prev"] == 0:
            _subreaper_prctl(PR_SET_CHILD_SUBREAPER, 1)
    _SUBREAPER["held"] += 1


def _release_subreaper() -> None:
    _SUBREAPER["held"] -= 1
    if _SUBREAPER["held"] == 0 and _SUBREAPER["prev"] == 0:
        _subreaper_prctl(PR_SET_CHILD_SUBREAPER, 0)


def start_probe(*args, **kw) -> subprocess.Popen:
    """subprocess.Popen in its own session, with the subreaper held until stop_process_group has reaped its group."""
    _hold_subreaper()
    try:
        proc = subprocess.Popen(*args, start_new_session=True, **kw)
    except BaseException:
        _release_subreaper()
        raise
    proc.subreaper_held = True
    return proc


def stop_process_group(proc: subprocess.Popen | None, settle_s: float = 5.0) -> None:
    """SIGKILL the probe's whole session (start_new_session) and wait until it is empty, whether or not the probe
    itself has already exited: a lone proc.kill() left grandchildren, and so did skipping the group once the leader had
    exited (a TERM-ignoring grandchild outlived a probe that ended normally). The orphans are this process's to reap as
    launch.py's child subreaper; bounded by settle_s."""
    if proc is None:
        return
    try:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        deadline = time.monotonic() + settle_s
        while time.monotonic() < deadline:
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return
            try:
                while os.waitpid(-proc.pid, os.WNOHANG)[0]:
                    pass
            except ChildProcessError:
                pass
            time.sleep(0.02)
    finally:
        if getattr(proc, "subreaper_held", False):
            proc.subreaper_held = False
            _release_subreaper()


def reader_probe(transport: str, bundle: Path = HERE, cmd: list[str] | None = None,
                 detect_s: float = READER_DETECT_S) -> Result:
    """One probe of reader-death detection over a `transport` ("pipe" or "pty") this process reads, then closes."""
    import pty
    import select

    cmd = cmd or [sys.executable, "-I", "-S", "-B", "-u", str(bundle / "redact.py"), "--probe"]

    def fail(why: str) -> Result:
        return Result("reader", False, why, TIMEOUT_TAG["reader"])

    fds: dict[str, int | None] = dict(zip(("in_r", "in_w"), os.pipe()))
    fds.update(zip(("rd", "wr"), pty.openpty() if transport == "pty" else os.pipe()))

    def close(*names: str) -> None:
        for n in names:
            if fds[n] is not None:
                os.close(fds[n])
                fds[n] = None

    proc = None
    try:
        # stdin held open (never written): the filter must not end at EOF before the reader goes.
        proc = start_probe(cmd, stdin=fds["in_r"], stdout=fds["wr"], stderr=subprocess.PIPE,
                           env={"PATH": RUN_PATH, "LC_ALL": "C"}, close_fds=True)
        close("in_r", "wr")
        got, end = b"", time.monotonic() + detect_s
        while PROBE_READY not in got.replace(b"\r\n", b"\n"):
            left = end - time.monotonic()
            if left <= 0 or not select.select([fds["rd"]], [], [], left)[0]:
                return fail(f"the filter wrote no ready line over a {transport} within {detect_s:g}s")
            try:
                chunk = os.read(fds["rd"], 4096)
            except OSError:
                chunk = b""
            if not chunk:
                return fail(f"the filter's {transport} closed before its ready line")
            got += chunk
        close("rd")  # the reader is gone, as when the kernel dies
        t0 = time.monotonic()
        try:
            _, err = proc.communicate(timeout=detect_s)
        except subprocess.TimeoutExpired:
            return fail(f"the filter did not see its {transport} reader go within {detect_s:g}s")
        seen = PROBE_SEEN_RE.search(err or b"")
        if proc.returncode != 0 or seen is None:
            return fail(f"the filter over a {transport} exited {proc.returncode} without seeing its reader go")
        how = seen.group(1).decode().replace("|", "+")
        return Result("reader", True, f"{transport} {how} in {time.monotonic() - t0:.2f}s")
    finally:
        close("in_r", "in_w", "rd", "wr")
        stop_process_group(proc)


def check_reader(tty: bool, bundle: Path = HERE, cmd: list[str] | None = None,
                 detect_s: float = READER_DETECT_S) -> Result:
    """Over a pipe, and over a pty too when launch.py's own stdout is one (--terminal)."""
    seen = []
    for transport in ("pipe", "pty") if tty else ("pipe",):
        r = reader_probe(transport, bundle, cmd, detect_s)
        if not r.ok:
            return r
        seen.append(r.detail)
    return Result("reader", True, "; ".join(seen))


def reader_check(tty: bool, bundle: Path = HERE) -> "Check":
    return Check("reader", lambda: check_reader(tty, bundle), TIMEOUT_S["reader"], TIMEOUT_TAG["reader"])


ABSENT_OPTIONAL = "imported only when installed"
ABSENT_CUDA = "cuda_only, first use"
NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}", re.ASCII)


def image_pins(toml: Path) -> dict[str, str]:
    """image.toml's [packages] pins, and cryptography at sealed.py's series when image.toml does not list it (the
    sealed paste opens on the image's cryptography)."""
    pkgs = tomllib.loads(toml.read_text()).get("packages") or {}
    pins = {n: v for n, v in pkgs.items() if isinstance(v, str)}
    if "cryptography" not in pins:
        import sealed

        pins["cryptography"] = sealed.CRYPTOGRAPHY_SERIES + "*"
    return pins


def image_absent_ok(toml: Path) -> dict[str, str]:
    """{name: why} for the [packages] entries that may be absent from the image: `optional` ones, and `cuda_only` ones
    while accepted_sha256 is empty (verify_image.package_problems' rule)."""
    cfg = tomllib.loads(toml.read_text())
    out = {n: ABSENT_OPTIONAL for n in cfg.get("optional") or [] if isinstance(n, str)}
    if not cfg.get("accepted_sha256"):
        out.update({n: ABSENT_CUDA for n in cfg.get("cuda_only") or [] if isinstance(n, str) and n not in out})
    return out


# run.sh's image refusal tags (its image_tag, the image.toml and job interpreter checks): every one exit 5.
RESOLVE_TAGS = frozenset({"image-toml", "image-relative", "image-missing", "image-none", "image-owner",
                          "image-overflowuid", "image-writable", "image-under-home", "image-not-elf", "image-version",
                          "image-symlinks", "image-other", "image-owner-pin", "image-sha256", "job-python-missing",
                          "job-python-link", "job-python-place"})
RESOLVE_S = 15.0
RUN_SH_REFUSAL = re.compile(r"run: (.*) \(refuse:([a-z0-9-]+)\)")
RUN_SH_OWNER = re.compile(r"run: image-owner: (tofu|owner-pinned|sha256-pinned|pinned|self-ro(?:-owner-pinned|"
                          r"-sha256-pinned|-pinned)?) uid=(\d+) sha256=([0-9a-f]{64})")
RUN_SH_VENV_SINGLE = re.compile(r"^run: image venv interpreter .*, userns-single-uid \(heuristic: [^)]*\)$", re.M)


def check_image_owner(bundle: Path, home: str, run=subprocess.run, timeout: float = RESOLVE_S) -> Result:
    """`run.sh image` in the bundle: the interpreter a real run would resolve, held to run.sh's own ownership rule
    (root, or one non-root owner under image.toml's owner_uid and accepted_sha256), and the image venv's interpreter
    to its checks; nothing else runs. Its refusal line and tag are the cell's reason (its "first refused" clause when it
    tried candidates); a non-root owner it admitted is named in the detail with its label."""
    try:
        r = run(["/bin/bash", str(bundle / "run.sh"), "image"], capture_output=True, text=True, timeout=timeout,
                env={"PATH": RUN_PATH, "LC_ALL": "C", "HOME": home}, cwd="/")
    except (OSError, subprocess.TimeoutExpired) as e:
        return Result("image", False, f"run.sh image did not answer ({type(e).__name__})", "image-probe")
    if r.returncode == 0:
        m = RUN_SH_OWNER.search(r.stdout or "")
        detail = [f"image interpreter owner uid {m.group(2)}, {m.group(1)} (heuristic)"] if m else []
        if RUN_SH_VENV_SINGLE.search(r.stdout or ""):
            detail.append("image venv userns-single-uid (heuristic)")
        return Result("image", True, "; ".join(detail))
    for line in reversed((r.stderr or "").splitlines()):
        if (m := RUN_SH_REFUSAL.fullmatch(line)) and m.group(2) in RESOLVE_TAGS:
            return Result("image", False, refusal_reason(m.group(1)), m.group(2))
    return Result("image", False, f"run.sh image exited {r.returncode} with no image refusal", "image-probe")


# run.sh's refusal subjects (resolve: "first refused <candidate>: <why>"; a recorded path; the image venv's python),
# each with the role its path is shown under.
REFUSAL_LEADS = (("no image interpreter candidate matches ", " first refused ", "candidate"),
                 ("image venv interpreter ", "image venv interpreter ", "image venv interpreter"),
                 ("image interpreter ", "image interpreter ", "interpreter"))
NODE_KEEP, NAME_KEEP = 40, 24  # the least of the refused node's path, and of the interpreter's when both are shown


def mid_cut(path: str, room: int) -> str:
    """PATH cut in the middle to ROOM characters: the head and the longer tail (the file name) kept."""
    if len(path) <= room:
        return path
    keep = max(room - 3, 2)
    tail = keep * 2 // 3
    return f"{path[:keep - tail]}...{path[len(path) - tail:]}"


def refusal_reason(text: str, cap: int = 240) -> str:
    """run.sh's image refusal as the cell's reason: the why first (owner uid, mode, the pin lines), then the node at
    fault and the interpreter named, so the cell's cap (clean: 240) cuts the middle of a path, never the why; the
    interpreter's path goes before the node's does. A shape it does not know is returned as run.sh wrote it, its
    "first refused" clause only."""
    for lead, sep, role in REFUSAL_LEADS:
        if text.startswith(lead) and sep in text:
            rest = text.split(sep, 1)[1]
            break
    else:
        return text
    name, colon, why = rest.partition(": ")
    if not (colon and name.startswith("/")):
        return text.split(" first refused ", 1)[-1]
    node = ""
    if why.startswith("/"):
        cut = min((i for i in (why.find(" is "), why.find(": ")) if i > 0), default=-1)
        if cut > 0:
            node, why = why[:cut], why[cut + 1:] if why[cut] == " " else why[cut + 2:]
    body = f"a node {why}" if why.startswith("is ") else why
    shown = [(", at ", node)] if node else []
    if name != node:
        shown.append((f", {role} ", name))
    room = cap - len(body) - sum(len(k) for k, _ in shown)
    if sum(len(p) for _, p in shown) > room:
        if len(shown) == 2 and room - NAME_KEEP < NODE_KEEP:
            room += len(shown.pop()[0])
        if len(shown) == 2:
            second = min(len(shown[1][1]), max(NAME_KEEP, room - len(shown[0][1])))
            shown = [(shown[0][0], mid_cut(shown[0][1], room - second)), (shown[1][0], mid_cut(shown[1][1], second))]
        else:
            shown = [(shown[0][0], mid_cut(shown[0][1], room))]
    return body + "".join(k + p for k, p in shown)


def check_image(python: str, pins: dict[str, str], run=subprocess.run, dry: bool = False,
                timeout: float = TIMEOUT_S["image"], absent_ok: dict[str, str] | None = None) -> Result:
    """The versions the image venv's interpreter imports (verify_image.QUERY: importlib.metadata only, no import of
    torch) against `pins`. An absent package in `absent_ok` is a note line, any other drift. On a dry run drift is
    named but not refused: the operator host env is not the image."""
    sys.path.insert(0, str(HERE / "tools"))
    try:
        import verify_image
    finally:
        sys.path.remove(str(HERE / "tools"))
    try:
        r = run([python, "-I", "-B", "-c", verify_image.QUERY, json.dumps(list(pins))], capture_output=True, text=True,
                timeout=timeout, env={"PATH": RUN_PATH, "LC_ALL": "C"}, cwd="/")
        got = json.loads(r.stdout)["packages"] if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError) as e:
        return Result("image", False, f"the image venv's interpreter did not report its versions ({type(e).__name__})",
                      "image-probe")
    if not isinstance(got, dict):
        return Result("image", False, f"the image venv's interpreter exited {r.returncode} reporting its versions",
                      "image-probe")
    absent_ok = absent_ok or {}
    drift, absent = [], collections.defaultdict(list)
    for name, pin in pins.items():
        v = (got.get(name) or {}).get("version")
        if v is None and name in absent_ok:
            absent[absent_ok[name]].append(name if NAME_RE.fullmatch(name) else "?")
        elif not verify_image.version_matches(pin, v):
            drift.append(f"{name} {version(v) if v else 'missing'} (image.toml {version(pin)})")
    if drift and not dry:
        return Result("image", False, "drift: " + ", ".join(drift), "image-drift")
    notes = [NOTE_LINE.format(check="image", why=why, names=", ".join(sorted(names)))
             for why, names in sorted(absent.items())]
    shown = [n for n in pins if n in IMAGE_NAMES]
    seen = ", ".join(f"{n} {version((got.get(n) or {}).get('version'))}" for n in shown)
    if len(pins) > len(shown):
        seen += f"; {len(pins) - len(shown) - sum(map(len, absent.values()))} more at their pins"
    return Result("image", True, (f"dry run, drift not refused: {', '.join(drift)}. " if drift else "") + seen,
                  notes=notes)


# -- the GPU child ---------------------------------------------------------------------------------------------------

def gpu_probe(torch, estimate_gib: float, headroom_gib: float, out=sys.stdout,
              driver: Callable[[], int] = cuda_driver_version) -> int:
    """GPU_CHECKS in order, one JSON line each as it finishes, stopping at the first failure."""
    for fn in (lambda: check_driver(torch, driver), lambda: check_gpu(torch),
               lambda: check_memory(torch, estimate_gib, headroom_gib), lambda: check_step(torch)):
        r = fn()
        print(json.dumps({"check": r.check, "ok": r.ok, "detail": r.detail, "tag": r.tag}), file=out, flush=True)
        if not r.ok:
            return 1
    return 0


class Probe:
    """The parent's side of gpu-probe: started on the first GPU check, one line read per check."""

    def __init__(self, cmd: list[str], env: dict) -> None:
        self.cmd, self.env = cmd, env
        self.proc: subprocess.Popen | None = None
        self.err: collections.deque[str] = collections.deque(maxlen=20)

    def _drain(self) -> None:
        for ln in self.proc.stderr:
            self.err.append(ln.rstrip("\n"))

    def next(self, check: str) -> Result:
        if self.proc is None:
            try:
                self.proc = start_probe(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                        env=self.env, cwd="/")
            except OSError as e:
                return Result(check, False, f"the GPU probe did not start ({type(e).__name__})", TIMEOUT_TAG[check])
            threading.Thread(target=self._drain, daemon=True).start()
        line = self.proc.stdout.readline()
        if not line:
            # Its stdout ended: give it a moment to exit with its own code before the group is killed.
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            rc = self.proc.returncode
            stop_process_group(self.proc)
            rc = rc if rc is not None else (self.proc.returncode if self.proc.returncode is not None else 1)
            # The child's own text stays out of the cell: only the exception class it printed last.
            names = [m.group(1) for ln in self.err
                     for m in [re.match(r"^(?:[A-Za-z_][\w]*\.)*([A-Za-z_]\w*(?:Error|Exception)):", ln)] if m]
            why = f" ({names[-1]})" if names else ""
            return Result(check, False, f"the GPU probe exited {rc} before {check}{why}", TIMEOUT_TAG[check])
        try:
            d = json.loads(line)
            if d.get("check") != check or not isinstance(d.get("ok"), bool):
                raise ValueError
        except (ValueError, AttributeError):
            return Result(check, False, f"the GPU probe answered out of order before {check}", TIMEOUT_TAG[check])
        if d["ok"]:
            return Result(check, True, str(d.get("detail", "")))
        tag = d.get("tag") if d.get("tag") in GPU_TAGS else TIMEOUT_TAG[check]
        return Result(check, False, str(d.get("detail", "")), tag)

    def close(self) -> None:
        stop_process_group(self.proc)


# -- the runner ------------------------------------------------------------------------------------------------------

@dataclass
class Check:
    name: str
    fn: Callable[[], Result]
    timeout_s: float
    tag: str


def run_checks(checks: list[Check], say: Callable[[str], None], total_s: float = TOTAL_S,
               on_timeout: Callable[[], None] = lambda: None) -> Result | None:
    """Each check in a thread under min(its timeout, what is left of total_s), in order; the first failure is
    printed and returned. A check that overruns its own timeout refuses with its tag, one cut short by the total with
    preflight-timeout; `on_timeout` then stops whatever it was waiting on (the GPU child)."""
    t0 = time.monotonic()
    for c in checks:
        left = total_s - (time.monotonic() - t0)
        box: dict = {}

        def call(c=c, box=box) -> None:
            try:
                box["r"] = c.fn()
            except Exception as e:  # noqa: BLE001 - named by its class, never its text
                box["r"] = Result(c.name, False, f"raised {type(e).__name__}", c.tag)

        s = time.monotonic()
        th = threading.Thread(target=call, daemon=True)
        th.start()
        th.join(max(0.0, min(c.timeout_s, left)))
        if th.is_alive():
            on_timeout()
            if c.timeout_s <= left:
                r = Result(c.name, False, f"no answer within {c.timeout_s:g}s", c.tag)
            else:
                r = Result(c.name, False, f"the preflight's {total_s:g}s budget ran out during {c.name}",
                           "preflight-timeout")
        else:
            r = box["r"]
        r.seconds = time.monotonic() - s
        if r.ok and r.detail:
            say(f"launch: preflight {r.check}: {clean(r.detail)}")
        for n in r.notes:
            say(n)
        say(r.line())
        if not r.ok:
            return r
    say(DONE_LINE.format(seconds=time.monotonic() - t0))
    return None


# -- the job and the node --------------------------------------------------------------------------------------------

PROJ = {"q_proj": lambda c: (c["hidden_size"], c["num_attention_heads"] * c["head_dim"]),
        "k_proj": lambda c: (c["hidden_size"], c["num_key_value_heads"] * c["head_dim"]),
        "v_proj": lambda c: (c["hidden_size"], c["num_key_value_heads"] * c["head_dim"]),
        "o_proj": lambda c: (c["num_attention_heads"] * c["head_dim"], c["hidden_size"]),
        "gate_proj": lambda c: (c["hidden_size"], c["intermediate_size"]),
        "up_proj": lambda c: (c["hidden_size"], c["intermediate_size"]),
        "down_proj": lambda c: (c["intermediate_size"], c["hidden_size"])}


def gemma2_params(cfg: dict, r: int, targets: list[str]) -> tuple[int, int]:
    """(total, LoRA) parameter counts of a Gemma-2 (tied embeddings; four RMSNorms per layer and a final one) with
    rank-r adapters on `targets`: each adapter is r x (in + out)."""
    h, layers = cfg["hidden_size"], cfg["num_hidden_layers"]
    per_layer = sum(i * o for i, o in (f(cfg) for f in PROJ.values())) + 4 * h
    total = cfg["vocab_size"] * h + layers * per_layer + h
    lora = layers * sum(r * sum(PROJ[m](cfg)) for m in targets)
    return total, lora


def model_params(model_id: str, r: int, targets: list[str]) -> tuple[int, int]:
    """(total, LoRA) parameter counts: recorded for RECORDED_PARAMS models (a target set not recorded refuses), else
    the Gemma-2 closed form."""
    if model_id not in RECORDED_PARAMS:
        return gemma2_params(MODEL_CONFIGS[model_id], r, targets)
    total, per_rank = RECORDED_PARAMS[model_id]
    key = tuple(sorted(targets))
    if key not in per_rank:
        raise KeyError(f"{model_id}: no recorded LoRA count for targets {list(key)}")
    return total, r * per_rank[key]


def memory_estimate_fn(lora_py: Path):
    """lora.py's own memory_estimate, compiled alone: lora.py imports torch at its top, which the kernel must not."""
    tree = ast.parse(lora_py.read_text(), filename=str(lora_py))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "memory_estimate")
    ns: dict = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(lora_py), "exec"), ns)  # noqa: S102 - our own file
    return ns["memory_estimate"]


# fidelity_job.py's module constants its estimate reads, by name: evaluated from their literal assignments (plain
# arithmetic on numbers, dicts and lists), as the function itself is compiled alone.
FIDELITY_CONSTANTS = ("GIB", "MODEL_SHAPES", "ATTN_BYTES", "HEAD_VOCAB", "HEAD_POS", "BF16_POS", "ROW_BYTES")


def fidelity_estimate(path: Path, bundle: Path = HERE) -> float:
    """A fidelity job's GPU estimate in GiB: fidelity_job.memory_estimate's total at [fidelity] max_tokens and its
    widths, with that file's MODEL_SHAPES and chunk constants, compiled alone (fidelity_job imports torch)."""
    src = bundle / "fidelity_job.py"
    tree = ast.parse(src.read_text(), filename=str(src))
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "memory_estimate")
            or (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in FIDELITY_CONSTANTS)]
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(src), "exec"), ns)  # noqa: S102 - our own file
    c = tomllib.loads(Path(path).read_text())
    f = c["fidelity"]
    est = ns["memory_estimate"](ns["MODEL_SHAPES"][c["model"]["id"]], f["max_tokens"], f["reply_tokens"],
                                [w for w, _ in f["widths"]], ns["ATTN_BYTES"], ns["HEAD_VOCAB"], ns["HEAD_POS"],
                                ns["BF16_POS"], ns["ROW_BYTES"])
    return est["total"] / GIB


# An eval job's GPU estimate (eval_job.py: inference, greedy, one conversation at a time): its bf16 weights, which for
# the -it models include the vision and audio towers (MODEL_BYTES), plus this much for the KV cache of a 6-turn
# conversation, activations and the allocator. (assumed) not measured; the job's record holds no peak until its
# first chunk.
EVAL_OVERHEAD_GIB = 4.0
# An eval job's progress parts and transcripts: text rows, far under a LoRA checkpoint. (assumed) generous.
EVAL_CKPT_BYTES = 64 << 20


def compiled_alone(src: Path, names: tuple[str, ...]) -> dict:
    """The named functions and module constants of one of our job modules, compiled without the rest: those modules
    import torch at their top, which the kernel must not. Constants are taken from their literal assignments."""
    tree = ast.parse(src.read_text(), filename=str(src))
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in names)]
    missing = set(names) - {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in keep}
    if missing:
        raise KeyError(f"{src.name} defines no {sorted(missing)}")
    ns: dict = {"Path": Path, "tomllib": tomllib}
    import __future__

    code = compile(ast.Module(body=keep, type_ignores=[]), str(src), "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, ns)  # noqa: S102 - our own file
    return ns


def lora_estimate(c: dict, bundle: Path, r: int, max_seq_len: int) -> tuple[float, int]:
    """(GiB, LoRA parameters) of one LoRA run of config c at rank r and max_seq_len: lora.py's memory_estimate."""
    model_cfg = MODEL_CONFIGS[c["model"]["id"]]
    total, lora_n = model_params(c["model"]["id"], r, c["lora"]["target_modules"])
    weight_bytes = 2 if c["model"].get("dtype", "bfloat16") in ("bfloat16", "float16") else 4
    est = memory_estimate_fn(bundle / "lora.py")(argparse.Namespace(**model_cfg), total, lora_n,
                                                 c["train"]["micro_batch"], max_seq_len, weight_bytes,
                                                 c["train"].get("loss_chunk_tokens"))
    return est["total"] / GIB, lora_n


def job_from_config(path: Path, bundle: Path = HERE) -> Job:
    c = tomllib.loads(Path(path).read_text())
    bundle = Path(bundle)
    if compiled_alone(bundle / "teacher_job.py", ("is_teacher_config",))["is_teacher_config"](path):
        # teacher_job.py generates only, as an eval does. The loading probe picks [model] (GPTQ) or [fallback] (NF4)
        # on the node, after this check: the estimate is the larger of teacher_job.memory_estimate's two, each the
        # path's weight_bytes plus its KV cache, Gated DeltaNet state, prefill activations and context at
        # max_context_tokens, the figure the job itself gates on. The hub and disk checks read [model], path 1.
        ns = compiled_alone(bundle / "teacher_job.py", ("GIB", "LOADERS", "model_table", "memory_estimate"))
        est = max(ns["memory_estimate"](c, loader)["total"] for loader in ns["LOADERS"])
        return Job(model_id=c["model"]["id"], revision=c["model"]["revision"], hub_repo=c["checkpoint"]["hub_repo"],
                   limit_gib=c["memory"]["limit_gib"], estimate_gib=est / GIB,
                   ckpt_bytes=EVAL_CKPT_BYTES, keep_local=c["checkpoint"].get("keep_local", 2),
                   in_bundle=Path(path).resolve().parent == (bundle / "jobs").resolve())
    if compiled_alone(bundle / "sweep_job.py", ("is_sweep_config",))["is_sweep_config"](path):
        # sweep_job.py trains one LoRA run at a time on the proxy model, each with its row's knobs over the base
        # (sweep_job.knobs), then scores it with the adapter: the largest run's training estimate bounds the job.
        ns = compiled_alone(bundle / "sweep_job.py", ("KNOBS", "knobs"))
        runs = [ns["knobs"](c, row) for row in c["sweep"]["run"]]
        if not runs:
            raise ValueError("a sweep with no [[sweep.run]]")
        sized = [lora_estimate(c, bundle, k["r"], k["max_seq_len"]) for k in runs]
        return Job(model_id=c["model"]["id"], revision=c["model"]["revision"], hub_repo=c["checkpoint"]["hub_repo"],
                   limit_gib=c["memory"]["limit_gib"], estimate_gib=max(g for g, _ in sized),
                   ckpt_bytes=max(n for _, n in sized) * CKPT_BYTES_PER_LORA_PARAM,
                   keep_local=c["checkpoint"].get("keep_local", 2),
                   in_bundle=Path(path).resolve().parent == (bundle / "jobs").resolve())
    if isinstance(c.get("fidelity"), dict):
        # fidelity_job.py: the base model in bf16, then its integer models; parts and rows are text, as an eval's.
        return Job(model_id=c["model"]["id"], revision=c["model"]["revision"], hub_repo=c["checkpoint"]["hub_repo"],
                   limit_gib=c["memory"]["limit_gib"], estimate_gib=fidelity_estimate(path, bundle),
                   ckpt_bytes=EVAL_CKPT_BYTES, keep_local=c["checkpoint"].get("keep_local", 2),
                   in_bundle=Path(path).resolve().parent == (Path(bundle) / "jobs").resolve())
    if isinstance(c.get("eval"), dict):
        weights = MODEL_BYTES[c["model"]["id"]]
        return Job(model_id=c["model"]["id"], revision=c["model"]["revision"], hub_repo=c["checkpoint"]["hub_repo"],
                   limit_gib=c["memory"]["limit_gib"], estimate_gib=weights / GIB + EVAL_OVERHEAD_GIB,
                   ckpt_bytes=EVAL_CKPT_BYTES, keep_local=c["checkpoint"].get("keep_local", 2),
                   in_bundle=Path(path).resolve().parent == (Path(bundle) / "jobs").resolve())
    est, lora_n = lora_estimate(c, bundle, c["lora"]["r"], c["train"]["max_seq_len"])
    return Job(model_id=c["model"]["id"], revision=c["model"]["revision"], hub_repo=c["checkpoint"]["hub_repo"],
               limit_gib=c["memory"]["limit_gib"], estimate_gib=est,
               ckpt_bytes=lora_n * CKPT_BYTES_PER_LORA_PARAM, keep_local=c["checkpoint"].get("keep_local", 2),
               in_bundle=Path(path).resolve().parent == (Path(bundle) / "jobs").resolve())


def kernel_python_problem(session_venv: str | None, executable: str, prefix: str) -> str | None:
    """Why an interpreter (sys.executable, sys.prefix) is not image.toml's session_venv's, or None. TESTBED.md step 0
    types the same rule (tests/test_kernel_python.py runs both on one table). A venv's bin/python is a symlink to its
    base (pyvenv.cfg home) or a copy, so the executable's realpath alone cannot say "in the venv": the prefix must be
    the venv (pyvenv.cfg next to the executable sets it), the executable must be named in the venv's bin/, and it must
    resolve to what the venv's bin/python resolves to or to a file inside the venv. Paths compare by realpath."""
    r = os.path.realpath
    sv = session_venv or ""
    if not os.path.isabs(sv):
        return KERNEL_PYTHON_WHY[0]
    if not prefix or r(prefix) != r(sv):
        return KERNEL_PYTHON_WHY[1]
    if not executable or not os.path.isabs(executable) or r(os.path.dirname(executable)) != os.path.join(r(sv), "bin"):
        return KERNEL_PYTHON_WHY[2]
    real = r(executable)
    if real != r(os.path.join(sv, "bin", "python")) and not real.startswith(r(sv) + "/"):
        return KERNEL_PYTHON_WHY[3]
    return None


def clean_path(p: str) -> str:
    """A path as kernel-python's line may show it: path characters only (any other is ?), cut to 240."""
    return "".join(c if PATH_CHAR_RE.fullmatch(c) else "?" for c in p)[:240] or "?"


def kernel_seen(executable: str, prefix: str, session_venv: str | None) -> str:
    return KERNEL_SEEN.format(exe=clean_path(executable), prefix=clean_path(prefix), venv=clean_path(session_venv or ""))


def fit_paths(paths: list[str], budget: int) -> list[str]:
    """Each path cut from the left ("..." + its tail) so that together they fit `budget`: the shortest keep as much as
    an equal share allows and leave the rest to the longer ones. Deterministic: the same paths give the same text."""
    out = list(paths)
    if sum(map(len, paths)) <= budget:
        return out
    left = max(budget, 0)
    order = sorted(range(len(paths)), key=lambda i: (len(paths[i]), i))
    for k, i in enumerate(order):
        share = left // (len(paths) - k)
        p = paths[i]
        # Never past the share, so the labels and words around the paths always fit.
        out[i] = p if len(p) <= share else "..." + p[len(p) - share + 3:] if share > 3 else "." * share
        left -= len(out[i])
    return out


LINK_WHY = "bin/python is not its base or a copy in the venv"


def link_layout(job_real: str, home: str, cfg: dict[str, str], py3_real: str, candidate: str | None,
                lead: str = LINK_WHY) -> str:
    """The job-python-link reason with the layout it saw: bin/python's realpath, pyvenv.cfg home, home/python3's
    realpath, pyvenv.cfg executable and version when present, the kernel's Python and the candidates entry the base
    matched. Inside PREFLIGHT_REASON's charset and 240 characters: paths are cut by fit_paths, never the words."""
    labels = ["bin/python", "home", "home/python3"] + (["executable"] if "executable" in cfg else [])
    paths = [job_real, home, py3_real] + ([cfg["executable"]] if "executable" in cfg else [])
    if candidate is not None:
        paths.append(candidate)
    # Path characters only, uncut: fit_paths keeps the tail, where the file name is.
    paths = ["".join(c if PATH_CHAR_RE.fullmatch(c) else "?" for c in p) or "?" for p in paths]
    tail = (f", version {clean_path(cfg['version'])[:24]}" if "version" in cfg else "") + \
        f", kernel {'%d.%d.%d' % sys.version_info[:3]}"

    def text(ps: list[str]) -> str:
        shown = ", ".join(f"{label} {p}" for label, p in zip(labels, ps))
        return f"{lead}: {shown}{tail}, candidate {ps[len(labels)] if candidate is not None else 'none'}"

    return text(fit_paths(paths, 240 - len(text([""] * len(paths)))))


def verify_image_module():
    sys.path.insert(0, str(HERE / "tools"))
    try:
        import verify_image
    finally:
        sys.path.remove(str(HERE / "tools"))
    return verify_image


def job_python(session_venv: str | None, candidates=(), series: str = "") \
        -> tuple[str | None, str, str]:
    """(image.toml's session_venv/bin/python, "", "") when it is the venv's base interpreter, as a link or a
    byte-identical copy inside the venv; else (None, why, tag). The base is verify_image.venv_base's (pyvenv.cfg
    executable, else home/python<version>, else home/python3; in home, admitted, reporting that version), the rule
    run.sh holds the same interpreter to before node_check (F8). Every refusal past pyvenv.cfg's home names the layout
    (link_layout)."""
    sv = session_venv or ""
    if not os.path.isabs(sv) or os.path.realpath(sv) != os.path.normpath(sv):
        return None, "image.toml's session_venv is not an absolute path that is its own realpath", "job-python-place"
    job = os.path.join(sv, "bin", "python")
    if not os.path.isfile(job) or not os.access(job, os.X_OK):
        return None, "the image venv has no bin/python", "job-python-missing"
    vi = verify_image_module()
    vb = vi.venv_base(sv, series, candidates)
    if vb.kind == "no-home":
        return None, vb.why, "job-python-missing"
    real = os.path.realpath(job)
    shown = {k: v for k, v in (("executable", vb.executable), ("version", vb.version)) if v is not None}

    def refuse(lead: str) -> tuple[None, str, str]:
        return None, link_layout(real, vb.home, shown, vb.py3_real, vb.candidate, lead), "job-python-link"

    if vb.kind:
        return refuse(vb.why)
    if real != vb.real:
        inside = real.startswith(os.path.normpath(sv) + "/")
        try:
            same = inside and Path(real).read_bytes() == Path(vb.real).read_bytes()
        except OSError:
            same = False
        if not same:
            return refuse(LINK_WHY)
    if vi.base_version_problem(vb).kind:
        return refuse(vb.why)
    return job, "", ""


def model_cached(hf_home: Path, job: Job) -> bool:
    snap = hf_home / "hub" / f"models--{job.model_id.replace('/', '--')}" / "snapshots" / job.revision
    return snap.is_dir() and any(snap.glob("*.safetensors"))


def disk_needs(environ: dict, job: Job, model_bytes: int, venv_built: bool, cached: bool) -> list[Need]:
    """What a run writes, by env.sh's variables and defaults (CLARA_VENV is never inherited on a real run: it is
    BELLA_VENV_ROOT/clara-<uid>/venv, on local disk, so its bytes count against that filesystem, the rest against
    the home's)."""
    import runlock

    cache = os.path.join(environ.get("HOME", "/"), ".cache", "clara")
    return [Need("HF_HOME", environ.get("HF_HOME") or os.path.join(cache, "hf"), 0 if cached else model_bytes,
                 "model"),
            Need("CLARA_VENV", str(runlock.session_venv(environ)), 0 if venv_built else VENV_BYTES, "venv"),
            Need("CLARA_OUT", environ.get("CLARA_OUT") or os.path.join(cache, "out"),
                 2 * job.keep_local * job.ckpt_bytes, "checkpoints")]


def gpu_present() -> bool:
    return os.path.exists("/dev/nvidiactl") or os.path.exists("/dev/nvidia0")


def preflight(environ: dict, config: Path | None, dry: bool, say: Callable[[str], None], bundle: Path = HERE,
              http: Http | None = None, run=subprocess.run, total_s: float = TOTAL_S, tty: bool = False) -> Result | None:
    """Every check for this launch, in order; None when all pass, else the failing Result (its line printed)."""
    def fail(check: str, why: str, tag: str) -> Result:
        r = Result(check, False, why, tag)
        say(r.line())
        return r

    try:
        job = job_from_config(config, bundle) if config is not None else None
    except (OSError, KeyError, TypeError, ValueError, StopIteration, SyntaxError) as e:
        return fail("config", f"the job config does not give the preflight its numbers ({type(e).__name__})",
                    "preflight-config")
    if job is None:
        return fail("config", "no job config (--config or jobs/BELLA_JOB.toml)", "preflight-config")
    toml = bundle / "image.toml"
    try:
        pins = image_pins(toml)
        absent_ok = image_absent_ok(toml)
        image_cfg = tomllib.loads(toml.read_text())
        session_venv = image_cfg.get("session_venv")
    except (OSError, ValueError, ImportError) as e:
        return fail("image", f"image.toml unreadable ({type(e).__name__})", "image-probe")
    series = ".".join(str(image_cfg.get("version") or "").split(".")[:2])
    python, why, tag = job_python(session_venv, image_cfg.get("candidates") or (), series)
    if python is None:
        if not dry:
            return fail("image", why, tag)
        say(f"launch: preflight image: dry run, no image venv here ({why}); this interpreter stands in")
        python = sys.executable
    import runlock

    cache = Path(environ.get("HOME", "/")) / ".cache" / "clara"
    venv_built = os.access(runlock.session_venv(environ) / "bin" / "python", os.X_OK)
    hf_home = Path(environ.get("HF_HOME") or cache / "hf")
    http = http or Http()
    ctx: dict = {}

    def disk() -> Result:
        size = ctx.get("model_bytes", (MODEL_BYTES.get(job.model_id, 0), "recorded"))[0]
        return check_disk(disk_needs(environ, job, size, venv_built, model_cached(hf_home, job)))

    def image() -> Result:
        # A dry run of run.sh resolves no image interpreter, so neither does its preflight.
        owner = None if dry else check_image_owner(bundle, environ.get("HOME", "/"), run)
        if owner is not None and not owner.ok:
            return owner
        r = check_image(python, pins, run, dry, absent_ok=absent_ok)
        if r.ok and owner is not None and owner.detail:
            r.detail = f"{owner.detail}. {r.detail}"
        return r

    checks = [Check("image", image, TIMEOUT_S["image"], TIMEOUT_TAG["image"]),
              Check("hub", lambda: check_hub(http, job, ctx), TIMEOUT_S["hub"], TIMEOUT_TAG["hub"]),
              Check("ckpt-repo", lambda: check_ckpt_repo(http, job), TIMEOUT_S["ckpt-repo"], TIMEOUT_TAG["ckpt-repo"]),
              Check("pypi", lambda: check_pypi(http, venv_built), TIMEOUT_S["pypi"], TIMEOUT_TAG["pypi"]),
              Check("disk", disk, TIMEOUT_S["disk"], TIMEOUT_TAG["disk"]),
              reader_check(tty, bundle)]
    probe = None
    if dry:
        say(SKIP_LINE.format(why="dry run" if gpu_present() else "dry run, no GPU on this host"))
    else:
        env = {"PATH": RUN_PATH, "HOME": environ.get("HOME", "/"), "LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1",
               **{k: environ[k] for k in GPU_ENV if k in environ}}
        probe = Probe([python, "-I", "-B", str(bundle / "a100_check.py"), "gpu-probe", "--estimate-gib",
                       f"{job.estimate_gib:.3f}", "--headroom-gib", f"{job.headroom_gib:.3f}"], env)
        checks += [Check(n, lambda n=n: probe.next(n), TIMEOUT_S[n], TIMEOUT_TAG[n]) for n in GPU_CHECKS]
    try:
        return run_checks(checks, say, total_s, on_timeout=probe.close if probe else lambda: None)
    finally:
        if probe is not None:
            probe.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gpu-probe", help="the GPU checks, one JSON line each (launch.py runs this as a child)")
    g.add_argument("--estimate-gib", type=float, required=True)
    g.add_argument("--headroom-gib", type=float, required=True)
    args = ap.parse_args(argv)
    try:
        import torch
    except ImportError as e:
        print(json.dumps({"check": "driver", "ok": False, "detail": f"torch does not import ({type(e).__name__})",
                          "tag": "a100-driver"}), flush=True)
        return 1
    return gpu_probe(torch, args.estimate_gib, args.headroom_gib)


if __name__ == "__main__":
    sys.exit(main())
