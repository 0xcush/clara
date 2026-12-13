import shutil
import socket
import sys
from pathlib import Path

import pytest

from clara_evals.build import DEFAULT_SEED, build, exchangeable_mask
from clara_evals.snapshot import Snapshot, mask_document

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = FIXTURES / "manifest.json"
ITEMS = FIXTURES / "items.jsonl"
MASK = FIXTURES / "mask.json"


def pytest_report_header(config):
    return [f"sys.version: {sys.version}"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise RuntimeError("tests must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="session")
def raw_snap():
    return Snapshot(MANIFEST)


@pytest.fixture(scope="session")
def mask_doc(raw_snap):
    # Same sizes as `make fixture`: main slice per_cell=2, parallel subset per_fact=2.
    cells, meta = exchangeable_mask(raw_snap, DEFAULT_SEED, per_cell=2, per_fact=2)
    return mask_document(DEFAULT_SEED, cells, mode="exchangeable", **meta)


@pytest.fixture(scope="session")
def snap(raw_snap, mask_doc):
    return raw_snap.masked(mask_doc["cells"])


@pytest.fixture(scope="session")
def items(snap):
    return build(snap, per_cell=2)


@pytest.fixture
def fixture_copy(tmp_path):
    dst = tmp_path / "fixtures"
    shutil.copytree(FIXTURES, dst)
    return dst


# --- agent harness -------------------------------------------------------------------------------------------------
# Training's committed fixture snapshot (5 countries, 8 WB series and V-Dem, 2014-2021), built the way training's own
# tests build it; the bench fixture above serves the bench item source.
TRAIN_FIXTURES = Path(__file__).resolve().parents[2] / "training" / "tests" / "fixtures"
TRAIN_MANIFEST = TRAIN_FIXTURES / "manifest.json"
TRAIN_VDEM = TRAIN_FIXTURES / "vdem" / "manifest.json"
TRAIN_TEMPLATES = TRAIN_FIXTURES / "gemma4-it"
TRAIN_SEED = 7


@pytest.fixture(scope="session")
def gov_out(tmp_path_factory):
    from clara_train.build import build
    out = tmp_path_factory.mktemp("gov-build")
    build(TRAIN_MANIFEST, out, seed=TRAIN_SEED, n_train=80, n_dev=30, vdem_manifest=TRAIN_VDEM)
    return out


@pytest.fixture(scope="session")
def gov_env():
    from agent.env import Env
    return Env.training(TRAIN_MANIFEST, TRAIN_SEED, TRAIN_VDEM)


@pytest.fixture(scope="session")
def gov_items(gov_out):
    from agent.items import load
    from clara_train.build import SPLITS
    return {name: load(gov_out / f"{name}.jsonl")[1] for name in SPLITS}


@pytest.fixture(scope="session")
def bench_env():
    from agent.env import Env
    return Env.bench(MANIFEST, MASK)


@pytest.fixture(scope="session")
def bench_items(bench_env):
    from agent.items import load
    return load(ITEMS, bench_env.system)[1]


@pytest.fixture(scope="session")
def gov_paths():
    return {"manifest": TRAIN_MANIFEST, "vdem": TRAIN_VDEM, "templates": TRAIN_TEMPLATES, "seed": TRAIN_SEED}
