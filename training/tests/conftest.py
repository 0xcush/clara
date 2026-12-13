import json
import socket
import sys
from pathlib import Path

import pytest

from clara_train.build import build
from clara_train.data import GovSnapshot
from clara_train.leak import BenchGuard
from clara_train.tools import schemas

HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures"
MANIFEST = FIXTURES / "manifest.json"
VDEM_MANIFEST = FIXTURES / "vdem" / "manifest.json"
# The evals lane's committed fixture bench (4 countries, 3 series, 2017-2021), rebuilt the way `make fixture` does.
BENCH_MANIFEST = HERE.parent.parent / "evals" / "tests" / "fixtures" / "manifest.json"
BENCH_ARGS = ["--per-cell", "2", "--per-fact", "2", "--skip-leak-gate"]
SEED = 7
N_TRAIN, N_DEV = 270, 30


def pytest_report_header(config):
    return [f"sys.version: {sys.version}"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise RuntimeError("tests must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="session")
def guard():
    return BenchGuard.from_manifest(BENCH_MANIFEST, BENCH_ARGS)


@pytest.fixture(scope="session")
def snap():
    return GovSnapshot(MANIFEST, SEED, vdem_manifest=VDEM_MANIFEST)


@pytest.fixture(scope="session")
def snap_wb():
    return GovSnapshot(MANIFEST, SEED)


@pytest.fixture(scope="session")
def tool_schemas(snap):
    return schemas(snap.countries, snap.series)


@pytest.fixture(scope="session")
def built(tmp_path_factory, guard):
    out = tmp_path_factory.mktemp("build-a")
    res = build(MANIFEST, out, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, guard=guard, vdem_manifest=VDEM_MANIFEST)
    return out, res


@pytest.fixture(scope="session")
def built_wb(tmp_path_factory, guard):
    out = tmp_path_factory.mktemp("build-wb")
    res = build(MANIFEST, out, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, guard=guard, sources=("wb",))
    return out, res


def read_split(out, name):
    return [json.loads(line) for line in (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="session")
def all_items(built):
    out, _ = built
    from clara_train.build import SPLITS
    return [it for name in SPLITS for it in read_split(out, name)]


@pytest.fixture(scope="session")
def items(built):
    out, _ = built
    rows = []
    for name in ("train.jsonl", "dev.jsonl"):
        rows += [json.loads(line) for line in (out / name).read_text(encoding="utf-8").splitlines()]
    return rows


@pytest.fixture(scope="session")
def pick(items):
    def first(**match):
        for it in items:
            if all(it.get(k) == v for k, v in match.items()):
                return it
        raise LookupError(match)
    return first
