"""desilofhe is opt-in: no default path selects it, and its report rows carry no security claim."""

import importlib.util
from pathlib import Path

import pytest
from conftest import BACKENDS

from clara_fhe import backend

spec = importlib.util.spec_from_file_location("bench", Path(__file__).resolve().parents[1] / "bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.fixture
def all_importable(monkeypatch):
    # As if every backend were installed, so the check does not pass merely because desilofhe is absent.
    monkeypatch.setattr(backend, "importable", lambda name: True)


def test_desilo_not_in_default_available(all_importable):
    assert "desilofhe" in backend.BACKENDS and "desilofhe" in backend.OPT_IN
    assert "desilofhe" not in backend.available()
    assert backend.available()[0] == "tenseal"


def test_desilo_not_in_default_bench_arguments(all_importable):
    args = bench.parser().parse_args(["--out", "unused"])
    assert args.backends is None and not args.gpu
    assert "desilofhe" not in bench.select_backends(args.backends)
    args = bench.parser().parse_args(["--out", "unused", "--backend", "desilofhe"])
    assert bench.select_backends(args.backends) == ["desilofhe"]


def test_desilo_not_in_suite_default_backends():
    assert "desilofhe" not in BACKENDS


def _row(params_security, **extra):
    return {"backend": "desilofhe", "workload": "wsum_plain", "params": {"security": params_security}, **extra}


@pytest.mark.parametrize("row", [
    _row("HEStd_128_classic (enforced by GenCryptoContext)"),
    _row("proven (IND-CPA) at 128-bit"),
    _row(backend.NO_CLAIM, security_label="proven"),
    _row(backend.NO_CLAIM, security="obfuscation"),
], ids=["params-level", "params-proven", "label-key", "security-key"])
def test_desilo_row_with_security_label_is_rejected(row, tmp_path):
    rep = {"results": [row]}
    with pytest.raises(ValueError, match="carries a security label"):
        bench.write_report(rep, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_desilo_row_without_claim_passes():
    tenseal = {"backend": "tenseal", "workload": "wsum_plain", "params": {"security": "TC128"}}
    bench.check_claims([_row(backend.NO_CLAIM), tenseal])
