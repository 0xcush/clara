import sys
from pathlib import Path

import pytest

from clara_fhe import backend

CORE = Path(__file__).resolve().parents[2] / "core"
FIXTURES = CORE / "tests" / "fixtures"
# clara_core pins Python 3.12; this lane runs on 3.11 (the node), so the cross-check imports it from the tree.
sys.path.insert(0, str(CORE))

BACKENDS = backend.available()


def pytest_addoption(parser):
    parser.addoption("--opt-in-backend", action="append", default=[], choices=sorted(backend.OPT_IN),
                     help="also run test_backend.py on this opt-in backend (it must be installed)")


def pytest_configure(config):
    if "tenseal" not in BACKENDS:
        raise pytest.UsageError("tenseal is the required backend and does not import")


@pytest.fixture(params=BACKENDS)
def backend_name(request):
    return request.param


def _interpreter_lines():
    return [f"interpreter: {sys.executable} {sys.version}", f"fhe backends: {', '.join(BACKENDS)}"]


def pytest_report_header(config):
    return _interpreter_lines()


def pytest_terminal_summary(terminalreporter):
    # -q suppresses the header; the checks run with -q, so repeat it where it survives.
    if terminalreporter.verbosity < 0:
        for line in _interpreter_lines():
            terminalreporter.write_line(line)
