"""The dry runs' torch thread count: OMP_NUM_THREADS on a dry run, never above min(4, cpu_count); that cap on a real
run whatever the variable says."""
import os
import re

import pytest

import bella_testlib as lib
import bench
import eval_job
import lora

JOBS = [lora, eval_job, bench]
IDS = ["lora", "eval_job", "bench"]
CAP = min(4, os.cpu_count() or 1)


@pytest.mark.parametrize("job", JOBS, ids=IDS)
def test_a_dry_run_takes_the_variable(job, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert job.torch_threads(True) == min(2, CAP) == 2


@pytest.mark.parametrize("job", JOBS, ids=IDS)
def test_a_dry_run_never_goes_above_the_cap(job, monkeypatch):
    """env.sh exports the affinity count when the variable is unset: 16 on the operator host, which run.sh's dry runs inherit."""
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    assert job.torch_threads(True) == CAP


@pytest.mark.parametrize("job", JOBS, ids=IDS)
@pytest.mark.parametrize("value", [None, "1", "2", "64", "0", "-1", "abc", ""])
def test_a_real_run_ignores_the_variable(job, value, monkeypatch):
    if value is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", value)
    assert job.torch_threads(False) == CAP


@pytest.mark.parametrize("job", JOBS, ids=IDS)
def test_a_dry_run_without_the_variable_keeps_the_cap(job, monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert job.torch_threads(True) == CAP


@pytest.mark.parametrize("job", JOBS, ids=IDS)
@pytest.mark.parametrize("value", ["0", "-1", "abc", "", " 2", "2.5", "1e3", "٢"])
def test_a_dry_run_refuses_a_value_that_is_not_a_positive_int(job, value, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", value)
    with pytest.raises(ValueError, match=r"OMP_NUM_THREADS=.*positive integer"):
        job.torch_threads(True)


@pytest.mark.parametrize("job", JOBS, ids=IDS)
def test_the_dry_run_sets_its_pool_through_the_helper(job):
    """The one set_num_threads call left in each job goes through torch_threads, and the job refuses a bad value."""
    src = open(job.__file__).read()
    calls = re.findall(r"torch\.set_num_threads\(([^\n]*)\)\n", src)
    assert calls == ["torch_threads(True)"], calls
    assert "ap.error(str(e))" in src.split("torch.set_num_threads(torch_threads(True))", 1)[1].split("\n", 3)[2]


def test_the_suite_runs_its_jobs_on_a_set_thread_count():
    """conftest.py sets both before torch loads, and make_env passes them to every job a test starts."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        assert re.fullmatch(r"[1-9][0-9]*", os.environ.get(name, "")), name
        assert not lib.scrub(name)
