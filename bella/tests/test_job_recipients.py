"""Committed job recipients equal the key ids recorded in keys/README.md: a swapped or edited file fails here."""
import pytest

import bella_testlib as lib
from keys import blob

RECORDED = {
    "lora-gemma-2-2b-dolly": "6d2e802e171917cf",
    "lora-gemma-2-9b-dolly": "c21da322291de05d",
    "lora-gemma-4-12b-dolly": "b5be8ff0ab7ecbcf",
    "sft-gemma-4-e4b-gov": "463f89d4418cccb1",
    "sft-gemma-4-12b-gov": "086537ff4dec78a7",
    "eval-gemma-4-e4b-gov": "463f89d4418cccb1",
    "eval-gemma-4-12b-gov": "086537ff4dec78a7",
    "grpo-gemma-4-e4b-gov": "463f89d4418cccb1",
    "eval-gemma-4-e4b-grpo": "463f89d4418cccb1",
    "sft-qwen3-5-9b-gov": "f35796d3eb34566d",
    "eval-qwen3-5-9b-gov": "f35796d3eb34566d",
    "sft-qwen3-5-9b-gov-lr2": "f35796d3eb34566d",
    "eval-qwen3-5-9b-gov-lr2": "f35796d3eb34566d",
    "eval-qwen3-5-9b-gov-lr2v": "f35796d3eb34566d",
    "sft-gemma-4-e4b-gov-lr2": "463f89d4418cccb1",
    "eval-gemma-4-e4b-gov-lr2": "463f89d4418cccb1",
    "sft-qwen3-5-4b-gov-lr2": "f35796d3eb34566d",
    "eval-qwen3-5-4b-gov-lr2": "f35796d3eb34566d",
    "sft-gemma-4-e4b-gov-v2": "463f89d4418cccb1",
    "eval-gemma-4-e4b-gov-v2": "463f89d4418cccb1",
    "sft-qwen3-5-9b-gov-v3": "f35796d3eb34566d",
    "eval-qwen3-5-9b-gov-v3": "f35796d3eb34566d",
    "sft-qwen3-5-9b-gov-v4": "f35796d3eb34566d",
    "eval-qwen3-5-9b-gov-v4": "f35796d3eb34566d",
    "sweep-qwen35-gov": "0542d1b1d5dc6cc0",
    "teacher-qwen35-27b-gov": "5af64102a20a4c83",
}


@pytest.mark.parametrize("job,kid", sorted(RECORDED.items()))
def test_committed_recipient_has_the_recorded_key_id(job, kid):
    raw = (lib.BELLA / "keys" / "jobs" / f"{job}.recipient").read_text()
    assert raw.endswith("\n") and raw.count("\n") == 1
    rec = raw.strip()
    assert len(blob.parse_recipient(rec)) == 32
    assert blob.key_id(rec) == kid
    assert f"{job}, key id {kid}" in (lib.BELLA / "keys" / "README.md").read_text()


def test_every_committed_recipient_is_recorded():
    have = {p.name[:-len(".recipient")] for p in (lib.BELLA / "keys" / "jobs").glob("*.recipient")}
    assert have == set(RECORDED)
