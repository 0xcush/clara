import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from clara_train.sample import DEFAULT_WEIGHTS, check_train_only, draw

FAMILIES = ("budget", "memo", "summary", "lookup", "change")


def make_items(families=FAMILIES, per=20):
    return [{"id": f"{f}-{i}", "family": f, "split": "train"} for f in families for i in range(per)]


def test_same_draw_across_processes():
    code = (
        "from clara_train.sample import draw;"
        "items=[{'id':f'{f}-{i}','family':f,'split':'train'} for f in "
        f"{FAMILIES!r} for i in range(20)];"
        "print([draw(items,7,s,m) for s in range(5) for m in range(3)])"
    )
    root = Path(__file__).resolve().parents[1]
    outs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                       cwd=root, env={"PYTHONHASHSEED": str(h), "PYTHONPATH": str(root)}).stdout
        for h in (1, 2)
    }
    items = make_items()
    here = str([draw(items, 7, s, m) for s in range(5) for m in range(3)]) + "\n"
    assert outs == {here}


def test_held_out_item_raises():
    items = make_items()
    items[3]["split"] = "test-year"
    with pytest.raises(ValueError, match=items[3]["id"]):
        draw(items, 0, 1, 0)
    with pytest.raises(ValueError, match="test-year"):
        check_train_only(items)


def test_family_mix_within_three_points():
    items = make_items()
    n = 2000
    c = Counter(draw(items, 3, s, 0).rsplit("-", 1)[0] for s in range(n))
    for f, w in DEFAULT_WEIGHTS.items():
        assert abs(c[f] / n - w) < 0.03, (f, c[f] / n)
    assert c["lookup"] + c["change"] == pytest.approx(0.15 * n, abs=0.03 * n)


def test_empty_family_redistributes():
    items = make_items(("budget", "summary", "lookup"))
    n = 2000
    c = Counter(draw(items, 5, s, 1).rsplit("-", 1)[0] for s in range(n))
    assert set(c) == {"budget", "summary", "lookup"}
    for f, w in (("budget", 0.35 / 0.70), ("summary", 0.20 / 0.70), ("lookup", 0.15 / 0.70)):
        assert abs(c[f] / n - w) < 0.03, (f, c[f] / n)


def test_members_and_steps_vary():
    items = make_items()
    assert len({draw(items, 0, s, m) for s in range(10) for m in range(4)}) > 10
