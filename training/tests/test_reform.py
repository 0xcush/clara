"""`clara_train.reform`: a build's appraisal calls rewritten into the other form and its outputs re-rendered, equal
file for file to a build in that form."""

import json
import random
import shutil
from pathlib import Path

import pytest

from clara_train import appraisal_items as AP
from clara_train import gemma4 as g4
from clara_train import qwen35 as q35
from clara_train import reform as R
from clara_train.build import SPLITS, build
from clara_train.tools import VERTICALS, expand_appraisal

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST, VDEM_MANIFEST = FIXTURES / "manifest.json", FIXTURES / "vdem" / "manifest.json"
GEMMA, QWEN = FIXTURES / "gemma4-it", FIXTURES / "qwen35"
SEED, N_TRAIN, N_DEV, N_HELD = 7, 120, 20, 40
FORMATS = ("json-tools/1", g4.FORMAT, q35.FORMAT)
RENDER = dict(templates_dir=GEMMA, qwen_templates_dir=QWEN)


@pytest.fixture(scope="module")
def builds(tmp_path_factory, guard):
    out = {}
    for form in ("lists", "flows"):
        d = tmp_path_factory.mktemp(f"reform-build-{form}")
        build(MANIFEST, d, seed=SEED, n_train=N_TRAIN, n_dev=N_DEV, n_held=N_HELD, guard=guard,
              vdem_manifest=VDEM_MANIFEST, verticals=VERTICALS, appraisal_form=form, formats=FORMATS, **RENDER)
        out[form] = d
    return out


@pytest.fixture(scope="module")
def reformed(builds, tmp_path_factory):
    """lists -> lists, lists -> flows (through the command line), and that flows output back to lists."""
    root = tmp_path_factory.mktemp("reformed")
    out = {"lists": root / "lists", "flows": root / "flows", "back": root / "back"}
    R.reform(builds["lists"], out["lists"], "lists", **RENDER)
    argv = ["--in", str(builds["lists"]), "--out", str(out["flows"]), "--appraisal-form", "flows",
            "--templates", str(GEMMA), "--qwen-templates", str(QWEN)]
    assert R.main(argv) == 0
    R.reform(out["flows"], out["back"], "lists", **RENDER)
    return out


def _assert_same_build(want: Path, got: Path) -> None:
    """Every file the build wrote, and no other: data byte for byte, provenance notes equal but for the reform
    note the reform adds."""
    names = sorted(p.name for p in want.iterdir())
    assert sorted(p.name for p in got.iterdir()) == names
    assert any(n.endswith(f".{q35.FORMAT}.jsonl") for n in names) and any(n.endswith(f".{g4.FORMAT}.jsonl")
                                                                          for n in names)
    for n in names:
        a, b = (want / n).read_bytes(), (got / n).read_bytes()
        if n.endswith(".provenance.json"):
            pa, pb = json.loads(a), json.loads(b)
            pa.pop("reform", None)
            assert pb.pop("reform")["generator"] == R.GENERATOR, n
            assert pa == pb, n
        else:
            assert a == b, n


def _calls(d: Path) -> int:
    return sum(c["name"] == R.TOOL for n in SPLITS for line in (d / f"{n}.jsonl").read_text().splitlines()
               for c in json.loads(line)["plan"])


def test_the_fixture_build_has_appraisal_calls(builds):
    assert _calls(builds["lists"]) >= 5


def test_lists_reformed_to_lists_is_the_same_build(builds, reformed):
    _assert_same_build(builds["lists"], reformed["lists"])


def test_lists_reformed_to_flows_is_the_flows_build(builds, reformed):
    _assert_same_build(builds["flows"], reformed["flows"])


def test_lists_to_flows_to_lists_round_trips(builds, reformed):
    _assert_same_build(builds["lists"], reformed["back"])


def test_the_flows_build_reformed_to_lists_is_the_lists_build(builds, tmp_path):
    R.reform(builds["flows"], tmp_path / "out", "lists", **RENDER)
    _assert_same_build(builds["lists"], tmp_path / "out")


def test_the_reform_note(builds, reformed):
    src = builds["lists"]
    note = json.loads((reformed["flows"] / "train.qwen35-it.jsonl.provenance.json").read_text())["reform"]
    assert note["input_files"] == R.input_hashes(src)
    assert set(note["input_files"]) == {p.name for p in src.iterdir()}
    assert note["from_form"] == "lists" and note["appraisal_form"] == "flows"
    assert note["appraisal_calls"] == _calls(src)
    assert note["command"].startswith("python -m clara_train.reform --in ")
    assert "--appraisal-form flows" in note["command"]
    notes = [json.loads(p.read_text())["reform"] for p in reformed["flows"].glob("*.provenance.json")]
    assert len(notes) == 4 * len(SPLITS) and all(n == note for n in notes)


# --- one project ---------------------------------------------------------------------------------------------------


def test_to_flows_gives_the_builders_flows_project():
    rng, n = random.Random(20261123), 0
    while n < 200:
        inst = AP.make_instance(rng, 1000)
        if inst is None:
            continue
        for p, m in zip(inst["document"]["projects"], inst["meta"]):
            assert R.to_flows(p, "p") == AP.flows_project(m)
            n += 1


def _lists(b, c, pid="solar_plant"):
    return {"id": pid, "benefits": list(b), "costs": list(c)}


@pytest.mark.parametrize("project, says", [
    (_lists(["0", "30", "30", "31"], ["100", "2", "2", "2"]), "year 3"),
    (_lists(["0", "30", "30", "30"], ["100", "2", "2.5", "2"]), "year 2"),
    (_lists(["0", "30", "30"], ["1e3", "2", "2"]), "capital\\[0\\]: expected a decimal"),
    (_lists(["0.0", "30", "30"], ["100", "2", "2"]), "expands to"),
    (_lists(["5", "30", "30"], ["100", "2", "2"]), "no capital year"),
    (_lists(["0", "0"], ["100", "2"]), "no year with a nonzero benefit"),
    (_lists(["0", "30"], ["100"]), "one length"),
    (dict(_lists(["0", "30"], ["100", "2"]), note="x"), "expected id, benefits and costs"),
])
def test_a_project_not_of_the_shape_is_refused(project, says):
    with pytest.raises(R.ReformError, match=says):
        R.to_flows(project, "item-x: projects[0]")


def test_flows_to_lists_is_expand_appraisal():
    doc = {"schema_version": AP.SCHEMA, "discount_rate": "0.08",
           "projects": [{"id": "solar_plant", "capital": ["120", "40"],
                         "annual": {"from": 2, "to": 5, "benefit": "21.7", "cost": "1.1"}}]}
    assert R.reform_document(doc, "lists", "d") == expand_appraisal(doc)
    assert R.reform_document(R.reform_document(doc, "lists", "d"), "flows", "d") == doc


# --- refusals on a build ---------------------------------------------------------------------------------------------


def _json_only(src: Path, dst: Path) -> Path:
    """The build's json splits, their provenance and tools.json: a build reformable without templates."""
    dst.mkdir()
    for n in SPLITS:
        for f in (f"{n}.jsonl", f"{n}.jsonl.provenance.json"):
            shutil.copy(src / f, dst / f)
    shutil.copy(src / "tools.json", dst / "tools.json")
    return dst


def _rewrite(path: Path, fn) -> None:
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(fn(r), sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
                            for r in rows))


def test_a_build_with_a_project_not_of_the_shape_is_refused_naming_the_item(builds, tmp_path):
    src = _json_only(builds["lists"], tmp_path / "in")
    hit = {}

    def bend(it):
        if hit or not any(c["name"] == R.TOOL for c in it["plan"]):
            return it
        hit["id"] = it["id"]
        for c in it["plan"] + [c for m in it["messages"] for c in m.get("tool_calls") or []]:
            if c["name"] == R.TOOL:
                c["arguments"]["document"]["projects"][0]["benefits"][-1] += "1"
        return it

    for n in SPLITS:
        _rewrite(src / f"{n}.jsonl", bend)
    assert hit
    R.reform(src, tmp_path / "lists", "lists")
    with pytest.raises(R.ReformError, match=hit["id"]):
        R.reform(src, tmp_path / "flows", "flows")
    assert R.main(["--in", str(src), "--out", str(tmp_path / "cli"), "--appraisal-form", "flows"]) == 4


def test_verticals_that_cannot_be_determined_are_refused(builds, tmp_path):
    src = _json_only(builds["lists"], tmp_path / "in")
    p = src / "dev.jsonl.provenance.json"
    prov = json.loads(p.read_text())
    p.write_text(json.dumps(dict(prov, verticals=["appraisal"])))
    with pytest.raises(R.ReformError, match="different verticals"):
        R.reform(src, tmp_path / "a", "flows")
    for n in SPLITS:
        q = src / f"{n}.jsonl.provenance.json"
        q.write_text(json.dumps({k: v for k, v in json.loads(q.read_text()).items() if k != "verticals"}))
    with pytest.raises(R.ReformError, match="cannot be determined"):
        R.reform(src, tmp_path / "b", "flows")
    (src / "train.jsonl.provenance.json").unlink()
    with pytest.raises(R.ReformError, match="missing"):
        R.reform(src, tmp_path / "c", "flows")


def test_a_build_the_code_no_longer_renders_is_refused(builds, tmp_path):
    src = tmp_path / "in"
    shutil.copytree(builds["lists"], src)
    _rewrite(src / "dev.rendered.jsonl", lambda r: dict(r, split="x"))
    with pytest.raises(R.ReformError, match="render_item no longer"):
        R.reform(src, tmp_path / "out", "flows", **RENDER)


def test_qwen_rows_need_the_inputs_qwen_rows(builds, tmp_path):
    src = _json_only(builds["lists"], tmp_path / "in")
    with pytest.raises(R.ReformError, match="order"):
        R.reform(src, tmp_path / "out", "flows", formats=FORMATS, **RENDER)
