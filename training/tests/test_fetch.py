import ast
import io
import json
import shutil
from pathlib import Path

import pytest

from clara_evals.fetch import Fetcher
from clara_train import fetch as tf
from clara_train.data import GovSnapshot, LicenceError

FIXTURES = Path(__file__).parent / "fixtures"
PACKAGE = Path(tf.__file__).parent


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def serve(bodies: dict[str, bytes]):
    def opener(req, timeout=None):
        return _Resp(bodies[req.full_url])
    return opener


def fixture_bodies() -> dict[str, bytes]:
    m = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    return {f["url"]: (FIXTURES / "snapshot" / f["path"]).read_bytes() for f in m["files"]}


def fetcher(bodies):
    return Fetcher(min_interval=0, retries=1, opener=serve(bodies), sleep=lambda s: None)


def test_refetch_reproduces_the_pinned_fixture(tmp_path):
    scope = json.loads((FIXTURES / "scope.json").read_text(encoding="utf-8"))
    m = tf.fetch(scope, tmp_path / "snapshot", tmp_path / "manifest.json", fetcher(fixture_bodies()))
    pinned = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    assert m["merkle"] == pinned["merkle"]
    assert [(f["path"], f["sha256"]) for f in m["files"]] == [(f["path"], f["sha256"]) for f in pinned["files"]]
    assert {s: r["licence_type"] for s, r in m["series_licences"].items()} == dict.fromkeys(scope["series"], "CC BY-4.0")


@pytest.mark.parametrize("value", ["CC BY-NC 4.0", "Custom", "CC BY 4.0", None])
def test_a_series_without_cc_by_4_is_refused_by_name(tmp_path, value, capsys):
    bodies = fixture_bodies()
    url = tf.metadata_url("GOV_WGI_GE.EST")
    doc = json.loads(bodies[url])
    for var in doc["source"][0]["concept"][0]["variable"]:
        var["metatype"] = [m for m in var["metatype"] if m["id"] != "License_Type"]
        if value is not None:
            var["metatype"].append({"id": "License_Type", "value": value})
    bodies[url] = json.dumps(doc).encode()
    scope = json.loads((FIXTURES / "scope.json").read_text(encoding="utf-8"))
    with pytest.raises(tf.LicenceRefused) as e:
        tf.fetch(scope, tmp_path / "snapshot", tmp_path / "manifest.json", fetcher(bodies))
    assert e.value.refused == {"GOV_WGI_GE.EST": value}
    assert "GOV_WGI_GE.EST" in str(e.value)
    assert not (tmp_path / "snapshot").exists() and not (tmp_path / "manifest.json").exists()


def test_cli_exits_non_zero_naming_the_series(tmp_path, monkeypatch, capsys):
    bodies = fixture_bodies()
    url = tf.metadata_url("SI.POV.GINI")
    bodies[url] = bodies[url].replace(b'"CC BY-4.0"', b'"CC BY-SA 4.0"')
    monkeypatch.setattr(tf, "Fetcher", lambda *a, **k: fetcher(bodies))
    rc = tf.main(["fetch", "--scope", str(FIXTURES / "scope.json"), "--out", str(tmp_path / "s"),
                  "--manifest", str(tmp_path / "m.json")])
    assert rc == 2
    assert "SI.POV.GINI" in capsys.readouterr().err


def test_snapshot_refuses_a_manifest_without_a_cc_by_record(tmp_path):
    shutil.copytree(FIXTURES, tmp_path / "fx")
    p = tmp_path / "fx" / "manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["series_licences"]["SP.POP.TOTL"]["licence_type"] = "CC BY-NC 4.0"
    p.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(LicenceError, match="SP.POP.TOTL"):
        GovSnapshot(p, 7)
    del m["series_licences"]["SP.POP.TOTL"]
    p.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(LicenceError, match="SP.POP.TOTL"):
        GovSnapshot(p, 7)


def test_only_fetch_imports_a_network_library():
    net = {"urllib", "http", "socket", "requests", "httpx", "aiohttp"}
    for path in sorted(PACKAGE.glob("*.py")):
        if path.name == "fetch.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods.add(node.module.split(".")[0])
        assert not (mods & net), (path.name, mods & net)
