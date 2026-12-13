import ast
import datetime as dt
import hashlib
import io
import json
import socket
import urllib.error
from pathlib import Path

import pytest

from clara_evals import manifest as mf
from clara_evals.fetch import Fetcher, drift, fetch, plan, restore
from clara_evals.snapshot import Snapshot

EVALS = Path(__file__).resolve().parents[1]
MANIFESTS = (EVALS / "sources" / "manifest.json", EVALS / "tests" / "fixtures" / "manifest.json")
SCOPE = {"source": "wb-wdi", "countries": ["ARG", "BRA"], "series": ["SP.DYN.LE00.IN"], "years": [2020, 2021],
         "langs": ["en", "es", "pt"]}


class FakeAPI:
    """Serves canned API payloads; fails the first `flaky` requests."""

    def __init__(self, flaky=0, body=None):
        self.flaky, self.calls, self.body = flaky, [], body

    def __call__(self, req, timeout):
        self.calls.append(req.full_url)
        if len(self.calls) <= self.flaky:
            raise urllib.error.URLError("transient")
        return io.BytesIO(self.body or self._payload(req.full_url))

    @staticmethod
    def _payload(url):
        meta = {"page": 1, "pages": 1, "per_page": 50, "total": 1}
        lang = url.split("/v2/")[1].split("/")[0]
        if "/indicator/" in url and "/country/" in url:
            recs = [{"indicator": {"id": "SP.DYN.LE00.IN", "value": "Life expectancy"},
                     "country": {"id": c[:2], "value": c}, "countryiso3code": c, "date": str(y),
                     "value": None if (c, y) == ("BRA", 2021) else 70.5 + y - 2020, "unit": "", "obs_status": "",
                     "decimal": 1} for c in ("ARG", "BRA") for y in (2021, 2020)]
        elif "/indicator/" in url:
            recs = [{"id": "SP.DYN.LE00.IN", "name": f"life-{lang}"}]
        else:
            recs = [{"id": c, "name": f"{c}-{lang}"} for c in ("ARG", "BRA")]
        return json.dumps([meta, recs]).encode()


def test_plan_covers_scope_and_rejects_unknown_series():
    paths = [p for p, _, _ in plan(SCOPE)]
    assert "wb-wdi/data/SP.DYN.LE00.IN.json" in paths
    assert len(paths) == len(set(paths)) == 2 + 4
    with pytest.raises(SystemExit):
        plan(dict(SCOPE, series=["XX.NOPE"]))


def test_fetch_writes_snapshot_and_manifest(tmp_path):
    api = FakeAPI(flaky=2)
    sleeps = []
    fetcher = Fetcher(min_interval=1.0, retries=3, opener=api, sleep=sleeps.append)
    when = dt.datetime(2026, 10, 30, 12, 0, tzinfo=dt.timezone.utc)
    m = fetch(SCOPE, tmp_path / "snapshot", tmp_path / "manifest.json", fetcher, now=when)
    assert len(api.calls) == 6 + 2
    assert sleeps, "backoff and rate limit must sleep"
    assert mf.verify(mf.load(tmp_path / "manifest.json"), tmp_path / "manifest.json") == []
    assert m["snapshot_dir"] == "snapshot"
    assert {f["retrieved_at"] for f in m["files"]} == {"2026-10-30T12:00:00Z"}
    s = Snapshot(tmp_path / "manifest.json")
    assert s.value("wb:wdi:SP.DYN.LE00.IN:BRA:2021") is None
    assert str(s.value("wb:wdi:SP.DYN.LE00.IN:ARG:2021")) == "71.5"
    assert s.indicator["pt"]["SP.DYN.LE00.IN"] == "life-pt"


def test_fetch_gives_up_after_retries(tmp_path):
    fetcher = Fetcher(retries=2, opener=FakeAPI(flaky=99), sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="giving up"):
        fetch(SCOPE, tmp_path / "s", tmp_path / "m.json", fetcher)


def test_api_error_payload_is_not_accepted(tmp_path):
    err = json.dumps([{"message": [{"id": "120", "key": "Invalid value"}]}]).encode()
    fetcher = Fetcher(retries=2, opener=FakeAPI(body=err), sleep=lambda s: None)
    with pytest.raises(RuntimeError):
        fetch(SCOPE, tmp_path / "s", tmp_path / "m.json", fetcher)


def test_tests_cannot_reach_the_network():
    import urllib.request
    with pytest.raises(Exception):
        urllib.request.urlopen("https://api.worldbank.org/v2/", timeout=2)


def _fetched(tmp_path):
    fetcher = Fetcher(min_interval=0, opener=FakeAPI(), sleep=lambda s: None)
    fetch(SCOPE, tmp_path / "snapshot", tmp_path / "manifest.json", fetcher)
    return tmp_path / "manifest.json"


def _tree_bytes(root):
    return {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_drift_reports_same_and_writes_nothing(tmp_path, capsys):
    mpath = _fetched(tmp_path)
    before = _tree_bytes(tmp_path)
    assert drift(mpath, Fetcher(min_interval=0, opener=FakeAPI(), sleep=lambda s: None)) == 0
    out = capsys.readouterr().out
    assert out.count("same ") == 6 and "0 of 6 files differ" in out
    assert _tree_bytes(tmp_path) == before


def test_drift_reports_changed_files_and_exits_nonzero(tmp_path, capsys, monkeypatch):
    mpath = _fetched(tmp_path)
    before = _tree_bytes(tmp_path)

    class Changed(FakeAPI):
        @staticmethod
        def _payload(url):
            body = FakeAPI._payload(url)
            return body.replace(b"71.5", b"71.6") if "/country/" in url and "/indicator/" in url else body

    capsys.readouterr()
    assert drift(mpath, Fetcher(min_interval=0, opener=Changed(), sleep=lambda s: None)) == 1
    out = capsys.readouterr().out
    assert "changed wb-wdi/data/SP.DYN.LE00.IN.json" in out and "1 of 6 files differ" in out
    assert _tree_bytes(tmp_path) == before

    import clara_evals.fetch as fetch_mod
    monkeypatch.setattr(fetch_mod, "Fetcher", lambda *a, **k: Fetcher(min_interval=0, opener=Changed(),
                                                                     sleep=lambda s: None))
    assert fetch_mod.main(["drift", "--manifest", str(mpath)]) == 1
    assert _tree_bytes(tmp_path) == before


def test_drift_counts_fetch_failures(tmp_path, capsys):
    mpath = _fetched(tmp_path)
    assert drift(mpath, Fetcher(retries=1, opener=FakeAPI(flaky=99), sleep=lambda s: None)) == 6
    assert sum(line.startswith("error ") for line in capsys.readouterr().out.splitlines()) == 6


def test_restore_rebuilds_pinned_snapshot_and_refuses_changed_bytes(tmp_path, capsys):
    mpath = _fetched(tmp_path)
    before = _tree_bytes(tmp_path)
    data = tmp_path / "snapshot" / "wb-wdi" / "data" / "SP.DYN.LE00.IN.json"
    data.unlink()
    (tmp_path / "snapshot" / "wb-wdi" / "country" / "en.json").write_bytes(b"[]")

    class Changed(FakeAPI):
        @staticmethod
        def _payload(url):
            body = FakeAPI._payload(url)
            return body.replace(b"71.5", b"71.6") if "/country/" in url and "/indicator/" in url else body

    assert restore(mpath, Fetcher(min_interval=0, opener=Changed(), sleep=lambda s: None)) == 1
    assert not data.exists() and "changed wb-wdi/data/SP.DYN.LE00.IN.json" in capsys.readouterr().out
    api = FakeAPI()
    assert restore(mpath, Fetcher(min_interval=0, opener=api, sleep=lambda s: None)) == 0
    assert _tree_bytes(tmp_path) == before
    assert api.calls and all("/indicator/SP.DYN.LE00.IN?" in u and "/country/" in u for u in api.calls)


@pytest.mark.parametrize("manifest", [MANIFESTS[0], MANIFESTS[1]], ids=["v0", "fixture"])
def test_manifest_fields_per_file(manifest):
    m = mf.load(manifest)
    assert m["files"]
    for f in m["files"]:
        for k in ("url", "retrieved_at", "sha256", "licence_id", "licence_url", "licence_stated_at"):
            assert f[k], k
        assert f["url"].startswith("https://api.worldbank.org/v2/")
        assert dt.datetime.strptime(f["retrieved_at"], "%Y-%m-%dT%H:%M:%SZ")
        assert len(f["sha256"]) == 64 and int(f["sha256"], 16) >= 0
        assert f["licence_id"] == "CC-BY-4.0"


def test_fixture_sha256_is_of_raw_downloaded_bytes():
    m = mf.load(MANIFESTS[1])
    base = mf.snapshot_dir(m, MANIFESTS[1])
    for f in m["files"]:
        raw = (base / f["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == f["sha256"] and len(raw) == f["bytes"]


NETWORK_MODULES = {"socket", "ssl", "http", "urllib", "requests", "httpx", "aiohttp"}


def test_network_imports_only_in_fetch():
    """build, check_manifest and score read the pinned snapshot; only fetch.py may reach an endpoint."""
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for py in sorted(root.glob("clara_evals/*.py")) + sorted(root.glob("*/*.py")) + sorted(root.glob("*.py")):
        if py.name == "fetch.py" or "tests" in py.parts or ".venv" in py.parts:
            continue
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            offenders += [f"{py.relative_to(root)}: {n}" for n in names if n.split(".")[0] in NETWORK_MODULES]
    assert offenders == []


def test_network_blocked_while_building_checking_and_scoring(tmp_path, capsys):
    from clara_evals.build import main as build_main
    from clara_evals.check import main as check_main
    from clara_evals.score import main as score_main

    with pytest.raises(RuntimeError, match="network"):
        socket.create_connection(("api.worldbank.org", 443))
    out = tmp_path / "items.jsonl"
    assert build_main(["--manifest", str(MANIFESTS[1]), "--per-cell", "2", "--out", str(out)]) == 0
    assert check_main(["--bench", str(out), "--manifest", str(MANIFESTS[1])]) == 0
    assert score_main(["--system", "oracle", "--bench", str(out), "--manifest", str(MANIFESTS[1]),
                       "--bootstrap", "20"]) == 0
