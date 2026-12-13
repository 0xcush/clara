"""launch_panel.js without a browser: the file runs under node against a fake document and a fake WebSocket that
records every frame (skipped without node), plus static checks of what the source may touch. Also: its message
constant agrees with launch.PANEL_MSG, the frames it sends carry exactly the contents the kernel test's second client
sends (bella_testlib), and TESTBED.md step 0 runs the panel's own connect code."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest

import bella_testlib as lib

sys.path.insert(0, str(lib.BELLA))
import heartbeat  # noqa: E402
import launch  # noqa: E402

JS = (lib.BELLA / "launch_panel.js").read_text()
KID = "0f8e6b52-9c1d-4a7e-b3f0-2d5c8a9e1b47"
UUID_RE = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
CONNECT_START, CONNECT_END = "// <bella-connect>", "// </bella-connect>"

# A fake page: just enough DOM for the panel, a WebSocket that records frames along with the state of every input the
# page created at the moment of each send, and traps on console, storage, fetch and XMLHttpRequest. The panel source
# runs as JupyterLab runs it: evaluated with `element`, `document` and `window` in scope. Steps come from argv[3] as
# JSON; the result is printed as JSON.
HARNESS = r"""
"use strict";
const fs = require("fs");
const code = fs.readFileSync(process.argv[2], "utf8");
const steps = JSON.parse(process.argv[3]);
const trapped = [];
const inputs = [];
const created = [];
class El {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.parent = null; this._text = "";
    this.attrs = {}; this._value = ""; this.disabled = false; this.onclick = null; this.scrollTop = 0;
    this.scrollHeight = 0; }
  appendChild(c) { if (c.parent) c.remove(); c.parent = this; this.children.push(c); return c; }
  remove() { if (this.parent) { this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; } }
  get firstChild() { return this.children[0] || null; }
  set textContent(v) { for (const c of this.children) c.parent = null; this.children = []; this._text = String(v); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  set value(v) { this._value = String(v); }
  get value() { return this._value; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  get isConnected() { let e = this; while (e.parent) e = e.parent; return e === page; }
}
const page = new El("body");
const element = page.appendChild(new El("div"));
const document = {
  createElement: (t) => { const e = new El(t); created.push(e); if (e.tagName === "INPUT") inputs.push(e); return e; },
  getElementById: (id) => (id === "jupyter-config-data" && steps.config !== null
    ? {textContent: JSON.stringify(steps.config)} : null),
};
const window = {location: {protocol: steps.protocol || "http:", host: "lab.example:8888",
  pathname: steps.pathname || "/user/x/lab/tree/p.ipynb"}, ...(steps.globals || {})};
const sockets = [];
class WebSocket {
  constructor(url, protocols) { this.url = url; this.protocols = protocols === undefined ? null : protocols;
    this.readyState = 0; this.frames = []; this.protocol = ""; sockets.push(this); }
  send(d) {
    if (this.readyState !== 1) throw new Error("send on a socket that is not open");
    this.frames.push({data: d, inputs: inputs.map((i) => ({value: i.value, connected: i.isConnected})),
      buttons: created.filter((e) => e.tagName === "BUTTON").map((b) => b.isConnected)});
  }
  close() { this.readyState = 3; if (this.onclose) this.onclose({}); }
}
const trap = (what) => new Proxy({}, {get: (_t, k) => { trapped.push(what + "." + String(k)); return () => null; },
  set: (_t, k) => { trapped.push(what + "." + String(k) + "="); return true; }});
const fetchCalls = [];
const fetch = (url, opts) => { fetchCalls.push(url); return Promise.resolve(url.endsWith("api/sessions")
  ? {ok: true, status: 200, json: () => Promise.resolve(steps.sessions || [])}
  : {ok: steps.terminals !== false, status: steps.terminals !== false ? 200 : 404}); };
function XMLHttpRequest() { trapped.push("XMLHttpRequest"); }
const run = new Function("element", "document", "window", "WebSocket", "console", "localStorage", "sessionStorage",
  "fetch", "XMLHttpRequest", code);
const result = {snap: []};
// Steps act on the newest socket unless they name an index (step 0 opens two).
const ws = (i) => sockets[i === undefined ? sockets.length - 1 : i];
const opened = (i) => ws(i).frames.map((f) => JSON.parse(f.data)).find((m) => m.header.msg_type === "comm_open");
const commId = (i) => opened(i).content.comm_id;
const iopub = (type, content, i, channel) => ws(i).onmessage({data: JSON.stringify(
  {channel: channel || "iopub", header: {msg_type: type}, parent_header: {}, content: content})});
const snap = (tag) => result.snap.push({tag, text: element.textContent,
  inputs: inputs.map((i) => ({connected: i.isConnected, type: i.type, autocomplete: i.autocomplete,
    attr: i.attrs.autocomplete || null, name: i.name === undefined ? null : i.name, id: i.id === undefined ? null : i.id,
    value: i.value})),
  buttons: created.filter((e) => e.tagName === "BUTTON").map((b) => ({connected: b.isConnected, disabled: b.disabled}))});
(async () => {
  run(element, document, window, WebSocket, trap("console"), trap("localStorage"), trap("sessionStorage"), fetch,
    XMLHttpRequest);
  for (const s of steps.do) {
    if (s[0] === "open") { ws(s[1]).readyState = 1; ws(s[1]).onopen({}); }
    else if (s[0] === "close") ws(s[1]).close();
    else if (s[0] === "server-close") { const w = ws(s[1]); w.readyState = 3;
      w.onclose({code: s[2], reason: s[3], wasClean: s[4]}); }
    else if (s[0] === "error") ws().onerror({});
    else if (s[0] === "own") iopub("comm_msg", {comm_id: commId(), data: s[1]});
    else if (s[0] === "other") iopub("comm_msg", {comm_id: "another-comm", data: s[1]});
    else if (s[0] === "info") iopub("kernel_info_reply", {status: "ok"}, s[1], "shell");
    else if (s[0] === "answer") {
      const nonce = opened(s[2]).content.data.nonce;
      const right = require("crypto").createHash("sha256").update(nonce).digest("hex");
      iopub("comm_msg", {comm_id: commId(s[2]), data: {sha256: s[1] === "right" ? right : "0".repeat(64)}}, s[2]);
    }
    else if (s[0] === "wait") await new Promise((r) => setTimeout(r, s[1]));
    else if (s[0] === "binary") ws().onmessage({data: new Uint8Array(4)});
    else if (s[0] === "type") inputs.filter((i) => i.isConnected).forEach((i) => { i.value = s[1]; });
    else if (s[0] === "submit") created.filter((e) => e.tagName === "BUTTON" && e.isConnected).forEach((b) => {
      if (!b.disabled && b.onclick) b.onclick({}); });
    else if (s[0] === "snap") snap(s[1]);
    await new Promise((r) => setTimeout(r, 5));
  }
  result.sockets = sockets.map((w) => ({url: w.url, protocols: w.protocols, frames: w.frames}));
  result.trapped = trapped;
  result.fetch = fetchCalls;
  result.text = element.textContent;
  process.stdout.write(JSON.stringify(result));
})().catch((e) => { process.stdout.write(JSON.stringify({error: String(e && e.stack || e)})); });
"""


def panel_protocols() -> list[str]:
    [line] = [ln for ln in JS.splitlines() if ln.startswith("const PANEL_PROTOCOLS = ")]
    names = json.loads(line.removeprefix("const PANEL_PROTOCOLS = ").removesuffix(";").replace("BELLA_V1", '"v1"'))
    return ["v1.kernel.websocket.jupyter.org" if n == "v1" else n for n in names]


def panel_js(kid: str = KID) -> str:
    assert JS.count(heartbeat.PANEL_SLOT) == 1
    return JS.replace(heartbeat.PANEL_SLOT, kid)


def run_node(tmp_path, code: str, steps: dict) -> dict:
    node = lib.node()
    if node is None:
        pytest.skip("node is not on PATH: the panel's JavaScript is checked statically only")
    (tmp_path / "harness.js").write_text(HARNESS)
    (tmp_path / "code.js").write_text(code)
    steps = {"config": {"baseUrl": "/"}, **steps}
    r = subprocess.run([node, str(tmp_path / "harness.js"), str(tmp_path / "code.js"), json.dumps(steps)],
                       capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 0 and r.stderr == "", r.stderr
    out = json.loads(r.stdout)
    assert "error" not in out, out.get("error")
    return out


def frames(out: dict, i: int = 0) -> list[dict]:
    return [json.loads(f["data"]) for f in out["sockets"][i]["frames"]]


# --- static ----------------------------------------------------------------------------------------------------------

def test_message_constant_agrees_with_launch():
    [line] = [ln for ln in JS.splitlines() if ln.startswith("const MSG = ")]
    assert json.loads(line.removeprefix("const MSG = ").removesuffix(";")) == launch.PANEL_MSG


def test_the_source_touches_no_storage_console_or_other_url():
    code = re.sub(r"//[^\n]*", "", JS)  # comments may name what the code never does
    for word in ("console", "localStorage", "sessionStorage", "indexedDB", "document.cookie", "fetch",
                 "XMLHttpRequest", "sendBeacon", "EventSource", "innerHTML", "outerHTML", "insertAdjacentHTML",
                 "eval(", "Function(", "import(", "postMessage", "token", "PageConfig", "history", "window.open"):
        assert word not in code, word
    assert code.count("new WebSocket(") == 2 and "new WebSocket(url, protocols) : new WebSocket(url)" in code
    assert "const url = bellaChannelsUrl(kernelId, sid);" in code
    url = code[code.index("function bellaChannelsUrl"):code.index("function bellaConnect")]
    assert '"api/kernels/"' in url and '"/channels?session_id="' in url
    assert JS.isascii() and "\t" not in JS and JS.count(heartbeat.PANEL_SLOT) == 1


def test_the_panel_passes_the_bundle_secret_scans():
    import manifest

    assert manifest.high_entropy_tokens(panel_js()) == []
    assert not [what for what, pat in manifest.SECRET_PATTERNS if pat.search(panel_js())]


# --- under node ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("base,protocol,want", [
    ("/", "http:", f"ws://lab.example:8888/api/kernels/{KID}/channels"),
    ("/user/x/", "https:", f"wss://lab.example:8888/user/x/api/kernels/{KID}/channels"),
    ("/user/x", "https:", f"wss://lab.example:8888/user/x/api/kernels/{KID}/channels"),
    (None, "http:", f"ws://lab.example:8888/api/kernels/{KID}/channels"),
], ids=["lab", "hub-prefix", "hub-prefix-no-slash", "no-page-config"])
def test_channels_url_from_page_config_base_url_without_a_token(tmp_path, base, protocol, want):
    config = None if base is None else {"baseUrl": base, "token": "tok-never-used", "wsUrl": "ws://elsewhere/"}
    out = run_node(tmp_path, panel_js(), {"config": config, "protocol": protocol, "do": []})
    [sock] = out["sockets"]
    url, _, query = sock["url"].partition("?")
    assert url == want and re.fullmatch(r"session_id=[0-9a-f]{32}", query), sock["url"]
    # PANEL_PROTOCOLS as the real-server test leaves it: [] is the legacy JSON protocol, no subprotocol offered.
    assert sock["protocols"] == (panel_protocols() or None)
    assert "tok-never-used" not in json.dumps(out)


def test_comm_open_frame_and_connection_states(tmp_path):
    out = run_node(tmp_path, panel_js(), {"do": [["snap", "start"], ["open"], ["snap", "open"], ["error"],
                                                 ["snap", "error"], ["close"], ["snap", "closed"]]})
    info, opened = frames(out)
    from jupyter_client.session import Session

    assert info["header"]["msg_type"] == "kernel_info_request" and info["content"] == {}

    assert opened["channel"] == "shell" and opened["parent_header"] == {} and opened["metadata"] == {}
    assert opened["buffers"] == [] and set(opened["header"]) == set(Session().msg_header("comm_open"))
    assert opened["header"]["msg_type"] == "comm_open" and opened["header"]["version"] == "5.3"
    comm_id = opened["content"]["comm_id"]
    assert re.fullmatch(r"[0-9a-f]{32}", comm_id)
    assert opened["content"] == lib.panel_open_content(comm_id)  # what the kernel test's client sends
    states = [s["text"].splitlines()[0] for s in out["snap"]]
    assert states == ["bella launch panel: connecting", "bella launch panel: connected", "bella launch panel: error",
                      "bella launch panel: closed"]


def test_submit_clears_and_removes_the_input_before_the_send(tmp_path):
    canary, canary2 = "BELLA" + "c4n4ry" * 10, "BELLA" + "s3c0nd" * 10
    out = run_node(tmp_path, panel_js(), {"do": [
        ["open"], ["snap", "connected"], ["own", {"status": "ready: paste the j secrets blob and Submit"}],
        ["snap", "ready"], ["type", canary], ["submit"], ["snap", "sent"],
        ["own", {"status": "refused: secrets blob refused: not base64; paste it again"}], ["snap", "refused"],
        ["type", canary2], ["submit"], ["own", {"status": "held: secrets in kernel memory for j; run the cell again"}],
        ["snap", "held"]]})
    _info, opened, sent, sent2 = frames(out)
    comm_id = opened["content"]["comm_id"]
    assert sent["header"]["msg_type"] == "comm_msg" and sent["channel"] == "shell"
    assert sent["content"] == lib.panel_submit_content(comm_id, canary)
    assert sent2["content"] == lib.panel_submit_content(comm_id, canary2)
    # At the moment of each send every input the page made is empty and out of the DOM, and so is its Submit.
    for f in out["sockets"][0]["frames"][2:]:
        assert all(i == {"value": "", "connected": False} for i in f["inputs"]), f["inputs"]
        assert not any(f["buttons"]), f["buttons"]
    snaps = {s["tag"]: s for s in out["snap"]}
    assert snaps["connected"]["inputs"] == []  # no field before the kernel says ready
    [field] = snaps["ready"]["inputs"]
    assert field == {"connected": True, "type": "password", "autocomplete": "new-password", "attr": "new-password",
                     "name": None, "id": None, "value": ""}
    assert snaps["ready"]["buttons"] == [{"connected": True, "disabled": False}]
    assert [i["connected"] for i in snaps["sent"]["inputs"]] == [False]
    # Refused: a fresh, empty field for another paste. Held: no field.
    assert [i["connected"] for i in snaps["refused"]["inputs"]] == [False, True]
    assert snaps["refused"]["inputs"][1]["value"] == ""
    assert not any(i["connected"] for i in snaps["held"]["inputs"])
    assert "held: secrets in kernel memory" in snaps["held"]["text"]
    assert canary not in json.dumps(out["snap"]) + out["text"] and canary2 not in out["text"]
    assert out["trapped"] == [] and out["fetch"] == []


def test_submit_waits_for_the_connection(tmp_path):
    out = run_node(tmp_path, panel_js(), {"do": [["open"], ["own", {"status": "ready: paste"}], ["close"],
                                                 ["type", "x" * 40], ["submit"], ["snap", "closed"]]})
    assert len(frames(out)) == 2  # kernel_info_request and comm_open only
    snap = out["snap"][0]
    assert snap["buttons"] == [{"connected": True, "disabled": True}] and snap["inputs"][0]["value"] == "x" * 40


def test_log_lines_append_bounded_from_any_comm_and_status_only_from_its_own(tmp_path):
    first = "\n".join(f"pip: line {i}" for i in range(1, 2101))
    out = run_node(tmp_path, panel_js(), {"do": [
        ["open"], ["own", {"line": "gate: bundle matches BUNDLE.json"}], ["other", {"line": first}],
        ["other", {"status": "held: from another comm"}], ["binary"], ["own", {"line": "run: last"}],
        ["snap", "log"]]})
    text = out["snap"][0]["text"]
    log = text[text.index("pip: line"):].splitlines()
    assert len(log) == launch.LOG_LINES == 2000
    assert log[0] == "pip: line 102" and log[-2] == "pip: line 2100" and log[-1] == "run: last"
    assert "held: from another comm" not in text
    assert out["trapped"] == []


def test_a_slot_that_is_not_a_kernel_id_opens_nothing(tmp_path):
    out = run_node(tmp_path, panel_js("../../api/terminals"), {"do": [["snap", "s"]]})
    assert out["sockets"] == [] and out["snap"][0]["text"].startswith("bella launch panel: error: no kernel id")


# --- TESTBED.md step 0 ----------------------------------------------------------------------------------------------------

STEP0_VENV = re.compile(r'(?m)^_venv = "([^"]*)"  # image\.toml session_venv$')


def step0_cell(venv: str | None = None) -> str:
    """TESTBED.md step 0's cell as typed; with `venv`, its session_venv constant set to that path (a test kernel runs
    this suite's own venv, not /tmp/venv-sesion; tests/test_kernel_python.py holds the constant to image.toml)."""
    text = (lib.BELLA / "TESTBED.md").read_text()
    step0 = text[text.index("## Step 0"):text.index("## Start")]
    block = step0[step0.index("   ```python\n") + len("   ```python\n"):step0.index("\n   ```\n")]
    lines = block.split("\n")
    assert all(ln.startswith("   ") for ln in lines)
    cell = "\n".join(ln[3:] for ln in lines)
    if venv is None:
        return cell
    assert len(STEP0_VENV.findall(cell)) == 1
    return STEP0_VENV.sub(lambda _: f"_venv = {json.dumps(venv)}  # image.toml session_venv", cell)


def kernel_line(venv: str = sys.prefix, exe: str = sys.executable) -> str:
    """Step 0's first line for a kernel started as `exe` (this interpreter, as the test kernelspecs start it)."""
    return f"bella step0: kernel python {exe} prefix {venv} venv {venv} ok"


STEP0_HEAD = ("display(Javascript(\"const KID = \" + json.dumps(_kid) + \";\\nconst PY = \" + "
              "json.dumps(\"; \".join(_py)) + \";\\n\" + r\'\'\'\n")


def step0_js(kid: str = KID, py: str = "sealed ok; probe registered") -> str:
    cell = step0_cell()
    assert cell.count(STEP0_HEAD) == 1 and cell.endswith("\n\'\'\'))")
    return (f"const KID = {json.dumps(kid)};\nconst PY = {json.dumps(py)};\n" +
            cell[cell.index(STEP0_HEAD) + len(STEP0_HEAD):-len("\n\'\'\'))")])


def connect_section(js: str) -> str:
    return js[js.index(CONNECT_START):js.index(CONNECT_END) + len(CONNECT_END)]


def test_guide_step_0_runs_the_panels_own_connect_code():
    assert connect_section(step0_js()) == connect_section(JS)
    compile(step0_cell(), "step0", "exec")
    assert "bella_probe" in step0_cell() and "register_target" in step0_cell()


SUMMARY = re.compile(
    r"bella step0: js ok (?P<config>config|noconfig); app (?P<app>\S+ \S+ (?:lab|notebook|unknown)); "
    r"globals (?P<globals>\S+); rtc collaborative=(?P<rtc>\S+); python (?P<py>[^;]+(?:; [^;]+)?); "
    r"legacy (?P<legacy>[^;]+); v1 (?P<v1>[^;]+); sessions (?P<sessions>\S+); terminals (?P<terminals>\S+); "
    r"ms (?P<ms>\d+)")


def summary(out: dict) -> re.Match:
    lines = [ln for ln in out["text"].splitlines() if ln.startswith("bella step0:")]
    assert len(lines) == 1, out["text"]
    m = SUMMARY.fullmatch(lines[0])
    assert m, lines[0]
    return m


@pytest.mark.parametrize("digest", ["right", "wrong"])
def test_guide_step_0_probe_prints_comm_ok_only_on_the_right_digest(tmp_path, digest):
    """Both probes on a fake page: legacy and v1 each send kernel_info_request then comm_open; the kernel's answers
    finish them, and the one summary line reports each, the page, the sessions listing and terminals."""
    steps = [["open", 0], ["open", 1], ["info", 0], ["answer", digest, 0], ["info", 1], ["answer", digest, 1],
             ["wait", 60], ["snap", "done"]]
    config = {"baseUrl": "/user/x/", "appName": "JupyterLab", "appVersion": "4.4.1", "token": "tok-never-shown"}
    out = run_node(tmp_path, step0_js(), {"do": steps, "terminals": digest == "right", "config": config,
                                          "sessions": [{"kernel": {"id": KID}}], "globals": {"jupyterapp": {}}})
    assert [s["protocols"] for s in out["sockets"]] == [None, ["v1.kernel.websocket.jupyter.org"]]
    for i in (0, 1):
        info, opened = frames(out, i)
        assert info["header"]["msg_type"] == "kernel_info_request"
        assert opened["content"]["target_name"] == "bella_probe"
        assert re.fullmatch(r"[0-9a-f]{32}", opened["content"]["data"]["nonce"])
    m = summary(out)
    assert m["config"] == "config" and m["app"] == "JupyterLab 4.4.1 lab" and m["rtc"] == "absent"
    assert m["globals"] == "jupyterapp=yes,jupyterlab=no,IPython=no,require=no"
    assert m["py"] == "sealed ok; probe registered" and m["sessions"] == "listed"
    want = "ok" if digest == "right" else "mismatch"
    for name in ("legacy", "v1"):
        assert m[name] == f'open=yes proto="" info=yes comm={want} close=-', m[name]
    assert m["terminals"] == ("yes" if digest == "right" else "no") and int(m["ms"]) < 6000
    assert sorted(out["fetch"]) == ["/user/x/api/sessions", "/user/x/api/terminals"] and out["trapped"] == []
    assert "tok-never-shown" not in json.dumps(out)
    assert re.fullmatch(rf"ws://lab\.example:8888/user/x/api/kernels/{KID}/channels\?session_id=[0-9a-f]{{32}}",
                        out["sockets"][0]["url"])


def test_guide_step_0_reports_a_server_close_and_times_out_without_a_reply(tmp_path):
    """A testbed launch's shape: the socket opens and the server closes it with no reply. The close is reported with
    its code, reason, cleanness and time since open; a probe that hears nothing times out; the line still prints."""
    steps = [["open", 0], ["server-close", 0, 1011, "kernel gone", False], ["wait", 6500], ["snap", "done"]]
    out = run_node(tmp_path, step0_js(), {"do": steps, "config": None, "pathname": "/tree"})
    m = summary(out)
    assert m["config"] == "noconfig" and m["app"] == "absent absent notebook"
    assert re.fullmatch(r'open=yes proto="" info=no comm=no close=1011/"kernel gone"/unclean/\d+ms', m["legacy"])
    assert m["v1"] == 'open=no proto=- info=no comm=no close=-', m["v1"]  # never opened: the 5 s probe timeout
    assert 5000 <= int(m["ms"]) < 6500 and m["sessions"] == "not-listed"


# --- against a real jupyter_server -----------------------------------------------------------------------------------

# The page, minimally: a DOM for the output, the page config, window.location of a JupyterLab notebook under a hub-style
# base_url, node's own WebSocket (undici) and fetch, relative URLs resolved against the server's origin as a browser
# does. Prints the element's text once `wait_for` appears in it, or after 15 s.
REAL_HARNESS = r"""
"use strict";
const fs = require("fs");
const code = fs.readFileSync(process.argv[2], "utf8");
const cfg = JSON.parse(process.argv[3]);
class El {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.parent = null; this._text = "";
    this.attrs = {}; this.value = ""; this.disabled = false; this.scrollTop = 0; this.scrollHeight = 0; }
  appendChild(c) { if (c.parent) c.remove(); c.parent = this; this.children.push(c); return c; }
  remove() { if (this.parent) { this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; } }
  get firstChild() { return this.children[0] || null; }
  set textContent(v) { for (const c of this.children) c.parent = null; this.children = []; this._text = String(v); }
  get textContent() { return this._text + this.children.map((c) => c.textContent + "\n").join(""); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
}
const element = new El("div");
const document = {
  createElement: (t) => new El(t),
  getElementById: (id) => (id === "jupyter-config-data" ? {textContent: JSON.stringify(cfg.config)} : null),
};
const origin = new URL(cfg.origin);
const window = {location: {protocol: origin.protocol, host: origin.host, pathname: cfg.pathname}};
const pageFetch = (url, opts) => fetch(new URL(url, cfg.origin), opts);
new Function("element", "document", "window", "WebSocket", "fetch", code)(element, document, window, WebSocket,
  pageFetch);
const t0 = Date.now();
const poll = setInterval(() => {
  if (element.textContent.includes(cfg.wait_for) || Date.now() - t0 > 15000) {
    clearInterval(poll);
    process.stdout.write(JSON.stringify({text: element.textContent}));
    process.exit(0);
  }
}, 50);
"""

BASE = "/user/bella-test/"


class RealServer:
    """jupyter_server on localhost with a base_url prefix, auth off (the page's cookie auth is not what is measured),
    a python3 kernelspec for this interpreter, and a notebook session whose kernel the probes reach."""

    def __init__(self, tmp_path) -> None:
        import socket

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.origin = f"http://127.0.0.1:{self.port}"
        spec = tmp_path / "jupyter" / "kernels" / "python3"
        spec.mkdir(parents=True)
        (spec / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f",
                                                               "{connection_file}"],
                                                      "display_name": "Python 3", "language": "python"}))
        self.runtime = tmp_path / "runtime"
        self.runtime.mkdir()
        (tmp_path / "root").mkdir()
        env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "LANG": "C.UTF-8",
               "JUPYTER_PATH": str(tmp_path / "jupyter"), "JUPYTER_RUNTIME_DIR": str(self.runtime),
               "JUPYTER_CONFIG_DIR": str(tmp_path / "config"), "JUPYTER_DATA_DIR": str(tmp_path / "data"),
               "IPYTHONDIR": str(tmp_path / "ipython")}
        self.log = (tmp_path / "server.log").open("wb")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "jupyter_server", "--no-browser", "--ip=127.0.0.1", f"--port={self.port}",
             f"--ServerApp.base_url={BASE}", "--IdentityProvider.token=", "--ServerApp.password=",
             "--ServerApp.disable_check_xsrf=True", f"--ServerApp.root_dir={tmp_path / 'root'}"],
            env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)

    def call(self, method: str, path: str, body: dict | None = None):
        import urllib.request

        req = urllib.request.Request(self.origin + BASE + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=lib.T(30)) as r:
            return json.loads(r.read() or b"null")

    def wait(self) -> None:
        import time

        end = time.monotonic() + lib.T(90)
        while time.monotonic() < end:
            try:
                self.call("GET", "api/status")
                return
            except OSError:
                assert self.proc.poll() is None, "jupyter_server exited"
                time.sleep(0.3)
        raise AssertionError("jupyter_server did not answer within 90 s")

    def close(self) -> None:
        import signal

        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=lib.T(30))
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()


def run_in_kernel(connection_file: str, code: str) -> tuple[str, list[str]]:
    """`code` on the kernel through its connection file: (stdout, application/javascript displays)."""
    from jupyter_client import BlockingKernelClient

    kc = BlockingKernelClient(connection_file=connection_file)
    kc.load_connection_file()
    kc.start_channels()
    try:
        kc.wait_for_ready(timeout=lib.T(60))
        stdout, js = [], []

        def hook(msg):
            if msg["msg_type"] == "stream":
                stdout.append(msg["content"]["text"])
            elif msg["msg_type"] == "display_data" and "application/javascript" in msg["content"]["data"]:
                js.append(msg["content"]["data"]["application/javascript"])

        reply = kc.execute_interactive(code, timeout=lib.T(60), output_hook=hook)
        assert reply["content"]["status"] == "ok", reply["content"]
        return "".join(stdout), js
    finally:
        kc.stop_channels()


def run_page(tmp_path, code: str, server: RealServer, wait_for: str) -> str:
    (tmp_path / "page.js").write_text(REAL_HARNESS)
    (tmp_path / "code.js").write_text(code)
    cfg = {"origin": server.origin, "pathname": BASE + "lab/tree/p.ipynb", "wait_for": wait_for,
           "config": {"baseUrl": BASE, "appName": "JupyterLab", "appVersion": "test"}}
    r = subprocess.run([lib.node(), str(tmp_path / "page.js"), str(tmp_path / "code.js"), json.dumps(cfg)],
                       capture_output=True, text=True, timeout=lib.T(60))
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["text"]


# The kernel side of the panel for this test: answers a comm_open on bella_launch with a fixed status, as launch.py
# answers with its ready status.
PANEL_STUB = """
def _stub(comm, msg):
    comm.send({"status": "ready: stub"})
get_ipython().kernel.comm_manager.register_target("bella_launch", _stub)
"""


def with_protocols(code: str, protocols: list[str]) -> str:
    [line] = [ln for ln in code.splitlines() if ln.startswith("const PANEL_PROTOCOLS = ")]
    return code.replace(line, f"const PANEL_PROTOCOLS = {json.dumps(protocols)};")


def test_step_0_and_both_subprotocols_against_a_real_jupyter_server(tmp_path):
    """TESTBED.md step 0, as typed, against jupyter_server 2.21.1 under a base_url prefix: the Python half runs in the
    session's kernel, the JavaScript half in node with node's own WebSocket. On a stock server both subprotocols open,
    legacy negotiated as "" and v1 as v1.kernel.websocket.jupyter.org, and each gets a kernel_info_reply and the comm
    answer; the session lists the kernel. Then the panel itself connects under PANEL_PROTOCOLS and under the other
    choice and shows the kernel's status. A testbed launch's open-then-close is not reproduced under either."""
    if lib.node() is None:
        pytest.skip("node is not on PATH")
    server = RealServer(tmp_path)
    try:
        server.wait()
        sess = server.call("POST", "api/sessions", {"path": "p.ipynb", "name": "p.ipynb", "type": "notebook",
                                                    "kernel": {"name": "python3"}})
        kid = sess["kernel"]["id"]
        cf = str(server.runtime / f"kernel-{kid}.json")
        stdout, [js] = run_in_kernel(cf, step0_cell(sys.prefix))
        assert stdout == kernel_line() + "\nbella sealed ok; probe registered\n", stdout
        assert js.startswith(f'const KID = "{kid}";\n')
        text = run_page(tmp_path, js, server, "bella step0:")
        print(f"real jupyter_server: {text.strip()}")
        m = summary({"text": text})
        assert m["legacy"] == 'open=yes proto="" info=yes comm=ok close=-', m["legacy"]
        assert m["v1"] == 'open=yes proto="v1.kernel.websocket.jupyter.org" info=yes comm=ok close=-', m["v1"]
        assert m["sessions"] == "listed" and m["config"] == "config" and m["app"] == "JupyterLab test lab"
        assert m["py"] == "sealed ok; probe registered" and int(m["ms"]) < 6000
        assert m["globals"] == "jupyterapp=no,jupyterlab=no,IPython=no,require=no"

        run_in_kernel(cf, PANEL_STUB)
        other = [] if panel_protocols() else ["v1.kernel.websocket.jupyter.org"]
        for protocols in (panel_protocols(), other):
            text = run_page(tmp_path, with_protocols(panel_js(kid), protocols), server, "ready: stub")
            assert "bella launch panel: connected" in text and "ready: stub" in text, (protocols, text)
    finally:
        server.close()
