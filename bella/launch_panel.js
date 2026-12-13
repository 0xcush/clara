// bella launch panel. launch.py displays this file as application/javascript, with the kernel id slot filled from the
// kernel's connection file; preflight.py --live admits it in a saved notebook only as this text, slot excepted.
// JupyterLab and Notebook 7 evaluate it in the page with `element` bound to the output node. It opens its own
// websocket to this kernel (same-origin cookie auth, no token), opens a comm on the bella_launch target and shows the
// kernel's log lines and status. Secondary key entry: on the testbed this websocket opens and is closed with no reply
// (a testbed launch); the sealed paste is the primary path (launch.py). The secrets blob exists in the page only as the
// value of the password input until Submit, which clears the value and removes the input before the one comm
// message carrying it is sent. Nothing here writes storage, the console or any URL but the kernel channels.
"use strict";
const KERNEL_ID = "__BELLA_KERNEL_ID__";
const MSG = {"target": "bella_launch", "blob": "blob", "line": "line", "status": "status", "ready": "ready", "held": "held", "refused": "refused"};
const LOG_LINES = 2000;

// <bella-connect> TESTBED.md step 0 runs this section verbatim (tests/test_launch_panel.py pins it).
// Both kernel websocket framings: legacy JSON text frames, and jupyter_server's binary v1.kernel.websocket.jupyter.org
// (little-endian uint64 offset count, offsets, then channel, header, parent_header, metadata, content). The framing
// follows ws.protocol, the subprotocol the server selected; a server that selects none speaks legacy.
const BELLA_V1 = "v1.kernel.websocket.jupyter.org";
function bellaUid() {
  const b = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
}
function bellaBase() {
  const cfg = document.getElementById("jupyter-config-data");
  let base = "/";
  try {
    const v = cfg ? JSON.parse(cfg.textContent).baseUrl : "";
    if (typeof v === "string" && v !== "") base = v;
  } catch (e) {
    base = "/";
  }
  if (!base.startsWith("/")) base = "/" + base;
  return base.endsWith("/") ? base : base + "/";
}
function bellaChannelsUrl(kernelId, sid) {
  const scheme = window.location.protocol === "https:" ? "wss://" : "ws://";
  return scheme + window.location.host + bellaBase() + "api/kernels/" + encodeURIComponent(kernelId) +
    "/channels?session_id=" + sid;
}
function bellaFrame(v1, sid, type, content) {
  const header = {msg_id: bellaUid(), msg_type: type, username: "", session: sid, date: new Date().toISOString(),
    version: "5.3"};
  if (!v1) {
    return JSON.stringify({header: header, parent_header: {}, metadata: {}, content: content, channel: "shell",
      buffers: []});
  }
  const enc = new TextEncoder();
  const parts = [enc.encode("shell"), ...[header, {}, {}, content].map((p) => enc.encode(JSON.stringify(p)))];
  const n = parts.length + 1;
  const offsets = [8 * (n + 1)];
  for (const p of parts) offsets.push(offsets[offsets.length - 1] + p.length);
  const out = new Uint8Array(offsets[offsets.length - 1]);
  const view = new DataView(out.buffer);
  view.setBigUint64(0, BigInt(n), true);
  offsets.forEach((o, i) => view.setBigUint64(8 * (i + 1), BigInt(o), true));
  parts.forEach((p, i) => out.set(p, offsets[i]));
  return out;
}
function bellaParse(data) {
  try {
    if (typeof data === "string") return JSON.parse(data);
    const buf = new Uint8Array(data);
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const n = Number(view.getBigUint64(0, true));
    if (n < 6 || n > 64 || buf.length < 8 * (n + 1)) return null;
    const off = [];
    for (let i = 0; i < n; i++) off.push(Number(view.getBigUint64(8 * (i + 1), true)));
    const dec = new TextDecoder();
    const part = (i) => dec.decode(buf.subarray(off[i], off[i + 1]));
    return {channel: part(0), header: JSON.parse(part(1)), parent_header: JSON.parse(part(2)),
      metadata: JSON.parse(part(3)), content: JSON.parse(part(4))};
  } catch (e) {
    return null;
  }
}
function bellaConnect(kernelId, protocols, target, data, on) {
  const sid = bellaUid();
  const commId = bellaUid();
  let v1 = false;
  let opened = 0;
  on.state("connecting");
  const url = bellaChannelsUrl(kernelId, sid);
  const ws = protocols.length ? new WebSocket(url, protocols) : new WebSocket(url);
  ws.binaryType = "arraybuffer";
  const send = (type, content) => ws.send(bellaFrame(v1, sid, type, content));
  ws.onopen = () => {
    v1 = ws.protocol === BELLA_V1;
    opened = Date.now();
    on.state("connected", ws.protocol);
    send("kernel_info_request", {});
    send("comm_open", {comm_id: commId, target_name: target, data: data});
  };
  ws.onmessage = (ev) => {
    const m = bellaParse(ev.data);
    if (!m || !m.header || !m.content) return;
    if (m.channel === "shell" && m.header.msg_type === "kernel_info_reply") {
      on.state("kernel_info_reply");
      return;
    }
    if (m.channel !== "iopub") return;
    const own = m.content.comm_id === commId;
    if (m.header.msg_type === "comm_msg" && m.content.data && typeof m.content.data === "object") {
      on.data(own, m.content.data);
    } else if (m.header.msg_type === "comm_close" && own) {
      on.state("closed by the kernel");
    }
  };
  ws.onclose = (ev) => on.state("closed", {code: ev.code, reason: String(ev.reason || "").slice(0, 60),
    clean: !!ev.wasClean, ms: opened ? Date.now() - opened : -1});
  ws.onerror = () => on.state("error");
  return {
    send: (d) => send("comm_msg", {comm_id: commId, data: d}),
    open: () => ws.readyState === 1,
    close: () => ws.close(),
  };
}
// </bella-connect>

// The subprotocols the panel offers: v1 first, as JupyterLab does; a server without it selects none and the socket
// speaks legacy. tests/test_launch_panel.py runs both against a real jupyter_server.
const PANEL_PROTOCOLS = [BELLA_V1];

const root = document.createElement("div");
const stateLine = document.createElement("div");
const statusLine = document.createElement("div");
const entry = document.createElement("div");
const logArea = document.createElement("pre");
logArea.setAttribute("style", "max-height: 24em; overflow: auto; margin: 0.5em 0 0 0;");
root.appendChild(stateLine);
root.appendChild(entry);
root.appendChild(statusLine);
root.appendChild(logArea);
element.appendChild(root);

const lines = [];
let conn = null;
let submit = null;

function setState(s) {
  if (s === "kernel_info_reply") return;
  stateLine.textContent = "bella launch panel: " + s;
  if (submit) submit.disabled = !(conn && conn.open());
}

function addLines(text) {
  for (const ln of text.split("\n")) lines.push(ln);
  if (lines.length > LOG_LINES) lines.splice(0, lines.length - LOG_LINES);
  logArea.textContent = lines.join("\n");
  logArea.scrollTop = logArea.scrollHeight;
}

function showEntry() {
  while (entry.firstChild) entry.firstChild.remove();
  const input = document.createElement("input");
  input.type = "password";
  input.autocomplete = "new-password";
  input.setAttribute("autocomplete", "new-password");
  input.spellcheck = false;
  input.placeholder = "secrets blob";
  const go = document.createElement("button");
  go.textContent = "Submit";
  go.disabled = !(conn && conn.open());
  go.onclick = () => {
    if (!(conn && conn.open()) || input.value === "") return;
    const value = input.value;
    input.value = "";
    input.remove();
    go.remove();
    submit = null;
    statusLine.textContent = "sent; waiting for the kernel";
    conn.send({[MSG.blob]: value});
  };
  entry.appendChild(input);
  entry.appendChild(go);
  submit = go;
}

function onStatus(s) {
  statusLine.textContent = s;
  if (s.startsWith(MSG.ready) || s.startsWith(MSG.refused)) {
    showEntry();
  } else if (s.startsWith(MSG.held)) {
    while (entry.firstChild) entry.firstChild.remove();
    submit = null;
  }
}

if (/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(KERNEL_ID)) {
  // The log is broadcast on iopub: a panel shown by a later run of the cell gets the lines of a launch that writes to
  // an earlier panel's comm, whose output the rerun cleared. Status and the entry follow this panel's own comm only.
  conn = bellaConnect(KERNEL_ID, PANEL_PROTOCOLS, MSG.target, {}, {
    state: setState,
    data: (own, d) => {
      if (typeof d[MSG.line] === "string") addLines(d[MSG.line]);
      if (own && typeof d[MSG.status] === "string") onStatus(d[MSG.status]);
    },
  });
} else {
  setState("error: no kernel id");
}
