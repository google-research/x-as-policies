# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Single-file HTML episode replay exporter with zero third-party dependencies beyond numpy.

    trace = []
    res = xh.run_episode(host, episode, vision, trace=trace)
    xh.export_replay([dict(res, seed=1000, trace=trace)], "replay.html")

Frames are encoded directly to PNG using Python's stdlib ``zlib`` and embedded as data URIs, so the
resulting HTML file opens offline in any browser without a server or extra packages. Only public
observation fields (camera RGB, TCP pose, gripper opening, executed actions, outcomes, and rescue
triggers) are recorded; simulator diagnostics are never written.
"""
import base64
import html
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from x_harness.harness.vlm import png_bytes

_PLACEHOLDER_RE = re.compile(r"__(TITLE|DATA)__")
_DATA_URI_PREFIX = "data:image/png;base64,"


def rgb_to_png_data_uri(rgb):
    """Encode an (H, W, 3) RGB numpy array to a base64 PNG data URI using stdlib zlib."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] < 3:
        return None
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            finite = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            if finite.size and float(np.min(finite)) >= 0.0 and float(np.max(finite)) <= 1.0:
                arr = np.rint(finite * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = np.rint(finite).clip(0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return _DATA_URI_PREFIX + base64.b64encode(png_bytes(arr)).decode("ascii")


def _first_camera_rgb(obs):
    if not isinstance(obs, Mapping):
        return None
    cams = obs.get("cameras")
    if isinstance(cams, Mapping):
        for cam in cams.values():
            if isinstance(cam, Mapping) and cam.get("rgb") is not None:
                return cam["rgb"]
    images = obs.get("images")
    if isinstance(images, Mapping):
        for img in images.values():
            if img is not None:
                return img
    return obs.get("rgb")


def _finite_float(val, digits=4):
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, digits)


def _extract_arm_state(mapping):
    if not isinstance(mapping, Mapping):
        return None, None, None
    pose = None
    for key in ("xyz", "pos"):
        if mapping.get(key) is not None:
            vec = [_finite_float(v, 4) for v in np.asarray(mapping[key]).reshape(-1)[:3]]
            if len(vec) == 3 and all(v is not None for v in vec):
                pose = vec
                break
    gripper = None
    for key in ("gripper_opening_m", "gripper", "gripper_command"):
        if mapping.get(key) is not None:
            gripper = _finite_float(mapping[key], 4)
            if gripper is not None:
                break
    holding = mapping.get("holding")
    if holding is not None:
        holding = bool(holding)
    return pose, gripper, holding


def _extract_tcp(obs):
    if not isinstance(obs, Mapping):
        return None, None, None
    tcp = obs.get("tcp")
    if isinstance(tcp, Mapping):
        pose, gripper, holding = _extract_arm_state(tcp)
        if pose is not None or gripper is not None or holding is not None:
            return pose, gripper, holding
        for arm in ("left", "right"):
            if isinstance(tcp.get(arm), Mapping):
                pose, gripper, holding = _extract_arm_state(tcp[arm])
                if pose is not None or gripper is not None or holding is not None:
                    return pose, gripper, holding
    for arm in ("left", "right"):
        if isinstance(obs.get(arm), Mapping):
            pose, gripper, holding = _extract_arm_state(obs[arm])
            if pose is not None or gripper is not None or holding is not None:
                return pose, gripper, holding
    return None, None, None


def capture_frame(obs, *, step=0, source="init", action=None, outcome=None, trigger=None, error=None):
    """Build one serializable replay frame from a public observation dict."""
    rgb = _first_camera_rgb(obs)
    pose, gripper, holding = _extract_tcp(obs)
    return {
        "step": int(step),
        "source": str(source),
        "trigger": str(trigger) if trigger else None,
        "error": str(error) if error else None,
        "action": _json_safe(action),
        "outcome": _json_safe(outcome),
        "xyz": pose,
        "gripper": gripper,
        "holding": holding,
        "image": rgb_to_png_data_uri(rgb) if rgb is not None else None,
    }


def _json_safe(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist()) if value.size <= 32 else f"<ndarray shape={list(value.shape)}>"
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items() if k not in ("rgb", "depth", "diagnostics")}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value[:32]]
    return str(value)


def _downsample_frames(frames, max_frames):
    if not max_frames or len(frames) <= max_frames:
        return list(frames), False
    if max_frames == 1:
        return [frames[0]], True
    keep = {0, len(frames) - 1}
    for i, fr in enumerate(frames):
        if isinstance(fr, dict) and fr.get("source") in ("rescue", "program_error"):
            keep.add(i)
    if len(keep) >= max_frames:
        ordered = sorted(keep)
        step = max(1, len(ordered) // max_frames)
        selected = ordered[::step][:max_frames - 1]
        if ordered[-1] not in selected:
            selected.append(ordered[-1])
        return [frames[i] for i in selected], True
    remaining = [i for i in range(len(frames)) if i not in keep]
    slots = max_frames - len(keep)
    stride = len(remaining) / float(slots)
    for k in range(slots):
        keep.add(remaining[min(len(remaining) - 1, int(k * stride))])
    return [frames[i] for i in sorted(keep)], True


def _safe_json_for_html(payload):
    raw = json.dumps(payload, allow_nan=False)
    return (raw.replace("&", "\\u0026")
               .replace("<", "\\u003c")
               .replace(">", "\\u003e")
               .replace("\u2028", "\\u2028")
               .replace("\u2029", "\\u2029"))


def export_replay(episodes, path, *, title=None, benchmark=None, task=None, max_frames=400):
    """Write a self-contained HTML replay viewer for one or more traced episodes.

    episodes: a report dict from ``evaluate(..., trace=True)``, a single episode result dict containing
    ``"trace"``, or a list of such episode dicts. ``max_frames`` caps frames per episode (preserving init,
    rescue, error, and final frames) to keep HTML files responsive in browsers. Returns the ``Path`` written.
    """
    if isinstance(episodes, dict) and "episodes" in episodes:
        benchmark = benchmark or episodes.get("benchmark")
        task = task or episodes.get("task")
        rows = list(episodes["episodes"])
    elif isinstance(episodes, dict):
        rows = [episodes]
    else:
        rows = list(episodes)

    payload = []
    for idx, row in enumerate(rows):
        raw_frames = list(row.get("trace") or [])
        frames, truncated = _downsample_frames(raw_frames, max_frames)
        entry = _json_safe({
            "index": idx,
            "seed": row.get("seed", idx),
            "status": str(row.get("status", "unknown")),
            "success": bool(row.get("success", False)),
            "steps": int(row.get("steps", len(raw_frames))),
            "budget": int(row.get("budget", 0)),
            "tier": str(row.get("tier", "offline")),
            "vlm_calls": int(row.get("vlm_calls", 0)),
            "program_error": row.get("program_error"),
            "truncated": truncated,
            "total_frames": len(raw_frames),
        })
        entry["frames"] = [_json_safe(frame) for frame in frames]
        payload.append(entry)

    heading = title or " · ".join(str(p) for p in ("X-Harness Replay", benchmark, task) if p)
    replacements = {
        "TITLE": html.escape(str(heading)),
        "DATA": _safe_json_for_html(payload),
    }
    doc = _PLACEHOLDER_RE.sub(lambda m: replacements[m.group(1)], _TEMPLATE)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #FAFBF8; --card: #FFFFFF; --soft: #F1F4F1; --ink: #172321;
    --muted: #5A6B67; --line: rgba(23,35,33,0.10); --accent: #0F766E;
    --amber: #C2571A; --err: #DC2626; --err-bg: #FEF2F2;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif;
         background: var(--bg); color: var(--ink); line-height: 1.5; }
  .wrap { max-width: 1020px; margin: 0 auto; padding: 28px 20px 48px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
           gap: 12px; margin-bottom: 20px; }
  h1 { margin: 0; font-size: 1.4rem; letter-spacing: -0.025em; }
  .meta { font-size: 0.86rem; color: var(--muted); }
  .ep-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
  .ep-btn { padding: 7px 14px; border-radius: 999px; border: 1px solid var(--line);
            background: var(--card); color: var(--ink); font-size: 0.84rem; font-weight: 600; cursor: pointer; }
  .ep-btn.active { background: var(--ink); color: #FFF; border-color: var(--ink); }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; }
  .badge.ok { background: #ECFDF5; color: var(--accent); }
  .badge.fail { background: var(--err-bg); color: var(--err); }
  .badge.rescue { background: #FFF7ED; color: var(--amber); }
  .grid { display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr); gap: 20px; align-items: start; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: 18px;
          box-shadow: 0 10px 30px rgba(0,0,0,0.03); }
  .frame-box { aspect-ratio: 4 / 3; background: var(--soft); border-radius: 12px; display: grid;
               place-items: center; overflow: hidden; margin-bottom: 14px; color: var(--muted); font-size: 0.9rem; }
  .frame-box img { width: 100%; height: 100%; object-fit: contain; }
  .frame-box img.is-pixel { image-rendering: pixelated; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .ctrl { padding: 6px 13px; border-radius: 999px; border: 1px solid var(--line); background: var(--soft);
          color: var(--ink); font-size: 0.82rem; font-weight: 600; cursor: pointer; }
  .ctrl.primary { background: var(--ink); color: #FFF; border-color: var(--ink); }
  input[type=range] { flex: 1; min-width: 120px; accent-color: var(--accent); }
  .kv { display: grid; grid-template-columns: 96px 1fr; gap: 6px 10px; font-size: 0.85rem; margin: 0 0 14px; }
  .kv dt { color: var(--muted); }
  .kv dd { margin: 0; font-family: ui-monospace, SFMono-Regular, monospace; word-break: break-word; }
  .err-box { margin: 0 0 14px; padding: 10px 12px; border-radius: 10px; background: var(--err-bg);
             border: 1px solid rgba(220,38,38,0.22); color: var(--err); font-family: ui-monospace, monospace;
             font-size: 0.8rem; white-space: pre-wrap; word-break: break-word; }
  .err-box[hidden] { display: none; }
  pre { margin: 0; padding: 12px; border-radius: 10px; background: var(--soft); font-size: 0.8rem;
        overflow-x: auto; line-height: 1.5; }
  .lbl { font-size: 0.78rem; font-weight: 600; color: var(--muted); margin: 12px 0 6px; text-transform: uppercase;
         letter-spacing: 0.04em; }
  .kbd-hint { margin-top: 10px; font-size: 0.76rem; color: var(--muted); }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>__TITLE__</h1>
    <div class="meta" id="summary"></div>
  </header>
  <div class="ep-bar" id="ep-bar"></div>
  <div class="grid">
    <div class="card">
      <div class="frame-box" id="frame-box">No camera frames recorded.</div>
      <div class="controls">
        <button class="ctrl primary" id="play-btn" type="button">Play</button>
        <button class="ctrl" id="prev-btn" type="button">&larr;</button>
        <input id="scrubber" type="range" min="0" max="0" value="0" />
        <button class="ctrl" id="next-btn" type="button">&rarr;</button>
        <span class="meta" id="frame-lbl">0 / 0</span>
      </div>
      <div class="kbd-hint">Space: play/pause &middot; Left/Right arrows: step frames</div>
    </div>
    <div class="card">
      <div class="err-box" id="err-box" hidden></div>
      <dl class="kv" id="kv"></dl>
      <div class="lbl">Action</div>
      <pre id="action-pre">-</pre>
      <div class="lbl">Outcome</div>
      <pre id="outcome-pre">-</pre>
    </div>
  </div>
</div>
<script id="replay-data" type="application/json">__DATA__</script>
<script>
const EPISODES = JSON.parse(document.getElementById("replay-data").textContent || "[]");
let epIdx = 0, fIdx = 0, timer = null;
const $ = (id) => document.getElementById(id);

function clearEl(el) { while (el.firstChild) el.removeChild(el.firstChild); }
function makeBadge(cls, text) {
  const s = document.createElement("span");
  s.className = "badge " + cls;
  s.textContent = text;
  return s;
}
function addRow(dl, label, content) {
  const dt = document.createElement("dt");
  dt.textContent = label;
  const dd = document.createElement("dd");
  if (Array.isArray(content)) {
    content.forEach((node) => dd.appendChild(typeof node === "string" ? document.createTextNode(node) : node));
  } else if (typeof content === "string") {
    dd.textContent = content;
  } else if (content) {
    dd.appendChild(content);
  }
  dl.appendChild(dt);
  dl.appendChild(dd);
}

function stop() { if (timer) { clearInterval(timer); timer = null; } $("play-btn").textContent = "Play"; }
function renderBar() {
  const wins = EPISODES.filter((e) => e && e.success).length;
  $("summary").textContent = `${EPISODES.length} episode(s) · ${wins}/${EPISODES.length} solved`;
  const bar = $("ep-bar");
  clearEl(bar);
  EPISODES.forEach((e, i) => {
    const btn = document.createElement("button");
    btn.className = "ep-btn" + (i === epIdx ? " active" : "");
    btn.type = "button";
    const rescues = (e.frames || []).filter((f) => f && f.source === "rescue").length;
    const tag = e.success ? "PASS" : String(e.status || "failed");
    btn.textContent = `Seed ${e.seed} · ${tag}` + (rescues ? ` · ${rescues} rescue` : "");
    btn.onclick = () => { stop(); epIdx = i; fIdx = 0; renderBar(); renderFrame(); };
    bar.appendChild(btn);
  });
}

function renderFrame() {
  const ep = EPISODES[epIdx];
  const box = $("frame-box");
  const kv = $("kv");
  const errBox = $("err-box");
  clearEl(box);
  clearEl(kv);
  if (!ep) {
    box.textContent = "No episodes recorded.";
    errBox.hidden = true;
    $("scrubber").max = "0";
    $("scrubber").value = "0";
    $("frame-lbl").textContent = "0 / 0";
    $("action-pre").textContent = "-";
    $("outcome-pre").textContent = "-";
    return;
  }
  const frames = Array.isArray(ep.frames) ? ep.frames : [];
  const max = Math.max(0, frames.length - 1);
  fIdx = Math.min(max, Math.max(0, fIdx));
  $("scrubber").max = String(max);
  $("scrubber").value = String(fIdx);
  $("frame-lbl").textContent = frames.length
    ? `${fIdx + 1} / ${frames.length}` + (ep.truncated ? ` (of ${ep.total_frames})` : "")
    : "0 / 0";
  const fr = frames[fIdx] || null;
  if (fr && typeof fr.image === "string" && fr.image.startsWith("data:image/png;base64,")) {
    const img = document.createElement("img");
    img.src = fr.image;
    img.alt = `Step ${fr.step}`;
    img.onload = () => { img.classList.toggle("is-pixel", img.naturalWidth > 0 && img.naturalWidth <= 128); };
    box.appendChild(img);
  } else {
    box.textContent = "No camera frame.";
  }

  const errText = (fr && fr.error) || ep.program_error || "";
  if (errText) {
    errBox.hidden = false;
    errBox.textContent = "ProgramError: " + String(errText);
  } else {
    errBox.hidden = true;
    errBox.textContent = "";
  }

  const statusBadge = ep.success ? makeBadge("ok", "success") : makeBadge("fail", String(ep.status));
  addRow(kv, "Status", [statusBadge, ` · tier: ${ep.tier} · VLM calls: ${ep.vlm_calls}`]);
  addRow(kv, "Step", `${fr ? fr.step : 0} / ${ep.budget}`);
  if (fr && fr.source === "rescue") {
    addRow(kv, "Source", makeBadge("rescue", `rescue (${fr.trigger || "fault"})`));
  } else if (fr && fr.source === "program_error") {
    addRow(kv, "Source", makeBadge("fail", "program_error"));
  } else {
    addRow(kv, "Source", fr ? String(fr.source) : "-");
  }
  addRow(kv, "TCP xyz", fr && fr.xyz ? JSON.stringify(fr.xyz) : "-");
  const gripParts = [];
  if (fr && fr.gripper !== null && fr.gripper !== undefined) gripParts.push(String(fr.gripper));
  if (fr && fr.holding !== null && fr.holding !== undefined) gripParts.push(fr.holding ? "holding" : "open");
  addRow(kv, "Gripper", gripParts.length ? gripParts.join(" · ") : "-");

  $("action-pre").textContent = fr && fr.action ? JSON.stringify(fr.action, null, 2) : "(initial observation)";
  $("outcome-pre").textContent = fr && fr.outcome ? JSON.stringify(fr.outcome, null, 2) : "-";
}

function togglePlay() {
  if (timer) { stop(); return; }
  const frames = (EPISODES[epIdx] && EPISODES[epIdx].frames) || [];
  if (frames.length <= 1) return;
  $("play-btn").textContent = "Pause";
  timer = setInterval(() => {
    fIdx = (fIdx + 1) % frames.length;
    renderFrame();
  }, 380);
}

$("play-btn").onclick = togglePlay;
$("prev-btn").onclick = () => { stop(); fIdx -= 1; renderFrame(); };
$("next-btn").onclick = () => { stop(); fIdx += 1; renderFrame(); };
$("scrubber").oninput = (e) => { stop(); fIdx = Number(e.target.value); renderFrame(); };
document.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowLeft") { stop(); fIdx -= 1; renderFrame(); }
  else if (e.key === "ArrowRight") { stop(); fIdx += 1; renderFrame(); }
});
renderBar();
renderFrame();
</script>
</body>
</html>
"""
