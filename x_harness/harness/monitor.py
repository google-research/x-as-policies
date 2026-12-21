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
"""Zero-dependency local web monitor for X-Harness runs, evolution rounds, frozen manifests, and HTML replays.

    xharness monitor [root_dir] --port 8770

Discovers FROZEN.json manifests, incremental *.rounds.json evolution histories, `xharness run --out` JSON reports,
and self-contained `export_replay` HTML files under `root_dir`, serving an offline dashboard with Server-Sent Events
(SSE) live refresh. Binds 127.0.0.1 by default; any non-loopback --host requires --token or XHARNESS_MONITOR_TOKEN.
"""
import hashlib
import hmac
import html as _html
import ipaddress
import json
import os
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

TOKEN_ENV = "XHARNESS_MONITOR_TOKEN"
PRUNE_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache",
})
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_REPLAY_PROBE_BYTES = 16 * 1024
MAX_REPLAY_READ_BYTES = 16 * 1024 * 1024
_REPLAY_MARKER = b'id="replay-data"'
_REPLAY_SCRIPT_RE = re.compile(
    r'<script\s+id=["\']replay-data["\'][^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.DOTALL | re.IGNORECASE)


def is_loopback(host):
    """True when host resolves to localhost or a loopback IPv4/IPv6 address."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _opaque_id(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _safe_resolved(path, root_resolved):
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


def _read_json(path, max_bytes=MAX_JSON_BYTES):
    try:
        if path.stat().st_size > max_bytes:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _extract_replay_meta(path):
    """Return lightweight summary dict from an export_replay HTML file, or None if not a replay."""
    try:
        size = path.stat().st_size
        if size <= 0 or size > MAX_REPLAY_READ_BYTES:
            return None
        with open(path, "rb") as f:
            head = f.read(MAX_REPLAY_PROBE_BYTES)
        if _REPLAY_MARKER not in head:
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = _REPLAY_SCRIPT_RE.search(text)
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except ValueError:
        return None
    if isinstance(payload, list):
        raw_eps = payload
        meta_doc = {}
    elif isinstance(payload, dict) and isinstance(payload.get("episodes"), list):
        raw_eps = payload["episodes"]
        meta_doc = payload
    else:
        return None
    tm = _TITLE_RE.search(text[:MAX_REPLAY_PROBE_BYTES])
    title = _html.unescape(tm.group(1).strip()) if tm else (meta_doc.get("title") or path.name)
    bm = str(meta_doc.get("benchmark") or "")
    task = str(meta_doc.get("task") or "")
    if not bm and " · " in title:
        parts = [p.strip() for p in title.split(" · ")]
        if len(parts) >= 3 and parts[0].lower().startswith("x-harness"):
            bm, task = parts[1], parts[2]
    episodes = []
    rescue_triggers = 0
    tier = str(meta_doc.get("tier") or "")
    for ep in raw_eps:
        if not isinstance(ep, dict):
            continue
        if not tier and ep.get("tier"):
            tier = str(ep["tier"])
        frames = ep.get("frames") if isinstance(ep.get("frames"), list) else []
        triggers = (ep.get("rescue") or {}).get("triggers") if isinstance(ep.get("rescue"), dict) else None
        if isinstance(triggers, list):
            trig_n = len(triggers)
        else:
            trig_n = sum(1 for fr in frames if isinstance(fr, dict) and fr.get("source") == "rescue")
        rescue_triggers += trig_n
        episodes.append({
            "seed": ep.get("seed"),
            "status": ep.get("status"),
            "success": bool(ep.get("success")),
            "steps": ep.get("steps"),
            "budget": ep.get("budget"),
            "vlm_calls": ep.get("vlm_calls", 0),
            "program_error": ep.get("program_error"),
            "rescue_triggers": trig_n,
            "frames_n": len(frames),
        })
    n = len(episodes)
    successes = sum(1 for e in episodes if e["success"])
    return {
        "title": title,
        "benchmark": bm,
        "task": task,
        "split": str(meta_doc.get("split") or ""),
        "tier": tier or "offline",
        "successes": successes,
        "n": n,
        "rate": (successes / n) if n else None,
        "rescue_triggers": rescue_triggers,
        "episodes": episodes,
    }


def _round_curve(history):
    """Build compact round-by-round SR & verdict points from a .rounds.json list."""
    points = []
    best_rate = None
    total_rounds = 0
    for item in history:
        if not isinstance(item, dict) or "round" not in item:
            continue
        rnd = int(item.get("round", 0))
        verdict = str(item.get("verdict") or "")
        if rnd == 0:
            scores = item.get("scores") or {}
            start_key = verdict.split(":", 1)[1] if ":" in verdict else ""
            st = scores.get(start_key) or (next(iter(scores.values())) if isinstance(scores, dict) and scores else {})
            rate = st.get("rate") if isinstance(st, dict) else None
            best_rate = rate
            points.append({
                "round": 0, "verdict": verdict, "candidate_rate": rate, "champion_rate": best_rate,
                "successes": st.get("successes") if isinstance(st, dict) else None,
                "n": st.get("n") if isinstance(st, dict) else None,
                "fixed": [], "regressed": [], "problem": None,
            })
        else:
            total_rounds += 1
            after = item.get("after") if isinstance(item.get("after"), dict) else None
            before = item.get("before") if isinstance(item.get("before"), dict) else None
            cand_rate = after.get("rate") if after else None
            accepted = verdict in ("promoted", "promoted_on_progress", "ungated")
            if accepted and cand_rate is not None:
                best_rate = cand_rate
            elif best_rate is None and before is not None:
                best_rate = before.get("rate")
            points.append({
                "round": rnd, "verdict": verdict, "candidate_rate": cand_rate, "champion_rate": best_rate,
                "successes": after.get("successes") if after else None,
                "n": after.get("n") if after else (before.get("n") if before else None),
                "fixed": list(item.get("fixed") or []),
                "regressed": list(item.get("regressed") or []),
                "problem": item.get("problem"),
            })
    return points, best_rate, total_rounds


def _compact_episodes(raw_eps):
    out = []
    rescue_triggers = 0
    for ep in raw_eps or []:
        if not isinstance(ep, dict):
            continue
        rescue = ep.get("rescue") if isinstance(ep.get("rescue"), dict) else {}
        triggers = rescue.get("triggers") if isinstance(rescue.get("triggers"), list) else []
        rescue_triggers += len(triggers)
        out.append({
            "seed": ep.get("seed"),
            "status": ep.get("status"),
            "success": bool(ep.get("success")),
            "steps": ep.get("steps"),
            "budget": ep.get("budget"),
            "vlm_calls": ep.get("vlm_calls", 0),
            "program_error": ep.get("program_error"),
            "rescue_triggers": len(triggers),
        })
    return out, rescue_triggers


def _walk_candidates(root, *, max_depth=8, max_files=2000):
    """Stat-only walk under resolved root returning (signature, frozen, rounds, json, html) candidate lists."""
    if not root.exists():
        return "missing", [], [], [], []

    frozen_files = []
    rounds_files = []
    json_files = []
    html_files = []
    sig_parts = []
    seen_files = 0
    root_parts = len(root.parts)

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        depth = len(cur.parts) - root_parts
        dirnames[:] = sorted(d for d in dirnames if d not in PRUNE_DIRS and not (cur / d).is_symlink())
        if depth >= max_depth:
            dirnames[:] = []
        for fn in sorted(filenames):
            if seen_files >= max_files:
                break
            p = cur / fn
            if p.is_symlink():
                continue
            low = fn.lower()
            if not (low.endswith(".json") or low.endswith(".html")):
                continue
            seen_files += 1
            resolved = _safe_resolved(p, root)
            if resolved is None:
                continue
            try:
                st = resolved.stat()
            except OSError:
                continue
            rel = resolved.relative_to(root).as_posix()
            sig_parts.append(f"{rel}:{st.st_mtime_ns}:{st.st_size}")
            if fn == "FROZEN.json":
                frozen_files.append((resolved, rel, st.st_mtime))
            elif low.endswith(".rounds.json"):
                rounds_files.append((resolved, rel, st.st_mtime))
            elif low.endswith(".json"):
                json_files.append((resolved, rel, st.st_mtime))
            elif low.endswith(".html"):
                html_files.append((resolved, rel, st.st_mtime))
        if seen_files >= max_files:
            break

    signature = hashlib.sha256("\n".join(sig_parts).encode("utf-8")).hexdigest()[:16]
    return signature, frozen_files, rounds_files, json_files, html_files


def _tree_signature(root_dir, *, max_depth=8, max_files=2000):
    """Lightweight stat-only directory signature (no file body reads or JSON/HTML parsing)."""
    return _walk_candidates(Path(root_dir).resolve(), max_depth=max_depth, max_files=max_files)[0]


def scan_runs(root_dir, *, max_depth=8, max_files=2000):
    """Discover FROZEN.json, *.rounds.json, run JSON reports, and HTML replays under root_dir."""
    root = Path(root_dir).resolve()
    if not root.exists():
        return {"root": str(root), "signature": "missing", "runs": [], "by_id": {}, "replay_paths": {}}

    signature, frozen_files, rounds_files, json_files, html_files = _walk_candidates(
        root, max_depth=max_depth, max_files=max_files,
    )

    runs = []
    by_id = {}
    replay_paths = {}
    replay_id_by_path = {}
    claimed_rounds = set()

    # 1. HTML replays first so run reports can cross-link replay_id
    for resolved, rel, mtime in html_files:
        meta = _extract_replay_meta(resolved)
        if meta is None:
            continue
        rid = _opaque_id(rel)
        replay_paths[rid] = resolved
        replay_id_by_path[resolved] = rid
        detail = {
            "id": rid,
            "kind": "replay",
            "name": meta["title"],
            "rel_path": rel,
            "benchmark": meta["benchmark"],
            "task": meta["task"],
            "split": meta["split"],
            "tier": meta["tier"],
            "status": "completed",
            "successes": meta["successes"],
            "n": meta["n"],
            "rate": meta["rate"],
            "rescue_triggers": meta["rescue_triggers"],
            "replay_id": rid,
            "mtime": mtime,
            "episodes": meta["episodes"],
        }
        summary = {k: v for k, v in detail.items() if k != "episodes"}
        runs.append(summary)
        by_id[rid] = detail

    # 2. FROZEN.json manifests (link sibling *.rounds.json if present)
    for resolved, rel, mtime in frozen_files:
        doc = _read_json(resolved)
        if not isinstance(doc, dict) or not isinstance(doc.get("programs"), dict):
            continue
        bm = str(doc.get("benchmark") or "")
        task = str(doc.get("task") or "")
        for prog_name, entry in sorted(doc["programs"].items()):
            if not isinstance(entry, dict):
                continue
            rid = _opaque_id(f"{rel}#{prog_name}")
            rounds_candidate = resolved.parent / (Path(prog_name).stem + ".rounds.json")
            rounds_resolved = _safe_resolved(rounds_candidate, root) if rounds_candidate.exists() else None
            points, best_rate, rounds_run = [], None, entry.get("rounds_run") or 0
            if rounds_resolved is not None:
                raw_rounds = _read_json(rounds_resolved)
                if isinstance(raw_rounds, list):
                    claimed_rounds.add(rounds_resolved)
                    points, best_rate, rounds_run = _round_curve(raw_rounds)
            final = (entry.get("scores") or {}).get("final") if isinstance(entry.get("scores"), dict) else None
            if not isinstance(final, dict):
                final = entry.get("train_score") if isinstance(entry.get("train_score"), dict) else {}
            rate = final.get("rate") if isinstance(final, dict) and final.get("rate") is not None else best_rate
            vlm = entry.get("vlm") if isinstance(entry.get("vlm"), dict) else {}
            model = vlm.get("model") or entry.get("author") or ""
            detail = {
                "id": rid,
                "kind": "frozen",
                "name": prog_name,
                "rel_path": f"{rel}#{prog_name}",
                "benchmark": bm,
                "task": task,
                "form": entry.get("form") or "freeform",
                "tier": entry.get("tier") or "offline",
                "model": model,
                "status": "frozen",
                "successes": final.get("successes") if isinstance(final, dict) else None,
                "n": final.get("n") if isinstance(final, dict) else None,
                "rate": rate,
                "rounds_run": rounds_run,
                "vlm_calls": entry.get("vlm_calls", 0),
                "sha256": entry.get("sha256"),
                "frozen_at": entry.get("frozen_at"),
                "mtime": mtime,
                "rounds": points,
                "manifest": entry,
            }
            summary = {k: v for k, v in detail.items() if k not in ("rounds", "manifest")}
            runs.append(summary)
            by_id[rid] = detail

    # 3. Standalone / in-progress *.rounds.json
    for resolved, rel, mtime in rounds_files:
        if resolved in claimed_rounds:
            continue
        raw = _read_json(resolved)
        if not isinstance(raw, list) or not raw or not isinstance(raw[0], dict) or "round" not in raw[0]:
            continue
        r0 = raw[0]
        points, best_rate, rounds_run = _round_curve(raw)
        sibling_py = resolved.with_name(resolved.name[: -len(".rounds.json")] + ".py")
        status = "completed" if sibling_py.exists() else "running"
        last_pt = points[-1] if points else {}
        rid = _opaque_id(rel)
        detail = {
            "id": rid,
            "kind": "evolution",
            "name": resolved.name[: -len(".rounds.json")],
            "rel_path": rel,
            "benchmark": str(r0.get("benchmark") or ""),
            "task": str(r0.get("task") or ""),
            "form": str(r0.get("form") or "freeform"),
            "model": str(r0.get("model") or ""),
            "tier": "offline",
            "status": status,
            "successes": last_pt.get("successes"),
            "n": last_pt.get("n"),
            "rate": best_rate,
            "rounds_run": rounds_run,
            "rounds_target": r0.get("rounds_target"),
            "mtime": mtime,
            "rounds": points,
        }
        summary = {k: v for k, v in detail.items() if k != "rounds"}
        runs.append(summary)
        by_id[rid] = detail

    # 4. Run JSON reports (`xharness run --out` or `replay_released_policy.py --out-json`)
    for resolved, rel, mtime in json_files:
        doc = _read_json(resolved)
        if not isinstance(doc, dict) or not isinstance(doc.get("episodes"), list):
            continue
        has_std = "successes" in doc and "n" in doc
        has_live = "live_successes" in doc and "live_n" in doc
        if not (has_std or has_live):
            continue
        episodes, rescue_triggers = _compact_episodes(doc["episodes"])
        n = int(doc["n"] if has_std else doc["live_n"])
        succ = int(doc["successes"] if has_std else doc["live_successes"])
        rate = doc.get("rate") if has_std else doc.get("live_sr")
        if rate is None and n:
            rate = succ / n
        linked_replay_id = None
        rep_raw = doc.get("replay") or doc.get("html_replay")
        if isinstance(rep_raw, str) and rep_raw:
            cand = Path(rep_raw)
            if not cand.is_absolute():
                cand = (resolved.parent / cand)
            rep_res = _safe_resolved(cand, root)
            if rep_res is None:
                rep_res = _safe_resolved(root / rep_raw, root)
            if rep_res in replay_id_by_path:
                linked_replay_id = replay_id_by_path[rep_res]
        rid = _opaque_id(rel)
        detail = {
            "id": rid,
            "kind": "run",
            "name": resolved.stem,
            "rel_path": rel,
            "benchmark": str(doc.get("benchmark") or ""),
            "task": str(doc.get("task") or ""),
            "split": str(doc.get("split") or ""),
            "tier": str(doc.get("tier") or doc.get("exec_tier") or "offline"),
            "program": str(doc.get("program") or doc.get("program_id") or ""),
            "status": "completed",
            "successes": succ,
            "n": n,
            "rate": rate,
            "vlm_calls": sum(int(e.get("vlm_calls") or 0) for e in episodes),
            "rescue_triggers": rescue_triggers,
            "replay_id": linked_replay_id,
            "created_at": doc.get("created_at"),
            "mtime": mtime,
            "episodes": episodes,
        }
        summary = {k: v for k, v in detail.items() if k != "episodes"}
        runs.append(summary)
        by_id[rid] = detail

    runs.sort(key=lambda r: (-float(r.get("mtime") or 0.0), r["rel_path"]))
    return {"root": str(root), "signature": signature, "runs": runs, "by_id": by_id, "replay_paths": replay_paths}


_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>X-Harness Monitor</title>
<style>
:root{--bg:#fafbf8;--card:#ffffff;--ink:#1d1d1f;--muted:#5c6066;--line:rgba(29,29,31,.12);--accent:#0071e3;--ok:#0f766e;--warn:#c2571a;--err:#d93025;--code:#f2f4f2}
[data-theme="dark"]{--bg:#0b0c0e;--card:#16181d;--ink:#f5f5f7;--muted:#9aa0a8;--line:rgba(255,255,255,.12);--accent:#2997ff;--ok:#30d1b8;--warn:#ff9f43;--err:#ff6961;--code:#1e2128}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;background:var(--bg);color:var(--ink);font-size:14px;line-height:1.45}
header{position:sticky;top:0;z-index:10;background:var(--card);border-bottom:1px solid var(--line);padding:12px 20px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header h1{margin:0;font-size:16px;letter-spacing:-.02em}
.pill{font-size:12px;padding:3px 9px;border-radius:999px;border:1px solid var(--line);color:var(--muted)}
.pill.live{color:var(--ok);border-color:var(--ok)}
.spacer{flex:1}
input[type="search"]{padding:6px 10px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);min-width:220px}
button{font:inherit;cursor:pointer;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:5px 10px}
button.active{background:var(--accent);color:#fff;border-color:var(--accent)}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.layout{display:grid;grid-template-columns:minmax(320px,430px) 1fr;gap:16px;padding:16px 20px;max-width:1440px;margin:0 auto}
@media(max-width:900px){.layout{grid-template-columns:1fr}}
.list{display:flex;flex-direction:column;gap:8px;max-height:calc(100vh - 96px);overflow:auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;cursor:pointer;transition:border-color .15s}
.card:hover,.card.sel{border-color:var(--accent)}
.card-top{display:flex;align-items:center;gap:8px;justify-content:space-between}
.badge{font-size:11px;font-weight:600;text-transform:uppercase;padding:2px 7px;border-radius:6px;background:var(--code);color:var(--muted)}
.badge.evolution{color:var(--accent)}.badge.frozen{color:var(--ok)}.badge.run{color:var(--warn)}.badge.replay{color:var(--accent)}
.sr{font-weight:700;font-variant-numeric:tabular-nums}
.meta{color:var(--muted);font-size:12px;margin-top:4px;word-break:break-word}
.detail{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;min-height:360px}
.kv{display:flex;flex-wrap:wrap;gap:10px 18px;margin:10px 0 16px;font-size:13px;color:var(--muted)}
.kv strong{color:var(--ink)}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}
.ok{color:var(--ok);font-weight:600}.fail{color:var(--err);font-weight:600}.warn{color:var(--warn);font-weight:600}
.svg-wrap{background:var(--code);border-radius:10px;padding:10px;margin:12px 0;overflow-x:auto}
a.btn{display:inline-block;padding:6px 12px;border-radius:8px;background:var(--accent);color:#fff;text-decoration:none;font-weight:600;font-size:13px}
.empty{color:var(--muted);padding:32px 12px;text-align:center}
</style>
</head>
<body>
<header>
  <h1>X-Harness Monitor</h1>
  <span class="pill" id="root-lbl">loading...</span>
  <span class="pill live" id="sse-lbl">SSE connecting</span>
  <div class="chips" id="chips">
    <button class="active" data-kind="all">All</button>
    <button data-kind="evolution">Evolution</button>
    <button data-kind="run">Run</button>
    <button data-kind="frozen">Frozen</button>
    <button data-kind="replay">Replay</button>
  </div>
  <div class="spacer"></div>
  <input id="q" type="search" placeholder="Filter benchmark, task, model...">
  <button id="theme-btn" type="button">Dark</button>
</header>
<main class="layout">
  <section class="list" id="run-list"><div class="empty">Scanning runs...</div></section>
  <section class="detail" id="detail"><div class="empty">Select a run, evolution history, frozen manifest, or replay to inspect.</div></section>
</main>
<script>
(() => {
  const params = new URLSearchParams(window.location.search);
  const tok = params.get("token") || "";
  const authQs = tok ? ("token=" + encodeURIComponent(tok)) : "";
  const apiUrl = (p) => p + (authQs ? ((p.includes("?") ? "&" : "?") + authQs) : "");
  const headers = tok ? {"Authorization": "Bearer " + tok} : {};
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const fmtSr = (r) => r == null ? "n/a" : (100 * Number(r)).toFixed(1) + "%";

  let runs = [], selectedId = null, filterKind = "all", query = "";

  const themeBtn = document.getElementById("theme-btn");
  themeBtn.onclick = () => {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    document.documentElement.setAttribute("data-theme", dark ? "light" : "dark");
    themeBtn.textContent = dark ? "Dark" : "Light";
  };

  document.getElementById("chips").onclick = (e) => {
    const b = e.target.closest("button[data-kind]");
    if (!b) return;
    filterKind = b.dataset.kind;
    document.querySelectorAll("#chips button").forEach((x) => x.classList.toggle("active", x === b));
    renderList();
  };
  document.getElementById("q").oninput = (e) => { query = e.target.value.trim().toLowerCase(); renderList(); };

  function renderList() {
    const el = document.getElementById("run-list");
    const items = runs.filter((r) => {
      if (filterKind !== "all" && r.kind !== filterKind) return false;
      if (!query) return true;
      const hay = [r.name, r.benchmark, r.task, r.model, r.rel_path, r.status, r.kind].join(" ").toLowerCase();
      return hay.includes(query);
    });
    if (!items.length) { el.innerHTML = '<div class="empty">No matching runs found.</div>'; return; }
    el.innerHTML = items.map((r) => {
      const sr = r.n != null && r.successes != null ? `${r.successes}/${r.n} (${fmtSr(r.rate)})` : fmtSr(r.rate);
      return `<div class="card${r.id === selectedId ? " sel" : ""}" data-id="${esc(r.id)}">
        <div class="card-top">
          <span><span class="badge ${esc(r.kind)}">${esc(r.kind)}</span> <strong>${esc(r.name)}</strong></span>
          <span class="sr">${esc(sr)}</span>
        </div>
        <div class="meta">${esc([r.benchmark, r.task, r.model, r.tier, r.status].filter(Boolean).join(" · "))}</div>
        <div class="meta">${esc(r.rel_path)}</div>
      </div>`;
    }).join("");
    el.querySelectorAll(".card").forEach((c) => { c.onclick = () => selectRun(c.dataset.id); });
  }

  function renderCurveSvg(rounds) {
    if (!rounds || !rounds.length) return "";
    const w = 560, h = 150, pad = 28;
    const xs = (i) => rounds.length === 1 ? w / 2 : pad + (i / (rounds.length - 1)) * (w - 2 * pad);
    const ys = (v) => (h - pad) - Math.max(0, Math.min(1, Number(v || 0))) * (h - 2 * pad);
    const pts = rounds.map((r, i) => `${xs(i).toFixed(1)},${ys(r.champion_rate).toFixed(1)}`).join(" ");
    const dots = rounds.map((r, i) => {
      const acc = ["promoted", "promoted_on_progress", "ungated"].includes(r.verdict) || r.round === 0;
      const fill = acc ? "var(--ok)" : "var(--warn)";
      const cy = ys(r.candidate_rate != null ? r.candidate_rate : r.champion_rate);
      return `<circle cx="${xs(i).toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="${fill}"><title>Round ${esc(r.round)}: ${esc(r.verdict)} (${esc(fmtSr(r.candidate_rate))})</title></circle>`;
    }).join("");
    return `<div class="svg-wrap"><svg viewBox="0 0 ${w} ${h}" width="100%" height="150">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="var(--line)"/>
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="var(--line)"/>
      <text x="4" y="${pad + 4}" font-size="10" fill="var(--muted)">100%</text>
      <text x="8" y="${h - pad}" font-size="10" fill="var(--muted)">0%</text>
      <polyline fill="none" stroke="var(--accent)" stroke-width="2.2" points="${pts}"/>
      ${dots}
    </svg></div>`;
  }

  async function selectRun(id) {
    selectedId = id;
    renderList();
    const res = await fetch(apiUrl("/api/run?id=" + encodeURIComponent(id)), {headers});
    if (!res.ok) return;
    const d = await res.json();
    const el = document.getElementById("detail");
    const replayBtn = d.replay_id ? `<a class="btn" href="${esc(apiUrl("/replay/" + encodeURIComponent(d.replay_id)))}" target="_blank" rel="noopener">Open Replay &#8599;</a>` : "";
    let body = `<div class="card-top"><h2>${esc(d.name)}</h2>${replayBtn}</div>
      <div class="kv">
        <span>Kind: <strong>${esc(d.kind)}</strong></span>
        ${d.benchmark ? `<span>Benchmark: <strong>${esc(d.benchmark)}</strong></span>` : ""}
        ${d.task ? `<span>Task: <strong>${esc(d.task)}</strong></span>` : ""}
        ${d.model ? `<span>Model: <strong>${esc(d.model)}</strong></span>` : ""}
        ${d.tier ? `<span>Tier: <strong>${esc(d.tier)}</strong></span>` : ""}
        ${d.split ? `<span>Split: <strong>${esc(d.split)}</strong></span>` : ""}
        <span>SR: <strong>${esc(fmtSr(d.rate))}</strong></span>
        ${d.vlm_calls != null ? `<span>VLM calls: <strong>${esc(d.vlm_calls)}</strong></span>` : ""}
        ${d.rescue_triggers != null ? `<span>Rescue triggers: <strong>${esc(d.rescue_triggers)}</strong></span>` : ""}
      </div>
      <div class="meta">${esc(d.rel_path)}</div>`;
    if (d.rounds && d.rounds.length) {
      body += renderCurveSvg(d.rounds);
      body += `<table><thead><tr><th>Round</th><th>Verdict</th><th>Candidate SR</th><th>Champion SR</th><th>Fixed / Regressed</th></tr></thead><tbody>` +
        d.rounds.map((r) => `<tr><td>${esc(r.round)}</td><td>${esc(r.verdict)}</td><td>${esc(fmtSr(r.candidate_rate))}</td><td>${esc(fmtSr(r.champion_rate))}</td><td>+${esc((r.fixed||[]).length)} / -${esc((r.regressed||[]).length)}${r.problem ? " · " + esc(r.problem) : ""}</td></tr>`).join("") +
        `</tbody></table>`;
    }
    if (d.episodes && d.episodes.length) {
      body += `<table><thead><tr><th>Seed</th><th>Status</th><th>Steps</th><th>VLM calls</th><th>Rescue</th><th>Error</th></tr></thead><tbody>` +
        d.episodes.map((e) => `<tr><td>${esc(e.seed)}</td><td class="${e.success ? "ok" : "fail"}">${esc(e.status)}</td><td>${esc(e.steps)}/${esc(e.budget)}</td><td>${esc(e.vlm_calls || 0)}</td><td>${esc(e.rescue_triggers || 0)}</td><td>${esc(e.program_error || "")}</td></tr>`).join("") +
        `</tbody></table>`;
    }
    el.innerHTML = body;
  }

  async function refresh() {
    const res = await fetch(apiUrl("/api/runs"), {headers});
    if (!res.ok) return;
    const data = await res.json();
    document.getElementById("root-lbl").textContent = data.root + " (" + data.count + ")";
    runs = data.runs || [];
    renderList();
    if (selectedId && runs.some((r) => r.id === selectedId)) selectRun(selectedId);
  }

  refresh();
  const sse = new EventSource(apiUrl("/api/events"));
  sse.addEventListener("open", () => { document.getElementById("sse-lbl").textContent = "SSE live"; });
  sse.addEventListener("update", () => { refresh(); });
  sse.addEventListener("error", () => { document.getElementById("sse-lbl").textContent = "SSE reconnecting"; });
})();
</script>
</body>
</html>
"""


class _MonitorServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, root_dir, token=None):
        self.root_dir = Path(root_dir).resolve()
        self.token = token or None
        self.stop_event = threading.Event()
        self._cache_lock = threading.Lock()
        self._cache = None
        super().__init__(server_address, handler_cls)

    def signature(self):
        return _tree_signature(self.root_dir)

    def snapshot(self):
        sig = self.signature()
        with self._cache_lock:
            if self._cache is not None and self._cache[0] == sig:
                return self._cache[1]
        snap = scan_runs(self.root_dir)
        with self._cache_lock:
            self._cache = (snap["signature"], snap)
        return snap

    def shutdown(self):
        self.stop_event.set()
        super().shutdown()


def _authorized(handler, query):
    expected = handler.server.token
    if not expected:
        return True
    auth = handler.headers.get("Authorization") or ""
    if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:], expected):
        return True
    qtok = (query.get("token") or [""])[0]
    if qtok and hmac.compare_digest(qtok, expected):
        return True
    return False


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, body, content_type):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status, obj):
        self._send(status, json.dumps(obj, default=str), "application/json; charset=utf-8")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/":
            self._send(200, _DASHBOARD_HTML, "text/html; charset=utf-8")
            return

        if not _authorized(self, query):
            self._send_json(401, {"error": "unauthorized: valid Bearer token required"})
            return

        if path == "/api/runs":
            snap = self.server.snapshot()
            self._send_json(200, {
                "root": snap["root"], "signature": snap["signature"],
                "count": len(snap["runs"]), "runs": snap["runs"],
            })
            return

        if path == "/api/run":
            rid = (query.get("id") or [""])[0]
            snap = self.server.snapshot()
            item = snap["by_id"].get(rid)
            if item is None:
                self._send_json(404, {"error": "run not found"})
                return
            self._send_json(200, item)
            return

        if path.startswith("/replay/"):
            rid = path[len("/replay/"):]
            snap = self.server.snapshot()
            target = snap["replay_paths"].get(rid)
            if target is None or not target.is_relative_to(self.server.root_dir):
                self._send_json(404, {"error": "replay not found"})
                return
            try:
                st = target.stat()
            except OSError:
                self._send_json(404, {"error": "replay unreadable"})
                return
            if st.st_size > MAX_REPLAY_READ_BYTES:
                self._send_json(413, {"error": "replay exceeds maximum size"})
                return
            try:
                raw = target.read_bytes()
            except OSError:
                self._send_json(404, {"error": "replay unreadable"})
                return
            self._send(200, raw, "text/html; charset=utf-8")
            return

        if path == "/api/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            last_sig = None
            ticks = 0
            try:
                while not self.server.stop_event.is_set():
                    sig = self.server.signature()
                    if sig != last_sig:
                        last_sig = sig
                        msg = f"event: update\ndata: {json.dumps({'signature': sig})}\n\n"
                        self.wfile.write(msg.encode("utf-8"))
                        self.wfile.flush()
                    elif ticks % 10 == 0:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                    ticks += 1
                    if self.server.stop_event.wait(1.5):
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        self._send_json(404, {"error": f"unknown route {path}"})


def serve(root_dir=".", *, host="127.0.0.1", port=8770, token=None, ready_file=None, background=False,
          open_browser=False, on_ready=None):
    """Start the monitor HTTP server. Non-loopback hosts require a token."""
    if not is_loopback(host) and not token:
        raise ValueError(f"refusing to listen on non-loopback host {host!r} without --token or {TOKEN_ENV}")
    root = Path(root_dir).resolve()
    server = _MonitorServer((host, int(port)), _Handler, root, token=token)
    bound_port = server.server_address[1]
    if ready_file:
        tmp = Path(f"{ready_file}.tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({
            "host": host, "port": bound_port, "pid": os.getpid(), "root": str(root), "token": bool(token),
        }), encoding="utf-8")
        tmp.replace(ready_file)
    if on_ready is not None:
        on_ready(host, bound_port, root)
    if open_browser:
        url = f"http://{host}:{bound_port}/" + (f"?token={quote(token, safe='')}" if token else "")
        webbrowser.open(url)
    if background:
        t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
        t.start()
        return server
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return server
