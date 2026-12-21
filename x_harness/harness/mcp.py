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
"""Zero-dependency stateless MCP (Model Context Protocol) JSON-RPC 2.0 server for X-Harness.

    xharness serve-mcp                              # stdio transport (default, for Claude Code / Codex / Gemini CLI)
    xharness serve-mcp --transport http --port 8780 # single-threaded HTTPServer on main thread (POST /mcp, GET /health)

Exposes 7 stateless read/audit/train-evaluation tools:
  1. list_benchmarks          2. list_tasks               3. recommend_tier
  4. doctor                   5. audit_program            6. evaluate_program (split="train" only)
  7. list_released_programs

Security note: `ProgramHost` audits and restricts Python policy code, and `audit_program` defaults to static-only
analysis (`instantiate=False`), but `ProgramHost` is not an OS sandbox. Never bind `--transport http` to a
non-loopback address without `--token` / `XHARNESS_MCP_TOKEN`, and never expose this server to untrusted networks.
"""
import contextlib
import hmac
import importlib
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

import x_harness
from x_harness.benchmarks import check_requirements, get_spec, list_specs, make_benchmark
from x_harness.core.errors import InfrastructureError, ProgramError, SplitViolation
from x_harness.harness.monitor import is_loopback
from x_harness.harness.runner import evaluate, recommend_tier
from x_harness.program import forms as F
from x_harness.program.host import AuditError, ProgramHost, audit_source

TOKEN_ENV = "XHARNESS_MCP_TOKEN"
PROTOCOL_VERSION = "2024-11-05"
MAX_SEEDS = 20
MAX_LIST_LIMIT = 200
MAX_BODY_BYTES = 16 * 1024 * 1024


TOOL_SPECS = [
    {
        "name": "list_benchmarks",
        "description": "List all registered X-Harness benchmarks, robots, task counts, seed counts, and status.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "list_tasks",
        "description": "List canonical task names (and instructions when available) for a registered benchmark.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "benchmark": {"type": "string", "description": "Benchmark name (e.g., mock, libero, maniskill)."},
                "condition": {"type": "string", "description": "Optional LIBERO-PRO condition (std, object, swap, lan, task)."},
            },
            "required": ["benchmark"],
            "additionalProperties": False,
        },
    },
    {
        "name": "recommend_tier",
        "description": "Recommend execution tier, base policy usage, and evolution rounds from empirical takeaways T1-T7.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "has_policy": {"type": "boolean", "default": True},
                "in_distribution": {"type": "boolean", "default": True},
                "needs_memory_or_logic": {"type": "boolean", "default": False},
                "accurate_depth": {"type": "boolean", "default": True},
                "train_episodes": {"type": "integer", "default": 10},
                "offline_success": {"type": ["number", "null"], "default": None},
                "vlm_at_test_time": {"type": "boolean", "default": True},
                "target": {"type": "number", "default": 0.9},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "doctor",
        "description": "Report local Python/NumPy environment and simulator readiness for one or all benchmarks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "benchmark": {"type": "string", "description": "Optional single benchmark name (default: all)."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "audit_program",
        "description": "Audit a Python policy program for X-Harness contract/AST rules. Static-only by default (instantiate=False).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Python module source defining class Program."},
                "form": {"type": "string", "default": "freeform",
                         "description": "Program form: freeform, coro, rules, bt, pddl, or rekep."},
                "instantiate": {"type": "boolean", "default": False,
                                "description": "If true, load via ProgramHost and instantiate Program() (executes module code)."},
            },
            "required": ["source"],
            "additionalProperties": False,
        },
    },
    {
        "name": "evaluate_program",
        "description": "Evaluate a policy program on training seeds only (split='train', tier='offline', max 20 seeds).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "benchmark": {"type": "string"},
                "task": {"type": "string"},
                "source": {"type": "string"},
                "form": {"type": "string", "default": "freeform"},
                "seeds": {"type": "array", "items": {"type": "integer"},
                          "description": "Optional list of training seeds (max 20; defaults to benchmark train seeds)."},
                "options": {"type": "object", "description": "Optional benchmark kwargs (e.g., condition for libero; allow_test is refused)."},
            },
            "required": ["benchmark", "task", "source"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_released_programs",
        "description": "Filter programs from a local downloaded Hugging Face dataset directory (<local_dir>/programs/manifest.json).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "local_dir": {"type": "string", "description": "Path to downloaded HF dataset root directory."},
                "benchmark": {"type": "string"},
                "task": {"type": "string"},
                "role": {"type": "string"},
                "model": {"type": "string"},
                "limit": {"type": "integer", "default": 20, "maximum": MAX_LIST_LIMIT},
            },
            "required": ["local_dir"],
            "additionalProperties": False,
        },
    },
]


def _tool_list_benchmarks(_args):
    out = []
    for s in list_specs():
        out.append({
            "name": s.name,
            "display_name": s.display_name,
            "robot": s.robot,
            "engine": s.engine,
            "status": s.status,
            "shipped_tasks": s.shipped_tasks,
            "paper_tasks": s.paper_tasks,
            "train_seeds": list(s.train_seeds),
            "test_seeds": list(s.test_seeds),
        })
    return {"benchmarks": out}


def _tool_list_tasks(args):
    bm = str(args.get("benchmark") or "").strip()
    spec = get_spec(bm)
    cond = args.get("condition")
    mod = importlib.import_module(f"x_harness.benchmarks.{spec.name}.tasks")
    if spec.name == "libero" and cond:
        if cond not in getattr(mod, "CONDITIONS", ()):
            raise ValueError(f"unknown libero condition {cond!r}; expected one of {mod.CONDITIONS}")
        table = mod.tasks_for(cond)
    else:
        table = getattr(mod, "TASKS", {}) or {}
    tasks = []
    for name, info in table.items():
        row = {"task": name}
        if isinstance(info, dict):
            for k in ("instruction", "suite", "horizon", "robot", "axis", "category"):
                if k in info:
                    row[k] = info[k]
        tasks.append(row)
    return {
        "benchmark": spec.name,
        "condition": cond,
        "count": len(tasks),
        "train_seeds": list(spec.train_seeds),
        "test_seeds": list(spec.test_seeds),
        "tasks": tasks,
    }


def _tool_recommend_tier(args):
    allowed = {
        "has_policy", "in_distribution", "needs_memory_or_logic", "accurate_depth",
        "train_episodes", "offline_success", "vlm_at_test_time", "target",
    }
    unknown = set(args) - allowed
    if unknown:
        raise ValueError(f"unknown arguments for recommend_tier: {sorted(unknown)}")
    kw = {k: args[k] for k in allowed if k in args}
    return recommend_tier(**kw)


def _tool_doctor(args):
    bm = args.get("benchmark")
    names = [str(bm)] if bm else [s.name for s in list_specs()]
    return {
        "x_harness": x_harness.__version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "benchmarks": [check_requirements(n) for n in names],
    }


def _tool_audit_program(args):
    source = args.get("source")
    if not isinstance(source, str):
        raise ValueError("source must be a string")
    form = F.canonical(args.get("form") or "freeform")
    instantiate = bool(args.get("instantiate", False))
    problems = audit_source(source) if form == "freeform" else audit_source(source, methods=None)
    if form != "freeform":
        problems = list(problems) + list(F.form_problems(source, form))
    if problems:
        return {"ok": False, "form": form, "instantiated": False, "problems": problems}
    if not instantiate:
        return {"ok": True, "form": form, "instantiated": False, "problems": []}
    try:
        host = ProgramHost(source, form=form)
        inst = host.new()
    except (AuditError, ProgramError, ValueError) as exc:
        return {"ok": False, "form": form, "instantiated": True, "problems": [f"{type(exc).__name__}: {exc}"]}
    methods = [m for m in ("set_task", "get_action", "update_step") if callable(getattr(inst, m, None))]
    return {"ok": True, "form": form, "instantiated": True, "methods": methods, "problems": []}


def _tool_evaluate_program(args):
    if "split" in args and args["split"] != "train":
        raise SplitViolation("evaluate_program only permits split='train' (held-out test evaluation is forbidden over MCP)")
    if args.get("allow_test"):
        raise SplitViolation("allow_test is forbidden over MCP")
    raw_options = args.get("options")
    if raw_options is not None and not isinstance(raw_options, dict):
        raise ValueError("options must be an object")
    options = dict(raw_options or {})
    if "allow_test" in options:
        raise SplitViolation("options.allow_test is forbidden over MCP")

    bm = str(args.get("benchmark") or "").strip()
    task = str(args.get("task") or "").strip()
    source = args.get("source")
    if not isinstance(source, str):
        raise ValueError("source must be a string")
    form = F.canonical(args.get("form") or "freeform")
    seeds_arg = args.get("seeds")
    if seeds_arg is not None:
        if not isinstance(seeds_arg, list) or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds_arg):
            raise ValueError("seeds must be a list of integers")
        if not seeds_arg:
            raise ValueError("seeds must not be empty")
        if len(seeds_arg) > MAX_SEEDS:
            raise ValueError(f"seeds length {len(seeds_arg)} exceeds max {MAX_SEEDS}")

    benchmark = make_benchmark(bm, allow_test=False, **options)
    try:
        seeds = list(seeds_arg) if seeds_arg is not None else list(benchmark.seeds("train"))[:MAX_SEEDS]
        benchmark.guard.require_train(seeds)
        report = evaluate(benchmark, source, task, seeds, split="train", tier="offline", form=form)
    finally:
        benchmark.close()

    episodes = [
        {
            "seed": ep.get("seed"),
            "status": ep.get("status"),
            "success": bool(ep.get("success")),
            "steps": ep.get("steps"),
            "budget": ep.get("budget"),
            "program_error": ep.get("program_error"),
        }
        for ep in report["episodes"]
    ]
    return {
        "benchmark": bm,
        "task": task,
        "form": form,
        "split": "train",
        "tier": "offline",
        "successes": report["successes"],
        "n": report["n"],
        "rate": report["rate"],
        "progress": report.get("progress"),
        "episodes": episodes,
    }


def _tool_list_released_programs(args):
    local_dir = args.get("local_dir")
    if not isinstance(local_dir, str) or not local_dir.strip():
        raise ValueError("local_dir must be a non-empty path string")
    manifest_path = Path(local_dir) / "programs" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found at {manifest_path}")
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    programs = doc.get("programs", doc) if isinstance(doc, dict) else doc
    if not isinstance(programs, list):
        raise ValueError("programs/manifest.json must contain a list of program entries")

    bm = (args.get("benchmark") or "").strip().lower()
    task = (args.get("task") or "").strip()
    role = (args.get("role") or "").strip().lower()
    model = (args.get("model") or "").strip().lower()
    limit = int(args.get("limit", 20))
    if limit < 1 or limit > MAX_LIST_LIMIT:
        raise ValueError(f"limit must be in 1..{MAX_LIST_LIMIT}")

    matched = []
    for e in programs:
        if not isinstance(e, dict):
            continue
        if bm and str(e.get("benchmark") or "").lower() != bm:
            continue
        if task and str(e.get("task") or "") != task:
            continue
        if role and str(e.get("role") or "").lower() != role:
            continue
        if model and str(e.get("vlm_model") or e.get("model") or "").lower() != model:
            continue
        matched.append({
            "program_id": e.get("program_id"),
            "benchmark": e.get("benchmark"),
            "task": e.get("task"),
            "condition": e.get("condition"),
            "model": e.get("vlm_model") or e.get("model"),
            "vla_policy": e.get("vla_policy"),
            "role": e.get("role"),
            "round": e.get("round"),
            "setting": e.get("setting"),
            "tier": e.get("tier"),
            "rel_path": e.get("rel_path"),
        })
    shown = matched[:limit]
    return {"total": len(matched), "shown": len(shown), "programs": shown}


_HANDLERS = {
    "list_benchmarks": _tool_list_benchmarks,
    "list_tasks": _tool_list_tasks,
    "recommend_tier": _tool_recommend_tier,
    "doctor": _tool_doctor,
    "audit_program": _tool_audit_program,
    "evaluate_program": _tool_evaluate_program,
    "list_released_programs": _tool_list_released_programs,
}


def _rpc_error(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": int(code), "message": str(message)}}


def handle_message(msg, *, redirect_stdout=False):
    """Handle one parsed JSON-RPC 2.0 dict. Returns response dict, or None for notifications."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _rpc_error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")

    is_notification = "id" not in msg
    req_id = msg.get("id")
    method = msg["method"]
    params = msg.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return None if is_notification else _rpc_error(req_id, -32602, "params must be an object")

    if is_notification:
        # Notifications (e.g., notifications/initialized) must never produce a JSON-RPC reply.
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "x-harness", "version": x_harness.__version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SPECS}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return _rpc_error(req_id, -32602, "tools/call requires string 'name' and object 'arguments'")
        fn = _HANDLERS.get(name)
        if fn is None:
            return _rpc_error(req_id, -32602, f"unknown tool {name!r}")
        ctx = contextlib.redirect_stdout(sys.stderr) if redirect_stdout else contextlib.nullcontext()
        try:
            with ctx:
                data = fn(arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, indent=2, default=str)}],
                    "isError": False,
                },
            }
        except (SplitViolation, InfrastructureError, ProgramError, AuditError, KeyError, TypeError, ValueError,
                FileNotFoundError, OSError) as exc:
            err = {"error": f"{type(exc).__name__}: {exc}"}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err)}],
                    "isError": True,
                },
            }
    return _rpc_error(req_id, -32601, f"Method not found: {method}")


def handle_raw_json(raw_line, *, redirect_stdout=False):
    """Parse one raw JSON-RPC payload and return response dict, or None for notifications / blank lines."""
    if not raw_line or not raw_line.strip():
        return None
    try:
        msg = json.loads(raw_line)
    except ValueError as exc:
        return _rpc_error(None, -32700, f"Parse error: {exc}")
    return handle_message(msg, redirect_stdout=redirect_stdout)


def serve_stdio(stdin=None, stdout=None):
    """Serve newline-delimited JSON-RPC 2.0 MCP over stdio. Tool stdout is redirected to stderr."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    for line in in_stream:
        reply = handle_raw_json(line, redirect_stdout=True)
        if reply is not None:
            out_stream.write(json.dumps(reply, default=str) + "\n")
            out_stream.flush()


class _MCPHTTPServer(HTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, token=None):
        self.token = token or None
        super().__init__(server_address, handler_cls)


class _MCPHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, body, content_type="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def _authorized(self):
        expected = self.server.token
        if not expected:
            return True
        auth = self.headers.get("Authorization") or ""
        return auth.startswith("Bearer ") and hmac.compare_digest(auth[7:], expected)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, json.dumps({
                "ok": True, "server": "x-harness-mcp", "version": x_harness.__version__,
                "tools": [t["name"] for t in TOOL_SPECS],
            }))
            return
        self._send(404, json.dumps({"error": f"unknown route {self.path}"}))

    def do_POST(self):
        if self.path != "/mcp":
            self._send(404, json.dumps({"error": f"unknown route {self.path}"}))
            return
        if not self._authorized():
            self._send(401, json.dumps({"error": "unauthorized: valid Bearer token required"}))
            return
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except (TypeError, ValueError):
            self._send(400, json.dumps({"error": "invalid Content-Length"}))
            return
        if length < 0:
            self._send(400, json.dumps({"error": "negative Content-Length"}))
            return
        if length > MAX_BODY_BYTES:
            self._send(413, json.dumps({"error": f"request body exceeds {MAX_BODY_BYTES} bytes"}))
            return
        raw = self.rfile.read(length).decode("utf-8", errors="replace") if length > 0 else ""
        reply = handle_raw_json(raw, redirect_stdout=False)
        if reply is None:
            self._send(204, b"")
            return
        self._send(200, json.dumps(reply, default=str))


def serve_http(*, host="127.0.0.1", port=8780, token=None, ready_file=None, background=False, on_ready=None):
    """Start single-threaded HTTPServer for MCP (POST /mcp, GET /health). Non-loopback hosts require a token."""
    if not is_loopback(host) and not token:
        raise ValueError(f"refusing to listen on non-loopback host {host!r} without --token or {TOKEN_ENV}")
    server = _MCPHTTPServer((host, int(port)), _MCPHTTPHandler, token=token)
    bound_port = server.server_address[1]
    if ready_file:
        tmp = Path(f"{ready_file}.tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({
            "host": host, "port": bound_port, "pid": os.getpid(), "token": bool(token),
        }), encoding="utf-8")
        tmp.replace(ready_file)
    if on_ready is not None:
        on_ready(host, bound_port)
    if background:
        import threading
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
