# MCP Server Guide (`xharness serve-mcp`)

X-Harness ships a zero-dependency, pure-stdlib **Model Context Protocol (MCP)** JSON-RPC 2.0 server (`x_harness/harness/mcp.py`) so coding agents — Claude Code, Codex, Gemini CLI, Cursor, and any MCP-compatible client — can inspect benchmarks, run `doctor` preflight checks, statically audit policy code, evaluate programs on training seeds, and browse local Hugging Face policy manifests without extra packages.

## Quick start

```bash
# Default stdio transport (recommended for local coding-agent clients)
xharness serve-mcp
# Equivalent module form (works even when the venv bin/ is not on PATH):
python -m x_harness serve-mcp

# Local single-threaded HTTP transport (POST /mcp, GET /health)
xharness serve-mcp --transport http --host 127.0.0.1 --port 8780
```

When binding beyond loopback (`--host 0.0.0.0` or a LAN IP), `--token` or `XHARNESS_MCP_TOKEN` is **required** (requests must send `Authorization: Bearer <your-token>`):

```bash
export XHARNESS_MCP_TOKEN="<your-token>"
xharness serve-mcp --transport http --host 0.0.0.0 --port 8780 --ready-file /tmp/mcp_ready.json
```

Pass `--port 0 --ready-file <path.json>` when scripting multiple local servers so the bound port is written atomically as `{host, port, pid, token (bool)}`.

## Client configurations

GUI and IDE clients often launch MCP servers with a minimal `PATH` that excludes your virtualenv's `bin/` directory. Using `/path/to/.venv/bin/python -m x_harness serve-mcp` works reliably regardless of `PATH` (replace with `xharness` if installed globally).

### Claude Code

```bash
claude mcp add xharness -- /path/to/.venv/bin/python -m x_harness serve-mcp
```

Or if `xharness` is already on your default `PATH`:

```bash
claude mcp add xharness -- xharness serve-mcp
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.xharness]
command = "/path/to/.venv/bin/python"
args = ["-m", "x_harness", "serve-mcp"]
```

### Gemini CLI (`~/.gemini/settings.json`)

```json
{
  "mcpServers": {
    "xharness": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "x_harness", "serve-mcp"]
    }
  }
}
```

### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "xharness": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "x_harness", "serve-mcp"]
    }
  }
}
```

## Available tools (7 stateless tools)

All tools are stateless, serialize structured JSON into MCP `content[0].text`, and redirect stray `stdout` writes to `stderr` during `stdio` mode so JSON-RPC framing is never corrupted.

| Tool | Required args | Optional args | Purpose |
|---|---|---|---|
| `list_benchmarks` | *(none)* | *(none)* | List all 10 registered benchmarks, robots, engines, task counts, seed counts, and honest status. |
| `list_tasks` | `benchmark` | `condition` | List canonical task names, instructions, and train/test seeds (supports LIBERO-PRO `condition`: `std`, `object`, `swap`, `lan`, `task`). |
| `recommend_tier` | *(none)* | `has_policy`, `in_distribution`, `needs_memory_or_logic`, `accurate_depth`, `train_episodes`, `offline_success`, `vlm_at_test_time`, `target` | Map robot/task regime through `x_harness.recommend_tier()` (Takeaways T1–T7). |
| `doctor` | *(none)* | `benchmark` | Return the same `optional`, `environment`, `env`, and actionable `fixes` report as `xharness doctor --json`. |
| `audit_program` | `source` | `form`, `instantiate` | Check X-Harness `Program` contract & static AST rules. **Static-only by default** (`instantiate=false`); set `instantiate=true` to load via `ProgramHost` and instantiate `Program()`. |
| `evaluate_program` | `benchmark`, `task`, `source` | `form`, `seeds`, `options` | Evaluate a program on **training seeds only** (`split="train"`, `tier="offline"`, max 20 seeds). |
| `list_released_programs` | `local_dir` | `benchmark`, `task`, `role`, `model`, `limit` | Filter local `<local_dir>/programs/manifest.json` entries (max 200 per call). |

## Security & evaluation-integrity boundaries

- **Strict `SplitGuard` lock:** `evaluate_program` permanently enforces `split="train"` and `tier="offline"` and rejects `split="test"`, test seeds (`0..19`), `allow_test=true`, and `options.allow_test` with `SplitViolation`. Held-out test evaluation is intentionally unavailable over MCP and must be run explicitly from the CLI with `--split test --allow-test --test-log <path>`.
- **Not an OS sandbox:** `audit_program(instantiate=true)` and `evaluate_program` run model-written code inside `ProgramHost` (static AST import allowlist, guarded builtins, per-call deadlines). `ProgramHost` catches accidental API misuse and infinite loops, **not** adversarial OS-level escapes — run `serve-mcp` inside a container or VM if exposing it to untrusted callers.
- **Bounded HTTP requests:** `--transport http` runs single-threaded (`HTTPServer`), enforces `MAX_BODY_BYTES = 16 MiB` (HTTP 413 on oversized bodies, HTTP 400 on invalid `Content-Length`), and requires Bearer authentication (`Authorization: Bearer <your-token>`) on any non-loopback host.
- **See also:** [AGENTS.md](../AGENTS.md) · [docs/agent-acceptance.md](agent-acceptance.md) · [docs/integrity_and_speed.md](integrity_and_speed.md)
