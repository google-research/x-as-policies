---
name: xharness-quickstart
description: Cross-agent router for X-Harness (google-research/x-as-policies). Points Codex, OpenCode, Gemini CLI, and other agents to AGENTS.md and the four canonical task skills under .claude/skills/.
---

# X-Harness Cross-Agent Skill Router

Read [AGENTS.md](../../../AGENTS.md) first (11 architectural invariants), then load the canonical task skill under `.claude/skills/` that matches the user's goal:

| Goal | Canonical skill |
|---|---|
| Explain X-Harness, check CPU vs GPU readiness, run `wizard`, `doctor`, `mock` replay, or `monitor` | [xharness-quickstart](../../../.claude/skills/xharness-quickstart/SKILL.md) |
| Verify SHA-256 manifests, reconcile `--verify-tables`, audit/dry-run HF policies, or export archive SFT JSONL | [xharness-verify-hf](../../../.claude/skills/xharness-verify-hf/SKILL.md) |
| Run multimodal `EvolutionLoop`, configure local `:8080` / OpenRouter / cloud VLMs, or run Semi-online `Rescue` | [xharness-evolve-and-rescue](../../../.claude/skills/xharness-evolve-and-rescue/SKILL.md) |
| Add a base policy, `@register_tool`, simulator benchmark, code form, or physical robot bridge (`real_yam` safety) | [xharness-extend](../../../.claude/skills/xharness-extend/SKILL.md) |

For MCP client setup (`xharness serve-mcp`) see [docs/mcp.md](../../../docs/mcp.md). For agent verification prompts see [docs/agent-acceptance.md](../../../docs/agent-acceptance.md).
