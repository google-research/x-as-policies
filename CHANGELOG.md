# Changelog

All notable changes to **X-Harness** (`google-research/x-as-policies`) are documented in this file.

## [Unreleased]

### Fixed
- **Paired Statistics Group Named `all` (#2)**: `stats.paired_table()` in `x_harness/core/stats.py` keeps the overall `A:B` comparison when a group is named `all` (the group gets its own `A:B/all` row, labeled `all (group)` in the Markdown table) and raises `ValueError` on a duplicate output key.
- **`ReplyCache` Interrupted Writes**: `ReplyCache.put()` in `x_harness/harness/vlm.py` starts a new line when the cache file does not end with a newline (a killed run), so the appended reply, and a complete last record that only lacked its newline, are read back when the cache is reopened. Existing bytes are never rewritten, and reading a cache does not modify the file.

## [0.3.0] — 2026-12-21

### Added
- **Local Web Monitor (`xharness monitor`)**: Zero-dependency offline dashboard (`x_harness/harness/monitor.py`) with Server-Sent Events (SSE) live refresh, discovering `FROZEN.json` manifests, incremental `*.rounds.json` evolution curves, `xharness run --out` JSON reports, and self-contained `export_replay` HTML replays. Binds loopback by default and requires `--token` / `XHARNESS_MONITOR_TOKEN` on non-loopback hosts.
- **Stateless MCP Server (`xharness serve-mcp`, `docs/mcp.md`)**: Pure-stdlib JSON-RPC 2.0 Model Context Protocol server (`x_harness/harness/mcp.py`) supporting `stdio` (default) and single-threaded `http` transports for coding agents (Claude Code, Codex, Gemini CLI, Cursor) with 7 stateless tools (`list_benchmarks`, `list_tasks`, `recommend_tier`, `doctor`, `audit_program`, train-only `evaluate_program`, `list_released_programs`) and copy-paste client configs.
- **Module Entrypoint & Actionable `doctor` Fixes**: Added `x_harness/__main__.py` (`python -m x_harness ...`) and actionable copy-pasteable `fixes` in `xharness doctor` (and MCP `doctor`) plus per-benchmark resource matrix in `docs/benchmarks.md#requirements-and-resource-matrix`.
- **Canonical Agent Skills & Acceptance Suite**: Added 4 task-routed skills under `.claude/skills/` (`xharness-quickstart`, `xharness-verify-hf`, `xharness-evolve-and-rescue`, `xharness-extend`), thinned `.agents/skills/xharness-quickstart/SKILL.md` to a cross-agent router, and added 12+2 verification prompts in `docs/agent-acceptance.md`.
- **Multimodal SFT Trajectory Exporter (`x_harness/harness/sft.py`, `scripts/export_hf_sft.py`)**: Append-only `x_harness.sft.v1` JSONL writer with strict `SplitViolation` protection (`--export-sft`, `--sft-no-images` on `xharness evolve` and `xharness run`) plus an offline converter for the Hugging Face policy archive.
- **Multimodal `EvolutionLoop` (Takeaway T2)**: Default `multimodal=True` attaches initial camera RGBs, scene graph, demo video frames, and failed-episode rollout frames; `--text-only` reproduces the Study 2 text-only ablation; `--skill-library` wires cross-task `SkillCardLibrary` persistence.
- **10 Verified Training Seeds Across All 7 Shipped Simulators**: Expanded `libero`, `maniskill`, `robocasa` (all 50 tasks), `robomme`, and `robotwin` (all 50 tasks) to 10 verified training seeds (`1000..1009`) alongside 20 held-out test seeds (`0..19`).
- **Reference `vla_server.py` Wrappers & Benchmark Options**: Minimal reference HTTP `POST /act` servers for `simpler` and `vlabench`; opt-in `allow_mobile_base=True` for `robocasa`; opt-in `strict=False` / `XHARNESS_ROBOMME_ALLOW_ANY_SERVER=1` for custom RoboMME policy checkpoints; verified `PolicySpec.source` URLs.
- **HF Artifact Tooling Upgrades**: `--verify-tables` in `scripts/verify_released_logs.py` (recomputing 28 mapped Table 2 cells from `logs/cells_summary.json` and honestly reporting `SKIPPED` when `pyarrow` is absent); `--role`, `--round`, `--setting`, `--vla`, `--audit`, `cells_summary.json` SR join, and `--exec-tier semi_online` in `scripts/replay_released_policy.py`; optional `.[artifacts]` extra.
- **New Documentation**: `CLAUDE.md`, `docs/open_models.md`, `docs/integrity_and_speed.md`, `docs/QUICKSTART.zh-CN.md`, community hardware bridge guide in `docs/extending.md`, and GitHub issue templates.

### Changed & Hardened
- **Public VLM Backends**: Added `openrouter` provider, `local` default port `8080`, `--vlm-max-tokens`, `--vlm-base-url` (including custom Gemini API endpoints), `thinking_tokens` tracking + `CachedVLM` persistence, Anthropic/Gemini thinking-effort schemas, and stdlib `http.client` keep-alive connection pooling.
- **Runtime Consistency & Hardware Safety**: Added deterministic per-episode `snapshot_id` stamping in `runner.py`, KV-cache-friendly static-prefix prompt ordering in `Rescue.turn_prompt()`, vision tool queries (`{"control": "tool", ...}`) in `Rescue` / `run_full_online`, and `BridgeRobot.command_uncertain` timeout guard in `real_yam/wire.py` (blocks subsequent `send_action()` until a confirmed `hold()`).
- **Replay Export Completeness**: Fixed `export_replay()` in `x_harness/harness/replay.py` so top-level episode lists and selected per-episode `frames` lists are no longer truncated at 32 entries by nested sequence sanitization.
- **CI Workflow**: Updated `.github/workflows/ci.yml` to `actions/checkout@v7` and `actions/setup-python@v7` across Python 3.10–3.13.

## [0.2.0 / Initial Public Release] — 2026-12-01 to 2026-12-06

- Initial public release of X-Harness (`arXiv:2611.34778`) with the 3-method `Program` contract, `ProgramHost`, 5 structured code forms (`coro`, `rules`, `bt`, `pddl`, `rekep`), 7 simulator adapters + CPU `mock` + `real_yam` + `robodojo` spec, `xharness wizard`, single-file HTML replay (`export_replay`), companion Hugging Face dataset (`yuxianglai117/x-as-policies`) verifier/replay scripts, and rendered paper tables (`scripts/render_tables.py`).
