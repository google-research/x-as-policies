---
name: Feature request
about: Propose a new adapter, tool, code form, VLM backend, or workflow improvement
title: "[feat] "
labels: enhancement
---

## Problem or Use Case
What robotics workflow, benchmark, or harness capability is missing or awkward today?

## Proposed Design
Describe the API, CLI flags, or module boundary you have in mind.

## Architectural Invariants Check
Please note how this interacts with `AGENTS.md`:
- Does it keep the core dependency footprint minimal (new packages behind an optional extra in `pyproject.toml`)?
- Does it preserve `ProgramError` vs `InfrastructureError` separation and train/test `SplitGuard` discipline?
- How should it be tested on CPU in `pytest -q`?
