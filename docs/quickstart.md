# 5-Minute Quickstart Guide

> 👤 **Human Overview**: See [`HUMAN_GUIDE.md`](HUMAN_GUIDE.md) for the high-level intuition and research decision matrix.
> 🤖 **AI Coding Agents**: Read [`../AGENTS.md`](../AGENTS.md) and [`AGENT_REFERENCE.md`](AGENT_REFERENCE.md) for verification commands and wire protocols.

This tutorial walks newcomers from a fresh `git clone` to running closed-loop 3D manipulation pipelines—first on a zero-dependency CPU tabletop simulator, and then on real physics engines (`ManiSkill3` and `LIBERO`).

---

## Step 1: Environment Setup & Offline Verification (1 min)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

# Verify all core modules, AST sandboxes, 3D geometry primitives & tests
python3 scripts/run_xharness.py --selftest
pytest
```

Inspect all registered policies, tools, representations $X$, optimizers, routers, and benchmarks:

```bash
python3 scripts/run_xharness.py list
```

---

## Step 2: Run the 3D Closed-Loop Pipeline Without Installing a Simulator (1 min)

Robot physics engines often take 20+ minutes to download assets. To let you test ideas immediately, X-Harness includes `MockTabletopEnv` (`benchmark="mock"`), a pure-NumPy 3D pinhole RGB-D tabletop simulator with three tasks:
- `pick_cube`: 3D red-cube localization, grasp, carry, and release onto a green goal pad;
- `push_to_goal`: Planar contact pushing to a target region;
- `button_unmask_swap`: **Working-memory & occlusion task** where two opaque covers drop over a target cube and swap positions mid-episode.

Run the side-by-side comparison:

```bash
python3 examples/01_quickstart_pipeline.py
```

Expected output:

```text
====================================================================================
 X-as-Policy 60-Second Closed-Loop Quickstart (3D RGB-D MockTabletopEnv)
====================================================================================
Task                   | Native Policy   | Compiled X (CoRo)   | X-Adaptive Gate
------------------------------------------------------------------------------------
pick_cube              |  100.0% (6/6)   |  100.0% (6/6)       | -> VLA-P0
button_unmask_swap     |    0.0% (0/6)   |  100.0% (6/6)       | -> C(8)
------------------------------------------------------------------------------------
```

Next, run the custom policy/tool starter and the offline self-improvement demo:

```bash
python3 examples/02_custom_policy_and_tool.py
python3 examples/03_research_new_x_and_evolve.py
```

---

## Step 3: Run Your First Real Physics Simulator (`ManiSkill3` or `LIBERO`) (3 min)

Check which physics simulators are currently installed in your environment:

```bash
python3 examples/04_run_benchmarks.py --doctor
```

### Option A: ManiSkill3 (Fastest Single-Command Install, CPU or GPU)

```bash
pip install mani_skill mplib

# Verify ManiSkill3 now shows [READY] in the Environment Doctor
python3 examples/04_run_benchmarks.py --doctor
```

### Option B: LIBERO / LIBERO-PRO

```bash
pip install libero robosuite mujoco
export LIBERO_COND="std"   # Options: std (default), swap, task
```

---

## Step 4: Serve a Base Policy & 3D Perception Tools

When evaluating real benchmarks with a VLA backbone (such as $\pi_{0.5}$, OpenVLA, Octo, or your own `BasePolicy`):

```bash
# Terminal 1: Expose any registered BasePolicy over HTTP (POST /act, GET /health)
python3 scripts/run_xharness.py serve-policy --policy mock_reaching --host 127.0.0.1 --port 8000

# Terminal 2: (Optional) Start the 3D perception foundation-model server (SAM 2 + GroundingDINO + CoTracker3)
python3 scripts/serve_fm_tools.py --host 127.0.0.1 --port 8011

# Terminal 3: Point X-Harness benchmarks to your policy server
export XHARNESS_POLICY_URL="http://127.0.0.1:8000"
python3 examples/04_run_benchmarks.py --benchmark mock --policy http --policy-url http://127.0.0.1:8000 --episodes 4
```

Ready to add your own model, tool, or policy representation? Continue to **[`docs/extending.md`](extending.md)**.
