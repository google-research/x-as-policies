// Verified study data synced directly with results/paper_tables.json and x_harness
window.XH_DATA = {
  featuredVideos: [
    { id: "ttt", cat: "robodojo", title: "Play Tic-Tac-Toe", bench: "RoboDojo", seed: "Matched Layout #20 · 5×", tag: "Gated evolution", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 19/20", leftLbl: "WALL-OSS-1.0-lite · Fail", rightLbl: "X-Harness · 19/20 Pass", src: "assets/videos/pairs/play_tic_tac_toe.mp4", poster: "assets/posters/robodojo_play_tic_tac_toe.jpg" },
    { id: "pour", cat: "robodojo", title: "Pour By Language", bench: "RoboDojo", seed: "Matched Layout #20 · 4×", tag: "Shift routing", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 20/20", leftLbl: "WALL-OSS-1.0-lite · Fail", rightLbl: "X-Harness · 20/20 Pass", src: "assets/videos/pairs/pour_by_language.mp4", poster: "assets/posters/robodojo_pour_by_language.jpg" },
    { id: "charger", cat: "robodojo", title: "Plug In Charger", bench: "RoboDojo", seed: "Matched Layout #20 · 2×", tag: "Watchdog rescue", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 17/20", leftLbl: "WALL-OSS-1.0-lite · Fail", rightLbl: "X-Harness · 17/20 Pass", src: "assets/videos/pairs/plug_in_charger.mp4", poster: "assets/posters/robodojo_plug_in_charger.jpg" },
    { id: "dish", cat: "robocasa", title: "Load Dishwasher", bench: "RoboCasa365", seed: "Matched Seed #5 · 10×", tag: "Shift routing", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 15/20", leftLbl: "Awomo-0.5I Alone · Fail", rightLbl: "X-Harness · 15/20 Pass", src: "assets/videos/pairs/LoadDishwasher.mp4", poster: "assets/posters/robocasa_load_dishwasher.jpg" },
  ],

  presets: {
    shifted_vla: {
      badge: "L1 to L6 active: VLA + shift logic",
      activeNodes: ["L1", "L2", "L3", "L4", "L5", "L6"],
      hotConduits: ["c-l1-l2", "c-l2-l3", "c-l3-l4", "c-l4-l3", "c-l4-l5", "c-l5-l2", "c-l3-l6", "c-l6-l4"],
      recipe: { action: "2D sub-goals -> VLA", form: "Free-form Python", evolve: "Gated (4 to 8 rds)", runtime: "25 Hz + Rescue" },
      cfg: { base: "shift", vlm: "frontier", tier: "semi" },
    },
    in_dist_vla: {
      badge: "L3 to L4 active: direct VLA passthrough (97.2%)",
      activeNodes: ["L3", "L4"],
      hotConduits: ["c-l3-l4", "c-l4-l3"],
      recipe: { action: "Direct VLA wrapper", form: "Minimal passthrough", evolve: "Policy-alone start", runtime: "Native Hz · 0 calls" },
      cfg: { base: "id", vlm: "frontier", tier: "offline" },
    },
    primitives_only: {
      badge: "L1 to L5 active: 3D primitives without VLA (89.3%)",
      activeNodes: ["L1", "L2", "L3", "L4", "L5"],
      hotConduits: ["c-l1-l2", "c-l2-l3", "c-l3-l4", "c-l4-l3", "c-l4-l5", "c-l5-l2"],
      recipe: { action: "3D OBB -> primitives", form: "Free-form Python", evolve: "Gated (4 to 8 rds)", runtime: "Offline · 0 calls" },
      cfg: { base: "novla", vlm: "frontier", tier: "offline" },
    },
    weak_vlm: {
      badge: "L1 to L5 active: structured template (+7.6 pp) + gate",
      activeNodes: ["L1", "L2", "L3", "L4", "L5"],
      hotConduits: ["c-l1-l2", "c-l2-l3", "c-l3-l4", "c-l4-l3", "c-l4-l5", "c-l5-l2"],
      recipe: { action: "2D sub-goals -> VLA", form: "Template (BT / Coro)", evolve: "Gated (<=2 reg)", runtime: "Offline · 0 calls" },
      cfg: { base: "shift", vlm: "light", tier: "offline" },
    },
  },

  layers: {
    L1: {
      id: "L1", tone: "blue", title: "Perception and 3D tools",
      line: "Gives policy code grounded 3D scene understanding before a single motor command runs.",
      bullets: [
        "Unified vision facade for detection, masks, video tracking, and depth",
        "Strict per-step (16) and per-episode (200) call budgets",
        "Pure-NumPy 3D geometry tools with zero simulator state leakage"
      ],
      slot: "@register_tool", file: "x_harness/tools/{vision,toolbox}.py",
      docUrl: "docs/policies-and-tools.html#tools", docLabel: "Tools & Vision docs",
      takeaways: ["T2"],
      code: `import numpy as np
from x_harness.tools.toolbox import pixel_to_world

@xh.register_tool(category="geometry")
def highest_point(camera):
    """World [x,y,z] of highest valid depth pixel."""
    r, c = np.unravel_index(np.nanargmin(camera["depth"]), camera["depth"].shape)
    return pixel_to_world(camera, int(r), int(c))`
    },
    L2: {
      id: "L2", tone: "blue", title: "Policy code, six forms, and ToolBank",
      line: "Turns VLM reasoning into compact, auditable state machines under one three-method interface.",
      bullets: [
        "Uniform set_task / get_action / update_step contract across all robots",
        "Free-form Python for frontier VLMs; 5 symbolic templates for lighter VLMs",
        "Reusable cross-task Skill Cards and four-hook ToolBank extensions"
      ],
      slot: "Program / ToolBank", file: "x_harness/program/forms.py",
      docUrl: "docs/human-guide.html#step-3-understand-the-3-method-contract-2-min", docLabel: "Program contract docs",
      takeaways: ["T1", "T4"],
      code: `class Program:
    def set_task(self, instr, obs, vision): ...
    def get_action(self) -> dict:
        return {"control": "policy",
                "instruction": self.subgoal, "steps": 8}
    def update_step(self, outcome, obs, vision): ...`
    },
    L3: {
      id: "L3", tone: "blue", title: "Audited host and episode loop",
      line: "Executes frozen policy code locally at 16.7–25 Hz with zero in-loop VLM latency.",
      bullets: [
        "Static AST import allowlist, guarded builtins, and per-call deadlines",
        "Strict split: ProgramError scores 0% while InfrastructureError halts loudly",
        "Zero-dependency --replay export to inspect every frame in a browser"
      ],
      slot: "ProgramHost", file: "x_harness/{program/host,harness/runner}.py",
      docUrl: "docs/agents.html#the-eleven-invariants", docLabel: "Runtime & safety docs",
      takeaways: ["T3"],
      code: `host = xh.ProgramHost(source, form="freeform")
res = xh.run_episode(host, episode, vision)
# ProgramError -> scored 0% (or Rescue takes over)
# InfrastructureError -> propagates, never scored`
    },
    L4: {
      id: "L4", tone: "blue", title: "Base policies and unified benchmarks",
      line: "Connects any VLA server or motion primitive suite behind one validated action contract.",
      bullets: [
        "Supports OpenPI WebSocket, HTTP /act, or in-process Python policies",
        "Validates bounds and control schemas before touching any simulator",
        "Enforces disjoint train/test seeds with logged test-split access"
      ],
      slot: "make_benchmark", file: "x_harness/{policies,benchmarks}/",
      docUrl: "docs/benchmarks.html", docLabel: "Benchmarks & protocols",
      takeaways: ["T1", "T5"],
      code: `bench = xh.make_benchmark("libero", policy="ws://gpu:8000")
ep = bench.make_episode("libero_10_t1", seed=1000)
out = ep.execute({"control": "pick", "xyz": [0.1, 0.0, 0.04]})`
    },
    L5: {
      id: "L5", tone: "teal", title: "Pre-test evolution and selection gate",
      line: "Iteratively repairs policy code on training seeds only, then freezes winners with SHA manifests.",
      bullets: [
        "4-part gate: strict train gain, <=2 regressions, progress tie-break, diff feedback",
        "Auto-starts from policy_alone when the base VLA beats round-0 code",
        "Never touches held-out test seeds; caches VLM replies for free resumes"
      ],
      slot: "SelectionGate", file: "x_harness/harness/evolution.py",
      docUrl: "docs/human-guide.html#step-5-evolve-a-program-under-the-selection-gate-3-min", docLabel: "Evolution & gate docs",
      takeaways: ["T6"],
      code: `loop = xh.EvolutionLoop(
    bench, task, vlm, rounds=8, effort="high",
    gate=xh.SelectionGate(max_regressions=2),
    skill_library=lib, out="programs/task/vlm.py"
).run()`
    },
    L6: {
      id: "L6", tone: "amber", title: "Watchdog and bounded rescue",
      line: "Keeps native speed on normal steps and calls a VLM only when a physical fault triggers.",
      bullets: [
        "Task-neutral triggers: empty jaw, drops, blocked moves, and stagnation",
        "Multi-turn observation-grounded takeover capped at 24 VLM turns",
        "Clean handback to frozen code once recovery succeeds (+11.7 pp on RoboCasa)"
      ],
      slot: "Watchdog / Rescue", file: "x_harness/harness/rescue.py",
      docUrl: "docs/extending.html#6-rescue-thresholds-and-triggers", docLabel: "Watchdog & rescue docs",
      takeaways: ["T7"],
      code: `from x_harness.harness.rescue import PRESETS

rescue = xh.Rescue(vlm, mode="full_watchdog",
                   thresholds=PRESETS["robocasa"],
                   max_turns=24, effort="medium")
res = xh.run_episode(host, ep, vision, rescue=rescue)`
    },
  },

  takeaways: [
    {
      id: "T1", short: "Action", track: "Starting from VLMs",
      title: "Marked 2D sub-goals beat direct 3D poses",
      metric: "17.3% → 51.9%", big: "+34.6 pp",
      brief: "2D target pins let VLAs execute motion reliably.",
      thesis: "Delegate motion to VLAs via target-marked sub-goals, or query 3D perception tools when depth is accurate.",
      file: "x_harness/program/contract.py", fig: "assets/figures/fig_action.png",
      figCap: "Study 1: Direct 3D poses vs. target-marked sub-goals and 3D perception"
    },
    {
      id: "T2", short: "Context", track: "Starting from VLMs",
      title: "Give full video and accurate depth before coding",
      metric: "30.3% → 51.9% · +16.4*", big: "+21.6 pp",
      brief: "Continuous video and sensor depth eliminate blind guesses.",
      thesis: "Pass full demonstration video, task notes, and RGB-D tool outputs before writing policy code.",
      file: "x_harness/harness/context.py", fig: "assets/figures/fig_context.png",
      figCap: "Study 2: Pre-coding context and depth accuracy ablations"
    },
    {
      id: "T3", short: "Speed", track: "Starting from VLMs",
      title: "Closed-loop policy code removes VLM stalls",
      metric: "0.5–10 → 16.7–25 Hz", big: "16.7–25 Hz",
      brief: "CPU feedback loops run at native Hz with zero VLM wait.",
      thesis: "Run feedback loops in CPU policy code at native Hz; never block every step on a VLM call.",
      file: "x_harness/harness/runner.py", fig: "assets/figures/fig_online.png",
      figCap: "Study 3: Wait-adjusted control rate for in-loop VLM vs. closed-loop code"
    },
    {
      id: "T4", short: "Forms", track: "Starting from VLMs",
      title: "Match code structure to VLM capability",
      metric: "+7.6 / -5.9 / -3.0", big: "6 forms",
      brief: "Templates lift lighter VLMs; frontier VLMs peak free-form.",
      thesis: "Symbolic templates lift weaker VLMs (+7.6 pp), while strong VLMs peak in free-form Python.",
      file: "x_harness/program/forms.py", fig: "assets/figures/fig_forms.png",
      figCap: "Study 4: Structured code forms vs. free-form Python across VLM scales"
    },
    {
      id: "T5", short: "Routing", track: "Starting from VLAs",
      title: "Route trained skills direct; branch on shifts",
      metric: "23.6% → 97.5%", big: "97.5%",
      brief: "Direct VLA on trained skills; branch into code on shifts.",
      thesis: "Keep peak VLA accuracy on trained skills; branch into code and 3D primitives on memory or shifts.",
      file: "x_harness/harness/runner.py", fig: "assets/figures/fig_where.png",
      figCap: "Study 5: Capability-aware routing across in-distribution and shifted tasks"
    },
    {
      id: "T6", short: "Evolution", track: "Starting from VLAs",
      title: "Gated evolution beats zero-shot drafts",
      metric: "50.3% → 88.9% → 91.7*", big: "91.7%",
      brief: "Four-part regression gate prevents drift across training seeds.",
      thesis: "Regression gating (<=2 breaks) plus near-miss merge unlocks monotonic gains on training seeds.",
      file: "x_harness/harness/evolution.py", fig: "assets/figures/fig_improve.png",
      figCap: "Study 6: Gated evolution rounds, ungated ablation, and ToolBank parity"
    },
    {
      id: "T7", short: "Rescue", track: "Starting from VLAs",
      title: "Trigger multi-turn rescue only on physical faults",
      metric: "65.6% → 77.3% (pool)", big: "+11.7 pp",
      brief: "Watchdog triggers bounded VLM rescue only on faults.",
      thesis: "Run evolved code offline at native speed; trigger bounded multi-turn VLM rescue only on physical faults.",
      file: "x_harness/harness/rescue.py", fig: "assets/figures/fig_runtime.png",
      figCap: "Study 7: Offline vs. semi-online triggered rescue vs. full-online"
    },
  ],

  sockets: [
    {
      id: "tool", title: "Perception & 3D Tools", path: "@register_tool", tone: "sky",
      desc: "Decorate any pure Python geometry function and expose it automatically to VLM prompts.",
      docUrl: "docs/extending.html#2-a-tool",
      icon: "M6 18L18 6M8 6h10v10",
      code: `import x_harness as xh

@xh.register_tool(category="geometry")
def grasp_yaw(camera, mask):
    """Principal grasp angle (deg) from mask and depth."""
    obb = xh.tools.toolbox.object_obb_3d(camera, mask)
    return obb["grasp_yaw_deg"] if obb["ok"] else None`
    },
    {
      id: "policy", title: "Base VLA Policies", path: "predict(obs, instr)", tone: "mint",
      desc: "Plug in a Python function, HTTP /act endpoint, or OpenPI WebSocket policy server.",
      docUrl: "docs/extending.html#1-a-base-policy",
      icon: "M4 12h16M12 4v16",
      code: `def my_policy(obs, instruction):
    return [dx, dy, dz, gripper_open]  # (D,) or (N, D)

# In-process or serve over HTTP (/act, /reset, /health):
bench = xh.make_benchmark("mock", policy=my_policy)
# CLI: xharness serve-policy --policy mock --port 8000`
    },
    {
      id: "bench", title: "Custom Simulators", path: "_template/", tone: "lavender",
      desc: "Copy 4 template files to wrap any MuJoCo, SAPIEN, or Isaac environment with SplitGuard.",
      docUrl: "docs/extending.html#3-a-benchmark",
      icon: "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z",
      code: `# cp -r x_harness/benchmarks/_template x_harness/benchmarks/my_robot
class MyEpisode(xh.Episode):
    def observe(self): ...
    def execute(self, action):
        clean = CONTRACT.validate(action, self.robot)
        return self._step_sim(clean)`
    },
    {
      id: "form", title: "Code Forms", path: "program/forms.py", tone: "amber",
      desc: "Run free-form Python or 5 structured templates (BT, coroutines, rules, PDDL, ReKep).",
      docUrl: "docs/extending.html#5-a-code-form",
      icon: "M4 7h16M4 12h10M4 17h13",
      code: `# Six built-in forms: freeform, coro, rules, bt, pddl, rekep
host = xh.ProgramHost(source, form="bt")
# Extend: add interpreter class + GUIDE[name] in forms.py`
    },
    {
      id: "rescue", title: "Rescue Watchdogs", path: "harness/rescue.py", tone: "rose",
      desc: "Define custom force, slip, or stagnation thresholds that wake multi-turn VLM recovery.",
      docUrl: "docs/extending.html#6-rescue-thresholds-and-triggers",
      icon: "M12 3L2 20h20L12 3zM12 10v4M12 17h.01",
      code: `class ForceWatchdog(xh.Watchdog):
    def observe(self, outcome, obs, step_lim=None):
        if obs.get("wrist_force_n", 0) > 25.0:
            return "excess_force"
        return super().observe(outcome, obs, step_lim)`
    },
  ],

  recipeBases: {
    id: {
      label: "In-dist VLA",
      action: "Direct VLA passthrough (keep peak trained accuracy)",
      actionTk: "T5",
      evidence: "LIBERO Std 97.2% · zero code overhead",
      hasPolicy: true,
      inDist: true,
      needsLogic: false,
      evolveSummary: "Policy-alone wrapper baseline (0 rounds needed)",
    },
    shift: {
      label: "VLA + shift / memory",
      action: "Stateful policy code sending 2D-marked sub-goals to VLA",
      actionTk: "T1",
      evidence: "LIBERO-PRO 58.6% -> 95.4% · RoboMME 50.0% -> 89.7%",
      hasPolicy: true,
      inDist: false,
      needsLogic: true,
      evolveSummary: "4 to 8 gated rounds on train seeds (max 2 regressions)",
    },
    novla: {
      label: "No VLA (3D depth)",
      action: "RGB-D perception tools (3D OBB) driving motion primitives",
      actionTk: "T2",
      evidence: "ManiSkill3 89.3% with zero base policy (accurate depth)",
      hasPolicy: false,
      inDist: false,
      needsLogic: true,
      evolveSummary: "4 to 8 gated rounds + ToolBank on train seeds",
    },
  },
  recipeVlms: {
    frontier: {
      form: "freeform",
      formLabel: "Free-form Python (avoids -3.0 to -5.9 pp template tax)",
      modelHint: "<model-id>",
      effort: "high",
    },
    light: {
      form: "bt",
      formLabel: "Structured template: bt / rules / coro (+7.6 pp lift)",
      modelHint: "<model-id>",
      effort: "medium",
    },
  },
  recipeTiers: {
    offline: {
      label: "Offline frozen code · 16.7 to 25 Hz · 0 test-time VLM calls",
      short: "Offline (0 calls)",
      evidenceDelta: "Native control rate · zero API wait",
    },
    semi: {
      label: "Semi-online Watchdog rescue · native Hz + <=24 rescue turns on faults",
      short: "Semi-online rescue",
      evidenceDelta: "RoboCasa pool 65.6% -> 77.3% (+11.7 pp)",
    },
  },

  videos: [
    { cat: "robodojo", title: "Play Tic-Tac-Toe", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "5×", seed: "Layout #20", tag: "Symbolic logic", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 19/20", leftLbl: "WALL-OSS-1.0-lite · Fail", rightLbl: "X-Harness · 19/20 Pass", src: "assets/videos/pairs/play_tic_tac_toe.mp4", poster: "assets/posters/robodojo_play_tic_tac_toe.jpg" },
    { cat: "robodojo", title: "Plug In Charger", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "2×", seed: "Layout #20", tag: "Watchdog rescue", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 17/20", leftLbl: "WALL-OSS-1.0-lite · Fail", rightLbl: "X-Harness · 17/20 Pass", src: "assets/videos/pairs/plug_in_charger.mp4", poster: "assets/posters/robodojo_plug_in_charger.jpg" },
    { cat: "robodojo", title: "Align Blocks", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "1×", seed: "Layout #20", tag: "Gated evolution", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 20/20", leftLbl: "WALL-OSS-1.0-lite · Fail", rightLbl: "X-Harness · 20/20 Pass", src: "assets/videos/pairs/align_blocks.mp4", poster: "assets/posters/robodojo_align_blocks.jpg" },
    { cat: "robodojo", title: "Play Xylophone", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "3×", seed: "Layout #21", tag: "3D perception code", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 19/20", leftLbl: "WALL-OSS-1.0-lite · Fail", rightLbl: "X-Harness · 19/20 Pass", src: "assets/videos/pairs/play_Xylophone.mp4", poster: "assets/posters/robodojo_play_xylophone.jpg" },
    { cat: "robodojo", title: "Pour By Language", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "4×", seed: "Layout #20", tag: "Shift routing", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 20/20", leftLbl: "WALL-OSS-1.0-lite · Fail", rightLbl: "X-Harness · 20/20 Pass", src: "assets/videos/pairs/pour_by_language.mp4", poster: "assets/posters/robodojo_pour_by_language.jpg" },
    { cat: "robodojo", title: "Push-T", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "3×", seed: "Layout #20", tag: "Closed loop", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 20/20", leftLbl: "WALL-OSS-1.0-lite · Fail", rightLbl: "X-Harness · 20/20 Pass", src: "assets/videos/pairs/push_T.mp4", poster: "assets/posters/robodojo_push_t.jpg" },
    { cat: "robocasa", title: "Load Dishwasher", bench: "RoboCasa365", policy: "Awomo-0.5I", speed: "10×", seed: "Seed #5", tag: "Shift routing", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 15/20", leftLbl: "Awomo-0.5I Alone · Fail", rightLbl: "X-Harness · 15/20 Pass", src: "assets/videos/pairs/LoadDishwasher.mp4", poster: "assets/posters/robocasa_load_dishwasher.jpg" },
    { cat: "robocasa", title: "Steam In Microwave", bench: "RoboCasa365", policy: "Awomo-0.5I", speed: "12×", seed: "Seed #0", tag: "Gated evolution", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 20/20", leftLbl: "Awomo-0.5I Alone · Fail", rightLbl: "X-Harness · 20/20 Pass", src: "assets/videos/pairs/SteamInMicrowave.mp4", poster: "assets/posters/robocasa_steam_in_microwave.jpg" },
    { cat: "robocasa", title: "Store Leftovers", bench: "RoboCasa365", policy: "Awomo-0.5I", speed: "12×", seed: "Seed #7", tag: "Watchdog rescue", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 12/20", leftLbl: "Awomo-0.5I Alone · Fail", rightLbl: "X-Harness · 12/20 Pass", src: "assets/videos/pairs/StoreLeftoversInBowl.mp4", poster: "assets/posters/robocasa_store_leftovers_in_bowl.jpg" },
    { cat: "robocasa", title: "Wash Fruit Colander", bench: "RoboCasa365", policy: "Awomo-0.5I", speed: "12×", seed: "Seed #3", tag: "Sub-goal control", isPair: true, leftShort: "Base · Fail", rightShort: "X-Harness · 14/20", leftLbl: "Awomo-0.5I Alone · Fail", rightLbl: "X-Harness · 14/20 Pass", src: "assets/videos/pairs/WashFruitColander.mp4", poster: "assets/posters/robocasa_wash_fruit_colander.jpg" },
  ],

  table2: {
    topTitle: "Single-VLM offline recipe across 8 benchmarks (267 tasks)",
    top: [
      { name: "RoboMME (16)", vla: "MME-VLA†", official: 44.5, rerun: 50.0, flash: 64.7, sonnet: 77.8, opus: 89.7, gain: 39.7, best: "opus" },
      { name: "LIBERO-PRO (40×4)", vla: "pi0.5", official: null, rerun: 58.6, flash: 82.2, sonnet: 89.3, opus: 95.4, gain: 36.8, best: "opus" },
      { name: "LIBERO Std (40)", vla: "pi0.5", official: null, rerun: 97.2, flash: 96.6, sonnet: 97.5, opus: 96.1, gain: -1.1, best: "sonnet" },
      { name: "RoboTwin 2.0 (50)", vla: "pi0.5", official: 70.7, rerun: 76.6, flash: 75.9, sonnet: 83.4, opus: 88.6, gain: 12.0, best: "opus" },
      { name: "RoboCasa Fixed (37)", vla: "pi0.5", official: 16.9, officialNote: "‡", rerun: 29.1, flash: 31.1, sonnet: 33.4, opus: 37.6, gain: 8.5, best: "opus" },
      { name: "RoboCasa Mobile (13)", vla: "pi0.5", official: 16.9, officialNote: "‡", rerun: 6.2, flash: 8.8, sonnet: 20.0, opus: 28.8, gain: 22.7, best: "opus" },
      { name: "RoboDojo · pi0.5 (42)", vla: "pi0.5", official: 6.9, rerun: 9.6, flash: 17.1, sonnet: 18.8, opus: 28.1, gain: 18.5, best: "opus" },
      { name: "RoboDojo · DM0.5 (42)", vla: "DM0.5", official: 19.3, rerun: 19.6, flash: 21.1, sonnet: 21.6, opus: 31.1, gain: 11.4, best: "opus" },
      { name: "VLABench (49)", vla: "pi0.5", official: null, rerun: 25.5, flash: 36.3, sonnet: 52.1, opus: 68.3, gain: 42.8, best: "opus" },
      { name: "SimplerEnv (6)", vla: "pi0", official: null, rerun: 57.5, flash: 83.3, sonnet: 93.3, opus: 82.5, gain: 25.0, best: "sonnet" },
      { name: "ManiSkill3 (14)", vla: "none§", official: null, rerun: null, flash: 69.6, sonnet: 81.8, opus: 89.3, gain: null, best: "opus" },
    ],
    bottomTitle: "Stronger base policies and three-VLM pool scaling",
    bottom: [
      { name: "RoboCasa (50) · Argon", vla: "Awomo-0.5I¶", official: 64.4, offline: 65.0, semi: 65.7, full: 75.2, gain: 10.8, best: "full" },
      { name: "RoboCasa (50) · Pool", vla: "Awomo-0.5I¶", official: 64.4, offline: 65.6, semi: 77.3, semiNote: "‖", full: null, gain: 12.9, best: "semi" },
      { name: "RoboDojo (42) · Argon", vla: "Awomo-0.5I¶", official: 29.6, offline: 40.0, semi: 43.9, full: 49.2, gain: 19.6, best: "full" },
      { name: "RoboDojo (42) · Pool", vla: "Awomo-0.5I¶", official: 29.6, offline: 45.1, semi: 51.4, full: 53.2, gain: 23.6, best: "full" },
      { name: "RoboDojo (42) · Pool", vla: "WALL-OSS¶", official: 35.0, offline: 57.0, semi: 62.2, semiNote: "‖", full: null, gain: 27.2, best: "semi" },
    ],
    footnotes: [
      "† Harness calls sub-goal MME-VLA; Official and Rerun use the strongest memory variant.",
      "‡ RoboCasa official 16.9 covers all 50 tasks (Rerun 23.1; full-body 36.0 Opus offline).",
      "§ ManiSkill3 runs 3D primitives only with no base policy.",
      "¶ Official leaderboard reference for matching checkpoints (Awomo-0.5I / WALL-OSS-1.0-lite).",
      "‖ Multi-turn rescue stage (replaces Full-online); other rows use one-shot takeovers. WALL-OSS-1.0-lite reports five-axis macro mean (57.0, 62.4 pooled); Awomo-0.5I reports pooled success.",
    ],
  },

  quickstart: {
    cli: `git clone https://github.com/google-research/x-as-policies.git
cd x-as-policies && pip install -e .   # lightweight core

xharness wizard                        # preflight check + recipe
xharness run \\
  --program programs/mock/button_unmask_swap/reference.py \\
  --replay replay.html                 # zero-dep browser replay`,
    sdk: `import x_harness as xh

bench = xh.make_benchmark("mock")
vlm = xh.make_vlm("anthropic", model="claude-...",
                  effort="high")
res = xh.EvolutionLoop(
    bench, "button_unmask_swap", vlm, rounds=8
).run()
print(res["evaluation"]["rate"])`,
    agent: `# Bundled standard Agent Skill + invariants:
#   .agents/skills/xharness-quickstart/SKILL.md
#   AGENTS.md             -> 11 architectural invariants
#   docs/AGENT_HANDOFF.md -> exact schemas and 7 playbooks

pytest -q && python scripts/render_tables.py --check`,
  },
};
