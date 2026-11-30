// Verified study data synced directly with results/paper_tables.json and x_harness 0.3.0
window.XH_DATA = {
  featuredVideos: [
    { id: "dish", title: "Load Dishwasher", bench: "RoboCasa365", tag: "T5 · Shift Routing", src: "assets/videos/pairs/LoadDishwasher.mp4", poster: "assets/posters/robocasa_load_dishwasher.jpg" },
    { id: "ttt", title: "Play Tic-Tac-Toe", bench: "RoboDojo", tag: "T6 · Gated Evolution", src: "assets/videos/pairs/play_tic_tac_toe.mp4", poster: "assets/posters/robodojo_play_tic_tac_toe.jpg" },
    { id: "charger", title: "Plug In Charger", bench: "RoboDojo", tag: "T7 · Watchdog Rescue", src: "assets/videos/pairs/plug_in_charger.mp4", poster: "assets/posters/robodojo_plug_in_charger.jpg" },
    { id: "yam3", title: "3-Blink Bean Scoop", bench: "Real YAM", tag: "Real Hardware · Live", src: "assets/videos/real_yam/bean_scooping_3blink.mp4", poster: "assets/posters/yam_bean_scooping_3_blinks.jpg" },
  ],

  presets: {
    shifted_vla: {
      badge: "Active: L1-L6 · VLA + Shift Logic",
      activeNodes: ["L1", "L2", "L3", "L4", "L5", "L6"],
      hotConduits: ["c-l1-l2", "c-l2-l3", "c-l3-l4", "c-l4-l3", "c-l4-l5", "c-l5-l2", "c-l3-l6", "c-l6-l4"],
    },
    primitives_only: {
      badge: "Active: L1-L5 · 3D Primitives (No VLA)",
      activeNodes: ["L1", "L2", "L3", "L4", "L5"],
      hotConduits: ["c-l1-l2", "c-l2-l3", "c-l3-l4", "c-l4-l3", "c-l4-l5", "c-l5-l2"],
    },
    weak_vlm: {
      badge: "Active: L2 Structured Form + L5 Gate",
      activeNodes: ["L1", "L2", "L3", "L4", "L5"],
      hotConduits: ["c-l1-l2", "c-l2-l3", "c-l3-l4", "c-l4-l3", "c-l4-l5", "c-l5-l2"],
    },
    real_yam: {
      badge: "Active: RGB Vision + 7 Hardware Gates",
      activeNodes: ["L1", "L2", "L3", "L4", "L6"],
      hotConduits: ["c-l1-l2", "c-l2-l3", "c-l3-l4", "c-l4-l3", "c-l3-l6", "c-l6-l4"],
    },
  },

  layers: {
    L1: {
      id: "L1", tone: "blue", title: "Perception & 3D Tools",
      line: "Budgeted detection, video tracking, depth, and pure-NumPy geometry.",
      slot: "@register_tool", file: "x_harness/tools/{vision,toolbox}.py",
      takeaways: ["T2"],
      code: `@xh.register_tool(category="geometry")
def highest_point(camera):
    """World [x,y,z] of highest depth pixel."""
    return vision.pixel_to_world(camera, r, c)
# Built-in: detect, get_scene_graph, track,
# analyze_demo_video, depth, object_obb_3d`
    },
    L2: {
      id: "L2", tone: "blue", title: "Policy Code, 6 Forms & ToolBank",
      line: "One 3-method contract across Free-form, Coro, Rules, BT, PDDL, ReKep.",
      slot: "Program / ToolBank", file: "x_harness/program/forms.py",
      takeaways: ["T1", "T4"],
      code: `class Program:
    def set_task(self, instr, obs, vision): ...
    def get_action(self) -> dict:
        return {"control": "policy",
                "instruction": self.subgoal, "steps": 8}
    def update_step(self, outcome, obs, vision): ...`
    },
    L3: {
      id: "L3", tone: "blue", title: "Audited Host & Episode Loop",
      line: "Static AST audit, deadlines, and ProgramError vs. InfrastructureError.",
      slot: "ProgramHost", file: "x_harness/{program/host,harness/runner}.py",
      takeaways: ["T3"],
      code: `host = xh.ProgramHost(source, form="freeform")
res = xh.run_episode(host, episode, vision)
# ProgramError -> scored 0% (or Rescue takes over)
# InfrastructureError -> propagates, never scored`
    },
    L4: {
      id: "L4", tone: "blue", title: "Base Policies & Unified Benchmarks",
      line: "One Episode interface, seed-locked SplitGuard, 7 Real YAM safety gates.",
      slot: "make_benchmark", file: "x_harness/{policies,benchmarks}/",
      takeaways: ["T1", "T5"],
      code: `bench = xh.make_benchmark("libero", policy="ws://gpu:8000")
ep = bench.make_episode("libero_10_t1", seed=1000)
out = ep.execute({"control": "pick", "xyz": [0.1, 0.0, 0.04]})`
    },
    L5: {
      id: "L5", tone: "teal", title: "Pre-Test Evolution & Selection Gate",
      line: "4-part regression gate on training seeds only; freezes SHA-pinned code.",
      slot: "SelectionGate", file: "x_harness/harness/evolution.py",
      takeaways: ["T6"],
      code: `loop = xh.EvolutionLoop(
    bench, task, vlm, rounds=8, effort="high",
    gate=xh.SelectionGate(max_regressions=2),
    skill_library=lib, out="programs/task/vlm.py"
).run()`
    },
    L6: {
      id: "L6", tone: "amber", title: "Watchdog & Bounded Rescue",
      line: "Task-neutral physical triggers invoke multi-turn VLM rescue + handback.",
      slot: "Watchdog / Rescue", file: "x_harness/harness/rescue.py",
      takeaways: ["T7"],
      code: `rescue = xh.Rescue(vlm, mode="full_watchdog",
                   thresholds=xh.PRESETS["robocasa"],
                   max_turns=24, effort="medium")
res = xh.run_episode(host, ep, vision, rescue=rescue)`
    },
  },

  takeaways: [
    {
      id: "T1", short: "Action", track: "Track A · From VLMs",
      title: "2D Marked Sub-goals Beat Direct 3D Poses",
      metric: "17.3% → 51.9%", big: "+34.6 pp",
      brief: "2D target pins let VLAs execute motion reliably.",
      thesis: "Delegate motion to VLAs via target-marked sub-goals, or 3D perception tools when depth is accurate.",
      file: "x_harness/program/contract.py", fig: "assets/figures/fig_action.png",
      figCap: "Study 1: Direct 3D poses vs. target-marked sub-goals & 3D perception"
    },
    {
      id: "T2", short: "Context", track: "Track A · From VLMs",
      title: "Full Video & Accurate Depth Before Coding",
      metric: "30.3% → 51.9% · +16.4*",
      big: "+21.6 pp",
      brief: "Continuous video & sensor depth eliminate blind guesses.",
      thesis: "Pass full demonstration video, task notes, and RGB-D tool outputs before writing policy code.",
      file: "x_harness/harness/context.py", fig: "assets/figures/fig_context.png",
      figCap: "Study 2: Pre-coding context & depth accuracy ablations"
    },
    {
      id: "T3", short: "Speed", track: "Track A · From VLMs",
      title: "Closed-Loop Policy Code Eliminates VLM Stalls",
      metric: "0.5–10 → 16.7–25 Hz", big: "25 Hz",
      brief: "CPU feedback loops run native Hz with zero VLM wait.",
      thesis: "Run feedback loops in CPU policy code at native Hz; never block every step on a VLM call.",
      file: "x_harness/harness/runner.py", fig: "assets/figures/fig_online.png",
      figCap: "Study 3: Wait-adjusted control rate — in-loop VLM vs. closed-loop code"
    },
    {
      id: "T4", short: "Forms", track: "Track A · From VLMs",
      title: "Match Code Structure to VLM Strength",
      metric: "+7.6 / -5.9 / -3.0", big: "6 Forms",
      brief: "Templates lift lighter VLMs; frontier VLMs peak free-form.",
      thesis: "Symbolic templates lift weaker VLMs (+7.6 pp), while strong VLMs peak in free-form Python.",
      file: "x_harness/program/forms.py", fig: "assets/figures/fig_forms.png",
      figCap: "Study 4: Structured code forms vs. free-form Python across VLM scales"
    },
    {
      id: "T5", short: "Routing", track: "Track B · From VLAs",
      title: "Route Trained Skills Direct; Add Logic on Shifts",
      metric: "23.6% → 97.5%", big: "97.5%",
      brief: "Direct VLA on trained skills; branch code on shifts.",
      thesis: "Keep peak VLA accuracy on trained skills; branch into code + 3D primitives on memory or shifts.",
      file: "x_harness/harness/runner.py", fig: "assets/figures/fig_where.png",
      figCap: "Study 5: Capability-aware routing across in-distribution and shifted tasks"
    },
    {
      id: "T6", short: "Evolution", track: "Track B · From VLAs",
      title: "4–8 Gated Rounds Beat Zero-Shot & Ungated",
      metric: "50.3% → 88.9% → 91.7*", big: "91.7%",
      brief: "4-part regression gate prevents drift across train seeds.",
      thesis: "Regression gating (<=2 breaks) + near-miss merge unlocks monotonic gains on training seeds.",
      file: "x_harness/harness/evolution.py", fig: "assets/figures/fig_improve.png",
      figCap: "Study 6: Gated evolution rounds, ungated ablation, and ToolBank parity"
    },
    {
      id: "T7", short: "Rescue", track: "Track B · From VLAs",
      title: "Semi-Online Watchdog Rescue",
      metric: "65.6% → 77.3% (pool)", big: "+11.7 pp",
      brief: "Watchdog triggers bounded VLM rescue only on faults.",
      thesis: "Run evolved code offline at native speed; trigger bounded multi-turn VLM rescue only on physical faults.",
      file: "x_harness/harness/rescue.py", fig: "assets/figures/fig_runtime.png",
      figCap: "Study 7: Offline vs. Semi-online triggered rescue vs. Full-online"
    },
  ],

  sockets: [
    {
      id: "tool", title: "+ New Tool", path: "@register_tool",
      icon: "M6 18L18 6M8 6h10v10",
      code: `import x_harness as xh

@xh.register_tool(category="geometry")
def grasp_yaw(camera, mask):
    """Principal grasp angle (deg) from mask + depth."""
    obb = xh.tools.toolbox.object_obb_3d(camera, mask)
    return obb["grasp_yaw_deg"] if obb["ok"] else None`
    },
    {
      id: "policy", title: "+ New Policy", path: "predict(obs, instr)",
      icon: "M4 12h16M12 4v16",
      code: `def my_policy(obs, instruction):
    return [dx, dy, dz, gripper_open]  # (D,) or (N, D)

# In-process OR serve over HTTP (/act, /reset, /health):
bench = xh.make_benchmark("mock", policy=my_policy)
# CLI: xharness serve-policy --policy mock --port 8000`
    },
    {
      id: "bench", title: "+ New Benchmark", path: "_template/",
      icon: "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z",
      code: `# cp -r x_harness/benchmarks/_template x_harness/benchmarks/my_robot
class MyEpisode(xh.Episode):
    def observe(self): ...
    def execute(self, action):
        clean = CONTRACT.validate(action, self.robot)
        return self._step_sim(clean)`
    },
    {
      id: "form", title: "+ Code Form", path: "program/forms.py",
      icon: "M4 7h16M4 12h10M4 17h13",
      code: `# 6 built-in forms: freeform, coro, rules, bt, pddl, rekep
host = xh.ProgramHost(source, form="bt")
# Extend: add interpreter class + GUIDE[name] in forms.py`
    },
    {
      id: "rescue", title: "+ Rescue Trigger", path: "harness/rescue.py",
      icon: "M12 3L2 20h20L12 3zM12 10v4M12 17h.01",
      code: `class ForceWatchdog(xh.Watchdog):
    def observe(self, outcome, obs, step_lim=None):
        if obs.get("wrist_force_n", 0) > 25.0:
            return "excess_force"
        return super().observe(outcome, obs, step_lim)`
    },
  ],

  gates: [
    { num: 1, name: "Dry-Run", sub: "0 motion" },
    { num: 2, name: "Confirm", sub: "OPEN/START" },
    { num: 3, name: "Localhost", sub: "127.0.0.1" },
    { num: 4, name: "Pin Hash", sub: "ckpt+norm" },
    { num: 5, name: "Chunk", sub: "<=1.0 rad" },
    { num: 6, name: "30 Hz", sub: "hold trap" },
    { num: 7, name: "Mask", sub: "exit 2" },
  ],

  videos: [
    { cat: "robocasa", title: "Load Dishwasher", bench: "RoboCasa365", policy: "Awomo-0.5I", speed: "10×", tag: "T5 · Shift", src: "assets/videos/pairs/LoadDishwasher.mp4", poster: "assets/posters/robocasa_load_dishwasher.jpg" },
    { cat: "robocasa", title: "Steam In Microwave", bench: "RoboCasa365", policy: "Awomo-0.5I", speed: "12×", tag: "T6 · Evolve", src: "assets/videos/pairs/SteamInMicrowave.mp4", poster: "assets/posters/robocasa_steam_in_microwave.jpg" },
    { cat: "robocasa", title: "Store Leftovers", bench: "RoboCasa365", policy: "Awomo-0.5I", speed: "12×", tag: "T7 · Rescue", src: "assets/videos/pairs/StoreLeftoversInBowl.mp4", poster: "assets/posters/robocasa_store_leftovers_in_bowl.jpg" },
    { cat: "robocasa", title: "Wash Fruit Colander", bench: "RoboCasa365", policy: "Awomo-0.5I", speed: "12×", tag: "T5 · Sub-goal", src: "assets/videos/pairs/WashFruitColander.mp4", poster: "assets/posters/robocasa_wash_fruit_colander.jpg" },
    { cat: "robodojo", title: "Play Tic-Tac-Toe", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "5×", tag: "T5 · Logic", src: "assets/videos/pairs/play_tic_tac_toe.mp4", poster: "assets/posters/robodojo_play_tic_tac_toe.jpg" },
    { cat: "robodojo", title: "Plug In Charger", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "2×", tag: "T7 · Rescue", src: "assets/videos/pairs/plug_in_charger.mp4", poster: "assets/posters/robodojo_plug_in_charger.jpg" },
    { cat: "robodojo", title: "Align Blocks", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "1×", tag: "T6 · Evolve", src: "assets/videos/pairs/align_blocks.mp4", poster: "assets/posters/robodojo_align_blocks.jpg" },
    { cat: "robodojo", title: "Play Xylophone", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "3×", tag: "T1 · 3D Code", src: "assets/videos/pairs/play_Xylophone.mp4", poster: "assets/posters/robodojo_play_xylophone.jpg" },
    { cat: "robodojo", title: "Pour By Language", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "4×", tag: "T5 · Shift", src: "assets/videos/pairs/pour_by_language.mp4", poster: "assets/posters/robodojo_pour_by_language.jpg" },
    { cat: "robodojo", title: "Push-T", bench: "RoboDojo", policy: "WALL-OSS-1.0-lite", speed: "3×", tag: "T3 · Closed Loop", src: "assets/videos/pairs/push_T.mp4", poster: "assets/posters/robodojo_push_t.jpg" },
    { cat: "real_yam", title: "Bean Scoop (1 Blink)", bench: "Real YAM", policy: "Adapted pi0.5", speed: "Live", tag: "Real Hardware", src: "assets/videos/real_yam/bean_scooping_1blink.mp4", poster: "assets/posters/yam_bean_scooping_1_blink.jpg" },
    { cat: "real_yam", title: "Bean Scoop (3 Blinks)", bench: "Real YAM", policy: "Adapted pi0.5", speed: "Live", tag: "Real Hardware", src: "assets/videos/real_yam/bean_scooping_3blink.mp4", poster: "assets/posters/yam_bean_scooping_3_blinks.jpg" },
  ],

  table2: {
    topTitle: "Single-VLM Offline Recipe (8 Benchmarks · 267 Tasks)",
    top: [
      { name: "RoboMME (16)", vla: "MME-VLA†", official: 44.5, rerun: 50.0, flash: 64.7, sonnet: 77.8, opus: 89.7, gain: 39.7, best: "opus" },
      { name: "LIBERO-PRO (40×4)", vla: "pi0.5", official: null, rerun: 58.6, flash: 82.2, sonnet: 89.3, opus: 95.4, gain: 36.8, best: "opus" },
      { name: "LIBERO Std (40)", vla: "pi0.5", official: null, rerun: 97.2, flash: 96.6, sonnet: 97.5, opus: 96.1, gain: -1.1, best: "sonnet" },
      { name: "RoboTwin 2.0 (50)", vla: "pi0.5", official: 70.7, rerun: 76.6, flash: 75.9, sonnet: 83.4, opus: 88.6, gain: 12.0, best: "opus" },
      { name: "RoboCasa Fixed (37)", vla: "pi0.5", official: 16.9, rerun: 29.1, flash: 31.1, sonnet: 33.4, opus: 37.6, gain: 8.5, best: "opus" },
      { name: "RoboCasa Mobile (13)", vla: "pi0.5", official: 16.9, rerun: 6.2, flash: 8.8, sonnet: 20.0, opus: 28.8, gain: 22.7, best: "opus" },
      { name: "RoboDojo · pi0.5 (42)", vla: "pi0.5", official: 6.9, rerun: 9.6, flash: 17.1, sonnet: 18.8, opus: 28.1, gain: 18.5, best: "opus" },
      { name: "RoboDojo · DM0.5 (42)", vla: "DM0.5", official: 19.3, rerun: 19.6, flash: 21.1, sonnet: 21.6, opus: 31.1, gain: 11.4, best: "opus" },
      { name: "VLABench (49)", vla: "pi0.5", official: null, rerun: 25.5, flash: 36.3, sonnet: 52.1, opus: 68.3, gain: 42.8, best: "opus" },
      { name: "SimplerEnv (6)", vla: "pi0", official: null, rerun: 57.5, flash: 83.3, sonnet: 93.3, opus: 82.5, gain: 25.0, best: "sonnet" },
      { name: "ManiSkill3 (14)", vla: "none§", official: null, rerun: null, flash: 69.6, sonnet: 81.8, opus: 89.3, gain: null, best: "opus" },
    ],
    bottomTitle: "Stronger Base Policies & 3-VLM Pool Scaling",
    bottom: [
      { name: "RoboCasa (50) · Argon", vla: "Awomo-0.5I¶", official: 64.4, offline: 65.0, semi: 65.7, full: 75.2, gain: 10.8, best: "full" },
      { name: "RoboCasa (50) · Pool", vla: "Awomo-0.5I¶", official: 64.4, offline: 65.6, semi: 77.3, full: null, gain: 12.9, best: "semi" },
      { name: "RoboDojo (42) · Argon", vla: "Awomo-0.5I¶", official: 29.6, offline: 40.0, semi: 43.9, full: 49.2, gain: 19.6, best: "full" },
      { name: "RoboDojo (42) · Pool", vla: "Awomo-0.5I¶", official: 29.6, offline: 45.1, semi: 51.4, full: 53.2, gain: 23.6, best: "full" },
      { name: "RoboDojo (42) · Pool", vla: "WALL-OSS¶", official: 35.0, offline: 57.0, semi: 62.2, full: null, gain: 27.2, best: "semi" },
    ],
    footnotes: [
      "† Harness calls sub-goal MME-VLA; Official/Rerun use strongest memory variant.",
      "‡ RoboCasa official 16.9 covers all 50 tasks (Rerun 23.1; full-body 36.0 Opus Offline).",
      "§ ManiSkill3 runs 3D primitives only (no base policy).",
      "¶ Official leaderboard reference for matching checkpoints; Pool semi-online uses multi-turn rescue.",
    ],
  },

  quickstart: {
    cli: `git clone https://github.com/google-research/x-as-policies.git
cd x-as-policies && pip install -e .    # numpy only

xharness list
xharness run --program programs/mock/pick_cube/paper_example.py
xharness run --program programs/mock/button_unmask_swap/reference.py \\
             --split test --allow-test`,
    sdk: `import x_harness as xh

bench = xh.make_benchmark("mock")
vlm = xh.make_vlm("anthropic", model="claude-...", effort="high")
res = xh.EvolutionLoop(bench, "button_unmask_swap", vlm, rounds=8).run()
print(res["evaluation"]["rate"])`,
    agent: `# Point your AI coding agent at two files:
#   AGENTS.md             -> 11 non-negotiable invariants
#   docs/AGENT_HANDOFF.md -> exact schemas + 7 step-by-step playbooks

pytest -q && python scripts/render_tables.py --check`,
  },
};
