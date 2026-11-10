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

"""CLI for frozen evaluation and isolated, development-only harness optimization."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from avo_vla.agent.experiment_client import MEDIA_RESOLUTIONS, PROVIDERS
from avo_vla.evolution.evaluation import summarize, validate_protocol
from avo_vla.evolution.experiment_store import atomic_json, runtime_hash, source_hash
from avo_vla.harness.policy_adapter import PolicyAdapter, PolicyCapabilities
from avo_vla.tools.policy_numerics import expected_numerics
from avo_vla.evolution.packages import read_package, write_package, module_hash
from avo_vla.online import ARMS as ONLINE_ARMS, FROZEN_ARMS, ADAPTERS as ONLINE_ADAPTERS, DEFAULT_ADAPTER

FM_TOOLS = ("detect", "track", "get_scene_graph", "analyze_demo_video")

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["eval", "evolve", "transfer"], default="eval")
    p.add_argument("--runtime_mode", choices=["native", "agent", "tracker", "oracle_subgoal", "vlm_subgoal", "online"])
    p.add_argument("--online_arm", choices=list(ONLINE_ARMS), help="--runtime_mode online: the e6 Track B arm (avo_vla/online)")
    p.add_argument("--online_model", help="--runtime_mode online: the model the controller asks (Vertex)")
    p.add_argument("--online_thinking", help="--runtime_mode online: thinking_level (e.g. high); default keeps the model default")
    p.add_argument("--online_timeout", type=float, default=600, help="--runtime_mode online: seconds per model request")
    p.add_argument("--online_context", help="--runtime_mode online: directory of <Task>.json (avo_vla/online/build_context.py)")
    p.add_argument("--online_phrases", help="--runtime_mode online: JSON {task: [noun phrases]} for the scene graphs")
    p.add_argument("--oracle_subgoal", choices=["simple", "grounded"], help="Benchmark subgoal fed each chunk in --runtime_mode oracle_subgoal (requires --oracle)")
    p.add_argument("--subgoal_model", default="gemini-3-flash-preview", help="Upstream Gemini grounded-subgoal predictor model for --runtime_mode vlm_subgoal")
    p.add_argument("--subgoal_provider", choices=["gemini", "openai", "anthropic", "vertex", "auto"], default="vertex")
    p.add_argument("--subgoal_type", choices=["grounded", "simple"], default="grounded",
                   help="--runtime_mode vlm_subgoal: upstream grounded (I2) or simple (I3) prompts; needs the matching checkpoint")
    p.add_argument("--subgoal_view", choices=["video", "first_current", "agent"], default="video",
                   help="--runtime_mode vlm_subgoal: upstream frame clips, only the first and current frame (arm VA), "
                        "or a tool-calling agent asked every chunk with proprioception (arm I2-agent, grounded only)")
    p.add_argument("--subgoal_thinking", help="--runtime_mode vlm_subgoal: an integer thinking_budget or a thinking_level "
                                              "(e.g. low, high); default keeps the model default")
    p.add_argument("--skill_doc", help="--runtime_mode vlm_subgoal: JSON {task: text} appended to the system prompt (arm I8)")
    p.add_argument("--task", default="ButtonUnmaskSwap")
    p.add_argument("--dataset", choices=["train", "val", "test"], help="Required for eval/transfer; evolve defaults to val")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--start_episode", type=int, default=0)
    p.add_argument("--generations", type=int, default=3, help="Number of fixed-grid candidates for simple strategy; Agent search uses resource budgets")
    p.add_argument("--max_repairs", type=int, default=8, help="Legacy compatibility; use --generations/--max_model_calls")
    p.add_argument("--max_steps", type=int, default=1300, help="Upstream eval.py limit")
    p.add_argument("--max_subgoals", type=int, default=1200)
    p.add_argument("--policy_seeds", help="Comma-separated actual reset seeds; defaults 7,17,27")
    p.add_argument("--trial_id", type=int, help="Legacy trial 1/2/3 maps to actual seed 7/17/27; incompatible with --policy_seeds")
    p.add_argument("--policy_type", choices=["mme_vla_suite", "pi05_baseline"], default="mme_vla_suite")
    p.add_argument("--checkpoint", help="Exact checkpoint directory advertised by the server")
    p.add_argument("--adapter_config", help="JSON overrides for PolicyCapabilities (cannot override checkpoint/type)")
    p.add_argument("--language_mode", choices=["native", "replace", "symbolic"])
    p.add_argument("--module_path")
    p.add_argument("--source_knowledge")
    p.add_argument("--adapt_generations", type=int, default=0, help="Removed: use explicit --mode evolve on train/val")
    p.add_argument("--experiment_arm", choices=["native", "fixed", "simple", "agent"])
    p.add_argument("--strategy", choices=["agent", "repair", "simple"], default="agent")
    p.add_argument("--run_dir")
    p.add_argument("--demonstration_manifest", help="Explicit train/val expert H5 catalog")
    p.add_argument("--require_demonstrations", action="store_true")
    p.add_argument("--early_finish_retries", type=int, default=3, help="Bounded continuation feedback for premature Agent finish")
    p.add_argument("--defer_baseline", action="store_true", help="Start Agent tools immediately; evaluate the full reference suite only when comparing candidates")
    p.add_argument("--cold_start", action="store_true", help="Empty retrieval snapshot; still publish verified discoveries")
    p.add_argument("--cross_task_only", action="store_true", help="Retrieve only skills from other tasks")
    p.add_argument("--skill_library", default="runs/skills", help="Published skills; a snapshot is pinned per run")
    p.add_argument("--allow_input_experiments", action="store_true", help="Permit empirical semantic prompt and incoming-history selection experiments")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--rollout_cache", help="Evolve only: directory of completed rollouts reused across runs, keyed by harness runtime, candidate code, protocol, episode and seed")
    p.add_argument("--offline_h5_dir", help="Evolve only: expert train H5 directory enabling the score_offline tool")
    p.add_argument("--rollout_pool", help="Evolve only: run rollouts on distributed worker processes in this pool directory instead of a local policy server; needs --no_vision")
    p.add_argument("--no_screen", dest="screen_gate", action="store_false", help="Evolve only: compare_candidate runs the full grid at once instead of first screening the first policy seed (the screen needs --rollout_cache)")
    p.add_argument("--max_rollouts", type=int, default=256)
    p.add_argument("--max_model_calls", type=int, default=200)
    p.add_argument("--wall_seconds", type=float, default=21600)
    p.add_argument("--invalid_passes", type=int, default=1,
                   help="Eval: 1 stops at the first invalid episode (infrastructure or candidate error); N > 1 keeps going and "
                        "reruns invalid episodes, up to N passes in total, keeping superseded attempts in invalid_attempts")
    p.add_argument("--request_timeout", type=float, default=120)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--provider", choices=list(PROVIDERS), default="gemini", help="LLM/VLM provider (gemini, openai, anthropic, or vertex)")
    p.add_argument("--model", default="gemini-3.1-flash-lite-preview")
    p.add_argument("--search_media_resolution", choices=list(MEDIA_RESOLUTIONS), default="low", help="Image resolution of the search agent's requests; gemini-3-flash-preview reads the 256x256 renders alike at low (~258 tokens each) and high (~1090)")
    p.add_argument("--fallback_models", default="", help="Comma-separated explicit search backup models")
    p.add_argument("--judge_fallback_models", default="", help="Comma-separated explicit vision backup models")
    p.add_argument("--judge_provider", choices=["gemini", "openai", "anthropic", "vertex"], default="gemini")
    p.add_argument("--judge_model", default="gemini-3.1-flash-lite-preview")
    p.add_argument("--enable_vision", dest="enable_vision", action="store_true", default=True)
    p.add_argument("--no_vision", dest="enable_vision", action="store_false")
    p.add_argument("--fm_url", help="Tracker eval (arm I6-fm): perception FM server (scripts/serve_fm_tools.py) "
                   "exposed as vision_tool.detect/track, plus front depth and camera parameters in the observations; needs --no_vision")
    p.add_argument("--fm_tools", default="detect,track", help="With --fm_url: the vision_tool methods the tracker may call "
                   "(arm I6-track: track; e5 TPerc adds get_scene_graph,analyze_demo_video); any other raises inside the tracker")
    p.add_argument("--oracle", action="store_true", help="Explicit privileged-runtime diagnostic experiment")
    p.add_argument("--no_frames", action="store_true", help="Skip per-chunk .npy trace frames (~100 MB per episode)")
    p.add_argument("--video_dir", default="runs/avo_videos")
    p.add_argument("--output_dir", default="runs/avo_results")
    p.add_argument("--dry_run", action="store_true", help="Print resolved configuration, without GPU, model, or websocket calls")
    args = p.parse_args(argv)
    if args.episodes < 1 or args.start_episode < 0 or min(args.max_steps, args.max_subgoals, args.generations, args.max_rollouts, args.max_model_calls, args.wall_seconds, args.request_timeout, args.invalid_passes) <= 0:
        p.error("Episode counts, limits and budgets must be positive")
    if args.adapt_generations:
        p.error("Implicit post-test adaptation removed; use a separate development evolution run")
    if args.resume and (args.mode != "evolve" or not args.run_dir):
        p.error("--resume requires --mode evolve and --run_dir")
    if args.rollout_cache and args.mode != "evolve":
        p.error("--rollout_cache is for evolve search; frozen evaluations always run fresh")
    if args.rollout_pool and (args.mode != "evolve" or args.enable_vision or args.oracle):
        p.error("--rollout_pool is for evolve search with --no_vision and without --oracle")
    if args.fm_url and (args.mode == "evolve" or args.runtime_mode not in (None, "tracker", "online") or args.enable_vision or args.rollout_pool):
        p.error("--fm_url is for frozen tracker and online evaluations with --no_vision")
    fm_tools = [t for t in args.fm_tools.split(",") if t]
    if not fm_tools or not set(fm_tools) <= set(FM_TOOLS) or (args.fm_tools != "detect,track" and not args.fm_url):
        p.error("--fm_tools is a non-empty subset of detect,track,get_scene_graph,analyze_demo_video and needs --fm_url")
    if (args.runtime_mode == "online") != (args.online_arm is not None):
        p.error("Use --runtime_mode online together with --online_arm")
    if args.runtime_mode == "online":
        if args.mode != "eval" or args.oracle or args.enable_vision or not args.fm_url:
            p.error("Online arms are non-oracle evals with --no_vision and --fm_url")
        if not (args.online_model and args.online_context and args.online_phrases) or args.online_timeout <= 0:
            p.error("--runtime_mode online needs --online_model, --online_context, --online_phrases and a positive --online_timeout")
        if args.source_knowledge:
            p.error("Online arms take a frozen package through --module_path only")
    elif args.online_model or args.online_thinking or args.online_context or args.online_phrases or args.online_timeout != 600:
        p.error("--online_* options need --runtime_mode online")
    if args.trial_id is not None and args.policy_seeds:
        p.error("Use either --trial_id or --policy_seeds")
    if args.trial_id is not None and args.trial_id not in (1, 2, 3):
        p.error("Legacy trial_id must be 1, 2 or 3")
    args.seeds = [int(v) for v in args.policy_seeds.split(",")] if args.policy_seeds else ([7, 17, 27][args.trial_id - 1:args.trial_id] if args.trial_id else [7, 17, 27])
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        p.error("Use unique uint32 policy seeds")
    if args.dataset is None:
        if args.mode != "evolve":
            p.error("--dataset is required for eval/transfer")
        args.dataset = "val"
    if (args.runtime_mode == "oracle_subgoal") != (args.oracle_subgoal is not None):
        p.error("Use --runtime_mode oracle_subgoal together with --oracle_subgoal")
    if args.runtime_mode == "oracle_subgoal":
        if args.mode != "eval" or not args.oracle:
            p.error("Oracle subgoals are an explicit --oracle eval diagnostic")
        if any(v is not None and v.lower() != "none" for v in (args.module_path, args.source_knowledge)):
            p.error("Oracle subgoal mode runs without a tracker module")
    if args.runtime_mode == "vlm_subgoal":
        if args.mode != "eval" or args.oracle:
            p.error("The VLM subgoal baseline is a non-oracle eval")
        if any(v is not None and v.lower() != "none" for v in (args.module_path, args.source_knowledge)):
            p.error("VLM subgoal mode runs without a tracker module")
        if args.subgoal_view == "agent" and args.subgoal_type != "grounded":
            p.error("--subgoal_view agent uses the grounded prompts")
    elif args.subgoal_view != "video" or args.subgoal_thinking or args.skill_doc:
        p.error("--subgoal_view, --subgoal_thinking and --skill_doc need --runtime_mode vlm_subgoal")
    if args.mode == "evolve":
        validate_protocol(args.dataset, list(range(args.start_episode, args.start_episode + args.episodes)), args.seeds)
    return args

def thinking_config(value):
    """--subgoal_thinking: None keeps the model default; digits are a thinking_budget, else a thinking_level."""
    if not value:
        return None
    return {"thinking_budget": int(value)} if value.lstrip("-").isdigit() else {"thinking_level": value}

def resolve_module(args):
    # An explicit 'none' always disables lookup, including knowledge fallback.
    if any(v is not None and v.lower() == "none" for v in (args.module_path, args.source_knowledge)):
        return None
    if args.module_path:
        path = Path(args.module_path).resolve()
        if not path.is_file():
            raise ValueError(f"Module does not exist: {path}")
        return str(path)
    if args.source_knowledge:
        skill_dir = Path(args.skill_library) / args.source_knowledge
        if len(args.source_knowledge) == 64 and all(c in "0123456789abcdef" for c in args.source_knowledge) and (skill_dir / "skill.json").is_file():
            files, main, root = read_package(skill_dir)
            return str(root / main)
        from avo_vla.knowledge.knowledge_store import KnowledgeStore
        path = KnowledgeStore().resolve_module_path(args.source_knowledge)
        if not path:
            raise ValueError(f"Unknown knowledge: {args.source_knowledge}")
        return path
    return None

def resolve_adapter(args):
    relative = ("pi05_baseline/pi05_baseline" if args.policy_type == "pi05_baseline" else "mme_vla_suite/perceptual-framesamp-modul")
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else PROJECT_ROOT / "robomme_policy_learning/runs/ckpts" / relative / "79999"
    overrides = json.loads(Path(args.adapter_config).read_text()) if args.adapter_config else {}
    if set(overrides) & {"checkpoint", "policy_type", "numerics"}:
        raise ValueError("Use --checkpoint/--policy_type for checkpoint identity")
    if args.language_mode:
        overrides["language_mode"] = args.language_mode
    if args.allow_input_experiments:
        overrides["allow_input_experiments"] = True
    fields = {"policy_type": args.policy_type, "checkpoint": str(checkpoint),
              "numerics": expected_numerics(args.policy_type, checkpoint),
              "streaming_history_buffer": args.policy_type == "mme_vla_suite", **overrides}
    return PolicyAdapter(PolicyCapabilities(**fields))

def online_files(args, task):
    """sha256 of the files an online run reads besides the runtime sources (re-checked before every episode)."""
    paths = [Path(args.online_context) / f"{task}.json", Path(args.online_phrases),
             PROJECT_ROOT / "avo_vla/evolution/structure_check.py", PROJECT_ROOT / "avo_vla/evolution/graph_check.py"]
    return {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def check_online(args, tasks, module):
    """The e6 Track B registration: one task, the arm's frozen package, adapter and program tools."""
    arm = args.online_arm
    if len(tasks) != 1:
        raise ValueError("An online run evaluates one task")
    if (module is not None) != (arm in FROZEN_ARMS):
        raise ValueError(f"{arm} {'needs' if arm in FROZEN_ARMS else 'takes no'} --module_path")
    expected = PROJECT_ROOT / "avo_vla/config" / ONLINE_ADAPTERS.get(arm, DEFAULT_ADAPTER)
    if not args.adapter_config or Path(args.adapter_config).resolve() != expected.resolve():
        raise ValueError(f"{arm} is evaluated with --adapter_config {expected.relative_to(PROJECT_ROOT)}")
    tools = ("detect", "track") if arm in FROZEN_ARMS else FM_TOOLS
    if set(args.fm_tools.split(",")) != set(tools):
        raise ValueError(f"{arm} runs its programs with --fm_tools {','.join(tools)}")
    return {"arm": arm, "model": args.online_model, "thinking": args.online_thinking, "timeout": args.online_timeout,
            "files": online_files(args, tasks[0])}

def build_controller(args, task, adapter, vision, module):
    """The arm's controller: its own FMVision (all four tools) for what the model is shown; `vision`, the
    evaluation's vision_tool, goes to the programs it runs."""
    from avo_vla.online.controllers import make_controller
    from avo_vla.online.llm import OnlineLLM
    from avo_vla.tools.fm_tools import FMVision
    context = json.loads((Path(args.online_context) / f"{task}.json").read_text())
    phrases = json.loads(Path(args.online_phrases).read_text())
    if context.get("task") != task or not phrases.get(task):
        raise ValueError(f"The online context or phrases do not cover {task}")
    llm = OnlineLLM(args.online_model, args.online_thinking, args.online_timeout)
    own = FMVision(args.fm_url, timeout=args.request_timeout, tools=list(FM_TOOLS))
    if own.config != context.get("fm_server"):  # the context's texts quote the server's settings
        raise ValueError(f"The FM server reports {own.config}; the context of {task} was built for {context.get('fm_server')}")
    return make_controller(args.online_arm, llm, own, context, phrases[task], adapter.describe(),
                           program_vision=vision, module=module)

def main(argv=None):
    args = parse_args(argv)
    tasks = [t.strip() for t in args.task.split(",") if t.strip()]
    if not tasks:
        raise ValueError("Specify at least one task")
    module = resolve_module(args)
    mode = "tracker" if args.mode == "evolve" else args.runtime_mode or ("tracker" if module else "native")
    if args.mode == "transfer" and not module:
        raise ValueError("Frozen transfer needs an explicit source module")
    if mode == "tracker" and not module and args.mode != "evolve":
        raise ValueError("Tracker mode needs an explicit module")
    adapter = resolve_adapter(args)
    if mode == "vlm_subgoal" and adapter.capabilities.supports_text_coordinates != (args.subgoal_type == "grounded"):
        # Upstream trains one checkpoint per subgoal format; the adapter config says which one this is.
        raise ValueError(f"--subgoal_type {args.subgoal_type} does not match the adapter "
                         f"(supports_text_coordinates={adapter.capabilities.supports_text_coordinates})")
    online = check_online(args, tasks, module) if mode == "online" else None
    config = {**vars(args), "resolved_tasks": tasks, "resolved_module": module,
              "resolved_runtime_mode": mode, "policy": adapter.describe(), "runtime_hash": runtime_hash(),
              "module_hash": module_hash(module) if module else None, "online": online}
    if args.mode == "evolve" and args.strategy != "simple":
        if args.require_demonstrations and not args.demonstration_manifest:
            raise ValueError("Expert demonstrations are required; supply --demonstration_manifest")
        if args.demonstration_manifest:
            from avo_vla.tools.demonstrations import DemonstrationCatalog
            for task in tasks:
                DemonstrationCatalog(args.demonstration_manifest, task).validate_exploration_split(
                    args.dataset, list(range(args.start_episode, args.start_episode + args.episodes)))
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return config
    from avo_vla.agent.experiment_client import ExperimentClient, ExperimentVision
    from avo_vla.harness.runner import AVOHarnessRunner
    from avo_vla.tools.env_tools import RoboMMEEnvTool
    from avo_vla.evolution.vary_loop import AVOVariationLoop
    from avo_vla.evolution.experiment_store import ExperimentStore, ExperimentBudget, BudgetExceeded
    from avo_vla.evolution.code_verifier import CodeVerifier
    results = {}
    for task in tasks:
        run = Path(args.run_dir) if args.run_dir else Path("runs/evolution" if args.mode == "evolve" else args.output_dir) / uuid.uuid4().hex
        if len(tasks) > 1:
            run = run / task
        videos = Path(args.video_dir) / run.name / task
        if args.rollout_pool:
            from avo_vla.evolution.rollout_pool import RemoteEnvironment
            env = RemoteEnvironment(adapter, args.dataset, args.max_steps, videos, args.request_timeout)
        else:
            env = RoboMMEEnvTool(args.host, args.port, str(videos), dataset=args.dataset,
                                max_steps=args.max_steps, adapter=adapter, request_timeout=args.request_timeout,
                                capture_proprio=mode == "vlm_subgoal" and args.subgoal_view == "agent",
                                capture_camera=bool(args.fm_url))
        client = ExperimentClient(args.model, timeout=args.request_timeout, provider=args.provider, fallback_models=[m.strip() for m in args.fallback_models.split(",") if m.strip()], media_resolution=args.search_media_resolution) if (args.mode == "evolve" and args.strategy != "simple") or mode == "agent" else None
        if args.fm_url:
            from avo_vla.tools.fm_tools import FMVision
            vision = FMVision(args.fm_url, timeout=args.request_timeout, tools=args.fm_tools.split(","))
        else:
            vision = ExperimentVision(ExperimentClient(args.judge_model, timeout=args.request_timeout, temperature=0, provider=args.judge_provider, fallback_models=[m.strip() for m in args.judge_fallback_models.split(",") if m.strip()])) if args.enable_vision and (args.mode == "evolve" or mode not in ("native", "oracle_subgoal", "vlm_subgoal")) else None
        predictor = None
        if mode == "vlm_subgoal":
            # Its calls are the baseline's own cost, recorded per episode, not search budget.
            from avo_vla.harness.llm_clients import make_model_client
            from avo_vla.harness.vlm_subgoal import (AgentSubgoalPredictor, FirstCurrentSubgoalPredictor,
                                                     GeminiSubgoalPredictor)
            genai_client, endpoint, secret = make_model_client(args.subgoal_model, args.subgoal_provider,
                                                               args.request_timeout)
            cls = {"first_current": FirstCurrentSubgoalPredictor, "agent": AgentSubgoalPredictor}.get(
                args.subgoal_view, GeminiSubgoalPredictor)
            predictor = cls(genai_client, args.subgoal_model, endpoint, secret, timeout=args.request_timeout,
                            subgoal_type=f"{args.subgoal_type}_subgoal", thinking=thinking_config(args.subgoal_thinking),
                            skill_docs=json.loads(Path(args.skill_doc).read_text()) if args.skill_doc else None)
        try:
            env.connect_policy_server()
            if args.mode == "evolve":
                loop = AVOVariationLoop(client, vision, env, task, args.episodes, args.generations,
                    args.max_subgoals, module, args.enable_vision, run_dir=run, resume=args.resume,
                    policy_seeds=args.seeds, max_rollouts=args.max_rollouts, max_model_calls=args.max_model_calls,
                    wall_seconds=args.wall_seconds, strategy=args.strategy, oracle=args.oracle,
                    demonstration_manifest=args.demonstration_manifest, skill_library=args.skill_library,
                    require_demonstrations=args.require_demonstrations, cold_start=args.cold_start, cross_task_only=args.cross_task_only, defer_baseline=args.defer_baseline, early_finish_retries=args.early_finish_retries,
                    rollout_cache=args.rollout_cache, offline_h5_dir=args.offline_h5_dir,
                    rollout_pool=args.rollout_pool, screen_gate=args.screen_gate)
                result = loop.run_sequential_evolution(episodes=list(range(args.start_episode, args.start_episode + args.episodes)))
            else:
                store = ExperimentStore(run, config)
                budget = ExperimentBudget(store, args.max_rollouts, args.max_model_calls, args.wall_seconds)
                if client:
                    client.budget = budget
                if vision and hasattr(vision, "client"):
                    vision.client.budget = budget
                budget.bind_environment(env)
                records = []
                result = {"schema_version": 2, "mode": args.mode, "runtime_mode": mode,
                    "task": task, "dataset": args.dataset, "oracle": args.oracle,
                    "oracle_subgoal": args.oracle_subgoal,
                    "subgoal_predictor": predictor.describe() if predictor else None,
                    "policy_type": args.policy_type, "policy": adapter.describe(), "config": config,
                    "episode_results": records, "status": "running"}
                try:
                    frozen_module = controller = None
                    if mode == "tracker" or (mode == "online" and module):
                        if module_hash(module) != config["module_hash"]:
                            raise ValueError("Source package changed after configuration was resolved")
                        files, entrypoint, root = read_package(module)
                        if (root / "bundle.json").exists():
                            frozen_module = write_package(run / "frozen_package", files, entrypoint)
                        else:
                            frozen_module = run / "frozen_tracker.py"
                            frozen_module.write_text(Path(module).read_text())
                        result["frozen_module"] = str(frozen_module.resolve())
                        result["code_hash"] = module_hash(frozen_module)
                        valid, error = CodeVerifier.verify_package(frozen_module, adapter.describe())
                        if not valid:
                            raise ValueError(f"Frozen tracker failed preflight: {error}")
                    if mode == "online":
                        controller = build_controller(args, task, adapter, vision, frozen_module)
                        result["online_config"] = {**online, "llm": controller.llm.describe()}
                    runner = AVOHarnessRunner(client, vision, env, module_path=str(frozen_module) if frozen_module and mode == "tracker" else None, runtime_mode=mode,
                        max_subgoals_per_episode=args.max_subgoals, visual_verify=args.enable_vision,
                        oracle=args.oracle, artifact_dir=run / "traces", budget=budget,
                        oracle_subgoal=args.oracle_subgoal, save_frames=not args.no_frames,
                        subgoal_predictor=predictor, online_controller=controller)
                    pending = [(e, s) for e in range(args.start_episode, args.start_episode + args.episodes) for s in args.seeds]
                    for attempt in range(args.invalid_passes):
                        retry = []
                        for episode, seed in pending:
                            if runtime_hash() != config["runtime_hash"]:
                                raise ValueError("Harness source changed during frozen evaluation")
                            if frozen_module and module_hash(frozen_module) != config["module_hash"]:
                                raise ValueError("Frozen candidate changed during evaluation")
                            if online and online_files(args, task) != online["files"]:
                                raise ValueError("Online context changed during evaluation")
                            budget.charge("rollouts")
                            record = runner.run_episode(task, episode, policy_seed=seed)
                            valid = record["status"] in ("success", "failure")
                            if not valid and attempt + 1 < args.invalid_passes:
                                result.setdefault("invalid_attempts", []).append(record)
                                retry.append((episode, seed))
                            else:
                                records.append(record)
                            atomic_json(run / "summary.json", result)
                            if not valid and args.invalid_passes == 1:
                                raise ValueError("Invalid episode; see recorded error instead of treating it as a policy failure")
                        pending = retry
                    invalid = [(r["episode_id"], r["policy_seed"]) for r in records if r["status"] not in ("success", "failure")]
                    result["status"] = "completed" if not invalid else "completed_with_invalid"
                    if invalid:
                        result["invalid_episodes"] = invalid
                except BudgetExceeded as exc:
                    result["status"] = "budget_exhausted:" + str(exc)
                except KeyboardInterrupt:
                    result["status"] = "interrupted"
                except Exception as exc:
                    result.update(status="error", error=str(exc))
                finally:
                    metrics = summarize(records, args.episodes * len(args.seeds))
                    result.update(metrics=metrics, episodes=len(records), successes=metrics["successes"],
                        success_rate=100 * metrics["success_rate"] if metrics["complete"] else None,
                        usage=store.manifest["usage"])
                    store.manifest["status"] = result["status"]
                    try:
                        budget.flush()
                        atomic_json(run / "summary.json", result)
                    finally:
                        store.close()
            results[task] = result
            print(json.dumps({k: v for k, v in result.items() if k not in ("episode_results", "config")}, indent=2))
        finally:
            if env.policy_client is not None:
                env.policy_client.close()
    return results

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    outcomes = main()
    if isinstance(outcomes, dict) and any(
        isinstance(value, dict) and value.get("status", "").startswith(("error", "infrastructure_error"))
        for value in outcomes.values()
    ):
        raise SystemExit(1)
