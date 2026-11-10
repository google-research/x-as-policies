# Extending X-Harness: A Researcher's Cookbook

> 👤 **Human Overview**: See [`HUMAN_GUIDE.md`](HUMAN_GUIDE.md) for a quick decision matrix of which axis to extend.
> 🤖 **AI Coding Agents**: See [`AGENT_REFERENCE.md`](AGENT_REFERENCE.md) Section 6 for exhaustive signatures, invariants, and test checklists.

X-Harness is structured around **6 orthogonal plug-and-play axes** matching $\mathcal{H} = (X, T, \mathcal{E}, \mathcal{G}) + \pi + \mathcal{B}$. You can replace **any single axis** in ~20–50 lines of Python while holding the other 5 axes fixed for controlled academic comparisons.

---

## Axis 1: Plugging In a New Base Policy ($\pi$)

Subclass `xh.BasePolicy` and decorate with `@xh.register_policy`. Your `predict` method receives an `Observation` (with calibrated RGB-D cameras + proprioception) and language `instruction`, and returns either a single step `(action_dim,)` or an action chunk `(chunk_size, action_dim)`:

```python
import numpy as np
import torch
import x_harness as xh

@xh.register_policy("my_openvla")
class OpenVLAPolicy(xh.BasePolicy):
    name = "my_openvla"
    action_dim = 7
    chunk_size = 8

    def __init__(self, ckpt: str = "openvla/openvla-7b", device: str = "cuda:0"):
        self.device = device
        # Load your HuggingFace / PyTorch / JAX / Diffusion Policy checkpoint here
        self.model = ...

    def reset(self, seed: int = 0) -> None:
        # Clear recurrent hidden states or action-chunk queues at episode start
        pass

    def predict(self, observation: xh.Observation, instruction: str) -> np.ndarray:
        rgb = observation.cameras["front"].rgb
        with torch.no_grad():
            actions = self.model.predict_action(rgb, instruction)
        return np.asarray(actions, dtype=np.float64)
```

### Serving Your Policy to External Simulator Workers

All HTTP-based X-Harness benchmarks (`robocasa`, `robotwin`, `simpler`, `vlabench`, and `HTTPPolicyClient`) speak a minimal JSON protocol (`POST /act {"images", "state", "task"} -> {"actions"}`). Serve any `BasePolicy` with zero networking boilerplate:

```python
import x_harness as xh

# Starts a multi-threaded HTTP server at http://127.0.0.1:8000
xh.serve_policy_http("my_openvla", host="127.0.0.1", port=8000)
```

---

## Axis 2: Adding New Embodied Tools ($T$)

Decorate any function with `@xh.register_tool`. X-Harness automatically:
1. Extracts its type signature and docstring into `ToolBox.describe_for_prompt()` for LLM code synthesis;
2. Binds it as a method on `ToolBox()` instances passed into `obs["toolbox"]`;
3. Adds the tool name to the RPC allowlist in `avo_vla.evolution.candidate_worker` so isolated subprocesses can invoke it over RPC without editing framework files.

```python
import numpy as np
import x_harness as xh

@xh.register_tool(category="grasp_geometry")
def antipodal_grasp_pose(camera_frame: xh.CameraFrame, mask: np.ndarray) -> dict:
    """Compute 3D grasp centre [x, y, z] and jaw yaw_deg from a binary object mask."""
    depth_m = camera_frame.depth_mm.astype(float) / 1000.0
    vs, us = np.nonzero(mask & (depth_m > 0.05))
    if us.size < 10:
        return {"ok": False, "reason": "insufficient_depth_points"}
    u_c, v_c = float(np.median(us)), float(np.median(vs))
    xyz = xh.ToolBox().backproject_pixel_to_3d(camera_frame, (u_c, v_c), float(np.median(depth_m[vs, us])))
    return {"ok": True, "xyz": xyz, "yaw_deg": 0.0}
```

---

## Axis 3: Inventing a New Policy Structure ($X$)

Want to compare a new representation (e.g., **Linear Temporal Logic**, **Hierarchical Skill Graphs**, **Neuro-Symbolic Differentiable Programs**, or **Keypoint Flow Plans**) against `coro`, `tr`, `bt`, `pddl`, and `rekep`?

Subclass `xh.BaseRepresentation` and override up to three methods:
- `synthesis_prompt(task_goal, toolbox_docs)`: Tells the LLM coder how to express a program in your representation;
- `verify_static(source)`: Enforces representation-specific AST rules on top of X-Harness's safety sandbox;
- `compile(source, toolbox)`: Instantiates a closed-loop `BaseAgent`.

```python
import ast
import x_harness as xh

@xh.register_representation("ltl_automaton")
class LTLAutomatonRepresentation(xh.BaseRepresentation):
    name = "ltl_automaton"
    paradigm = "Linear Temporal Logic Guarded Automaton"

    def verify_static(self, source: str) -> list[str]:
        problems = super().verify_static(source)
        if not problems and "LTL_SPEC" not in ast.unparse(ast.parse(source)):
            problems.append("Program must declare an explicit `LTL_SPEC` formula.")
        return problems
```

See [`examples/03_research_new_x_and_evolve.py`](../examples/03_research_new_x_and_evolve.py) for a complete runnable script.

---

## Axis 4: Designing a New Self-Improvement Algorithm ($\mathcal{E}$)

To study **MCTS over code**, **island-based evolutionary search**, **best-of-N reflection**, or **RL/GRPO synthesizer fine-tuning**, subclass `xh.BaseOptimizer` while reusing `self.verifier` (`SandboxVerifier`), `self.scorer` (`PartialProgressScorer`), and `self.distiller` (`SkillDistiller`):

```python
import x_harness as xh

@xh.register_optimizer("best_of_n")
class BestOfNOptimizer(xh.BaseOptimizer):
    name = "best_of_n"

    def optimize(self, *, task_goal, representation, toolbox, evaluate_fn, proposer_fn,
                 initial_bundle=None, rounds=1, candidates_per_round=8):
        prompt = representation.synthesis_prompt(task_goal, toolbox.describe_for_prompt())
        best_bundle, best_summary = initial_bundle, None
        for idx in range(candidates_per_round):
            code = proposer_fn(prompt, idx, {"round": 1, "candidate_index": idx})
            if self.verifier.verify(code, representation):
                continue
            cand = xh.CandidateBundle(f"bon_{idx}", representation.name, code)
            summary = evaluate_fn(cand)
            if best_summary is None or (summary.successes, summary.progress_tuple) > (
                best_summary.successes, best_summary.progress_tuple
            ):
                best_bundle, best_summary = cand, summary
                self.distiller.distill(cand)
        return best_bundle, best_summary, {"skills": list(self.distiller.skills)}
```

---

## Axis 5: Customizing the Runtime Router ($\mathcal{G}$)

To explore **epistemic uncertainty gates**, **VLM failure-prediction triggers**, or **cost-aware System-1/System-2 routing**, subclass `xh.BaseRouter`:

```python
import x_harness as xh

@xh.register_router("cost_aware")
class CostAwareRouter(xh.BaseRouter):
    def __init__(self, min_gain: float = 0.10, tau: float = 0.85):
        self.min_gain = min_gain
        self.tau = tau

    def select_mode(self, cell_id: str, *, sr_dev_policy: float | None, sr_dev_compiled: float) -> xh.RoutingDecision:
        if sr_dev_policy is not None and (sr_dev_compiled - sr_dev_policy) < self.min_gain:
            mode = "VLA-P0"
        elif sr_dev_compiled >= self.tau:
            mode = "C(8)"
        else:
            mode = "C-Online"
        return xh.RoutingDecision(cell_id, mode, sr_dev_policy, sr_dev_compiled, self.tau, "Cost-aware routing")
```

---

## Axis 6: Adding a New Simulator or Real Robot Embodiment ($\mathcal{B}$)

Subclass `xh.BaseBenchmark` with 3 methods (`list_tasks`, `reset`, `step_primitive`) to evaluate X-Harness on a new simulator (e.g., IsaacLab, RLBench, MetaWorld) or a physical robot arm (e.g., Franka Panda via Polymetis / ROS 2):

```python
import numpy as np
import x_harness as xh

@xh.register_benchmark("my_real_franka")
class RealFrankaBenchmark(xh.BaseBenchmark):
    spec = xh.BenchmarkSpec(
        name="my_real_franka",
        display_name="Physical Franka Research 3 Tabletop",
        embodiment="Franka Research 3 + RealSense D435i",
        simulator_engine="Hardware ROS2 / Polymetis",
        cameras=("front_d435", "wrist_d405"),
        required_packages=("numpy",),
        install_hint="Connect RealSense + Franka controller node",
        env_vars=(),
        example_tasks=("real_bin_sorting",),
        adapter_module="__main__",
    )

    def list_tasks(self) -> list[str]:
        return ["real_bin_sorting"]

    def reset(self, task: str, seed: int = 0) -> tuple[str, xh.Observation]:
        obs = xh.Observation(step=0, instruction="Sort components into tray", tcp_xyz=np.array([0.4, 0.0, 0.25]))
        return obs.instruction, obs

    def step_primitive(self, action, policy=None):
        act = xh.PrimitiveAction.from_any(action)
        # Dispatch act.control ("move_ee", "gripper", "call_vla", "done") to hardware controller
        outcome = xh.StepOutcome(status="reached", success=(act.control == "done"), tcp_xyz=[0.4, 0.0, 0.25])
        obs = xh.Observation(step=1, instruction="Sort components into tray", tcp_xyz=np.array([0.4, 0.0, 0.25]))
        return obs, outcome, (act.control == "done")
```
