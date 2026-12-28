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
"""What every benchmark is to the harness, and the code the benchmarks share.

    benchmark = make_benchmark("mock")                    # or "libero", "robocasa", ..., a name you registered
    episode = benchmark.make_episode(task, seed, split="train")
    obs = episode.observe()
    outcome = episode.execute({"control": "move", "xyz": [0.1, 0.0, 0.05]})

Benchmark    spec (BenchmarkSpec), tasks(), make_episode(task, seed, *, split), make_vision(task), describe(task).
             The base policy is bound when the benchmark is built, never per action.
Episode      instruction, budget, steps, over, success, observe(), execute(action), diagnostics(), close().
             execute checks the action against the benchmark's contract (ProgramError), runs it, and returns the
             outcome dict. A simulator or server fault is an InfrastructureError. diagnostics() is detailed
             feedback for evolution and raises SplitViolation on a test episode.

Shared code: ActionContract (the action check, parametrized by robot, bounds and caps), object_scene_graph (the 3D
scene graph with a workspace filter), and the registry (register_benchmark, make_benchmark, list_specs,
check_requirements). Listing benchmarks never imports a simulator.
"""
import importlib
import importlib.util
import math
from dataclasses import dataclass

import numpy as np

from x_harness.core.errors import ProgramError, SplitViolation
from x_harness.core.split_guard import SplitGuard
from x_harness.tools import scene_graph as SG

STATUS_VERIFIED = "Verified (CPU)"
STATUS_ADAPTER = "Adapter ready (needs external sim)"
STATUS_REPLAY = "Replay + live client"
STATUS_SPEC = "Specification / external checkout"
STATUSES = (STATUS_VERIFIED, STATUS_ADAPTER, STATUS_REPLAY, STATUS_SPEC)


@dataclass(frozen=True)
class BenchmarkSpec:
    """One benchmark as data: what the README table and `xharness list` print, and what the split guard enforces."""

    name: str                   # registry key
    display_name: str
    robot: str
    engine: str
    cameras: tuple              # camera names of obs["cameras"]
    depth: str                  # where depth comes from ("simulator depth", "none (RGB only)", ...)
    controls: tuple             # the controls its robots accept (union over robots)
    train_seeds: tuple
    test_seeds: tuple
    shipped_tasks: int          # tasks in this package's task table
    paper_tasks: int            # tasks the paper evaluates on this benchmark (0: not in the paper's task count)
    status: str                 # one of STATUSES
    requires: tuple = ()        # importable packages the adapter needs
    setup: str = ""             # how to get them
    policies: tuple = ()        # keys of x_harness.policies.POLICY_CATALOG the paper runs here
    example_tasks: tuple = ()   # a few task names to try first; every one is in the task table
    notes: str = ""

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")


class Episode:
    """One episode. Subclasses set instruction and budget and implement the methods."""

    instruction = ""
    budget = 0
    steps = 0
    success = False
    split = "train"

    @property
    def over(self):
        raise NotImplementedError

    def observe(self):
        """The observation dict policy code gets (x_harness/program/contract.py lists the common keys)."""
        raise NotImplementedError

    def execute(self, action):
        """Check and run one action; the outcome dict (at least "control" and "status")."""
        raise NotImplementedError

    def diagnostics(self):
        """Detailed feedback for evolution. Test episodes give none."""
        if self.split == "test":
            raise SplitViolation("diagnostics are not available on a test episode")
        return {}

    def close(self):
        pass


class Benchmark:
    """A set of tasks with train and test seeds. Subclasses set spec and implement tasks() and _episode()."""

    spec = None

    def __init__(self, *, allow_test=False, test_log=None):
        self.guard = SplitGuard(self.spec.train_seeds, self.spec.test_seeds, allow_test=allow_test,
                                log_path=test_log, name=self.spec.name)

    def tasks(self):
        raise NotImplementedError

    def make_episode(self, task, seed, *, split="train", **kw):
        """Start an episode; SplitViolation when the seed does not belong to the split or a test seed is not
        allowed (x_harness/core/split_guard.py)."""
        if task not in self.tasks():
            raise KeyError(f"{self.spec.name} has no task {task!r}; tasks: {list(self.tasks())}")
        self.guard.check(seed, split, task=task)
        episode = self._episode(task, int(seed), **kw)
        episode.split = split
        return episode

    def _episode(self, task, seed, **kw):
        raise NotImplementedError

    def make_vision(self, task=None):
        """The `vision` object for one episode of a task."""
        from x_harness.tools.vision import Vision
        return Vision()

    def describe(self, task=None):
        """What a model is told about the robot, the scene and the controls before it writes policy code."""
        return f"{self.spec.display_name}: {self.spec.robot}. Controls: {', '.join(self.spec.controls)}."

    def task_instruction(self, task):
        """The benchmark's task-level instruction text when no live episode is open, or None."""
        return None

    def seeds(self, split):
        if split == "train":
            return list(self.spec.train_seeds)
        if split == "test":
            return list(self.spec.test_seeds)
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    def max_policy_steps(self, task=None):
        """The most env steps one policy action may ask for, or None when there is no policy control."""
        return None

    def close(self):
        pass


# ---------------------------------------------------------------- the shared action check
ANGLE_BOUNDS = {"yaw_deg": (-360.0, 360.0), "pitch_deg": (-180.0, 180.0), "roll_deg": (-180.0, 180.0)}
MAX_HOLD_STEPS = 100
NOTE_MAX_CHARS = 300
ARMS = ("left", "right")
_ANGLES = {"yaw_deg", "pitch_deg", "roll_deg"}
_FIELDS = {"move": {"xyz", "gripper"} | _ANGLES, "pick": {"xyz"} | _ANGLES, "place": {"xyz"} | _ANGLES,
           "push": {"xyz", "xyz_end", "gripper"} | _ANGLES, "gripper": {"value"}, "hold": {"steps"},
           "policy": {"instruction", "steps"}, "done": set(), "move_both": {"left", "right"}}
_REQUIRED = {"move": {"xyz"}, "pick": {"xyz"}, "place": {"xyz"}, "push": {"xyz", "xyz_end"}, "gripper": {"value"},
             "hold": {"steps"}, "policy": {"instruction", "steps"}, "done": set(), "move_both": {"left", "right"}}
_ARM_CONTROLS = ("move", "pick", "place", "push", "gripper")
_BOTH_FIELDS = {"xyz", "gripper"} | _ANGLES


def is_real(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) \
        and math.isfinite(float(value))


class ActionContract:
    """The action check of one benchmark.

    controls: {robot: the controls it accepts}. bounds: ((x0, x1), (y0, y1), (z0, z1)) in the action frame, or
    {robot: bounds} when robots differ. two_arm: every arm control needs "arm": "left" | "right", and "move_both"
    takes one target per arm. instruction_optional: a policy action may pass instruction None (the episode's own).
    validate(action, robot) returns the action as a clean dict (numbers as floats, "note" always present) or raises
    ProgramError with a message written for the author of the program.
    """

    def __init__(self, controls, bounds, *, max_policy_steps=300, policy_instruction_max=200, max_hold_steps=MAX_HOLD_STEPS,
                 two_arm=False, instruction_optional=False):
        self.controls, self.bounds = dict(controls), bounds
        self.max_policy_steps, self.policy_instruction_max = int(max_policy_steps), int(policy_instruction_max)
        self.max_hold_steps, self.two_arm, self.instruction_optional = int(max_hold_steps), bool(two_arm), bool(
            instruction_optional)
        extra = {"arm"} if two_arm else set()
        self.fields = {c: (f | extra if c in _ARM_CONTROLS else f) for c, f in _FIELDS.items()}
        self.required = {c: (r | extra if c in _ARM_CONTROLS else r) for c, r in _REQUIRED.items()}

    def bounds_of(self, robot):
        return self.bounds[robot] if isinstance(self.bounds, dict) else self.bounds

    def _xyz(self, name, value, bounds):
        if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 3 or not all(is_real(v) for v in value):
            raise ProgramError(f"{name} must be 3 finite numbers [x, y, z], got {value!r}")
        out = [float(v) for v in value]
        for axis, v, (lo, hi) in zip("xyz", out, bounds):
            if not lo <= v <= hi:
                raise ProgramError(f"{name} {axis}={v:.3f} is outside [{lo}, {hi}]")
        return out

    @staticmethod
    def _steps(control, steps, cap):
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or not 1 <= steps <= cap:
            raise ProgramError(f"{control} needs an int steps in [1, {cap}], got {steps!r}")
        return int(steps)

    def _pose_fields(self, src, out, where, bounds):
        """xyz / xyz_end, the angles and gripper / value of src, checked, into out."""
        for key in ("xyz", "xyz_end"):
            if key in src:
                out[key] = self._xyz(where + key, src[key], bounds)
        for key, (lo, hi) in ANGLE_BOUNDS.items():
            if src.get(key) is not None:
                if not is_real(src[key]) or not lo <= float(src[key]) <= hi:
                    raise ProgramError(f"{where}{key} must be a number in [{lo}, {hi}], got {src[key]!r}")
                out[key] = float(src[key])
        for key in ("gripper", "value"):
            if key in src and (key == "value" or src[key] is not None):
                if not is_real(src[key]) or not -1.0 <= float(src[key]) <= 1.0:
                    raise ProgramError(f"{where}{key} must be a number in [-1, 1], got {src[key]!r}")
                out[key] = float(src[key])

    def validate(self, action, robot):
        if not isinstance(action, dict):
            raise ProgramError(f"get_action returned {type(action).__name__}, expected a dict")
        control = action.get("control")
        if control not in self.controls[robot]:
            raise ProgramError(f"control must be one of {list(self.controls[robot])}, got {control!r}")
        fields, required = self.fields[control], self.required[control]
        keys = set(action) - {"control", "note"}
        if keys - fields:
            raise ProgramError(f"{control} does not take {sorted(keys - fields)}; allowed {sorted(fields)}")
        if required - keys:
            raise ProgramError(f"{control} needs {sorted(required - keys)}")
        raw_note = action.get("note")
        note = "" if raw_note is None else raw_note
        if not isinstance(note, str) or len(note) > NOTE_MAX_CHARS:
            raise ProgramError(f"note must be a string of at most {NOTE_MAX_CHARS} characters")
        out, bounds = {"control": control, "note": note}, self.bounds_of(robot)
        if "arm" in fields:
            if action["arm"] not in ARMS:
                raise ProgramError(f"{control} needs arm 'left' or 'right', got {action['arm']!r}")
            out["arm"] = action["arm"]
        self._pose_fields(action, out, "", bounds)
        if control == "move_both":
            for arm in ARMS:
                sub = action[arm]
                if not isinstance(sub, dict):
                    raise ProgramError(f"move_both {arm} must be a dict, got {type(sub).__name__}")
                if set(sub) - _BOTH_FIELDS:
                    raise ProgramError(f"move_both {arm} does not take {sorted(set(sub) - _BOTH_FIELDS)}; "
                                       f"allowed {sorted(_BOTH_FIELDS)}")
                if "xyz" not in sub:
                    raise ProgramError(f"move_both {arm} needs xyz")
                out[arm] = {}
                self._pose_fields(sub, out[arm], f"move_both {arm} ", bounds)
        if control == "hold":
            out["steps"] = self._steps(control, action["steps"], self.max_hold_steps)
        if control == "policy":
            text, cap = action["instruction"], self.policy_instruction_max
            wrong = not isinstance(text, str) or not 1 <= len(text.strip()) or len(text) > cap
            if self.instruction_optional:
                if text is not None and wrong:
                    raise ProgramError(f"policy needs an instruction that is None or a string of 1 to {cap} "
                                       f"characters, got {text!r}")
            elif wrong:
                raise ProgramError(f"policy needs an instruction string of 1 to {cap} characters, got {text!r}")
            out["instruction"] = text
            out["steps"] = self._steps(control, action["steps"], self.max_policy_steps)
        return out


# ---------------------------------------------------------------- the shared 3D scene graph
MAX_POINTS = 256
MIN_VALID_FRAC = 0.5


def backproject_centres(rows, cols, depth, K, T_w2c, half_pixel=True):
    """Action-frame points (N, 3) of pixels with depth > 0 (int16 mm), OpenCV K and [R|t]. half_pixel: pixel (r, c)
    is centred at (r + 0.5, c + 0.5), as the simulators' cameras render; False: at (r, c)."""
    o = 0.5 if half_pixel else 0.0
    depth = np.asarray(depth).reshape(np.asarray(depth).shape[:2]).astype(np.float64)
    z = depth[rows, cols] / 1000.0
    keep = z > 0
    rows, cols, z = rows[keep], cols[keep], z[keep]
    K, E = np.asarray(K, dtype=np.float64), np.asarray(T_w2c, dtype=np.float64).reshape(-1, 4)[:3]
    cam = np.stack([(cols + o - K[0, 2]) * z / K[0, 0], (rows + o - K[1, 2]) * z / K[1, 1], z], axis=1)
    return (cam - E[:, 3]) @ E[:, :3]


def _object(det, image, depth, K, T_w2c, n_points, in_workspace, max_major_m, half_pixel):
    mask = np.asarray(det["mask"], dtype=bool)
    core = SG.erode(mask)
    rows, cols = np.nonzero(core)
    if not len(rows):
        return None
    valid = np.asarray(depth).reshape(np.asarray(depth).shape[:2])[rows, cols] > 0
    if valid.mean() < MIN_VALID_FRAC:
        return None
    rows, cols = rows[valid], cols[valid]
    points = backproject_centres(rows, cols, depth, K, T_w2c, half_pixel)
    if not len(points):
        return None
    xyz = np.median(points, axis=0)
    if not in_workspace(xyz):
        return None
    lo, hi = np.percentile(points, 5, axis=0), np.percentile(points, 95, axis=0)
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    yaw, major, minor = 0.0, float(hi[0] - lo[0]), float(hi[1] - lo[1])
    if len(xy) >= 3:
        vals, vecs = np.linalg.eigh(np.cov(xy.T))
        # Tied eigenvalues give no preferred axis. Keep zero yaw when only roundoff separates them.
        if not math.isclose(vals[0], vals[1], rel_tol=1e-12):
            v = vecs[:, int(np.argmax(vals))]
            yaw = math.atan2(v[1], v[0])
            yaw = yaw - math.pi if yaw > math.pi / 2 else (yaw + math.pi if yaw <= -math.pi / 2 else yaw)
        u = np.array([math.cos(yaw), math.sin(yaw)])
        a, b = xy @ u, xy @ np.array([-u[1], u[0]])
        major = float(np.percentile(a, 95) - np.percentile(a, 5))
        minor = float(np.percentile(b, 95) - np.percentile(b, 5))
    if major > max_major_m:
        return None
    rgb = np.median(np.asarray(image)[rows, cols].reshape(-1, 3), axis=0)
    obj = {"label": det["label"], "score": round(float(det["score"]), 4), "box": det["box"],
           "xyz": [round(float(v), 4) for v in xyz], "extent": [round(float(v), 4) for v in hi - lo],
           "z_top": round(float(hi[2]), 4), "yaw_deg": round(math.degrees(yaw), 2),
           "major_m": round(major, 4), "minor_m": round(minor, 4), "color": SG.color_name(rgb),
           "pixels": int(len(points)), "_mask": mask}
    if n_points:
        idx = np.linspace(0, len(points) - 1, min(len(points), n_points)).round().astype(int)
        obj["points"] = np.round(points[idx], 4).tolist()
    return obj


def object_scene_graph(detections, image, depth, K, T_w2c, *, in_workspace, max_major_m, n_points=0,
                       keep_masks=False, half_pixel=True):
    """{"objects": [...], "relations": [...]} from masked detections (best first), in the action frame.

    Per detection: the eroded mask's pixels with known depth are back-projected; xyz is their per-axis median,
    extent the 5-95 percentile box, yaw / major_m / minor_m the principal axis in x-y, color a name. A detection
    is dropped when under half of its eroded mask has depth (the robot's own pixels have none), when
    in_workspace(xyz) is False, when it is longer than max_major_m in x-y (the table, a wall), or when its mask
    overlaps a better detection's by IoU > 0.8. n_points > 0 adds a sample of the object's points."""
    n_points = int(min(max(int(n_points), 0), MAX_POINTS))
    objects = []
    for det in detections:
        obj = _object(det, image, depth, K, T_w2c, n_points, in_workspace, max_major_m, half_pixel)
        if obj is None or any(SG._iou(obj["_mask"], kept["_mask"]) > SG.DUPLICATE_IOU for kept in objects):
            continue
        objects.append(obj)
    for i, obj in enumerate(objects):
        obj["id"] = i
        if not keep_masks:
            del obj["_mask"]
    return {"objects": objects, "relations": SG.relations(objects)}


def within_bounds(bounds, min_z):
    """in_workspace test: inside the action bounds and not below min_z."""
    return lambda xyz: bool(xyz[2] >= min_z and all(lo <= float(v) <= hi for v, (lo, hi) in zip(xyz, bounds)))


# ---------------------------------------------------------------- registry
_REGISTRY = {}


def register_benchmark(name, factory, spec=None):
    """Register a benchmark under a name. factory: a Benchmark subclass (or any callable returning a Benchmark),
    or "module:attribute" to import only when the benchmark is made. spec: its BenchmarkSpec, or "module:attribute";
    left out, the factory's .spec is used (which imports the factory)."""
    if not isinstance(name, str) or not name:
        raise ValueError("a benchmark needs a name")
    _REGISTRY[name] = (factory, spec)
    return factory


def _resolve(target):
    if isinstance(target, str):
        module, _, attr = target.partition(":")
        return getattr(importlib.import_module(module), attr)
    return target


def benchmark_names():
    return list(_REGISTRY)


def get_spec(name):
    if name not in _REGISTRY:
        raise KeyError(f"no benchmark {name!r}; registered: {benchmark_names()}")
    factory, spec = _REGISTRY[name]
    return _resolve(spec) if spec is not None else _resolve(factory).spec


def list_specs():
    return [get_spec(name) for name in _REGISTRY]


def make_benchmark(name, **kw):
    """Build a registered benchmark (or pass a Benchmark through). kw goes to its constructor: policy=...,
    allow_test=..., test_log=..., and the benchmark's own options."""
    if isinstance(name, Benchmark):
        return name
    if name not in _REGISTRY:
        raise KeyError(f"no benchmark {name!r}; registered: {benchmark_names()}")
    return _resolve(_REGISTRY[name][0])(**kw)


def check_requirements(name):
    """Can this benchmark run here? {"name", "status", "ok", "missing": [packages], "setup"}; imports nothing."""
    spec = get_spec(name)
    missing = []
    for package in spec.requires:
        try:
            found = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(package)
    runnable = spec.status != STATUS_SPEC
    return {"name": name, "status": spec.status, "ok": runnable and not missing, "missing": missing,
            "setup": spec.setup}
