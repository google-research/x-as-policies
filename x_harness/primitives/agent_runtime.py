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

"""X-Harness v7 in-episode agent runtime (Brief 115 module A, the ctx side): the capability object interactive skills
receive, its RoboDojo and RoboCasa adapters, and the adapter that runs an interactive skill under the v6 REPL agents'
unchanged run(plan) on both benchmarks.

The protocol. An interactive skill is a generator function `def fn(ctx, ...)`. It acts with
`outcome = yield from ctx.act(action)` (or ctx.run / ctx.call_vla / ctx.hold / ctx.move_ee / ctx.move_camera, all
generators) and returns its result with `return`. Everything else on ctx is a plain read of the latest observation.
agent_skill(fn, *args, **kwargs) wraps the call as a plan whose next_action(outcome, obs, vision) the v6 agents' run()
drives: on RoboDojo run() yields each action to the X3 runtime, on RoboCasa run() executes it at once through
Runner.execute; either way the outcome and the new observation come back into the generator. A skill's exception ends
the plan with status "error" and the traceback in plan.result (the REPL reports it to the model); it never escapes into
the agent.

ctx (both benchmarks): obs(), vision, geo (v7_active_geometry), instruction, remaining_steps(), arms, act, run,
call_vla(steps), hold(steps), cameras(), camera(name) -> {"K", "T_w2c" 4x4, "convention": "opencv"}, image(name),
depth(name) (meters, NaN unknown, or None), ee_pos(arm), ee_state(arm), move_ee(xyz, arm=None, **angles),
wrist_camera(arm), camera_for_state(name, state) (the camera of a hypothetical end-effector state), move_camera(eye,
target, camera=None, arm=None), point_3d(camera, uv) (depth-first 3D: the benchmark's own native + calibrated depth,
v6's sn + mdepth; geo.eye_in_hand_stereo is only a fallback for when that depth is invalid), run_verified_stage(stage_fn,
verify_fn, max_tries=3, on_retry=None), subtask(instruction, steps) (a call_vla stage body whose sub-instruction is
logged), stage(label), stage_log, event_keyframes (the episode's change-triggered scene keyframes, at most EVENT_KEEP,
robot motion masked out), event_strip(since=None), events (their EventMemory), log (the skill's action log).
observe(outcome, obs, vision, prev_obs) feeds every executed action into the episode's EventMemory (the REPL hooks call
it after each action, whoever chose it, so a skill's ctx.event_keyframes also holds what happened before it ran).

Optional working memory (Brief 115c; nothing calls these unless a skill does: unused, they cost 0 actions and 0 vision
calls): belief (the episode's BeliefMap: remember / get / attach / detach / locate / set_pred / has_pred / preds /
summary, kept for the whole episode across skills, SkillProgram stages and REPL cells, reset with the event memory),
locate_3d(phrase, cam=None, k=0) (one live 3D localization: the benchmark's vision.locate_3d when it has one, else
vision.detect + point_3d), track_points(frames, points_rc, stride=1) (vision.track_points when it returns real tracks,
else a local tracker: cv2 pyramidal Lucas-Kanade, or numpy normalized patch correlation without cv2).

Three tiers. The same skills run in every tier: in the REPL through agent_skill + run(); in a Program (the offline tier
with zero cloud calls, and the online tier) through SkillProgram, whose main(ctx) generator drives get_action /
update_step. Stage diagnostics travel in the actions' "note" field ("[v7 stage <label> try i/n]" and the last
verification's verdict), so the traces of every tier carry them to the optimizer with no new channel.

This file is embedded verbatim in v7's shared_skills.py (v7_interactive_bank.shared_module_text) and runs inside the
episode process, where the loader sets the module global `geo`. Imports: math, sys, traceback and numpy (cv2 only
lazily, when present, for strip labels and the local tracker).
"""
import math
import sys
import traceback

import numpy as np

geo = None                      # set by the shared_skills loader (and by v7_selftest)
MAX_SKILL_ACTIONS = 400
RESULT_MAX = 3000
CAMERA_TOL_M = 0.02
NOTE_MAX = 300
EVENT_KEEP = 16                 # change-triggered keyframes kept per episode
EVENT_DIFF = 25                 # gray-level change of a pixel that counts as changed (of 255)
EVENT_FRAC = 0.01               # fraction of changed (unmasked) pixels that makes a scene-change event
EVENT_HW = (48, 64)             # the size frames are compared at
TCP_MASK_M = 0.15               # RoboCasa: radius of the robot region around the TCP (no segmentation there)
BELIEF_KEYS = 64                # BeliefMap: objects kept per episode
BELIEF_HISTORY = 16             # BeliefMap: observations kept per object
BELIEF_PREDS = 128              # BeliefMap: true predicates kept per episode
TRACK_MAX_FRAMES = 64           # track_points: frames and points per call (= the FM server's /track limits in v5)
TRACK_MAX_POINTS = 64
TRACK_PATCH = 7                 # local tracker: template half-size (pixels, at every pyramid level)
TRACK_SEARCH = 6                # local tracker: search half-size per pyramid level
TRACK_LEVELS = 3                # local tracker: pyramid levels (reach ~ TRACK_SEARCH * (2^LEVELS - 1) px per frame)
TRACK_MIN_NCC = 0.6             # local tracker (numpy): a match below this correlation is "not visible"
TRACK_FB_PX = 1.5               # local tracker (cv2): forward-backward error above this is "not visible"


class SkillError(Exception):
    """A capability that is not available here (reported to the model as the skill's error)."""


def _f3(v):
    return [float(v[0]), float(v[1]), float(v[2])]


def _T44(T):
    T = np.asarray(T, dtype=float)
    if T.shape == (3, 4):
        T = np.vstack([T, [0.0, 0.0, 0.0, 1.0]])
    return T


class Ctx:
    """Embodiment-independent part of the capability object (see the module docstring)."""
    kind = "base"
    arms = ()
    state_keys = ()

    def __init__(self, obs, vision, feed=True):
        self._obs, self.vision, self.geo = obs, vision, geo
        self.log, self.n_actions, self.last_outcome = [], 0, None
        self.stage_log, self._stage, self._verdict = [], None, None
        ep = _episode(obs)
        self.events, self._belief = ep["events"], ep["belief"]
        if feed:
            cam = self.scene_camera()
            self.events.feed_obs(obs, cam, self.motion_mask(cam, None, None))

    # -- reads --
    def obs(self):
        return self._obs

    @property
    def instruction(self):
        return str(self._obs.get("instruction", ""))

    def remaining_steps(self):
        v = self._obs.get("remaining_steps")
        return int(v) if isinstance(v, (int, float)) else None

    def _update(self, outcome, obs, vision):
        self.last_outcome = outcome
        prev = self._obs
        if obs is not None:
            self._obs = obs
        if vision is not None:
            self.vision = vision
        if self.log:
            self.log[-1]["outcome"] = _slim(outcome)
        if isinstance(self._obs, dict):
            self._belief.note_step(self._obs.get("env_step"))
        if self.events is not None:
            cam = self.scene_camera()
            mask = self.motion_mask(cam, outcome, prev)
            self.events.feed_outcome(outcome, cam, mask)
            self.events.feed_obs(self._obs, cam, mask)

    # -- event memory --
    @property
    def event_keyframes(self):
        """The episode's change-triggered keyframes of the scene camera (at most EVENT_KEEP, oldest first; changes
        inside the robot's own swept region do not count): [{"env_step", "image", "change"}], the episode's first frame
        included (marked "first")."""
        return list(self.events.frames) if self.events is not None else []

    def event_strip(self, since=None):
        """A tiled uint8 image of the keyframes after env step `since` (default: all kept), each labeled with its env
        step, or None."""
        if self.events is None:
            return None
        return self.events.strip(None if since is None else self.events.since(since))

    # -- optional working memory (Brief 115c) --
    @property
    def belief(self):
        """The episode's BeliefMap (see BeliefMap), bound to this ctx for belief.locate's live localization."""
        self._belief.ctx = self
        return self._belief

    def locate_3d(self, phrase, cam=None, k=0):
        """One live 3D localization of phrase in camera cam (default the scene camera): {"ok", "xyz" [m, world],
        "uv" (col, row) or None, "cam", "method", "reason"}. Uses the benchmark's vision.locate_3d when it has one,
        else the k-th candidate of vision.detect (its "xyz" when it has one, else its pixel through point_3d). A miss
        is ok False with a reason, never an exception."""
        cam = cam or self.scene_camera()
        out = {"ok": False, "xyz": None, "uv": None, "cam": cam, "method": None, "reason": None}
        v = self.vision
        if v is None or cam is None:
            out["reason"] = "no vision or no camera here"
            return out
        try:
            fn = getattr(v, "locate_3d", None)
            if callable(fn):
                out["method"] = "vision.locate_3d"
                try:
                    got = fn(phrase, cam=cam, obs=self._obs, k=int(k))
                except TypeError:
                    got = fn(phrase, cam=cam)
                if not isinstance(got, dict) or not got.get("ok"):
                    out["reason"] = str((got.get("reason") if isinstance(got, dict) else None) or "found nothing")[:200]
                    return out
                xyz = got.get("xyz_center") if got.get("xyz_center") is not None else got.get("xyz")
                out["uv"] = _uv_of(got) or _uv_of(got.get("det"))
            else:
                det = getattr(v, "detect", None)
                if not callable(det):
                    out["reason"] = "vision has neither locate_3d nor detect"
                    return out
                out["method"] = "vision.detect+point_3d"
                cands = det(self.image(cam), phrase)
                n = len(cands) if isinstance(cands, (list, tuple)) else 0
                if n <= int(k):
                    out["reason"] = f"{n} candidates for the phrase (k={k})"
                    return out
                c = cands[int(k)]
                out["uv"] = _uv_of(c)
                xyz = c.get("xyz") if isinstance(c, dict) else None
                if not _finite3(xyz):
                    if out["uv"] is None:
                        out["reason"] = "the candidate has no pixel"
                        return out
                    xyz = self.point_3d(cam, out["uv"])["xyz"]
                    if xyz is None:
                        out["reason"] = "no valid depth at the candidate"
                        return out
        except Exception as error:   # noqa: BLE001 - a vision error is a miss with its reason
            out["reason"] = f"{type(error).__name__}: {error}"[:200]
            return out
        if not _finite3(xyz):
            out["reason"] = "no 3D point"
            return out
        out.update(ok=True, xyz=_f3(xyz))
        return out

    def track_points(self, frames, points_rc, stride=1, method=None):
        """Point tracks through a clip. frames: 1..TRACK_MAX_FRAMES same-size images, oldest first; points_rc: 1..
        TRACK_MAX_POINTS of [row, col] (in frame 0) or [frame, row, col]; stride 1..8 (frames between tracked ones are
        interpolated). Returns {"rc" [T][N][row, col], "visible" [T][N], "tracks" per point {query, rc_last,
        last_visible_frame, visible_frac, moved_px}, "source"}: vision.track_points' result when it returns real
        tracks ("cotracker3"), else a local tracker's ("local_lk" with cv2, "local_ncc" without), with
        "fallback_reason". method "local" skips vision; "lk" / "ncc" pick the local tracker."""
        if method not in (None, "local", "lk", "ncc"):
            raise ValueError("track_points: method is None, 'local', 'lk' or 'ncc'")
        seq, pts, stride = _track_check(frames, points_rc, stride)
        reason = "method " + method if method else None
        if method is None:
            fn = getattr(self.vision, "track_points", None) if self.vision is not None else None
            if not callable(fn):
                reason = "vision has no track_points"
            else:
                try:
                    got = fn(frames, [list(p) for p in pts], stride)
                    ok = isinstance(got, dict) and got.get("source") not in (None, "offline") and \
                        len(got.get("rc") or []) == len(seq) and len(got.get("visible") or []) == len(seq)
                    if ok:
                        return got
                    reason = "vision.track_points gave no tracks (source " + \
                        repr(got.get("source") if isinstance(got, dict) else type(got).__name__) + ")"
                except Exception as error:   # noqa: BLE001 - a server error falls back to the local tracker
                    reason = f"vision.track_points: {type(error).__name__}: {error}"
        local = method if method in ("lk", "ncc") else ("lk" if _cv2() is not None else "ncc")
        out = local_track(seq, pts, stride, local)
        out["fallback_reason"] = str(reason)[:200]
        return out

    def robot_mask(self, camera, obs=None):
        """bool H x W mask of the robot in camera for obs (default the latest), or None when unknown here."""
        return None

    def motion_mask(self, camera, outcome, prev_obs):
        """The robot's region in camera over one action (before, along its trajectory, after), or None: changes there
        are the robot's own and never make an event."""
        if camera is None:
            return None
        states = [prev_obs, self._obs] + _trajectory_obs(outcome, self._obs, self.arms)
        mask = None
        for o in states:
            if not isinstance(o, dict):
                continue
            try:
                m = self.robot_mask(camera, o)
            except Exception:   # noqa: BLE001 - no mask for this state
                m = None
            if m is not None:
                m = np.asarray(m, dtype=bool)
                mask = m if mask is None or mask.shape != m.shape else (mask | m)
        return mask

    def ee_pos(self, arm=None):
        st = self.ee_state(arm)
        return [float(st[k]) for k in self.state_keys[:3]] if "x" in st else _f3(st["xyz"])

    def default_arm(self, xyz=None):
        if len(self.arms) == 1 or xyz is None:
            return self.arms[0]
        return min(self.arms, key=lambda a: float(np.linalg.norm(np.asarray(self.ee_pos(a)) - np.asarray(xyz))))

    def state_vector(self, arm=None):
        st = self.ee_state(arm)
        return [float(v) for v in self._vec(st)]

    # -- actions (generators) --
    def act(self, action):
        if not isinstance(action, dict) or "control" not in action:
            raise ValueError(f"ctx.act: an action is a dict with a 'control' key, got {action!r}"[:300])
        if self.n_actions >= MAX_SKILL_ACTIONS:
            raise SkillError(f"ctx.act: the skill ran {MAX_SKILL_ACTIONS} actions (the per-skill cap)")
        self.n_actions += 1
        action = dict(action)
        tag = self._note_tag()
        if tag:
            action["note"] = (tag + " " + str(action.get("note") or "")).strip()[:NOTE_MAX]
        self.log.append({"action": action})
        outcome = yield action
        return outcome

    # -- stages --
    def stage(self, label):
        """Labels the actions that follow (their notes carry "[v7 stage <label>]")."""
        self._stage = {"label": str(label)[:60], "try": 1, "tries": 1}

    def _note_tag(self):
        parts = []
        if self._stage is not None:
            st = self._stage
            parts.append(f"[v7 stage {st['label']} try {st['try']}/{st['tries']}]")
        if self._verdict is not None:
            parts.append(self._verdict)
            self._verdict = None
        return " ".join(parts)

    def run_verified_stage(self, stage_fn, verify_fn, max_tries=3, on_retry=None, label=None):
        """Runs stage_fn(ctx) (a generator function, e.g. one call_vla(subtask) or a primitive sequence), then
        verify_fn(ctx) -> bool or (bool, detail) (plain or generator: a visual / depth / gripper postcondition), up to
        max_tries times; on_retry(ctx, i, detail) (plain or generator) runs between a failed check and the next try.
        Returns {"ok", "tries", "detail", "label"}; every try is logged in ctx.stage_log and in the action notes."""
        label = str(label or getattr(stage_fn, "__name__", "stage"))[:60]
        detail = None
        for i in range(1, int(max_tries) + 1):
            self._stage = {"label": label, "try": i, "tries": int(max_tries)}
            rec = {"label": label, "try": i, "env_step0": self._obs.get("env_step"), "actions0": self.n_actions,
                   "instruction": None}
            got = stage_fn(self)
            res = (yield from got) if hasattr(got, "send") else got
            if isinstance(res, dict) and res.get("instruction"):
                rec["instruction"] = str(res["instruction"])[:200]
            v = verify_fn(self)
            v = (yield from v) if hasattr(v, "send") else v
            ok, detail = (bool(v[0]), v[1]) if isinstance(v, tuple) and len(v) == 2 else (bool(v), None)
            rec.update(ok=ok, detail=None if detail is None else str(detail)[:200], env_step1=self._obs.get("env_step"),
                       actions=self.n_actions - rec["actions0"])
            self.stage_log.append(rec)
            self._verdict = f"[v7 verify {label} try {i}: {'pass' if ok else 'fail'}" + \
                (f" {str(detail)[:60]}]" if detail is not None else "]")
            if ok:
                self._stage = None
                return {"ok": True, "tries": i, "detail": detail, "label": label}
            if on_retry is not None and i < int(max_tries):
                r = on_retry(self, i, detail)
                if hasattr(r, "send"):
                    yield from r
        self._stage = None
        return {"ok": False, "tries": int(max_tries), "detail": detail, "label": label}

    def subtask(self, instruction, steps):
        """A stage body for run_verified_stage: one call_vla on an atomic sub-instruction (its text is logged as the
        stage's subtask passthrough)."""
        out = yield from self.act(self._policy_action(int(steps), instruction))
        return {"instruction": instruction, "outcome": _slim(out)}

    # -- 3D (depth first) --
    def point_3d(self, camera, uv, win=2):
        """{"xyz", "depth_m", "source"} of pixel uv=(col, row) of camera from the benchmark's depth (native, else
        calibrated); xyz None (source "no_depth") when the depth there is invalid."""
        z = self.geo._depth_at(self.depth(camera), uv, win)
        if z is None:
            return {"xyz": None, "depth_m": None, "source": "no_depth"}
        return {"xyz": [float(v) for v in self.geo.backproject(self.camera(camera), uv, z)], "depth_m": z,
                "source": "depth"}

    def scene_camera(self):
        """The fixed scene camera (events are detected in it): the first camera that is not a wrist / hand one."""
        names = self.cameras()
        for n in names:
            if "wrist" not in n and n != "hand":
                return n
        return names[0] if names else None

    def run(self, actions):
        outs = []
        for a in actions:
            outs.append((yield from self.act(a)))
        return outs

    def hold(self, steps):
        return (yield from self.act({"control": "hold", "steps": int(steps)}))

    def call_vla(self, steps, instruction=None):
        return (yield from self.act(self._policy_action(int(steps), instruction)))

    def move_camera(self, eye, target, camera=None, arm=None, tol_m=CAMERA_TOL_M):
        """Places an eye-in-hand camera at eye looking at target (geo.solve_view through camera_for_state), moves the
        end effector there and returns whether the achieved camera is within tol_m of eye."""
        arm = arm or self.default_arm(eye)
        camera = camera or self.wrist_camera(arm)
        x0 = self.state_vector(arm)
        sol = self.geo.solve_view(lambda x: self.camera_for_state(camera, self._state_of(x, arm), arm), x0, eye,
                                  target)
        if sol["eye_err_m"] > tol_m:
            return False
        yield from self.act(self._pose_action(sol["x"], arm))
        got = self.geo.camera_center(self.camera(camera))
        return bool(np.linalg.norm(np.asarray(got) - np.asarray(eye, dtype=float)) <= tol_m)

    # -- embodiment hooks --
    def _policy_action(self, steps, instruction=None):
        raise NotImplementedError

    def finish_action(self):
        """The action a SkillProgram returns once its main has ended."""
        return {"control": "hold", "steps": 100}

    def _vec(self, st):
        return [st[k] for k in self.state_keys]

    def _state_of(self, x, arm):
        st = dict(self.ee_state(arm))
        st.update({k: float(v) for k, v in zip(self.state_keys, x)})
        return st

    def _pose_action(self, x, arm):
        raise NotImplementedError


TRAJ_MASK_STATES = 6            # trajectory states whose robot masks join an action's motion mask


def _trajectory_obs(outcome, obs, arms):
    """Observation-like dicts of up to TRAJ_MASK_STATES evenly spaced states of an outcome's arm trajectory (RoboDojo
    outcomes carry "trajectory": [{arm: state, ...}]); [] without one."""
    traj = outcome.get("trajectory") if isinstance(outcome, dict) else None
    if not isinstance(traj, list) or not traj or not isinstance(obs, dict):
        return []
    idx = sorted({int(round(i * (len(traj) - 1) / max(1, TRAJ_MASK_STATES - 1))) for i in range(TRAJ_MASK_STATES)})
    out = []
    for i in idx:
        t = traj[i]
        if isinstance(t, dict) and any(isinstance(t.get(a), dict) for a in arms):
            o = {k: v for k, v in obs.items() if k not in arms}
            o.update({a: t[a] for a in arms if isinstance(t.get(a), dict)})
            out.append(o)
    return out


def _slim(outcome):
    if not isinstance(outcome, dict):
        return outcome
    return {k: outcome[k] for k in ("status", "executed_steps", "arrival_error", "contact_stall", "refused", "ok",
                                    "reason") if k in outcome}


def _hook(*names):
    for n in names:
        m = sys.modules.get(n)
        if m is not None:
            return m
    raise SkillError(f"camera geometry is not available here (none of {names} is loaded)")


class RDCtx(Ctx):
    """RoboDojo (X3 contract, dual arm): obs[arm] = {x, y, z, pitch_deg, roll_deg, yaw_deg, gripper}; cameras head,
    left_wrist, right_wrist; camera geometry from the v5 hook (v5_rd_ext.camera: v5_vision.Pinhole)."""
    kind = "rd"
    arms = ("left", "right")
    state_keys = ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg")

    def cameras(self):
        return list((self._obs.get("images") or {}).keys())

    def _pin(self, name, obs):
        return _hook("v5_rd_ext").camera(name, obs)

    @staticmethod
    def _pin_to_cam(pin):
        R, t = np.asarray(pin.R, dtype=float), np.asarray(pin.t, dtype=float)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R.T, -R.T @ t
        K = [[pin.fx, 0.0, pin.cx], [0.0, pin.fy, pin.cy], [0.0, 0.0, 1.0]]
        return {"K": K, "T_w2c": T.tolist(), "convention": "opencv"}

    def camera(self, name):
        return self._pin_to_cam(self._pin(name, self._obs))

    def image(self, name):
        return self._obs["images"][name]

    def depth(self, name):
        d = self._obs.get("depth")
        if d is None:
            return None
        try:
            return np.asarray(d[name], dtype=float)
        except Exception:   # noqa: BLE001 - no depth for this camera
            return None

    def ee_state(self, arm=None):
        return self._obs[arm or self.default_arm()]

    def wrist_camera(self, arm=None):
        return f"{arm or self.default_arm()}_wrist"

    def camera_for_state(self, name, state, arm=None):
        arm = arm or name[:-len("_wrist")]
        obs = {arm: state, "images": self._obs["images"]}
        return self._pin_to_cam(self._pin(name, obs))

    def robot_mask(self, camera, obs=None):
        """The v5 hook's robot mask (head: capsules of both arms from their states; wrist: the fingers)."""
        o = self._obs if obs is None else obs
        img = (o.get("images") or {}).get(camera)
        if img is None:
            return None
        return _hook("v5_rd_ext").robot_mask_of(camera, o, tuple(np.asarray(img).shape[:2]))

    def move_ee(self, xyz, arm=None, **extra):
        arm = arm or self.default_arm(xyz)
        t = {f"{arm}_x": float(xyz[0]), f"{arm}_y": float(xyz[1]), f"{arm}_z": float(xyz[2])}
        for k, v in extra.items():
            if v is not None:
                t[f"{arm}_{k}"] = float(v)
        return (yield from self.act({"control": "move", "targets": t, "note": "v7 ctx.move_ee"}))

    def _pose_action(self, x, arm):
        return {"control": "move", "targets": {f"{arm}_{k}": round(float(v), 5) for k, v in zip(self.state_keys, x)},
                "note": "v7 ctx.move_camera"}

    def _policy_action(self, steps, instruction=None):
        a = {"control": "policy", "steps": steps}
        if instruction:
            a["note"] = f"subtask: {instruction}"[:NOTE_MAX]     # the RD policy takes no instruction
        return a

    def finish_action(self):
        return {"control": "hold", "steps": 250}


class RCCtx(Ctx):
    """RoboCasa (e8 contract, Panda on a mobile base): obs["tcp"] = {xyz, yaw_deg, pitch_deg, roll_deg, ...};
    obs["cameras"][name] = {rgb, depth (int16 mm, 0 unknown), K, T_w2c 3x4}; the hand camera is rigid on the TCP
    (its TCP-to-camera transform is read off the current observation with the benchmark's tcp_matrix)."""
    kind = "rc"
    arms = ("arm",)
    state_keys = ("x", "y", "z", "yaw_deg", "pitch_deg", "roll_deg")

    def cameras(self):
        return list((self._obs.get("cameras") or {}).keys())

    def camera(self, name):
        c = self._obs["cameras"][name]
        return {"K": np.asarray(c["K"], dtype=float).tolist(), "T_w2c": _T44(c["T_w2c"]).tolist(),
                "convention": "opencv"}

    def image(self, name):
        return self._obs["cameras"][name]["rgb"]

    def depth(self, name, filled=True):
        """Meters (NaN unknown): vision.depth_filled (v6's hole-filled native depth) when the benchmark has it and
        filled, else the raw native depth."""
        fill = getattr(self.vision, "depth_filled", None) if filled else None
        if callable(fill):
            try:
                got = fill(cam=name, obs=self._obs)
                if isinstance(got, dict) and got.get("ok") and got.get("depth") is not None:
                    return np.asarray(got["depth"], dtype=float)
            except Exception:   # noqa: BLE001 - fall back to the raw depth
                pass
        d = self._obs["cameras"][name].get("depth")
        if d is None:
            return None
        d = np.asarray(d, dtype=float) / 1000.0
        d[d <= 0] = np.nan
        return d

    def ee_state(self, arm=None):
        t = self._obs["tcp"]
        x, y, z = _f3(t["xyz"])
        return dict(t, x=x, y=y, z=z)

    def ee_pos(self, arm=None):
        return _f3(self._obs["tcp"]["xyz"])

    def wrist_camera(self, arm=None):
        return "hand"

    def robot_mask(self, camera, obs=None):
        """The v6 hook's robot segmentation of the image (v6_rc_ext.robot_pixels: the env's robot geoms, recent images
        of this episode), else a disk of TCP_MASK_M around the projected TCP (the gripper and what it holds); None for
        the hand camera."""
        o = self._obs if obs is None else obs
        if camera == "hand" or not isinstance(o.get("tcp"), dict):
            return None
        c = o["cameras"][camera]
        m = sys.modules.get("v6_rc_ext")
        if m is not None and callable(getattr(m, "robot_pixels", None)):
            try:
                seg = m.robot_pixels(c["rgb"])
            except Exception:   # noqa: BLE001 - fall back to the TCP disk
                seg = None
            if seg is not None:
                return np.asarray(seg, dtype=bool).reshape(np.asarray(c["rgb"]).shape[:2])
        hw = tuple(np.asarray(c["rgb"]).shape[:2])
        cam = {"K": c["K"], "T_w2c": _T44(c["T_w2c"]).tolist(), "convention": "opencv"}
        u, v, z = self.geo.project(cam, _f3(o["tcp"]["xyz"]))
        if not (z > 1e-3):
            return None
        r = float(np.asarray(c["K"], dtype=float)[0][0]) * TCP_MASK_M / z
        yy, xx = np.mgrid[0:hw[0], 0:hw[1]]
        return (xx - u) ** 2 + (yy - v) ** 2 <= r * r

    def _T_w_tcp(self, st):
        m = sys.modules.get("skills6")
        fn = getattr(m, "tcp_matrix", None) if m is not None else None
        R = np.asarray(fn(float(st["yaw_deg"]), float(st["pitch_deg"]), float(st["roll_deg"])) if callable(fn) else
                       _tcp_matrix(float(st["yaw_deg"]), float(st["pitch_deg"]), float(st["roll_deg"])), dtype=float)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, [float(st["x"]), float(st["y"]), float(st["z"])]
        return T

    def camera_for_state(self, name, state, arm=None):
        cur = self.camera(name)
        T_w_cam = np.linalg.inv(np.asarray(cur["T_w2c"]))
        T_tcp_cam = np.linalg.inv(self._T_w_tcp(self.ee_state())) @ T_w_cam
        T_new = self._T_w_tcp(state) @ T_tcp_cam
        return {"K": cur["K"], "T_w2c": np.linalg.inv(T_new).tolist(), "convention": "opencv"}

    def move_ee(self, xyz, arm=None, **extra):
        a = {"control": "move", "xyz": _f3(xyz)}
        a.update({k: float(v) for k, v in extra.items() if v is not None})
        return (yield from self.act(a))

    def _pose_action(self, x, arm):
        return {"control": "move", "xyz": _f3(x[:3]), "yaw_deg": float(x[3]), "pitch_deg": float(x[4]),
                "roll_deg": float(x[5])}

    def _policy_action(self, steps, instruction=None):
        text = str(instruction or self.instruction or "complete the task")[:200]
        return {"control": "policy", "instruction": text, "steps": steps}

    def finish_action(self):
        return {"control": "done"}


def _rot(axis, deg):
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])
    if axis == "y":
        return np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def _tcp_matrix(yaw, pitch, roll):
    """The RoboCasa contract's TCP rotation (e8 sim/primitives; = v6_rc_skills.tcp_matrix): Rz(yaw) Rx(180) Ry(pitch)
    Rx(roll)."""
    return _rot("z", yaw) @ _rot("x", 180.0) @ _rot("y", pitch) @ _rot("x", roll)


def ctx_now(obs, vision):
    """The ctx of an observation: RoboCasa when it has "cameras" and "tcp", RoboDojo when it has "images" and arm
    states."""
    if isinstance(obs, dict) and "cameras" in obs and "tcp" in obs:
        return RCCtx(obs, vision)
    if isinstance(obs, dict) and "images" in obs and any(a in obs for a in RDCtx.arms):
        return RDCtx(obs, vision)
    raise SkillError("ctx_now: the observation is neither RoboDojo's nor RoboCasa's")


# ---- event-change visual working memory ----
def _small_gray(img):
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    a = a.astype(np.float32)
    h, w = a.shape[:2]
    ys = (np.arange(EVENT_HW[0]) * h // EVENT_HW[0]).astype(int)
    xs = (np.arange(EVENT_HW[1]) * w // EVENT_HW[1]).astype(int)
    return a[ys][:, xs]


def _dilate(m, r=1):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(m, dy, axis=0), dx, axis=1)
    return out


class EventMemory:
    """Change-triggered keyframes of one episode's fixed scene camera: a frame becomes a keyframe when more than
    EVENT_FRAC of its pixels (outside an optional mask, e.g. the robot's) changed by more than EVENT_DIFF gray levels
    against the previous frame AND against the last keyframe. Keeps the last EVENT_KEEP (a ring) with their env_step.
    Purely scene-change driven: nothing here knows a task."""

    def __init__(self, keep=EVENT_KEEP, diff=EVENT_DIFF, frac=EVENT_FRAC):
        self.keep, self.diff, self.frac = keep, diff, frac
        self.frames, self.prev, self.last_step, self.n_events = [], None, None, 0
        self.seen = set()

    def _changed(self, a, b, mask):
        d = np.abs(a - b) > self.diff
        if mask is not None:
            d &= ~mask
        return float(d.mean())

    def feed(self, env_step, image, mask=None, label=None):
        """One frame; returns True when it became a keyframe."""
        if image is None:
            return False
        key = (env_step, label)
        if env_step is not None and key in self.seen:
            return False
        self.seen.add(key)
        g = _small_gray(image)
        m = None if mask is None else _dilate(_small_gray(np.asarray(mask, dtype=np.float32) * 255.0) > 127)
        prev, self.prev = self.prev, g
        if env_step is not None:
            self.last_step = env_step
        if prev is None:
            self.frames.append({"env_step": env_step, "image": np.asarray(image), "change": 0.0, "first": True})
            return True
        c_prev = self._changed(g, prev, m)
        c_key = self._changed(g, _small_gray(self.frames[-1]["image"]), m) if self.frames else 1.0
        if c_prev > self.frac and c_key > self.frac:
            self.n_events += 1
            self.frames.append({"env_step": env_step, "image": np.asarray(image), "change": round(c_prev, 4)})
            if len(self.frames) > self.keep:
                self.frames.pop(0)
            return True
        return False

    def feed_outcome(self, outcome, camera, mask=None):
        """An action's keyframes (RoboDojo outcomes carry {"images": {cam: img}, "env_step"} lists)."""
        n = 0
        kfs = (outcome.get("keyframes") or []) if isinstance(outcome, dict) else []
        for k in kfs:
            if isinstance(k, dict) and isinstance(k.get("images"), dict) and camera in k["images"]:
                n += int(self.feed(k.get("env_step"), k["images"][camera], mask, label=camera))
        return n

    def feed_obs(self, obs, camera, mask=None):
        if not isinstance(obs, dict) or camera is None:
            return False
        img = None
        if isinstance(obs.get("images"), dict):
            img = obs["images"].get(camera)
        elif isinstance(obs.get("cameras"), dict) and isinstance(obs["cameras"].get(camera), dict):
            img = obs["cameras"][camera].get("rgb")
        return self.feed(obs.get("env_step"), img, mask, label=camera)

    def since(self, env_step):
        """Keyframes after env_step (not the episode's first frame)."""
        return [f for f in self.frames if not f.get("first") and (env_step is None or (f["env_step"] or 0) > env_step)]

    def strip(self, frames=None, tile_hw=(120, 160), cols=4):
        """A tiled image (uint8) of the frames (default all kept), each labeled with its env_step, or None."""
        frames = self.frames if frames is None else frames
        if not frames:
            return None
        try:
            import cv2
        except Exception:   # noqa: BLE001 - no cv2: unlabeled nearest-neighbor tiles
            cv2 = None
        tiles = []
        for f in frames:
            im = np.ascontiguousarray(np.asarray(f["image"])[..., :3], dtype=np.uint8)
            if cv2 is not None:
                t = cv2.resize(im, (tile_hw[1], tile_hw[0]), interpolation=cv2.INTER_AREA)
                cv2.putText(t, f"step {f['env_step']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            else:
                ys = (np.arange(tile_hw[0]) * im.shape[0] // tile_hw[0]).astype(int)
                xs = (np.arange(tile_hw[1]) * im.shape[1] // tile_hw[1]).astype(int)
                t = im[ys][:, xs]
            tiles.append(t)
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        return np.ascontiguousarray(np.vstack(rows), dtype=np.uint8)


# ---- optional working memory: object beliefs and a predicate ledger (Brief 115c) ----
def _finite3(v):
    try:
        a = np.asarray(v, dtype=float).reshape(-1)
    except Exception:   # noqa: BLE001 - not numbers
        return False
    return a.shape[0] == 3 and bool(np.all(np.isfinite(a)))


def _uv_of(d):
    """(col, row) of a detection-like dict: its "centroid" [row, col], else its "box" [r0, c0, r1, c1]; or None."""
    if not isinstance(d, dict):
        return None
    c, b = d.get("centroid"), d.get("box")
    try:
        if isinstance(c, (list, tuple)) and len(c) == 2:
            return [float(c[1]), float(c[0])]
        if isinstance(b, (list, tuple)) and len(b) == 4:
            return [(float(b[1]) + float(b[3])) / 2.0, (float(b[0]) + float(b[2])) / 2.0]
    except (TypeError, ValueError):
        return None
    return None


def _round(v, nd=4):
    if isinstance(v, (list, tuple)):
        return [_round(x, nd) for x in v]
    return round(float(v), nd) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v


def _json_safe(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    return str(v)[:200]


class BeliefMap:
    """One episode's object beliefs and predicate ledger. Pure bookkeeping: it stores what a skill tells it
    (remember / attach / detach / set_pred) and what live localization returned (locate), and decides nothing. Objects
    are keyed by any string the skill picks. An object attached to a parent moves with it: every remember of the
    parent's position sets the child to parent xyz + rel_xyz (recursively), so a carried or contained object keeps a
    position while it cannot be seen.

    remember(key, xyz=None, uv=None, cam=None, meta=None) -> entry; get(key) -> entry or None; attach(child, parent,
    rel_xyz=None) -> entry; detach(child, xyz=None) -> entry; locate(key, phrase=None, cam=None, update=True) -> {"ok",
    "xyz", "uv", "cam", "source" ("live" | "belief" | "none"), "occluded", "age_steps", "method", "reason", "key"};
    set_pred(pred, val=True) (val False or None clears it); has_pred(pred); preds ({pred: val}); summary() (a
    JSON-serializable digest). An entry is {"key", "xyz", "uv", "cam", "env_step" (of its last update), "age_steps",
    "status" ("observed" | "attached" | "detached" | "unknown"), "parent", "rel_xyz", "children", "n_obs", "meta",
    "history" (its last BELIEF_HISTORY updates: {"env_step", "xyz", "via"})}."""

    def __init__(self, max_keys=BELIEF_KEYS, history=BELIEF_HISTORY, max_preds=BELIEF_PREDS):
        self.max_keys, self.history_len, self.max_preds = int(max_keys), int(history), int(max_preds)
        self._objects, self._preds, self.pred_log = {}, {}, []
        self.env_step, self.ctx, self._tick = None, None, 0

    # -- bookkeeping --
    def note_step(self, env_step):
        """The episode's latest env step (never decreases: a ctx built on an older observation does not age back)."""
        if isinstance(env_step, (int, float)) and not isinstance(env_step, bool):
            self.env_step = int(env_step) if self.env_step is None else max(self.env_step, int(env_step))

    def _now(self):
        o = getattr(self.ctx, "_obs", None)
        if isinstance(o, dict):
            self.note_step(o.get("env_step"))
        return self.env_step

    @staticmethod
    def _key(key, what="key"):
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"belief: {what} must be a non-empty string, got {key!r}"[:200])
        return key.strip()[:80]

    def _children(self, key):
        return [k for k, e in self._objects.items() if e["parent"] == key]

    def _entry(self, key):
        e = self._objects.get(key)
        if e is not None:
            return e
        if len(self._objects) >= self.max_keys:
            leaves = [e for k, e in self._objects.items() if not self._children(k)]
            if not leaves:
                raise ValueError(f"belief: {self.max_keys} objects are kept and none can be dropped")
            del self._objects[min(leaves, key=lambda e: e["_tick"])["key"]]
        e = {"key": key, "xyz": None, "uv": None, "cam": None, "env_step": None, "status": "unknown", "parent": None,
             "rel_xyz": None, "n_obs": 0, "meta": None, "history": [], "_tick": 0}
        self._objects[key] = e
        return e

    def _set(self, e, xyz, via):
        self._tick += 1
        e["_tick"], e["env_step"] = self._tick, self._now()
        if xyz is not None:
            e["xyz"] = _f3(xyz)
        e["history"].append({"env_step": e["env_step"], "xyz": None if e["xyz"] is None else list(e["xyz"]),
                             "via": via})
        del e["history"][:-self.history_len]

    def _carry(self, key, seen=None):
        """Moves the children attached to key with it (recursively)."""
        seen = seen or {key}
        p = self._objects[key]
        for ck in self._children(key):
            if ck in seen:
                continue
            seen.add(ck)
            c = self._objects[ck]
            if p["xyz"] is not None and c["rel_xyz"] is not None:
                self._set(c, (np.asarray(p["xyz"]) + np.asarray(c["rel_xyz"])).tolist(), f"parent:{key}")
            self._carry(ck, seen)

    # -- objects --
    def remember(self, key, xyz=None, uv=None, cam=None, meta=None, via="remember"):
        """Records an observation of object key (any of xyz [m, world], uv (col, row) in camera cam, meta); returns
        its entry. Remembering an attached object keeps it attached and re-measures its offset from the parent."""
        key = self._key(key)
        if xyz is not None and not _finite3(xyz):
            raise ValueError(f"belief.remember: xyz must be 3 finite numbers, got {xyz!r}"[:200])
        e = self._entry(key)
        if uv is not None:
            e["uv"] = [float(uv[0]), float(uv[1])]
        if cam is not None:
            e["cam"] = str(cam)
        if meta is not None:
            e["meta"] = dict(meta) if isinstance(meta, dict) else meta
        if xyz is not None:
            e["n_obs"] += 1
            par = self._objects.get(e["parent"]) if e["parent"] else None
            if par is not None and par["xyz"] is not None:
                e["rel_xyz"] = (np.asarray(_f3(xyz)) - np.asarray(par["xyz"])).tolist()
            e["status"] = "attached" if e["parent"] else "observed"
        self._set(e, xyz, via)
        self._carry(key)
        return self.get(key)

    def get(self, key):
        """A copy of object key's entry (with "age_steps" = env steps since its last update, "children"), or None."""
        e = self._objects.get(key if isinstance(key, str) else str(key))
        if e is None:
            return None
        now = self._now()
        out = {k: v for k, v in e.items() if k != "_tick"}
        for k in ("xyz", "uv", "rel_xyz"):
            out[k] = None if e[k] is None else list(e[k])
        out["history"] = [dict(h) for h in e["history"]]
        out["meta"] = dict(e["meta"]) if isinstance(e["meta"], dict) else e["meta"]
        out["children"] = self._children(e["key"])
        out["age_steps"] = now - e["env_step"] if now is not None and e["env_step"] is not None else None
        return out

    def keys(self):
        return list(self._objects)

    def attach(self, child_key, parent_key, rel_xyz=None):
        """Attaches child to parent: from now on the child moves with the parent. rel_xyz (child minus parent, m)
        defaults to their current offset when both positions are known, else [0, 0, 0]. Returns the child's entry."""
        child, parent = self._key(child_key, "child_key"), self._key(parent_key, "parent_key")
        if child == parent:
            raise ValueError("belief.attach: an object cannot be attached to itself")
        k = parent
        while k is not None:
            if k == child:
                raise ValueError(f"belief.attach: {parent!r} is already carried by {child!r}")
            k = self._objects[k]["parent"] if k in self._objects else None
        if rel_xyz is not None and not _finite3(rel_xyz):
            raise ValueError(f"belief.attach: rel_xyz must be 3 finite numbers, got {rel_xyz!r}"[:200])
        p, c = self._entry(parent), self._entry(child)
        if rel_xyz is None:
            rel_xyz = (np.asarray(c["xyz"]) - np.asarray(p["xyz"])).tolist() \
                if c["xyz"] is not None and p["xyz"] is not None else [0.0, 0.0, 0.0]
        c.update(parent=parent, rel_xyz=_f3(rel_xyz), status="attached")
        self._set(c, None if p["xyz"] is None else (np.asarray(p["xyz"]) + np.asarray(c["rel_xyz"])).tolist(),
                  f"attach:{parent}")
        self._carry(child)
        return self.get(child)

    def detach(self, child_key, xyz=None):
        """Ends child's attachment (it stays where it was, or at xyz when given). Returns its entry."""
        child = self._key(child_key, "child_key")
        if xyz is not None and not _finite3(xyz):
            raise ValueError(f"belief.detach: xyz must be 3 finite numbers, got {xyz!r}"[:200])
        c = self._entry(child)
        c.update(parent=None, rel_xyz=None, status="detached")
        self._set(c, xyz, "detach")
        self._carry(child)
        return self.get(child)

    def locate(self, key, phrase=None, cam=None, update=True):
        """Where object key is: one live 3D localization of phrase (default: the key itself) through ctx.locate_3d;
        found -> source "live" (and, with update, remembered); not found -> its belief (source "belief", occluded True,
        age_steps since it was last updated); no belief either -> ok False, source "none"."""
        key = self._key(key)
        phrase = key if phrase is None else phrase
        live = {"ok": False, "reason": "no ctx bound to this belief"}
        if self.ctx is not None:
            live = self.ctx.locate_3d(phrase, cam=cam)
        if live.get("ok"):
            if update:
                self.remember(key, xyz=live["xyz"], uv=live.get("uv"), cam=live.get("cam"), via="locate")
            return {"ok": True, "key": key, "xyz": list(live["xyz"]), "uv": live.get("uv"), "cam": live.get("cam"),
                    "source": "live", "occluded": False, "age_steps": 0, "method": live.get("method"), "reason": None}
        e = self.get(key)
        if e is not None and e["xyz"] is not None:
            return {"ok": True, "key": key, "xyz": e["xyz"], "uv": e["uv"], "cam": e["cam"], "source": "belief",
                    "occluded": True, "age_steps": e["age_steps"], "status": e["status"], "method": live.get("method"),
                    "reason": live.get("reason")}
        return {"ok": False, "key": key, "xyz": None, "uv": None, "cam": None, "source": "none", "occluded": True,
                "age_steps": None, "method": live.get("method"), "reason": live.get("reason") or "no belief for key"}

    # -- predicates --
    def set_pred(self, pred, val=True):
        """Records predicate pred with value val (any value; False or None clears it)."""
        pred = self._key(pred, "pred")[:120]
        if val is False or val is None:
            self._preds.pop(pred, None)
        else:
            if pred not in self._preds and len(self._preds) >= self.max_preds:
                raise ValueError(f"belief.set_pred: at most {self.max_preds} predicates are kept")
            self._preds[pred] = val
        self.pred_log.append({"env_step": self._now(), "pred": pred, "val": _json_safe(val)})
        del self.pred_log[:-64]
        return pred in self._preds

    def has_pred(self, pred):
        return isinstance(pred, str) and pred.strip()[:120] in self._preds

    @property
    def preds(self):
        return dict(self._preds)

    def summary(self):
        """{"env_step", "objects": {key: {"xyz", "status", "parent", "children", "env_step", "age_steps", "n_obs"}},
        "preds": {pred: val}} (JSON-serializable)."""
        objs = {}
        for k in self._objects:
            e = self.get(k)
            objs[k] = {"xyz": None if e["xyz"] is None else _round(e["xyz"]), "status": e["status"],
                       "parent": e["parent"], "children": e["children"], "env_step": e["env_step"],
                       "age_steps": e["age_steps"], "n_obs": e["n_obs"]}
        return {"env_step": self._now(), "objects": objs, "preds": _json_safe(self._preds)}


# ---- optional point tracking: a local fallback for vision.track_points (Brief 115c) ----
_CV2 = []


def _cv2():
    if not _CV2:
        try:
            import cv2
            _CV2.append(cv2)
        except Exception:   # noqa: BLE001 - numpy fallback
            _CV2.append(None)
    return _CV2[0]


def _track_check(frames, points, stride):
    """(frames list, points [[frame, row, col]], stride) of track_points' arguments, or ValueError."""
    if isinstance(frames, np.ndarray) and frames.ndim in (3, 4):
        seq = list(frames)
    elif isinstance(frames, (list, tuple)):
        seq = [np.asarray(f) for f in frames]
    else:
        raise ValueError("track_points: frames must be a list of (H, W[, C]) images or a (T, H, W[, C]) array")
    if not 1 <= len(seq) <= TRACK_MAX_FRAMES:
        raise ValueError(f"track_points: 1 to {TRACK_MAX_FRAMES} frames per call")
    if any(f.ndim not in (2, 3) for f in seq) or len({tuple(f.shape) for f in seq}) != 1:
        raise ValueError("track_points: the frames must all be images of one size")
    H, W = seq[0].shape[:2]
    if H < 8 or W < 8:
        raise ValueError("track_points: frames must be at least 8 x 8 pixels")
    if not isinstance(points, (list, tuple, np.ndarray)) or not 1 <= len(points) <= TRACK_MAX_POINTS:
        raise ValueError(f"track_points: points_rc must be a list of 1 to {TRACK_MAX_POINTS} [row, col] or "
                         "[frame, row, col]")
    pts = []
    for p in points:
        p = list(p) if isinstance(p, (list, tuple, np.ndarray)) else None
        if p is None or len(p) not in (2, 3) or not all(isinstance(v, (int, float, np.integer, np.floating)) and
                                                        not isinstance(v, bool) and math.isfinite(float(v)) for v in p):
            raise ValueError("track_points: each point is [row, col] (frame 0) or [frame, row, col], finite numbers")
        q = [0.0] + [float(v) for v in p] if len(p) == 2 else [float(v) for v in p]
        if q[0] != int(q[0]) or not 0 <= q[0] < len(seq):
            raise ValueError("track_points: a point's frame index is not a frame of the clip")
        if not (-0.5 <= q[1] <= H - 0.5 and -0.5 <= q[2] <= W - 0.5):
            raise ValueError("track_points: a point lies outside the image")
        pts.append(q)
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or not 1 <= int(stride) <= 8:
        raise ValueError("track_points: stride must be an int in 1..8")
    return seq, pts, int(stride)


def _track_result(rc, vis, points, source):
    """v5's track_points result shape: {"rc" [T][N][row, col], "visible" [T][N], "tracks" per point {query, rc_last,
    last_visible_frame, visible_frac, moved_px}, "source"}."""
    T, N = vis.shape
    tracks = []
    for j in range(N):
        seen = [i for i in range(T) if vis[i, j]]
        last = seen[-1] if seen else None
        q = points[j]
        rl = [float(rc[last, j, 0]), float(rc[last, j, 1])] if last is not None else None
        tracks.append({"query": _round(q, 2), "rc_last": None if rl is None else _round(rl, 2),
                       "last_visible_frame": last, "visible_frac": round(len(seen) / float(T), 3),
                       "moved_px": round(math.hypot(rl[0] - q[1], rl[1] - q[2]), 2) if rl is not None else None})
    return {"rc": _round(rc.tolist(), 2), "visible": [[bool(v) for v in row] for row in vis.tolist()],
            "tracks": tracks, "source": source}


def _gray(img):
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114]) if a.shape[2] >= 3 else a[..., 0]
    return np.asarray(a, dtype=np.float64)


def _pyramid(g):
    out = [g]
    for _ in range(TRACK_LEVELS - 1):
        a = out[-1]
        h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
        if min(h, w) // 2 < 2 * TRACK_PATCH + 1:
            break
        a = a[:h, :w]
        out.append(0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]))
    return out


def _to_level(p, lvl):
    return (np.asarray(p, dtype=float) + 0.5) / (2 ** lvl) - 0.5


def _from_level(p, lvl):
    return (np.asarray(p, dtype=float) + 0.5) * (2 ** lvl) - 0.5


def _window(img, r, c, h):
    rows = np.clip(np.arange(r - h, r + h + 1), 0, img.shape[0] - 1)
    cols = np.clip(np.arange(c - h, c + h + 1), 0, img.shape[1] - 1)
    return img[np.ix_(rows, cols)]


def _parabola(a, b, c):
    d = a - 2.0 * b + c
    return 0.0 if d >= 0 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))


def _ncc_track(pyr_a, pa, pyr_b, guess):
    """(position, visible) in frame b of the point pa of frame a: the query patch matched by normalized correlation
    coarse to fine around guess, sub-pixel by a parabola fit; visible when the final correlation >= TRACK_MIN_NCC."""
    P, S = TRACK_PATCH, TRACK_SEARCH
    L = min(len(pyr_a), len(pyr_b))
    pos = _to_level(guess, L - 1)
    score = -1.0
    for lvl in range(L - 1, -1, -1):
        a_l = _to_level(pa, lvl)
        tc = np.round(a_l).astype(int)
        off = a_l - tc
        t = _window(pyr_a[lvl], tc[0], tc[1], P)
        t = t - t.mean()
        tn = math.sqrt(float((t * t).sum()))
        if tn < 0.5 * math.sqrt(t.size):        # a flat patch (std < 0.5 gray levels): nothing to track
            return np.asarray(guess, dtype=float), False
        ci = np.round(pos - off).astype(int)
        win = np.lib.stride_tricks.sliding_window_view(_window(pyr_b[lvl], ci[0], ci[1], P + S),
                                                       (2 * P + 1, 2 * P + 1))
        wz = win - win.mean(axis=(2, 3), keepdims=True)
        den = np.sqrt((wz * wz).sum(axis=(2, 3))) * tn
        ncc = np.where(den > 1e-9, (wz * t).sum(axis=(2, 3)) / np.maximum(den, 1e-9), -1.0)
        i, k = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
        dr = float(i - S) + (_parabola(ncc[i - 1, k], ncc[i, k], ncc[i + 1, k]) if 0 < i < 2 * S else 0.0)
        dc = float(k - S) + (_parabola(ncc[i, k - 1], ncc[i, k], ncc[i, k + 1]) if 0 < k < 2 * S else 0.0)
        best = ci + np.array([dr, dc]) + off
        score = float(ncc[i, k])
        pos = best if lvl == 0 else _to_level(_from_level(best, lvl), lvl - 1)
    return pos, score >= TRACK_MIN_NCC


def _lk_track(cv2, ga, pa, gb):
    """(position, visible) in frame b of the point pa of frame a by cv2 pyramidal Lucas-Kanade; visible when the
    forward-backward error is <= TRACK_FB_PX."""
    prm = dict(winSize=(2 * TRACK_PATCH + 1, 2 * TRACK_PATCH + 1), maxLevel=TRACK_LEVELS,
               criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p = np.array([[[pa[1], pa[0]]]], dtype=np.float32)
    q, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, **prm)
    if q is None or st is None or not int(st.reshape(-1)[0]):
        return np.asarray(pa, dtype=float), False
    back, st2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, q, None, **prm)
    if back is None or st2 is None or not int(st2.reshape(-1)[0]):
        return np.asarray(pa, dtype=float), False
    fb = float(np.hypot(*(back.reshape(2) - p.reshape(2))))
    pos = np.array([float(q.reshape(2)[1]), float(q.reshape(2)[0])])
    H, W = ga.shape[:2]
    inside = -0.5 <= pos[0] <= H - 0.5 and -0.5 <= pos[1] <= W - 0.5
    return (pos, True) if fb <= TRACK_FB_PX and inside else (np.asarray(pa, dtype=float), False)


def local_track(frames, points, stride=1, method="ncc"):
    """Local point tracks (no server) in the shape of v5's track_points result (source "local_<method>"). Each point is
    tracked forward and backward from its query frame on the frames 0, stride, 2 stride, ..., the last frame and the
    query frames, and linearly interpolated in between. "ncc": the query frame's patch searched coarse to fine around
    the last visible position (a point found again after an occlusion is visible again); "lk": cv2 pyramidal
    Lucas-Kanade from the last visible position with a forward-backward check. A point that is not visible keeps its
    last visible position."""
    seq, pts, stride = _track_check(frames, points, stride)
    cv2 = _cv2() if method == "lk" else None
    if method == "lk" and cv2 is None:
        raise SkillError("track_points: method 'lk' needs cv2, which is not installed here")
    if method not in ("lk", "ncc"):
        raise ValueError("track_points: the local method is 'lk' or 'ncc'")
    grays = [_gray(f) for f in seq]
    if method == "lk":
        grays = [np.ascontiguousarray(np.clip(g, 0, 255).astype(np.uint8)) for g in grays]
    pyr = {}

    def pyramid(f):
        if f not in pyr:
            pyr[f] = _pyramid(grays[f])
        return pyr[f]

    T, N = len(seq), len(pts)
    keys = sorted(set(range(0, T, stride)) | {T - 1} | {int(q[0]) for q in pts})
    rc, vis = np.zeros((T, N, 2)), np.zeros((T, N), dtype=bool)
    for j, q in enumerate(pts):
        f0, p0 = int(q[0]), np.array(q[1:], dtype=float)
        got = {f0: (p0, True)}
        for fwd in (True, False):
            anchor_f, anchor_p = f0, p0
            for f in ([k for k in keys if k > f0] if fwd else [k for k in reversed(keys) if k < f0]):
                if method == "ncc":
                    pos, ok = _ncc_track(pyramid(f0), p0, pyramid(f), anchor_p)
                else:
                    pos, ok = _lk_track(cv2, grays[anchor_f], anchor_p, grays[f])
                if ok:
                    anchor_f, anchor_p = f, pos
                got[f] = (pos if ok else anchor_p, ok)
        kf = sorted(got)
        for t in range(T):
            if t in got:
                rc[t, j], vis[t, j] = got[t][0], got[t][1]
                continue
            a = max(k for k in kf if k < t)
            b = min(k for k in kf if k > t)
            w = (t - a) / float(b - a)
            rc[t, j] = (1.0 - w) * got[a][0] + w * got[b][0]
            vis[t, j] = got[a][1] and got[b][1]
    return _track_result(rc, vis, pts, f"local_{method}")


# ---- the episode's memories (events + beliefs): one per episode in this process ----
_EPISODE = {"events": None, "belief": None, "instruction": None, "s0": None, "max_step": None}


def _episode(obs):
    """The current episode's memories. A new episode (fresh memories) when the instruction changed, or when the env
    step went back to (or before) the first step this episode was seen at; a stale observation from later in the same
    episode (a step below the highest seen but after the start) changes nothing."""
    step = obs.get("env_step") if isinstance(obs, dict) else None
    step = int(step) if isinstance(step, (int, float)) and not isinstance(step, bool) else None
    instr = obs.get("instruction") if isinstance(obs, dict) else None
    e = _EPISODE
    new = e["events"] is None or instr != e["instruction"]
    if not new and step is not None and e["max_step"] is not None and step < e["max_step"] and \
            (e["s0"] is None or step <= e["s0"]):
        new = True
    if new:
        e.update(events=EventMemory(), belief=BeliefMap(), instruction=instr, s0=step, max_step=step)
    elif step is not None:
        e["s0"] = step if e["s0"] is None else e["s0"]
        e["max_step"] = step if e["max_step"] is None else max(e["max_step"], step)
    e["belief"].note_step(step)
    return e


def observe(outcome, obs, vision=None, prev_obs=None):
    """Feeds one executed action (its keyframes, then the new observation) into the episode's EventMemory with the
    robot's motion mask; the REPL hooks call it after every action, whoever chose it. Returns the memory."""
    cls = RCCtx if isinstance(obs, dict) and "cameras" in obs and "tcp" in obs else RDCtx
    c = cls(obs, vision, feed=False)
    cam = c.scene_camera()
    mask = c.motion_mask(cam, outcome, prev_obs)
    c.events.feed_outcome(outcome, cam, mask)
    c.events.feed_obs(obs, cam, mask)
    return c.events


def episode_events(obs):
    """The episode's EventMemory (a new one with each new episode in this process; see _episode)."""
    return _episode(obs)["events"]


def episode_belief(obs):
    """The episode's BeliefMap (a new one with each new episode in this process, together with the EventMemory)."""
    return _episode(obs)["belief"]


def _tb_text(error, limit=RESULT_MAX):
    text = "".join(traceback.format_exception(type(error), error, error.__traceback__)[-6:])
    return text if len(text) <= limit else "..." + text[-limit:]


class SkillPlan:
    """An interactive skill call as a plan for the REPL's run(plan): next_action(outcome, obs, vision) -> action or None.
    After it returns None: status "done" (result = the skill's return value) or "error" (result = the traceback)."""

    def __init__(self, fn, args, kwargs, make_ctx=None):
        if not callable(fn):
            raise TypeError("agent_skill: fn must be callable")
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.make_ctx = make_ctx or ctx_now
        self.gen = self.ctx = None
        self.status, self.result, self.actions = None, None, 0

    def _finish(self, status, result):
        self.status, self.result, self.gen = status, result, None
        return None

    def next_action(self, outcome, obs, vision):
        if self.status is not None:
            return None
        try:
            if self.ctx is None:
                self.ctx = self.make_ctx(obs, vision)
                got = self.fn(self.ctx, *self.args, **self.kwargs)
                if not hasattr(got, "send"):
                    return self._finish("done", got)     # a plain function: no actions
                self.gen = got
                action = self.gen.send(None)
            else:
                self.ctx._update(outcome, obs, vision)
                action = self.gen.send(outcome)
        except StopIteration as stop:
            return self._finish("done", stop.value)
        except Exception as error:   # noqa: BLE001 - the skill's own error: reported through plan.result
            return self._finish("error", _tb_text(error))
        if not isinstance(action, dict) or "control" not in action:
            if self.gen is not None:
                self.gen.close()
            return self._finish("error", f"the skill yielded {action!r}"[:300] + "; yield only through ctx.act()")
        self.actions += 1
        return action


def agent_skill(fn, *args, **kwargs):
    """run(shared.agent_skill(fn, ...)) in a REPL cell runs the interactive skill fn(ctx, ...)."""
    return SkillPlan(fn, args, kwargs)


class SkillProgram:
    """A Program (the X3 / e8 protocol: set_task, get_action, update_step) whose behavior is an interactive skill:
    subclass it and define main(self, ctx) as a generator. Runs in the offline tier (zero cloud calls), the online tier
    and as the REPL's evolved program (run_evolved_steps; `stage` follows ctx's current stage label, so
    stop_on_phase stops at stage transitions). After main returns, get_action returns ctx.finish_action(); an exception
    in main is raised from get_action with the skill's traceback (a program error the traces show)."""
    done = False
    stage = "main"
    ctx_factory = None          # None: ctx_now (the selftests pass their mock world)

    def set_task(self, instruction, obs, vision):
        self.instruction, self._obs, self._vision, self._out = instruction, obs, vision, None
        self.plan = SkillPlan(lambda ctx: self.main(ctx), (), {}, make_ctx=self.ctx_factory)
        self.done, self.stage, self.result = False, "main", None

    def update_step(self, outcome, obs, vision):
        self._out, self._obs, self._vision = outcome, obs, vision

    def get_action(self):
        if not self.done:
            a = self.plan.next_action(self._out, self._obs, self._vision)
            ctx = self.plan.ctx
            if a is not None:
                st = getattr(ctx, "_stage", None)
                self.stage = st["label"] if st else "main"
                return a
            self.done, self.result = True, self.plan.result
            self.stage = f"main {self.plan.status}"
            if self.plan.status == "error":
                raise RuntimeError("SkillProgram.main failed:\n" + str(self.plan.result))
        ctx = self.plan.ctx if self.plan.ctx is not None else ctx_now(self._obs, self._vision)
        return ctx.finish_action()

    def main(self, ctx):
        raise NotImplementedError("define main(self, ctx) as a generator")
        yield


def drive(plan, execute, obs, vision, max_actions=MAX_SKILL_ACTIONS):
    """Runs a plan with a blocking execute(action) -> (outcome, obs, vision) (the RoboCasa style, and the selftests'
    and mocks'). Returns {"status", "result", "actions"}."""
    out, n = None, 0
    while n < max_actions:
        a = plan.next_action(out, obs, vision)
        if a is None:
            break
        out, obs, vision = execute(a)
        n += 1
    return {"status": plan.status, "result": plan.result, "actions": n}


# ---- the mock world (validation dry runs; v7_selftest) ----
class _MockVision:
    """Every vision call answers "nothing found" (empty list / None), so a dry run exercises a skill's control flow and
    its handling of a miss, never a real perception result."""

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args, **kwargs):
            return [] if name.startswith(("detect", "track")) else None
        return call


def mock_camera(eye, target, f=300.0, hw=(240, 320)):
    T_w_cam = geo.look_at(eye, target)
    return {"K": [[f, 0.0, hw[1] / 2.0], [0.0, f, hw[0] / 2.0], [0.0, 0.0, 1.0]],
            "T_w2c": np.linalg.inv(T_w_cam).tolist(), "convention": "opencv"}


class MockCtx(Ctx):
    """A frictionless point end effector per arm that reaches every commanded position, a fixed overview camera and an
    eye-in-hand camera looking along -z from 0.1 m above the end effector. kind "rd" or "rc" picks the action
    vocabulary; every action is checked for its control and fields."""
    state_keys = ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg")
    CONTROLS = {"rd": {"move", "hold", "policy"}, "rc": {"move", "pick", "place", "push", "gripper", "hold", "policy",
                                                         "done"}}

    def __init__(self, kind="rd", hw=(240, 320), instruction="mock task"):
        self.kind, self.hw, self.mock_instruction = kind, hw, str(instruction)
        self.arms = ("left", "right") if kind == "rd" else ("arm",)
        self.state = {a: {"x": 0.3, "y": 0.2 * (i - 0.5), "z": 0.3, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0,
                          "gripper": 1.0} for i, a in enumerate(self.arms)}
        self.steps_left, self.executed = 600, []
        super().__init__(self._make_obs(), _MockVision())

    def _make_obs(self):
        imgs = {n: np.zeros((self.hw[0], self.hw[1], 3), dtype=np.uint8) for n in self.cameras()}
        return {"instruction": self.mock_instruction, "images": imgs, "remaining_steps": self.steps_left,
                "env_step": 600 - self.steps_left, **{a: dict(s) for a, s in self.state.items()}}

    def cameras(self):
        return ["overview"] + [f"{a}_wrist" for a in self.arms]

    def camera(self, name):
        if name == "overview":
            return mock_camera([0.0, -0.6, 0.8], [0.3, 0.0, 0.0], hw=self.hw)
        return self.camera_for_state(name, self.state[name[:-len("_wrist")]])

    def camera_for_state(self, name, state, arm=None):
        R = geo._rotate(np.array([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0], math.radians(float(state.get("yaw_deg", 0.0))))
        eye = np.array([state["x"], state["y"], state["z"]]) + 0.1 * np.array([0.0, 0.0, 1.0])
        look = eye + np.array([0.0, 0.0, -1.0]) + 1e-3 * R
        pitch, roll = math.radians(float(state.get("pitch_deg", 0.0))), math.radians(float(state.get("roll_deg", 0.0)))
        look = eye + geo._rotate(geo._rotate(look - eye, [0.0, 1.0, 0.0], pitch), [1.0, 0.0, 0.0], roll)
        return mock_camera(eye, look, hw=self.hw)

    def image(self, name):
        return self._obs["images"][name]

    def depth(self, name):
        return np.full(self.hw, np.nan)

    def ee_state(self, arm=None):
        return self.state[arm or self.arms[0]]

    def wrist_camera(self, arm=None):
        return f"{arm or self.arms[0]}_wrist"

    def move_ee(self, xyz, arm=None, **extra):
        arm = arm or self.default_arm(xyz)
        if self.kind == "rc":
            a = {"control": "move", "xyz": _f3(xyz)}
        else:
            a = {"control": "move", "targets": {f"{arm}_x": float(xyz[0]), f"{arm}_y": float(xyz[1]),
                                                f"{arm}_z": float(xyz[2])}}
        return (yield from self.act(a))

    def _pose_action(self, x, arm):
        if self.kind == "rc":
            return {"control": "move", "xyz": _f3(x[:3]), "pitch_deg": float(x[3]), "roll_deg": float(x[4]),
                    "yaw_deg": float(x[5])}
        return {"control": "move", "targets": {f"{arm}_{k}": float(v) for k, v in zip(self.state_keys, x)}}

    def _policy_action(self, steps, instruction=None):
        a = {"control": "policy", "steps": steps}
        if self.kind == "rc":
            a["instruction"] = str(instruction or self.instruction)[:200]
        elif instruction:
            a["note"] = f"subtask: {instruction}"
        return a

    def finish_action(self):
        return {"control": "done"} if self.kind == "rc" else {"control": "hold", "steps": 250}

    def execute(self, action):
        """The mock world's step: (outcome, obs, vision)."""
        ctl = action.get("control")
        if ctl not in self.CONTROLS[self.kind]:
            raise ValueError(f"mock: control {ctl!r} is not one of {sorted(self.CONTROLS[self.kind])}")
        steps = 1
        if ctl == "move" and self.kind == "rd":
            for k, v in action["targets"].items():
                arm, key = k.split("_", 1)
                if arm not in self.state or key not in self.state[arm]:
                    raise ValueError(f"mock: unknown target {k!r}")
                self.state[arm][key] = float(v)
            steps = 20
        elif ctl in ("move", "pick", "place") and self.kind == "rc":
            st = self.state["arm"]
            st.update(x=float(action["xyz"][0]), y=float(action["xyz"][1]), z=float(action["xyz"][2]))
            for k in ("pitch_deg", "roll_deg", "yaw_deg"):
                if k in action:
                    st[k] = float(action[k])
            steps = 20
        elif ctl in ("hold", "policy"):
            steps = int(action["steps"])
        self.steps_left = max(0, self.steps_left - steps)
        self.executed.append(action)
        outcome = {"status": "done", "executed_steps": steps, "arrival_error": 0.0, "contact_stall": False}
        obs = self._make_obs()
        return outcome, obs, self.vision

    def _update(self, outcome, obs, vision):
        Ctx._update(self, outcome, obs, vision)
