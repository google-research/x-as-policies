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
"""Real YAM, client side: the numeric safety rules, the server identity pin, the action contract, and the live and
replay environments with in-process stand-ins for the robot and the policy server (no hardware, no network)."""
import json

import numpy as np
import pytest

from x_harness.benchmarks.real_yam import contract as C
from x_harness.benchmarks.real_yam import env as E
from x_harness.benchmarks.real_yam import profiles as P
from x_harness.benchmarks.real_yam import wire as W
from x_harness.core.errors import ProgramError

PROMPTS = ["wait; target bin is left", "open left bin", "open right bin"]
LOWER = np.array([-3.0] * 6 + [0.0] + [-3.0] * 6 + [0.0], np.float32)
UPPER = np.array([3.0] * 6 + [1.0] + [3.0] * 6 + [1.0], np.float32)


def image(value=90, h=48, w=64):
    return np.full((h, w, 3), value, np.uint8)


class FakeRobot:
    """The adapter interface the env uses: sensors, a limit check, commands, hold / stop."""

    def __init__(self):
        self.lower, self.upper, self.max_delta = LOWER, UPPER, 1.0
        self.state = np.zeros(14, np.float32)
        self.sent, self.holds, self.stopped, self.reads = [], 0, False, 0

    def get_obs(self):
        self.reads += 1
        return {"top": image(h=480, w=640), "left_wrist": image(h=480, w=640), "right_wrist": image(h=480, w=640),
                "state": self.state.copy()}

    def validate_action(self, action):
        return True

    def send_action(self, action):
        self.sent.append(np.asarray(action).copy())
        self.state = np.asarray(action, np.float32).copy()
        return {"max_delta": 0.01}

    def hold(self):
        self.holds += 1

    def stop(self):
        self.stopped = True


class FakePolicy:
    def __init__(self, step=0.01, spoil=None):
        self.step, self.spoil, self.infer_calls, self.requests = step, spoil, 0, []

    def infer(self, request):
        self.infer_calls += 1
        self.requests.append(request)
        ramp = np.arange(1, W.HORIZON + 1, dtype=np.float32)[:, None] * self.step
        actions = request["state"][None] + np.repeat(ramp, W.DIM, axis=1)
        actions[:, list(W.GRIPPERS)] = 0.5
        if self.spoil is not None:
            self.spoil(actions)
        return {"actions": actions}


class Clock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def live(robot, policy, motion=False, gate=None, **kw):
    clock = Clock()
    env = E.YamLiveEnv(robot, policy, PROMPTS, 400, motion=motion, motion_gate=gate, clock=clock, sleep=clock.sleep,
                       passive_prefixes=("wait",), **kw)
    return env, clock


# ---------------------------------------------------------------- numeric rules and the identity pin
def test_a_reply_is_validated_as_a_whole_before_any_target_is_used():
    state = np.zeros(14, np.float32)
    good = np.tile(np.linspace(0.01, 0.3, 30, dtype=np.float32)[:, None], (1, 14))
    good[:, 6] = 1.7                                                # a gripper beyond its range is saturated ...
    targets = W.check_chunk(good, state, LOWER, UPPER, execute=10)
    assert targets.shape == (10, 14) and np.all(targets[:, 6] == 1.0) and targets[9, 0] == good[9, 0]
    late_nan = good.copy()
    late_nan[29, 3] = np.nan                                        # in a row that would never be executed
    with pytest.raises(ValueError, match="finite"):
        W.check_chunk(late_nan, state, LOWER, UPPER, execute=10)
    beyond = good.copy()
    beyond[20, 2] = 3.5                                             # ... but an arm joint is never clipped
    with pytest.raises(ValueError, match=r"outside the joint/gripper limits at indices \[2\]; no clipping"):
        W.check_chunk(beyond, state, LOWER, UPPER)
    with pytest.raises(ValueError, match="first target is 1.500 from the measured state"):
        W.check_chunk(good + 1.49, state, LOWER, UPPER)
    jump = good.copy()
    jump[15:, 0] += 1.2
    with pytest.raises(ValueError, match="consecutive targets differ"):
        W.check_chunk(jump, state, LOWER, UPPER)
    for bad in (good[:29], good.astype(object), good[:, :13]):
        with pytest.raises(ValueError):
            W.check_chunk(bad, state, LOWER, UPPER)
    with pytest.raises(ValueError, match="execute must be 1..30"):
        W.check_chunk(good, state, LOWER, UPPER, execute=31)


def test_server_identity_pin(tmp_path):
    profile = {"task": "two_bin", "metadata": {"checkpoint": "ckpt_a", "norm_sha256": "abc", "prompts": PROMPTS}}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    loaded = P.load_profile(path)
    assert P.unpinned(loaded) == [] and P.unpinned({"metadata": {"prompts": PROMPTS}}) == ["checkpoint", "norm_sha256"]
    server = dict(W.COMMON_METADATA, **loaded["metadata"], extra="ignored")
    assert W.check_metadata(server, loaded["metadata"]) == PROMPTS
    for key, value, match in (("checkpoint", "ckpt_b", "server checkpoint mismatch"),
                              ("norm_sha256", None, "server norm_sha256 mismatch"),
                              ("prompts", PROMPTS[:2], "server prompts mismatch"),
                              ("control_hz", 50, "server control_hz mismatch"),
                              ("adapt_to_pi", 0, "server adapt_to_pi mismatch")):
        with pytest.raises(ValueError, match=match):
            W.check_metadata(dict(server, **{key: value}), loaded["metadata"])
    assert W.check_metadata(dict(server, checkpoint="anything")) == PROMPTS      # no profile: the wire contract only
    for bad in ({"task": "other", "metadata": {"prompts": PROMPTS}}, {"task": "two_bin"},
                {"task": "two_bin", "metadata": {"prompts": ["a", "a"]}},
                {"task": "two_bin", "metadata": {"prompts": PROMPTS, "control_hz": 10}}):
        with pytest.raises(ValueError):
            P.check_profile(bad)
    closed = W.ClosedPolicy(loaded["metadata"], reason="--memory-removed")
    assert W.check_metadata(closed.get_server_metadata(), loaded["metadata"]) == PROMPTS
    with pytest.raises(W.PolicyGateClosed, match="memory-removed"):
        closed.infer({})
    assert closed.infer_calls == 0 and closed.refused == 1


def test_the_bridge_client_only_talks_to_localhost():
    for endpoint in ("tcp://10.0.0.5:6001", "tcp://example.org:6001", "ipc:///tmp/bridge", None):
        with pytest.raises(ValueError, match="must stay on localhost"):
            W.BridgeRobot(endpoint)
    with pytest.raises(ValueError, match="module:factory"):
        W.load_robot("no_colon")


def test_action_contract_is_prompts_only():
    assert C.validate_action({"control": "policy", "steps": 30, "subgoal": " open left bin "}, PROMPTS) == {
        "control": "policy", "note": "", "steps": 30, "subgoal": "open left bin"}
    assert C.validate_action({"control": "abort", "note": "covers not verified"}, PROMPTS)["control"] == "abort"
    for bad, match in (({"control": "policy", "steps": 5, "subgoal": "open the middle bin"}, "not one of the policy"),
                       ({"control": "policy", "steps": 31, "subgoal": PROMPTS[1]}, "steps must be an int in 1..30"),
                       ({"control": "hold", "steps": True}, "steps must be an int"),
                       ({"control": "move", "xyz": [0, 0, 0]}, "not one of policy / hold / done / abort"),
                       ({"control": "hold", "steps": 3, "target": [0] * 14}, "unknown keys"),
                       ({"control": "done", "note": 3}, "note must be a str"),
                       ([], "not a dict")):
        with pytest.raises(ProgramError, match=match):
            C.validate_action(bad, PROMPTS)
    with pytest.raises(ProgramError, match="not allowed in a masked phase"):
        C.validate_action({"control": "policy", "steps": 5, "subgoal": PROMPTS[1]}, PROMPTS, policy_allowed=False)
    assert C.AUDIT_LIMITS.table_max == 24 and C.MASKED_METHODS == {"reveal_query": 2}


# ---------------------------------------------------------------- the live env
def test_dry_run_is_the_default_and_sends_nothing(tmp_path):
    robot, policy = FakeRobot(), FakePolicy()
    recorder = E.RunRecorder(tmp_path / "run")
    env, _ = live(robot, policy, recorder=recorder)
    out = env.policy("open left bin", 30)
    assert out["status"] == "dry_run" and out["executed_steps"] == 0 and out["chunks"] == 1
    assert robot.sent == [] and env.sent == 0 and policy.infer_calls == 1 and robot.holds == 0
    request = policy.requests[0]
    assert request["prompt"] == "open left bin" and request["images"]["cam_high"].shape == (3, 480, 640)
    env.stop()
    recorder.close()
    assert robot.stopped and (tmp_path / "run" / "chunk_0000.npz").exists()
    with np.load(tmp_path / "run" / "chunk_0000.npz") as z:
        assert z["actions"].shape == (30, 14) and z["executed_targets"].shape == (30, 14)
    with pytest.raises(FileExistsError):
        E.RunRecorder(tmp_path / "run")                             # a run directory is never written into twice


def test_motion_needs_the_operator_and_is_paced_at_30_hz():
    robot, policy, asked = FakeRobot(), FakePolicy(), []
    env, clock = live(robot, policy, motion=True, gate=asked.append)
    out = env.policy("open left bin", 30)
    assert out["status"] == "done" and len(robot.sent) == 30 and asked == ["open left bin"]
    env.policy("open left bin", 10)
    assert asked == ["open left bin"] and policy.infer_calls == 2    # asked once; a second reply after 30 targets
    assert len(clock.sleeps) == 39 and min(clock.sleeps) == pytest.approx(1 / 30)   # every command after the first

    def refuse(prompt):
        raise E.MotionRefused("operator did not type OPEN")
    robot2 = FakeRobot()
    env2, _ = live(robot2, FakePolicy(), motion=True, gate=refuse)
    with pytest.raises(E.MotionRefused):
        env2.policy("open left bin", 30)
    assert robot2.sent == []


def test_a_bad_reply_is_rejected_whole_and_the_robot_holds_on_stop():
    def nan_in_last_row(actions):
        actions[29, 0] = np.nan
    robot = FakeRobot()
    env, _ = live(robot, FakePolicy(spoil=nan_in_last_row), motion=True)
    with pytest.raises(E.ChunkRejected, match="finite"):
        env.policy("open left bin", 5)
    assert robot.sent == []                                         # not even the first, valid target

    class Picky(FakeRobot):
        def validate_action(self, action):
            return False
    picky = Picky()
    env, _ = live(picky, FakePolicy(), motion=True)
    with pytest.raises(E.ChunkRejected, match="robot adapter rejected"):
        env.policy("open left bin", 5)
    env.stop()
    assert picky.sent == [] and picky.stopped
    with pytest.raises(ValueError, match="not one of the server's prompts"):
        env.policy("open the middle bin", 5)
    with pytest.raises(ValueError, match="steps must be 1..30"):
        env.hold(31)


def test_passive_prompts_hold_and_a_prompt_change_drops_the_queue():
    robot, policy = FakeRobot(), FakePolicy()
    env, _ = live(robot, policy, motion=True)
    waited = env.policy("wait; target bin is left", 10)
    assert waited["passive"] and waited["control"] == "policy" and policy.infer_calls == 0 and robot.sent == []
    assert len(waited["frames"]) == 10 and env.passive_steps == 10
    env.policy("open left bin", 12)
    assert len(robot.sent) == 12 and len(env._queue) == 18
    env.policy("open right bin", 5)
    assert env.discarded == 18 and policy.infer_calls == 2 and len(robot.sent) == 17
    env.hold(3)
    assert env.discarded == 18 + 25 and robot.holds == 1 and env.env_step == 30
    obs = env.obs()
    assert obs["valid_prompts"] == PROMPTS and obs["left"]["joints"].shape == (6,) and "depth" not in obs
    with pytest.raises(ValueError):
        obs["images"]["head"][0, 0, 0] = 1                          # a program cannot write into the env's images


# ---------------------------------------------------------------- the replay env
def recording(n=50):
    top = np.stack([image(t) for t in range(n)])
    state = np.tile(np.linspace(0, 0.49, n, dtype=np.float32)[:, None], (1, 14))
    state[:, list(W.GRIPPERS)] = 0.5
    actions = state + 0.01
    actions[:, list(W.GRIPPERS)] = 0.5
    return E.ArrayEpisode(top, top, top, state, actions, meta={"query": "banana"})


def test_replay_shows_the_recording_whatever_the_program_does(tmp_path):
    episode = recording()
    env = E.YamReplayEnv(episode, PROMPTS, policy=FakePolicy(), passive_prefixes=("wait",), policy_frames=True)
    first = env.policy("open left bin", 30)
    assert first["status"] == "done" and [int(f[0, 0, 0]) for f in first["frames"]] == list(range(30))
    assert env.mae and env.mae[0] < env.hold_mae[0]                  # the fake policy beats standing still
    held = env.hold(10)
    assert int(held["frames"][-1][0, 0, 0]) == 39 and env.labels[35] is None and env.controls[35] == "hold"
    last = env.policy("open right bin", 30)
    assert last["status"] == "short" and last["executed_steps"] == 10 and env.exhausted
    assert env.labels[5] == "open left bin" and env.labels[45] == "open right bin"
    path = tmp_path / "episode.npz"
    np.savez(path, top=episode.top, left_wrist=episode.left_wrist, right_wrist=episode.right_wrist,
             state=episode.states, actions=episode.actions, meta_query=json.dumps("banana"))
    loaded = E.ArrayEpisode.load_npz(path)
    assert len(loaded) == 50 and loaded.meta == {"query": "banana"}
    silent = E.YamReplayEnv(loaded, PROMPTS)                         # no policy server at all
    assert silent.policy("open left bin", 20)["chunks"] == 1 and silent.infer_seconds == []
    with pytest.raises(ValueError, match="share their length"):
        E.ArrayEpisode(episode.top[:5], episode.top, episode.top, episode.states)


def test_real_yam_deterministic_imports_and_perception_url_env(monkeypatch):
    from x_harness.benchmarks.real_yam import runtime as RT
    from x_harness.benchmarks.real_yam import vision as V
    from x_harness.program.host import AuditError

    # Real YAM host enforces the deterministic 12-module import allowlist (random is refused)
    bad_src = ("import random\n"
               "class Program:\n"
               "    def set_task(self, instruction, obs, vision): pass\n"
               "    def get_action(self): return {'control': 'done'}\n"
               "    def update_step(self, outcome, obs, vision): pass\n")
    with pytest.raises(AuditError, match="import of 'random'"):
        RT.host(bad_src)

    # YamVision(mode="server", url=None) respects XHARNESS_PERCEPTION_URL before DEFAULT_URL
    monkeypatch.setenv("XHARNESS_PERCEPTION_URL", "http://127.0.0.1:19")
    with pytest.raises(V.VisionError, match="127.0.0.1:19"):
        V.YamVision(mode="server", url=None, timeout=1.0)


def test_create_robot_blank_bridge_env_falls_back_to_default(monkeypatch):
    seen = []

    def fake_bridge(endpoint):
        seen.append(endpoint)
        return ("bridge", endpoint)

    monkeypatch.setenv(W.BRIDGE_ENV, "")
    monkeypatch.setattr(W, "BridgeRobot", fake_bridge)
    assert W.create_robot() == ("bridge", W.BRIDGE_DEFAULT)
    assert seen == [W.BRIDGE_DEFAULT]


def test_policy_client_uses_websocket_context_manager():
    import threading
    from websockets.sync.server import serve as ws_serve

    packb, unpackb = W.local_packb, W.local_unpackb

    def handler(ws):
        ws.send(packb({"checkpoint": "test_ckpt"}))
        req = unpackb(ws.recv())
        ws.send(packb({"actions": np.zeros((2, 14), dtype=np.float32), "echo": req["prompt"]}))

    srv = ws_serve(handler, "127.0.0.1", 0)
    port = srv.socket.getsockname()[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = W.PolicyClient(host="127.0.0.1", port=port)
        try:
            assert client.get_server_metadata() == {"checkpoint": "test_ckpt"}
            reply = client.infer({"prompt": "open left bin"})
            assert reply["echo"] == "open left bin" and reply["actions"].shape == (2, 14)
        finally:
            client.close()
        assert client.closed and client._conn is None and client._ws is None
    finally:
        srv.shutdown()
        t.join(timeout=2)


def test_bridge_robot_command_timeout_sets_uncertain_until_hold_succeeds():
    # Build a BridgeRobot without touching live ZMQ by stubbing _rpc directly
    robot = object.__new__(W.BridgeRobot)
    robot.lower, robot.upper = LOWER, UPPER
    robot.closed = False
    robot._command_uncertain = False
    robot.extended = False
    calls = []
    modes = {"command": "timeout", "observation": "timeout", "hold": "ok"}

    def fake_rpc(method, **args):
        calls.append(method)
        mode = modes.get(method, "ok")
        if mode == "timeout":
            raise W.BridgeTimeout(f"timeout on {method}")
        if method == "observation":
            return {"top": image(h=480, w=640), "left_wrist": image(h=480, w=640), "right_wrist": image(h=480, w=640),
                    "state": np.zeros(14, np.float32)}
        return {"ok": True}

    robot._rpc = fake_rpc

    # 1. Read-only get_obs() timeout must NOT mark command_uncertain
    with pytest.raises(W.BridgeTimeout):
        robot.get_obs()
    assert robot.command_uncertain is False

    # 2. Motion command timeout marks command_uncertain=True
    target = np.zeros(14, np.float32)
    with pytest.raises(W.BridgeTimeout):
        robot.send_action(target)
    assert robot.command_uncertain is True

    # 3. Subsequent send_action() is refused BEFORE sending any ZMQ packet
    before_calls = len(calls)
    with pytest.raises(W.WireError, match="previous motion command timed out"):
        robot.send_action(target)
    assert len(calls) == before_calls and robot.command_uncertain is True

    # 4. Read-only observation and hold() remain allowed; failed hold keeps uncertain=True
    modes["observation"] = "ok"
    assert robot.get_obs()["state"].shape == (14,)
    modes["hold"] = "timeout"
    with pytest.raises(W.BridgeTimeout):
        robot.hold()
    assert robot.command_uncertain is True

    # 5. Confirmed hold() clears command_uncertain and re-enables send_action()
    modes["hold"] = "ok"
    modes["command"] = "ok"
    robot.hold()
    assert robot.command_uncertain is False
    assert robot.send_action(target) == {"ok": True}
