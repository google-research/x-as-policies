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
"""Wire formats of a two-arm YAM robot stack, client side. Two transports, nothing else:

  1. a localhost ZMQ REQ/REP hardware bridge: info / observation / led_observation / state / command / hold, Python
     objects pickled by pyzmq's send_pyobj. pickle is only safe between processes you run yourself, which is why the
     client refuses any endpoint that is not tcp://127.0.0.1:<port>;
  2. an OpenPI WebSocket policy server: msgpack-numpy frames, the server's metadata first, then one {"images",
     "state", "prompt"} request per {"actions": float32[30, 14]} reply.

This module implements those two formats and the numeric safety rules of the stack (finite values, exact shapes,
gripper saturation to [0, 1], arm joints never clipped, joint limits, the 1.0 rad target-to-current bound). It holds
no policy, memory, controller or guard logic, and it ships no server: the bridge and the policy server are the lab's.

Server identity pin. A run names a profile (profiles.py: a JSON file with the release, checkpoint, normalization hash
and prompts your server must report). check_metadata refuses a server whose metadata differs, so policy code written
for one checkpoint can never drive another by mistake. No profile of any lab ships with this package.

numpy and the standard library at import; pyzmq when a BridgeRobot is built; websockets and msgpack (or
openpi_client's msgpack_numpy) when a PolicyClient is built.
"""
import importlib
import os
import time

import numpy as np

HORIZON, DIM, HZ, EXECUTE = 30, 14, 30, 30
STATE_ORDER = "left6,left_grip,right6,right_grip"
GRIPPERS = (6, 13)
MAX_DELTA = 1.0                 # rad: the bound between a target and the measured state
WATCHDOG_S = 1.0                # the bridge holds the measured pose after this long without a command
BRIDGE_DEFAULT = "tcp://127.0.0.1:6001"
BRIDGE_LOCAL = "tcp://127.0.0.1:"
BRIDGE_TIMEOUT_MS = 3000
IMAGE_SHAPE = (480, 640, 3)
CAMERAS = (("top", "cam_high"), ("left_wrist", "cam_left_wrist"), ("right_wrist", "cam_right_wrist"))
OPEN_TIMEOUT_S, CLOSE_TIMEOUT_S, HANDSHAKE_S, INFER_S = 10, 2, 30, 180
IMAGE_SIZE = "224 letterbox (resize_with_pad)"

COMMON_METADATA = {"action_horizon": HORIZON, "control_hz": HZ, "execute_per_chunk": EXECUTE,
                   "state_order": STATE_ORDER, "adapt_to_pi": False}


class WireError(RuntimeError):
    """A transport failure or a reply that breaks the wire contract."""


class BridgeTimeout(WireError):
    pass


class PolicyGateClosed(WireError):
    """An inference was requested from a policy that must not be called (--no-policy, --memory-removed)."""


# ---------------------------------------------------------------- numeric rules
def numeric(value, shape, name):
    """value as float32 of exactly shape, or ValueError: numeric dtype, every entry finite (also after the cast)."""
    a = np.asarray(value)
    if a.shape != tuple(shape) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite numeric {tuple(shape)}; got {a.shape}, {a.dtype}")
    with np.errstate(over="ignore"):
        a = a.astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} overflows float32")
    return a


def check_actions(value):
    """The whole (30, 14) reply, validated before any part of it can reach a robot."""
    return numeric(value, (HORIZON, DIM), "actions")


def hardware_target(value):
    """One 14-D absolute target with both grippers saturated to [0, 1]; arm joints are never clipped."""
    a = numeric(value, (DIM,), "target").copy()
    a[list(GRIPPERS)] = np.clip(a[list(GRIPPERS)], 0.0, 1.0)
    return a


def check_image(image, name):
    im = np.asarray(image)
    if im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3 or min(im.shape[:2]) < 1:
        raise ValueError(f"{name} must be uint8 HxWx3 RGB; got {im.dtype} {im.shape}")
    return im


def check_raw_obs(raw, lab_shape=True):
    """A bridge observation {top, left_wrist, right_wrist, state[14]} checked (lab_shape: 480x640x3 images)."""
    if not isinstance(raw, dict):
        raise ValueError("observation must be a dict")
    out = dict(raw)
    for src, _ in CAMERAS:
        im = check_image(raw.get(src), src)
        if lab_shape and im.shape != IMAGE_SHAPE:
            raise ValueError(f"{src} must be {IMAGE_SHAPE}; got {im.shape}")
        out[src] = im
    out["state"] = numeric(raw.get("state"), (DIM,), "state")
    return out


def pack_observation(raw, prompt, valid_prompts=None):
    """The policy request of one observation: images transposed to uint8[3, H, W] under the cam_* names, float32[14]
    state, the prompt (a non-empty str; one of valid_prompts when given)."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonempty text")
    if valid_prompts is not None and prompt not in valid_prompts:
        raise ValueError(f"prompt {prompt!r} is not one of the server's prompts")
    images = {}
    for src, dst in CAMERAS:
        images[dst] = np.ascontiguousarray(check_image(raw[src], src).transpose(2, 0, 1))
    return {"images": images, "state": numeric(raw["state"], (DIM,), "state"), "prompt": prompt}


def check_metadata(meta, profile=None):
    """The server's prompts (a list of distinct non-empty str) after the handshake check, or ValueError: the common
    contract (30-step chunks at 30 Hz, 30 executed per chunk, the state order, adapt_to_pi False) always; with a
    profile (the "metadata" dict of profiles.load_profile) also every key it pins (release, checkpoint,
    normalization hash, prompts...)."""
    if not isinstance(meta, dict):
        raise ValueError("server metadata must be a dict")
    expected = dict(COMMON_METADATA)
    if profile is not None:
        if not isinstance(profile, dict) or not profile:
            raise ValueError("profile must be the non-empty metadata dict of a profile file")
        expected.update(profile)
    for key, want in expected.items():
        got = meta.get(key)
        if isinstance(want, list):
            got = list(got) if isinstance(got, (list, tuple)) else got
        if got != want or (isinstance(want, bool) and type(got) is not bool):
            raise ValueError(f"server {key} mismatch: expected {want!r}, got {meta.get(key)!r}")
    prompts = meta.get("prompts")
    if (not isinstance(prompts, (list, tuple)) or not prompts or len(set(prompts)) != len(prompts)
            or not all(isinstance(p, str) and p.strip() for p in prompts)):
        raise ValueError("server prompts must be a non-empty list of distinct non-empty strings")
    return list(prompts)


def check_limits(lower, upper):
    lo, up = numeric(lower, (DIM,), "lower limits"), numeric(upper, (DIM,), "upper limits")
    if np.any(lo >= up):
        raise ValueError("lower limits must be below upper limits")
    return lo, up


def check_target(target, lower, upper):
    """target saturated (hardware_target) and inside [lower, upper], or ValueError; nothing is clipped to a limit."""
    a = hardware_target(target)
    if np.any(a < lower) or np.any(a > upper):
        bad = [int(i) for i in np.flatnonzero((a < lower) | (a > upper))]
        raise ValueError(f"target outside the joint/gripper limits at indices {bad}; no clipping applied")
    return a


def check_chunk(actions, state, lower, upper, max_delta=MAX_DELTA, execute=EXECUTE):
    """The targets of one reply that may be sent, float32 (execute, 14): the ENTIRE (30, 14) reply is finite and inside
    the limits after gripper saturation; the first target is within max_delta of the measured state and every later
    one within max_delta of its predecessor (the bridge re-checks each target against the encoders when it is sent).
    ValueError otherwise: no part of a rejected reply is sent."""
    chunk = check_actions(actions)
    state = numeric(state, (DIM,), "state")
    if type(execute) is not int or not 1 <= execute <= HORIZON:
        raise ValueError("execute must be 1..30")
    targets = np.stack([check_target(a, lower, upper) for a in chunk])
    jump = float(np.max(np.abs(targets[0] - state)))
    if jump > max_delta:
        raise ValueError(f"first target is {jump:.3f} from the measured state (limit {max_delta}); reset pose, do "
                         "not force execution")
    if len(targets) > 1:
        step = float(np.max(np.abs(np.diff(targets, axis=0))))
        if step > max_delta:
            raise ValueError(f"consecutive targets differ by {step:.3f} (limit {max_delta})")
    return targets[:execute]


# ---------------------------------------------------------------- hardware bridge
class BridgeRobot:
    """Bounded localhost client of the hardware bridge, with the adapter methods the runner uses (get_obs,
    validate_action, send_action, stop) plus hold / get_state / get_top. One REQ socket per request, so a timeout
    never leaves a socket in a broken send/receive state. Any request the bridge rejects makes the bridge hold."""

    def __init__(self, endpoint=BRIDGE_DEFAULT, timeout_ms=BRIDGE_TIMEOUT_MS):
        if not isinstance(endpoint, str) or not endpoint.startswith(BRIDGE_LOCAL):
            raise ValueError("hardware bridge must stay on localhost (tcp://127.0.0.1:<port>)")
        import zmq
        self.zmq, self.endpoint, self.timeout_ms = zmq, endpoint, int(timeout_ms)
        self.context = zmq.Context()
        self.closed = False
        self._command_uncertain = False
        self.requests = {}
        try:
            self.info = self._rpc("info")
            if not isinstance(self.info, dict) or self.info.get("state_order") != STATE_ORDER:
                raise WireError("hardware state order mismatch")
            self.lower, self.upper = check_limits(self.info["lower"], self.info["upper"])
            self.max_delta = float(self.info.get("max_delta", MAX_DELTA))
            if not 0.0 < self.max_delta <= MAX_DELTA or int(self.info.get("hz", HZ)) != HZ:
                raise WireError(f"bridge max_delta {self.info.get('max_delta')!r} / hz {self.info.get('hz')!r} "
                                f"outside the wire contract ({MAX_DELTA}, {HZ})")
        except BaseException:
            self.context.term()
            self.closed = True
            raise
        # a bridge announces its extra read-only methods; an unknown method would make the bridge hold
        self.extended = self.info.get("feedback_protocol_codex") == 1

    def _rpc(self, method, **args):
        if self.closed:
            raise WireError("robot connection is closed")
        zmq = self.zmq
        sock = self.context.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        sock.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        sock.connect(self.endpoint)
        self.requests[method] = self.requests.get(method, 0) + 1
        try:
            sock.send_pyobj(dict(method=method, **args))
            reply = sock.recv_pyobj()
        except zmq.Again as exc:
            raise BridgeTimeout(f"hardware bridge {method}: no reply within {self.timeout_ms} ms") from exc
        finally:
            sock.close()
        if not isinstance(reply, dict) or "ok" not in reply:
            raise WireError(f"hardware bridge {method}: malformed reply")
        if not reply["ok"]:
            raise WireError(f"hardware bridge {method}: {reply.get('error')}")
        return reply.get("value")

    def get_obs(self):
        return check_raw_obs(self._rpc("observation"))

    def get_top(self):
        """{top, state, top_frame_id?}: the top camera and encoders only when the bridge has led_observation,
        otherwise a full observation."""
        if not self.extended:
            return self.get_obs()
        raw = self._rpc("led_observation")
        out = dict(raw)
        out["top"] = check_image(raw.get("top"), "top")
        out["state"] = numeric(raw.get("state"), (DIM,), "state")
        return out

    def get_state(self):
        """Measured encoders float32[14] (the bridge's cheap state call when it has one)."""
        if self.extended:
            return numeric(self._rpc("state"), (DIM,), "state")
        return self.get_obs()["state"]

    def validate_action(self, action):
        check_target(action, self.lower, self.upper)
        return True

    @property
    def command_uncertain(self):
        """True after a motion `command` timed out without a reply; cleared only when `hold()` succeeds."""
        return self._command_uncertain

    def send_action(self, action):
        if self._command_uncertain:
            raise WireError("previous motion command timed out; call hold() before sending new targets")
        target = check_target(action, self.lower, self.upper)
        try:
            return self._rpc("command", target=target)
        except BridgeTimeout:
            self._command_uncertain = True
            raise

    def hold(self):
        """Hold the measured pose; sensors stay available and a confirmed hold clears command_uncertain."""
        reply = self._rpc("hold")
        self._command_uncertain = False
        return reply

    def stop(self):
        if self.closed:
            return
        try:
            self.hold()
        finally:
            self.context.term()
            self.closed = True


BRIDGE_ENV = "XHARNESS_YAM_BRIDGE"
DEFAULT_ADAPTER = "x_harness.benchmarks.real_yam.wire:create_robot"


def create_robot():
    """The default adapter factory; XHARNESS_YAM_BRIDGE overrides the endpoint (still localhost only)."""
    return BridgeRobot(os.environ.get(BRIDGE_ENV) or BRIDGE_DEFAULT)


def load_robot(spec):
    """The robot of an adapter spec "module:factory": any object with get_obs, validate_action, send_action, stop
    and lower / upper limits (a lab's own adapter fits)."""
    if not isinstance(spec, str) or spec.count(":") != 1:
        raise ValueError("adapter must be module:factory")
    module, factory = spec.split(":")
    robot = getattr(importlib.import_module(module), factory)()
    for method in ("get_obs", "validate_action", "send_action", "stop"):
        if not callable(getattr(robot, method, None)):
            raise ValueError(f"robot adapter is missing {method}()")
    for name in ("lower", "upper"):
        if getattr(robot, name, None) is None:
            raise ValueError(f"robot adapter is missing {name} limits")
    return robot


# ---------------------------------------------------------------- policy server
def _codec():
    """(packb, unpackb) of the OpenPI msgpack-numpy wire format: openpi_client's own when installed, otherwise the
    same format built on msgpack here (tests check the two against each other)."""
    try:
        from openpi_client import msgpack_numpy as mn
        return mn.packb, mn.unpackb
    except ImportError:
        return local_packb, local_unpackb


def _pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def local_packb(obj):
    import msgpack
    return msgpack.packb(obj, default=_pack_array)


def local_unpackb(data):
    import msgpack
    return msgpack.unpackb(data, object_hook=_unpack_array)


class PolicyClient:
    """OpenPI WebSocket client with finite deadlines: 10 s to connect, 30 s for the server's metadata, 180 s per
    inference (the first call may include JAX compilation). infer_calls counts requests actually sent."""

    def __init__(self, host="localhost", port=8000, open_timeout=OPEN_TIMEOUT_S, handshake_timeout=HANDSHAKE_S,
                 infer_timeout=INFER_S):
        from websockets.sync.client import connect
        self.uri = host if host.startswith("ws") else f"ws://{host}"
        if port is not None:
            self.uri += f":{int(port)}"
        self.packb, self.unpackb = _codec()
        self.infer_timeout = infer_timeout
        self.infer_calls = 0
        self.infer_seconds = []
        self.closed = False
        self._conn = connect(self.uri, compression=None, max_size=None, open_timeout=open_timeout,
                             close_timeout=CLOSE_TIMEOUT_S)
        self._ws = None
        try:
            self._ws = self._conn.__enter__()
            first = self._ws.recv(timeout=handshake_timeout)
            if isinstance(first, str):
                raise WireError(f"policy server sent text instead of metadata: {first[:200]}")
            self._metadata = self.unpackb(first)
        except BaseException:
            self.close()
            raise

    def get_server_metadata(self):
        return self._metadata

    def infer(self, obs):
        self.infer_calls += 1
        t0 = time.monotonic()
        self._ws.send(self.packb(obs))
        reply = self._ws.recv(timeout=self.infer_timeout)
        self.infer_seconds.append(time.monotonic() - t0)
        if isinstance(reply, str):
            raise WireError(f"error in inference server:\n{reply}")
        return self.unpackb(reply)

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                if self._conn is not None:
                    self._conn.__exit__(None, None, None)
                elif self._ws is not None:
                    self._ws.close()
            finally:
                self._conn, self._ws = None, None


class ClosedPolicy:
    """The policy of a run that must issue no inference (--no-policy, --memory-removed): metadata from a profile's
    metadata dict (or given prompts), infer refuses and counts the refusal; infer_calls stays 0 by construction."""

    def __init__(self, profile=None, prompts=None, reason="no policy"):
        meta = dict(COMMON_METADATA)
        if profile is not None:
            meta.update(profile)
        if prompts is not None:
            meta["prompts"] = list(prompts)
        self._metadata, self.reason = meta, reason
        self.infer_calls = 0
        self.refused = 0
        self.infer_seconds = []

    def get_server_metadata(self):
        return self._metadata

    def infer(self, obs):
        self.refused += 1
        raise PolicyGateClosed(f"policy inference is closed in this run ({self.reason})")

    def close(self):
        pass
