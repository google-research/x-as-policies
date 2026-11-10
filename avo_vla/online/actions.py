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

"""The JSON actions of the e6 action arms and the Hybrid guard (prompts.ACTION_FORMAT), the object-referenced steps
of R2-Online-MOKA (prompts.MOKA_FORMAT), reply parsing, and the compact action and outcome records shown back.

An unusable action raises ValueError with a message for the model; ExecutionAction.validate() has the last word.
"""
import json
import re

from avo_vla.modules.base_tracker import ExecutionAction
from avo_vla.online import prompts as P
from avo_vla.online.scene import rounded

CHUNK_STEPS, MAX_CHUNKS = 16, 8
DEFAULT_BUDGET, MAX_BUDGET = 150, 300  # synthesize_trackers.MAX_PRIMITIVE_BUDGET
MAX_SUBGOAL_CHARS = 500
KEYS = {"policy": {"subgoal", "chunks", "stop_when"},
        "move": {"target", "gripper", "yaw", "step_budget"},
        "press": {"target", "yaw", "step_budget"},
        "pick": {"target", "yaw", "step_budget"},
        "place": {"target", "yaw", "step_budget"},
        "push": {"target", "target_end", "gripper", "yaw", "step_budget"}}
# outcome["execution"] fields left out of what the model is shown: counts, the digest and the planner segments.
DROPPED = ("infer_count", "chunk_lengths", "history_updates", "action_hash", "primitive_segments", "primitive_steps")
JSON_BLOCK = re.compile(r"```(?:json)?[ \t]*\n(.*?)```", re.S)
CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def release():
    """The policy on the subgoal None for one chunk: what an arm does once it has nothing else to do."""
    return ExecutionAction(subgoal_prompt=None, step_budget=CHUNK_STEPS, language_mode="symbolic")


def _int(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}, got {value!r}")
    return value


def _point(value, name):
    if not (isinstance(value, list) and len(value) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)):
        raise ValueError(f"{name} must be a list [x, y, z] of 3 numbers (meters), got {value!r}")
    return [float(v) for v in value]


def _number(value, name):
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number or null, got {value!r}")
    return float(value)


def to_actions(spec):
    """The ExecutionActions of one JSON action: `chunks` policy chunks, or one motion."""
    if not isinstance(spec, dict) or spec.get("tool") not in KEYS:
        raise ValueError(f"an action must be a JSON object whose \"tool\" is one of {sorted(KEYS)}, got {spec!r:.200}")
    tool = spec["tool"]
    extra = set(spec) - KEYS[tool] - {"tool"}
    if extra:
        raise ValueError(f"unknown keys for tool {tool!r}: {sorted(extra)}")
    if tool == "policy":
        subgoal = spec.get("subgoal")
        if subgoal is not None and not isinstance(subgoal, str):
            raise ValueError(f"subgoal must be text or null, got {subgoal!r:.200}")
        if subgoal is not None and len(subgoal) > MAX_SUBGOAL_CHARS:
            raise ValueError(f"subgoal has {len(subgoal)} characters; at most {MAX_SUBGOAL_CHARS}")
        chunks = _int(spec.get("chunks", 1), "chunks", 1, MAX_CHUNKS)
        actions = [ExecutionAction(subgoal_prompt=subgoal, step_budget=CHUNK_STEPS, language_mode="symbolic",
                                   stop_when=spec.get("stop_when")) for _ in range(chunks)]
    else:
        target = spec.get("target")
        target = None if target is None and tool == "move" else _point(target, "target")
        fields = {"control": tool, "target": target, "yaw": _number(spec.get("yaw"), "yaw"),
                  "step_budget": _int(spec.get("step_budget", DEFAULT_BUDGET), "step_budget", 1, MAX_BUDGET)}
        if "gripper" in KEYS[tool]:
            fields["gripper"] = _number(spec.get("gripper"), "gripper")
        if tool == "push":
            fields["target_end"] = _point(spec.get("target_end"), "target_end")
        actions = [ExecutionAction(**fields)]
    for action in actions:
        action.validate()
    return actions


def moka_actions(step, objects, free_place):
    """The ExecutionActions of one MOKA step, from the scene graph shown with the decision."""
    if not isinstance(step, dict) or "op" not in step:
        raise ValueError(f"a step must be a JSON object with an \"op\" key, got {step!r:.200}")
    op, keys = step["op"], set(step) - {"op"}
    if op == "policy":
        return to_actions({"tool": "policy", **{k: v for k, v in step.items() if k != "op"}})
    by_id = {o["id"]: o for o in objects}

    def obj(key):
        value = step.get(key)
        if type(value) is not int or value not in by_id:
            raise ValueError(f"{key} must be the id of an object in the scene graph shown, got {value!r}; ids: {sorted(by_id)}")
        return by_id[value]

    def free():
        if free_place is None:
            raise ValueError("free_place_xyz is None in the scene graph shown")
        return [float(v) for v in free_place]

    def flag(key):
        if step.get(key) is not True:
            raise ValueError(f"{key} must be true")

    allowed = {"pick": ({"object"},), "press": ({"object"},), "place": ({"object"}, {"free"}),
               "push": ({"object", "to_object"}, {"object", "to_free"})}
    if op not in allowed:
        raise ValueError(f"op must be one of {sorted(allowed) + ['policy']}, got {op!r:.100}")
    if keys not in allowed[op]:
        raise ValueError(f"op {op!r} takes the keys {' or '.join(str(sorted(k)) for k in allowed[op])}, got {sorted(keys)}")
    fields = {"control": op, "step_budget": DEFAULT_BUDGET}
    if op == "pick":
        o = obj("object")
        fields.update(target=[float(v) for v in o["xyz"]], yaw=float(o["yaw"]))
    elif op in ("press", "place") and "object" in keys:
        o = obj("object")
        fields["target"] = [float(o["xyz"][0]), float(o["xyz"][1]), float(o["z_top"])]
    elif op == "place":
        flag("free")
        fields["target"] = free()
    else:
        fields["target"] = [float(v) for v in obj("object")["xyz"]]
        if "to_object" in keys:
            fields["target_end"] = [float(v) for v in obj("to_object")["xyz"]]
        else:
            flag("to_free")
            fields["target_end"] = free()
    action = ExecutionAction(**fields)
    action.validate()
    return [action]


def parse_reply(text):
    """The first JSON object of a reply: from a ```json block, else the first decodable one in the text."""
    text = text or ""
    for block in JSON_BLOCK.findall(text):
        try:
            value = json.loads(block)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    decoder, start = json.JSONDecoder(), text.find("{")
    while start >= 0:
        try:
            value = decoder.raw_decode(text, start)[0]
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
        start = text.find("{", start + 1)
    raise ValueError("the reply contains no JSON object")


def extract_code(text):
    """synthesize_trackers.extract_code: the longest ```python block, or None."""
    blocks = CODE_BLOCK.findall(text or "")
    return max(blocks, key=len).strip() + "\n" if blocks else None


def describe(action, program=False):
    """An executed ExecutionAction as shown back: in the JSON action format, or with ExecutionAction's field names
    for a program's action (program=True)."""
    if program:
        out = {"control": action.control}
        for key in ("subgoal_prompt", "step_budget", "target", "target_end", "gripper", "yaw", "stop_when"):
            value = getattr(action, key)
            if value is not None and not (key == "subgoal_prompt" and action.control not in ("policy", "hold")):
                out[key] = value
        return rounded(out)
    if action.control == "policy":
        out = {"tool": "policy", "subgoal": action.subgoal_prompt}
        if action.stop_when is not None:
            out["stop_when"] = action.stop_when
        return rounded(out)
    out = {"tool": action.control}
    for key in ("target", "target_end", "gripper", "yaw", "step_budget"):
        value = getattr(action, key)
        if value is not None:
            out[key] = value
    return rounded(out)


def compact_execution(execution, chars=P.EXECUTION_CHARS):
    """outcome["execution"] without DROPPED, rounded, as JSON of at most `chars` characters."""
    text = P.dumps(rounded({k: v for k, v in (execution or {}).items() if k not in DROPPED}))
    return text if len(text) <= chars else text[:chars - 3] + "..."
