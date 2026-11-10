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

"""Runtime texts and limits of the e6 Track B arms (docs/e6_online_x_as_policy_design.md, protocol e6 registration II).

The task context (the e5 request texts, digests, tool blocks, interpreters) is built once per task by
avo_vla/online/build_context.py from synthesize_trackers.py and read from the context JSON; this module holds only what
the arms add at run time. Templates are filled by fill(), one pass over {name} fields, so literal JSON braces stay.
"""
import json
import re

# Code arms (R1-Ep-Code, R1-Ep-ReKep, R2-REPL-CaPX): corrections after a failed check, per program.
MAX_REPAIRS = 2
REPL_MAX_TURNS, REPL_MAX_ACTIONS = 5, 40
# Action arms: decisions per episode (each with up to MAX_REASKS re-asks after an unusable reply).
R3_MAX_DECISIONS, SKETCH_MAX_ACTIONS = 15, 20
MOKA_MAX_CALLS, MOKA_MAX_STEPS = 5, 3
MAX_REASKS = 2
HYBRID_MAX_CALLS, HYBRID_COOLDOWN, HYBRID_MAX_OVERRIDE = 3, 3, 3
PDDL_MAX_CALLS = 6
MAX_MEMORY, MAX_RESULTS, MAX_QUERIES, MAX_QUERY_CHARS = 2000, 5, 16, 200
MAX_DEMO_FRAMES, MAX_WAYPOINTS, EXECUTION_CHARS = 8, 40, 600
MAX_STEPS = 1300
FIELD = re.compile(r"\{([a-z_]+)\}")


def fill(template, **values):
    """template with each {name} in values replaced, in one pass; every value must be used."""
    used = set()

    def put(match):
        name = match.group(1)
        if name not in values:
            return match.group(0)
        used.add(name)
        return str(values[name])
    text = FIELD.sub(put, template)
    assert used == set(values), sorted(set(values) - used)
    return text


def dumps(value):
    return json.dumps(value, separators=(",", ":"))


# ---- shared observation pieces -------------------------------------------------------------------------------
GRAPH = "vision_tool.get_scene_graph(front_image, front_depth, front_camera_intrinsic, front_camera_extrinsic, {queries}) on {where} returns (numbers rounded):\n{graph}"
DEMO = ("vision_tool.analyze_demo_video(demo_frames, None, front_depth, front_camera_intrinsic, front_camera_extrinsic) on this "
        "episode's demonstration video, with the depth and camera of the first execution step, returns (without the events' "
        "trajectory lists, at most {max_waypoints} waypoints):\n{demo}")
DEMO_ERROR = "vision_tool.analyze_demo_video raised on this episode's demonstration video: {error}"
NO_DEMO = "This task has no demonstration video (demo_frames is empty)."
DEMO_IMAGES = ", then {n} of the {total} demonstration frames, evenly spaced, in time order (frames {indices})"
IMAGES = ("The images after this text are the {which} front and wrist images, then the same front image enlarged 2x with "
          "the box and id of every object in the scene graph below drawn on it{demo_images}.")

# ---- R1-Ep-Code, R1-Ep-ReKep, R2-REPL-CaPX: after the e5 request (its probe ask removed) -----------------------
LIVE_INTRO = ("This episode. The program you write now runs for one evaluation episode only, the one below, from its first "
              "execution step.")
REPL_INTRO = "This episode. Your first turn's program runs from the first execution step of the episode below."
LIVE = """{intro} Its task goal is:
{goal}

{images}

{graph}

{demo}

Checks, in order: the static structure check; the preflight; the preflight again with this episode's task goal; and a start check, which runs set_task with this episode's initial observation and the first get_action, with the evaluation's vision_tool. The first error comes back to you, and you can correct the file {repairs} times. If no version passes, the policy acts on the subgoal None {fallback}.

{last_line}"""
NO_CODE = "No ```python block in the reply; return the complete program.py."
CHECK_STRUCTURE = "Structure check of program.py:\n{findings}"
CHECK_PREFLIGHT = "Preflight (goal 'complete the instructed manipulation'): {error}"
CHECK_GOAL = "Preflight with this episode's task goal: {error}"
CHECK_START = "Start on this episode's initial observation raised: {error}"
PROGRAM_ERROR = "online_program_error: {error}"

REPL_TURNS = """Turns. In this episode you write program.py more than once. Each version runs as a turn: tracker.py makes a new Program from the observation at the turn's start (initial_obs holds that observation's front_image, wrist_image, robot_state and camera fields, with the episode's task_name, task_goal, episode_id, first_frame and demo_frames) and runs it until run() returns, it raises, it has yielded {max_actions} actions, or the episode ends. A run() that returns ends the turn without sending the subgoal None. If the episode goes on, you then get a report of the turn (each executed action with its outcome["execution"] fields, the interpreter's summary, the steps used, and new images and a new scene graph) and write the next version. There are at most {max_turns} turns; after the last one, the policy acts on the subgoal None until the episode ends. Every version goes through the checks below; if no version of a turn passes them, the policy acts on the subgoal None for the rest of the episode."""
TURN_REPORT = """Turn {turn} ended: {reason}.
Actions executed in this turn, in order (outcome["execution"] without the counts and the planner segments, at most {chars} characters each):
{actions}
Interpreter summary at the end of the turn: {summary}
Steps used so far: {steps} of {max_steps}.

{images}

{graph}

{turns_left} Write program.py for turn {next_turn}; it runs from the latest observation and goes through the same checks, with {repairs} corrections.

{last_line}"""
TURN_RETURNED = "run() returned"
TURN_RAISED = "the program raised {error}"
TURN_FULL = "{n} actions were executed"
TURNS_LEFT = "{n} more turns remain after the next one."
LAST_TURN = "The next turn is the last: after it, the policy acts on the subgoal None until the episode ends."

# ---- action arms (R1-Ep-Sketch, R2-Online-MOKA, R3-Online-FullTool) and the Hybrid guard -------------------------
ACTION_SYSTEM = ("You control a robot arm through one RoboMME manipulation task. Before each of your decisions you see the "
                 "robot's camera images, its state and the output of perception models, and you choose what it does next: "
                 "a subgoal for a frozen vision-language-action policy, or a scripted arm motion that bypasses the policy. "
                 "Base your decisions only on the facts, the training demonstrations and the observations you are given.")
HYBRID_SYSTEM = ("You supervise a program that controls a robot arm through one RoboMME manipulation task. When you are "
                 "asked, you see the robot's camera images, its state, the output of perception models and the program's "
                 "next action, and you either let that action run or replace it with your own actions. Base your decisions "
                 "only on the facts, the training demonstrations and the observations you are given.")
PDDL_SYSTEM = ("You keep the symbolic state of a planner that controls a robot arm through one RoboMME manipulation task "
               "true to what the robot's cameras, its state and the perception models show. Base your answers only on the "
               "facts, the training demonstrations and the observations you are given.")
EPISODE = """The episode runs until the benchmark reports success or failure or {max_steps} control steps have run. It ends by itself as soon as the benchmark judges the task complete, so while you are being asked, it has not ended. World frame: +x forward from the robot, +y to its left, +z up, table top z = 0, robot base at (-0.615, 0, 0); positions are in meters. The tool center point is the point between the fingers; the gripper opening is in meters, 0.08 fully open."""
ACTION_FORMAT = """Actions. An action is a JSON object with a "tool" key:
- {"tool": "policy", "subgoal": <text or null>, "chunks": <int 1 to 8, default 1>, "stop_when": <optional dict>}: the policy executes `chunks` action chunks of 16 steps each on the subgoal (null: the task goal alone). stop_when is described under "Pick, place, push and early stopping" below and applies to every chunk; when it stops a chunk early, the remaining chunks are not executed.
- {"tool": "move", "target": [x, y, z] or null, "gripper": <-1 to 1 or null>, "yaw": <radians or null>, "step_budget": <int 1 to 300>}
- {"tool": "press", "target": [x, y, z], "yaw": <radians or null>, "step_budget": <int 1 to 300>}
- {"tool": "pick", "target": [x, y, z], "yaw": <radians or null>, "step_budget": <int 1 to 300>}
- {"tool": "place", "target": [x, y, z], "yaw": <radians or null>, "step_budget": <int 1 to 300>}
- {"tool": "push", "target": [x, y, z], "target_end": [x, y, z], "gripper": <-1 to 1 or null>, "yaw": <radians or null>, "step_budget": <int 1 to 300>}
yaw and gripper may be left out (null), and step_budget too ({default_budget}). The motions are described below for a program that returns ExecutionAction objects: control is the tool, and target, target_end, gripper, yaw and step_budget are the keys of the same name. Any other key is an error. After each action you get its outcome["execution"] fields, as described below."""
MOKA_FORMAT = """Steps. You do not give coordinates: a step names objects of the scene graph shown with your decision, and is turned into an action from that scene graph when you reply. A step is a JSON object with an "op" key:
- {"op": "pick", "object": <id>}: control="pick" with target the object's xyz and yaw the object's yaw.
- {"op": "place", "object": <id>}: control="place" with target [x, y, z_top] of the object; {"op": "place", "free": true}: target free_place_xyz.
- {"op": "press", "object": <id>}: control="press" with target [x, y, z_top] of the object.
- {"op": "push", "object": <id>, "to_object": <id>} or {"op": "push", "object": <id>, "to_free": true}: control="push" with target the object's xyz and target_end the other object's xyz or free_place_xyz.
- {"op": "policy", "subgoal": <text or null>, "chunks": <int 1 to 8, default 1>, "stop_when": <optional dict>}: the policy executes `chunks` action chunks of 16 steps each on the subgoal (null: the task goal alone). stop_when is described under "Pick, place, push and early stopping" below and applies to every chunk; when it stops a chunk early, the remaining chunks are not executed.
The motions get step_budget {default_budget} and no gripper command. They are described below for a program that returns ExecutionAction objects. Any other key is an error. After each step you get its outcome["execution"] fields, as described below."""
PERCEPTION = """Perception. The harness runs two perception tools for you, described below as the vision_tool methods a program would call: whenever you are asked, get_scene_graph on the current front image with its depth and camera parameters (front_depth, front_camera_intrinsic, front_camera_extrinsic), with the queries named in the message; and, on tasks with a demonstration video, analyze_demo_video on the demonstration frames once, shown the first time you are asked. detect is open-vocabulary detection ({detector}, with one SAM 2 mask per box) and track is CoTracker3 point tracking."""
UPSTREAM = """The upstream subgoal planner's instructions for this task, written for a vision-language model that answers in JSON with points as <y, x> normalized to 0-1000 (subgoals you give use <row, col> pixels on the 256x256 front image instead):
<<<
{prompt}
>>>"""
STATE = """Task goal: {goal}
Steps used: {steps} of {max_steps}.
Robot now: tool center point {tcp}, gripper opening {gripper}."""
RESULTS = """The last executed actions, oldest first, with their steps and outcome["execution"] (without the counts and the planner segments, at most {chars} characters each):
{results}"""
NO_RESULTS = "No action has been executed yet."
MEMORY = "Your note from your previous decision: {memory}"

R3_ASK = """{state}
Decision {k} of at most {max}; after the last one, the policy acts on the subgoal None until the episode ends.
{memory}
{results}

{images}

{graph}
{demo}

Reply with one JSON object in a ```json block: {"action": <one action>, "memory": <a note for your next decision, up to {max_memory} characters>, "queries": <optional: a list of up to {max_queries} noun phrases for the next scene graph>}."""
SKETCH_ASK = """{state}

{images}

{graph}

{demo}

You decide once, now: reply with one JSON object in a ```json block, {"plan": [<action>, ...]}, a plan of 1 to {max} actions. They are executed in order without further decisions from you; after the last one, the policy acts on the subgoal None until the episode ends."""
MOKA_ASK = """{state}
Decision {k} of at most {max}; after the last one's steps, the policy acts on the subgoal None until the episode ends.
{memory}
{results}

{images}

{graph}
{demo}

Reply with one JSON object in a ```json block: {"steps": [<step>, ...], "memory": <a note for your next decision, up to {max_memory} characters>}, with 1 to {max_steps} steps, executed in order; you are asked again after the last one."""
REASK = "Your reply could not be used: {error}\nReply again with one JSON object in a ```json block, as asked above."

HYBRID_ASK = """The program. program.py below was written in advance for this task, without seeing this episode, and runs inside the fixed teleo-reactive interpreter tracker.py, also below: after set_task and after every action, tracker.py calls Program.update_beliefs(ctx), and get_action runs the act of the first rule in RULES whose predicate holds.
program.py:
<<<
{program}
>>>
tracker.py:
<<<
{interpreter}
>>>
You are asked at most {max_calls} times in the episode, and only: before the first action, on tasks with a demonstration video; after two executed actions in a row (holds and gripper-only moves not counted) during each of which the tool center point stayed within {max_disp} m of where the action started and the gripper opening spanned less than {max_grip} m; and after one of the program's perception calls returned nothing (no detect candidates, or a scene graph without objects). At least {cooldown} actions run between two of your answers.

Why you are asked now: {trigger}
{state}
{results}
Interpreter summary: {summary}
The program's next action: {proposal}

{images}

{graph}
{demo}

Reply with one JSON object in a ```json block: {"decision": "continue"} to execute the program's next action, or {"decision": "override", "actions": [<action>, ...]} with 1 to {max_override} actions to execute instead; the program's next action is then dropped. The program keeps running either way and gets the outcome of every executed action. A reply that cannot be used counts as continue."""
HYBRID_START = "the episode starts, on a task with a demonstration video"
HYBRID_STALL = "the last two executed actions made no progress"
HYBRID_EMPTY = "a perception call of the program returned nothing ({calls})"

PDDL_ASK = """The planner. program.py below was written in advance for this task, without seeing this episode, and defines GOAL, OPERATORS and Program. Before every action, the fixed interpreter tracker.py (also below) computes the program's own symbolic state S = Program.get_predicates(ctx) and runs the first operator of a cheapest plan from S to a state that contains GOAL. You can correct S: your answer lists which predicates of the vocabulary hold now, and the planner then uses your list as the vocabulary part of S (predicates of the program's own S outside the vocabulary stay) until the program's own S changes or you answer again.
program.py:
<<<
{program}
>>>
tracker.py:
<<<
{interpreter}
>>>
Domain, from program.py: GOAL = {goal_atoms}; operators (name, pre, add, del): {operators}
Vocabulary (every predicate in GOAL and the operators): {vocabulary}
You are asked at most {max_calls} times in the episode, and only, before an action: before the first one; when the program's own S has changed since you were last asked; and when the next action would count as a stall (the operator of the plan from S has run its max_chunks actions in a row with S unchanged).

Why you are asked now: {trigger}
{state}
The program's own S: {own}
S the planner uses now: {effective}
Operator running: {operator} ({run} actions in a row); stalls so far: {stalls}
Your previous answer: {previous}
{results}

{images}

{graph}
{demo}

Reply with one JSON object in a ```json block: {"true": [<the vocabulary predicates that hold now>]}. Predicates outside the vocabulary are ignored; a reply that cannot be used leaves S as it is."""
PDDL_START = "the episode starts"
PDDL_CHANGED = "the program's own S changed from {before} to {after}"
PDDL_STALLED = ("operator {name} has run its max_chunks ({run}) actions in a row with S unchanged: if S stays as it is, "
                "the interpreter counts a stall, calls on_operator_stalled and adds a penalty to the operator's cost")
