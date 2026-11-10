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

"""Run an X3 program (arms R-X3 / R-X3-prim of Exp C1-a) inside RoboDojo.

As R-L2's deploy: the env client's ws model client points at a Pi_05 server, and
the episode loop is the unchanged Inspect one. The policy is X3Policy instead
of the LLM agent. Configuration, all required:

    X3_PROGRAM       absolute path of the program file
    X3_ALLOW_POLICY  1 if run_policy (pi0.5) is allowed, else 0
    X3_ALLOW_MOVE    1 if move_eef is allowed, else 0
    L2_FM_URL        the perception FM server (vision.detect)

R-X3 is policy 1 move 1 (R-L2-fm's tools), R-X3-prim policy 0 move 1
(R-L3-fm's tools); x3_contract.ARM_CONTROLS lists the arms. Without policy the
Pi_05 server is still connected but gets only the episode reset call.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from XPolicyLab.policy.RoboDojo_Agent_L2_Pi05.policy import FmClient
from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect import deploy as joint_deploy
from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect.policy import InfrastructureFailure
from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect_EEF.deploy import _planner
from XPolicyLab.policy.RoboDojo_Agent_L3_Inspect_EEF.docs import eef_docs_from_joint_docs

from .policy import TrajectoryTap, X3Policy


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    try:
        model_client.call(func_name="reset")
    except Exception as error:
        raise InfrastructureFailure(
            f"Pi_05 server reset failed: {type(error).__name__}: {error}"
        ) from error
    tap = TrajectoryTap(TASK_ENV)

    def policy_factory(*, action_spec, env, task_env):
        program = str(env.get("X3_PROGRAM") or "").strip()
        allow_policy = str(env.get("X3_ALLOW_POLICY") or "").strip()
        allow_move = str(env.get("X3_ALLOW_MOVE") or "").strip()
        fm_url = str(env.get("L2_FM_URL") or "").strip()
        if not program or allow_policy not in {"0", "1"} or allow_move not in {"0", "1"} or not fm_url:
            raise InfrastructureFailure(
                "X3 needs X3_PROGRAM, X3_ALLOW_POLICY and X3_ALLOW_MOVE (0 or 1) and L2_FM_URL; got "
                f"X3_PROGRAM={program!r} X3_ALLOW_POLICY={allow_policy!r} "
                f"X3_ALLOW_MOVE={allow_move!r} L2_FM_URL={fm_url!r}"
            )
        return X3Policy(
            action_spec=replace(
                action_spec, docs=eef_docs_from_joint_docs(action_spec.docs)
            ),
            env=env,
            planner=_planner(task_env),
            vla_client=model_client,
            obs_tap=tap,
            fm_client=FmClient(fm_url),
            program_path=Path(program),
            allow_policy=allow_policy == "1",
            allow_move=allow_move == "1",
        )

    joint_deploy.eval_one_episode(tap, model_client, policy_factory=policy_factory)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise InfrastructureFailure(
            f"RoboDojo started {num_envs} environments; the X3 runtime supports "
            "one program per environment. Set eval_batch=false."
        )
    eval_one_episode(TASK_ENV, model_client)
