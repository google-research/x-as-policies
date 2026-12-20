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
"""The checkpoint catalog and the policies that need no checkpoint."""
import numpy as np
import pytest

from x_harness.policies import (POLICY_CATALOG, CallablePolicy, HTTPPolicy, MockPolicy, first_action, get_policy_spec,
                                list_policies, make_policy)
from x_harness.policies.transports import serve_policy_http


def test_catalog_lists_the_fifteen_checkpoints_of_the_paper_as_data():
    assert len(POLICY_CATALOG) == 15 and len({p.key for p in POLICY_CATALOG}) == 15
    assert sum(p.family == "pi0.5" for p in POLICY_CATALOG) == 6               # one fine-tune per benchmark
    assert sum(p.family == "MME-VLA" for p in POLICY_CATALOG) == 3
    assert {p.key for p in list_policies("robocasa")} == {"pi05_robocasa", "rldx1", "xr1", "awomo_05i"}
    assert {p.key for p in list_policies("robodojo")} == {"pi05_robodojo", "dm05", "wall_oss_lite", "awomo_05i"}
    assert list_policies("maniskill") == []                                    # no public language-conditioned VLA
    assert all("Not shipped" in p.note for p in POLICY_CATALOG)
    assert all(isinstance(p.source, str) for p in POLICY_CATALOG)
    assert get_policy_spec("pi05_robocasa").source.startswith("https://huggingface.co/")
    assert get_policy_spec("pi05_libero").source.startswith("https://github.com/")
    assert get_policy_spec("pi05_robodojo").source == "" and get_policy_spec("dm05").source == ""
    assert sum(p.source.startswith("https://") for p in POLICY_CATALOG) == 13
    assert get_policy_spec("pi0").benchmarks == ("simpler", "vlabench")
    with pytest.raises(KeyError, match="no checkpoint 'pi9'"):
        get_policy_spec("pi9")


def state(tcp, holding=0.0, target=(0.1, 0.0, 0.02)):
    return {"state": np.array([*tcp, 1.0, holding, *target])}


def test_mock_policy_reaches_the_visible_target_and_is_deterministic_per_seed():
    a, b = MockPolicy(), MockPolicy()
    a.reset(3), b.reset(3)
    chunk = a.predict(state([0.0, 0.0, 0.2]), "pick up the cube")
    assert chunk.shape == (4, 4) and np.array_equal(chunk, b.predict(state([0.0, 0.0, 0.2]), "pick up the cube"))
    assert chunk[0, 0] > 0.04 and chunk[0, 2] < -0.04 and chunk[0, 3] == 1.0       # toward the target, gripper open
    b.reset(4)
    assert not np.array_equal(chunk, b.predict(state([0.0, 0.0, 0.2]), "pick up the cube"))
    quiet = MockPolicy(noise_std=0.0)
    near = quiet.predict(state([0.1, 0.0, 0.03]), "pick up the cube")
    assert near[0, 3] == 0.0                                                        # at the object: it closes
    carry = quiet.predict(state([0.0, 0.0, 0.2], holding=1.0), "pick up the cube")
    assert carry[0, 3] == 0.0                                                       # holds on while it carries
    over = quiet.predict(state([0.1, 0.0, 0.2], holding=1.0), "pick up the cube")
    assert over[0, 3] == 1.0                                                        # over the goal: it lets go


def test_mock_policy_follows_a_coordinate_sub_goal_and_gripper_words():
    quiet = MockPolicy(noise_std=0.0)
    chunk = quiet.predict(state([0.0, 0.0, 0.2]), "move to [-0.2, 0.1, 0.05]")
    assert chunk[0, 0] < 0 and chunk[0, 1] > 0                                      # the sub-goal, not the target
    assert quiet.predict(state([0.0, 0.0, 0.2]), "close the gripper")[0, 3] == 0.0
    assert quiet.predict(state([0.0, 0.0, 0.2], holding=1.0), "release")[0, 3] == 1.0
    default = quiet.predict({"state": [0.0, 0.0, 0.2]}, "wait")                      # no target in the state
    assert default[0, 2] < 0 and default[0, 0] == 0.0


def test_make_policy_and_first_action():
    assert isinstance(make_policy("mock"), MockPolicy) and make_policy(None) is None
    policy = make_policy(lambda obs, instruction: [1.0, 2.0])
    assert isinstance(policy, CallablePolicy) and first_action(policy, {}, "x").tolist() == [1.0, 2.0]
    assert make_policy(policy) is policy
    assert first_action(MockPolicy(noise_std=0.0), state([0, 0, 0.2]), "go").shape == (4,)
    seeds = []
    CallablePolicy(lambda o, i: [0.0], reset=seeds.append).reset(5)
    assert seeds == [5]
    with pytest.raises(ValueError, match="unknown policy"):
        make_policy("pi0")
    with pytest.raises(TypeError):
        make_policy(3)
    with pytest.raises(ValueError, match="shape"):
        first_action(make_policy(lambda o, i: np.zeros((2, 2, 2))), {}, "x")


def test_a_python_policy_served_over_http_gives_the_same_actions():
    served = MockPolicy(noise_std=0.0)
    server = serve_policy_http(served, port=0, background=True)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        remote = make_policy(url)
        assert isinstance(remote, HTTPPolicy)
        remote.reset(1)
        obs = dict(state([0.0, 0.0, 0.2]), images={"front": np.zeros((4, 4, 3), np.uint8)})
        assert np.allclose(remote.predict(obs, "pick up the cube"), MockPolicy(noise_std=0.0).predict(obs, "pick"))
    finally:
        server.shutdown()
        server.server_close()
