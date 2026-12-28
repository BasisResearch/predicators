"""A fit segment starts from a settled frame
(code_sim_learning_settle_fit_starts)."""
# pylint: disable=protected-access
from typing import Any

import numpy as np
import pytest

from predicators import utils
from predicators.approaches import agent_sim_learning_approach as asla
from predicators.code_sim_learning.rollout_env import dispose_env, \
    rollout_states, settled_start
from predicators.envs.pybullet_boil import PyBulletBoilEnv
from predicators.structs import Action, LowLevelTrajectory, Object, State, Type


def test_a_body_that_starts_inside_its_support_stays_still_once_settled():
    """A noisy estimate puts a resting jug 6 mm inside the table.

    A replay from that frame moves the jug; one from the settled frame
    does not. The settled frame keeps the robot where it was.
    """
    utils.reset_config({
        "env": "pybullet_boil",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
    })

    def make() -> Any:
        return PyBulletBoilEnv(use_gui=False)

    env = make()
    start = env.reset("train", 0)
    dispose_env(env)
    robot = next(o for o in start if o.type.name == "robot")
    jug = next(o for o in start if o.type.name == "jug")
    start.set(jug, "z", start.get(jug, "z") - 0.006)
    hold = [Action(np.asarray(start.joint_positions, dtype=np.float32))] * 10

    def moved(first: Any) -> float:
        path = [first] + rollout_states(make, first, hold, {})
        return max(
            abs(s.get(jug, f) - first.get(jug, f)) for s in path
            for f in ("x", "y", "z"))

    settled = settled_start(make, start)
    assert moved(start) > 0.003
    assert moved(settled) < 0.001
    assert abs(settled.get(jug, "z") - start.get(jug, "z")) > 0.003
    assert settled.get(robot, "x") == start.get(robot, "x")


def test_only_poses_are_taken_from_the_settle():
    """A reading that a settle disturbs, such as a joint the held arm touches,
    keeps the recorded value."""
    kind = Type("switch", ["x", "yaw", "travel"], angular_features=["yaw"])
    switch = Object("switch", kind)
    start = State({switch: np.array([0.1, 0.2, 0.5])})

    class _Pushes:

        def settle_state(self, state: Any) -> Any:
            """Move everything."""
            return State({switch: state[switch] + 1.0})

        def dispose(self) -> None:
            """Nothing to free."""

    settled = settled_start(_Pushes, start)
    assert settled[switch] == pytest.approx([1.1, 1.2, 0.5])
    assert start[switch] == pytest.approx([0.1, 0.2, 0.5])


def test_a_start_that_cannot_be_settled_is_used_as_read():
    """An engine without a settle, or one whose settle fails, changes nothing,
    and its world is freed."""
    freed = []

    class _Plain:

        def dispose(self) -> None:
            """Count the worlds freed."""
            freed.append(self)

    class _Fails(_Plain):

        def settle_state(self, _state: Any) -> Any:
            """A settle that raises."""
            raise RuntimeError("no contact solution")

    start: Any = object()
    assert settled_start(_Plain, start) is start
    assert settled_start(_Fails, start) is start
    assert len(freed) == 2


@pytest.mark.parametrize("settle", [False, True])
def test_the_setting_settles_each_segment_start_only(monkeypatch: Any,
                                                     settle: bool):
    """With the setting on, every segment's first state is the settled one and
    the recorded states it is scored on stay; off, nothing changes."""
    utils.reset_config({"code_sim_learning_settle_fit_starts": settle})
    kind = Type("ball", ["x", "y", "z"])
    ball = Object("ball", kind)
    states = [State({ball: np.array([x, 0.0, 0.0])}) for x in (0.0, 0.5, 1.0)]
    marked = State({ball: np.array([0.01, 0.0, 0.0])})
    asked = []

    def fake_settle(_factory: Any, start: State) -> State:
        asked.append(start)
        return marked

    monkeypatch.setattr(asla, "settled_start", fake_settle)
    monkeypatch.setattr(asla, "truncate_settled_tail", lambda r, _f: r)
    monkeypatch.setattr(asla, "split_at_rest_points",
                        lambda r, _f, carry_history: [r])
    approach = object.__new__(asla.AgentSimLearningApproach)
    hold = Action(np.zeros(1, dtype=np.float32))
    approach._fit_trajectories = [LowLevelTrajectory(states, [hold, hold])]
    (first,
     *rest), actions = approach._rollout_fit_trajectories({"ball": ["x"]})[0]
    assert first is (marked if settle else states[0])
    assert rest == states[1:] and len(actions) == 2
    assert asked == ([states[0]] if settle else [])
