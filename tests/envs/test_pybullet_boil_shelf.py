"""With ``boil_jugs_on_shelf`` the jugs start on a shelf, and with
``boil_jug_breaks_on_fall`` a jug that falls breaks and loses the level."""
# pylint: disable=protected-access
from typing import Any, Iterator

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.envs import create_new_env
from predicators.envs.pybullet_boil import PyBulletBoilEnv
from predicators.structs import Action, State


def _make_env(**flags: Any) -> PyBulletBoilEnv:
    utils.reset_config({
        "env": "pybullet_boil",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 2,
        "boil_num_jugs_train": [1],
        "boil_num_jugs_test": [2],
        **flags
    })
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    assert isinstance(env, PyBulletBoilEnv)
    return env


@pytest.fixture(name="env", params=[0.15, 0.08])
def _env_fixture(request: Any) -> Iterator[PyBulletBoilEnv]:
    env = _make_env(boil_jugs_on_shelf=True,
                    boil_shelf_height=request.param,
                    boil_jug_breaks_on_fall=True)
    yield env
    p.disconnect(env._physics_client_id)


def _idle(env: PyBulletBoilEnv, steps: int) -> State:
    """Step the env with the arm held where it is."""
    state = env._get_state()
    for _ in range(steps):
        joints = np.array(env._pybullet_robot.get_joints(), dtype=np.float32)
        state = env.step(Action(joints))
    return state


def test_jugs_start_at_rest_on_the_shelf(env: PyBulletBoilEnv) -> None:
    """Every jug stands on the board, between the posts, and stays there."""
    for split, index in (("train", 0), ("test", 0), ("test", 1)):
        state = env.reset(split, index)
        shelf = next(o for o in state if o.type.name == "shelf")
        top = state.get(shelf, "z") + state.get(shelf, "z_len") / 2
        assert top == pytest.approx(env.table_height +
                                    utils.CFG.boil_shelf_height)
        jugs = [o for o in state if o.type.name == "jug"]
        xs = sorted(state.get(j, "x") for j in jugs)
        half = state.get(shelf, "x_len") / 2
        assert state.get(shelf, "x") - half < xs[0]
        assert xs[-1] < state.get(shelf, "x") + half
        # Two jugs do not touch.
        assert all(b - a > 0.11 for a, b in zip(xs, xs[1:]))
        after = _idle(env, 10)
        for jug in jugs:
            assert state.get(jug,
                             "z") == pytest.approx(top + env.jug_height / 2)
            assert after.get(jug, "z") == pytest.approx(state.get(jug, "z"),
                                                        abs=2e-3)
            assert after.get(jug, "broken") == 0.0
        task = env.get_task(split, index)
        assert task.evaluator is not None
        assert not task.evaluator.terminated(after)
        assert task.goal_nl is not None and "glass" in task.goal_nl


def test_a_jug_that_falls_off_the_shelf_breaks(env: PyBulletBoilEnv) -> None:
    """A jug moved past the shelf's front edge falls to the table, breaks, and
    ends the level as lost.

    The other jug does not break.
    """
    state = env.reset("test", 0)
    jug, other = [o for o in state if o.type.name == "jug"]
    moved = state.copy()
    moved.set(jug, "y", state.get(jug, "y") - 0.2)
    env._set_state(moved)
    after = _idle(env, 15)
    assert after.get(jug, "z") < state.get(jug, "z") - 0.05
    assert after.get(jug, "broken") == 1.0
    assert after.get(other, "broken") == 0.0
    evaluator = env.get_task("test", 0).evaluator
    assert evaluator is not None
    assert evaluator.terminated(after)
    assert evaluator.reward([state, after], None) == 0.0
    # A broken jug stays broken when the state is loaded again.
    env._set_state(after)
    assert _idle(env, 2).get(jug, "broken") == 1.0


def test_a_short_drop_does_not_break_a_jug() -> None:
    """A jug let go 2 cm above the table lands whole."""
    env = _make_env(boil_jug_breaks_on_fall=True)
    state = env.reset("train", 0)
    jug = next(o for o in state if o.type.name == "jug")
    raised = state.copy()
    raised.set(jug, "z", state.get(jug, "z") + 0.02)
    env._set_state(raised)
    after = _idle(env, 15)
    assert after.get(jug, "z") == pytest.approx(state.get(jug, "z"), abs=3e-3)
    assert after.get(jug, "broken") == 0.0
    p.disconnect(env._physics_client_id)


@pytest.mark.parametrize("limit", [0.05, 0.03])
def test_the_goal_states_the_drop_that_breaks_a_jug(limit: float) -> None:
    """Every level's goal gives the drop at which a jug breaks, and a jug let
    go just above and just below that height above the table shows it."""
    env = _make_env(boil_jug_breaks_on_fall=True, boil_jug_break_drop=limit)
    for task in env.get_train_tasks() + env.get_test_tasks():
        assert task.goal_nl is not None
        assert task.goal_nl.endswith(
            "The jugs are glass. A jug that falls more than "
            f"{'5' if limit == 0.05 else '3'} cm breaks, and a broken jug "
            "loses the level.")
    for drop, broken in ((limit - 0.01, 0.0), (limit + 0.01, 1.0)):
        state = env.reset("train", 0)
        jug = next(o for o in state if o.type.name == "jug")
        raised = state.copy()
        raised.set(jug, "z", state.get(jug, "z") + drop)
        env._set_state(raised)
        assert _idle(env, 25).get(jug, "broken") == broken
    p.disconnect(env._physics_client_id)


def test_the_default_boil_has_no_shelf_and_no_broken_feature() -> None:
    """Both options are off by default."""
    env = _make_env()
    state = env.reset("test", 0)
    assert all(o.type.name != "shelf" for o in state)
    jug = next(o for o in state if o.type.name == "jug")
    assert "broken" not in jug.type.feature_names
    assert state.get(jug, "z") == pytest.approx(env.jug_init_z)
    assert env.get_task("test", 0).evaluator is None
    assert not env.get_extra_collision_ids()
    p.disconnect(env._physics_client_id)


def test_the_planner_is_told_about_the_shelf_posts(
        env: PyBulletBoilEnv) -> None:
    """The two posts are not in the state, so the env names them.

    One stands under each end of the board, from the table up to it.
    """
    state = env.reset("test", 0)
    shelf = next(o for o in state if o.type.name == "shelf")
    posts = env.get_extra_collision_ids()
    assert len(posts) == 2
    assert not set(posts) & {o.id for o in state if o.id is not None}
    boxes = [
        p.getAABB(post, physicsClientId=env._physics_client_id)
        for post in posts
    ]
    xs = [
        state.get(shelf, "x") + side * state.get(shelf, "x_len") / 2
        for side in (-1, 1)
    ]
    assert boxes[0][0][0] == pytest.approx(xs[0], abs=3e-3)
    assert boxes[1][1][0] == pytest.approx(xs[1], abs=3e-3)
    for low, high in boxes:
        assert low[2] == pytest.approx(env.table_height, abs=3e-3)
        assert high[2] == pytest.approx(state.get(shelf, "z") -
                                        state.get(shelf, "z_len") / 2,
                                        abs=3e-3)


def test_a_close_command_at_the_stop_keeps_the_jug() -> None:
    """A command to stay closed does not open the hand.

    A finger pressed just past its closed stop reads below every legal
    target.
    """
    env = _make_env()
    env.reset("test", 0)
    robot = env._pybullet_robot
    fingers = [robot.left_finger_joint_idx, robot.right_finger_joint_idx]
    stop = robot.joint_lower_limits[fingers[0]]
    # The reading of the lost jug (Boil, 2026-12-31, action 725).
    for idx in fingers:
        p.resetJointState(robot.robot_id,
                          robot.arm_joints[idx],
                          stop - 0.00038,
                          physicsClientId=env._physics_client_id)
    env._current_observation = env._get_state()
    joints = np.array(robot.get_joints(), dtype=np.float32)
    for target, opens in ((stop, False), (stop + 0.002, True)):
        joints[fingers] = target
        assert env._fingers_opening(Action(joints.copy())) == opens
    p.disconnect(env._physics_client_id)
