"""A hand that is jammed on what it holds can always get free with a skill.

The scene is the one of the Bridge run where every skill was refused: a
welded row held by its end block, with the row pressed into the table
and a site pad.
"""
from typing import Any, Dict, Iterator, Tuple

import numpy as np
import pytest

from predicators import utils
from predicators.envs import create_new_env
from predicators.ground_truth_models import get_gt_options
from predicators.ground_truth_models.skill_factories import base
from predicators.option_model import _OracleOptionModel
from predicators.run.episode import public_skill_failure
from predicators.structs import State

# pylint: disable=protected-access

_FLAGS: Dict[str, Any] = {
    "env": "pybullet_bridge",
    "seed": 0,
    "num_train_tasks": 0,
    "num_test_tasks": 1,
    "bridge_train_span_blocks": 4,
    "bridge_test_span_blocks": 4,
    "pybullet_pin_held_weld_assemblies": True,
    "pybullet_grasp_max_force": 10000.0,
    "pybullet_birrt_contact_margin": -0.005,
    "skill_library": "general",
    "skill_phase_use_motion_planning": True,
    "pybullet_ik_validate": False,
}


@pytest.fixture(name="jam")
def _jam() -> Iterator[Tuple[Any, State]]:
    """The env and the jammed state."""
    utils.reset_config(_FLAGS)
    env: Any = create_new_env("pybullet_bridge", do_cache=False, use_gui=False)
    env._set_state(env.get_test_tasks()[0].init)
    state = env._get_state().copy()
    blocks = {b.name: b for b in state.get_objects(env._block_type)}
    spans = [blocks[f"span{i}"] for i in range(4)]
    half_x, _, half_z = env.span_half_extents
    # The row's last block lies over a site pad, 12 mm inside it.
    site = state.get_objects(env._site_type)[1]
    pad_top = state.get(site, "z") + env.site_half_extents[2]
    x_held = state.get(site, "x") - 6 * half_x
    y, z = state.get(site, "y"), pad_top + half_z - 0.012
    for k, span in enumerate(spans):
        state.set(span, "x", x_held + 2 * k * half_x)
        state.set(span, "y", y)
        state.set(span, "z", z)
        for feature in ("roll", "pitch", "yaw"):
            state.set(span, feature, 0.0)
        state.set(span, "is_held", 1.0 if k == 0 else 0.0)
    for left, right in zip(spans, spans[1:]):
        state.set(left, "attached_end_b", float(env._block_index[right.name]))
        state.set(right, "attached_end_a", float(env._block_index[left.name]))
    for i, name in enumerate(n for n in blocks if n.startswith("leg")):
        state.set(blocks[name], "x", 2.0 + 0.2 * i)
        state.set(blocks[name], "y", 2.0)
    robot = env._robot
    for feature, value in (("x", x_held), ("y", y), ("z", z + 0.045),
                           ("fingers", env.closed_fingers)):
        state.set(robot, feature, value)
    # Drop the recorded joints, which are those of the start pose.
    state.simulator_state = None
    env._set_state(state)
    env._current_observation = env._get_state()
    assert env._held_obj_id == spans[0].id
    yield env, env._get_state()
    env.dispose()


def _run(env: Any, state: State, name: str, *params: float) -> State:
    option = {o.name: o for o in get_gt_options("pybullet_bridge")}[name]
    skill = option.ground([env._robot], np.array(params, dtype=np.float32))
    assert skill.initiable(state)
    for _ in range(150):
        state = env.step(skill.policy(state))
        if skill.terminal(state):
            return state
    raise AssertionError(f"{name} did not end")


@pytest.mark.parametrize("name, params", [
    ("Pick", (0.6, 1.3, 0.5, 0.0, 0.7, 0.04)),
    ("Push", (0.6, 1.2, 0.5, 0.0, 0.7, 0.05)),
])
def test_a_skill_with_a_planned_start_refuses_the_jam(
        jam: Tuple[Any, State], name: str, params: Tuple[float, ...]) -> None:
    """The refusal comes from the planner's check of the start: what the hand
    holds is inside the table and the pad."""
    env, state = jam
    with pytest.raises(utils.OptionExecutionFailure) as failure:
        _run(env, state, name, *params)
    assert "start configuration in collision" in str(failure.value)
    # The agent reads why, with no body named.
    assert public_skill_failure(failure.value) == (
        "The move could not start: the hand, or what it holds, is pressed "
        "against something.")


def test_release_frees_a_jammed_hand(jam: Tuple[Any, State]) -> None:
    """Release lets go and lifts the hand; the skills then work again."""
    env, state = jam
    x, y = state.get(env._robot, "x"), state.get(env._robot, "y")
    state = _run(env, state, "Release", 0.7)
    assert utils.held_object(state) is None
    robot = env._robot
    assert state.get(robot, "z") == pytest.approx(0.7, abs=0.02)
    # Straight up.
    assert state.get(robot, "x") == pytest.approx(x, abs=0.02)
    assert state.get(robot, "y") == pytest.approx(y, abs=0.02)
    state = _run(env, state, "MoveTo", 0.75, 1.35, 0.6, 0.0, 0.7)
    assert state.get(robot, "x") == pytest.approx(0.75, abs=0.02)


def _hand_orientation(env: Any, state: State) -> np.ndarray:
    """The hand's real orientation, from the joints."""
    joints = list(state.joint_positions)  # type: ignore[attr-defined]
    robot = env._pybullet_robot
    return np.array(robot.forward_kinematics(joints).orientation)


@pytest.mark.parametrize("yaw", [0.0, 0.8, -1.57])
@pytest.mark.parametrize("shift", [0.0, 1.2, -2.0])
def test_release_does_not_turn_the_hand(jam: Tuple[Any, State], yaw: float,
                                        shift: float) -> None:
    """A level hand has many (roll, wrist) pairs for one pose.

    Release keeps the pose with each of them. It once read only the
    wrist feature, and turned the hand by the roll around what it had
    just let go of.
    """
    env, state = jam
    state = _run(env, state, "Release", 0.7)
    state = _run(env, state, "MoveTo", 0.75, 1.3, 0.6, yaw, 0.7)
    before = _hand_orientation(env, state)
    robot = env._robot

    def same_pose(state: State) -> State:
        # At a tilt of 90 degrees, a turn added to both is no turn.
        state = state.copy()
        for feature in ("roll", "wrist"):
            state.set(robot, feature, state.get(robot, feature) + shift)
        return state

    option = {o.name: o for o in get_gt_options("pybullet_bridge")}["Release"]
    skill = option.ground([robot], np.array([0.7], dtype=np.float32))
    assert skill.initiable(same_pose(state))
    for _ in range(50):
        state = env.step(skill.policy(same_pose(state)))
        if skill.terminal(same_pose(state)):
            break
    assert state.get(robot, "z") == pytest.approx(0.7, abs=0.02)
    dot = abs(float(np.dot(before, _hand_orientation(env, state))))
    assert 2 * np.arccos(min(1.0, dot)) < 0.1


def test_release_does_the_same_in_a_rehearsal(jam: Tuple[Any, State]) -> None:
    """An option model's rollout of Release ends where the real one does."""
    env, state = jam
    option = {o.name: o for o in get_gt_options("pybullet_bridge")}["Release"]
    skill = option.ground([env._robot], np.array([0.7], dtype=np.float32))
    model = _OracleOptionModel(get_gt_options("pybullet_bridge"), env.simulate)
    after, steps = model.get_next_state_and_num_actions(state, skill)
    assert model.last_execution_failure is None and steps > 0
    assert utils.held_object(after) is None
    env._set_state(state)
    env._current_observation = env._get_state()
    real = _run(env, env._get_state(), "Release", 0.7)
    # The jammed hand slides a few millimetres as the fingers open, and not
    # by the same amount in the two.
    for feature, tol in (("x", 0.01), ("y", 0.01), ("z", 0.005), ("fingers",
                                                                  0.005)):
        assert after.get(env._robot, feature) == pytest.approx(real.get(
            env._robot, feature),
                                                               abs=tol)
    dot = abs(
        float(
            np.dot(_hand_orientation(env, after), _hand_orientation(env,
                                                                    real))))
    assert 2 * np.arccos(min(1.0, dot)) < 0.1


def test_move_to_can_leave_a_fixed_body_it_is_pressed_on(
        jam: Tuple[Any, State], monkeypatch: Any) -> None:
    """MoveTo with the row in the hand plans a checked way off the table and
    the pad: both are fixed, so leaving them is safe at any depth."""
    env, state = jam
    held = utils.held_object(state)
    assert held is not None
    paths = []
    real = base.run_motion_planning

    def recording(**kwargs: Any) -> Any:
        paths.append(real(**kwargs))
        return paths[-1]

    monkeypatch.setattr(base, "run_motion_planning", recording)
    x, y = state.get(held, "x"), state.get(held, "y") + 0.05
    state = _run(env, state, "MoveTo", x, y, 0.6, 0.0, 0.66)
    assert paths and all(path is not None for path in paths)
    assert state.get(held, "z") > 0.55
    assert state.get(held, "y") == pytest.approx(y, abs=0.02)
    assert state.get(held, "is_held") > 0.5
