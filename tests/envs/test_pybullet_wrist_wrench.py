"""The hand's force and torque reading (``pybullet_wrist_wrench``)."""
# pylint: disable=protected-access
from typing import Any

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.envs import create_new_env
from predicators.ground_truth_models import get_gt_options
from predicators.run.recording import sanitize_state
from predicators.structs import Action, Predicate, State


def _env(**flags: Any) -> Any:
    utils.reset_config({
        "env": "pybullet_bridge",
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        **flags
    })
    return create_new_env("pybullet_bridge", do_cache=False)


def test_a_state_carries_the_weight_the_hand_joint_holds() -> None:
    """With the hand at rest in the air the reading's vertical force is the
    weight of the hand and fingers; a state restores the reading it carries, a
    first state reads zero, and a recording keeps it."""
    env = _env(pybullet_wrist_wrench=True)
    try:
        task = env.get_test_tasks()[0]
        env._set_state(task.init)
        first = env._get_state()
        assert first.simulator_state["wrist_wrench"] == (0.0, ) * 6
        robot = env._pybullet_robot
        hold = Action(np.array(robot.get_joints(), dtype=np.float32))
        for _ in range(20):
            state = env._step_once(hold)
        wrench = np.array(state.simulator_state["wrist_wrench"])
        assert wrench.shape == (6, )
        hand = env._hand_joint()
        carried = sum(
            p.getDynamicsInfo(robot.robot_id,
                              link,
                              physicsClientId=env._physics_client_id)[0]
            for link in range(
                hand,
                p.getNumJoints(robot.robot_id,
                               physicsClientId=env._physics_client_id))
            if hand in (
                link,
                p.getJointInfo(robot.robot_id,
                               link,
                               physicsClientId=env._physics_client_id)[16]))
        gravity = p.getPhysicsEngineParameters(
            physicsClientId=env._physics_client_id)["gravityAccelerationZ"]
        weight = carried * abs(gravity)
        assert weight > 1.0
        assert abs(wrench[2] - weight) < 0.05 * weight
        assert np.all(np.abs(wrench[:2]) < 0.05 * weight)
        # A recording keeps the reading, and a restore reads it back.
        kept = sanitize_state(state)
        assert kept.simulator_state is not None
        assert kept.simulator_state["wrist_wrench"] == tuple(wrench)
        env._set_state(task.init)
        assert env._get_state().simulator_state["wrist_wrench"] == (0.0, ) * 6
        env._set_state(state)
        assert env._get_state().simulator_state["wrist_wrench"] == tuple(
            wrench)
    finally:
        env.dispose()


def _balance_env() -> Any:
    utils.reset_config({
        "env": "pybullet_balance2",
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "skill_library": "general",
        "skill_phase_use_motion_planning": True,
        "pybullet_ik_validate": False,
        "pybullet_wrist_wrench": True,
    })
    return create_new_env("pybullet_balance2", do_cache=False)


@pytest.mark.parametrize("squeeze", [0.0, 0.001, 0.003])
def test_a_held_body_adds_its_weight_however_hard_the_grip(
        squeeze: float) -> None:
    """With a body held at rest in the air the force is the weight of the hand
    and the body, whatever the fingers' command squeezes it with."""
    env = _balance_env()
    try:
        client = env._physics_client_id
        gravity = abs(
            p.getPhysicsEngineParameters(
                physicsClientId=client)["gravityAccelerationZ"])
        options = {o.name: o for o in get_gt_options(env.get_name())}
        arm, robot = env._pybullet_robot, env._robot
        fingers = [arm.left_finger_joint_idx, arm.right_finger_joint_idx]
        hand = gravity * sum(
            p.getDynamicsInfo(arm.robot_id, link, physicsClientId=client)[0]
            for link in env._hand_links())
        env._set_state(env.get_test_tasks()[0].init)
        spans = sorted((o for o in env._get_state() if o.type.name == "block"),
                       key=lambda o: o.name)
        for span in spans[:2]:
            env._set_state(env.get_test_tasks()[0].init)
            state = env._get_state()
            pick = options["Pick"].ground([robot],
                                          np.array([
                                              state.get(span, "x"),
                                              state.get(span, "y"),
                                              state.get(span, "z") + 0.035,
                                              state.get(span, "yaw"), 0.65,
                                              0.04
                                          ],
                                                   dtype=np.float32))
            assert pick.initiable(state)
            while not pick.terminal(state):
                state = env._step_once(pick.policy(state))
            assert state.get(span, "is_held") > 0.5
            still = np.array(state.joint_positions, dtype=np.float32)
            for _ in range(30):
                command = still.copy()
                command[fingers] = state.joint_positions[fingers[0]] - squeeze
                state = env._step_once(Action(command))
            weight = gravity * p.getDynamicsInfo(
                span.id, -1, physicsClientId=client)[0]
            force = np.array(state.simulator_state["wrist_wrench"][:3])
            assert force[2] - hand == pytest.approx(weight, abs=0.05 * weight)
            assert np.all(np.abs(force[:2]) < 0.05 * weight)
    finally:
        env.dispose()


def test_no_reading_without_the_setting() -> None:
    """A state carries no reading when the setting is off."""
    env = _env()
    try:
        env._set_state(env.get_test_tasks()[0].init)
        robot = env._pybullet_robot
        state = env._step_once(
            Action(np.array(robot.get_joints(), dtype=np.float32)))
        assert "wrist_wrench" not in state.simulator_state
        assert env._wrist_sensor is None
    finally:
        env.dispose()


def test_the_robot_features_hold_the_reading() -> None:
    """The robot's force and torque features hold the reading, a restored state
    reads them back, a state built from a dict without them reads zero, and a
    predicate can read them."""
    env = _env(pybullet_wrist_wrench=True)
    try:
        task = env.get_test_tasks()[0]
        env._set_state(task.init)
        robot_obj = env._robot
        assert set(utils.WRIST_WRENCH_FEATURES) <= set(
            robot_obj.type.feature_names)
        first = env._get_state()
        assert [first.get(robot_obj, f)
                for f in utils.WRIST_WRENCH_FEATURES] == [0.0] * 6
        hold = Action(
            np.array(env._pybullet_robot.get_joints(), dtype=np.float32))
        for _ in range(20):
            state = env._step_once(hold)
        reading = [
            state.get(robot_obj, f) for f in utils.WRIST_WRENCH_FEATURES
        ]
        assert np.allclose(reading, state.simulator_state["wrist_wrench"])
        assert reading[2] > 1.0
        holds_weight = Predicate("HoldsWeight", [robot_obj.type],
                                 lambda s, o: s.get(o[0], "force_z") > 1.0)
        assert not holds_weight.holds(first, [robot_obj])
        assert holds_weight.holds(state, [robot_obj])
        # The features alone restore the reading.
        env._set_state(task.init)
        env._set_state(State(dict(state.data)))
        assert np.allclose([
            env._get_state().get(robot_obj, f)
            for f in utils.WRIST_WRENCH_FEATURES
        ], reading)
        # A state built without the features reads zero.
        built = utils.create_state_from_dict({
            robot_obj: {
                f: state.get(robot_obj, f)
                for f in robot_obj.type.feature_names
                if f not in utils.WRIST_WRENCH_FEATURES
            }
        })
        assert [built.get(robot_obj, f)
                for f in utils.WRIST_WRENCH_FEATURES] == [0.0] * 6
    finally:
        env.dispose()


def test_the_features_read_zero_without_the_setting() -> None:
    """With the setting off the robot's force and torque features are zero."""
    env = _env()
    try:
        env._set_state(env.get_test_tasks()[0].init)
        state = env._step_once(
            Action(np.array(env._pybullet_robot.get_joints(),
                            dtype=np.float32)))
        assert [state.get(env._robot, f)
                for f in utils.WRIST_WRENCH_FEATURES] == [0.0] * 6
    finally:
        env.dispose()
