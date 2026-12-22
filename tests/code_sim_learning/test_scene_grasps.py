"""What a SceneBase hand can pick up: bodies that move, not fixed ones."""
# pylint: disable=protected-access

import os
from typing import Any, Tuple

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.code_sim_learning.scene_base import scene_base_class
from predicators.envs import create_new_env
from predicators.structs import Action


def _scene(tmp_path: Any, mass: float) -> Tuple[Any, Any]:
    """A Fan scene whose ball is a small block of ``mass`` (0: fixed to the
    world) and whose first switch is a fixed-base URDF; and the level's initial
    state."""
    utils.reset_config({
        "env": "pybullet_fan",
        "num_train_tasks": 1,
        "num_test_tasks": 1,
    })
    env = create_new_env("pybullet_fan", do_cache=False, use_gui=False)
    init = env.get_train_tasks()[0].task.init
    env.dispose()
    names = [o.name for o in init if o.type.name != "robot"]
    base: Any = scene_base_class("pybullet_fan", env.types, str(tmp_path))
    switch = utils.get_env_asset_path(
        os.path.join("urdf", "partnet_mobility", "switch", "102812",
                     "switch.urdf"))

    class Scene(base):  # type: ignore[misc,valid-type]
        """A block and a switch, both away from the hand."""

        @classmethod
        def initialize_pybullet(cls, using_gui: bool) -> Any:
            client, robot, bodies = super().initialize_pybullet(using_gui)
            for name in names:
                bodies[name] = None
            bodies["ball"] = p.createMultiBody(mass,
                                               p.createCollisionShape(
                                                   p.GEOM_BOX,
                                                   halfExtents=[0.02] * 3,
                                                   physicsClientId=client),
                                               basePosition=(3.0, 3.0, 0.5),
                                               physicsClientId=client)
            bodies["switch_0"] = p.loadURDF(switch,
                                            basePosition=(-3.0, 3.0, 0.5),
                                            useFixedBase=True,
                                            physicsClientId=client)
            return client, robot, bodies

    return Scene(use_gui=False), init


@pytest.mark.parametrize("mass", [0.0, 0.05])
def test_closing_fingers_weld_only_a_body_that_moves(tmp_path: Any,
                                                     mass: float) -> None:
    """Fingers that close on a block hold it if it can move.

    On one fixed to the world they hold nothing, so the hand stays free.
    A fixed-base body with a joint (a switch) is no candidate either.
    """
    scene, init = _scene(tmp_path, mass)
    try:
        client = scene._physics_client_id
        robot = scene._pybullet_robot
        joints = np.array(init.joint_positions, dtype=np.float32)
        state = scene.simulate(init, Action(joints))
        block = scene.body("ball")
        candidates = scene._get_object_ids_for_held_check()
        assert candidates == ([block] if mass > 0.0 else [])
        fingers = [
            p.getLinkState(robot.robot_id, link, physicsClientId=client)[0]
            for link in (robot.left_finger_id, robot.right_finger_id)
        ]
        p.resetBasePositionAndOrientation(block,
                                          np.mean(fingers, axis=0),
                                          (0.0, 0.0, 0.0, 1.0),
                                          physicsClientId=client)
        for _ in range(20):
            target = np.array(state.joint_positions, dtype=np.float32)
            for joint in (robot.left_finger_joint_idx,
                          robot.right_finger_joint_idx):
                target[joint] = robot.closed_fingers
            scene._current_observation = scene._get_state()
            state = scene._step_once(Action(target))
            if scene._held_constraint_id is not None:
                break
        assert (scene._held_constraint_id is not None) == (mass > 0.0)
    finally:
        scene.dispose()
