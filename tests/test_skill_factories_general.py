"""The general skill library: the factory pick, place, push and move-to with
every target pose given as parameters."""
# pylint: disable=protected-access
from typing import Any, Dict, Iterator

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.envs import create_new_env
from predicators.envs.pybullet_boil import PyBulletBoilEnv
from predicators.ground_truth_models import get_gt_options
from predicators.ground_truth_models.skill_factories import \
    GENERAL_SKILL_NAMES, check_skill_library, general
from predicators.structs import ParameterizedOption, State

_BOIL_FLAGS: Dict[str, Any] = {
    "env": "pybullet_boil",
    "seed": 0,
    "num_train_tasks": 1,
    "num_test_tasks": 1,
    "boil_num_jugs_train": [1],
    "boil_num_jugs_test": [1],
    "skill_phase_use_motion_planning": True,
    "pybullet_ik_validate": False,
    "pybullet_solver_residual_threshold": 0.0,
}


@pytest.fixture(name="env")
def _env_fixture() -> Iterator[PyBulletBoilEnv]:
    utils.reset_config({**_BOIL_FLAGS, "skill_library": "general"})
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    assert isinstance(env, PyBulletBoilEnv)
    yield env
    p.disconnect(env._physics_client_id)


def _run(env: PyBulletBoilEnv, option: ParameterizedOption, state: State,
         params: Any) -> State:
    """Run one skill of the library to its end."""
    robot = next(o for o in state if o.type.name == "robot")
    values = np.array(params, dtype=np.float32)
    assert option.params_space.contains(values)
    grounded = option.ground([robot], values)
    assert grounded.initiable(state)
    for step in range(150):
        if step > 0 and grounded.terminal(state):
            return state
        state = env.step(grounded.policy(state))
    raise AssertionError(f"{option.name} did not end in 150 steps")


def test_general_is_a_skill_library_value() -> None:
    """The setting accepts the third library name."""
    assert check_skill_library("general") == "general"


def test_library_contents(env: PyBulletBoilEnv) -> None:
    """The library is the six named skills.

    Each takes only the robot, so no skill reads a target object.
    """
    options = {o.name: o for o in get_gt_options(env.get_name())}
    assert tuple(sorted(options)) == GENERAL_SKILL_NAMES
    for option in options.values():
        assert [t.name for t in option.types] == ["robot"]
    sizes = {
        name: option.params_space.shape[0]
        for name, option in options.items()
    }
    assert sizes == {
        "MoveTo": 5,
        "Pick": 6,
        "Place": 5,
        "Push": 6,
        "Release": 1,
        "Wait": 1
    }
    # Positions span the env's workspace.
    low, high = options["Pick"].params_space.low, options[
        "Pick"].params_space.high
    assert low[:3] == pytest.approx([env.x_lb, env.y_lb, env.z_lb])
    assert high[:3] == pytest.approx([env.x_ub, env.y_ub, env.z_ub])
    # travel_z has the range of z.
    assert (low[4], high[4]) == pytest.approx((env.z_lb, env.z_ub))


def test_yaw_of_a_full_turn_is_accepted(env: PyBulletBoilEnv) -> None:
    """A yaw outside -pi..pi is valid and means the wrapped angle: a switch's
    rot + pi / 2 needs no wrapping by the caller."""
    options = {o.name: o for o in get_gt_options(env.get_name())}
    for name in ("MoveTo", "Pick", "Place", "Push"):
        space = options[name].params_space
        assert space.low[3] == pytest.approx(-2 * np.pi)
        assert space.high[3] == pytest.approx(2 * np.pi)
    state = env.reset("train", 0)
    faucet = next(o for o in state if o.type.name == "faucet")
    switch = env.get_switch(state, faucet)
    yaw = state.get(switch, "rot") + np.pi / 2
    turned = yaw + 2 * np.pi if yaw < 0 else yaw - 2 * np.pi
    state = _run(env, options["Push"], state, [
        state.get(switch, "x") - np.sin(yaw) * 0.07,
        state.get(switch, "y") - np.cos(yaw) * 0.07,
        state.get(switch, "z") + 0.1, turned, 0.65, 0.07
    ])
    assert state.get(faucet, "is_on") > 0.5


def test_the_composite_library_is_unchanged() -> None:
    """The default library still gives Boil its own skills, with the parameters
    they had."""
    utils.reset_config(_BOIL_FLAGS)
    options = {o.name: o for o in get_gt_options("pybullet_boil")}
    assert {"PickJug", "Place", "SwitchFaucetOn", "Wait"} <= set(options)
    assert options["PickJug"].params_space.shape == (1, )
    assert options["SwitchFaucetOn"].params_space.shape == (2, )
    assert [t.name for t in options["PickJug"].types] == ["robot", "jug"]


def test_pick_place_and_push_from_poses(env: PyBulletBoilEnv) -> None:
    """Pick grasps a jug at a handle pose given as numbers, Place sets it down
    where it is told, and Push slides the faucet switch."""
    options = {o.name: o for o in get_gt_options(env.get_name())}
    state = env.reset("train", 0)
    jug = next(o for o in state if o.type.name == "jug")
    faucet = next(o for o in state if o.type.name == "faucet")
    rot = state.get(jug, "rot")
    handle_x = state.get(jug, "x") + np.cos(rot) * env.jug_handle_offset
    handle_y = state.get(jug, "y") + np.sin(rot) * env.jug_handle_offset
    jug_z = state.get(jug, "z")
    state = _run(env, options["Pick"], state, [
        handle_x, handle_y, jug_z + 0.055, rot, jug_z + 0.16, env.open_fingers
    ])
    assert state.get(jug, "is_held") > 0.5
    # The lift is 3 cm.
    assert state.get(jug, "z") - jug_z == pytest.approx(0.03, abs=0.012)

    hand_above_jug = state.get(
        next(o for o in state if o.type.name == "robot"), "z") - state.get(
            jug, "z")
    state = _run(env, options["Place"], state,
                 [0.78, 1.31, jug_z + hand_above_jug + 0.003, -1.53, 0.62])
    assert state.get(jug, "is_held") < 0.5
    # The jug's centre, not the hand, is at the target.
    assert state.get(jug, "x") == pytest.approx(0.78, abs=0.015)
    assert state.get(jug, "y") == pytest.approx(1.31, abs=0.015)
    assert state.get(jug, "z") == pytest.approx(jug_z, abs=5e-3)

    switch = env.get_switch(state, faucet)
    assert state.get(faucet, "is_on") < 0.5
    push_yaw = state.get(switch, "rot") + np.pi / 2
    state = _run(env, options["Push"], state, [
        state.get(switch, "x") - np.sin(push_yaw) * 0.07,
        state.get(switch, "y") - np.cos(push_yaw) * 0.07,
        state.get(switch, "z") + 0.1, push_yaw, 0.65, 0.07
    ])
    assert state.get(faucet, "is_on") > 0.5


def test_push_that_stops_against_the_part_is_complete(
        env: PyBulletBoilEnv) -> None:
    """A Push that asks for more distance than the switch can travel moves the
    switch to its stop and ends without a failure."""
    options = {o.name: o for o in get_gt_options(env.get_name())}
    state = env.reset("train", 0)
    faucet = next(o for o in state if o.type.name == "faucet")
    switch = env.get_switch(state, faucet)
    yaw = state.get(switch, "rot") + np.pi / 2
    # At this height the hand meets the side of the switch, and the switch
    # stops it about 12 cm into the 25 cm push.
    state = _run(env, options["Push"], state, [
        state.get(switch, "x") - np.sin(yaw) * 0.1,
        state.get(switch, "y") - np.cos(yaw) * 0.1,
        state.get(switch, "z") + 0.06, yaw, 0.65, 0.25
    ])
    assert state.get(faucet, "is_on") > 0.5


@pytest.mark.parametrize("moved, distance, done", [
    (0.0, 0.12, False),
    (0.015, 0.12, False),
    (0.025, 0.12, True),
    (0.09, 0.12, True),
    (0.004, 0.01, False),
    (0.006, 0.01, True),
])
def test_push_moved_from_start(env: PyBulletBoilEnv, moved: float,
                               distance: float, done: bool) -> None:
    """A stopped push is complete when the hand has moved 2 cm, or half of a
    shorter push, along the push direction."""
    state = env.reset("train", 0).copy()
    robot = next(o for o in state if o.type.name == "robot")
    yaw = 0.7
    x, y = state.get(robot, "x"), state.get(robot, "y")
    params = np.array([
        x - np.sin(yaw) * moved, y - np.cos(yaw) * moved, 0.5, yaw, 0.65,
        distance
    ],
                      dtype=np.float32)
    # The float32 parameters carry about 1e-7 m of rounding; no case
    # sits that close to its bound.
    assert general._push_moved_from_start(  # pylint: disable=protected-access
        state, [robot], params, None) is done  # type: ignore[arg-type]


def _press_twice(at_home_joints: bool) -> Any:
    """Push a Fan switch on, off, then on again, with the given setting.

    Returns the steps each push took to flip the switch, and how far the
    arm's joints ended from the level's start after each.
    """
    utils.reset_config({
        "env": "pybullet_fan",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "skill_library": "general",
        "skill_phase_use_motion_planning": True,
        "pybullet_ik_validate": False,
        "pybullet_birrt_path_subsample_ratio": 2,
        "skill_push_end_at_home_joints": at_home_joints,
    })
    env = create_new_env("pybullet_fan", do_cache=False, use_gui=False)
    push = {o.name: o for o in get_gt_options("pybullet_fan")}["Push"]
    state = env.reset("train", 0)
    assert isinstance(state, utils.PyBulletState)
    robot = next(o for o in state if o.type.name == "robot")
    switch = min((o for o in state if o.type.name == "switch"),
                 key=lambda o: float(state.get(o, "x")))
    x, y, z = (float(state.get(switch, f)) for f in "xyz")
    start = np.array(state.joint_positions)
    flips, gaps = [], []
    for dy, yaw in ((-0.08, 0.0), (0.07, np.pi), (-0.08, 0.0)):
        params = np.array([x, y + dy, z + 0.1, yaw, z + 0.2, 0.1],
                          dtype=np.float32)
        grounded = push.ground([robot], params)
        assert grounded.initiable(state)
        was_on = state.get(switch, "is_on")
        flip = None
        for step in range(150):
            if step > 0 and grounded.terminal(state):
                break
            state = env.step(grounded.policy(state))
            if flip is None and state.get(switch, "is_on") != was_on:
                flip = step + 1
        assert isinstance(state, utils.PyBulletState)
        flips.append(flip)
        gaps.append(
            float(np.abs(np.array(state.joint_positions) - start).max()))
    p.disconnect(env._physics_client_id)  # type: ignore[attr-defined]
    return flips, gaps


def test_push_ends_at_home_joints() -> None:
    """With the setting, a press leaves the arm in the level's start posture,
    so the same press takes as long the second time.

    Without it the hand comes back but the joints do not.
    """
    flips, gaps = _press_twice(True)
    assert None not in flips
    assert max(gaps) < 0.02
    assert abs(flips[0] - flips[2]) <= 1
    _, plain_gaps = _press_twice(False)
    assert max(plain_gaps) > 0.5
