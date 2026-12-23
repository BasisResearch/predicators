"""With ``boil_vary_jug_height`` each jug has its own wall height."""
# pylint: disable=protected-access
from typing import Iterator

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.envs import create_new_env
from predicators.envs.pybullet_boil import PyBulletBoilEnv

_LOW, _HIGH = 0.07, 0.09


@pytest.fixture(name="env")
def _env_fixture() -> Iterator[PyBulletBoilEnv]:
    utils.reset_config({
        "env": "pybullet_boil",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 2,
        "boil_num_jugs_train": [1],
        "boil_num_jugs_test": [2],
        "boil_vary_jug_height": True,
        "boil_jug_height_range_train": [0.12, 0.12],
        "boil_jug_height_range_test": [_LOW, _HIGH],
    })
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    assert isinstance(env, PyBulletBoilEnv)
    yield env
    p.disconnect(env._physics_client_id)


def _wall_top(env: PyBulletBoilEnv, body: int) -> float:
    """Height of the top of a jug body's walls above its bottom."""
    lows, highs = [], []
    for shape in p.getCollisionShapeData(
            body, -1, physicsClientId=env._physics_client_id):
        size, centre = shape[3], shape[5]
        # The handle is the one shape that is off the jug's centre line
        # by more than the walls are.
        if max(abs(centre[0]), abs(centre[1])) > 0.05:
            continue
        lows.append(centre[2] - size[2] / 2)
        highs.append(centre[2] + size[2] / 2)
    return max(highs) - min(lows)


def test_each_jug_is_built_with_the_height_its_state_gives(
        env: PyBulletBoilEnv) -> None:
    """Heights are drawn per jug inside the range, the state shows them
    exactly, and the walls of each body are that tall, while the base and the
    handle keep their place."""
    env.reset("train", 0)
    state = env.get_observation()
    (jug, ) = [o for o in state if o.type.name == "jug"]
    assert state.get(jug, "height") == pytest.approx(env.jug_height)
    standard_z = state.get(jug, "z")

    seen = []
    for task in range(2):
        env.reset("test", task)
        state = env.get_observation()
        jugs = [o for o in state if o.type.name == "jug"]
        assert len(jugs) == 2
        for jug in jugs:
            height = state.get(jug, "height")
            assert _LOW <= height <= _HIGH
            seen.append(height)
            own = next(j for j in env._jugs if j.name == jug.name)
            assert own.id is not None
            assert _wall_top(env, own.id) == pytest.approx(height, abs=1e-6)
            # The origin, which the skills aim from, does not move.
            assert state.get(jug, "z") == pytest.approx(standard_z, abs=2e-3)
    # Independent draws: the jugs are not all one size.
    assert len(set(seen)) > 2

    # Back on the training level the jug is the standard one again.
    env.reset("train", 0)
    state = env.get_observation()
    (jug, ) = [o for o in state if o.type.name == "jug"]
    assert state.get(jug, "height") == pytest.approx(env.jug_height)
    assert _wall_top(env, env._jugs[0].id) == pytest.approx(env.jug_height,
                                                            abs=1e-6)


def test_a_jug_is_full_at_its_own_rim_and_filled_at_the_same_fraction(
        env: PyBulletBoilEnv) -> None:
    """The fill stops when the water is level with the top of the jug's own
    walls, and JugFilled holds from 80 percent of that."""
    env.reset("test", 0)
    state = env.get_observation().copy()
    ratio = env.water_height_to_level_ratio
    for jug in [o for o in state if o.type.name == "jug"]:
        height = state.get(jug, "height")
        capacity = env.jug_water_capacity(state, jug)
        assert capacity == pytest.approx((height - 0.02) * ratio)
        level = 0.0
        filled_from = None
        for _ in range(200):
            env._fill_jug_water(jug, level, state)
            level = state.get(jug, "water_volume")
            if filled_from is None and env._JugFilled_holds(state, [jug]):
                filled_from = level
        assert level == pytest.approx(capacity)
        assert filled_from is not None
        step = env.water_fill_speed
        assert 0.8 * capacity <= filled_from < 0.8 * capacity + step + 1e-9
        # The top of the water is level with the top of the walls.
        water_top = env.jug_floor_thickness + level / ratio
        assert water_top == pytest.approx(height)


def test_without_the_setting_a_jug_has_no_height_feature() -> None:
    """The standard Boil state is unchanged."""
    utils.reset_config({
        "env": "pybullet_boil",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
    })
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    assert isinstance(env, PyBulletBoilEnv)
    try:
        env.reset("train", 0)
        state = env.get_observation()
        (jug, ) = [o for o in state if o.type.name == "jug"]
        assert "height" not in jug.type.feature_names
        assert np.isclose(env.jug_filled_volume(state, jug),
                          env.water_filled_height)
        assert np.isclose(env.jug_water_capacity(state, jug),
                          env.max_jug_water_capacity)
    finally:
        p.disconnect(env._physics_client_id)
