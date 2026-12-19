"""With ``boil_jug_capacity_at_rim`` a jug is full at its rim."""
# pylint: disable=protected-access
import pybullet as p
import pytest

from predicators import utils
from predicators.envs import create_new_env
from predicators.envs.pybullet_boil import PyBulletBoilEnv


@pytest.mark.parametrize("at_rim", [False, True])
def test_a_jug_fills_to_its_rim_only_when_the_setting_is_on(
        at_rim: bool) -> None:
    """The fill stops at the jug's capacity.

    With the setting on, the capacity is the inner depth of the jug, so
    the top of the water is level with the top of the walls; with it
    off, the water stands 3 cm higher.
    """
    utils.reset_config({
        "env": "pybullet_boil",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "boil_jug_capacity_at_rim": at_rim,
    })
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    assert isinstance(env, PyBulletBoilEnv)
    try:
        env.reset("train", 0)
        state = env.get_observation().copy()
        jug = next(o for o in state if o.type.name == "jug")
        ratio = env.water_height_to_level_ratio
        capacity = env.jug_water_capacity(state, jug)
        assert capacity == pytest.approx(1.0 if at_rim else 1.3)
        level = 0.0
        for _ in range(200):
            env._fill_jug_water(jug, level, state)
            level = state.get(jug, "water_volume")
        assert level == pytest.approx(capacity)
        assert env._JugAtCapacity_holds(state, [jug])
        # Height of the water's top above the top of the jug walls.
        water_top = -env._LIQUID_OFFSET_BELOW_JUG + level / ratio
        above_rim = water_top - env.jug_height / 2
        assert above_rim == pytest.approx(0.0 if at_rim else 0.03)
    finally:
        p.disconnect(env._physics_client_id)
