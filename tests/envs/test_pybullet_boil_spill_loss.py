"""With ``boil_spill_grace_steps`` at 0 the first overflow step spills, and
with ``boil_spill_loses_level`` that spill ends the level as lost."""
# pylint: disable=protected-access
from typing import Any, Iterator, Tuple

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.envs import create_new_env
from predicators.envs.pybullet_boil import PyBulletBoilEnv
from predicators.observation_belief import belief_draw, change_point_belief
from predicators.observation_noise import ObservationNoise
from predicators.structs import Object, State, TaskEvaluator


def _make_env(**flags: Any) -> PyBulletBoilEnv:
    utils.reset_config({
        "env": "pybullet_boil",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "boil_jug_capacity_at_rim": True,
        **flags
    })
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    assert isinstance(env, PyBulletBoilEnv)
    return env


@pytest.fixture(name="strict")
def _strict_fixture() -> Iterator[Tuple[PyBulletBoilEnv, TaskEvaluator]]:
    env = _make_env(boil_spill_grace_steps=0, boil_spill_loses_level=True)
    evaluator = env.get_task("train", 0).evaluator
    assert evaluator is not None
    yield env, evaluator
    p.disconnect(env._physics_client_id)


def _open_faucet(env: PyBulletBoilEnv, jug_under: bool,
                 room: float) -> Tuple[State, Object]:
    """Run the faucet, with ``jug0`` under it or away from it, and with
    ``room`` fill steps left in the jug."""
    state = env.reset("train", 0).copy()
    jug = next(o for o in state if o.type.name == "jug")
    if jug_under:
        x, y = env._faucet_outlet_xy(state, env._faucet)
        state.set(jug, "x", x)
        state.set(jug, "y", y)
    state.set(jug, "water_volume",
              env.jug_water_capacity(state, jug) - room * env.water_fill_speed)
    env._faucet.prev_on = 1.0
    return state, jug


def _pour(env: PyBulletBoilEnv, state: State, steps: int,
          monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply the faucet's law ``steps`` times with its switch on."""
    monkeypatch.setattr(env, "_is_switch_on", lambda _: True)
    for _ in range(steps):
        env._handle_faucet_logic(state)


def test_the_first_overflow_step_loses_the_level(
        strict: Tuple[PyBulletBoilEnv,
                      TaskEvaluator], monkeypatch: pytest.MonkeyPatch) -> None:
    """A jug may be filled to its rim, and one step more loses."""
    env, evaluator = strict
    state, jug = _open_faucet(env, True, 3)
    _pour(env, state, 3, monkeypatch)
    assert state.get(jug, "water_volume") == pytest.approx(
        env.jug_water_capacity(state, jug))
    assert not evaluator.lost(state)
    _pour(env, state, 1, monkeypatch)
    assert state.get(env._faucet,
                     "spilled_level") == pytest.approx(env.water_fill_speed)
    assert evaluator.lost(state) and evaluator.terminated(state)
    assert evaluator.reward([state], None) == 0.0


def test_water_with_no_jug_under_it_loses_the_level(
        strict: Tuple[PyBulletBoilEnv,
                      TaskEvaluator], monkeypatch: pytest.MonkeyPatch) -> None:
    """The first step of water onto the table loses."""
    env, evaluator = strict
    state, _ = _open_faucet(env, False, 3)
    assert not evaluator.lost(state)
    _pour(env, state, 1, monkeypatch)
    assert evaluator.lost(state)


def test_the_goal_states_the_rules_that_are_on() -> None:
    """Each losing rule is in the goal text only when its setting is on."""
    spill = "Any spilled water loses the level."
    for falls in (False, True):
        for loses in (False, True):
            env = _make_env(boil_jug_breaks_on_fall=falls,
                            boil_spill_loses_level=loses)
            task = env.get_task("train", 0)
            assert task.goal_nl is not None
            assert ("glass" in task.goal_nl) == falls
            assert (spill in task.goal_nl) == loses
            assert (task.evaluator is not None) == (falls or loses)
            p.disconnect(env._physics_client_id)


@pytest.mark.parametrize("exact", [False, True])
def test_a_dry_table_does_not_look_lost_mid_level(exact: bool) -> None:
    """A rehearsal starts from draws of the belief over the noisy frames.

    With an exact spill reading, no draw of a level without a spill is
    lost, and the noise text says which readings have noise. With a
    noisy one, many draws are.
    """
    env = _make_env(
        boil_spill_grace_steps=0,
        boil_spill_loses_level=True,
        continual_obs_noise_scalar=0.07,
        continual_obs_exact_features=["spilled_level"] if exact else [])
    evaluator = env.get_task("train", 0).evaluator
    assert evaluator is not None
    state = env.reset("train", 0)
    noise = ObservationNoise.from_cfg()
    rng = np.random.default_rng(0)
    frames = [noise.perturb(state, rng) for _ in range(6)]
    belief = change_point_belief(frames, noise, 6, 0.05)
    lost = [evaluator.lost(belief_draw(belief, rng)) for _ in range(50)]
    assert any(lost) != exact
    jug = next(o for o in state if o.type.name == "jug")
    assert noise.feature_sigma(jug.type, "water_volume") == 0.07
    assert ("spilled_level, discrete features" in noise.describe()) == exact
    assert ("spilled_level and any" in noise.describe()) != exact
    p.disconnect(env._physics_client_id)
