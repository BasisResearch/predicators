"""The boil env keeps each jug's true heat per env instance.

A State hands the same jug Objects to every env that is set to it, so
heat stored on the Object let a second env (the model arm's base-sim
env, a validation env) overwrite the live env's running heat whenever it
was set to a state without the privileged block (an observed view, a
sanitized recording state): the live jug fell off the boil at every
skill invocation under observation noise.
"""

# pylint: disable=protected-access

from typing import Any, Tuple

import numpy as np

from predicators import utils
from predicators.code_sim_learning.rollout_env import dispose_env
from predicators.envs import create_new_env
from predicators.envs.pybullet_boil import PyBulletBoilEnv
from predicators.observation_noise import ObservationNoise
from predicators.run.recording import sanitize_state
from predicators.structs import Action, Object, State


def _heat(env, jug) -> float:
    return env.get_observation().privileged[jug.name]["heat_level"]


def test_a_second_env_never_touches_another_envs_heat() -> None:
    """Setting a second env to a privileged-less copy of the live env's state
    leaves the live env's heat alone, and only the live env's own reset from
    the true state (privileged block included) restores it."""
    utils.reset_config({
        "env": "pybullet_boil",
        "seed": 0,
        "partially_observable": True,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "continual_obs_noise_position": 0.0125,
        "continual_obs_noise_orientation": 0.05,
    })
    live = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    other = create_new_env("pybullet_boil",
                           do_cache=False,
                           use_gui=False,
                           skip_residual_dynamics=True)
    assert isinstance(live, PyBulletBoilEnv)
    assert isinstance(other, PyBulletBoilEnv)
    try:
        live.reset("train", 0)
        state = live.get_observation()
        jug = next(o for o in state if o.type.name == "jug")
        live._heat_levels[jug.name] = 0.95
        state = live.get_observation()
        assert state.privileged == {jug.name: {"heat_level": 0.95}}
        # The derived observable follows the env's own record.
        assert np.isclose(state.get(jug, "bubbling_level"),
                          (0.95 - live.BUBBLING_THRESHOLD) *
                          live.BUBBLING_RAMP)
        zero = Action(np.zeros(live.action_space.shape, dtype=np.float32))

        view = ObservationNoise.from_cfg().perturb(state,
                                                   np.random.default_rng(0))
        assert view.privileged is None
        # The view rebuilds each object with its public type, but heat is
        # keyed by name, so it still names the live env's jug.
        assert any(o.name == jug.name for o in view)
        other.simulate(view, zero)
        assert _heat(live, jug) == 0.95
        other.simulate(sanitize_state(state), zero)
        assert _heat(live, jug) == 0.95
        # The second env's own heat is whatever its state carried: none.
        assert _heat(other, jug) == 0.0
        # The true state (privileged block included) restores a heat.
        other.simulate(state, zero)
        assert _heat(other, jug) == 0.95
        assert _heat(live, jug) == 0.95

        # The live env's own round trip through its true state keeps it.
        live._set_state(live.get_observation())
        assert _heat(live, jug) == 0.95
        live.step(zero)
        assert _heat(live, jug) == 0.95
    finally:
        dispose_env(live)
        dispose_env(other)


def _heating_env(**flags: Any
                 ) -> Tuple[PyBulletBoilEnv, State, Object, Object]:
    """A live boil env with its jug full of water on the burner, and the burner
    switch read as on."""
    utils.reset_config({
        "env": "pybullet_boil",
        "seed": 0,
        "partially_observable": True,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "boil_require_jug_full_to_heatup": True,
        **flags,
    })
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    assert isinstance(env, PyBulletBoilEnv)
    env.reset("train", 0)
    state = env.get_observation().copy()
    jug = next(o for o in state if o.type.name == "jug")
    burner = next(o for o in state if o.type.name == "burner")
    state.set(jug, "x", state.get(burner, "x"))
    state.set(jug, "y", state.get(burner, "y"))
    state.set(jug, "water_volume", env.water_filled_height + 0.1)
    return env, state, jug, burner


def _lit(env: PyBulletBoilEnv, burner: Object, lit: bool) -> None:
    setattr(env, "_is_switch_on", lambda _switch_id: lit)
    setattr(burner, "prev_on", 1.0 if lit else 0.0)


def test_heat_stops_at_the_boil_point_by_default() -> None:
    """With the default settings a jug on a lit burner stops at heat 1.0, keeps
    that heat off the burner, and never spills."""
    env, state, jug, burner = _heating_env()
    try:
        _lit(env, burner, True)
        for _ in range(60):
            env._handle_heating_logic(state)
        assert env._heat_of(jug) == 1.0
        _lit(env, burner, False)
        for _ in range(60):
            env._handle_heating_logic(state)
        assert env._heat_of(jug) == 1.0
        assert env.get_observation().get(env._faucet, "spilled_level") == 0.0
    finally:
        dispose_env(env)


def test_heat_decays_when_nothing_heats_the_jug() -> None:
    """With a decay, a jug loses heat each step the burner is off, down to
    zero, and gains heat as before while the burner is lit."""
    env, state, jug, burner = _heating_env(boil_heat_decay=0.01)
    try:
        env._heat_levels[jug.name] = 0.5
        _lit(env, burner, True)
        env._handle_heating_logic(state)
        assert np.isclose(env._heat_of(jug), 0.5 + env.heating_speed)
        _lit(env, burner, False)
        for _ in range(3):
            env._handle_heating_logic(state)
        assert np.isclose(env._heat_of(jug), 0.5 + env.heating_speed - 0.03)
        for _ in range(100):
            env._handle_heating_logic(state)
        assert env._heat_of(jug) == 0.0
    finally:
        dispose_env(env)


def test_a_jug_boils_over_at_the_set_heat() -> None:
    """With a boil-over heat, the heat passes the boil point with the bubbling
    at 1, and the step that reaches the set heat spills at the jug."""
    env, state, jug, burner = _heating_env(boil_boil_over_heat=1.2)
    try:
        env._heat_levels[jug.name] = 1.2 - 1.5 * env.heating_speed
        _lit(env, burner, True)
        env._handle_heating_logic(state)
        obs = env.get_observation()
        assert env._heat_of(jug) > 1.0
        assert obs.get(jug, "bubbling_level") == 1.0
        assert obs.get(env._faucet, "spilled_level") == 0.0
        assert env._NoWaterSpilled_holds(obs, [])
        env._handle_heating_logic(state)
        obs = env.get_observation()
        assert env._heat_of(jug) == 1.2
        assert obs.get(env._faucet, "spilled_level") > 0.0
        assert not env._NoWaterSpilled_holds(obs, [])
        assert env._spill_xy == (state.get(jug, "x"), state.get(jug, "y"))
        # A reset clears the spill and where it is drawn.
        env.reset("train", 0)
        assert getattr(env, "_spill_xy") is None
        assert env.get_observation().get(env._faucet, "spilled_level") == 0.0
    finally:
        dispose_env(env)
