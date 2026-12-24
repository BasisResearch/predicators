"""Tests for the corrected fit (``code_sim_learning_corrected_fit``): settled
starts, recorded switches and joint draws."""
# pylint: disable=protected-access
import pickle
from typing import Any, Dict, List, Tuple

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.code_sim_learning import corrected_fit as corrected_mod
from predicators.code_sim_learning import orchestrator as orchestrator_mod
from predicators.code_sim_learning import switch_fit as switch_mod
from predicators.code_sim_learning.config import SysIdConfig
from predicators.code_sim_learning.fit_space import ParamSpec
from predicators.code_sim_learning.joint_draws import WalkConfig, draw_jointly
from predicators.code_sim_learning.orchestrator import run_rollout_sysid
from predicators.code_sim_learning.parameter_belief import ParameterBelief, \
    joint_belief
from predicators.code_sim_learning.replay_handling import ReplayHandling, \
    active_handling, handled_replays
from predicators.code_sim_learning.replay_reuse import active_store, \
    reuse_replays
from predicators.code_sim_learning.rollout_objective import compute_rollout_sse
from predicators.code_sim_learning.scene_base import scene_base_class
from predicators.code_sim_learning.settled_starts import limited_settle, \
    settled_starts
from predicators.code_sim_learning.switch_fit import change_error, \
    fit_switches, switch_roles
from predicators.envs import create_new_env
from predicators.observation_noise import ObservationNoise
from predicators.structs import Action, Object, State, Type

_SPECS = [
    ParamSpec("push", 0.2, lo=0.0, hi=0.6),
    ParamSpec("delay", 6.0, lo=0.0, hi=10.0),
]
_FEATURES = {"ball": ["x", "y"], "switch": ["is_on"]}
# A made-up world's values, which the tests recover.
_PUSH, _DELAY = 0.4, 2.5
# A small fit: every stage runs, each with few points.
_SMALL = {
    "belief_joint_draws": 8,
    "belief_line_max_evals": 6,
    "code_sim_learning_prior_spans_bounds": True,
    "code_sim_learning_interval_belief": True,
    "code_sim_learning_rollout_grid_seed_points": 3,
    "code_sim_learning_rollout_grid_sweep_passes": 1,
    "code_sim_learning_rollout_grid_refine_evals": 1,
    "code_sim_learning_rollout_global_design_points": 6,
    "code_sim_learning_rollout_global_starts": 1,
}


@pytest.fixture(name="world")
def _world(tmp_path: Any) -> Any:
    """A factory of scenes in which a switch turns on after a delay and pushes
    a ball while it is on, and two noisy recordings of it."""
    utils.reset_config({
        "env": "pybullet_fan",
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "continual_obs_noise_position": 0.002,
        "continual_obs_noise_declared": True,
        "agent_validation_parallel_workers": 4,
    })
    env: Any = create_new_env("pybullet_fan", do_cache=False, use_gui=False)
    init = env.get_train_tasks()[0].task.init.copy()
    names = [o.name for o in init if o.type.name != "robot"]
    switches = [o for o in init if o.type.name == "switch"]
    for switch in switches:
        init.set(switch, "is_on", 0.0)
    base: Any = scene_base_class("pybullet_fan", env.types, str(tmp_path))

    class Scene(base):  # type: ignore[misc,valid-type]
        """A ball that a delayed switch pushes."""
        AGENT_PARAM_SPECS = _SPECS

        @classmethod
        def initialize_pybullet(cls, using_gui: bool) -> Any:
            client, robot, bodies = super().initialize_pybullet(using_gui)
            for name in names:
                bodies[name] = None
            shape = p.createCollisionShape(p.GEOM_SPHERE,
                                           radius=0.04,
                                           physicsClientId=client)
            bodies["ball"] = p.createMultiBody(0.05,
                                               shape,
                                               physicsClientId=client)
            return client, robot, bodies

        def _set_state(self, state: State) -> None:
            super()._set_state(state)
            self._count = 0  # pylint: disable=attribute-defined-outside-init

        def _domain_specific_step(self) -> None:
            self._count += 1  # pylint: disable=attribute-defined-outside-init
            if self._count > self.agent_param("delay"):
                for switch in switches:
                    self._feature_store[(switch.name, "is_on")] = 1.0
            if self._feature_store[(switches[0].name, "is_on")] < 0.5:
                return
            ball, client = self.body("ball"), self._physics_client_id
            velocity = p.getBaseVelocity(ball, physicsClientId=client)[0]
            p.resetBaseVelocity(ball,
                                (velocity[0] + 0.1 * self.agent_param("push"),
                                 0.0, velocity[2]),
                                physicsClientId=client)

    def factory() -> Any:
        return Scene(use_gui=False)

    noise, rng = ObservationNoise(position=0.002), np.random.default_rng(0)
    recorder = factory()
    trajectories: List[Any] = []
    for steps in (6, 8):
        recorder.apply_physical_param_overrides({
            "push": _PUSH,
            "delay": _DELAY
        })
        recorder._set_state(init)
        action = Action(
            np.asarray(recorder._pybullet_robot.get_joints(),
                       dtype=np.float32))
        states = [init] + [
            noise.perturb(recorder.step(action).copy(), rng)
            for _ in range(steps)
        ]
        trajectories.append((states, [action] * steps))
    p.disconnect(recorder._physics_client_id)
    p.disconnect(env._physics_client_id)
    yield factory, trajectories
    utils.reset_config({})


def _shrink(monkeypatch: pytest.MonkeyPatch, **flags: Any) -> None:
    """A small corrected fit, replayed in forked children."""
    monkeypatch.setattr(corrected_mod, "_MIN_WALKERS", 12)
    monkeypatch.setattr(corrected_mod, "_WALK", WalkConfig(12, 3, 2))
    monkeypatch.setattr(switch_mod, "_CANDIDATES", 12)
    utils.update_config({
        **_SMALL, "code_sim_learning_corrected_fit": True,
        **flags
    })


def _far_points() -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    base = {s.name: s.init_value for s in _SPECS}
    return base, [{
        **base, s.name: float(v)
    } for s in _SPECS for v in (s.lo or 0.0, s.hi or 0.0)]


def test_switch_parameters_are_found_and_fitted_to_the_changes(
        world: Any) -> None:
    """The delay acts on the ball only through the switch, so it is fitted to
    the step at which the recorded switch turns on; the push is not."""
    factory, trajectories = world
    base, ends = _far_points()
    config = SysIdConfig.from_cfg()
    roles = switch_roles(factory, trajectories, _SPECS, ends, base, _FEATURES,
                         None, config)
    assert roles.switches == ("delay", )
    assert roles.readings == {"switch": ["is_on"]}
    assert roles.scored == {"ball": ["x", "y"]}
    assert roles.follow
    fit = fit_switches(factory, trajectories, [_SPECS[1]],
                       (np.array([0.0]), np.array([10.0])), base,
                       roles.readings, None, config, 16, 0)
    assert 2.0 <= fit.best["delay"] < 3.0
    assert len(fit.draws) == 16
    assert 1.0 <= np.median([draw["delay"] for draw in fit.draws]) < 4.0


def test_followed_replays_take_the_recorded_switch(world: Any) -> None:
    """At a wrong delay, a replay that follows the recorded switch still moves
    the ball as recorded; a held parameter overrides the scored point's."""
    factory, trajectories = world
    late = {"push": _PUSH, "delay": 9.0}
    names, ball = ["push", "delay"], {"ball": ["x"]}

    def score(point: Dict[str, float]) -> float:
        return compute_rollout_sse(factory, trajectories, point, ball, names)

    own = score(late)
    follow = tuple(
        sorted(o.name for o in trajectories[0][0][0]
               if o.type.name == "switch"))
    with handled_replays(ReplayHandling(follow=follow)):
        followed = score(late)
    with handled_replays(ReplayHandling(held=(("delay", _DELAY), ))):
        held = score(late)
    assert active_handling() == ReplayHandling()
    assert followed < 0.2 * own
    assert held == score({**late, "delay": _DELAY})


def test_stored_replays_are_keyed_by_their_handling(world: Any) -> None:
    """A replay under one handling never answers for another."""
    factory, trajectories = world
    point = {"push": _PUSH, "delay": 9.0}
    names = ["push", "delay"]
    handlings = [
        ReplayHandling(),
        ReplayHandling(settled=True),
        ReplayHandling(follow=tuple(
            sorted(o.name for o in trajectories[0][0][0]
                   if o.type.name == "switch"))),
        ReplayHandling(held=(("delay", 1.0), )),
    ]

    def scores() -> List[float]:
        out = []
        for handling in handlings:
            with handled_replays(handling):
                out.append(
                    compute_rollout_sse(factory, trajectories, point,
                                        _FEATURES, names))
        return out

    plain = scores()
    with reuse_replays(True, True):
        store = active_store()
        assert store is not None
        keys = set()
        for handling in handlings:
            with handled_replays(handling):
                keys.add(
                    store.scoring_key(factory, _FEATURES, None,
                                      SysIdConfig.from_cfg(), point))
        assert len(keys) == len(handlings)
        assert scores() == plain
        assert scores() == plain
    assert len({plain[0], plain[2], plain[3]}) == 3


def test_whole_fit_cache_is_keyed_by_the_flag(
        world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Switching the corrected fit on never returns a standard fit from the
    cache, nor the reverse, and off it runs none of the corrected code."""
    factory, trajectories = world
    calls: List[str] = []

    def core(kind: str) -> Any:

        def run(*_args: Any, **_kwargs: Any) -> Any:
            calls.append(kind)
            return orchestrator_mod._FitComputation(
                fit_result=orchestrator_mod._init_point_fit_result(
                    _SPECS, 0.05),
                report={},
                num_survivors=0)

        return run

    monkeypatch.setattr(orchestrator_mod, "_compute_fit", core("standard"))
    monkeypatch.setattr(orchestrator_mod, "_compute_corrected_fit",
                        core("corrected"))
    cache: Dict[Any, Any] = {}
    for flag in (False, True, False, True):
        utils.update_config({
            **_SMALL, "code_sim_learning_corrected_fit": flag
        })
        run_rollout_sysid(factory,
                          trajectories,
                          _SPECS,
                          _FEATURES,
                          fit_cache=cache,
                          fit_cache_key="v1")
    assert calls == ["standard", "corrected"]
    assert len(cache) == 2


def test_corrected_fit_recovers_both_kinds_of_parameter(
        world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole corrected fit, and that reusing replays changes nothing."""
    factory, trajectories = world
    out = []
    for reuse in (False, True):
        _shrink(monkeypatch, code_sim_learning_reuse_replays=reuse)
        out.append(run_rollout_sysid(factory, trajectories, _SPECS, _FEATURES))
    plain, reused = out[0], out[1]
    assert plain.fitted == reused.fitted
    assert repr(plain.belief) == repr(reused.belief)
    assert repr(plain.report) == repr(reused.report)
    assert abs(plain.fitted["push"] - _PUSH) < 0.1
    assert 2.0 <= plain.fitted["delay"] < 3.0
    assert plain.applied == plain.fitted
    assert set(plain.report) == {"push", "delay"}
    belief = plain.belief
    assert belief is not None and belief.samples is not None
    assert belief.num_draws == 8 and len(belief.samples) == 12
    lo, hi = belief.interval("push", 0.95)
    assert lo < _PUSH < hi


def test_no_time_left_still_gives_a_belief(
        world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without time for the joint draws the belief comes from the lines, and
    the report says so."""
    factory, trajectories = world
    monkeypatch.setattr(corrected_mod, "draw_jointly", lambda *_a, **_k: None)
    _shrink(monkeypatch)
    outcome = run_rollout_sysid(factory, trajectories, _SPECS, _FEATURES)
    assert outcome.belief is not None and outcome.belief.num_draws == 8
    assert "ran out" in outcome.fit_result.search_note


_BALL = Type("ball", ["x", "y", "z", "yaw"], angular_features=["yaw"])


def _states(values: Any) -> List[State]:
    ball = Object("ball0", _BALL)
    return [State({ball: np.array(v, dtype=float)}) for v in values]


def test_settling_stays_within_the_noise() -> None:
    """A resting body takes a settled pose up to two noise widths away; beyond
    that every body keeps its reading, and so does a moving body."""
    noise = ObservationNoise(position=0.005, orientation=0.02)
    still = _states([[0.0, 0.0, 0.1, 0.0]] * 9)
    ball = next(iter(still[0]))

    def settled(*pose: float) -> np.ndarray:
        return limited_settle(still, {"ball0": np.array(pose)}, noise)[ball]

    assert np.allclose(settled(0.0, 0.0, 0.092, 0.03), [0, 0, 0.092, 0.03])
    # A turn is measured the short way round.
    assert np.allclose(settled(0, 0, 0.1, 2 * np.pi - 0.01),
                       [0, 0, 0.1, -0.01])
    assert np.allclose(settled(0.0, 0.0, 0.085, 0.0), [0, 0, 0.1, 0])
    assert np.allclose(settled(0.0, 0.0, 0.1, 0.05), [0, 0, 0.1, 0])
    moving = _states([[0.02 * i, 0.0, 0.1, 0.0] for i in range(9)])
    ball = next(iter(moving[0]))
    kept = limited_settle(moving, {"ball0": np.array([0.0, 0.0, 0.095, 0.0])},
                          noise)
    assert np.allclose(kept[ball], [0, 0, 0.1, 0])


def test_settled_starts_leave_the_recordings_alone(world: Any) -> None:
    """Only the start of a copy changes."""
    factory, trajectories = world
    before = pickle.dumps([s[0].data for s, _ in trajectories])
    out = settled_starts(factory, trajectories,
                         ObservationNoise(position=0.002))
    assert pickle.dumps([s[0].data for s, _ in trajectories]) == before
    for (new, actions), (old, old_actions) in zip(out, trajectories):
        assert new is not old and actions is old_actions
        assert all(a is b for a, b in zip(new[1:], old[1:]))


@pytest.mark.parametrize("replayed,error", [
    ([0, 0, 1, 1, 1, 1], 0.0),
    ([0, 0, 0, 0, 1, 1], 0.2),
    ([0, 0, 0, 0, 0, 0], 1.0),
    ([1, 1, 1, 1, 0, 0], 2.0),
    ([0, 0, 1, 1, 0, 0], 1.0),
])
def test_change_error(replayed: List[int], error: float) -> None:
    """A late change costs its delay, a missed or an extra one costs one."""
    recorded = np.array([0, 0, 1, 1, 1, 1])
    got, count = change_error(recorded, np.array(replayed))
    assert np.isclose(got, error) and count == 1


def test_joint_draws_follow_a_trade_off() -> None:
    """Recordings that fix only the sum of two parameters give draws spread
    along that line, not across it."""
    specs = [ParamSpec(n, 0.5, lo=0.0, hi=1.0) for n in ("a", "b")]
    box = (np.zeros(2), np.ones(2))
    prior = (np.full(2, 0.5), np.ones(2))

    def residuals(points: List[Dict[str, float]]) -> List[np.ndarray]:
        return [np.array([(q["a"] + q["b"] - 1.0) / 0.02]) for q in points]

    def sses(points: List[Dict[str, float]]) -> List[float]:
        return [float(r @ r) for r in residuals(points)]

    draws = draw_jointly(specs, box, prior, [{
        "a": 0.5,
        "b": 0.5
    }], residuals, sses, 1.0, 32, 0)
    assert draws is not None and not draws.cut_short
    rows = np.array([[q["a"], q["b"]] for q in draws.points])
    assert len(np.unique(rows, axis=0)) >= 16
    assert np.std(rows.sum(axis=1)) < 0.05
    assert np.std(rows[:, 0] - rows[:, 1]) > 0.3
    assert rows.min() >= 0.0 and rows.max() <= 1.0
    assert draw_jointly(specs,
                        box,
                        prior, [{
                            "a": 0.5,
                            "b": 0.5
                        }],
                        residuals,
                        sses,
                        1.0,
                        32,
                        0,
                        deadline=0.0) is None


def test_joint_belief_survives_a_resume_and_keeps_its_pairs() -> None:
    """The saved belief comes back whole, and fresh and widened draws keep the
    combinations the sets hold."""
    specs = [
        ParamSpec("a", 0.5, lo=0.0, hi=1.0),
        ParamSpec("b", 1.0, lo=0.1, hi=10.0, scale="log"),
    ]
    a = np.random.default_rng(0).uniform(0.3, 0.7, 32)
    rows = np.stack([a, np.exp(2 * a - 1)], 1)
    belief = joint_belief(
        specs, (np.array([0.0, np.log(0.1)]), np.array([1.0, np.log(10.0)])), {
            "a": 0.5,
            "b": 1.0
        }, rows, 16, 4.0, 0.01, 0.0, 100)
    saved = pickle.loads(pickle.dumps(belief.to_dict()))
    assert repr(ParameterBelief.from_dict(saved)) == repr(belief)
    fresh = belief.sample(np.random.default_rng(1), 50)
    assert all(np.isclose(d["b"], np.exp(2 * d["a"] - 1)) for d in fresh)
    wide = belief.inflated(4.0)
    assert wide.samples is not None
    assert np.std(wide.samples[:, 0]) > np.std(a)
    order = np.argsort(wide.samples[:, 0])
    assert np.all(np.diff(wide.samples[order, 1]) >= 0)
    # A belief saved before the field existed has independent factors.
    del saved["samples"]
    assert ParameterBelief.from_dict(saved).samples is None
