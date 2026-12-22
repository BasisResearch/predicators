"""Tests for reusing a fit's replays between points that cannot differ on them
(``replay_reuse``)."""
# pylint: disable=protected-access
import copy
import json
import pickle
from typing import Any, Dict, List, Tuple

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.code_sim_learning import rollout_objective
from predicators.code_sim_learning.fit_space import ParamSpec
from predicators.code_sim_learning.orchestrator import run_rollout_sysid
from predicators.code_sim_learning.physics_reuse import PhysicsPlan, PhysicsUse
from predicators.code_sim_learning.replay_reuse import SegmentPhysics, \
    TracedParams, active_store, reuse_replays
from predicators.code_sim_learning.rollout_env import num_rollouts_run
from predicators.code_sim_learning.rollout_objective import \
    compute_rollout_sse, rollout_residuals_by_point
from predicators.code_sim_learning.scene_base import scene_base_class
from predicators.envs import create_new_env
from predicators.structs import Action, State

_SPECS = [
    ParamSpec("ball_mass", 0.05, lo=0.01, hi=0.2),
    ParamSpec("push", 0.2, lo=0.0, hi=0.6),
    ParamSpec("late_push", 0.2, lo=0.0, hi=0.6),
    ParamSpec("unused", 0.5, lo=0.0, hi=1.0),
]


def _world(tmp_path: Any, **members: Any) -> Tuple[Any, List[Any]]:
    """A factory of ball scenes with two mechanisms, and three recordings of
    the ball: one in which the second mechanism never acts."""
    utils.reset_config({
        "env": "pybullet_fan",
        "num_train_tasks": 1,
        "num_test_tasks": 1,
    })
    env: Any = create_new_env("pybullet_fan", do_cache=False, use_gui=False)
    init = env.get_train_tasks()[0].task.init
    names = [o.name for o in init if o.type.name != "robot"]
    base: Any = scene_base_class("pybullet_fan", env.types, str(tmp_path))

    class Scene(base):  # type: ignore[misc,valid-type]
        """A ball that one force pushes from the start, and another once it has
        moved far enough."""
        AGENT_PARAM_SPECS = _SPECS

        @classmethod
        def initialize_pybullet(cls, using_gui: bool) -> Any:
            client, robot, bodies = super().initialize_pybullet(using_gui)
            for name in names:
                bodies[name] = None
            bodies["ball"] = p.createMultiBody(0.05,
                                               p.createCollisionShape(
                                                   p.GEOM_SPHERE,
                                                   radius=0.04,
                                                   physicsClientId=client),
                                               physicsClientId=client)
            return client, robot, bodies

        def _domain_specific_step(self) -> None:
            ball = self.body("ball")
            client = self._physics_client_id
            x = p.getBasePositionAndOrientation(ball,
                                                physicsClientId=client)[0][0]
            push = self.agent_param("push")
            if x > start_x + 0.02:
                push += self.agent_param("late_push")
            velocity = p.getBaseVelocity(ball, physicsClientId=client)[0]
            p.resetBaseVelocity(ball,
                                (velocity[0] + 0.1 * push, 0.0, velocity[2]),
                                physicsClientId=client)

    for name, member in members.items():
        setattr(Scene, name, member)
    ball = next(o for o in init if o.name == "ball")
    start_x = init.get(ball, "x")

    def factory() -> Any:
        return Scene(use_gui=False)

    recorder = factory()
    trajectories: List[Any] = []
    for push, steps in ((0.0, 4), (0.3, 8), (0.5, 6)):
        recorder.apply_physical_param_overrides({"push": push})
        recorder._set_state(init)
        action = Action(recorder._pybullet_robot.get_joints())
        action = Action(np.asarray(action.arr, dtype=np.float32))
        states: List[State] = [init] + [
            recorder.step(action).copy() for _ in range(steps)
        ]
        trajectories.append((states, [action] * steps))
    p.disconnect(recorder._physics_client_id)
    p.disconnect(env._physics_client_id)
    return factory, trajectories


_FEATURES = {"ball": ["x", "y"]}
_NAMES = [spec.name for spec in _SPECS]


def _points() -> List[Dict[str, float]]:
    """A base point and two moves of each parameter on its own."""
    base = {spec.name: spec.init_value for spec in _SPECS}
    return [base] + [{
        **base, spec.name: spec.init_value * scale
    } for spec in _SPECS for scale in (0.5, 1.5)]


@pytest.mark.parametrize("workers", [0, 3])
@pytest.mark.parametrize("physics", [False, True])
def test_reused_residuals_are_the_replayed_ones(tmp_path: Any, workers: int,
                                                physics: bool) -> None:
    """Every point's residuals are the same to the bit with and without reuse,
    in one process and in forked children, with fewer replays."""
    factory, trajectories = _world(tmp_path)
    utils.update_config({"agent_validation_parallel_workers": workers})

    def score() -> Tuple[List[np.ndarray], List[float], int]:
        before = num_rollouts_run()
        base, *moved = _points()
        first = rollout_residuals_by_point(factory, trajectories, [base],
                                           _FEATURES, _NAMES)
        rest = rollout_residuals_by_point(factory, trajectories, moved,
                                          _FEATURES, _NAMES)
        sses = [
            compute_rollout_sse(factory, trajectories, point, _FEATURES,
                                _NAMES) for point in moved[-2:]
        ]
        return first + rest, sses, num_rollouts_run() - before

    plain, plain_sses, plain_count = score()
    with reuse_replays(True, physics):
        reused, reused_sses, count = score()
    assert active_store() is None
    assert all(np.array_equal(a, b) for a, b in zip(plain, reused))
    assert plain_sses == reused_sses
    # The moves that matter do differ.
    assert not np.array_equal(plain[0], plain[3])
    assert plain_count == 11 * 3
    # The base, mass and push on every recording; the late push only where
    # the ball gets that far; the unused parameter nowhere.
    assert count < 3 * 5 + 2 * 2 + 1
    utils.reset_config({})


def test_a_model_that_stores_its_parameters_itself_is_replayed(
        tmp_path: Any) -> None:
    """Where reads could go unseen, no replay is reused for another point."""

    def agent_param(self: Any, name: str) -> float:
        return dict.__getitem__(self._agent_param_values, name)

    factory, trajectories = _world(tmp_path, agent_param=agent_param)
    before = num_rollouts_run()
    with reuse_replays(True):
        rollout_residuals_by_point(factory, trajectories, _points(), _FEATURES,
                                   _NAMES)
    assert num_rollouts_run() - before == len(_points()) * 3
    utils.reset_config({})


def test_physics_is_taken_from_a_recording(tmp_path: Any) -> None:
    """Where every parameter counts as read, a replay whose engine calls do not
    change takes its physics from the recording, and one whose calls change
    part way goes on with the engine; each to the bit."""

    def agent_param(self: Any, name: str) -> float:
        return dict.__getitem__(self._agent_param_values, name)

    factory, trajectories = _world(tmp_path, agent_param=agent_param)
    base, *moved = _points()

    def score() -> List[np.ndarray]:
        return rollout_residuals_by_point(
            factory, trajectories, [base],
            _FEATURES, _NAMES) + rollout_residuals_by_point(
                factory, trajectories, moved, _FEATURES, _NAMES)

    plain = score()
    with reuse_replays(True, record_physics=True):
        reused = score()
        store = active_store()
        assert store is not None
        # The unused parameter's moves everywhere, and the late push's where
        # the ball does not get that far.
        assert 2 * 3 <= store.followed < 4 * 3
        assert store.replayed == len(_points()) * 3
    assert all(np.array_equal(a, b) for a, b in zip(plain, reused))
    utils.reset_config({})


def test_recordings_are_made_where_they_can_be_followed(tmp_path: Any) -> None:
    """A segment learns which parameters change its engine calls: points that
    move one of those run plain until their motion is asked for again, and a
    segment where every parameter does records nothing more."""
    segment = SegmentPhysics(str(tmp_path))

    def run(point: Dict[str, float], alone: bool = False) -> PhysicsPlan:
        """Replay ``point`` in a segment where only ``mass`` moves things."""
        plan = segment.plan(point, alone)
        if plan.save is not None:
            with open(plan.save, "wb"):
                pass
        followed = False
        if plan.follow is not None:
            at = next(a for a, f in segment._files.items() if f == plan.follow)
            followed = dict(at)["mass"] == point["mass"]
        segment.note(point, plan,
                     PhysicsUse(followed, saved=plan.save is not None))
        segment.begin_wave()
        return plan

    base = {"mass": 1.0, "rate": 1.0}
    first = run(base)
    assert first.save is not None
    assert run({**base, "rate": 2.0}).follow == first.save
    # Following in vain twice is enough to learn from.
    for mass in (2.0, 3.0):
        assert run({**base, "mass": mass}).follow == first.save
    assert run({**base, "mass": 4.0}) == PhysicsPlan()
    assert run({**base, "rate": 3.0}).follow == first.save
    # The same motion asked for again, and a point scored on its own.
    again = run({"mass": 4.0, "rate": 2.0})
    assert again.save is not None
    assert run({"mass": 4.0, "rate": 3.0}).follow == again.save
    assert run({**base, "mass": 5.0}, alone=True).save is not None
    # Two points of one wave do not both record their motion.
    assert segment.plan({**base, "mass": 6.0}, alone=True).save is not None
    assert segment.plan({"mass": 6.0, "rate": 2.0}, True) == PhysicsPlan()

    segment = SegmentPhysics(str(tmp_path))
    run({"mass": 1.0})
    for mass in (2.0, 3.0):
        run({"mass": mass})
    assert run({"mass": 1.0}, alone=True) == PhysicsPlan()


@pytest.mark.parametrize("follow_seconds,stops", [(0.5, False), (1.5, True)])
def test_recordings_stop_where_they_cost_time(tmp_path: Any,
                                              follow_seconds: float,
                                              stops: bool) -> None:
    """A segment whose replays take longer with a recording than without goes
    back to plain replays after a bounded loss."""
    segment = SegmentPhysics(str(tmp_path))
    plans = []
    for k in range(20):
        point = {"mass": 1.0, "rate": float(k)}
        plan = segment.plan(point, alone=True)
        plans.append(plan)
        if plan.save is not None:
            use = PhysicsUse(saved=True, seconds=1.5)
        elif plan.follow is not None:
            use = PhysicsUse(followed=True, seconds=follow_seconds)
        else:
            use = PhysicsUse(seconds=1.0)
        segment.note(point, plan, use)
        if k == 0:
            # What a plain replay takes, from another point of the wave.
            segment.note(point, PhysicsPlan(), PhysicsUse(seconds=1.0))
        segment.begin_wave()
    assert plans[0].save is not None and plans[1].follow is not None
    assert (plans[-1] == PhysicsPlan()) == stops
    # At most one plain replay's time lost per parameter, and the last one.
    if stops:
        assert sum(plan != PhysicsPlan() for plan in plans) == 6


def test_a_fit_is_the_same_with_reuse(tmp_path: Any) -> None:
    """The whole fit, its belief included, gives the same values."""
    factory, trajectories = _world(tmp_path)
    out: List[Tuple[Any, int]] = []
    # A small fit: every stage runs, each with few points.
    small = {
        "belief_joint_draws": 8,
        "belief_line_max_evals": 6,
        "code_sim_learning_rollout_grid_seed_points": 3,
        "code_sim_learning_rollout_grid_sweep_passes": 1,
        "code_sim_learning_rollout_grid_refine_evals": 1,
        "code_sim_learning_rollout_global_design_points": 6,
        "code_sim_learning_rollout_global_starts": 1,
    }
    for reuse in (False, True):
        utils.update_config({
            **small,
            "code_sim_learning_reuse_replays": reuse,
            "code_sim_learning_reuse_physics": reuse,
        })
        before = num_rollouts_run()
        outcome = run_rollout_sysid(factory, trajectories, _SPECS, _FEATURES)
        out.append((outcome, num_rollouts_run() - before))
    plain, plain_count = out[0]
    reused, count = out[1]
    assert count < 0.8 * plain_count
    assert plain.fitted == reused.fitted and plain.applied == reused.applied
    assert plain.traj_rms == reused.traj_rms
    assert repr(plain.report) == repr(reused.report)
    assert (plain.belief is None) == (reused.belief is None)
    if plain.belief is not None:
        assert repr(plain.belief) == repr(reused.belief)
    utils.reset_config({})


def test_traced_params_records_every_way_to_read() -> None:
    """A read of one value records its name; any read of the whole records all,
    copies included, and a copy keeps recording."""
    values = {"a": 1.0, "b": 2.0}

    def reads(use: Any) -> set:
        seen: set = set()
        use(TracedParams(values, seen))
        return seen

    assert reads(lambda d: d["a"]) == {"a"}
    assert reads(lambda d: d.get("b")) == {"b"}
    assert reads(lambda d: d.copy()["a"]) == {"a"}
    assert reads(lambda d: "a" in d) == set()
    assert reads(lambda d: d.update(a=3.0)) == set()
    whole: List[Any] = [
        dict, lambda d: {
            **d
        }, list, lambda d: d.items(), lambda d: d.values(), copy.copy,
        copy.deepcopy, repr, json.dumps, pickle.dumps, lambda d: d == values,
        lambda d: d | {}, lambda d: {} | d, {}.update, lambda d: d.pop("a"),
        reversed, sorted
    ]
    for k, use in enumerate(whole):
        assert reads(use) == {"a", "b"}, k
    for use in (dict, copy.deepcopy, lambda d: pickle.loads(pickle.dumps(d))):
        assert use(TracedParams(values, set())) == values
    assert rollout_objective.active_store() is None
