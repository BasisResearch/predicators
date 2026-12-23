"""The session's joint draws of the belief (paper Section 3.2).

Each joint draw pairs one draw of the approach's parameter belief with a
draw of the state factor whose memory is the one those parameters imply
over the observed episode prefix; the draws are fixed per decision
point, and monitoring reads atoms on them.
"""
# pylint: disable=protected-access
import os

import numpy as np
import pybullet as p
import pytest

from predicators import observation_belief, observation_noise, utils
from predicators.approaches import create_approach
from predicators.code_sim_learning.latent_tracker import \
    make_subclass_latent_tracker
from predicators.code_sim_learning.parameter_belief import ParameterBelief
from predicators.envs.pybullet_fan import PyBulletFanEnv
from predicators.ground_truth_models import get_gt_options
from predicators.run.continual import ContinualRun
from predicators.structs import Action
from tests.code_sim_learning.test_subclass_model_state import _MemoryModel
from tests.run.test_continual import _config, _make, _Preempted

_RATES = (0.25, 0.5, 1.0)


def _belief() -> ParameterBelief:
    return ParameterBelief(names=["rate"],
                           scales=["linear"],
                           map_estimate={"rate": 0.5},
                           lines={},
                           noise_scale=1.0,
                           draws=np.array([[r] for r in _RATES]))


def _install(monkeypatch, approach, deployed):
    """Give the approach a memory model, a deployed point and a belief."""
    monkeypatch.setattr(approach,
                        "model_state_revision",
                        lambda: ("memory", tuple(deployed.items())),
                        raising=False)

    def make_tracker(params=None):
        values = dict(deployed) if params is None else dict(params)
        return make_subclass_latent_tracker(_MemoryModel, lambda: values)

    monkeypatch.setattr(approach, "make_latent_tracker", make_tracker)
    monkeypatch.setattr(approach, "parameter_belief", _belief, raising=False)


def test_joint_draws_carry_each_draws_memory(tmp_path, monkeypatch):
    """Draw i's memory is the prefix replayed under draw i's parameters; the
    draws are fixed per decision point and move with it."""
    monkeypatch.setattr(observation_noise, "POSITION_FEATURES",
                        frozenset({"pose"}))
    _config(tmp_path,
            "oracle",
            continual_obs_noise_position=.01,
            continual_belief_frame=True,
            belief_joint_draws=3,
            num_test_tasks=1)
    env, approach = _make("oracle")
    _install(monkeypatch, approach, {"rate": 0.5})

    class Controller:
        """Check the draws through the protocol session."""

        def play_level(self, session):
            """Two steps, reading the joint draws after each."""
            action = Action(np.zeros(env.action_space.shape, dtype=np.float32))
            session.step(action)
            draws = session.joint_draws(3)
            assert [theta["rate"] for theta, _ in draws] == list(_RATES)
            assert [s.latent["charge"] for _, s in draws] == list(_RATES)
            # The observation still carries the deployed point's memory.
            assert session.observe().frame.latent["charge"] == 0.5
            again = session.joint_draws(3)
            for (_, first), (_, second) in zip(draws, again):
                assert first.allclose(second)
            session.step(action)
            later = session.joint_draws(3)
            assert [s.latent["charge"] for _, s in later] == \
                [2 * r for r in _RATES]
            # Fresh draws come from the belief's lines; this belief has
            # none, so every fresh draw sits at the most likely value.
            fresh = session.joint_draws(3, fresh=True)
            assert [theta["rate"] for theta, _ in fresh] == [0.5] * 3
            assert [s.latent["charge"] for _, s in fresh] == [1.0] * 3
            fractions = session.joint_atom_fractions(3)
            assert fractions and all(0.0 < f <= 1.0
                                     for f in fractions.values())
            raise _Preempted()

    with pytest.raises(_Preempted):
        ContinualRun(env, approach, Controller()).run()


def test_a_branch_reads_what_the_agent_would_observe(tmp_path, monkeypatch):
    """A plan function decides on the frame the agent would have: the same
    noise, belief and memory as a real step gives, never the draw's own state,
    and the episode itself stays as it was."""
    monkeypatch.setattr(observation_noise, "POSITION_FEATURES",
                        frozenset({"pose"}))
    _config(tmp_path,
            "oracle",
            continual_obs_noise_position=.01,
            continual_belief_frame=True,
            belief_joint_draws=3,
            num_test_tasks=1)
    env, approach = _make("oracle")
    _install(monkeypatch, approach, {"rate": 0.5})

    def poses(state):
        return np.array([
            state.get(obj, "pose") for obj in sorted(state)
            if "pose" in obj.type.feature_names
        ])

    class Controller:
        """Step a branch's view beside the real episode."""

        def play_level(self, session):
            """One real step, then two steps of a draw."""
            action = Action(np.zeros(env.action_space.shape, dtype=np.float32))
            session.step(action)
            before = session._run.belief().frame
            # The last draw's own rate is 1.0; the agent has 0.5.
            theta, start = session.joint_draws(3)[2]
            assert theta["rate"] == 1.0 and start.latent["charge"] == 1.0
            view = session.branch_observer(start, True, 2)
            assert np.array_equal(poses(view.frame()), poses(before))
            assert view.frame().latent["charge"] == 0.5
            # The draw goes on, by bodies that all move by 0.1.
            moved = start.copy()
            for obj in moved:
                if "pose" in obj.type.feature_names:
                    moved.set(obj, "pose", moved.get(obj, "pose") + 0.1)
            moved.latent = {"charge": 2.0}
            twin = session.branch_observer(start, True, 2)
            other = session.branch_observer(start, True, 1)
            for observer in (view, twin, other):
                for _ in range(2):
                    observer.step(moved, action)
            seen = view.frame()
            # Two more steps at the agent's rate, not the draw's memory.
            assert seen.latent["charge"] == 1.5
            gap = np.abs(poses(seen) - poses(moved))
            assert np.all(gap > 0) and np.all(gap < 0.1)
            assert np.array_equal(poses(seen), poses(twin.frame()))
            assert not np.array_equal(poses(seen), poses(other.frame()))
            # The episode did not notice.
            after = session._run.belief().frame
            assert np.array_equal(poses(after), poses(before))
            assert after.latent["charge"] == 0.5
            # From another state the first frame is a view of that state.
            fresh = session.branch_observer(moved, False, 0)
            gap = np.abs(poses(fresh.frame()) - poses(moved))
            assert np.all(gap > 0) and np.all(gap < 0.05)
            assert fresh.frame().latent["charge"] == 2.0
            raise _Preempted()

    with pytest.raises(_Preempted):
        ContinualRun(env, approach, Controller()).run()


def test_joint_draws_without_a_belief_use_the_deployed_point(
        tmp_path, monkeypatch):
    """An approach without a parameter belief gets state draws at its deployed
    values; an exact channel leaves the observed frame."""
    _config(tmp_path, "oracle", belief_joint_draws=2, num_test_tasks=1)
    env, approach = _make("oracle")

    class Controller:
        """Read the draws with no noise and no belief."""

        def play_level(self, session):
            """The draws repeat the observed frame."""
            draws = session.joint_draws(2)
            frame = session.observe().frame
            assert [theta for theta, _ in draws] == [{}, {}]
            assert all(s.allclose(frame) for _, s in draws)
            prefix, labels = session.episode_prefix()
            assert len(prefix) == 1 and labels == []
            raise _Preempted()

    del monkeypatch
    with pytest.raises(_Preempted):
        ContinualRun(env, approach, Controller()).run()


def test_a_rolling_body_keeps_its_estimated_velocity(tmp_path):
    """Under continual_belief_velocities and a noisy channel, the agent's views
    carry no body velocity, while the observation frame and the joint draws
    carry the belief's estimate of the rolling ball's, so a rollout staged from
    them rolls on.

    The channel is Fan's benchmark one. The estimate is the slope of a
    line through the ball's readings, its mean velocity over them, so a
    ball that friction slows is estimated slightly fast; at this noise
    that lag stays within the slope's error.
    """
    utils.reset_config({
        "env":
        "pybullet_fan",
        "approach":
        "oracle",
        "seed":
        0,
        "num_train_tasks":
        1,
        "num_test_tasks":
        1,
        "experiment_protocol":
        "continual",
        "continual_render":
        False,
        "continual_runs_dir":
        os.path.join(str(tmp_path), "runs"),
        "experiment_id":
        "test",
        "fan_exposed_transfer":
        True,
        "fan_ramp_transfer":
        False,
        "fan_train_num_walls_per_task": [0],
        "fan_test_num_walls_per_task": [0],
        "continual_obs_noise_position":
        0.01,
        "continual_belief_frame":
        True,
        "belief_joint_draws":
        4,
        "continual_belief_velocities":
        True,
    })
    env = PyBulletFanEnv(use_gui=False)
    approach = create_approach("oracle", env.predicates,
                               get_gt_options(env.get_name()), env.types,
                               env.action_space,
                               [t.task for t in env.get_train_tasks()])

    class Controller:
        """Roll the ball, then read the frame and the draws."""

        def play_level(self, session):
            """Push the ball in the level's engine and hold the robot."""
            world = session._run._level_env
            ball = world._ball
            p.resetBaseVelocity(ball.id, (0.08, 0.0, 0.0),
                                physicsClientId=world._physics_client_id)
            for _ in range(16):
                frame = session.observe().frame
                session.step(
                    Action(np.asarray(frame.joint_positions,
                                      dtype=np.float32)))
            true = p.getBaseVelocity(
                ball.id, physicsClientId=world._physics_client_id)[0]
            assert all("body_velocities" not in (view.simulator_state or {})
                       for view in session._run._observed_views.values())
            belief = session._run.belief()
            mean, error = belief.velocities[ball.name]
            assert abs(mean[0] - true[0]) < 4 * error[0]
            frame = session.observe().frame
            staged = frame.simulator_state["body_velocities"][ball.name]
            assert np.allclose(staged[0], mean)
            assert staged[1] == (0.0, 0.0, 0.0)
            draws = [s for _, s in session.joint_draws(4)]
            spread = [
                s.simulator_state["body_velocities"][ball.name][0][0]
                for s in draws
            ]
            assert len(set(spread)) == 4
            assert all(abs(v - mean[0]) < 5 * error[0] for v in spread)
            raise _Preempted()

    try:
        with pytest.raises(_Preempted):
            ContinualRun(env, approach, Controller()).run()
    finally:
        p.disconnect(env._physics_client_id)


class _TieModel(_MemoryModel):
    """Remembers on which side of a value a noisy reading fell, and the reading
    itself."""

    MODEL_STATE_INIT = {"side": None, "reading": 0.0, "steps": 0}
    TRUE_POSE = 0.0

    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        target = min((o for o in observation if o.type.name == "target"),
                     key=lambda o: o.name)
        reading = float(observation.get(target, "pose"))
        model_state["side"] = "above" if reading > cls.TRUE_POSE else "below"
        model_state["reading"] = reading
        model_state["steps"] += 1


def test_memory_noise_note_names_the_entry_the_noise_decides(
        tmp_path, monkeypatch):
    """A memory entry that turns on the noise is named with how many re-draws
    changed it; entries that hold a noisy number or a count are not."""
    monkeypatch.setattr(observation_noise, "POSITION_FEATURES",
                        frozenset({"pose"}))
    _config(tmp_path,
            "oracle",
            continual_obs_noise_position=.01,
            continual_belief_frame=True,
            belief_joint_draws=3,
            num_test_tasks=1)
    env, approach = _make("oracle")
    monkeypatch.setattr(approach,
                        "model_state_revision",
                        lambda: "tie",
                        raising=False)
    monkeypatch.setattr(
        approach,
        "make_latent_tracker",
        lambda params=None: make_subclass_latent_tracker(_TieModel, dict))

    class Controller:
        """Read the note through the protocol session."""

        def play_level(self, session):
            """One step, then the note."""
            truth = session.observe_truth().frame
            target = min((o for o in truth if o.type.name == "target"),
                         key=lambda o: o.name)
            _TieModel.TRUE_POSE = float(truth.get(target, "pose"))
            assert session.memory_noise_note(8) is None
            action = Action(np.zeros(env.action_space.shape, dtype=np.float32))
            session.step(action)
            assert session.memory_noise_note(0) is None
            note = session.memory_noise_note(8)
            assert note is not None and note.startswith("Memory under noise")
            assert "side in " in note and " of 8 (now " in note
            assert "reading in" not in note and "steps in" not in note
            # The same decision point gives the same note.
            assert session.memory_noise_note(8) == note
            raise _Preempted()

    with pytest.raises(_Preempted):
        ContinualRun(env, approach, Controller()).run()


def test_no_draw_moves_an_object_the_scene_has_fixed(tmp_path, monkeypatch):
    """The session's belief, its joint draws and its draws of the level's start
    all keep the objects fixed in the level's scene at their exact poses, from
    the first frame on; the movable ones keep their noise."""
    monkeypatch.setattr(observation_noise, "POSITION_FEATURES",
                        frozenset({"pose"}))
    monkeypatch.setattr(observation_belief, "POSE_FEATURES", ("pose", ))
    _config(tmp_path,
            "oracle",
            continual_obs_noise_position=.01,
            continual_belief_frame=True,
            continual_pooled_level_init=True,
            belief_joint_draws=8,
            num_test_tasks=1)
    env, approach = _make("oracle")
    seen = []

    class Controller:
        """Read every kind of draw at the first frame of each level."""

        def play_level(self, session):
            """The first block is fixed; the others are not."""
            truth = session.observe_truth().frame
            blocks = [o for o in truth if o.type.name == "block"]
            fixed, free = blocks[0], blocks[1]
            pose = truth.get(fixed, "pose")

            def spread(states, obj):
                return np.ptp([s.get(obj, "pose") for s in states])

            def states():
                return [s for _, s in session.joint_draws(8)]

            assert spread(states(), fixed) > 0.0
            monkeypatch.setattr(approach, "fixed_object_poses",
                                lambda level: {fixed.name: {
                                    "pose": pose
                                }})
            for draws in (states(), session.start_draws(8)):
                assert len(draws) == 8
                assert all(s.get(fixed, "pose") == pose for s in draws)
                assert spread(draws, free) > 0.0
            belief = session.observe().belief
            assert belief.fixed == {fixed.name}
            assert belief.frame.get(fixed, "pose") == pose
            assert fixed.name not in belief.frames_used
            seen.append(session.level_index)
            raise _Preempted()

    with pytest.raises(_Preempted):
        ContinualRun(env, approach, Controller()).run()
    assert seen == [0]
