"""The exact first observation of an episode through the protocol session
(``continual_exact_first_observation``)."""
# pylint: disable=protected-access
from typing import Any, Dict, List

import numpy as np
import pybullet as p
import pytest

from predicators import observation_noise, utils
from predicators.envs import create_new_env
from predicators.observation_belief import belief_draw, change_point_belief, \
    stand_unmoved
from predicators.run.continual import ContinualRun
from predicators.settings import CFG
from predicators.start_poses import StartPoses
from predicators.structs import Action
from scripts.cluster_utils import generate_run_configs
from tests.run.test_continual import _config, _make, _Preempted

_ENVS = [
    "domino_turn_v2_general", "balance2_v2_general", "balloons_general",
    "boil_v5_general", "fan_v3_general", "fan_v4_general", "fan_v5_general",
    "fan_v6_general", "fan_v7_general", "fan_v8_general", "fan_v9_general",
    "bridge_general", "domino_high_friction_turn"
]


def _poses(state: Any) -> Dict[Any, float]:
    """Every noisy value of every object, by object and feature."""
    noise = observation_noise.ObservationNoise.from_cfg()
    return {(obj.name, feat): float(state.get(obj, feat))
            for obj in state for feat in obj.type.feature_names
            if noise.feature_sigma(obj.type, feat) > 0.0}


def _zero(env: Any) -> Action:
    return Action(np.zeros(env.action_space.shape, dtype=np.float32))


def _run(env: Any, approach: Any, play: Any) -> ContinualRun:
    """Play one level with ``play`` and stop there."""

    class _Player:

        def play_level(self, session: Any) -> None:
            """Run the test's steps, then end the run as a kill does."""
            play(session)
            raise _Preempted()

    run = ContinualRun(env, approach, _Player())
    with pytest.raises(_Preempted):
        run.run()
    return run


def _cover(tmp_path: Any, monkeypatch: Any, **overrides: Any) -> Any:
    monkeypatch.setattr(observation_noise, "POSITION_FEATURES",
                        frozenset({"pose"}))
    _config(
        tmp_path, "oracle",
        **dict(
            {
                "num_test_tasks": 1,
                "continual_obs_noise_position": 0.01,
                "continual_belief_frame": True,
                "continual_belief_window": 64,
                "continual_pooled_level_init": True,
                "belief_joint_draws": 4,
                "continual_exact_first_observation": True
            }, **overrides))
    return _make("oracle")


def test_exact_at_the_start_and_after_a_reset(tmp_path: Any,
                                              monkeypatch: Any) -> None:
    """Step 0 of each episode is the truth; later observations are noisy, and
    the belief keeps what has not moved where it was."""
    env, approach = _cover(tmp_path, monkeypatch)

    def play(session: Any) -> None:
        for episode in range(2):
            truth = _poses(session.observe_truth().frame)
            assert _poses(session.observe().frame) == truth
            belief = session._run.belief()
            assert belief.max_spread() == 0.0 and belief.unmoved
            for _, draw in session.joint_draws(4):
                assert _poses(draw) == truth
            for draw in session._run.start_draws(3):
                assert _poses(draw) == truth
            session.step(_zero(env))
            states = session.level_episodes()[-1]["states"]
            assert _poses(states[0]) == truth
            assert _poses(states[1]) != truth
            assert _poses(session._run.belief().frame) == truth
            smoothed, _ = session._run.episode_prefix(smoothed=True)
            assert all(_poses(state) == truth for state in smoothed)
            if episode == 0:
                session.reset()

    _run(env, approach, play)


def test_a_moved_body_gets_the_noise_back(tmp_path: Any,
                                          monkeypatch: Any) -> None:
    """After a pick the belief spreads the blocks again; the exact start stays
    the level's initial state."""
    env, approach = _cover(tmp_path, monkeypatch)

    def play(session: Any) -> None:
        start = _poses(session.observe().frame)
        policy = approach.solve(session._run._levels[0].task, timeout=10)
        # Cover's oracle picks a block with its first action.
        session.step(policy(session.observe_truth().frame))
        belief = session._run.belief()
        assert not belief.unmoved and belief.max_spread() > 0.0
        assert _poses(session.joint_draws(1)[0][1]) != start
        assert _poses(session._run.start_draws(1)[0]) == start

    _run(env, approach, play)


def test_the_exact_first_observation_survives_a_resume(
        tmp_path: Any, monkeypatch: Any) -> None:
    """A resumed run shows the same exact first frame, the same later ones, and
    the same belief."""
    env, approach = _cover(tmp_path, monkeypatch, auto_resume=True)
    seen: List[Any] = []

    def look(session: Any) -> None:
        states = session.level_episodes()[-1]["states"]
        seen.append(
            ([_poses(s) for s in states], _poses(session._run.belief().frame),
             session._run.belief().unmoved))
        assert seen[-1][0][0] == _poses(
            session._run._level_episodes[-1]["states"][0])

    def first(session: Any) -> None:
        for _ in range(4):
            session.step(_zero(env))
        look(session)

    before = _run(env, approach, first)
    env, approach = _cover(tmp_path, monkeypatch, auto_resume=True)
    after = _run(env, approach, look)
    assert after.run_dir == before.run_dir
    assert after.card.levels[0].resumes == 1
    assert len(seen) == 2 and len(seen[0][0]) == 5
    assert seen[0] == seen[1]


def test_a_branch_from_the_start_opens_exact(tmp_path: Any,
                                             monkeypatch: Any) -> None:
    """A plan function rehearsed from the level's start first sees the exact
    poses, as a real plan does, then noise; from another state it sees noise at
    once."""
    env, approach = _cover(tmp_path, monkeypatch)

    def play(session: Any) -> None:
        start = session._run.start_draws(1)[0]
        truth = _poses(start)
        for _ in range(2):
            view = session.branch_observer(start, False, 0)
            assert _poses(view.frame()) == truth
            view.step(start.copy(), _zero(env))
            # Nothing has moved, so the belief of the branch stays exact.
            assert _poses(view.frame()) == truth
            session.step(_zero(env))
        moved = start.copy()
        for obj in moved:
            if obj.type.name == "block":
                moved.set(obj, "pose", moved.get(obj, "pose") + 0.05)
        view = session.branch_observer(moved, False, 0)
        assert _poses(view.frame()) != _poses(moved)
        # From the current observation the branch goes on with the episode.
        draw = session.joint_draws(1)[0][1]
        assert _poses(session.branch_observer(draw, True, 0).frame()) == truth

    _run(env, approach, play)


@pytest.mark.parametrize("arm", ["from_assets_opus", "direct_opus"])
@pytest.mark.parametrize("name", _ENVS)
def test_every_launch_setting_opens_exact(name: str, arm: str,
                                          tmp_path: Any) -> None:
    """In each benchmark setting, for EMPIRIC and Direct, the first frame of
    both levels is the truth in every noisy feature, later ones are not, and
    the belief at the first one draws it alone.

    The first frame shows no feature or memory that a later one does
    not.
    """
    config = next(
        iter(
            generate_run_configs("empiric/benchmark.yaml",
                                 batch_seeds=True,
                                 envs=[name],
                                 approaches=[arm])))
    flags = {
        key: utils.string_to_python_object(str(value))
        for key, value in config.flags.items() if hasattr(CFG, key)
    }
    utils.reset_config(
        dict(flags,
             env=config.env,
             approach="oracle",
             seed=0,
             experiment_id="test",
             continual_runs_dir=str(tmp_path),
             continual_render=False))
    assert CFG.continual_exact_first_observation
    env: Any = create_new_env(config.env, do_cache=False, use_gui=False)
    noise = observation_noise.ObservationNoise.from_cfg()
    try:
        for tasks in (env.get_train_tasks(), env.get_test_tasks()):
            truth = tasks[0].init
            rng = np.random.default_rng(0)
            first = noise.perturb(truth, rng, first=True)
            later = noise.perturb(truth, rng)
            assert _poses(first) and _poses(first) == _poses(truth)
            assert all(value != _poses(truth)[key]
                       for key, value in _poses(later).items())
            gauges = [(obj, feat) for obj in truth
                      for feat in obj.type.feature_names
                      if noise.feature_sigma(obj.type, feat) > 0.0
                      and not noise.is_pose(obj.type, feat)]
            assert bool(gauges) == (noise.scalar > 0.0)
            assert first.allclose(truth)
            assert set(first) == set(later) and vars(first).keys() == \
                vars(later).keys() and first.latent == later.latent
            assert getattr(first, "privileged", None) is None
            reader = StartPoses(noise)
            reader.step(first)
            belief = stand_unmoved(
                change_point_belief([first], noise, 64, 0.01), reader.poses())
            assert belief.max_spread() == 0.0
            assert _poses(belief_draw(belief, rng)) == _poses(truth)
            reader.step(later)
            assert all(feat not in reader.poses().get(obj.name, {})
                       for obj, feat in gauges)
    finally:
        p.disconnect(env._physics_client_id)
