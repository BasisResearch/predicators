"""Physical and evaluator checks for the separate exposed-transfer pilot."""
# The model factory builds its simulator class dynamically.
# pylint: disable=protected-access,no-member
import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.code_sim_learning.base_simulator import base_simulator_class
from predicators.code_sim_learning.commands import ApplyForce
from predicators.code_sim_learning.config import SysIdConfig
from predicators.envs.pybullet_fan import PyBulletFanEnv
from predicators.ground_truth_models import augment_task_with_helper_objects
from predicators.observation_noise import ObservationNoise
from predicators.run.episode import EpisodeRunner, EpisodeState
from predicators.settings import CFG
from predicators.structs import Action
from scripts.cluster_utils import generate_run_configs


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("arm", [0, 1])
def test_launch_config_constructs_both_levels(seed, arm):
    """Resolve the benchmark's Fan setting, including list flags, before
    reset."""
    configs = list(
        generate_run_configs("empiric/benchmark.yaml",
                             batch_seeds=True,
                             envs=["fan"],
                             approaches=["from_assets_opus", "direct_opus"]))
    assert len(configs) == 2
    config = configs[arm]
    flags = {
        key: utils.string_to_python_object(str(value))
        for key, value in config.flags.items() if key.startswith("fan_")
    }
    assert flags["fan_train_num_walls_per_task"] == [0]
    assert flags["fan_test_num_walls_per_task"] == [0]
    utils.reset_config(
        dict(flags,
             env=config.env,
             seed=seed,
             num_train_tasks=1,
             num_test_tasks=1))
    env = PyBulletFanEnv(use_gui=False)
    try:
        assert len(env.get_train_tasks()) == len(env.get_test_tasks()) == 1
        env.reset("train", 0)
        env.reset("test", 0)
    finally:
        p.disconnect(env._physics_client_id)


def test_launch_target_pad_slows_the_ball_no_more_than_the_deck():
    """In the general-skills Fan setting the pad only marks the goal, on both
    levels: its contact properties are those of the deck around it."""
    config = next(
        iter(
            generate_run_configs("empiric/benchmark.yaml",
                                 batch_seeds=True,
                                 envs=["fan_v3_general"],
                                 approaches=["from_assets_opus"])))
    flags = {
        key: utils.string_to_python_object(str(value))
        for key, value in config.flags.items() if key.startswith("fan_")
    }
    utils.reset_config(
        dict(flags,
             env=config.env,
             seed=0,
             num_train_tasks=1,
             num_test_tasks=1))
    env = PyBulletFanEnv(use_gui=False)
    client = env._physics_client_id

    def _contact(body):
        info = p.getDynamicsInfo(body, -1, physicsClientId=client)
        # Lateral friction, restitution, rolling and spinning friction.
        return info[1], info[5], info[6], info[7]

    try:
        env.get_train_tasks()
        env.get_test_tasks()
        for split in ("train", "test"):
            env.reset(split, 0)
            decks = [d.id for d in env._platforms if d.id is not None]
            assert decks
            assert {_contact(deck) for deck in decks} == \
                {_contact(env._target.id)}
    finally:
        p.disconnect(client)


def _general_fan_env(setting):
    """The Fan env of one general-skills setting, with both levels made."""
    config = next(
        iter(
            generate_run_configs("empiric/benchmark.yaml",
                                 batch_seeds=True,
                                 envs=[setting],
                                 approaches=["from_assets_opus"])))
    flags = {
        key: utils.string_to_python_object(str(value))
        for key, value in config.flags.items() if key.startswith("fan_")
    }
    utils.reset_config(
        dict(flags,
             env=config.env,
             seed=0,
             num_train_tasks=1,
             num_test_tasks=1))
    env = PyBulletFanEnv(use_gui=False)
    return env, env.get_train_tasks()[0].init, env.get_test_tasks()[0].init


def _features(state):
    return {o.name: np.asarray(state[o]) for o in state}


def test_long_training_deck_leaves_the_test_level_alone():
    """The long-deck setting changes the training decks, ramp, ball and target,
    inside the same fence, and nothing on the test level."""
    old_env, old_train, old_test = _general_fan_env("fan_v3_general")
    p.disconnect(old_env._physics_client_id)
    env, train, test = _general_fan_env("fan_v4_general")
    try:
        before, after = _features(old_test), _features(test)
        assert before.keys() == after.keys()
        for name, values in before.items():
            assert np.array_equal(values, after[name]), name
        before, after = _features(old_train), _features(train)
        moved = {n for n in before if not np.allclose(before[n], after[n])}
        assert moved == {
            "platform_0", "platform_1", "ramp_0", "ball", "target"
        }
        by_name = {o.name: o for o in train}

        def _span(name):
            x, length = (train.get(by_name[name], f) for f in ("x", "x_len"))
            return x - length / 2, x + length / 2

        first, ramp, second = map(_span,
                                  ("platform_0", "ramp_0", "platform_1"))
        assert np.isclose(first[1], ramp[0])
        assert np.isclose(ramp[1], second[0])
        assert np.isclose(first[1] - first[0], 0.16)
        assert second[1] - second[0] > 0.8
        target_x = train.get(by_name["target"], "x")
        assert target_x - second[0] > 0.4
        # A ball that leans on the far fence is a long roll from the target.
        assert second[1] - env.ball_radius - target_x > 0.2
    finally:
        p.disconnect(env._physics_client_id)


def test_short_push_ends_in_a_long_roll_on_the_long_training_deck():
    """On the long deck a short push takes the ball over the ramp, without a
    hop, and it then rolls freely for a long way and rests short of the
    fence."""
    env, _, _ = _general_fan_env("fan_v4_general")
    client = env._physics_client_id
    try:
        state = env.reset("train", 0).copy()
        ramp = next(o for o in state if o.type.name == "ramp")
        ramp_end = state.get(ramp, "x") + state.get(ramp, "x_len") / 2
        deck = env.table_height + env.ball_radius
        state.set(env._switches[0], "is_on", 1.0)
        for _ in range(28):
            state = env.simulate(state, _noop(state))
        state = state.copy()
        state.set(env._switches[0], "is_on", 0.0)
        xs = [state.get(env._ball, "x")]
        for _ in range(330):
            state = env.simulate(state, _noop(state))
            xs.append(state.get(env._ball, "x"))
            if xs[-1] > ramp_end:
                assert abs(state.get(env._ball, "z") - deck) < 2e-4
        assert xs[-1] - ramp_end > 0.4
        assert abs(xs[-1] - xs[-20]) < 1e-3
        assert max(xs) < 1.45 + env.ramp_scene_x_offset - env.ball_radius
    finally:
        p.disconnect(client)


def test_open_training_edges_leave_the_test_level_alone():
    """Without its fence the training course keeps its ball, ramp and target at
    the same distances, and nothing changes on the test level."""
    old_env, old_train, old_test = _general_fan_env("fan_v4_general")
    p.disconnect(old_env._physics_client_id)
    env, train, test = _general_fan_env("fan_v5_general")
    try:
        before, after = _features(old_test), _features(test)
        assert before.keys() == after.keys()
        for name, values in before.items():
            assert np.array_equal(values, after[name]), name
        before, after = _features(old_train), _features(train)
        assert not [n for n in after if n.startswith("boundary")]
        assert {n
                for n in before if n not in after} == {
                    "boundary_left", "boundary_right", "boundary_down",
                    "boundary_up"
                }
        old, new = ({o.name: o for o in s} for s in (old_train, train))
        for name in ("ball", "platform_0", "ramp_0", "target"):
            assert np.isclose(
                train.get(new[name], "x") - old_train.get(old[name], "x"),
                env.train_open_shift)
        for name in ("ball", "target"):
            assert train.get(new[name], "y") == old_train.get(old[name], "y")
    finally:
        p.disconnect(env._physics_client_id)


def test_fan_v6_changes_only_the_position_noise():
    """fan_v6_general is fan_v5_general with 2 mm of position noise, for both
    agents, and the text for the agents and the fit's scale follow it."""
    for agent in ("from_assets_opus", "direct_opus"):
        old, new = (next(
            iter(
                generate_run_configs("empiric/benchmark.yaml",
                                     batch_seeds=True,
                                     envs=[setting],
                                     approaches=[agent]))).flags
                    for setting in ("fan_v5_general", "fan_v6_general"))
        assert {
            k
            for k in old.keys() | new.keys() if old.get(k) != new.get(k)
        } == {"continual_obs_noise_position"}
        assert new["continual_obs_noise_position"] == 0.002
        utils.reset_config({
            key: value
            for key, value in new.items()
            if key.startswith("continual_obs_noise")
        })
        noise = ObservationNoise.from_cfg()
        assert "positions (x, y, z) sigma 0.002 m" in noise.describe()
        fit_noise = SysIdConfig.from_cfg().observation_noise
        assert fit_noise is not None and fit_noise.position == 0.002


def test_fan_v7_gives_a_long_level_roll_before_a_smaller_drop():
    """fan_v7_general keeps the test level, the ball and the target of
    fan_v6_general.

    Only the training decks and ramp differ, and a short push now rolls
    and stops before the ramp.
    """
    old_env, old_train, old_test = _general_fan_env("fan_v6_general")
    p.disconnect(old_env._physics_client_id)
    env, train, test = _general_fan_env("fan_v7_general")
    try:
        before, after = _features(old_test), _features(test)
        assert before.keys() == after.keys()
        for name, values in before.items():
            assert np.array_equal(values, after[name]), name
        before, after = _features(old_train), _features(train)
        assert before.keys() == after.keys()
        moved = {n for n in before if not np.allclose(before[n], after[n])}
        assert moved == {"platform_0", "platform_1", "ramp_0", "ball"}
        old, new = ({o.name: o for o in s} for s in (old_train, train))
        for name in ("x", "y"):
            assert np.isclose(train.get(new["ball"], name),
                              old_train.get(old["ball"], name))
        ramp_start = (train.get(new["ramp_0"], "x") -
                      train.get(new["ramp_0"], "x_len") / 2)
        assert np.isclose(ramp_start - train.get(new["ball"], "x"), 0.34)
        assert np.isclose(train.get(new["ramp_0"], "rise"), 0.0005)
        state = env.reset("train", 0).copy()
        height = state.get(env._ball, "z")
        state.set(env._switches[0], "is_on", 1.0)
        for _ in range(30):
            state = env.simulate(state, _noop(state))
        state = state.copy()
        state.set(env._switches[0], "is_on", 0.0)
        for _ in range(150):
            state = env.simulate(state, _noop(state))
        rolled = state.get(env._ball, "x") - train.get(new["ball"], "x")
        assert 0.1 < rolled < 0.3
        assert abs(state.get(env._ball, "z") - height) < 2e-4
    finally:
        p.disconnect(env._physics_client_id)


def test_fan_v8_removes_the_slot_and_lowers_the_second_ramp():
    """fan_v8_general keeps the training level of fan_v7_general.

    On the test level the target deck touches the second ramp, which
    drops 1.8 mm, and a ball that comes slowly over that ramp against
    the brake fan stays on the deck.
    """
    old_env, old_train, old_test = _general_fan_env("fan_v7_general")
    p.disconnect(old_env._physics_client_id)
    env, train, test = _general_fan_env("fan_v8_general")
    try:
        before, after = _features(old_train), _features(train)
        assert before.keys() == after.keys()
        for name, values in before.items():
            assert np.array_equal(values, after[name]), name
        before, after = _features(old_test), _features(test)
        assert before.keys() == after.keys()
        moved = {n for n in before if not np.allclose(before[n], after[n])}
        assert moved == {
            "platform_0", "platform_1", "platform_2", "ramp_0", "ramp_1",
            "ball", "target"
        }
        objs = {o.name: o for o in test}
        ramp, deck = objs["ramp_1"], objs["platform_2"]
        near = test.get(deck, "y") - test.get(deck, "y_len") / 2
        far = near + test.get(deck, "y_len")
        assert np.isclose(
            test.get(ramp, "y") + test.get(ramp, "y_len") / 2, near)
        assert np.isclose(test.get(deck, "y_len"), 0.2)
        assert np.isclose(test.get(ramp, "rise"), 0.0018)
        assert np.isclose(test.get(objs["ramp_0"], "rise"), 0.003)
        assert np.isclose(test.get(objs["target"], "y"), near + 0.07)
        state = env.reset("test", 0).copy()
        top = near - test.get(ramp, "y_len")
        state.set(env._ball, "x", test.get(deck, "x"))
        state.set(env._ball, "y", top + 0.001)
        state.set(env._ball, "z", env.table_height + 0.0018 + env.ball_radius)
        state.set(env._switches[3], "is_on", 1.0)
        farthest = top
        for _ in range(80):
            state = env.simulate(state, _noop(state))
            farthest = max(farthest, state.get(env._ball, "y"))
        assert near + 0.07 < farthest < far
        assert state.get(env._ball, "z") > env.table_height
    finally:
        p.disconnect(env._physics_client_id)


def test_fan_v9_gives_a_training_ramp_as_steep_as_the_test_ramp():
    """fan_v9_general keeps the test level of fan_v8_general.

    On the training level the ball still has a level stretch to roll and
    stop on. Past it, a 30 cm ramp with the slope of the first test ramp
    speeds the ball up, and both decks and the target stay in reach.
    """
    old_env, old_train, old_test = _general_fan_env("fan_v8_general")
    p.disconnect(old_env._physics_client_id)
    env, train, test = _general_fan_env("fan_v9_general")
    try:
        before, after = _features(old_test), _features(test)
        assert before.keys() == after.keys()
        for name, values in before.items():
            assert np.array_equal(values, after[name]), name
        before, after = _features(old_train), _features(train)
        assert before.keys() == after.keys()
        moved = {n for n in before if not np.allclose(before[n], after[n])}
        assert moved == {"platform_0", "platform_1", "ramp_0", "ball"}
        old, new = ({o.name: o for o in s} for s in (old_train, train))
        for name in ("x", "y"):
            assert np.isclose(train.get(new["ball"], name),
                              old_train.get(old["ball"], name))
        ramp, deck = new["ramp_0"], new["platform_1"]
        length, rise = train.get(ramp, "x_len"), train.get(ramp, "rise")
        top = train.get(ramp, "x") - length / 2
        start = train.get(new["ball"], "x")
        assert np.isclose(length, 0.3)
        assert np.isclose(top - start, 0.26)
        test_ramp = {o.name: o for o in test}["ramp_0"]
        assert np.isclose(
            rise / length,
            test.get(test_ramp, "rise") / test.get(test_ramp, "x_len"))
        near = train.get(deck, "x") - train.get(deck, "x_len") / 2
        assert np.isclose(near, top + length)
        assert train.get(new["target"], "x") > near + 0.04
        rolled, speeds = {}, {}
        for steps in (30, 45):
            state = env.reset("train", 0).copy()
            state.set(env._switches[0], "is_on", 1.0)
            places = [start]
            for k in range(100):
                if k == steps:
                    state = state.copy()
                    state.set(env._switches[0], "is_on", 0.0)
                state = env.simulate(state, _noop(state))
                places.append(state.get(env._ball, "x"))
            rolled[steps] = places[-1] - start
            speeds[steps] = np.diff(places)
        # A short push stops on the level. A longer one speeds up on the ramp
        # with every fan off.
        assert 0.1 < rolled[30] < 0.26
        assert speeds[30][-1] < 1e-4
        assert rolled[45] > 0.3
        assert speeds[45][-1] > speeds[45][60:].min() + 1e-4
    finally:
        p.disconnect(env._physics_client_id)


@pytest.mark.parametrize("name, value", [("start_length", 0.6),
                                         ("ball_inset", 0.4),
                                         ("ball_inset", 0.01)])
def test_training_ball_must_start_on_the_first_deck(name, value):
    """A first deck that is too long, or a ball at or past its end, is an
    error."""
    flags = {"start_length": 0.42, "ball_inset": 0.08, name: value}
    utils.reset_config({
        "env": "pybullet_fan",
        "fan_train_ramp_length": 0.05,
        **{f"fan_train_{k}": v
           for k, v in flags.items()}
    })
    with pytest.raises(ValueError, match="Fan train"):
        PyBulletFanEnv._train_course()


@pytest.mark.parametrize("side", range(4))
def test_ball_falls_off_every_open_training_edge(side):
    """No fan housing beside a deck stops the ball, and a fall ends the episode
    as a loss."""
    env, _, _ = _general_fan_env("fan_v5_general")
    evaluator = env.get_train_tasks()[0].evaluator
    assert evaluator is not None
    dx, dy = [(1, 0), (-1, 0), (0, 1), (0, -1)][side]
    try:
        start = env.reset("train", 0).copy()
        decks = [o for o in start if o.type.name == "platform"]
        spans = {}
        for axis in "xy":
            ends = [(start.get(o, axis) - start.get(o, axis + "_len") / 2,
                     start.get(o, axis) + start.get(o, axis + "_len") / 2)
                    for o in decks]
            spans[axis] = min(e[0] for e in ends), max(e[1] for e in ends)
        inset = env.ball_radius
        along = "y" if dx else "x"
        low, high = spans[along]
        for place in np.linspace(low + inset, high - inset, 5):
            state = start.copy()
            axis, sign = ("x", dx) if dx else ("y", dy)
            edge = spans[axis][1 if sign > 0 else 0]
            state.set(env._ball, axis, edge - sign * inset)
            state.set(env._ball, along, place)
            state.set(env._ball, "z", 0.442)
            state.set(env._switches[side], "is_on", 1.0)
            for _ in range(120):
                state = env.simulate(state, _noop(state))
                if evaluator.lost(state):
                    break
            assert evaluator.lost(state), (axis, sign, place)
            assert evaluator.terminated(state)
    finally:
        p.disconnect(env._physics_client_id)


def test_open_training_edges_need_the_short_course():
    """The open course is laid out for the short deck and ramp only."""
    utils.reset_config({"env": "pybullet_fan", "fan_train_open_edges": True})
    with pytest.raises(ValueError):
        PyBulletFanEnv._train_course()


@pytest.mark.parametrize("name,value", [("fan_train_start_length", 0.16),
                                        ("fan_train_ramp_length", 0.05),
                                        ("fan_train_ramp_rise", 0.002)])
def test_half_set_training_course_is_refused(name, value):
    """The short deck and the short ramp come together or not at all."""
    utils.reset_config({"env": "pybullet_fan", name: value})
    with pytest.raises(ValueError):
        PyBulletFanEnv._train_course()


@pytest.fixture(name="env", params=[False, True], ids=["r1", "inertial"])
def _env(request):
    utils.reset_config({
        "env": "pybullet_fan",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "fan_exposed_transfer": True,
        "fan_inertial_transfer": request.param,
        # The exposed deck without the ramp that the defaults add.
        "fan_ramp_transfer": False,
        "fan_train_num_walls_per_task": [0],
        "fan_test_num_walls_per_task": [0],
    })
    env = PyBulletFanEnv(use_gui=False)
    yield env
    p.disconnect(env._physics_client_id)


def _noop(state):
    return Action(np.asarray(state.joint_positions, dtype=np.float32))


def test_transfer_layout_and_model_roundtrip(env):
    """The learned base reconstructs real supports, without a hidden table."""
    train = env.get_train_tasks()[0]
    test = env.get_test_tasks()[0]
    assert len(train.init.get_objects(env._platform_type)) == 1
    assert len(test.init.get_objects(env._platform_type)) == 3
    assert len(train.init.get_objects(env._boundary_type)) == 4
    assert len(test.init.get_objects(env._boundary_type)) == 3
    base = base_simulator_class("pybullet_fan")(use_gui=False)
    try:
        for task in (test, train, test):
            base._set_state(task.init)
            state = base._get_state()
            for obj in task.init:
                if obj.type.name in ("platform", "boundary"):
                    assert np.allclose(state[obj], task.init[obj], atol=1e-5)
        # Off-deck coordinates lie above the old table, but must now fall.
        state.set(env._ball, "x", 0.75)
        state.set(env._ball, "y", 1.86)
        for _ in range(20):
            state = base.simulate(state, _noop(state))
        assert state.get(env._ball, "z") < 0.30
    finally:
        p.disconnect(base._physics_client_id)


def test_transfer_evaluator_settling_and_fall(env):
    """Passing through a target is not a win; falling terminates as a loss."""
    task = env.get_test_tasks()[0]
    evaluator = task.evaluator
    at_goal = task.init.copy()
    for f in ("x", "y"):
        at_goal.set(env._ball, f, at_goal.get(env._target, f))
    assert not evaluator.terminated_trajectory([at_goal] * 20)
    assert evaluator.solved([at_goal] * 21, None)
    moving = []
    for i in range(21):
        state = at_goal.copy()
        state.set(env._ball, "x", at_goal.get(env._ball, "x") + i * 0.001)
        moving.append(state)
    assert not evaluator.terminated_trajectory(moving)
    fallen = at_goal.copy()
    fallen.set(env._ball, "z", 0.1)
    assert evaluator.terminated_trajectory([fallen])
    assert not evaluator.solved([fallen], None)
    assert evaluator.reward([fallen], None) == 0.0


def test_grid_task_drops_the_evaluator_of_the_replaced_goal(env):
    """The oracle's grid task replaces BallAtTarget with BallAtLoc, so it drops
    the evaluator built for BallAtTarget instead of failing Task's check that
    an evaluator judges the task's own goal."""
    task = env.get_test_tasks()[0].task
    assert task.evaluator is not None
    grid_task = augment_task_with_helper_objects(task, "pybullet_fan")
    goal_names = {atom.predicate.name for atom in grid_task.goal}
    assert "BallAtLoc" in goal_names
    assert "BallAtTarget" not in goal_names
    assert grid_task.evaluator is None


def test_real_episode_fall_is_game_over(env):
    """The live episode loop, not just an offline predicate, ends on a fall."""
    runner = EpisodeRunner(env, horizon=None)
    runner.reset("test", 0)
    p.resetBasePositionAndOrientation(env._ball.id, (0.75, 1.86, 0.44),
                                      (0, 0, 0, 1),
                                      physicsClientId=env._physics_client_id)
    for _ in range(30):
        outcome = runner.step(_noop(runner.observation()))
        if outcome.state is not EpisodeState.NOT_FINISHED:
            break
    assert outcome.state is EpisodeState.GAME_OVER
    assert "fell off" in outcome.reason


def test_probe_coasting(env):
    """A short wind pulse should have a measurable unpowered tail."""
    state = env.reset("train", 0)
    for _ in range(10):
        state = env.simulate(state, _noop(state))
    state = state.copy()
    state.set(env._switches[0], "is_on", 1.0)
    for _ in range(35):
        state = env.simulate(state, _noop(state))
    x_before = state.get(env._ball, "x")
    velocity = p.getBaseVelocity(env._ball.id,
                                 physicsClientId=env._physics_client_id)[0]
    state = state.copy()
    state.set(env._switches[0], "is_on", 0.0)
    for _ in range(40):
        state = env.simulate(state, _noop(state))
    coast = state.get(env._ball, "x") - x_before
    print("TRANSFER_COAST", x_before, velocity, coast)
    assert 0.015 < coast < 0.25
    if CFG.fan_inertial_transfer:
        assert coast > 0.06
        # The measurement must not be truncated by the protective tray wall.
        assert state.get(env._ball, "x") < 1.05


def test_opposing_fan_brakes_moving_ball(env):
    """An opposing fan reduces momentum, not merely the commanded force."""
    state = env.reset("train", 0).copy()
    state.set(env._switches[0], "is_on", 1.0)
    for _ in range(35):
        state = env.simulate(state, _noop(state))
    moving = state.copy()
    moving.set(env._switches[0], "is_on", 0.0)
    results = []
    for braking in (False, True):
        state = moving.copy()
        state.set(env._switches[1], "is_on", float(braking))
        for _ in range(12):
            state = env.simulate(state, _noop(state))
        results.append(
            (state.get(env._ball, "x"),
             p.getBaseVelocity(env._ball.id,
                               physicsClientId=env._physics_client_id)[0][0]))
    print("BRAKING", CFG.fan_inertial_transfer, results)
    assert results[1][0] < results[0][0]
    assert results[1][1] < results[0][1]


def test_settled_draw_keeps_the_velocity_it_records(env):
    """A draw of the state belief settles onto its support; under
    continual_belief_velocities the ball then rolls on at the velocity the draw
    records, and without it the settle stops the ball."""
    state = env.reset("train", 0).copy()
    state.set(env._switches[0], "is_on", 1.0)
    for _ in range(35):
        state = env.simulate(state, _noop(state))
    linear, angular = state.simulator_state["body_velocities"][env._ball.name]
    assert np.linalg.norm(linear) > 0.01
    try:
        for keep in (False, True):
            utils.update_config({"continual_belief_velocities": keep})
            env.settle_state(state)
            after = p.getBaseVelocity(env._ball.id,
                                      physicsClientId=env._physics_client_id)
            expected = (linear, angular) if keep else ((0.0, ) * 3,
                                                       (0.0, ) * 3)
            assert np.allclose(after[0], expected[0], atol=1e-9)
            assert np.allclose(after[1], expected[1], atol=1e-9)
        # The state belief records a velocity without spin; the settled
        # ball then rolls without slipping on its platform.
        estimated = state.copy()
        estimated.simulator_state["body_velocities"] = {
            env._ball.name: (tuple(linear), (0.0, 0.0, 0.0))
        }
        env.settle_state(estimated)
        after = p.getBaseVelocity(env._ball.id,
                                  physicsClientId=env._physics_client_id)
        radius = p.getCollisionShapeData(
            env._ball.id, -1, physicsClientId=env._physics_client_id)[0][3][0]
        assert np.allclose(after[0], linear, atol=1e-9)
        assert np.allclose(after[1],
                           np.cross([0.0, 0.0, 1.0], linear) / radius,
                           atol=1e-3)
    finally:
        utils.update_config({"continual_belief_velocities": False})


def test_restage_keeps_velocity_a_domain_hook_clears(env, monkeypatch):
    """A domain hook that repositions the ball clears its velocity;
    continual_restage_velocities stages the recorded velocity again, and a
    state that records none leaves the live velocity alone."""
    client = env._physics_client_id
    state = env.reset("train", 0).copy()
    linear = (0.05, 0.0, 0.0)
    staged = state.copy()
    staged.simulator_state["body_velocities"] = {
        env._ball.name: (linear, (0.0, 0.0, 0.0))
    }
    hook = env._set_domain_specific_state

    def _reposition(restored):
        hook(restored)
        position, orientation = p.getBasePositionAndOrientation(
            env._ball.id, physicsClientId=client)
        p.resetBasePositionAndOrientation(env._ball.id,
                                          position,
                                          orientation,
                                          physicsClientId=client)

    monkeypatch.setattr(env, "_set_domain_specific_state", _reposition)
    try:
        for restage, expected in ((False, (0.0, 0.0, 0.0)), (True, linear)):
            utils.update_config({
                "continual_belief_velocities": True,
                "continual_restage_velocities": restage,
            })
            env._set_state(staged)
            assert np.allclose(p.getBaseVelocity(env._ball.id,
                                                 physicsClientId=client)[0],
                               expected,
                               atol=1e-9)
        unrecorded = state.copy()
        unrecorded.simulator_state = None
        monkeypatch.setattr(env, "_set_domain_specific_state", hook)
        p.resetBaseVelocity(env._ball.id,
                            linear, (0.0, 0.0, 0.0),
                            physicsClientId=client)
        env._restage_velocities(unrecorded)
        assert np.allclose(p.getBaseVelocity(env._ball.id,
                                             physicsClientId=client)[0],
                           linear,
                           atol=1e-9)
    finally:
        utils.update_config({
            "continual_belief_velocities": False,
            "continual_restage_velocities": False,
        })


def test_a_static_body_takes_no_staged_velocity(env):
    """A static body cannot move, so a velocity a state records for it, such as
    one the state belief estimates from noisy readings, stages nothing; given
    one, the engine would carry the platform, and the ball on it, along that
    velocity forever.

    The ball keeps the velocity recorded for it.
    """
    state = env.reset("train", 0).copy()
    platform = env._boundary_named(
        next(o for o in state if o.type.name == "platform"))
    client = env._physics_client_id
    assert p.getDynamicsInfo(platform.id, -1, physicsClientId=client)[0] == 0
    start = p.getBasePositionAndOrientation(platform.id,
                                            physicsClientId=client)[0]
    staged = state.copy()
    staged.simulator_state["body_velocities"] = {
        platform.name: ((0.0, 0.0, 0.0066), (0.0, 0.0, 0.0)),
        env._ball.name: ((0.05, 0.0, 0.0), (0.0, 0.0, 0.0)),
    }
    try:
        utils.update_config({"continual_belief_velocities": True})
        for stage in (env.settle_state, env._set_state):
            stage(staged)
            assert np.allclose(
                p.getBaseVelocity(platform.id, physicsClientId=client)[0], 0.0)
            assert np.allclose(p.getBaseVelocity(env._ball.id,
                                                 physicsClientId=client)[0],
                               (0.05, 0.0, 0.0),
                               atol=1e-9)
        later = staged
        for _ in range(30):
            later = env.simulate(later, _noop(later))
        end = p.getBasePositionAndOrientation(platform.id,
                                              physicsClientId=client)[0]
        assert np.allclose(end, start, atol=1e-9)
    finally:
        utils.update_config({"continual_belief_velocities": False})


def test_transfer_wind_model_and_moving_restart(env):
    """A learned force model matches coasting and can restart mid-flight."""
    model_cls = base_simulator_class("pybullet_fan")
    model = model_cls(use_gui=False)
    restarted = model_cls(use_gui=False)
    try:
        real = env.reset("test", 0).copy()
        real.set(env._switches[0], "is_on", 1.0)
        simulated = real.copy()
        saved = None

        def advance(base, state):
            state = base.simulate(state, _noop(state))
            if state.get(env._fans[0], "is_on") > 0.5:
                base.queue_residual_commands([
                    ApplyForce(
                        "ball",
                        (env.exposed_wind_force_magnitude *
                         (0.2 if CFG.fan_inertial_transfer else 1), 0, 0))
                ])
            return state

        for i in range(100):
            if i == 65:
                real = real.copy()
                simulated = simulated.copy()
                real.set(env._switches[0], "is_on", 0.0)
                simulated.set(env._switches[0], "is_on", 0.0)
            real = env.simulate(real, _noop(real))
            simulated = advance(model, simulated)
            # Independent Bullet clients can differ by a few 1e-5 m after
            # static scenery is inserted in a different body-ID order.
            assert np.allclose(real[env._ball],
                               simulated[env._ball],
                               atol=1e-4)
            if i == 69:
                saved = simulated.copy()
            elif i >= 70:
                saved = advance(restarted, saved)
                assert np.allclose(saved[env._ball],
                                   simulated[env._ball],
                                   atol=0.001)
    finally:
        p.disconnect(model._physics_client_id)
        p.disconnect(restarted._physics_client_id)


@pytest.mark.parametrize("landing_extension", [0.0, 0.10])
@pytest.mark.parametrize("ramp_rise", [0.003, 0.004])
def test_ramp_geometry_gravity_and_model_restore(landing_extension, ramp_rise):
    """Visible wedge geometry causes downhill motion in real and model
    worlds."""
    utils.reset_config({
        "env": "pybullet_fan",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "fan_exposed_transfer": True,
        "fan_inertial_transfer": True,
        "fan_ramp_transfer": True,
        "fan_ramp_landing_extension": landing_extension,
        "fan_ramp_rise": ramp_rise,
        "fan_train_num_walls_per_task": [0],
        "fan_test_num_walls_per_task": [0],
    })
    env = PyBulletFanEnv(use_gui=False)
    base = base_simulator_class("pybullet_fan")(use_gui=False)
    restarted = base_simulator_class("pybullet_fan")(use_gui=False)
    try:
        x_offset = env.ramp_scene_x_offset
        for split in ("train", "test", "train", "test"):
            real = env.reset(split, 0)
            ramp, = real.get_objects(env._ramp_type)
            base._set_state(real)
            restored = base._get_state()
            assert np.allclose(restored[ramp], real[ramp], atol=1e-5)
            assert real.get(ramp, "rise") == pytest.approx(ramp_rise)
            landing = env._platforms[1]
            for feature in ("x", "x_len"):
                assert restored.get(landing, feature) == pytest.approx(
                    real.get(landing, feature))
            left = real.get(landing, "x") - real.get(landing, "x_len") / 2
            right = real.get(landing, "x") + real.get(landing, "x_len") / 2
            assert left == pytest.approx(1.07 + x_offset)
            expected_right = (real.get(env._target, "x") + 0.16 +
                              landing_extension if split == "test" else 1.45 +
                              x_offset)
            assert right == pytest.approx(expected_right)
            for local_x in (0.75, 1.00):
                x = local_x + x_offset
                ray = p.rayTest((x, real.get(ramp, "y"), 0.8),
                                (x, real.get(ramp, "y"), 0.1),
                                physicsClientId=env._physics_client_id)[0]
                assert ray[0] == env._boundary_named(ramp).id
                assert ray[3][2] == pytest.approx(0.4 + ramp_rise *
                                                  (1 - (local_x - 0.67) / 0.4),
                                                  abs=1e-5)
        real = real.copy()
        real.set(env._ball, "x", 0.76 + x_offset)
        real.set(env._ball, "y", real.get(ramp, "y"))
        real.set(env._ball, "z",
                 0.4 + ramp_rise * (1 - 0.09 / 0.4) + env.ball_radius)
        simulated = real.copy()
        saved = None
        for tick in range(25):
            real = env.simulate(real, _noop(real))
            simulated = base.simulate(simulated, _noop(simulated))
            assert np.allclose(real[env._ball],
                               simulated[env._ball],
                               atol=1e-5)
            if tick == 10:
                saved = simulated.copy()
            elif tick > 10:
                saved = restarted.simulate(saved, _noop(saved))
                assert np.allclose(saved[env._ball],
                                   simulated[env._ball],
                                   atol=0.001)
        print("RAMP_GRAVITY", real.get(env._ball, "x"))
        assert real.get(env._ball, "x") > 0.80 + x_offset
        assert real.get(env._ball, "z") > 0.40
        # Exercise the start/ramp seam from the actual initial state. A mesh
        # collision margin can create an unintended curb despite correct
        # interior surface heights and downhill gravity.
        crossing = env.reset("train", 0).copy()
        crossing.set(env._switches[0], "is_on", 1.0)
        for _ in range(100):
            crossing = env.simulate(crossing, _noop(crossing))
        print("RAMP_SEAM", crossing.get(env._ball, "x"))
        assert crossing.get(env._ball, "x") > 1.25 + x_offset
        assert crossing.get(env._ball, "z") > 0.40
    finally:
        p.disconnect(env._physics_client_id)
        p.disconnect(base._physics_client_id)
        p.disconnect(restarted._physics_client_id)


def _course_config(slot, ramp2, **extra):
    return {
        "env": "pybullet_fan",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "fan_exposed_transfer": True,
        "fan_inertial_transfer": True,
        "fan_ramp_transfer": True,
        "fan_ramp_landing_extension": 0.10,
        "fan_ramp_rise": 0.003,
        "fan_train_num_walls_per_task": [0],
        "fan_test_num_walls_per_task": [0],
        "fan_test_slot_width": slot,
        "fan_test_second_ramp_length": ramp2,
        **extra
    }


def _surface_z(env, x, y):
    hit = p.rayTest((x, y, 0.8), (x, y, 0.1),
                    physicsClientId=env._physics_client_id)[0]
    return hit[3][2] if hit[0] >= 0 else None


@pytest.mark.parametrize("slot,ramp2", [(0.02, 0.0), (0.0, 0.14),
                                        (0.02, 0.14)])
def test_test_course_slot_and_second_ramp(slot, ramp2):
    """The test course gains a slot and a second ramp; training does not."""
    utils.reset_config(_course_config(0.0, 0.0))
    plain = PyBulletFanEnv(use_gui=False)
    plain_train = plain.reset("train", 0).copy()
    plain_test = plain.reset("test", 0).copy()
    p.disconnect(plain._physics_client_id)
    utils.reset_config(_course_config(slot, ramp2))
    env = PyBulletFanEnv(use_gui=False)
    base = base_simulator_class("pybullet_fan")(use_gui=False)
    try:
        rise = 0.003
        train = env.reset("train", 0)
        # The training level is the benchmark's, object for object.
        assert sorted(o.name for o in train) == sorted(o.name
                                                       for o in plain_train)
        for obj in plain_train:
            twin = next(o for o in train if o.name == obj.name)
            assert np.allclose(train[twin], plain_train[obj])
        test = env.reset("test", 0)
        ramps = sorted(test.get_objects(env._ramp_type), key=lambda o: o.name)
        assert len(ramps) == (2 if ramp2 > 0 else 1)
        base._set_state(test)
        restored = base._get_state()
        for ramp in ramps:
            assert np.allclose(restored[ramp], test[ramp], atol=1e-5)
        steps = 2 if ramp2 > 0 else 1
        bay, landing, deck = env._platforms[:3]
        assert test.get(bay, "z_len") == pytest.approx(0.4 + steps * rise)
        assert test.get(landing,
                        "z_len") == pytest.approx(0.4 + (steps - 1) * rise)
        assert test.get(deck, "z_len") == pytest.approx(0.4)
        plain_ball = next(o for o in plain_test if o.name == "ball")
        assert test.get(env._ball, "z") == pytest.approx(
            plain_test.get(plain_ball, "z") + (steps - 1) * rise)
        x = test.get(env._target, "x")
        leg_y = test.get(landing, "y") + test.get(landing, "y_len") / 2
        deck_y = test.get(deck, "y") - test.get(deck, "y_len") / 2
        assert deck_y == pytest.approx(leg_y + ramp2 + slot)
        assert deck_y + 0.07 <= test.get(env._target, "y") <= 2.02 - 0.07
        # Rays do not register the box decks, so read their bounding boxes.
        boxes = {
            o.name: p.getAABB(env._boundary_named(o).id,
                              physicsClientId=env._physics_client_id)
            for o in env._platforms if o in test
        }
        assert boxes["platform_2"][1][2] == pytest.approx(0.4, abs=1e-5)
        assert boxes["platform_2"][0][1] == pytest.approx(deck_y, abs=1e-5)
        before = boxes["ramp_1" if ramp2 > 0 else "platform_1"]
        # The slot is the open gap between the deck and the body before it.
        assert boxes["platform_2"][0][1] - before[1][1] == pytest.approx(
            slot, abs=1e-5)
        if ramp2 > 0:
            ramp = ramps[1]
            assert test.get(ramp, "rot") == pytest.approx(np.pi / 2)
            assert test.get(ramp, "rise") == pytest.approx(rise)
            for frac in (0.25, 0.75):
                assert _surface_z(env, x,
                                  leg_y + frac * ramp2) == pytest.approx(
                                      0.4 + rise * (1 - frac), abs=1e-5)
            # The second ramp sends a resting ball toward the target deck.
            rolling = test.copy()
            rolling.set(env._ball, "x", x)
            rolling.set(env._ball, "y", leg_y + 0.25 * ramp2)
            rolling.set(env._ball, "z", 0.4 + 0.75 * rise + env.ball_radius)
            start_y = rolling.get(env._ball, "y")
            for _ in range(40):
                rolling = env.simulate(rolling, _noop(rolling))
            assert rolling.get(env._ball, "y") > start_y + 0.01
            assert rolling.get(env._ball, "z") > 0.40
    finally:
        p.disconnect(env._physics_client_id)
        p.disconnect(base._physics_client_id)


def test_test_course_additions_require_the_ramp():
    """A slot or a second ramp without the first ramp is a config error."""
    utils.reset_config(
        _course_config(0.02,
                       0.0,
                       fan_ramp_transfer=False,
                       fan_inertial_transfer=True))
    with pytest.raises(ValueError, match="require the ramp"):
        PyBulletFanEnv(use_gui=False)


def test_ramp_fan_banks_have_separate_evenly_spaced_supports():
    """Fan posts touch the floor, stay off the deck, and cover each edge."""
    utils.reset_config({
        "env": "pybullet_fan",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "fan_exposed_transfer": True,
        "fan_inertial_transfer": True,
        "fan_ramp_transfer": True,
        # The ramp this layout was centred for, without the benchmark's
        # 3 mm rise and longer landing.
        "fan_ramp_rise": 0.004,
        "fan_ramp_landing_extension": 0.0,
        "fan_train_num_walls_per_task": [0],
        "fan_test_num_walls_per_task": [0],
    })
    env = PyBulletFanEnv(use_gui=False)
    try:
        state = env.reset("test", 0)
        boundary_objects = state.get_objects(env._boundary_type)
        assert len(boundary_objects) == 3
        assert all(
            state.get(boundary, "x") > 0.0 and state.get(boundary, "y") > 0.0
            for boundary in boundary_objects)
        platform_x_lbs = []
        platform_x_ubs = []
        platform_aabbs = [
            p.getAABB(env._boundary_named(platform).id,
                      physicsClientId=env._physics_client_id)
            for platform in env._platforms
        ]
        for platform_aabb in platform_aabbs:
            platform_x_lbs.append(platform_aabb[0][0])
            platform_x_ubs.append(platform_aabb[1][0])
        platform_center_x = (min(platform_x_lbs) + max(platform_x_ubs)) / 2
        assert platform_center_x == pytest.approx(env.robot_base_pos[0],
                                                  abs=0.015)
        expected_counts = [4, 4, 5, 5]
        for side_idx, fan in enumerate(env._fans):
            poses = env._fan_bank_poses(side_idx)
            assert len(poses) == expected_counts[side_idx]
            varying_axis = 1 if side_idx in (0, 1) else 0
            coordinates = np.asarray([pose[varying_axis] for pose in poses])
            assert np.allclose(np.diff(coordinates), np.diff(coordinates)[0])
            expected_bounds = ((env.fan_y_lb,
                                env.fan_y_ub) if varying_axis == 1 else
                               (env.fan_x_lb + env.ramp_scene_x_offset,
                                env.ramp_fan_x_ub + env.ramp_scene_x_offset))
            assert coordinates[[0, -1]] == pytest.approx(expected_bounds)
            assert np.mean(coordinates) == pytest.approx(
                sum(expected_bounds) / 2)
            assert len(fan.fan_ids) == len(fan.support_ids) == len(poses)
            for fan_id, support_id, (x, y, _) in zip(fan.fan_ids,
                                                     fan.support_ids, poses):
                support_position, _ = p.getBasePositionAndOrientation(
                    support_id, physicsClientId=env._physics_client_id)
                fan_aabbs = [
                    p.getAABB(fan_id,
                              link_idx,
                              physicsClientId=env._physics_client_id)
                    for link_idx in range(
                        -1,
                        p.getNumJoints(fan_id,
                                       physicsClientId=env._physics_client_id))
                ]
                fan_min_z = min(aabb[0][2] for aabb in fan_aabbs)
                assert support_position[:2] == pytest.approx((x, y))
                assert support_position[2] == pytest.approx(
                    env.fan_support_height / 2)
                assert not p.getCollisionShapeData(
                    support_id, -1, physicsClientId=env._physics_client_id)
                assert fan_min_z == pytest.approx(env.fan_support_height,
                                                  abs=0.005)
                if side_idx == 1:
                    fan_min_x = min(aabb[0][0] for aabb in fan_aabbs)
                    assert fan_min_x > max(platform_x_ubs) + 0.01
                if side_idx in (0, 1):
                    half_x = env.fan_support_x_len / 2
                    half_y = env.fan_support_y_len / 2
                else:
                    half_x = env.fan_support_y_len / 2
                    half_y = env.fan_support_x_len / 2
                support_aabb = ((x - half_x, y - half_y, 0.0),
                                (x + half_x, y + half_y,
                                 env.fan_support_height))
                for platform_aabb in platform_aabbs:
                    overlap_x = (support_aabb[0][0] < platform_aabb[1][0]
                                 and support_aabb[1][0] > platform_aabb[0][0])
                    overlap_y = (support_aabb[0][1] < platform_aabb[1][1]
                                 and support_aabb[1][1] > platform_aabb[0][1])
                    assert not (overlap_x and overlap_y)
    finally:
        p.disconnect(env._physics_client_id)


def test_mirrored_test_course_descends_the_other_way():
    """With fan_test_mirror_x the test course is the plain one reflected in
    x: the ball starts on the other side and the first ramp descends toward
    -x. The training level and the fans do not move."""
    utils.reset_config(_course_config(0.02, 0.14))
    plain = PyBulletFanEnv(use_gui=False)
    plain_train = plain.reset("train", 0).copy()
    plain_test = plain.reset("test", 0).copy()
    p.disconnect(plain._physics_client_id)
    utils.reset_config(_course_config(0.02, 0.14, fan_test_mirror_x=True))
    env = PyBulletFanEnv(use_gui=False)
    train = env.reset("train", 0).copy()
    test = env.reset("test", 0).copy()
    by_name = {o.name: o for o in plain_test}
    assert train.allclose(plain_train)
    course = ("platform", "ramp", "boundary", "ball", "target")
    sums = set()
    for obj in test:
        old = by_name[obj.name]
        if obj.type.name not in course:
            if obj.type.name == "fan":
                assert test.get(obj, "x") == plain_test.get(old, "x")
            continue
        sums.add(round(test.get(obj, "x") + plain_test.get(old, "x"), 6))
        assert test.get(obj, "y") == pytest.approx(plain_test.get(old, "y"))
    # One mirror line for every object of the course.
    assert len(sums) == 1
    objs = {o.name: o for o in test}
    assert test.get(objs["ball"], "x") > test.get(objs["target"], "x")
    assert plain_test.get(by_name["ball"], "x") < plain_test.get(
        by_name["target"], "x")
    assert plain_test.get(by_name["ramp_0"], "rot") == pytest.approx(0.0)
    assert abs(test.get(objs["ramp_0"], "rot")) == pytest.approx(np.pi)
    # The ramp is high on the ball's side and low on the target's side.
    ramp = objs["ramp_0"]
    rx, ry = test.get(ramp, "x"), test.get(ramp, "y")
    assert _surface_z(env, rx + 0.15, ry) > _surface_z(env, rx - 0.15, ry)
    p.disconnect(env._physics_client_id)


@pytest.mark.parametrize("setback,falls", [(0.0, False), (0.10, True)])
def test_overshoot_falls_only_with_the_far_row_set_back(setback, falls):
    """A ball that rolls past the target stops against a fan housing of the far
    row.

    With the row set back, it rolls off the last deck and falls.
    """
    utils.reset_config(_course_config(0.02, 0.14, fan_far_row_setback=setback))
    env = PyBulletFanEnv(use_gui=False)
    state = env.reset("test", 0).copy()
    objs = {o.name: o for o in state}
    ball, target = objs["ball"], objs["target"]
    state.set(ball, "x", state.get(target, "x"))
    state.set(ball, "y", state.get(target, "y") - 0.05)
    state.set(ball, "z", state.get(target, "z") + env.ball_radius)
    env._set_state(state)
    cid = env._physics_client_id
    p.resetBaseVelocity(env._ball.id, [0.0, 0.3, 0.0], physicsClientId=cid)
    for _ in range(2000):
        p.stepSimulation(physicsClientId=cid)
    z = p.getBasePositionAndOrientation(env._ball.id,
                                        physicsClientId=cid)[0][2]
    assert (z < 0.30) == falls
    p.disconnect(cid)


def test_every_test_level_has_the_same_target_deck():
    """With a fixed length the target deck is as long, and the target as far
    from both of its ends, on every test level; it moves with the start row and
    stays clear of the far fan row.

    Training keeps its layout.
    """
    starts = []
    for seed in range(4):
        layouts = {}
        for length in (0.0, 0.2):
            utils.reset_config(
                _course_config(0.02,
                               0.14,
                               seed=seed,
                               fan_far_row_setback=0.10,
                               fan_test_deck_length=length))
            env = PyBulletFanEnv(use_gui=False)
            for split in ("train", "test"):
                state = env.reset(split, 0).copy()
                layouts[split, length] = {
                    (o.name, f): state.get(o, f)
                    for o in state for f in ("x", "y", "y_len")
                    if f in o.type.feature_names and o.type.name != "robot"
                }
            p.disconnect(env._physics_client_id)
        assert layouts["train", 0.0] == pytest.approx(layouts["train", 0.2])
        test = layouts["test", 0.2]
        near = test["platform_2", "y"] - test["platform_2", "y_len"] / 2
        far = near + test["platform_2", "y_len"]
        start = test["ball", "y"]
        assert test["platform_2", "y_len"] == pytest.approx(0.2)
        assert near == pytest.approx(start + 0.30)
        assert test["target", "y"] - near == pytest.approx(0.07)
        row = max(y for (name, f), y in test.items()
                  if f == "y" and name.startswith("fan"))
        assert row - far > 0.09
        # Nothing else on the level moves.
        changed = {
            key
            for key, value in test.items()
            if value != pytest.approx(layouts["test", 0.0][key])
        }
        assert changed <= {("platform_2", "y"), ("platform_2", "y_len"),
                           ("target", "y")}
        starts.append(start)
    assert max(starts) - min(starts) > 0.005
