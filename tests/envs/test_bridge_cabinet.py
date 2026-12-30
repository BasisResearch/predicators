"""The bridge test level with standing legs, a cabinet over one end of the row,
and glued rows that break when they are dropped."""
# pylint: disable=protected-access
from typing import Any, Iterator, List

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.approaches.continual_play_mixin import ContinualPlayMixin
from predicators.envs import create_new_env
from predicators.envs.pybullet_bridge import DROP_RULE_TEXT, row_dropped
from predicators.ground_truth_models import get_gt_options, get_gt_simulator
from predicators.structs import Action, State


def _make_env(seed: int, **overrides: Any) -> Any:
    utils.reset_config({
        "env": "pybullet_bridge",
        "seed": seed,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "bridge_train_span_blocks": 3,
        "bridge_test_span_blocks": 4,
        "bridge_test_legs_at_sites": True,
        "bridge_test_cabinet": True,
        "bridge_drop_breaks": True,
        **overrides
    })
    return create_new_env("pybullet_bridge", do_cache=False)


@pytest.fixture(name="env", scope="module")
def _env() -> Iterator[Any]:
    env = _make_env(0)
    yield env
    p.disconnect(env._physics_client_id)


def _drop_row(env: Any,
              split: str,
              clearance: float,
              pitch: float = 0.0,
              let_go_below: float = 0.0) -> List[State]:
    """Let a glued row go ``clearance`` above the table and watch it.

    With ``let_go_below``, the hand let it go that much lower, and the
    row sprang up to ``clearance`` as the hand opened.
    """
    env.reset(split, 0)
    state = env._get_state().copy()
    spans = [o for o in state if o.name.startswith("span")]
    spans.sort(key=lambda o: o.name)
    center = (len(spans) - 1) / 2
    lift = np.sin(abs(pitch)) * .1 * center
    # Loose blocks out of the way of the row, which hangs at the front.
    for obj in state:
        if obj.type.name in ("block", "bottle") and obj not in spans and \
                state.get(obj, "y") < 1.2:
            state.set(obj, "y", 1.4)
    for i, blk in enumerate(spans):
        offset = (i - center) * .1
        for feat, value in (("x", .75 + offset * np.cos(pitch)), ("y", 1.12),
                            ("z",
                             .425 + clearance + lift - offset * np.sin(pitch)),
                            ("roll", 0.), ("pitch", pitch), ("yaw", 0.)):
            state.set(blk, feat, value)
    privileged = {k: dict(v) for k, v in (state.privileged or {}).items()}
    for left, right in zip(spans, spans[1:]):
        for blk, face, mate in ((left, "end_b", right), (right, "end_a",
                                                         left)):
            index = float(env._block_index[mate.name])
            if f"attached_{face}" in blk.type.feature_names:
                state.set(blk, f"attached_{face}", index)
            else:
                privileged[blk.name][f"attached_{face}"] = index
    if privileged:
        state.privileged = privileged
    env._set_state(state)
    assert len(env._weld_constraints) == len(spans) - 1
    if let_go_below:
        centre = float(np.mean([state.get(blk, "z") for blk in spans]))
        env._assembly_heights = {
            frozenset(component): centre - let_go_below
            for component in env._weld_components()
        }
    env._current_observation = state
    states = [state]
    stay = Action(np.array(env._pybullet_robot.get_joints(), dtype=np.float32))
    for _ in range(25):
        env.step(stay)
        states.append(env._get_state())
        if env.episode_terminated(states):
            break
    return states


def test_gently_placed_row_stays_glued(env: Any) -> None:
    """Letting go 1.5 cm up is ordinary placing."""
    states = _drop_row(env, "test", .015)
    assert len(env._weld_constraints) == 3
    assert not env.episode_terminated(states)


@pytest.mark.parametrize("pitch", [0.0, 0.3])
def test_dropped_row_breaks_and_loses_the_test_level(env: Any,
                                                     pitch: float) -> None:
    """Flat or tipped, the row breaks, and the level is over."""
    states = _drop_row(env, "test", .08, pitch)
    assert not env._weld_constraints
    assert env.episode_terminated(states)
    ok, reason = env.check_episode_trajectory(states, [])
    assert not ok and "dropped" in reason


def test_dropped_row_breaks_but_training_goes_on(env: Any) -> None:
    """In training the blocks come apart, dry, and can be glued again."""
    states = _drop_row(env, "train", .08)
    assert not env._weld_constraints
    assert not env.episode_terminated(states)
    for blk in env._task_blocks():
        for face in ("end_a", "end_b"):
            assert env._attr(blk, f"attached_{face}", -1.0) < 0
            assert env._attr(blk, f"glue_{face}", 0.0) == 0


@pytest.mark.parametrize("from_release", [False, True])
def test_a_row_that_springs_up_counts_from_where_it_was_let_go(
        env: Any, from_release: bool) -> None:
    """A row that springs up as the hand opens is placed, not dropped.

    The hand lets the row go 1.5 cm up and the row is 8 cm up right
    after. Under bridge_drop_from_release its fall counts from 1.5 cm;
    without the setting it counts from the top of the spring and the row
    breaks. The level and a rehearsal agree, and a row let go 8 cm up
    breaks either way.
    """
    utils.update_config({"bridge_drop_from_release": from_release})
    try:
        states = _drop_row(env, "test", .08, let_go_below=.065)
        assert env.episode_terminated(states) != from_release
        assert bool(env._weld_constraints) == from_release
        held = states[0].copy()
        for blk in (o for o in held if o.name.startswith("span")):
            held.set(blk, "z", held.get(blk, "z") - .065)
        held.set(next(o for o in held if o.name == "span1"), "is_held", 1.0)
        assert row_dropped([held] + states) != from_release
        states = _drop_row(env, "test", .08)
        assert not env._weld_constraints
        assert env.episode_terminated(states)
        held = states[0].copy()
        held.set(next(o for o in held if o.name == "span1"), "is_held", 1.0)
        assert row_dropped([held] + states)
    finally:
        utils.update_config({"bridge_drop_from_release": False})


@pytest.mark.parametrize("clearance", [.015, .08])
def test_rehearsals_judge_a_drop_like_the_level(env: Any,
                                                clearance: float) -> None:
    """From the states alone, a carried row that falls loses."""
    states = _drop_row(env, "test", clearance)
    held = states[0].copy()
    held.set(next(o for o in held if o.name == "span1"), "is_held", 1.0)
    states = [held] + states
    dropped = clearance > .03
    assert row_dropped(states) == dropped
    evaluator = env.get_test_tasks()[0].task.evaluator
    assert evaluator.terminated_trajectory(states) == dropped
    assert not evaluator.solved(states, None)


def test_only_the_test_level_changes(env: Any) -> None:
    """The training level has no cabinet and does not name the drop rule."""
    train = env.get_train_tasks()[0]
    test = env.get_test_tasks()[0]
    assert not any(o.type.name == "cabinet" for o in train.init)
    assert DROP_RULE_TEXT not in train.goal_nl
    assert DROP_RULE_TEXT in test.goal_nl
    assert train.evaluator is None


def test_cabinet_covers_one_random_leg() -> None:
    """Exactly one leg is under the cabinet, and both sides come up."""
    sides = set()
    for seed in range(4):
        env = _make_env(seed)
        state = env.get_test_tasks()[0].init
        by_name = {o.name: o for o in state}
        top = by_name["cabinet_top"]
        x, half = state.get(top, "x"), state.get(top, "x_len") / 2
        covered = []
        for i in range(2):
            leg_x = state.get(by_name[f"leg{i}"], "x")
            assert leg_x == state.get(by_name[f"site{i}"], "x")
            covered.append(abs(leg_x - x) < half)
        assert sum(covered) == 1
        sides.add(covered.index(True))
        p.disconnect(env._physics_client_id)
    assert sides == {0, 1}


def test_training_does_not_name_the_cabinet(env: Any) -> None:
    """The types an agent is shown name the cabinet once it is there."""
    shown = ContinualPlayMixin._shown_types
    train = env.get_train_tasks()[0].init
    test = env.get_test_tasks()[0].init
    assert "cabinet" not in {t.name for t in shown(env.types, train)}
    assert set(shown(env.types, test)) == env.types


def test_the_bottle_can_be_named_glue() -> None:
    """With the setting on, agents see the bottle and its type as "glue", and
    the glue rule, the skills and the oracle simulator still find it."""
    env = _make_env(0, bridge_bottle_named_glue=True)
    try:
        for task in (env.get_train_tasks()[0], env.get_test_tasks()[0]):
            names = {o.name: o.type.name for o in task.init}
            assert names["glue"] == "glue"
            assert "bottle" not in names
            assert "bottle" not in names.values()
        assert "bottle" not in {t.name for t in env.types}
        # The skills and the oracle simulator look the object up by name.
        assert get_gt_options("pybullet_bridge")
        rules, _, _ = get_gt_simulator("pybullet_bridge")
        assert rules
        # The glue rule still wets a face under the held bottle's tip.
        env._set_state(env.get_train_tasks()[0].init)
        state = env._get_state()
        leg = next(o for o in state if o.name == "leg0")
        dab = env._face_dab_point(state, leg, "end_b")
        glue = env._bottle
        state.set(glue, "x", dab[0])
        state.set(glue, "y", dab[1])
        state.set(glue, "z", dab[2] + env.bottle_half_extents[2])
        state.set(glue, "is_held", 1.0)
        state.set(env._robot, "x", dab[0])
        state.set(env._robot, "y", dab[1])
        state.set(env._robot, "z",
                  dab[2] + 2 * env.bottle_half_extents[2] + 0.005)
        state.set(env._robot, "fingers", env.closed_fingers)
        env._set_state(state)
        hold = Action(
            np.array(env._pybullet_robot.get_joints(), dtype=np.float32))
        for _ in range(env.wet_streak_steps):
            env.step(hold)
        assert env._get_state().get(leg, "glue_end_b") > 0.5
    finally:
        p.disconnect(env._physics_client_id)


def test_the_bottle_keeps_its_name_by_default(env: Any) -> None:
    """Older runs and their saved recordings use the name "bottle"."""
    task = env.get_test_tasks()[0]
    assert {o.name: o.type.name for o in task.init}["bottle"] == "bottle"
