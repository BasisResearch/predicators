"""Unit tests for pybullet_balance2: task generation, block bodies that follow
the state, the balance goal and the two fall rules."""
# pylint: disable=protected-access,no-member
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.code_sim_learning.scene_loader import SceneLayout, load_scene
from predicators.code_sim_learning.scene_manifest import GeneratedAsset, \
    build_scene_manifest
from predicators.envs.pybullet_balance2 import FALL_TILT, Balance2Evaluator, \
    PyBulletBalance2Env, block_tilt, fallen_blocks
from predicators.settings import CFG
from predicators.structs import Action, Object, State

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BASE_FILE = _REPO_ROOT / "predicators" / "envs" / "pybullet_balance2_base.py"


def _configure(seed: int = 0, **flags: object) -> None:
    utils.reset_config({
        "env": "pybullet_balance2",
        "seed": seed,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        **flags,
    })


@pytest.fixture(scope="module", name="env")
def _env():
    _configure()
    env = PyBulletBalance2Env(use_gui=False)
    yield env
    env.dispose()


def _spans(state: State) -> List[Object]:
    return sorted((o for o in state if o.type.name == "block"),
                  key=lambda o: o.name)


def _hold(env: PyBulletBalance2Env) -> Action:
    return Action(np.array(env._pybullet_robot.get_joints(), dtype=np.float32))


def _beam_state(env: PyBulletBalance2Env, init: State,
                seat_offset: float) -> State:
    """``init`` with its span blocks glued into one row that lies on the leg
    top, the centre of mass ``seat_offset`` metres off the leg centre along
    x."""
    state = init.copy()
    spans = _spans(state)
    leg = next(o for o in state if o.type.name == "leg")
    ratio = CFG.balance2_density_ratio
    weights = np.array([
        state.get(b, "half_x") *
        (ratio if state.get(b, "material") > 0.5 else 1.0) for b in spans
    ])
    xs, cursor = [], 0.0
    for blk in spans:
        xs.append(cursor + state.get(blk, "half_x"))
        cursor += 2 * state.get(blk, "half_x")
    com = float(weights @ np.array(xs) / weights.sum())
    shift = state.get(leg, "x") + seat_offset - com
    z = state.get(leg, "z") + state.get(leg, "half_z") + \
        state.get(spans[0], "half_z")
    for i, blk in enumerate(spans):
        state.set(blk, "x", xs[i] + shift)
        state.set(blk, "y", state.get(leg, "y"))
        state.set(blk, "z", z)
        if i + 1 < len(spans):
            state.set(blk, "attached_end_b",
                      float(env._block_index[spans[i + 1].name]))
            state.set(spans[i + 1], "attached_end_a",
                      float(env._block_index[blk.name]))
    return state


def _com_offset_of_middle(state: State) -> float:
    """How far the centre of mass of the butted row is from the row's middle,
    in metres."""
    spans = _spans(state)
    ratio = CFG.balance2_density_ratio
    weights = np.array([
        state.get(b, "half_x") *
        (ratio if state.get(b, "material") > 0.5 else 1.0) for b in spans
    ])
    xs, cursor = [], 0.0
    for blk in spans:
        xs.append(cursor + state.get(blk, "half_x"))
        cursor += 2 * state.get(blk, "half_x")
    return float(weights @ np.array(xs) / weights.sum()) - cursor / 2


def _run(env: PyBulletBalance2Env, steps: int) -> Sequence[State]:
    states = []
    for _ in range(steps):
        states.append(env.step(_hold(env)))
    return states


def test_task_generation(env):
    """Two blocks of two materials in training; three and one on the test
    level; lengths in range; the same seed gives the same tasks."""
    train = env.get_train_tasks()[0]
    test = env.get_test_tasks()[0]
    lo, hi = CFG.balance2_span_length_range
    for task, count in ((train, 2), (test, 4)):
        spans = _spans(task.init)
        assert len(spans) == count
        assert [
            o.type.name for o in task.init
            if o.type.name not in ("block", "robot")
        ].count("leg") == 1
        for blk in spans:
            assert lo <= 2 * task.init.get(blk, "half_x") <= hi
            assert task.init.get(blk, "material") in (0.0, 1.0)
            # The material shows in the color.
            want = env.material_colors[int(task.init.get(blk, "material"))]
            got = tuple(task.init.get(blk, f) for f in ("r", "g", "b"))
            assert np.allclose(got, want, atol=1e-3)
        assert len({task.init.get(b, "half_x") for b in spans}) == count
    assert sorted(train.init.get(b, "material")
                  for b in _spans(train.init)) == [0.0, 1.0]
    counts = sorted(
        [int(test.init.get(b, "material")) for b in _spans(test.init)].count(m)
        for m in (0, 1))
    assert counts == [1, 3]
    assert isinstance(train.evaluator, Balance2Evaluator)
    assert not train.evaluator.lose_on_fall
    assert test.evaluator.lose_on_fall
    # The goal text names no density and no balance point.
    for task in (train, test):
        assert "densit" not in task.goal_nl and "mass" not in task.goal_nl

    again = PyBulletBalance2Env(use_gui=False)
    try:
        for mine, theirs in ((train, again.get_train_tasks()[0]),
                             (test, again.get_test_tasks()[0])):
            for obj in mine.init:
                other = next(o for o in theirs.init if o.name == obj.name)
                assert np.allclose(mine.init[obj], theirs.init[other])
    finally:
        again.dispose()


def test_single_material_is_an_even_draw():
    """Over seeds, the single block of the test level is of either material,
    and its place among the blocks varies."""
    rng = np.random.default_rng(0)
    singles, places = set(), set()
    for _ in range(40):
        materials = PyBulletBalance2Env._draw_materials(rng, 4, test=True)
        single = min((0, 1), key=materials.count)
        assert materials.count(single) == 1
        singles.add(single)
        places.add(materials.index(single))
    assert singles == {0, 1}
    assert places == {0, 1, 2, 3}
    for _ in range(10):
        assert sorted(PyBulletBalance2Env._draw_materials(
            rng, 2, test=False)) == [0, 1]


def test_block_bodies_follow_the_state(env):
    """Each block's body has the state's length and the mass of its material;
    moving to another task rebuilds the bodies."""
    client = env._physics_client_id
    for split in ("train", "test", "train"):
        state = env.reset(split, 0)
        for blk in _spans(state):
            shape = p.getCollisionShapeData(blk.id, -1, physicsClientId=client)
            half_x = shape[0][3][0] / 2
            assert half_x == pytest.approx(state.get(blk, "half_x"), abs=1e-6)
            mass = p.getDynamicsInfo(blk.id, -1, physicsClientId=client)[0]
            scale = CFG.balance2_density_ratio \
                if state.get(blk, "material") > 0.5 else 1.0
            assert mass == pytest.approx(
                env.block_mass * state.get(blk, "half_x") / 0.05 * scale)
    # A state read back holds the same sizes and materials.
    state = env.reset("test", 0)
    again = env._get_state()
    for blk in _spans(state):
        assert again.get(blk,
                         "half_x") == pytest.approx(state.get(blk, "half_x"))
        assert again.get(blk, "material") == state.get(blk, "material")


def test_visible_base_has_one_density():
    """The model base gives both materials the same density, and its source
    names nothing of the hidden laws."""
    from predicators.code_sim_learning.base_simulator import \
        base_simulator_class  # pylint: disable=import-outside-toplevel
    _configure()
    env = PyBulletBalance2Env(use_gui=False)
    base_cls = base_simulator_class("pybullet_balance2")
    assert base_cls is not None
    base = base_cls(use_gui=False)
    try:
        init = env.get_test_tasks()[0].init
        base._set_state(init)
        for blk in base._spans[:4]:
            mass = p.getDynamicsInfo(
                blk.id, -1, physicsClientId=base._physics_client_id)[0]
            assert mass == pytest.approx(
                base.block_mass * base._block_builds[blk.name][0] / 0.05)
    finally:
        base.dispose()
        env.dispose()
    source = _BASE_FILE.read_text(encoding="utf-8")
    for hidden in ("density_ratio", "material_density_scale", "FALL_TILT",
                   "_break_fallen_assemblies", "_Balanced", "cure_threshold",
                   "_weld_constraints", "_make_balance_tasks"):
        assert not re.search(rf"\b{re.escape(hidden)}\b", source), hidden


def test_beam_at_its_balance_point_rests(env):
    """A glued beam seated with its centre of mass over the leg stays, and the
    goal holds through the settle certificate."""
    task = env.get_test_tasks()[0]
    env.reset("test", 0)
    env._set_state(_beam_state(env, task.init, 0.0))
    assert len(env.weld_keys()) == 3
    leg = env._fixed_leg
    states = [env._get_state()] + list(_run(env, 60))
    assert all(not fallen_blocks(s) for s in states)
    assert env._Balanced_holds(states[-1], [leg])
    assert len(env.weld_keys()) == 3
    # The balance counts only once it has held for the dwell.
    dwell = CFG.balance2_goal_dwell_steps
    assert task.evaluator.dwell_steps == dwell
    assert not task.evaluator.terminated_trajectory(states[:dwell - 1])
    assert task.evaluator.terminated_trajectory(states[:dwell])
    assert env.episode_terminated(states)
    ok, reason = env.check_episode_trajectory(states, [])
    assert ok, reason


def test_beam_at_its_middle_falls_and_loses_the_test_level(env):
    """Seated at its geometric middle the beam tips off the leg: the goal does
    not hold, and the fall ends the test level as a loss."""
    task = env.get_test_tasks()[0]
    middle = -_com_offset_of_middle(task.init)
    # The design needs the two seats to differ by more than the leg.
    assert abs(middle) > CFG.balance2_leg_width
    env.reset("test", 0)
    env._set_state(_beam_state(env, task.init, middle))
    leg = env._fixed_leg
    states = [env._get_state()]
    for _ in range(80):
        states.append(env.step(_hold(env)))
        if env.episode_terminated(states):
            break
    assert fallen_blocks(states[-1])
    assert max(block_tilt(states[-1], b)
               for b in _spans(states[-1])) > FALL_TILT
    assert not env._Balanced_holds(states[-1], [leg])
    assert env.episode_terminated(states)
    ok, reason = env.check_episode_trajectory(states, [])
    assert not ok and "fell" in reason


@pytest.mark.parametrize("split", ["train", "test"])
def test_leg_width_sets_the_seat_tolerance(env, split):
    """The beam rests while its centre of mass is over the leg top and tips
    once it is past the leg's edge, on either side, for a pair and for a row of
    four."""
    task = (env.get_train_tasks()
            if split == "train" else env.get_test_tasks())[0]
    half = CFG.balance2_leg_width / 2
    for sign in (1.0, -1.0):
        for offset, rests in ((half - 0.004, True), (half + 0.004, False)):
            env.reset(split, 0)
            env._set_state(_beam_state(env, task.init, sign * offset))
            states = [env._get_state()] + list(_run(env, 150))
            fell = any(fallen_blocks(s) for s in states)
            assert fell != rests, (split, sign, offset)
            assert env._Balanced_holds(states[-1], [env._fixed_leg]) == rests


def test_fall_in_training_breaks_the_joints(env):
    """On the training level a fallen beam comes apart: no weld is left, no
    block records an attachment, and the level goes on."""
    task = env.get_train_tasks()[0]
    middle = -_com_offset_of_middle(task.init)
    # Seat the pair well off its balance point, on the heavy side.
    offset = middle + np.sign(middle) * 0.02
    env.reset("train", 0)
    env._set_state(_beam_state(env, task.init, offset))
    assert len(env.weld_keys()) == 1
    states = [env._get_state()] + list(_run(env, 80))
    assert any(fallen_blocks(s) for s in states)
    assert not env.weld_keys()
    final = env._get_state()
    for blk in _spans(final):
        for slot in ("top", "bottom", "end_a", "end_b"):
            assert env._attr(blk, f"attached_{slot}", -1.0) == -1.0
        for face in ("top", "end_a", "end_b"):
            assert env._attr(blk, f"glue_{face}", 0.0) == 0.0
    # No loss: the training evaluator does not end the level on a fall.
    assert not env.episode_terminated(states)
    assert not task.evaluator.lost(states[-1])


def test_what_counts_as_a_fall(env):
    """A tipped block counts when it is above the table and the robot holds no
    block: a block askew on the table and a carried beam do not."""
    task = env.get_test_tasks()[0]
    state = task.init.copy()
    spans = _spans(state)
    state.set(spans[0], "pitch", 0.5)
    assert not fallen_blocks(state)
    assert not task.evaluator.lost(state)
    state.set(spans[0], "z", state.get(spans[0], "z") + env.leg_height)
    assert fallen_blocks(state) == [spans[0]]
    assert task.evaluator.lost(state)
    state.set(spans[1], "is_held", 1.0)
    assert not fallen_blocks(state)


@pytest.mark.parametrize("split", ["train", "test"])
def test_scene_manifest_builds_the_level(split, tmp_path):
    """The level's scene manifest lists the fixed leg and every span block at
    its own length, without a mass, and the scene loader builds those
    bodies."""
    _configure(scene_manifest_loader=True)
    env = PyBulletBalance2Env(use_gui=False)
    probe = p.connect(p.DIRECT)
    try:
        state = env.reset(split, 0)
        manifest, assets = build_scene_manifest(env, state)
        for path, source in assets.items():
            target = tmp_path / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                continue
            if isinstance(source, GeneratedAsset):
                target.write_text(source.text, encoding="utf-8")
            else:
                os.symlink(source, target)
        loaded = load_scene(
            probe, SceneLayout("level_01", manifest),
            lambda relative: str(tmp_path / "assets" / relative))
        assert not loaded.notes
        entries = {
            entry["object"]: entry
            for entry in manifest["bodies"] if entry["object"] is not None
        }
        assert entries["leg"]["static"]
        spans = _spans(state)
        assert len(spans) == (2 if split == "train" else 4)
        for blk in spans:
            entry = entries[blk.name]
            assert not entry["static"]
            assert "mass" not in entry
            body = loaded.bodies[blk.name]
            size = p.getCollisionShapeData(body, -1,
                                           physicsClientId=probe)[0][3]
            assert size[0] / 2 == pytest.approx(state.get(blk, "half_x"),
                                                abs=1e-6)
        # No pooled block of another level is in the scene.
        assert {name
                for name in entries
                if name.startswith("span")} == {b.name
                                                for b in spans}
    finally:
        p.disconnect(probe)
        env.dispose()


def test_skills_are_the_bridge_skills():
    """The option factory builds the five skills for this env."""
    from predicators.ground_truth_models import \
        get_gt_options  # pylint: disable=import-outside-toplevel
    _configure()
    names = sorted(o.name for o in get_gt_options("pybullet_balance2"))
    assert names == ["MoveTo", "PickBlock", "PickBottle", "Place", "Wait"]
