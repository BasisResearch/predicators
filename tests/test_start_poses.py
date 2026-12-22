"""Tests for which bodies still stand where an exact first observation showed
them (``predicators/start_poses.py``)."""

import numpy as np
import pytest

from predicators.observation_belief import belief_draw, change_point_belief, \
    stand_unmoved
from predicators.observation_noise import ObservationNoise
from predicators.start_poses import StartPoses
from predicators.structs import Object, State, Type

_ROBOT = Type("robot", ["x", "y", "z", "fingers"])
_BLOCK = Type("block", ["x", "y", "z", "yaw", "is_held"],
              angular_features=["yaw"])
_SWITCH = Type("switch", ["x", "y", "z", "rot", "is_on"],
               angular_features=["rot"])
_hand = Object("robot", _ROBOT)
_near, _far = Object("near", _BLOCK), Object("far", _BLOCK)
_switch = Object("switch", _SWITCH)
_NOISE = ObservationNoise(position=0.01, orientation=0.05, exact_first=True)


def _scene(hand=(0.0, 0.0, 1.0),
           near=(0.5, 0.0, 0.4, 3.1),
           far=(1.5, 0.0, 0.4, 0.0),
           held=0.0,
           is_on=0.0):
    return State({
        _hand: np.array([*hand, 0.04], dtype=float),
        _near: np.array([*near, held], dtype=float),
        _far: np.array([*far, 0.0], dtype=float),
        _switch: np.array([3.0, 0.0, 0.4, 0.0, is_on], dtype=float),
    })


def _watch(scenes, seed=0, noise=_NOISE):
    """The reader after an episode of these true states, and its views."""
    rng = np.random.default_rng(seed)
    reader, views = StartPoses(noise), []
    for k, scene in enumerate(scenes):
        views.append(noise.perturb(scene, rng, first=k == 0))
        reader.step(views[-1])
    return reader, views


def test_the_first_observation_is_exact_and_the_next_is_not():
    """Poses of every body are exact in the first view only."""
    _, views = _watch([_scene(), _scene()])
    assert views[0].allclose(_scene())
    for obj in (_near, _far, _switch):
        assert views[1].get(obj, "x") != _scene().get(obj, "x")


def test_scalar_readings_stay_noisy_in_the_first_observation():
    """Only poses are exact: a gauge keeps its noise."""
    jug = Type("jug", ["x", "y", "z", "heat"], sensor_features=["heat"])
    obj = Object("jug", jug)
    truth = State({obj: np.array([0.1, 0.2, 0.3, 0.5])})
    noise = ObservationNoise(position=0.01, scalar=0.07, exact_first=True)
    view = noise.perturb(truth, np.random.default_rng(0), first=True)
    assert view[obj][:3] == pytest.approx(truth[obj][:3], abs=0.0)
    assert view.get(obj, "heat") != 0.5


@pytest.mark.parametrize("seed", range(5))
def test_noise_alone_never_ends_an_exact_pose(seed):
    """A body at rest keeps its first pose through 1,000 noisy readings."""
    reader, _ = _watch([_scene()] * 1000, seed)
    assert set(reader.poses()) == {"near", "far", "switch"}
    assert reader.poses()["near"] == {"x": 0.5, "y": 0.0, "z": 0.4, "yaw": 3.1}


@pytest.mark.parametrize("shift, frames", [(0.1, 1), (0.02, 40), (0.01, 100)])
def test_a_shift_beyond_the_noise_ends_it(shift, frames):
    """A body that moved untouched is found from its readings: at once when it
    moved far, over more readings when it moved by about the noise."""
    moved = _scene(far=(1.5 + shift, 0.0, 0.4, 0.0))
    reader, _ = _watch([_scene()] * 5 + [moved] * frames)
    assert "far" not in reader.poses() and "near" in reader.poses()


def test_a_turn_ends_it():
    """An orientation counts as well as a position."""
    turned = _scene(far=(1.5, 0.0, 0.4, 0.6))
    reader, _ = _watch([_scene()] * 5 + [turned])
    assert "far" not in reader.poses()


def test_a_light_push_is_not_missed():
    """A 1 mm push shows in no reading; the hand beside the body ends it."""
    pushed = _scene(hand=(0.45, 0.0, 0.42), near=(0.501, 0.0, 0.4, 3.1))
    away = _scene(near=(0.501, 0.0, 0.4, 3.1))
    reader, _ = _watch([_scene()] * 5 + [pushed] + [away] * 5)
    assert set(reader.poses()) == {"far", "switch"}


def test_a_hand_that_has_not_moved_pushes_nothing():
    """A body that starts beside the resting hand keeps its pose."""
    beside = _scene(hand=(0.45, 0.0, 0.42))
    reader, _ = _watch([beside] * 20)
    assert "near" in reader.poses()


def test_a_held_body_and_what_it_passes_lose_it():
    """Holding ends it for the body, and near another body for that one."""
    held = _scene(near=(0.5, 0.0, 0.4, 3.1), held=1.0)
    reader, _ = _watch([_scene()] * 5 + [held])
    assert set(reader.poses()) == {"far", "switch"}
    carried = _scene(near=(1.4, 0.0, 0.4, 3.1), held=1.0)
    reader, _ = _watch([_scene()] * 5 + [held, carried])
    assert set(reader.poses()) == {"switch"}


def test_a_touched_body_that_then_topples_ends_its_neighbour():
    """The hand touches one body; it falls later, toward the next one."""
    start = _scene(far=(0.72, 0.0, 0.4, 0.0))
    touch = _scene(hand=(0.45, 0.0, 0.42), far=(0.72, 0.0, 0.4, 0.0))
    fallen = _scene(near=(0.6, 0.0, 0.35, 3.1), far=(0.72, 0.0, 0.4, 0.0))
    reader, _ = _watch([start] * 3 + [touch, start])
    assert "far" in reader.poses() and "near" not in reader.poses()
    reader, _ = _watch([start] * 3 + [touch, fallen])
    assert "far" not in reader.poses()


def test_a_switch_that_turns_on_ends_every_exact_pose():
    """A fan moves a body slowly and touches nothing."""
    reader, _ = _watch([_scene()] * 5 + [_scene(is_on=1.0)])
    assert not reader.poses()


def test_no_exact_poses_without_the_exact_first_observation():
    """With a noisy first view there is nothing to keep."""
    noise = ObservationNoise(position=0.01, orientation=0.05)
    reader, views = _watch([_scene()] * 3, noise=noise)
    assert not reader.poses()
    assert views[0].get(_near, "x") != 0.5


def test_a_fork_does_not_change_its_origin():
    """A rehearsal's reader goes its own way."""
    reader, _ = _watch([_scene()] * 3)
    fork = reader.fork()
    fork.step(_scene(is_on=1.0))
    assert not fork.poses() and len(reader.poses()) == 3


def test_the_belief_keeps_an_unmoved_body_exact_and_draws_a_moved_one():
    """No draw spreads the unmoved body; the moved one follows its frames."""
    held = _scene(near=(0.6, 0.0, 0.5, 3.1), held=1.0)
    reader, views = _watch([_scene()] * 5 + [held] * 5)
    belief = stand_unmoved(change_point_belief(views, _NOISE, 64, 0.01),
                           reader.poses())
    assert belief.unmoved == {"far", "switch"}
    assert belief.frame.get(_far, "x") == 1.5
    assert ("far", "x") not in belief.spread
    assert belief.spread[("near", "x")] > 0.0
    assert "not moved since the first observation" in belief.object_line(_far)
    rng = np.random.default_rng(0)
    draws = [belief_draw(belief, rng) for _ in range(8)]
    assert {d.get(_far, "x") for d in draws} == {1.5}
    assert len({d.get(_near, "x") for d in draws}) == 8


def test_the_declared_text_says_what_is_exact():
    """Every prompt and the noise footer build on these two texts."""
    line = "The first observation of each level"
    assert line in _NOISE.describe() and "exact poses" in _NOISE.summary()
    noisy = ObservationNoise(position=0.01, orientation=0.05)
    assert line not in noisy.describe()
    assert "exact poses" not in noisy.summary()


@pytest.mark.parametrize("speed, kept", [(0.0007, True), (0.05, False)])
def test_a_trembling_speed_reading_is_no_switch(speed, kept):
    """A noise-free speed that trembles while the scene settles keeps the exact
    poses; one that shows a moving body ends them."""
    box = Type("box", ["x", "y", "z", "speed"])
    obj = Object("box", box)

    def scene(value):
        return State({
            _hand: np.array([0.0, 0.0, 1.0, 0.04]),
            obj: np.array([1.0, 0.0, 0.4, value]),
        })

    reader, _ = _watch([scene(0.0), scene(speed), scene(0.0)])
    assert ("box" in reader.poses()) == kept
