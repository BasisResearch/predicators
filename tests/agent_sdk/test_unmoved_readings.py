"""The note on readings that stood at zero in every recording."""
from types import SimpleNamespace

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.unmoved_readings import unmoved_note, \
    unmoved_readings
from predicators.approaches.agent_continual_approach import \
    AgentContinualApproach
from predicators.observation_noise import ObservationNoise
from predicators.structs import Object, State, Type

_TANK_TYPE = Type("tank", ["x", "level", "size", "cracked"],
                  sensor_features=["level"])
_TANK = Object("tank0", _TANK_TYPE)
_ROBOT_TYPE = Type("robot", ["force"])
_ROBOT = Object("robot", _ROBOT_TYPE)
_SIGMA = 0.07
_NOISE = ObservationNoise(position=0.01, scalar=_SIGMA)


def _recording(levels, cracked=0.0, seed=0, sigma=_SIGMA):
    """Frames of a tank at x = 0 whose noisy level follows ``levels``."""
    noise = sigma * np.random.default_rng(seed).standard_normal(len(levels))
    return [
        State({
            _TANK: np.array([0.0, level + e, 0.4, cracked]),
            _ROBOT: np.zeros(1)
        }) for level, e in zip(levels, noise)
    ]


def test_a_reading_that_stood_at_zero_is_named():
    """The level never rose past its noise and the flag was never raised.

    The size rests at another value, the position is a pose and the
    robot reads itself: none of them is named.
    """
    recordings = [_recording(np.zeros(400), seed=s) for s in range(20)]
    assert unmoved_readings(recordings, _NOISE,
                            {"tank", "robot"}) == [("tank", "cracked"),
                                                   ("tank", "level")]


def test_a_change_in_one_recording_is_enough():
    """A lasting rise below one frame's noise counts as seen, at the end of a
    recording too, and so does a flag raised once."""
    still = _recording(np.zeros(100))
    rise = _recording(np.r_[np.zeros(100), np.full(16, 1.5 * _SIGMA)], seed=1)
    assert unmoved_readings([still, rise], _NOISE,
                            {"tank"}) == [("tank", "cracked")]
    raised = _recording(np.zeros(100), cracked=1.0, seed=2)
    assert unmoved_readings([still, raised], _NOISE,
                            {"tank"}) == [("tank", "level")]


def test_only_types_of_the_level_are_read():
    """A type the level does not hold cannot change there."""
    assert not unmoved_readings([_recording(np.zeros(50))], _NOISE, {"box"})
    assert not unmoved_readings([], _NOISE, {"tank"})
    assert not unmoved_readings([[]], _NOISE, {"tank"})


def test_the_note_stays_short():
    """At most four readings are named; the rest are counted."""
    assert unmoved_note([]) is None
    note = unmoved_note([("tank", "level")])
    assert note is not None and "recording so far: tank.level." in note
    note = unmoved_note([("tank", f"flag{i}") for i in range(6)])
    assert note is not None
    assert "tank.flag3 and 2 more." in note and "flag4" not in note


@pytest.mark.parametrize("on, conditions, resets, rounds, shown", [
    (True, False, False, 0, True),
    (False, False, False, 0, False),
    (True, True, False, 0, False),
    (True, False, True, 0, False),
    (True, False, False, 1, False),
])
def test_the_message_that_opens_a_level_without_resets_carries_it(
        on, conditions, resets, rounds, shown):
    """Once per level, only under the setting, only where resets are refused,
    and not beside the check of the agent's own conditions."""
    utils.reset_config({
        "continual_unmoved_readings_note": on,
        "continual_goal_conditions_check": conditions,
        "continual_obs_noise_scalar": _SIGMA,
    })
    states = _recording(np.zeros(50))
    approach = object.__new__(AgentContinualApproach)
    approach._level_rounds = rounds  # pylint: disable=protected-access
    approach._offline_dataset = SimpleNamespace(  # pylint: disable=protected-access
        trajectories=[SimpleNamespace(states=states)])
    approach._online_trajectories = []  # pylint: disable=protected-access
    session = SimpleNamespace(observe=lambda: SimpleNamespace(
        frame=states[0], ledger=SimpleNamespace(resets_allowed=resets)))
    note = approach._unmoved_readings_note(session)  # pylint: disable=protected-access
    assert (note is not None) == shown
