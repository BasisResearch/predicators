"""Tests for the range check of a real plan line against its rehearsal."""
from typing import Any, List, Optional

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk import prediction_range, training_check
from predicators.agent_sdk.tools.context import ToolContext
from predicators.observation_noise import ObservationNoise
from predicators.structs import Object, State, Type

_BALL = Type("ball", ["x", "y", "spin"])
_FAN = Type("fan", ["x", "on"])
_ROBOT = Type("robot", ["x"])
_SCORED = {"fan": ["on"], "robot": ["x"], "ball": ["x"]}


def _state(x: float, y: float = 0.0, on: float = 0.0) -> State:
    return State({
        Object("ball", _BALL): np.array([x, y, 0.0], dtype=np.float32),
        Object("fan", _FAN): np.array([x, on], dtype=np.float32),
        Object("robot", _ROBOT): np.array([x], dtype=np.float32),
    })


def _check(real: float,
           draws: List[Optional[float]],
           name: str = "ball.x",
           start: float = 0.0) -> prediction_range.Check:
    found = prediction_range.line_checks(
        "line 1 (Roll)", _SCORED, _state(start), _state(real),
        [None if d is None else _state(d) for d in draws], {"ball"})
    # The scored features but the robot's, and the goal ball's position,
    # less what stayed still for real and in every draw.
    assert {c.name for c in found} <= {"ball.x", "ball.y", "fan.on"}
    return next(c for c in found if c.name == name)


@pytest.fixture(autouse=True)
def _config() -> None:
    utils.reset_config({
        "continual_prediction_range_check": True,
        "continual_prediction_training_bar": True,
    })


def test_a_reading_is_inside_outside_wide_or_unpredicted() -> None:
    """The range is that of the draws that reached the line: a reading beyond
    it by more than the floor is OUTSIDE, a range that covers too much of the
    motion is WIDE, and too few draws give none."""
    inside = _check(0.50, [0.49, 0.51, 0.50, 0.505])
    assert inside.verdict == prediction_range.INSIDE and not inside.missed
    assert (inside.low, inside.high, inside.draws) == pytest.approx(
        (0.49, 0.51, 4))
    # Within the floor of the nearest draw.
    assert _check(0.514, [0.49, 0.51]).verdict == prediction_range.INSIDE
    outside = _check(0.53, [0.49, 0.51])
    assert outside.verdict == prediction_range.OUTSIDE and outside.missed
    assert "OUTSIDE by 0.0200" in outside.describe()
    wide = _check(0.50, [0.30, 0.70])
    assert wide.verdict == prediction_range.WIDE
    assert "WIDE" in wide.describe()
    # A small motion is not WIDE below twice the floor.
    assert _check(0.01, [0.004, 0.012]).verdict == prediction_range.INSIDE
    few = _check(0.50, [0.50, None, None, None])
    assert few.verdict == prediction_range.UNPREDICTED and few.low is None
    assert "UNPREDICTED" in few.describe()


def test_no_check_on_an_object_out_of_sight() -> None:
    """What stands for an object that no camera sees is a guess, so it is
    checked neither before nor after such a line; a camera agent is told whose
    readings they are."""
    seen_type = Type("ball", ["x", "is_seen"])

    def state(x: float, seen: float) -> State:
        return State(
            {Object("ball", seen_type): np.array([x, seen], dtype=np.float32)})

    def names(before: float, after: float) -> List[str]:
        found = prediction_range.line_checks(
            "line 1 (Roll)", {"ball": ["x"]}, state(0.0, before),
            state(0.9, after), [state(0.5, 1), state(0.5, 1)], {"ball"})
        return [c.name for c in found]

    assert names(1, 1) == ["ball.x"]
    assert not names(0, 1) and not names(1, 0)
    missed = [_check(0.53, [0.49, 0.51])]
    assert "your own tracks" not in prediction_range.note(missed)
    utils.update_config({"continual_rgbd_perception": True})
    assert "your own tracks" in prediction_range.note(missed)


def test_what_counts_towards_the_bar() -> None:
    """A check counts for a position of an object of the goal that moved far
    enough: not for a small motion, a position that stayed, or a scored
    feature of another object."""
    assert _check(0.50, [0.5, 0.5]).counts
    assert not _check(0.02, [0.02, 0.02]).counts
    moved = prediction_range.line_checks("l", _SCORED, _state(0.0),
                                         _state(0.5, y=0.5),
                                         [_state(0.5, y=0.5)] * 2, {"ball"})
    assert [(c.name, c.counts) for c in moved] == [("ball.x", True),
                                                   ("ball.y", True)]
    # A quantity that stayed still for real and in every draw gets no check.
    flip = prediction_range.line_checks("l", _SCORED, _state(0.0),
                                        _state(0.0, on=1.0),
                                        [_state(0.0, on=1.0)] * 2, {"ball"})
    assert [(c.name, c.counts) for c in flip] == [("fan.on", False)]
    # Without a model's scored features the goal's positions are still read.
    bare = prediction_range.line_checks("l", {}, _state(0.0), _state(0.5),
                                        [_state(0.5)] * 2, {"ball"})
    assert [c.name for c in bare] == ["ball.x"]


def test_the_tolerance_grows_with_the_observation_noise() -> None:
    """A real reading carries the observation noise and the draws none, so the
    reading is OUTSIDE only past three sigmas of its feature, and a perfect
    model of a moving or resting object is seldom told that it missed."""
    ball = Object("ball", _BALL)
    quiet = ObservationNoise(position=0.001)
    noisy = ObservationNoise(position=0.01)
    assert prediction_range.tolerance(None, ball, "x") == 0.005
    assert prediction_range.tolerance(quiet, ball, "x") == 0.005
    assert prediction_range.tolerance(noisy, ball, "x") == pytest.approx(0.03)
    assert prediction_range.tolerance(noisy, ball, "spin") == 0.005
    utils.update_config({"continual_prediction_range_floor": 0.01})
    assert prediction_range.tolerance(quiet, ball, "x") == 0.01
    utils.update_config({"continual_prediction_range_floor": 0.005})

    def checks(real: float, noise: ObservationNoise) -> List[Any]:
        return prediction_range.line_checks("l", {}, _state(0.0), _state(real),
                                            [_state(0.5)] * 2, {"ball"}, noise)

    assert checks(0.52, quiet)[0].verdict == prediction_range.OUTSIDE
    assert checks(0.52, noisy)[0].verdict == prediction_range.INSIDE
    assert checks(0.54, noisy)[0].verdict == prediction_range.OUTSIDE
    # With a perfect model, noisy readings of a rest and of a motion.
    rng = np.random.default_rng(0)
    for sigma in (0.002, 0.005, 0.01):
        noise = ObservationNoise(position=sigma)
        for end in (0.0, 0.5):
            missed = 0
            for _ in range(2000):
                before, after = rng.normal(0.0, sigma), rng.normal(end, sigma)
                found = prediction_range.line_checks("l", {},
                                                     _state(float(before)),
                                                     _state(float(after)),
                                                     [_state(end)] * 16,
                                                     {"ball"}, noise)
                missed += any(c.missed for c in found)
            assert missed <= 0.02 * 2000, (sigma, end, missed)


def test_the_bar_reads_the_newest_different_motions() -> None:
    """The bar needs its number of different counted motions with few enough
    missed; repeats of one motion count once, and checks that do not count
    never meet it."""
    ends = [0.1 * 2**k for k in range(5)]
    good = [_check(end, [end, end]) for end in ends]
    assert prediction_range.shortfall(good) == ""
    assert "4 of the 5 needed" in prediction_range.shortfall(good[:4])
    # One motion run many times is one check.
    same = [_check(0.5, [0.5, 0.5]) for _ in range(8)]
    assert "1 of the 5 needed" in prediction_range.shortfall(same)
    # Small motions do not count.
    still = [
        _check(0.008 + 0.005 * k, [0.008 + 0.005 * k] * 2) for k in range(8)
    ]
    assert "0 of the 5 needed" in prediction_range.shortfall(still)
    # One miss is allowed, two are not; old misses drop out.
    bad = [_check(end + 0.02, [end, end]) for end in ends]
    assert prediction_range.shortfall(good[:4] + bad[4:]) == ""
    short = prediction_range.shortfall(good[:3] + bad[3:])
    assert "2 of your last 5 checked motions were not predicted" in short
    assert "OUTSIDE" in short
    assert prediction_range.shortfall(bad + good) == ""
    assert [c.real for c in prediction_range.recent(bad + good)
            ] == [c.real for c in reversed(good)]


def test_the_note_shows_the_misses_only() -> None:
    """The agent sees each miss and what it means, and one line when every
    reading was inside."""
    assert prediction_range.note([]) == ""
    hit = prediction_range.note([_check(0.5, [0.5, 0.5])])
    assert hit.startswith("Prediction check: all 1 readings")
    assert "ball.x" not in hit
    told = prediction_range.note(
        [_check(0.5, [0.5, 0.5]),
         _check(0.6, [0.5, 0.5])])
    assert "Prediction check: 1 of 2 readings" in told
    assert told.count("ball.x went") == 1 and "0.0000 -> 0.6000" in told
    assert "does not predict" in told


def test_a_line_that_lost_the_level_is_set_against_the_draws() -> None:
    """A real line that lost the level has no reading; the note says so and how
    many scored draws lost by it, and nothing when none was scored."""
    assert prediction_range.lost_note("line 2 (Push)", 0, 0) == ""
    missed = prediction_range.lost_note("line 2 (Push)", 0, 16)
    assert "line 2 (Push) lost the level" in missed
    assert "0 of the 16 draws" in missed
    assert "did not predict this loss" in missed
    partly = prediction_range.lost_note("line 2 (Push)", 3, 16)
    assert "3 of the 16 draws" in partly
    assert "the other draws did not predict this loss" in partly
    told = prediction_range.lost_note("line 2 (Push)", 16, 16)
    assert "16 of the 16 draws" in told and "did not predict" not in told


def test_the_checks_survive_a_restart_and_hold_the_last_level(
        tmp_path: Any) -> None:
    """The log gives a resumed run its training checks back, and the hold of
    the last training level reads the bar only with the setting on."""
    good = [_check(0.1 * 2**k, [0.1 * 2**k] * 2) for k in range(5)]
    prediction_range.log(str(tmp_path), good[:4], True, 0)
    prediction_range.log(str(tmp_path), good[4:], False, 1)
    assert prediction_range.load(str(tmp_path)) == good[:4]
    assert not prediction_range.load(None)
    ctx = ToolContext(types=set(), predicates=set(), options=set())
    ctx.log_dir = str(tmp_path)
    assert training_check.range_shortfall(ctx) == ""
    ctx.range_bar_applies = True
    assert "4 of the 5 needed" in training_check.range_shortfall(ctx)
    assert "4 of the 5 needed" in training_check.untested_conditions(ctx)
    missing = training_check.missing(ctx)
    assert missing is not None and "has not yet predicted" in missing
    ctx.range_checks.extend(good[4:])
    assert training_check.range_shortfall(ctx) == ""
    assert training_check.untested_conditions(ctx) == ""
    utils.update_config({"continual_prediction_training_bar": False})
    ctx.range_checks.clear()
    assert training_check.range_shortfall(ctx) == ""
