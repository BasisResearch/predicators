"""Tests for the agent's conditions for winning and losing."""
from typing import Any, List, Optional

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.goal_conditions import Recording, Report, \
    check_conditions, load_conditions
from predicators.structs import Object, Predicate, State, Type

_TANK = Type("tank", ["level", "leak"])
_TANKS = [Object("tank0", _TANK), Object("tank1", _TANK)]

_CODE = """
GOAL = [Predicate("Full", [tank_type],
                  lambda s, o: s.get(o[0], "level") > 0.8)]
LOSING = [Predicate("Leaked", [tank_type],
                    lambda s, o: s.get(o[0], "leak") > 0.5)]
"""


def _states(levels: List[float],
            leaks: Optional[List[float]] = None) -> List[State]:
    """One state per level of the first tank; the second stays empty."""
    leaks = leaks or [0.0] * len(levels)
    return [
        State({
            _TANKS[0]: np.array([level, leak]),
            _TANKS[1]: np.array([0.0, 0.0])
        }) for level, leak in zip(levels, leaks)
    ]


def _check(code: Optional[str], *recordings: Recording) -> Report:
    context = {"Predicate": Predicate, "tank_type": _TANK}
    return check_conditions(load_conditions(code, context), recordings)


_WON = Recording(0, _states([0.0] * 10 + [0.5, 0.9]), "win")


def test_a_condition_never_seen_both_ways_is_untested() -> None:
    """A win shows the goal condition both ways and the losing one only false;
    the message says how far its reading went."""
    report = _check(_CODE, _WON)
    assert not report.done and not report.problems
    [left] = report.untested
    assert (left.name, left.missing) == ("Leaked", True)
    message = report.message() or ""
    assert "`Leaked` true (reached so far: tank0.leak 0 to 0" in message
    assert report.short() == "Leaked true"
    # An experiment that falls short moves the reported reach.
    near = Recording(1, _states([0.9] * 14, [0.0] * 4 + [0.3] * 10), "reset")
    assert "tank0.leak 0 to 0.3" in str(_check(_CODE, _WON, near).untested[0])
    # One that makes it happen ends the wait.
    leaked = Recording(1, _states([0.9] * 14, [0.0] * 4 + [1.0] * 10),
                       "in_progress")
    report = _check(_CODE, _WON, leaked)
    assert report.done and report.message() is None and report.short() == ""


def test_a_flicker_tests_nothing_and_an_ending_frame_does() -> None:
    """Nine frames in a row are not enough; the frame that ended the episode
    counts alone when it agrees with the end, and frames recorded after it do
    not hide it."""
    flicker = Recording(1, _states([0.9] * 14, [0.0] * 4 + [1.0] * 9 + [0.0]),
                        "reset")
    [left] = _check(_CODE, _WON, flicker).untested
    assert str(left).startswith(
        "`Leaked` true (for at most 9 frame(s) in a row, 10 needed; reached")
    end = _states([0.9] * 4, [0.0, 0.0, 1.0, 0.0])
    assert _check(_CODE, _WON, Recording(1, end, "game_over:rejected: leak",
                                         1)).done
    for other in ("reset", "win"):
        assert not _check(_CODE, _WON, Recording(1, end, other, 1)).done


def test_the_reach_names_the_noise_of_a_reading() -> None:
    """The message gives the declared noise beside a noisy reading's range, and
    the range is of medians, which the noise moves little."""
    utils.reset_config({"continual_obs_noise_position": 0.1})
    tank = Type("tank", ["x"])
    obj = Object("tank0", tank)
    rng = np.random.default_rng(0)
    states = [
        State({obj: np.array([rng.normal(0.0, 0.1)])}) for _ in range(300)
    ]
    code = ("GOAL = [Predicate('Here', [tank_type], "
            "lambda s, o: s.get(o[0], 'x') < 0.35)]\nLOSING = []")
    context = {"Predicate": Predicate, "tank_type": tank}
    report = check_conditions(load_conditions(code, context),
                              [Recording(0, states, "reset")])
    [reached] = report.untested[0].reached
    assert reached.endswith("with noise 0.1")
    low, high = (float(reached.split()[k]) for k in (1, 3))
    assert -0.15 < low < 0.0 < high < 0.15
    utils.reset_config({})


def test_a_reason_replaces_the_experiment() -> None:
    """A written reason is accepted for a condition; an empty one is not."""
    report = _check(_CODE + 'REASONS = {"Leaked": "no way to pierce it"}',
                    _WON)
    assert report.done and report.excused == {"Leaked": "no way to pierce it"}
    assert not _check(_CODE + 'REASONS = {"Leaked": " "}', _WON).done
    assert "`REASONS` must be a dict" in _check(_CODE + "REASONS = []",
                                                _WON).problems[0]


def test_the_conditions_are_compared_with_how_episodes_ended() -> None:
    """A won episode must show the goal conditions and no losing one, and a
    lost one some losing condition, unless no condition explains its end."""
    low = Recording(3, _states([0.0, 0.1, 0.1, 0.1]), "win")
    assert "recording 3 was won, but your goal condition `Full` was false" \
        in _check(_CODE, low).problems[0]
    leaking = Recording(3, _states([0.0] * 10 + [0.9] * 3, [1.0] * 13), "win")
    assert "your losing condition `Leaked` was true" in \
        _check(_CODE, leaking).problems[0]
    # One noisy last reading is no contradiction.
    noisy = Recording(3, _states([0.0, 0.9, 0.9, 0.7], [0.0, 0.0, 0.0, 1.0]),
                      "win")
    assert not _check(_CODE, noisy).problems
    lost = Recording(4, _states([0.0] * 4), "game_over:rejected: a rule")
    assert _check(_CODE, _WON, lost).problems == (
        "recording 4 ended in GAME_OVER, but none of your losing conditions "
        "was true at its end.", )
    assert not _check(_CODE + 'REASONS = {"recording 4": "not observable"}',
                      _WON, lost).problems
    for end in ("game_over:horizon", "game_over:env_failure: x", "reset"):
        assert not _check(_CODE, _WON, lost._replace(end=end)).problems


@pytest.mark.parametrize("code,problem", [
    (None, "there is no such file"),
    ("GOAL = [", "the file does not run"),
    ("LEARNED_PREDICATES = []", "`GOAL` is missing. `LOSING` is missing."),
    ("GOAL = []\nLOSING = []", "`GOAL` is empty"),
    ("GOAL = 3\nLOSING = []", "`GOAL` must be a list"),
    ("GOAL = [3]\nLOSING = []", "3, which is not a Predicate"),
    (_CODE + "LOSING = GOAL", "`Full` is in both lists"),
    (_CODE + "LOSING = [Predicate('Hot', [tank_type], "
     "lambda s, o, latent=None: True)]", "`Hot` reads `latent`"),
    (_CODE + "LOSING = [Predicate('Far', [tank_type] * 3, "
     "lambda s, o: True)]", "`Far` takes 3 objects"),
    (_CODE + "LOSING = [Predicate('Hot', [tank_type], "
     "lambda s, o: s.get(o[0], 'heat') > 1)]", "`Hot` raised ValueError"),
    (_CODE + "LOSING = [Predicate('Hid', [tank_type], "
     "lambda s, o: s.privileged['heat'] > 1)]", "`Hid` raised TypeError"),
])
def test_conditions_that_cannot_be_read_are_named(code: Any,
                                                  problem: str) -> None:
    """A missing, broken or unobservable condition is reported, not raised."""
    report = _check(code, _WON)
    assert not report.done
    message = report.message() or ""
    assert problem in message
