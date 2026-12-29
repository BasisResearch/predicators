"""Tests for the watched quantities of a plan line."""
from typing import Any, List, Optional

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk import training_check, watched
from predicators.agent_sdk.sketch_parsing import parse_condition_annotations, \
    parse_watch_annotations, strip_condition_annotations
from predicators.agent_sdk.tools.context import ToolContext
from predicators.structs import Object, State, Type

_BALL = Type("ball", ["x", "y", "spin"])
_ROBOT = Type("robot", ["x"])


def _state(x: float, y: float = 0.0, spin: float = 0.0) -> State:
    return State({
        Object("ball", _BALL):
        np.array([x, y, spin], dtype=np.float32),
        Object("robot", _ROBOT):
        np.array([x], dtype=np.float32),
    })


def _check(real: float,
           draws: List[Optional[float]],
           names: Any = ("ball.x", ),
           start: float = 0.0) -> watched.Check:
    found = watched.line_checks(
        "line 1 (Roll)", list(names), _state(start), _state(real),
        [None if d is None else _state(d) for d in draws], {"ball"})
    assert len(found) == 1
    return found[0]


@pytest.fixture(autouse=True)
def _config() -> None:
    utils.reset_config({
        "continual_watched_quantities": True,
        "continual_watched_training_bar": True,
    })


def test_watch_annotation_parses_beside_the_conditions() -> None:
    """`watch {...}` gives its names per line, is no atom of a condition, and
    is stripped with the conditions."""
    text = ("Roll(ball:ball)[0.5] during {Up(ball:ball)} "
            "watch {ball.x, ball.y} -> {Up(ball:ball)}\n"
            "note in between\nRoll(ball:ball)[0.1]")
    assert parse_watch_annotations(text, {"Roll"}) == [["ball.x", "ball.y"],
                                                       []]
    found = parse_condition_annotations(text, set(), [], {"Roll"})
    assert [sorted(entry) for entry in found] == [["during"], []]
    assert "watch" not in strip_condition_annotations(text)


def test_names_resolve_or_say_what_is_wrong() -> None:
    """A name reads a feature of an object, with or without the type; another
    name raises with the syntax."""
    state = _state(0.0)
    assert [
        n for n, _, _ in watched.resolve(["ball.x", "ball:ball.y"], state)
    ] == ["ball.x", "ball.y"]
    for bad in ("ball", "ball.height", "cup.x"):
        with pytest.raises(ValueError, match="object.feature"):
            watched.resolve([bad], state)


def test_a_reading_is_inside_outside_wide_or_unpredicted() -> None:
    """The range is that of the draws that reached the line: a reading beyond
    it by more than the floor is OUTSIDE, a range that covers too much of the
    motion is WIDE, and too few draws give none."""
    inside = _check(0.50, [0.49, 0.51, 0.50, 0.505])
    assert inside.verdict == watched.INSIDE and not inside.missed
    assert (inside.low, inside.high, inside.draws) == pytest.approx(
        (0.49, 0.51, 4))
    # Within the floor of the nearest draw.
    assert _check(0.514, [0.49, 0.51]).verdict == watched.INSIDE
    outside = _check(0.53, [0.49, 0.51])
    assert outside.verdict == watched.OUTSIDE and outside.missed
    assert "OUTSIDE by 0.0200" in outside.describe()
    wide = _check(0.50, [0.30, 0.70])
    assert wide.verdict == watched.WIDE and "WIDE" in wide.describe()
    # A small motion is not WIDE below twice the floor.
    assert _check(0.01, [0.004, 0.012]).verdict == watched.INSIDE
    few = _check(0.50, [0.50, None, None, None])
    assert few.verdict == watched.UNPREDICTED and few.low is None
    assert "UNPREDICTED" in few.describe()


def test_what_counts_towards_the_bar() -> None:
    """A check counts for a position of an object of the goal that moved far
    enough: not for another object, another feature, or a small motion."""
    assert _check(0.50, [0.5, 0.5]).counts
    assert not _check(0.02, [0.02, 0.02]).counts
    assert not _check(0.50, [0.5, 0.5], names=("robot.x", )).counts
    spin = watched.line_checks("l", ["ball.spin"], _state(0.0),
                               _state(0.0, spin=1.0), [_state(0.0, spin=1.0)],
                               {"ball"})
    assert not spin[0].counts
    # What the bar reads on every line: the goal's positions that moved.
    assert watched.moved_positions(_state(0.0), _state(0.5, 0.01), {"ball"},
                                   []) == ["ball.x"]
    assert not watched.moved_positions(_state(0.0), _state(0.5), {"ball"},
                                       ["ball:ball.x"])
    assert not watched.moved_positions(_state(0.0), _state(0.5), set(), [])


def test_the_bar_reads_the_newest_different_motions() -> None:
    """The bar needs its number of different counted motions with few enough
    missed; repeats of one motion count once, and checks that do not count
    never meet it."""
    ends = [0.1 * 2**k for k in range(5)]
    good = [_check(end, [end, end]) for end in ends]
    assert watched.shortfall(good) == ""
    assert "4 of the 5 needed" in watched.shortfall(good[:4])
    # One motion run many times is one check.
    same = [_check(0.5, [0.5, 0.5]) for _ in range(8)]
    assert "1 of the 5 needed" in watched.shortfall(same)
    # Quantities that stay still do not count.
    still = [_check(0.001 * k, [0.001 * k] * 2) for k in range(1, 9)]
    assert "0 of the 5 needed" in watched.shortfall(still)
    # One miss is allowed, two are not; old misses drop out.
    bad = [_check(end + 0.02, [end, end]) for end in ends]
    assert watched.shortfall(good[:4] + bad[4:]) == ""
    short = watched.shortfall(good[:3] + bad[3:])
    assert "2 of your last 5 watched motions were not predicted" in short
    assert "OUTSIDE" in short
    assert watched.shortfall(bad + good) == ""
    assert [c.real for c in watched.recent(bad + good)
            ] == [c.real for c in reversed(good)]


def test_the_note_names_each_check() -> None:
    """The agent sees every check, and what a miss means once."""
    assert watched.note([]) == ""
    hit = watched.note([_check(0.5, [0.5, 0.5])])
    assert "line 1 (Roll): ball.x went 0.0000 -> 0.5000" in hit
    assert "does not predict" not in hit
    assert "does not predict" in watched.note([_check(0.6, [0.5, 0.5])])


def test_the_checks_survive_a_restart_and_hold_the_last_level(
        tmp_path: Any) -> None:
    """The log gives a resumed run its training checks back, and the hold of
    the last training level reads the bar only with the setting on."""
    good = [_check(0.1 * 2**k, [0.1 * 2**k] * 2) for k in range(5)]
    watched.log(str(tmp_path), good[:4], True, 0)
    watched.log(str(tmp_path), good[4:], False, 1)
    assert watched.load(str(tmp_path)) == good[:4]
    assert not watched.load(None)
    ctx = ToolContext(types=set(), predicates=set(), options=set())
    ctx.log_dir = str(tmp_path)
    assert training_check.watched_shortfall(ctx) == ""
    ctx.watched_bar_applies = True
    assert "4 of the 5 needed" in training_check.watched_shortfall(ctx)
    assert "4 of the 5 needed" in training_check.untested_conditions(ctx)
    missing = training_check.missing(ctx)
    assert missing is not None and "has not yet predicted" in missing
    ctx.watched_checks.extend(good[4:])
    assert training_check.watched_shortfall(ctx) == ""
    assert training_check.untested_conditions(ctx) == ""
    utils.update_config({"continual_watched_training_bar": False})
    ctx.watched_checks.clear()
    assert training_check.watched_shortfall(ctx) == ""
