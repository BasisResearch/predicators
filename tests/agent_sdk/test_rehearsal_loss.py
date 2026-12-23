"""A rehearsal is lost at the first state that loses the level.

The real level stops there. In a rehearsal the plan runs on, and the
scene can come back from the loss, so that its last state looks unhurt.
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.tools.verdicts import _EvalStateCollector, \
    evaluate_states_with, make_solved_check
from predicators.envs.pybullet_balance2 import Balance2Evaluator
from predicators.envs.pybullet_balloons import BalloonsEvaluator
from predicators.envs.pybullet_boil import BoilJugEvaluator
from predicators.envs.pybullet_fan import FanTransferEvaluator
from predicators.structs import GroundAtom, Object, Predicate, State, \
    TaskEvaluator, Type

# (verdict, how many states the episode has where it ends)
_Verdict = Tuple[str, Optional[int]]

_BALL = Object("ball", Type("ball", ["x", "y", "z"]))
_BOX = Object("box", Type("box", ["z", "speed"]))
_BALLOON = Object("balloon0", Type("balloon", ["popped"]))
_JUG = Object("jug0", Type("jug", ["broken", "boiled"]))
_SPAN = Object(
    "span0",
    Type("block", ["z", "half_z", "roll", "pitch", "is_held", "balanced"]))
_LEG = Object("leg", Type("leg", ["z", "half_z"]))


def _atoms(obj: Object, feature: str, low: float, high: float) -> set:
    inside = Predicate("Inside", [obj.type],
                       lambda s, o: low < s.get(o[0], feature) < high)
    return {GroundAtom(inside, [obj])}


def _ball(x: float, z: float = 0.44) -> State:
    return State({_BALL: np.array([x, 0.0, z])})


def _hang(z: float, popped: float = 0.0) -> State:
    return State({
        _BOX: np.array([z, 0.0]),
        _BALLOON: np.array([popped]),
    })


def _jug(boiled: float, broken: float = 0.0) -> State:
    return State({_JUG: np.array([broken, boiled])})


def _beam(balanced: float, falls: bool = False) -> State:
    return State({
        _SPAN:
        np.array([0.525, 0.025, 1.2 if falls else 0.0, 0.0, 0.0, balanced]),
        _LEG:
        np.array([0.45, 0.05]),
    })


def _evaluator(domain: str) -> TaskEvaluator:
    if domain == "fan":
        return FanTransferEvaluator(_atoms(_BALL, "x", -0.04, 0.04))
    if domain == "balloons":
        return BalloonsEvaluator(_atoms(_BOX, "z", 0.7, 0.8))
    if domain == "boil":
        return BoilJugEvaluator(_atoms(_JUG, "boiled", 0.5, 1.5))
    return Balance2Evaluator(_atoms(_SPAN, "balanced", 0.5, 1.5),
                             lose_on_fall=True,
                             dwell_steps=24)


def _judged(evaluator: TaskEvaluator,
            states: Sequence[State],
            prefix: int = 0) -> _Verdict:
    """The rehearsal's verdict on ``states``, after ``prefix`` steps of the
    episode."""
    collector = _EvalStateCollector(None, states[prefix])
    collector.states = list(states[prefix:])
    collector.labels = [None] * (len(collector.states) - 1)
    verdict, end = collector.judge(evaluator, states[:prefix], [None] * prefix)
    if end is None:
        assert not verdict["terminated"]
        return "open", None
    return "won" if verdict["solved"] else "lost", prefix + end


def _read_at_the_end(evaluator: TaskEvaluator, states: Sequence[State]) -> str:
    """The verdict of the win rule read at the end of the plan alone."""
    collector = _EvalStateCollector(None, states[0])
    collector.states = list(states)
    end = collector.first_terminal(evaluator, [])
    if end is None:
        return "open"
    verdict: Dict[str, Any] = evaluate_states_with(evaluator, states[:end],
                                                   [None] * (end - 1))
    return "won" if verdict["solved"] else "lost"


_CASES: Dict[str, Tuple[str, List[State], _Verdict]] = {
    # The hidden loss: the last state looks unhurt.
    "balance: a block falls for a moment, and nothing wins":
    ("balance",
     [_beam(0.0)] * 60 + [_beam(0.0, True)] * 10 + [_beam(0.0)] * 90, ("lost",
                                                                       61)),
    "balance: a block falls for a moment, then the beam balances":
    ("balance", [_beam(0.0)] * 60 + [_beam(0.0, True)] * 10 +
     [_beam(0.0)] * 90 + [_beam(1.0)] * 40, ("lost", 61)),
    # A loss that stays, and the win check as it was.
    "fan: the ball falls": ("fan", [_ball(0.5)] * 60 + [_ball(0.5, 0.1)] * 5,
                            ("lost", 61)),
    "balloons: a balloon bursts":
    ("balloons", [_hang(0.4)] * 60 + [_hang(0.75, 1.0)] * 60, ("lost", 61)),
    "boil: the jug breaks": ("boil", [_jug(0.0)] * 60 + [_jug(0.0, 1.0)] * 9,
                             ("lost", 61)),
    "balance: the beam balances at the end":
    ("balance", [_beam(0.0)] * 60 + [_beam(1.0)] * 40, ("won", 84)),
    "balance: the beam balances, then comes off with no fall":
    ("balance", [_beam(0.0)] * 60 + [_beam(1.0)] * 40 + [_beam(0.0)] * 90,
     ("open", None)),
    "fan: the ball settles, then drifts off":
    ("fan", [_ball(0.5)] * 60 + [_ball(0.0)] * 40 + [_ball(0.1)] * 90, ("open",
                                                                        None)),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_a_state_that_loses_the_level_ends_the_rehearsal(name: str) -> None:
    """Also when the scene comes back from it; the win rule is read at the end
    of the plan."""
    utils.reset_config({"env": "pybullet_balloons"})
    domain, states, expected = _CASES[name]
    for prefix in (0, 40, 59):
        assert _judged(_evaluator(domain), states, prefix) == expected


def test_only_a_passing_loss_changes_a_verdict() -> None:
    """Against the win rule read at the end alone, random sequences differ only
    where a state before the end lost the level."""
    utils.reset_config({"env": "pybullet_balloons"})
    rng = np.random.default_rng(0)
    pools: Dict[str, List[State]] = {
        "fan": [_ball(0.5), _ball(0.0), _ball(0.02)],
        "balloons": [_hang(0.4), _hang(0.75),
                     _hang(0.76)],
        "boil": [_jug(0.0), _jug(0.0), _jug(1.0)],
        "balance": [_beam(0.0), _beam(1.0),
                    _beam(0.0, True)],
    }
    changed = 0
    for domain, pool in pools.items():
        evaluator = _evaluator(domain)
        for _ in range(60):
            states = [pool[0]]
            while len(states) < 150:
                pick = rng.choice(3, p=[0.45, 0.45, 0.1])
                states += [pool[pick]] * int(rng.integers(1, 45))
            old, new = _read_at_the_end(evaluator,
                                        states), _judged(evaluator, states)[0]
            if old != new:
                changed += 1
                assert new == "lost" and any(
                    evaluator.lost(state) for state in states[:-1])
    assert changed > 0


def test_a_search_does_not_accept_a_passing_loss() -> None:
    """A refinement search reads a rollout as a rehearsal does."""
    check = make_solved_check(_evaluator("balance"), None)
    won = [_beam(0.0)] * 60 + [_beam(1.0)] * 40
    fell = [_beam(0.0, True)] * 5 + won
    assert check(won, [None] * (len(won) - 1), False)[0]
    assert not check(fell, [None] * (len(fell) - 1), False)[0]
