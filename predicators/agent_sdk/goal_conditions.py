"""The agent's own conditions for winning and losing, and which of them its
recordings have tested (``continual_goal_conditions_check``).

A model can hold a rule for something that never happened in a
recording, and no rehearsal shows that the rule is a guess: every draw
shares it. The goal text names what decides a level, so the agent writes
each such condition as a predicate, and a condition that only ever had
one value is one its data say nothing about. Before the first test level
opens, the agent makes each of them happen while a mistake costs a
reset, or writes down why it cannot.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from itertools import permutations
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence, \
    Set, Tuple

import numpy as np

from predicators.agent_sdk.proposal_exec import exec_code_safely
from predicators.observation_noise import ObservationNoise
from predicators.structs import Object, Predicate, State, \
    _classifier_accepts_latent

GOAL, LOSING, REASONS = "GOAL", "LOSING", "REASONS"
# A value counts as seen once it holds for this many frames in a row. The
# goal text can set a limit at the resting value itself, and a condition
# with its limit 0.3 sigma from rest is flipped by the noise alone for 3
# frames in a row in nearly every recording, for 10 in one of 50.
_FRAMES = 10
# How many of an episode's last frames say how it ended.
_CLOSE = 3
# Two objects are enough for a condition, and three would make a check of
# every grounding on every frame slow.
_MAX_ARITY = 2
# The most readings a message names for one condition.
_MAX_READINGS = 8
# GAME_OVERs that no condition of the level explains.
_OTHER_ENDS = ("horizon", "env_failure", "abandoned")

Reading = Tuple[str, str]


class Recording(NamedTuple):
    """An episode as the agent observed it.

    ``number`` is the agent's number for it, ``end`` the scorecard's
    word for how it ended, and ``after_end`` how many frames were
    recorded past that.
    """
    number: int
    states: Sequence[State]
    end: str
    after_end: int = 0

    @property
    def won(self) -> bool:
        """Whether the episode won its level."""
        return self.end == "win"

    @property
    def lost(self) -> bool:
        """Whether the episode ended in a loss that a condition explains."""
        kind, _, reason = self.end.partition(":")
        return kind == "game_over" and not reason.startswith(_OTHER_ENDS)

    @property
    def last(self) -> int:
        """The index of the frame the episode ended on."""
        return max(len(self.states) - 1 - self.after_end, 0)


@dataclass(frozen=True)
class Conditions:
    """What ``predicates.py`` declares, and what is wrong with it."""
    goal: Tuple[Predicate, ...] = ()
    losing: Tuple[Predicate, ...] = ()
    reasons: Dict[str, str] = field(default_factory=dict)
    problems: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Untested:
    """A condition the recordings never showed at ``missing`` for long enough.

    ``frames`` is the most frames in a row they did, and ``reached`` how
    far the readings it uses went.
    """
    name: str
    missing: bool
    frames: int = 0
    reached: Tuple[str, ...] = ()

    def __str__(self) -> str:
        notes = []
        if self.frames:
            notes.append(f"for at most {self.frames} frame(s) in a row, "
                         f"{_FRAMES} needed")
        if self.reached:
            notes.append(f"reached so far: {', '.join(self.reached)}")
        text = f"`{self.name}` {str(self.missing).lower()}"
        return text + (f" ({'; '.join(notes)})" if notes else "")


@dataclass(frozen=True)
class Report:
    """Where the conditions stand against the recordings."""
    problems: Tuple[str, ...] = ()
    untested: Tuple[Untested, ...] = ()
    # What the agent gave a reason for instead: name -> reason.
    excused: Dict[str, str] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        """Whether nothing is left to do."""
        return not self.problems and not self.untested

    def message(self) -> Optional[str]:
        """What the agent still has to do, or None."""
        parts = []
        if self.problems:
            parts.append("Correct your conditions in `./predicates.py`: " +
                         " ".join(self.problems))
        if self.untested:
            parts.append(
                "Not seen in your recordings: " +
                "; ".join(str(u) for u in self.untested) +
                ". So your model's rules for this are untested. While this "
                "level is open, reset it and run an experiment that should "
                "make it happen. If your experiment went far enough and the "
                "condition did not change, the condition may be wrong: "
                "correct it. If you cannot test it, say why in "
                f"`{REASONS}`. Not seeing it in a milder test is not a "
                "reason. Your win stays recorded.")
        return " ".join(parts) or None

    def short(self) -> str:
        """What is left, for the record of a hold that ended without it."""
        left = [f"{u.name} {str(u.missing).lower()}" for u in self.untested]
        if self.problems:
            left.append("conditions that do not load or do not match the "
                        "episodes' ends")
        return ", ".join(left)


def _read_list(name: str, found: Any,
               problems: List[str]) -> Tuple[Predicate, ...]:
    """The usable predicates of one exported list; the rest are problems."""
    if not isinstance(found, (list, tuple)):
        problems.append(f"`{name}` must be a list of Predicates.")
        return ()
    kept: Dict[str, Predicate] = {}
    for entry in found:
        if not isinstance(entry, Predicate):
            problems.append(f"`{name}` holds {entry!r:.80}, which is not a "
                            "Predicate.")
        elif _classifier_accepts_latent(entry._classifier):  # pylint: disable=protected-access
            problems.append(f"`{entry.name}` reads `latent`, your model's "
                            "memory. Write it on the observation.")
        elif entry.arity > _MAX_ARITY:
            problems.append(f"`{entry.name}` takes {entry.arity} objects; "
                            f"use at most {_MAX_ARITY}.")
        else:
            kept[entry.name] = entry
    return tuple(kept.values())


def load_conditions(code: Optional[str], context: Dict[str,
                                                       Any]) -> Conditions:
    """Read the conditions that ``code``, the text of ``predicates.py``,
    exports; ``context`` is the namespace the file runs in."""
    if code is None:
        return Conditions(problems=(
            f"there is no such file; export `{GOAL}` and `{LOSING}` there.", ))
    _, err = exec_code_safely(code, context, GOAL)
    if err is not None and not err.startswith("Code executed"):
        return Conditions(problems=(
            f"the file does not run: {err.strip().splitlines()[-1][:300]}", ))
    problems = [
        f"`{name}` is missing." for name in (GOAL, LOSING)
        if name not in context
    ]
    goal = _read_list(GOAL, context.get(GOAL, []), problems)
    losing = _read_list(LOSING, context.get(LOSING, []), problems)
    if not goal and not problems:
        problems.append(f"`{GOAL}` is empty.")
    both = {p.name for p in goal} & {p.name for p in losing}
    problems += [f"`{name}` is in both lists." for name in sorted(both)]
    reasons = context.get(REASONS, {})
    if not isinstance(reasons, dict):
        problems.append(f"`{REASONS}` must be a dict from a name to your "
                        "reason.")
        reasons = {}
    return Conditions(
        goal, losing, {
            str(name): str(why).strip()
            for name, why in reasons.items() if str(why).strip()
        }, tuple(problems))


def _groundings(pred: Predicate, state: State) -> Iterator[Tuple[Object, ...]]:
    """The distinct objects of ``state`` that ``pred`` applies to."""
    for objects in permutations(state, pred.arity):
        if all(o.is_instance(t) for o, t in zip(objects, pred.types)):
            yield objects


def _longest(values: Sequence[bool], wanted: bool) -> int:
    """The most frames in a row that ``wanted`` held for."""
    longest = run = 0
    for value in values:
        run = run + 1 if value == wanted else 0
        longest = max(longest, run)
    return longest


def _readings(pred: Predicate, states: Sequence[State]) -> List[Reading]:
    """The object features ``pred`` looks up on ``states``, in the order it
    reads them."""
    found: Dict[Reading, None] = {}

    def watch(state: State) -> State:
        kind = type(state)

        def get(self: Any, obj: Object, feature_name: str) -> Any:
            found.setdefault((obj.name, feature_name))
            return kind.get(self, obj, feature_name)

        seen = copy.copy(state)
        seen.__class__ = type(kind.__name__, (kind, ), {"get": get})
        return seen

    for state in states:
        for objects in _groundings(pred, state):
            pred.holds(watch(state), objects)
    return list(found)


def _reached(readings: Sequence[Reading],
             recordings: Sequence[Recording]) -> Tuple[str, ...]:
    """The lowest and highest value each reading held: medians over as many
    frames as a condition must hold for, and the frame that ended an episode.

    The noise is what the agent was told of.
    """
    noise = ObservationNoise.from_cfg()
    out = []
    for name, feature in readings[:_MAX_READINGS]:
        low, high, sigma = np.inf, -np.inf, 0.0
        for rec in recordings:
            obj = next((o for o in rec.states[0] if o.name == name), None)
            if obj is None:
                continue
            if noise.declared:
                sigma = noise.feature_sigma(obj.type, feature)
            values = np.array([float(s.get(obj, feature)) for s in rec.states])
            if len(values) >= _FRAMES:
                runs = np.lib.stride_tricks.sliding_window_view(
                    values, _FRAMES)
                middles = np.median(runs, axis=1)
                low = min(low, float(middles.min()))
                high = max(high, float(middles.max()))
            if rec.won or rec.lost:
                low = min(low, float(values[rec.last]))
                high = max(high, float(values[rec.last]))
        if low <= high:
            out.append(f"{name}.{feature} {low:.3g} to {high:.3g}" +
                       (f" with noise {sigma:.3g}" if sigma > 0.0 else ""))
    return tuple(out)


def _judge(
    pred: Predicate, is_goal: bool, recordings: Sequence[Recording]
) -> Tuple[Set[bool], Dict[bool, int], List[int]]:
    """The values ``pred`` was seen at on any objects, the most frames in a row
    it held each, and for each recording on how many of its last frames it was
    true on some objects.

    The frame that ended an episode counts alone when it agrees with the
    end: nothing follows it.
    """
    seen: Set[bool] = set()
    longest = {True: 0, False: 0}
    at_end = []
    for rec in recordings:
        close = np.zeros(min(_CLOSE, rec.last + 1), dtype=bool)
        for objects in _groundings(pred, rec.states[0]):
            values = [bool(pred.holds(s, objects)) for s in rec.states]
            for value in longest:
                longest[value] = max(longest[value], _longest(values, value))
            if (rec.won and values[rec.last] == is_goal) or \
                    (rec.lost and values[rec.last] != is_goal):
                seen.add(values[rec.last])
            close |= values[rec.last + 1 - len(close):rec.last + 1]
        at_end.append(int(close.sum()))
    seen |= {value for value, frames in longest.items() if frames >= _FRAMES}
    return seen, longest, at_end


def check_conditions(conditions: Conditions,
                     recordings: Sequence[Recording]) -> Report:
    """Compare the conditions with the recordings of every training level.

    A won episode must show each goal condition at its end, and a lost
    one some losing condition; a condition holds when it does for any
    objects it applies to, since only the agent knows which it means.
    The message names the agent's own conditions and ends it has seen.
    """
    recordings = [rec for rec in recordings if rec.states]
    problems = list(conditions.problems)
    untested: List[Untested] = []
    excused: Dict[str, str] = {}
    unexplained = {rec.number for rec in recordings if rec.lost}
    for pred in conditions.goal + conditions.losing:
        is_goal = pred in conditions.goal
        try:
            seen, longest, at_end = _judge(pred, is_goal, recordings)
        except Exception as e:  # pylint: disable=broad-except
            problems.append(f"`{pred.name}` raised {type(e).__name__} on "
                            f"your recordings: {str(e)[:200]}.")
            # It may be the condition that a loss showed.
            unexplained.clear()
            continue
        for rec, true in zip(recordings, at_end):
            # A goal may be reached on the last frame alone, while one
            # noisy frame proves no loss.
            if rec.won and is_goal and not true:
                problems.append(f"recording {rec.number} was won, but your "
                                f"goal condition `{pred.name}` was false at "
                                "its end.")
            if rec.won and not is_goal and 2 * true > _CLOSE:
                problems.append(f"recording {rec.number} was won, but your "
                                f"losing condition `{pred.name}` was true at "
                                "its end.")
            if true and not is_goal:
                unexplained.discard(rec.number)
        for value in {True, False} - seen:
            if pred.name in conditions.reasons:
                excused[pred.name] = conditions.reasons[pred.name]
                continue
            frames = [
                s for rec in recordings
                for s in (rec.states[0], rec.states[rec.last])
            ]
            untested.append(
                Untested(pred.name, value, longest[value],
                         _reached(_readings(pred, frames), recordings)))
    # A condition that did not load may be the one a loss showed.
    for index in sorted(unexplained) if not conditions.problems else ():
        name = f"recording {index}"
        if name in conditions.reasons:
            excused[name] = conditions.reasons[name]
        else:
            problems.append(f"{name} ended in GAME_OVER, but none of your "
                            "losing conditions was true at its end.")
    return Report(tuple(problems), tuple(untested), excused)
