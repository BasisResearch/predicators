"""The range check of a real plan line against its rehearsal
(``continual_prediction_range_check``), a part of the predictive check.

A plan can win in every draw of a model whose motion is wrong: the draws
share the model's form, so they agree with each other and not with the
level. The predictive check (predictive_check.py) scores an outcome in
units of the predictive spread, which holds the fit's own error width
and grows with the draws, so a model that fits badly or draws widely is
never surprised. This check asks the plainer question. After each real
line that a rehearsal covers, each feature the model scores, and the
position of each object of the goal, is compared with the draws:

- OUTSIDE: the reading is more than :func:`tolerance` beyond every draw.
  A real reading carries observation noise and a draw carries none, so
  the tolerance grows with the noise of the feature.
- WIDE: the draws cover more than ``continual_prediction_wide_share`` of
  the real motion, so they do not say where the quantity ends.
- UNPREDICTED: too few draws reached the line.

An object that no camera sees before or after the line gets no check: its
values are then the agent's guess and no reading.

The agent writes nothing for it and sets no limit. Under
``continual_prediction_training_bar`` the last won training level is held
until the recent checks pass (:func:`shortfall`). Two rules decide which
checks count there, so that easy ones cannot meet the bar. A check
counts only for a position of an object of the goal that moved at least
``continual_prediction_min_motion`` in the real line. And two checks of
one quantity that start and end at the same places count once.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from predicators.observation_noise import ObservationNoise, is_unseen
from predicators.settings import CFG
from predicators.structs import Object, State

INSIDE = "inside"
OUTSIDE = "outside"
WIDE = "wide"
UNPREDICTED = "unpredicted"

# The share of a rehearsal's draws that must reach a line for a range.
_REACHED_SHARE = 0.5
# Two checks of one quantity are the same motion when their starts and
# their ends are both this close, as a share of the larger motion.
_SAME_MOTION_SHARE = 0.25
# A quantity is still when its real motion is within this many tolerances:
# the reading before the line carries noise too.
_STILL = 1.5


class Check(NamedTuple):
    """One named quantity after one real plan line, against the draws of the
    line's rehearsal.

    ``low`` and ``high`` are None when too few draws reached the line.
    ``counts`` says whether the check counts towards the training bar.
    """
    line: str
    name: str
    start: float
    real: float
    low: Optional[float]
    high: Optional[float]
    draws: int
    verdict: str
    counts: bool

    @property
    def motion(self) -> float:
        """How far the quantity moved in the real line."""
        return abs(self.real - self.start)

    @property
    def missed(self) -> bool:
        """Whether the model did not predict the reading."""
        return self.verdict != INSIDE

    def describe(self) -> str:
        """The check in one line, for the agent."""
        moved = f"{self.name} went {self.start:.4f} -> {self.real:.4f}"
        if self.low is None or self.high is None:
            return (f"{moved}; too few draws of the rehearsal reached this "
                    "line to give a range (UNPREDICTED)")
        span = (f"the {self.draws} draws gave {self.low:.4f} to "
                f"{self.high:.4f}")
        if self.verdict == OUTSIDE:
            gap = max(self.low - self.real, self.real - self.high)
            return f"{moved}; {span}: OUTSIDE by {gap:.4f}"
        if self.verdict == WIDE:
            return (f"{moved}; {span}: WIDE, the draws cover "
                    f"{self.high - self.low:.4f} of a motion of "
                    f"{self.motion:.4f} and do not say where it ends")
        return f"{moved}; {span}: inside"


def quantities(features: Dict[str, List[str]], goal_objects: Set[str],
               state: State) -> List[Tuple[str, Object, str, bool]]:
    """What a line's check reads in ``state``, as (text, object, feature,
    whether it is a position of a goal object): the scored ``features`` (type
    name -> feature names) of every object but the robot, whose commands drive
    it, and the positions (``continual_prediction_position_features``) of the
    goal's objects.

    An angle is left out.
    """
    found = []
    for obj in sorted(state, key=lambda o: o.name):
        angular = set(getattr(obj.type, "angular_features", ()))
        scored = set(features.get(obj.type.name,
                                  ())) if obj.type.name != "robot" else set()
        for feature in obj.type.feature_names:
            position = (obj.name in goal_objects and feature
                        in CFG.continual_prediction_position_features)
            if feature in angular or not (position or feature in scored):
                continue
            found.append((f"{obj.name}.{feature}", obj, feature, position))
    return found


def _out_of_sight(obj: Object, *states: State) -> bool:
    """Whether some of ``states`` marks ``obj`` as one no camera sees."""
    return any(
        is_unseen(state, other) for state in states for other in state
        if other.name == obj.name)


def _read(state: Optional[State], obj: Object,
          feature: str) -> Optional[float]:
    if state is None:
        return None
    for other in state:
        if other.name == obj.name:
            return float(state.get(other, feature))
    return None


def tolerance(noise: Optional[ObservationNoise], obj: Object,
              feature: str) -> float:
    """How far beyond the draws a real reading of ``feature`` on ``obj`` may
    lie before it is OUTSIDE: ``continual_prediction_range_floor``, or
    ``continual_prediction_range_sigmas`` times the feature's observation noise
    where that is more."""
    sigma = noise.feature_sigma(obj.type, feature) if noise else 0.0
    return max(float(CFG.continual_prediction_range_floor),
               float(CFG.continual_prediction_range_sigmas) * sigma)


def line_checks(label: str,
                features: Dict[str, List[str]],
                before: State,
                after: State,
                draw_states: Sequence[Optional[State]],
                goal_objects: Set[str],
                noise: Optional[ObservationNoise] = None) -> List[Check]:
    """The check of each of :func:`quantities` after one real plan line.

    ``before`` and ``after`` are the real observations around the line,
    ``draw_states`` each draw's state after the same line (None for a
    draw that did not reach it), ``features`` what the model scores and
    ``goal_objects`` the names of the objects in the level's goal.

    The real reading carries the observation ``noise`` and the draws carry
    none, so a reading counts as beyond the draws only past
    :func:`tolerance`. A quantity that stayed within it, for real and in
    every draw, says nothing of the model and gets no check.
    """
    checks = []
    for name, obj, feature, position in quantities(features, goal_objects,
                                                   before):
        start = float(before.get(obj, feature))
        real = _read(after, obj, feature)
        if real is None or _out_of_sight(obj, before, after):
            continue
        floor = tolerance(noise, obj, feature)
        motion = abs(real - start)
        values = [
            v for v in (_read(s, obj, feature) for s in draw_states)
            if v is not None
        ]
        if values and motion <= _STILL * floor and all(
                abs(v - start) <= floor for v in values):
            continue
        counts = (position
                  and motion >= float(CFG.continual_prediction_min_motion))
        if len(values) < 2 or \
                len(values) < _REACHED_SHARE * len(draw_states):
            checks.append(
                Check(label, name, start, real, None, None, len(values),
                      UNPREDICTED, counts))
            continue
        low, high = min(values), max(values)
        if real < low - floor or real > high + floor:
            verdict = OUTSIDE
        elif high - low > max(
                float(CFG.continual_prediction_wide_share) * motion,
                2 * floor):
            verdict = WIDE
        else:
            verdict = INSIDE
        checks.append(
            Check(label, name, start, real, low, high, len(values), verdict,
                  counts))
    return checks


_LOG_NAME = "prediction_range.jsonl"


def log(log_dir: Optional[str], checks: Sequence[Check], train: bool,
        level: int) -> None:
    """Append ``checks`` to ``<log_dir>/prediction_range.jsonl``."""
    if not log_dir:
        return
    try:
        with open(os.path.join(log_dir, _LOG_NAME), "a",
                  encoding="utf-8") as f:
            for check in checks:
                record: Dict[str, Any] = dict(check._asdict())
                record.update(train=train, level=level)
                f.write(json.dumps(record) + "\n")
    except OSError as e:
        logging.warning("Could not log the range checks: %s", e)


def load(log_dir: Optional[str]) -> List[Check]:
    """The training checks ``<log_dir>/prediction_range.jsonl`` holds, oldest
    first: a resumed run reads its bar from them."""
    path = os.path.join(log_dir or "", _LOG_NAME)
    if not log_dir or not os.path.exists(path):
        return []
    checks = []
    try:
        with open(path, encoding="utf-8") as f:
            for text in f:
                record = json.loads(text)
                if record.get("train"):
                    checks.append(Check(*(record[k] for k in Check._fields)))
    except (OSError, ValueError, KeyError, TypeError) as e:
        logging.warning("Could not read the range checks: %s", e)
        return []
    return checks


def note(checks: Sequence[Check]) -> str:
    """What the checks of a request say, for the agent: each miss, or one line
    when every reading was inside; "" for no check."""
    if not checks:
        return ""
    missed = [c for c in checks if c.missed]
    if not missed:
        return (f"Prediction check: all {len(checks)} readings ended inside "
                "the range of the rehearsal's draws.")
    lines = [
        f"Prediction check: {len(missed)} of {len(checks)} readings ended "
        "where the rehearsal's draws did not put them:"
    ]
    lines.extend(f"  {c.line}: {c.describe()}" for c in missed)
    lines.append(
        "  Your model does not predict this motion, also where your "
        "predicates still hold. Find what the draws share that the level "
        "does not, change the model's form or measure what is wide, and fit "
        "again. A range made wide to be safe fails too.")
    if CFG.continual_rgbd_perception:
        lines.append(
            "  The readings are your own tracks from the images. Look at the "
            "latest images first: if a track is wrong, correct "
            "./perception.py and not the model.")
    return "\n".join(lines)


def lost_note(line: str, lost: int, scored: int) -> str:
    """What to say of a real line that lost the level: it has no reading, since
    it stopped where the episode ended, and ``lost`` of the ``scored`` draws
    the task's evaluator scored lost the level by that line.

    "" when the evaluator scored no draw.
    """
    if not scored:
        return ""
    text = (f"Prediction check: {line} lost the level, so it has no reading "
            f"above. {lost} of the {scored} draws the task's evaluator "
            "scored lost the level by that line")
    if lost == scored:
        return text + "."
    return text + (": the rehearsal's draws did not predict this loss."
                   if not lost else
                   ": the other draws did not predict this loss.")


def _same_motion(a: Check, b: Check) -> bool:
    if a.name != b.name:
        return False
    tol = _SAME_MOTION_SHARE * max(a.motion, b.motion)
    return abs(a.start - b.start) <= tol and abs(a.real - b.real) <= tol


def recent(checks: Sequence[Check]) -> List[Check]:
    """The checks the training bar reads: the newest
    ``continual_prediction_bar_motions`` that count, each a different motion,
    newest first."""
    kept: List[Check] = []
    for check in reversed(list(checks)):
        if not check.counts or any(_same_motion(check, k) for k in kept):
            continue
        kept.append(check)
        if len(kept) >= int(CFG.continual_prediction_bar_motions):
            break
    return kept


def shortfall(checks: Sequence[Check]) -> str:
    """What the training bar still asks for
    (``continual_prediction_training_bar``); "" once it is met."""
    need = int(CFG.continual_prediction_bar_motions)
    allowed = int(CFG.continual_prediction_bar_misses)
    kept = recent(checks)
    missed = [c for c in kept if c.missed]
    if len(kept) >= need and len(missed) <= allowed:
        return ""
    floor = float(CFG.continual_prediction_min_motion)
    if len(kept) < need:
        text = (f"{len(kept)} of the {need} needed different motions were "
                "checked")
    else:
        text = (f"{len(missed)} of your last {need} checked motions were "
                f"not predicted (at most {allowed} may be): " +
                "; ".join(f"{c.name} after {c.line} {c.verdict.upper()}"
                          for c in missed))
    return (text + ". A check counts for a position of an object in the "
            f"goal that moves at least {floor:g} in a real line you "
            "rehearsed, and repeats of one motion count once")
