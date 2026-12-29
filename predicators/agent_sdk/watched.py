"""The quantities a plan line names for a check against its rehearsal
(``continual_watched_quantities``).

A plan can win in every draw of a model whose motion is wrong: the draws
share the model's form, so they agree with each other and not with the
level. A predicate hides this while the motion still ends on the right
side of its limit. So a plan line may name the few numbers its plan
depends on, ``watch {ball.x, ball.y}``. The agent picks the names only.
The range comes from the draws of the line's rehearsal, and after the
real line the reading is compared with it:

- OUTSIDE: the reading is more than ``continual_watched_floor`` beyond
  the draws.
- WIDE: the draws cover more than ``continual_watched_wide_share`` of the
  real motion, so they do not say where the quantity ends.
- UNPREDICTED: too few draws reached the line.

Under ``continual_watched_training_bar`` the last won training level is
held until the recent checks pass (:func:`shortfall`). Two rules decide
which checks count there, so that easy ones cannot meet the bar. A check
counts only for a position (``continual_watched_position_features``) of
an object of the goal that moved at least ``continual_watched_min_motion``
in the real line. And two checks of one quantity that start and end at
the same places count once. Under the bar the positions of the goal's
objects are read after every rehearsed line, named or not, so leaving a
doubtful motion unnamed does not hide it.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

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


def resolve(names: Sequence[str],
            state: State) -> List[Tuple[str, Object, str]]:
    """The object and feature each of ``names`` (``object.feature``) reads in
    ``state``.

    Raises ``ValueError`` on a name that is no feature of an object.
    """
    objects = {obj.name: obj for obj in state}
    found = []
    for raw in names:
        name = raw.strip()
        head, _, feature = name.rpartition(".")
        # An object may be written with its type, `ball:ball.x`.
        obj = objects.get(head.split(":", 1)[0])
        if obj is None or feature not in obj.type.feature_names:
            raise ValueError(
                f"`watch` names `{name}`, which is not a feature of an "
                "object here. Write `object.feature`, for example "
                "`watch {ball.x, ball.y}`.")
        found.append((f"{obj.name}.{feature}", obj, feature))
    return found


def _read(state: Optional[State], obj: Object,
          feature: str) -> Optional[float]:
    if state is None:
        return None
    for other in state:
        if other.name == obj.name:
            return float(state.get(other, feature))
    return None


def line_checks(label: str, names: Sequence[str], before: State, after: State,
                draw_states: Sequence[Optional[State]],
                goal_objects: Set[str]) -> List[Check]:
    """The check of each of ``names`` after one real plan line.

    ``before`` and ``after`` are the real observations around the line,
    ``draw_states`` each draw's state after the same line (None for a
    draw that did not reach it), and ``goal_objects`` the names of the
    objects in the level's goal.
    """
    floor = float(CFG.continual_watched_floor)
    checks = []
    for name, obj, feature in resolve(names, before):
        start = float(before.get(obj, feature))
        real = _read(after, obj, feature)
        if real is None:
            continue
        motion = abs(real - start)
        values = [
            v for v in (_read(s, obj, feature) for s in draw_states)
            if v is not None
        ]
        counts = (obj.name in goal_objects
                  and feature in CFG.continual_watched_position_features
                  and motion >= float(CFG.continual_watched_min_motion))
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
                float(CFG.continual_watched_wide_share) * motion, 2 * floor):
            verdict = WIDE
        else:
            verdict = INSIDE
        checks.append(
            Check(label, name, start, real, low, high, len(values), verdict,
                  counts))
    return checks


def moved_positions(before: State, after: State, goal_objects: Set[str],
                    named: Sequence[str]) -> List[str]:
    """The positions of the goal's objects that moved at least
    ``continual_watched_min_motion`` between two real observations and that
    ``named`` leaves out: what the training bar reads on every line."""
    have = {name for name, _, _ in resolve(named, before)}
    found = []
    for obj in before:
        if obj.name not in goal_objects:
            continue
        for feature in obj.type.feature_names:
            name = f"{obj.name}.{feature}"
            if feature not in CFG.continual_watched_position_features or \
                    name in have:
                continue
            end = _read(after, obj, feature)
            if end is not None and abs(end - float(before.get(
                    obj, feature))) >= float(CFG.continual_watched_min_motion):
                found.append(name)
    return found


_LOG_NAME = "watched.jsonl"


def log(log_dir: Optional[str], checks: Sequence[Check], train: bool,
        level: int) -> None:
    """Append ``checks`` to ``<log_dir>/watched.jsonl``."""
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
        logging.warning("Could not log the watched quantities: %s", e)


def load(log_dir: Optional[str]) -> List[Check]:
    """The training checks ``<log_dir>/watched.jsonl`` holds, oldest first: a
    resumed run reads its bar from them."""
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
        logging.warning("Could not read the watched quantities: %s", e)
        return []
    return checks


def note(checks: Sequence[Check]) -> str:
    """What the checks of a request say, for the agent; "" for none."""
    if not checks:
        return ""
    lines = ["Watched quantities (range from the rehearsal's draws):"]
    lines.extend(f"  {c.line}: {c.describe()}" for c in checks)
    if any(c.missed for c in checks):
        lines.append(
            "  A reading that is OUTSIDE, or a range that is WIDE, means "
            "your model does not predict this motion. Find what the draws "
            "share that the level does not, change the model's form or "
            "measure what is wide, and fit again. Do not widen a range to "
            "pass: a wide range fails too.")
    return "\n".join(lines)


def _same_motion(a: Check, b: Check) -> bool:
    if a.name != b.name:
        return False
    tol = _SAME_MOTION_SHARE * max(a.motion, b.motion)
    return abs(a.start - b.start) <= tol and abs(a.real - b.real) <= tol


def recent(checks: Sequence[Check]) -> List[Check]:
    """The checks the training bar reads: the newest
    ``continual_watched_bar_motions`` that count, each a different motion,
    newest first."""
    kept: List[Check] = []
    for check in reversed(list(checks)):
        if not check.counts or any(_same_motion(check, k) for k in kept):
            continue
        kept.append(check)
        if len(kept) >= int(CFG.continual_watched_bar_motions):
            break
    return kept


def shortfall(checks: Sequence[Check]) -> str:
    """What the training bar still asks for
    (``continual_watched_training_bar``); "" once it is met."""
    need = int(CFG.continual_watched_bar_motions)
    allowed = int(CFG.continual_watched_bar_misses)
    kept = recent(checks)
    missed = [c for c in kept if c.missed]
    if len(kept) >= need and len(missed) <= allowed:
        return ""
    floor = float(CFG.continual_watched_min_motion)
    if len(kept) < need:
        text = (f"{len(kept)} of the {need} needed checks of a watched "
                "quantity exist")
    else:
        text = (f"{len(missed)} of your last {need} watched motions were "
                f"not predicted (at most {allowed} may be): " +
                "; ".join(f"{c.name} after {c.line} {c.verdict.upper()}"
                          for c in missed))
    return (text + ". A check counts for a position of an object in the "
            f"goal that moves at least {floor:g} in a real line you "
            "rehearsed, and repeats of one motion count once")
