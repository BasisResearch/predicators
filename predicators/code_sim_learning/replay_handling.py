"""How a fit's replays start and what they take from the recording
(``code_sim_learning_corrected_fit``).

A fit replays each recorded stretch from its first observation and scores the
replay against the rest. Two parts of that comparison say nothing about the
parameters:

* The start. Observation noise can leave a resting body inside its support or
  above it, and the first engine step then pushes it.
  :mod:`~predicators.code_sim_learning.settled_starts` lets such bodies settle
  first, within what the noise explains.
* A two-valued reading (a switch that is on or off). A replay that throws the
  switch one step early runs a different motion from there on, so the motion's
  error then measures the switch. While the motion is scored, the replay
  follows the recorded readings instead (:class:`ReplayHandling`).

The handling is ambient, like the replay store: a fit sets it with
:func:`handled_replays`, and it is part of the key of every stored replay.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, FrozenSet, Iterator, Sequence, Tuple

import numpy as np

from predicators.structs import State


@dataclass(frozen=True)
class ReplayHandling:
    """What the replays of a fit take from elsewhere than the model."""
    # Whether the recordings' starts were settled (``settled_starts``).
    settled: bool = False
    # The objects whose features the engine does not integrate (a switch's
    # state) are written from the recording at every step.
    follow: Tuple[str, ...] = ()
    # Parameters kept at a value, whatever point is scored.
    held: Tuple[Tuple[str, float], ...] = ()


_HANDLING = ReplayHandling()


def active_handling() -> ReplayHandling:
    """The handling of the replays in progress."""
    return _HANDLING


@contextlib.contextmanager
def handled_replays(handling: ReplayHandling) -> Iterator[None]:
    """Run the replays inside under ``handling``."""
    global _HANDLING  # pylint: disable=global-statement
    before, _HANDLING = _HANDLING, handling
    try:
        yield
    finally:
        _HANDLING = before


def write_recorded(env: Any, recorded: State, names: FrozenSet[str]) -> None:
    """Write what ``recorded`` says of the objects ``names`` through the
    model's own ``_set_domain_specific_state``."""
    # pylint: disable=protected-access
    bind = getattr(env, "_bind", lambda obj: obj)
    env._set_domain_specific_state(
        State({
            bind(obj): np.asarray(recorded[obj], dtype=float).copy()
            for obj in recorded if obj.name in names
        }))


def follow_step(states: Sequence[State], names: FrozenSet[str], env: Any,
                step: int) -> None:
    """Before action ``step`` of a replay: what ``names`` read after it."""
    write_recorded(env, states[min(step + 1, len(states) - 1)], names)
