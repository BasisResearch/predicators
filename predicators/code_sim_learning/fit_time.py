"""The time limit of a fit's search, and the best point it has scored so far
(``code_sim_learning_fit_best_at_limit``).

A fit call has a time budget, and a fit that is stopped at its end
returns nothing. Under the flag the search stops earlier, wherever it
is, and the fit goes on from the best point the search has scored: the
rest of the budget is for its report and its parameter belief.

The rollout objective checks the limit before each batch of replays and
reports each point it scored. A search that ends in time takes the same
path to the same result with or without the limit.
"""
from __future__ import annotations

import contextlib
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# The share of the time a fit call has left at the start of its search that
# the explainability sweep may use, and the share the whole search may use.
# In the 839 finished fits of rounds es3 to es5 the search took up to 97% of
# the budget, and the report and the belief then took what was left.
SWEEP_SHARE = 0.6
SEARCH_SHARE = 0.8


class FitTimeUp(BaseException):
    """The search's time is up.

    A BaseException, so that no search step takes it for a failure of
    its own; :func:`watch_search`'s caller catches it.
    """


class ScoredPoints:
    """The points a search scored on ``trajectories``, with the SSE of each."""

    def __init__(self, limit: float, trajectories: Sequence[Any]) -> None:
        self.limit = limit
        self._trajectories = list(trajectories)
        self.points: List[Tuple[Dict[str, float], float]] = []

    def covers(self, trajectories: Sequence[Any]) -> bool:
        """Whether an SSE over ``trajectories`` compares with the others."""
        return len(trajectories) == len(self._trajectories) and all(
            a is b for a, b in zip(trajectories, self._trajectories))


_WATCHED: Optional[ScoredPoints] = None


@contextlib.contextmanager
def watch_search(limit: float,
                 trajectories: Sequence[Any]) -> Iterator[ScoredPoints]:
    """Inside, the rollout objective raises :class:`FitTimeUp` once ``limit``
    (``time.monotonic()``) is past, and the points it scores on
    ``trajectories`` are kept."""
    global _WATCHED  # pylint: disable=global-statement
    outer, _WATCHED = _WATCHED, ScoredPoints(limit, trajectories)
    try:
        yield _WATCHED
    finally:
        _WATCHED = outer


def check_time() -> None:
    """Raise :class:`FitTimeUp` when the watched search's time is up."""
    if _WATCHED is not None and time.monotonic() >= _WATCHED.limit:
        raise FitTimeUp


def note_scored(trajectories: Sequence[Any], params: Dict[str, float],
                sse: float) -> None:
    """Keep a point the objective scored, for the watched search."""
    if _WATCHED is not None and _WATCHED.covers(trajectories):
        _WATCHED.points.append((dict(params), float(sse)))
