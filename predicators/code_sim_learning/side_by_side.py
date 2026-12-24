"""Local searches of one fit run side by side
(``code_sim_learning_side_by_side_starts``).

A local search asks for few replays at a time and waits for the slowest of
them, so with many workers most of them stand idle. The searches of one fit do
not depend on each other. Here each runs in a thread of its own up to its next
request for replays; once all of them wait for one, their requests run as one
batch. Replays are deterministic, so each search sees the terms it would see
alone and takes the same path to the same result.

Only the calling thread runs replays, while every search waits: a forked
worker never copies a process whose other threads are at work.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, List, Optional, Sequence, TypeVar

T = TypeVar("T")


class _Stopped(BaseException):
    """Ends a search whose batch will not come."""


class _Search:
    """One search in its thread: its request while it waits, its result."""

    def __init__(self, run: Callable[[], Any], group: "_Group") -> None:
        self.request: Optional[Any] = None
        self.reply: Any = None
        self.result: Any = None
        self.error: Optional[BaseException] = None
        self.done = False
        self.go = threading.Event()
        self.thread = threading.Thread(target=self._main,
                                       args=(run, group),
                                       daemon=True)

    def _main(self, run: Callable[[], Any], group: "_Group") -> None:
        _LOCAL.search, _LOCAL.group = self, group
        try:
            self.result = run()
        except _Stopped:
            pass
        except BaseException as e:  # pylint: disable=broad-except
            self.error = e
        finally:
            with group.changed:
                self.done = True
                group.changed.notify_all()


class _Group:
    """The searches that run together."""

    def __init__(self) -> None:
        self.changed = threading.Condition()
        self.stopped = False


_LOCAL = threading.local()


def ask(request: Any) -> Any:
    """From inside a search: hand ``request`` to the calling thread and wait
    for the reply."""
    search, group = _LOCAL.search, _LOCAL.group
    with group.changed:
        search.request = request
        group.changed.notify_all()
    search.go.wait()
    search.go.clear()
    if group.stopped:
        raise _Stopped
    return search.reply


def in_search() -> bool:
    """Whether the calling code runs inside a search of a group."""
    return getattr(_LOCAL, "search", None) is not None


def run_side_by_side(runs: Sequence[Callable[[], T]],
                     serve: Callable[[List[Any]], List[Any]]) -> List[T]:
    """The results of ``runs``, each run in a thread of its own.

    Whenever every unfinished run waits in :func:`ask`, ``serve`` gets
    the waiting requests, in the runs' order, and returns a reply for
    each. The first run's error, if any, is raised here.
    """
    group = _Group()
    searches = [_Search(run, group) for run in runs]
    try:
        for search in searches:
            search.thread.start()
        while True:
            with group.changed:
                group.changed.wait_for(lambda: all(
                    s.done or s.request is not None for s in searches))
            for search in searches:
                if search.error is not None:
                    raise search.error
            waiting = [s for s in searches if not s.done]
            if not waiting:
                return [s.result for s in searches]
            replies = serve([s.request for s in waiting])
            for search, reply in zip(waiting, replies):
                search.request, search.reply = None, reply
                search.go.set()
    finally:
        group.stopped = True
        for search in searches:
            search.go.set()
        for search in searches:
            if search.thread.ident is not None:
                search.thread.join(timeout=10)
