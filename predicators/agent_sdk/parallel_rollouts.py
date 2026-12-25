"""Fork-based parallel execution of independent validation rollouts.

The belief probe's ``trials=N`` and ``physics_sweep`` modes run the same
shape of work: N independent rollouts, each on a freshly constructed env under
its own seed / override scope, in one CPU-bound process. This module
fans them out as forked children.

Fork (never spawn) is load-bearing: each job is a CLOSURE over live
session state - the approach object, the dynamically loaded
``simulator.py`` module, the option model - none of which can be
pickled to a worker pool. A forked child inherits it all copy-on-write,
applies its own scope in its private copy, and ships only the (small,
picklable) result back through a queue.

Two rules learned from benchmark run 21335464 (see
``scripts/parallel_rollout_bench.py``), both load-bearing:

* Children exit with ``os._exit`` right after a SYNCHRONOUS
  ``SimpleQueue.put`` (or :class:`_ResultChannel`'s, the same locked
  pipe). Normal interpreter teardown runs PyBullet's atexit handler
  against the forked copy of the parent's live client and lags exit by
  seconds; ``mp.Queue`` would instead hand the result to a feeder
  thread that ``os._exit`` could kill mid-write.
* The parent's window is bookkept by OUTSTANDING RESULTS, never by
  process liveness: a child that delivered its result frees its slot
  even while its exit lags, and a liveness-based window deadlocks.

The parallel path is strictly an optimization: any child that fails or
times out yields ``None`` at its index, and callers re-run those jobs
sequentially, so a broken parallel path can cost time but never
correctness.
"""

import logging
import multiprocessing as mp
import os
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from predicators.agent_sdk import held_appends

logger = logging.getLogger(__name__)

# The longest single wait for a result, in seconds. The operating system's
# poll takes at most 2^31 - 1 milliseconds (about 24.8 days) and raises
# "timeout is too large" above that, and a wave's deadline grows with its
# jobs: a recording of many segments, scored at many points, passes it.
_LONGEST_POLL = 86400.0

# Records that a forked child carries back beside its result, by name:
# (read, merge). The parent passes each child's read() to its own merge. A
# child's record starts as a copy of the parent's, so merge must give the
# same result when it sees an entry twice (a union, never a count).
_CHILD_RECORDS: Dict[str, Tuple[Callable[[], Any], Callable[[Any], None]]] = {}


def register_child_record(name: str, read: Callable[[], Any],
                          merge: Callable[[Any], None]) -> None:
    """Carry ``read()`` back from every forked child into ``merge``."""
    _CHILD_RECORDS[name] = (read, merge)


def _merge_child_records(records: Dict[str, Any]) -> None:
    """Fold a child's records (its ``_child_records()``) into this process's,
    through each record's registered merge."""
    for name, record in records.items():
        entry = _CHILD_RECORDS.get(name)
        if entry is not None:
            entry[1](record)


def _child_records() -> Dict[str, Any]:
    """This child's registered records; one that fails to read is left out, so
    a record never costs the child its result."""
    records = {}
    for name, (read, _merge) in _CHILD_RECORDS.items():
        try:
            records[name] = read()
        except Exception:  # pylint: disable=broad-except
            logger.debug("child record %s failed to read", name)
    return records


def parallel_rollouts_available() -> bool:
    """Fork-based parallelism needs a real fork (Linux/macOS)."""
    return sys.platform.startswith("linux") and hasattr(os, "fork")


def parallel_workers() -> int:
    """How many forked children a wave may run at once.

    One or fewer means waves run nothing in parallel: the setting
    ``CFG.agent_validation_parallel_workers`` is at most 1, or this
    platform cannot fork.
    """
    # Deferred: settings must stay import-cycle-free from tool modules.
    # pylint: disable-next=import-outside-toplevel
    from predicators.settings import CFG
    if not parallel_rollouts_available():
        return 0
    return int(CFG.agent_validation_parallel_workers)


def prefetch_parallel(
        jobs: Sequence[Callable[[], Any]],
        label: str,
        quiet: bool = False,
        costs: Optional[Sequence[float]] = None) -> List[Optional[Any]]:
    """Pre-run independent rollout jobs as forked children when enabled.

    Returns an index-aligned result list, or all-``None`` when parallel
    execution is disabled (``CFG.agent_validation_parallel_workers`` <=
    1), unavailable, or pointless (one job). Callers consume results
    positionally and re-run any ``None`` entry through their sequential
    path, so verdict semantics (seeds, scopes, bookkeeping, early
    breaks) are identical with the flag on or off - the parallel pass
    only prepays the rollouts.

    ``quiet`` demotes the per-call INFO line to DEBUG: the sysID
    objective calls this once per candidate theta, hundreds of times
    per fit, and one log line each would drown the run's info.log.
    ``costs`` orders the children's starts (see
    :func:`run_forked_rollouts`).
    """
    workers = min(parallel_workers(), len(jobs))
    if workers <= 1:
        return [None] * len(jobs)
    logger.log(logging.DEBUG if quiet else logging.INFO,
               "[%s] prefetching %d rollouts across %d forked children.",
               label, len(jobs), workers)
    return run_forked_rollouts(jobs, workers, label, costs=costs)


class _ResultChannel:
    """The locked pipe of ``SimpleQueue``, which the parent can also wait on
    with a timeout."""

    def __init__(self, ctx: Any) -> None:
        self._reader, self._writer = ctx.Pipe(duplex=False)
        self._lock = ctx.Lock()

    def put(self, obj: Any) -> None:
        """Send ``obj`` whole (a child's only write)."""
        with self._lock:
            self._writer.send(obj)

    def wait(self, timeout: float) -> bool:
        """Whether a result arrived within ``timeout`` seconds, however many
        (:data:`_LONGEST_POLL` at a time)."""
        end = time.monotonic() + timeout
        while timeout > _LONGEST_POLL:
            if self._reader.poll(_LONGEST_POLL):
                return True
            timeout = end - time.monotonic()
        return bool(self._reader.poll(max(0.0, timeout)))

    def get(self) -> Any:
        """The next result (call after :meth:`wait` said one arrived)."""
        return self._reader.recv()

    def close(self) -> None:
        """Close both ends in this process."""
        self._reader.close()
        self._writer.close()


def _child_main(idx: int, job: Callable[[], Any], q: Any,
                quiet_child_logging: bool) -> None:
    """Run one job in the forked child and exit without teardown."""
    exit_code = 0
    try:
        if quiet_child_logging:
            # The child inherits the parent's log handlers (the run's
            # info.log); N interleaved copies of per-option INFO lines
            # would make it unreadable. Failures still come through as
            # part of the returned result.
            logging.disable(logging.WARNING)
        held_appends.hold()
        result = job()
        held_appends.save()
        q.put((idx, True, result, _child_records()))
    except BaseException as e:  # pylint: disable=broad-except
        exit_code = 1
        try:
            held_appends.save()
            q.put((idx, False,
                   f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
                   _child_records()))
        except BaseException:  # pylint: disable=broad-except
            exit_code = 2
    finally:
        os._exit(exit_code)  # pylint: disable=protected-access


def run_forked_rollouts(
    jobs: Sequence[Callable[[], Any]],
    max_workers: int,
    label: str,
    per_job_timeout: float = 900.0,
    quiet_child_logging: bool = True,
    costs: Optional[Sequence[float]] = None,
) -> List[Optional[Any]]:
    """Run ``jobs`` in forked children, at most ``max_workers`` at once.

    Returns an index-aligned list: each entry is the job's return value,
    or ``None`` when that child failed or the deadline passed (the
    caller decides whether to re-run those sequentially). Results must
    be picklable; jobs must not depend on each other or on shared
    mutable state surviving into the parent (child-side mutations stay
    in the child).

    ``costs`` (an estimate per job, such as its rollout's length) starts
    the costliest jobs first, so a wave's longest job never waits for a
    worker behind short ones; ties keep the job order. The parent takes
    each result the moment it arrives and starts the next job before
    the finished child has exited.
    """
    n = len(jobs)
    if n == 0:
        return []
    assert max_workers >= 1
    order = list(range(n))
    if costs is not None:
        assert len(costs) == n
        order.sort(key=lambda k: -float(costs[k]))
    ctx = mp.get_context("fork")
    q = _ResultChannel(ctx)
    procs: dict = {}
    exiting: list = []
    out: List[Optional[Any]] = [None] * n
    got = 0
    started = 0
    outstanding = 0
    deadline = time.monotonic() + per_job_timeout * max(
        1, (n + max_workers - 1) // max_workers)
    try:
        while got < n:
            while started < n and outstanding < max_workers:
                idx = order[started]
                p = ctx.Process(target=_child_main,
                                args=(idx, jobs[idx], q, quiet_child_logging))
                p.start()
                procs[idx] = p
                outstanding += 1
                started += 1
            if not q.wait(max(0.0, deadline - time.monotonic())):
                logger.warning(
                    "[%s] parallel rollouts deadline exceeded with %d/%d "
                    "results; abandoning %d outstanding children.", label, got,
                    n, outstanding)
                break
            idx, ok, payload, records = q.get()
            got += 1
            _merge_child_records(records)
            outstanding -= 1
            if ok:
                out[idx] = payload
            else:
                logger.warning("[%s] parallel rollout %d failed in child:\n%s",
                               label, idx, payload)
            # The child exits right after its send: reap it once it has
            # (is_alive reaps), never waiting for it here.
            done = procs.pop(idx, None)
            if done is not None:
                exiting.append(done)
            exiting = [p for p in exiting if p.is_alive()]
    finally:
        for p in procs.values():
            if p.is_alive():
                p.terminate()
            p.join(timeout=10)
        for p in exiting:
            p.join(timeout=30)
        q.close()
    return out
