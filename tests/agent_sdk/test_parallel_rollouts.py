"""Tests for the fork-based parallel rollout helper."""

import functools
import multiprocessing as mp
import time
from typing import Dict, Tuple

import pytest

from predicators.agent_sdk import parallel_rollouts
from predicators.agent_sdk.parallel_rollouts import \
    parallel_rollouts_available, register_child_record, run_forked_rollouts


def test_results_are_index_aligned() -> None:
    """Results land at their job's index regardless of finish order."""
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")

    def make_job(i: int):

        def job() -> int:
            # Later jobs finish first, so delivery order is reversed.
            time.sleep(0.2 * (3 - i))
            return i * 10

        return job

    out = run_forked_rollouts([make_job(i) for i in range(4)],
                              max_workers=4,
                              label="test")
    assert out == [0, 10, 20, 30]


def test_costliest_jobs_start_first() -> None:
    """With costs, the costliest jobs start first (ties in job order), and
    results stay at their job's index."""
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")

    def make_job(i: int):

        def job() -> Tuple[int, float]:
            return i, time.monotonic()

        return job

    out = run_forked_rollouts([make_job(i) for i in range(4)],
                              max_workers=1,
                              label="test",
                              costs=[1.0, 3.0, 2.0, 3.0])
    assert [result[0] for result in out if result is not None] == [0, 1, 2, 3]
    starts = [result[1] for result in out if result is not None]
    # One worker runs the jobs one after another, in start order.
    assert sorted(range(4), key=lambda k: starts[k]) == [1, 3, 2, 0]


def test_child_exception_yields_none_slot() -> None:
    """A raising job costs only its own slot."""
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")

    def ok_job() -> str:
        return "fine"

    def bad_job() -> str:
        raise ValueError("boom")

    out = run_forked_rollouts([ok_job, bad_job, ok_job],
                              max_workers=2,
                              label="test")
    assert out == ["fine", None, "fine"]


def test_deadline_abandons_hung_child() -> None:
    """A hung child is abandoned at the deadline; fast peers survive.

    The deadline runs from before the forks, and forking a test process
    of 20 GB takes about 0.3 s per child (more on a loaded node), so the
    fast child gets seconds; the hung one would take minutes.
    """
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")

    def fast_job() -> str:
        return "done"

    def hung_job() -> str:
        time.sleep(300)
        return "never"

    start = time.monotonic()
    out = run_forked_rollouts([fast_job, hung_job],
                              max_workers=2,
                              label="test",
                              per_job_timeout=5.0)
    elapsed = time.monotonic() - start
    assert out == ["done", None], f"after {elapsed:.2f}s"
    assert elapsed < 60, f"after {elapsed:.2f}s"


def test_child_mutations_stay_in_child() -> None:
    """Fork isolation: a child's writes never reach the parent."""
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")

    shared = {"value": 1}

    def job() -> int:
        shared["value"] = 99
        return shared["value"]

    out = run_forked_rollouts([job], max_workers=1, label="test")
    assert out == [99]
    assert shared["value"] == 1


def test_child_records_reach_the_parent() -> None:
    """A record each child adds to comes back merged into the parent's, and a
    record that fails to read costs no child its result."""
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")
    seen: Dict[str, int] = {}
    register_child_record("test_seen", lambda: dict(seen), seen.update)
    register_child_record("test_broken", lambda: 1 // 0, seen.update)
    try:

        def make_job(i: int):

            def job() -> int:
                seen[f"job{i}"] = i
                return i

            return job

        out = run_forked_rollouts([make_job(i) for i in range(3)],
                                  max_workers=3,
                                  label="test")
        assert out == [0, 1, 2]
        assert seen == {"job0": 0, "job1": 1, "job2": 2}
    finally:
        # pylint: disable-next=protected-access
        records = parallel_rollouts._CHILD_RECORDS
        records.pop("test_seen", None)
        records.pop("test_broken", None)


def test_a_wait_may_be_longer_than_one_poll_can() -> None:
    """Past 2^31 - 1 milliseconds one poll of the pipe raises "timeout is too
    large"; a wait takes several."""
    # pylint: disable=protected-access
    channel = parallel_rollouts._ResultChannel(mp.get_context("fork"))
    try:
        with pytest.raises(OverflowError):
            channel._reader.poll(1e7)
        channel.put("result")
        assert channel.wait(1e7)
        assert channel.get() == "result"
    finally:
        channel.close()


def test_a_long_wait_still_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Split into several polls, a wait ends at its timeout and not before."""
    # pylint: disable=protected-access
    monkeypatch.setattr(parallel_rollouts, "_LONGEST_POLL", 0.05)
    channel = parallel_rollouts._ResultChannel(mp.get_context("fork"))
    try:
        t0 = time.monotonic()
        assert not channel.wait(0.3)
        assert 0.29 <= time.monotonic() - t0 < 5.0
    finally:
        channel.close()


def test_a_wave_with_a_very_long_deadline_runs() -> None:
    """A wave's deadline grows with its jobs, and a long recording's segments
    at many points make tens of thousands of them."""
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")
    out = run_forked_rollouts([functools.partial(int, k) for k in range(5)],
                              max_workers=2,
                              label="test",
                              per_job_timeout=1e7)
    assert out == list(range(5))
