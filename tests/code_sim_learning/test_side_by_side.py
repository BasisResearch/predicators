"""Local searches run side by side give what they give one after another."""
from typing import Any, List

import pytest

from predicators import utils
from predicators.code_sim_learning import side_by_side
from predicators.code_sim_learning.orchestrator import run_rollout_sysid
from tests.code_sim_learning.test_replay_reuse import _FEATURES, _SPECS, _world


def test_requests_run_as_one_batch() -> None:
    """Every waiting search's request is served together, in order, and a
    search that ends leaves the others going."""
    batches: List[List[int]] = []

    def search(start: int, steps: int) -> int:
        value = start
        for _ in range(steps):
            value = side_by_side.ask(value)
        return value

    def serve(requests: List[int]) -> List[int]:
        batches.append(list(requests))
        return [r + 1 for r in requests]

    out = side_by_side.run_side_by_side(
        [lambda: search(0, 3), lambda: search(10, 1), lambda: search(20, 0)],
        serve)
    assert out == [3, 11, 20]
    assert batches == [[0, 10], [1], [2]]
    assert not side_by_side.in_search()


def test_an_error_ends_all_searches() -> None:
    """A search's error, or one raised while a batch runs, reaches the caller,
    and no thread stays behind."""

    def fails() -> None:
        side_by_side.ask(0)
        raise ValueError("search")

    def waits() -> None:
        while True:
            side_by_side.ask(1)

    with pytest.raises(ValueError, match="search"):
        side_by_side.run_side_by_side([fails, waits], lambda r: r)

    def broken(_requests: List[Any]) -> List[Any]:
        raise RuntimeError("batch")

    with pytest.raises(RuntimeError, match="batch"):
        side_by_side.run_side_by_side([waits, waits], broken)


def test_a_fit_is_the_same_side_by_side(tmp_path: Any) -> None:
    """The whole fit, its basins and belief included, gives the same values."""
    factory, trajectories = _world(tmp_path)
    out = []
    for together in (False, True):
        utils.update_config({
            "belief_joint_draws": 8,
            "belief_line_max_evals": 6,
            "code_sim_learning_rollout_grid_seed_points": 3,
            "code_sim_learning_rollout_grid_sweep_passes": 1,
            "code_sim_learning_rollout_grid_refine_evals": 1,
            "code_sim_learning_rollout_global_design_points": 6,
            "code_sim_learning_rollout_global_starts": 3,
            "code_sim_learning_prior_spans_bounds": True,
            "code_sim_learning_reuse_replays": True,
            "code_sim_learning_side_by_side_starts": together,
        })
        out.append(run_rollout_sysid(factory, trajectories, _SPECS, _FEATURES))
    alone, joined = out[0], out[1]
    assert alone.fitted == joined.fitted and alone.applied == joined.applied
    assert alone.post_sse == joined.post_sse
    assert repr(alone.fit_result.basins) == repr(joined.fit_result.basins)
    assert repr(alone.report) == repr(joined.report)
    assert repr(alone.belief) == repr(joined.belief)
    utils.reset_config({})
