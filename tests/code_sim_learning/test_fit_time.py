"""A fit whose time runs out in its search returns the best point it scored
(``code_sim_learning_fit_best_at_limit``)."""
# pylint: disable=protected-access
import dataclasses
import threading
import time
from typing import Any, Dict, List

import numpy as np
import pytest

from predicators import utils
from predicators.code_sim_learning import fit_time, side_by_side
from predicators.code_sim_learning.config import SysIdConfig
from predicators.code_sim_learning.fit_space import ParamSpec
from predicators.code_sim_learning.grid_seed import _score_until
from predicators.code_sim_learning.orchestrator import run_rollout_sysid
from predicators.code_sim_learning.parameter_belief import BeliefConfig
from tests.code_sim_learning.test_orchestrator import _RESIDUAL_FEATURES, \
    _GainEnv, _trajectory
from tests.code_sim_learning.test_replay_reuse import _FEATURES, _SPECS, _world

_SEARCH = {
    "belief_joint_draws": 8,
    "belief_line_max_evals": 6,
    "code_sim_learning_rollout_grid_seed_points": 3,
    "code_sim_learning_rollout_grid_sweep_passes": 1,
    "code_sim_learning_rollout_grid_refine_evals": 1,
    "code_sim_learning_rollout_global_design_points": 6,
    "code_sim_learning_rollout_global_starts": 3,
    "code_sim_learning_prior_spans_bounds": True,
    "code_sim_learning_reuse_replays": True,
    "code_sim_learning_side_by_side_starts": True,
}

# On the one-parameter environment, enough points to explain its data.
_DENSE = {
    **_SEARCH,
    "code_sim_learning_rollout_grid_seed_points": 15,
    "code_sim_learning_rollout_global_design_points": 16,
}


def _gain_world() -> Any:
    """An environment, and one recording of it with a gain of 2."""
    return (
        _GainEnv(),  # type: ignore[no-untyped-call]
        [_trajectory(gain=2.0)])  # type: ignore[no-untyped-call]


def _limited(seconds: float) -> SysIdConfig:
    return dataclasses.replace(SysIdConfig.from_cfg(),
                               deadline=time.monotonic() + seconds,
                               best_at_limit=True)


class _CountedChecks:
    """Ends the search at its ``count``-th look at the clock."""

    def __init__(self, count: int) -> None:
        self.left = count

    def __call__(self) -> None:
        if fit_time._WATCHED is None:
            return
        self.left -= 1
        if self.left < 0:
            raise fit_time.FitTimeUp


def _fit_gain(config: SysIdConfig, **kwargs: Any) -> Any:
    env, trajectories = _gain_world()
    return run_rollout_sysid(
        env,
        trajectories, [ParamSpec("gain", 1.0, lo=0.1, hi=10.0, scale="log")],
        _RESIDUAL_FEATURES,
        anchors={"gain": 1.0},
        rms_cache={},
        config=config,
        belief_config=BeliefConfig(num_draws=8),
        **kwargs)


def test_a_search_that_ends_in_time_gives_the_same_fit() -> None:
    """With time to spare the limit changes nothing, belief included."""
    utils.reset_config({})
    utils.update_config(_DENSE)
    plain = _fit_gain(SysIdConfig.from_cfg())
    limited = _fit_gain(_limited(1e5))
    assert not limited.fit_result.unsettled
    assert limited.fitted == plain.fitted
    assert limited.post_sse == plain.post_sse
    assert repr(limited.fit_result.basins) == repr(plain.fit_result.basins)
    assert repr(limited.belief) == repr(plain.belief)


@pytest.mark.parametrize("checks", [0, 1, 3, 6, 10, 15, 25])
def test_a_fit_cut_anywhere_returns_its_best_point(monkeypatch: Any,
                                                   checks: int) -> None:
    """Wherever the search ends, the fit returns a point no worse than its
    start, says that it is not settled, and still builds its belief."""
    utils.reset_config({})
    utils.update_config(_DENSE)
    monkeypatch.setattr(
        "predicators.code_sim_learning.rollout_objective.check_time",
        _CountedChecks(checks))
    out = _fit_gain(_limited(1e5))
    assert out.fit_result.unsettled
    assert "NOT SETTLED" in out.fit_result.search_note
    assert out.post_sse <= out.pre_sse + 1e-9
    assert out.belief is not None
    assert 0.1 <= out.fitted["gain"] <= 10.0


def test_a_fit_cut_in_its_side_by_side_searches(tmp_path: Any,
                                                monkeypatch: Any) -> None:
    """The time can run out inside one of the searches that run in threads of
    their own; no thread stays behind."""
    factory, trajectories = _world(tmp_path)
    utils.update_config({**_SEARCH, "belief_joint_draws": 0})
    ended_in_search: List[bool] = []

    def check() -> None:
        if fit_time._WATCHED is not None and side_by_side.in_search():
            ended_in_search.append(True)
            raise fit_time.FitTimeUp

    monkeypatch.setattr(
        "predicators.code_sim_learning.rollout_objective.check_time", check)
    before = threading.active_count()
    out = run_rollout_sysid(factory,
                            trajectories,
                            _SPECS,
                            _FEATURES,
                            config=_limited(1e5))
    assert ended_in_search and out.fit_result.unsettled
    assert out.post_sse <= out.pre_sse + 1e-9
    assert threading.active_count() == before


def test_an_unsettled_fit_is_searched_again(monkeypatch: Any) -> None:
    """The next call on the same program does not get the cut-short fit from
    the cache, and a whole number stays whole."""
    utils.reset_config({})
    env, trajectories = _gain_world()
    spec = ParamSpec("gain", 3, lo=1, hi=10, scale="log", discrete=True)
    cache: Dict[Any, Any] = {}

    def fit() -> Any:
        return run_rollout_sysid(env,
                                 trajectories, [spec],
                                 _RESIDUAL_FEATURES,
                                 anchors={"gain": 3.0},
                                 rms_cache={},
                                 fit_cache=cache,
                                 fit_cache_key="vers_001",
                                 config=_limited(1e5),
                                 belief_config=BeliefConfig(num_draws=8))

    with monkeypatch.context() as patch:
        patch.setattr(
            "predicators.code_sim_learning.rollout_objective.check_time",
            _CountedChecks(4))
        cut = fit()
    assert cut.fit_result.unsettled and not cache
    assert float(cut.fitted["gain"]).is_integer()
    full = fit()
    assert not full.from_cache and not full.fit_result.unsettled
    assert full.fitted["gain"] == 2.0 and len(cache) == 1


def test_a_sweep_stops_before_its_limit() -> None:
    """The sweep scores as many candidates as fit before the limit, in order,
    and all of them when there is time."""
    seen: List[Dict[str, float]] = []

    def score(points: List[Dict[str, float]]) -> List[List[np.ndarray]]:
        seen.extend(points)
        time.sleep(0.002 * len(points))
        return [[np.zeros(1)] for _ in points]

    candidates = [{"a": float(i)} for i in range(400)]
    done = _score_until(time.monotonic() + 0.2, candidates, score)
    assert 8 <= len(done) < 400
    assert seen == candidates[:len(done)]
    assert len(_score_until(time.monotonic() + 1e5, candidates, score)) == 400
