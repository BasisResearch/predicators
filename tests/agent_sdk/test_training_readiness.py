"""Tests for the checks of a training win (``training_readiness``)."""
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe
from predicators.agent_sdk.tools.context import LiveRehearsal
from predicators.agent_sdk.training_readiness import ParamRange, \
    TrainingReadiness, WideParam, effects, wide_params
from tests.agent_sdk.test_belief_probe_joint import _joint_ctx

# pylint: disable=protected-access


def test_wide_params_compares_draws_with_their_declared_range() -> None:
    """A parameter is wide while its draws cover at least half of what a
    uniform draw over its range would, on the scale it is fitted on."""
    share = (np.arange(16) + 0.5) / 16
    draws: List[Any] = [{
        "prior": 2.0 * u,
        "half": 0.5 + 0.3 * u,
        "log": 0.01 * 100.0**u,
        "log_narrow": 0.1 + 0.9 * u,
        "fixed": 1.0,
        "undeclared": u,
    } for u in share]
    ranges = {
        "prior": ParamRange(0.0, 2.0),
        "half": ParamRange(0.0, 1.0),
        "log": ParamRange(0.01, 1.0, True),
        # Almost its whole range in the value, half of it in the log.
        "log_narrow": ParamRange(0.001, 1.0, True),
        "fixed": ParamRange(1.0, 1.0),
        "absent": ParamRange(0.0, 1.0),
        "no_log": ParamRange(0.0, 1.0, True),
    }
    found = wide_params(draws, ranges)
    by_name = {p.name: p for p in found}
    assert set(by_name) == {"log", "prior"}
    assert by_name["prior"].low == pytest.approx(0.2, abs=0.05)
    assert by_name["prior"].high == pytest.approx(1.8, abs=0.05)
    assert by_name["log"].share == pytest.approx(1.0, abs=0.1)
    assert not wide_params([None, None], ranges)


def test_effects_need_a_change_the_fit_could_see() -> None:
    """A parameter matters when moving it changes who wins, or a scored
    feature by several error widths."""
    params = [
        WideParam(name, 0.0, 1.0, 1.0)
        for name in ("small", "moves", "wins", "unscored")
    ]
    asked: List[Dict[str, float]] = []
    ctx, *_ = _joint_ctx()
    start = BeliefProbe(ctx).reset()._require_state().copy()
    block = next(iter(start))
    name = block.type.name

    def run(points: List[Dict[str, float]]) -> List[Dict[str, Any]]:
        asked.extend(points)
        out = []
        for point in points:
            state = start.copy()
            state.set(block, "x",
                      0.02 * point.get("small", 0) + point.get("moves", 0))
            out.append({"success": point.get("wins", 0) < 1, "final": state})
        return out

    found = effects(params, run, {(name, "x"): 0.01})
    assert [e.param.name for e in found] == ["wins", "moves"]
    assert found[0].what == "whether it wins"
    assert found[1].what == f"{block.name}.x by 1"
    assert asked[:2] == [{"small": 0.0}, {"small": 1.0}]
    assert not effects([], run, {})
    utils.reset_config({})


def test_untested_runs_the_plan_at_a_wide_parameters_ends() -> None:
    """On the real probe: the model's friction hole flips the outcome between
    the ends of a wide range, and a narrow range asks for nothing."""
    ctx, *_ = _joint_ctx()
    start = BeliefProbe(ctx).reset()._require_state().copy()
    ctx.current_observation = start
    checks = TrainingReadiness(ctx)
    draws = [{"friction": 0.5 + 0.02 * k} for k in range(16)]

    def plan(params: Any) -> LiveRehearsal:
        return LiveRehearsal(start,
                             "Move(block0:block)[0.95]",
                             1.0,
                             wins=[True] * 16,
                             draw_params=params)

    # Without the ranges the check stays silent.
    assert not checks.untested(plan(draws))
    ctx.param_ranges_provider = lambda: {"friction": ParamRange(0.45, 0.85)}
    # 0.53 lies outside the hole and so does 0.77: nothing changes.
    assert not checks.untested(plan(draws))
    hole = [{"friction": 0.465 + 0.02 * k} for k in range(16)]
    [found] = checks.untested(plan(hole))
    assert found.param.name == "friction"
    assert found.what == "whether it wins"
    assert not checks.untested(plan([{"friction": 0.6}] * 16))
    # A plan the model cannot run says nothing, and blocks nothing.
    bad = plan(hole)
    bad.plan_text = "Nonsense()[1]"
    assert not checks.untested(bad)
    utils.reset_config({})


def test_checks_end_after_enough_rounds_of_learning() -> None:
    """A round counts when steps were recorded and the model changed since the
    last one, and only after a first refusal; a new level starts over."""
    utils.reset_config({"continual_training_ready_rounds": 2})
    knowledge = [0]
    ctx: Any = SimpleNamespace(knowledge_provider=lambda: knowledge[0])
    checks = TrainingReadiness(ctx)
    assert not checks.released(0, 10)
    knowledge[0] = 1
    assert not checks.released(0, 20) and checks.rounds == 0
    checks.refuse(20)
    knowledge[0] = 2
    assert not checks.released(0, 20)  # no new step
    assert not checks.released(0, 30) and checks.rounds == 1
    assert not checks.released(0, 40) and checks.rounds == 1  # no new model
    knowledge[0] = 3
    assert checks.released(0, 40)
    assert not checks.released(1, 40)
    utils.reset_config({})
