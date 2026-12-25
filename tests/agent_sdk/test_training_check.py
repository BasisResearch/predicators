"""Tests for the check of a won training level (``training_check``)."""
from typing import Any, Dict, List

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe
from predicators.agent_sdk.tools.context import StartRehearsal
from predicators.agent_sdk.training_check import ParamRange, WideParam, \
    effects, learn_reminder, passes, wide_params, won_with_lines
from tests.agent_sdk.test_belief_probe_joint import _joint_ctx
from tests.agent_sdk.test_belief_probe_physics_sweep import _block

# pylint: disable=protected-access

_PLAN = "Move(block0:block)[0.95]"


def _held_probe(frictions: Any, starts: List[float]) -> Any:
    """A probe on the start of a won and held training level."""
    ctx, *_ = _joint_ctx(frictions)  # type: ignore[no-untyped-call]
    utils.update_config({"continual_training_whole_plan_check": True})
    probe = BeliefProbe(ctx)
    probe.reset()

    def draws(num: int) -> List[Any]:
        out = []
        for k in range(num):
            state = probe._require_state().copy()
            state.set(_block, "x", starts[k % len(starts)])
            out.append(state)
        return out

    # The episode in progress has moved on from the start.
    ctx.current_observation = probe._require_state().copy()
    ctx.current_observation.set(_block, "x", 0.5)
    ctx.start_draws_provider = draws
    ctx.knowledge_provider = lambda: "model 1"
    ctx.level_held = lambda: True
    return ctx, probe


def test_passing_needs_all_draws_nine_in_ten_and_no_loss() -> None:
    """The bar is the training win share over a full set of draws, and no draw
    may end the episode."""
    utils.reset_config({"belief_joint_draws": 16})

    def of(wins: int, lost: int = 0, num: int = 16) -> bool:
        return passes(
            StartRehearsal(None, "", [k < wins for k in range(num)], lost))

    assert of(16) and of(15) and not of(14)
    assert not of(15, lost=1)
    assert not of(4, num=4) and not of(0, num=0)
    utils.reset_config({})


def test_a_staged_rehearsal_from_the_start_is_what_the_check_reads() -> None:
    """``sim.reset().run(plan)`` draws where the bodies start, and is kept with
    the model it ran on; a rehearsal from a later state is not kept."""
    ctx, probe = _held_probe((0.3, 0.6, 0.7, 0.8), [0.1, 0.2])
    result = probe.reset().run(_PLAN, render=False)
    [done] = ctx.start_rehearsals
    assert done.knowledge == "model 1" and done.plan_text == _PLAN
    assert done.wins == [True] * 4 and done.lost == 0 and passes(done)
    assert "passes the check of the level you have won" in result.text
    # The mean rollout moved the probe on.
    probe.run(_PLAN, render=False)
    assert len(ctx.start_rehearsals) == 1
    # The same plan opens nothing while the model itself may not act.
    ctx.model_problem_provider = lambda: "declare RESIDUAL_FEATURES"
    text = probe.reset().run(_PLAN, render=False).text
    assert "stays open: declare RESIDUAL_FEATURES" in text
    assert "the next level opens" not in text
    # Half of these draws fall in the model's friction hole.
    ctx, probe = _held_probe((0.3, 0.5, 0.6, 0.495), [0.1])
    result = probe.reset().run(_PLAN, render=False)
    assert not passes(ctx.start_rehearsals[0])
    assert "does not pass the check of the level you have won" in result.text
    # Without the check nothing is kept.
    ctx.start_draws_provider = None
    ctx.start_rehearsals.clear()
    probe.reset().run(_PLAN, render=False)
    assert not ctx.start_rehearsals
    utils.reset_config({})


def test_only_the_plan_s_own_lines_count_as_its_win() -> None:
    """An episode won with a plan's lines from its first step counts, also when
    the win comes before the last line; one with raw steps, a failed skill,
    other values or another end of a Wait does not."""

    def ran(skill: str, value: float, steps: int, **other: Any) -> Any:
        return {
            "event": "invoke",
            "episode": 3,
            "skill": skill,
            "params": [value],
            "steps": steps,
            "status": "succeeded",
            "expected": [],
            **other
        }

    plan = [("Push(a)", (0.5, ), None), ("Wait(r)", (9.0, ), [["Up(a)"], []]),
            ("Push(b)", (0.1, ), None)]
    push = ran("Push(a)", 0.5, 10)
    wait = ran("Wait(r)", 9.0, 4, expected=["Up(a)"], status="interrupted")
    assert won_with_lines(plan, [push, wait], {3: 14})
    assert not won_with_lines(plan, [push, wait], {})
    assert not won_with_lines(plan, [push, wait], {4: 14})
    assert not won_with_lines(plan, [push, wait], {3: 15})
    assert not won_with_lines(plan, [wait], {3: 4})
    for wrong in (ran("Push(a)", 0.6,
                      10), ran("Push(a)", 0.5, 10, status="failed")):
        assert not won_with_lines(plan, [wrong, wait], {3: 14})
    assert not won_with_lines(plan, [push, ran("Wait(r)", 9.0, 4)], {3: 14})


def test_a_failing_rehearsal_ends_with_the_reminder_to_learn() -> None:
    """Under continual_training_learn_prompt a rehearsal from a training
    level's start that some draws fail ends with what to do about it; one that
    passes does not, nor does one from a later state."""
    reminder = "test it in a training experiment, and update the model."
    fails, wins = (0.3, 0.5, 0.6, 0.495), (0.3, 0.6, 0.7, 0.8)
    _, probe = _held_probe(fails, [0.1])
    assert reminder not in probe.reset().run(_PLAN, render=False).text
    ctx, probe = _held_probe(fails, [0.1])
    utils.update_config({"continual_training_learn_prompt": True})
    result = probe.reset().run(_PLAN, render=False)
    assert result.notes[-1].startswith("2 of 4 draws won, below the bar")
    assert result.notes[-1].endswith(reminder) and reminder in result.text
    # A test level keeps no rehearsal from its start, and says nothing.
    ctx.start_draws_provider = None
    assert reminder not in probe.reset().run(_PLAN, render=False).text
    ctx, probe = _held_probe(wins, [0.1])
    utils.update_config({"continual_training_learn_prompt": True})
    assert reminder not in probe.reset().run(_PLAN, render=False).text

    def of(won: int, lost: int = 0, num: int = 4, held: bool = True) -> Any:
        return learn_reminder(
            StartRehearsal(None, "", [k < won for k in range(num)], lost),
            held)

    assert "stops the plan" in of(0) and of(0, held=False) is None
    assert "the won ones" in of(1, held=False)
    assert of(4, lost=1).startswith("1 of 4 draws lost")
    # Too few draws to pass, but none that fails.
    utils.update_config({"belief_joint_draws": 16})
    assert of(4) is None and of(15, num=16) is None
    utils.reset_config({})


def test_a_rehearsal_names_a_wide_parameter_that_matters() -> None:
    """Under continual_training_experiment_hint a rehearsal from the start says
    which hardly measured parameter changes what the plan does, whether or not
    the plan passes; a measured one is not named."""
    hole = [0.465 + 0.02 * k for k in range(16)]
    ctx, probe = _held_probe(hole, [0.1])
    assert "hardly narrowed" not in probe.reset().run(_PLAN, render=False).text
    ctx.param_ranges_provider = lambda: {"friction": ParamRange(0.45, 0.85)}
    text = probe.reset().run(_PLAN, render=False).text
    assert "hardly narrowed" in text
    assert "friction (from 0.4" in text and "whether it wins" in text
    assert "The plan passes here" in text
    ctx, probe = _held_probe([0.495] * 4 +
                             [0.55 + 0.02 * k for k in range(12)], [0.1])
    ctx.param_ranges_provider = lambda: {"friction": ParamRange(0.45, 0.85)}
    assert "reset, run it, update your model" in probe.reset().run(
        _PLAN, render=False).text
    ctx, probe = _held_probe([0.6 + 0.001 * k for k in range(16)], [0.1])
    ctx.param_ranges_provider = lambda: {"friction": ParamRange(0.45, 0.85)}
    assert "hardly narrowed" not in probe.reset().run(_PLAN, render=False).text
    utils.reset_config({})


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
    by_name = {p.name: p for p in wide_params(draws, ranges)}
    assert set(by_name) == {"log", "prior"}
    assert by_name["prior"].low == pytest.approx(0.2, abs=0.06)
    assert by_name["prior"].high == pytest.approx(1.8, abs=0.06)
    assert by_name["log"].share == pytest.approx(1.0, abs=0.1)
    assert not wide_params([None, None], ranges)


def test_effects_need_a_change_the_fit_could_see() -> None:
    """A parameter matters when moving it changes who wins, or a scored feature
    by several error widths."""
    params = [
        WideParam(name, 0.0, 1.0, 1.0)
        for name in ("small", "moves", "wins", "unscored")
    ]
    asked: List[Dict[str, float]] = []
    ctx, *_ = _joint_ctx()  # type: ignore[no-untyped-call]
    start = BeliefProbe(ctx).reset()._require_state().copy()

    def run(points: List[Dict[str, float]]) -> List[Dict[str, Any]]:
        asked.extend(points)
        out = []
        for point in points:
            state = start.copy()
            state.set(_block, "x",
                      0.02 * point.get("small", 0) + point.get("moves", 0))
            out.append({"success": point.get("wins", 0) < 1, "final": state})
        return out

    found = effects(params, run, {(_block.type.name, "x"): 0.01})
    assert [e.param.name for e in found] == ["wins", "moves"]
    assert found[0].what == "whether it wins"
    assert found[1].what == f"{_block.name}.x by 1"
    assert asked[:2] == [{"small": 0.0}, {"small": 1.0}]
    assert not effects([], run, {})
    utils.reset_config({})
