"""Tests for a Wait's own condition: what happens when it never comes
(``continual_unmet_wait_stops``) and what it is read on
(``continual_wait_reads_observation``)."""
# pylint: disable=protected-access
import contextlib
from typing import Any, List

import numpy as np
import pytest
from gym.spaces import Box

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe
from predicators.agent_sdk.tools.continual_tools import PlayState, \
    build_continual_tools
from predicators.option_model import _OracleOptionModel
from predicators.run.branch_view import BranchObserver
from predicators.run.continual import ContinualRun, ProtocolSession
from predicators.structs import Action, ParameterizedOption, Predicate, State
from tests.agent_sdk.test_belief_probe_physics_sweep import _block, \
    _block_type, _make_ctx
from tests.agent_sdk.test_continual_tools import _call, _Driver, _setup

_Past = Predicate("Past", [_block_type], lambda s, o: s.get(o[0], "x") >= 0.5)


def _counted(name: str, step: float) -> ParameterizedOption:
    """A skill of ``params[0]`` steps, each asking for ``step``."""

    def policy(state: State, memory: Any, objects: Any, params: Any) -> Action:
        del state, objects, params
        memory["count"] = memory.get("count", 0) + 1
        return Action(np.array([step], dtype=np.float32))

    def initiable(state: State, memory: Any, objects: Any,
                  params: Any) -> bool:
        del state, objects
        memory["wait_num_steps"] = int(params[0])
        return True

    return ParameterizedOption(
        name, [], Box(0.0, 1000.0, (1, )), policy, initiable,
        lambda s, m, o, p: m.get("count", 0) >= int(p[0]))


_Wait, _Jump = _counted("Wait", 0.1), _counted("Jump", 1.0)


def _probe(gains: List[float], noise: Any = None, **flags: Any) -> Any:
    """A probe whose block moves by the action times each draw's gain.

    ``noise`` maps a step of a draw to what the agent's reading adds.
    """
    utils.reset_config({
        "belief_joint_draws": len(gains),
        "continual_uncertainty_decisions": True,
        "continual_plan_function": True,
        "wait_option_terminate_on_atom_change": True,
        **flags
    })
    ctx, old, _ = _make_ctx([])  # type: ignore[no-untyped-call]
    ctx.predicates = set(ctx.predicates) | {_Past}
    ctx.options = {_Wait, _Jump}

    def step(state: State, action: Action) -> State:
        nxt = state.copy()
        nxt.set(
            _block, "x",
            float(state.get(_block, "x")) +
            float(action.arr[0]) * old.friction)
        return nxt

    model = _OracleOptionModel({_Wait, _Jump}, step)
    model._abstract_function = lambda s: utils.abstract(s, {_Past})
    ctx.option_model = model

    def provider(num: int, fresh: bool = False) -> Any:
        del fresh
        return [({
            "friction": g
        }, ctx.current_observation.copy()) for g in gains][:num]

    ctx.joint_draws_provider = provider
    ctx.physical_param_names_provider = lambda: {"friction"}

    def observer(start: State, from_observation: bool,
                 draw: int) -> BranchObserver:
        del from_observation, draw

        def observe(state: State, at: int) -> State:
            view = state.copy()
            view.set(_block, "x",
                     float(state.get(_block, "x")) + (noise or {}).get(at, 0.))
            return view

        return BranchObserver([start], observe, lambda views: views[-1], None,
                              contextlib.nullcontext, 4)

    ctx.branch_observer_provider = observer
    sim = BeliefProbe(ctx)
    sim.reset()
    ctx.current_observation = sim._require_state()
    return sim, ctx


_PLAN = "Wait()[10] -> {Past(block0:block)}\nJump()[1]"


def test_a_rehearsal_stops_at_a_wait_whose_condition_never_came() -> None:
    """The draws that would stop for real stop too, and the report says so."""
    gains = [1.0, 0.1]
    sim, _ = _probe(gains)
    res = sim.run(_PLAN, render=False)
    # Off: the second draw jumps on from where its condition had not come.
    assert [d["num_actions"] for d in res.draws] == [6, 11]
    assert [d["unmet_wait"] for d in res.draws] == [None, None]
    assert "never came" not in res.text

    sim, ctx = _probe(gains, continual_unmet_wait_stops=True)
    res = sim.run(_PLAN, render=False)
    assert [d["num_actions"] for d in res.draws] == [6, 10]
    assert [d["unmet_wait"] for d in res.draws] == [None, 0]
    assert [d["success"] for d in res.draws] == [True, False]
    assert "In 1 of 2 draws the condition of the Wait on line 1 never came" \
        in res.text
    assert "still running" in res.text
    # Only the draw whose condition came keeps it.
    assert ctx.live_rehearsals[-1].conditions == {
        (0, "end", "Past(block0:block)"): (1, 2)
    }


def test_the_last_wait_of_a_plan_stops_nothing() -> None:
    """With no line left there is nothing to stop, and a plan function goes on
    to choose from what it sees."""
    sim, _ = _probe([0.1], continual_unmet_wait_stops=True)
    res = sim.run(_PLAN.splitlines()[0], render=False)
    assert res.draws[0]["unmet_wait"] is None

    def plan(s: Any) -> Any:
        yield "Wait()[10] -> {Past(block0:block)}"
        if not s.holds("Past(block0:block)"):
            yield "Jump()[9]"

    sim.reset()
    res = sim.run(plan, render=False)
    assert res.draws[0]["unmet_wait"] is None
    assert len(res.draws[0]["lines"]) == 2


@pytest.mark.parametrize("reads,steps", [(False, 5), (True, 6)])
def test_one_noisy_frame_does_not_end_a_wait(reads: bool, steps: int) -> None:
    """A Wait in a rehearsal reads what the agent would observe, and ends once
    its condition has held on two steps in a row."""
    sim, _ = _probe([1.0],
                    noise={2: 1.0},
                    continual_unmet_wait_stops=True,
                    continual_wait_reads_observation=reads)
    res = sim.run(_PLAN, render=False)
    assert res.draws[0]["num_actions"] == steps + 1
    # Two noisy frames in a row do end it, before the block is there.
    sim, _ = _probe([1.0],
                    noise={
                        2: 1.0,
                        3: 1.0
                    },
                    continual_wait_reads_observation=reads)
    res = sim.run(_PLAN, render=False)
    assert res.draws[0]["num_actions"] == (4 if reads else steps) + 1


def test_a_condition_that_comes_on_the_last_step_counts() -> None:
    """The count and the condition can end a Wait on the same step."""
    sim, _ = _probe([1.0], continual_unmet_wait_stops=True)
    res = sim.run(_PLAN.replace("[10]", "[5]"), render=False)
    assert res.draws[0]["unmet_wait"] is None
    assert res.draws[0]["num_actions"] == 6


@pytest.mark.parametrize("stops", [False, True])
def test_a_real_plan_stops_at_an_unmet_wait(tmp_path: Any,
                                            stops: bool) -> None:
    """The real plan stops before the lines left, whatever
    ``stop_on_divergence`` says, and says what that leaves."""
    env, approach, ctx = _setup(tmp_path,
                                continual_unmet_wait_stops=stops,
                                wait_option_terminate_on_atom_change=True)
    ctx.options = set(ctx.options) | {_Wait}
    task = env.get_train_tasks()[0].task
    goal = sorted(str(a) for a in task.goal)[0]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        plan = f"Wait()[3] -> {{{goal}}}\nWait()[2]"
        out = _call(tools, "skills_execute_plan", plan=plan)
        assert session.observe().ledger.level_steps == 3
        assert ("plan stopped after skill 1: divergence" in out) != stops
        assert ("the condition of this Wait did not come" in out) == stops
        assert ("No time passes until your next request" in out) == stops
        out = _call(tools,
                    "skills_execute_plan",
                    plan=plan,
                    stop_on_divergence=False)
        assert session.observe().ledger.level_steps == (6 if stops else 8)
        out = _call(tools,
                    "skills_execute_plan",
                    plan=f"Wait()[3] -> {{NOT {goal}}}\nWait()[2]")
        assert "Wait()[2]: succeeded after 2 steps" in out
        assert "plan stopped" not in out

    driver.body = body
    ContinualRun(env, approach, driver).run()


@pytest.mark.parametrize("reads", [False, True])
def test_a_real_wait_reads_the_agents_view(tmp_path: Any, reads: bool) -> None:
    """The real Wait reads what start and during conditions read, on two steps
    in a row."""
    env, approach, ctx = _setup(tmp_path,
                                continual_wait_reads_observation=reads,
                                wait_option_terminate_on_atom_change=True)
    ctx.options = set(ctx.options) | {_Wait}
    task = env.get_train_tasks()[0].task
    goal = sorted(task.goal, key=str)[0]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        run: Any = session._run
        calls = [0]

        def view(*_: Any) -> Any:
            calls[0] += 1
            # One stray reading, then the condition for good.
            return {goal} if calls[0] in (2, 5, 6) else set()

        run._condition_atoms = view
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        out = _call(tools, "skills_invoke", skill=f"Wait()[9] -> {{{goal}}}")
        assert session.observe().ledger.level_steps == (6 if reads else 9)
        # Its own verdict stands over a second reading of the last frame.
        assert ("expected outcome held" in out) == reads

    driver.body = body
    ContinualRun(env, approach, driver).run()
