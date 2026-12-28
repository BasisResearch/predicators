"""Tests of the complete expected outcomes that the agent writes
(``continual_complete_outcomes``)."""
from typing import Any, Dict, FrozenSet, List, Optional, Sequence

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk import last_try, play_prompts
from predicators.agent_sdk.belief_probe import BeliefProbe
from predicators.agent_sdk.first_surprise import unnamed_facts
from predicators.agent_sdk.tools.context import LiveRehearsal
from predicators.agent_sdk.tools.continual_tools import CONTINUAL_TOOL_NAMES, \
    PlayState, build_continual_tools
from predicators.agent_sdk.tools.verdicts import condition_table
from predicators.run.conditions import END
from predicators.run.continual import ContinualRun, ProtocolSession
from predicators.structs import Object, Predicate, State, Type
from tests.agent_sdk.test_belief_probe_joint import _joint_ctx, _on_observation
from tests.agent_sdk.test_continual_tools import _call, _Driver, \
    _oracle_plan_text, _setup

_BALL = Type("ball", ["x"])
_BALL0 = Object("ball0", _BALL)
_PREDS = {
    Predicate("Past", [_BALL], lambda s, o: s.get(o[0], "x") > 1.0),
    Predicate("OnTable", [_BALL], lambda s, o: s.get(o[0], "x") < 9.0),
    Predicate("Near", [_BALL], lambda s, o: s.get(o[0], "x") < 1.5),
}


def _at(x: float) -> State:
    return State({_BALL0: np.array([x], dtype=np.float32)})


def _facts(
    *lines: Sequence[Optional[State]], named: FrozenSet[str] = frozenset()
) -> List[List[str]]:
    """The unnamed facts of a plan whose line ``i`` left the draws' states
    ``lines[i]``."""
    runs = [[line[draw] for line in lines] for draw in range(2)]
    return unnamed_facts(_at(0.0), runs, [None, None],
                         [set(named)] * len(lines), _PREDS)


def test_the_facts_a_line_leaves_out() -> None:
    """What the line changed comes first, then what it left true; not what the
    line names, what the draws differ on, or a line that a draw did not run."""
    past, table, near = ("Past(ball0:ball)", "OnTable(ball0:ball)",
                         "Near(ball0:ball)")
    assert _facts([_at(2.0), _at(3.0)]) == [[past, f"NOT {near}", table]]
    assert _facts([_at(2.0), _at(3.0)], named=frozenset({past})) == \
        [[f"NOT {near}", table]]
    assert _facts([_at(2.0), _at(0.0)]) == [[table]]
    assert _facts([_at(2.0), None], [_at(2.0), None]) == [[], []]


@pytest.mark.parametrize("on", [False, True])
def test_a_rehearsal_lists_what_its_plan_leaves_out(on: bool) -> None:
    """From the current observation, and only under the flag."""
    ctx, _, _, _ = _joint_ctx((0.3, 0.6))  # type: ignore[no-untyped-call]
    utils.update_config({"continual_complete_outcomes": on})
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)  # type: ignore[no-untyped-call]
    lead = "All draws agree on these facts after a line"
    fact = "ReachedHi(block0:block)"
    bare = sim.run("Move(block0:block)[0.95]", render=False).text
    assert (f"line 1: {fact}" in bare) == on and (lead in bare) == on
    sim.reset()
    full = f"Move(block0:block)[0.95] -> {{{fact}}}"
    assert lead not in sim.run(full, render=False).text


@pytest.mark.parametrize("on", [False, True])
def test_a_test_level_takes_an_outcome_that_some_draws_miss(
        tmp_path: Any, on: bool) -> None:
    """Under the flag every motion line needs an outcome, one that few draws
    reach is no reason to refuse, and the real plan stops where it does not
    come, whatever the agent says about divergences."""
    env, approach, ctx = _setup(tmp_path)
    task = env.get_train_tasks()[0].task
    lines = _oracle_plan_text(approach, task).splitlines()[:2]
    assert len(lines) == 2
    # The goal needs both skills, so it does not come after the first.
    goal = sorted(str(a) for a in task.goal)[0]
    held = f"during {{NOT {goal}}}"
    during = [(line, "during", f"NOT {goal}") for line in (0, 1)]
    ends = [(line, "end", goal) for line in (0, 1)]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        if session.level_card().split != "train":
            return
        utils.update_config({
            "continual_plan_conditions_strict": True,
            "continual_strict_conditions_test_only": True,
            "continual_test_losses_only": True,
            "continual_complete_outcomes": on,
        })
        ctx.rehearsal_gate = lambda: True
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def asked(plan: str,
                  rehearsed: Optional[str] = None,
                  reach: int = 8,
                  weak_during: bool = False,
                  moving: bool = False) -> str:
            keys = during + (ends if "->" in (rehearsed or plan) else [])
            draws: List[Dict[Any, bool]] = [{
                key: (index < reach
                      if key[1] == END else not weak_during or index < 8)
                for key in keys
            } for index in range(16)]
            ctx.live_rehearsals.clear()
            ctx.live_rehearsals.append(
                LiveRehearsal(session.observe().frame,
                              rehearsed or plan,
                              0.0,
                              conditions=condition_table(draws),
                              draw_conditions=draws,
                              wins=[False] * 16,
                              scored=[True] * 16,
                              lines_run=[[0, 1]] * 16,
                              moving_lines=[[1] if moving else []] * 16,
                              lost_lines=[None] * 16,
                              failed_lines=[None] * 16,
                              draw_params=[{}] * 16))
            return _call(tools,
                         "skills_execute_plan",
                         plan=plan,
                         stop_on_divergence=False)

        full = "\n".join(f"{line} {held} -> {{{goal}}}" for line in lines)
        steps = session.observe().ledger.level_steps
        if not on:
            assert "fewer than 15 of the 16 draws" in asked(full)
            utils.update_config({"continual_plan_conditions_strict": False})
            assert "plan stopped after skill 1" not in asked(full)
            return
        # A middle line without an outcome.
        gap = f"{lines[0]} {held}\n{lines[1]} {held} -> {{{goal}}}"
        assert "line 1 has no expected outcome" in asked(gap)
        # An outcome that the rehearsed plan did not carry.
        out = asked(full, rehearsed="\n".join(f"{x} {held}" for x in lines))
        assert "fewer than 15 of the 16 draws" in out
        # The during-conditions stay strict, and so does the rule on draws
        # that may still lose, also when no draw reaches the outcome.
        assert "fewer than 15 of the 16 draws" in asked(full, weak_during=True)
        assert "body still moving" in asked(full, reach=0, moving=True)
        assert session.observe().ledger.level_steps == steps
        out = asked(full)
        assert "Nothing was charged" not in out
        assert "plan stopped after skill 1: divergence" in out
        utils.update_config({"continual_plan_conditions_strict": False})
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


@pytest.mark.parametrize("on", [False, True])
def test_a_kept_plan_plays_with_its_whole_outcome(on: bool) -> None:
    """An outcome that a draw missed still stops the plan the harness plays."""
    utils.reset_config({"continual_complete_outcomes": on})
    atom = next(iter(utils.abstract(_at(0.0), _PREDS)))

    class _Plan:
        unreliable = frozenset({(0, END, str(atom))})

    kept = last_try.reliable_outcome(
        _Plan(),  # type: ignore[arg-type]
        0,
        {atom},
        False)
    assert kept == ({atom} if on else set())
    utils.reset_config({})


@pytest.mark.parametrize("on", [False, True])
def test_the_prompt_asks_for_complete_outcomes(on: bool) -> None:
    """The section and the looser rule follow the flag, and name no domain."""
    utils.reset_config({
        "approach": "agent_continual_from_assets",
        "belief_joint_draws": 16,
        "continual_uncertainty_decisions": True,
        "continual_rehearsal_gate": True,
        "continual_plan_conditions_required": True,
        "continual_plan_conditions_strict": True,
        "continual_test_losses_only": True,
        "continual_complete_outcomes": on,
    })
    text = play_prompts.build_play_system_prompt(["run_python"] +
                                                 list(CONTINUAL_TOOL_NAMES))
    title = "### Say everything each step should achieve"
    assert (title in text) == on
    assert ("- Each condition of the request holds in at least 90%"
            in text) == (not on)
    assert ("- Each start and during condition of the request holds in at "
            "least 90%" in text) == on
    # The wins count over all draws where few may reach an outcome.
    assert ("fewer than 75% of the draws win" in text) == on
    if on:
        section = text.split(title)[1].split("\n### ")[0].lower()
        for word in ("fan", "ball", "switch", "water", "balloon", "glue",
                     "domino", "jug", "bridge"):
            assert word not in section
    utils.reset_config({})
