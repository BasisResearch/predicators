"""Tests for the real try of the best rehearsed plan that comes before a give-
up (``continual_last_try``)."""
# pylint: disable=protected-access
import dataclasses
import json
from typing import Any, Callable, Dict, List, Optional

import pytest

from predicators import utils
from predicators.agent_sdk import last_try
from predicators.agent_sdk.last_try import KeptPlan
from predicators.agent_sdk.tools.context import LiveRehearsal
from predicators.agent_sdk.tools.continual_tools import PlayState, \
    build_continual_tools
from predicators.envs import create_new_env
from predicators.run.conditions import DURING, END, START
from predicators.run.continual import ContinualRun, RunEnded
from predicators.run.scorecard import LevelCard, RunCard
from predicators.settings import CFG
from tests.agent_sdk.test_continual_tools import _call, _Driver, \
    _oracle_plan_text, _setup
from tests.agent_sdk.test_plan_function import _probe as _untyped_probe
from tests.agent_sdk.test_plan_function import _until_goal as _untyped_goal

_HERE = (1, 10, 0)
_probe: Callable[[], Any] = _untyped_probe
_until_goal: Callable[[int], Any] = _untyped_goal


def _plan(text: str = "Wait()[1]", **changes: Any) -> KeptPlan:
    values: Dict[str, Any] = {
        "position": _HERE,
        "model": "m1",
        "text": text,
        "function": None,
        "choices": [],
        "predicates": set(),
        "wins": 8,
        "lost": 0,
        "draws": 16,
        **changes
    }
    return KeptPlan(**values)


# ── Which plan ─────────────────────────────────────────────────────


def test_the_plan_with_the_most_wins_is_chosen() -> None:
    """Most draws won, then fewest lost, then the newest; the model version
    does not count."""
    plans: List[KeptPlan] = []
    for name, wins, lost in (("a", 5, 0), ("b", 9, 3), ("c", 9, 1),
                             ("d", 9, 1), ("e", 7, 0)):
        last_try.keep(plans, _plan(name, wins=wins, lost=lost, model=name))
    assert [p.text for p in plans] == ["d", "c", "b", "e", "a"]
    chosen = last_try.best(plans, _HERE)
    assert chosen is not None and chosen.text == "d"


def test_plans_that_cannot_win_from_here_do_not_count() -> None:
    """A plan that no draw won is not kept, and one from an earlier position is
    neither chosen nor kept once a new position has a plan."""
    plans: List[KeptPlan] = []
    last_try.keep(plans, _plan("none", wins=0))
    assert not plans and last_try.best(plans, _HERE) is None
    last_try.keep(plans, _plan("early", wins=12))
    assert last_try.best(plans, (1, 11, 0)) is None
    last_try.keep(plans, _plan("late", wins=3, position=(1, 11, 0)))
    assert [p.text for p in plans] == ["late"]
    # One that no draw won still says that the level has moved on.
    last_try.keep(plans, _plan("later", wins=0, position=(1, 12, 0)))
    assert not plans


def test_a_condition_that_a_winning_draw_broke_is_left_out() -> None:
    """Only those: one that failed in a losing draw stays."""
    during, end = (0, DURING, "Held()"), (0, END, "On()")
    draws = [{
        "success": True,
        "conditions": {
            during: False,
            end: True
        }
    }, {
        "success": False,
        "conditions": {
            during: True,
            end: False
        }
    }]
    assert last_try.unreliable_conditions(draws) == {during}


# ── What a rehearsal keeps ─────────────────────────────────────────


def test_a_rehearsal_keeps_its_plan_function() -> None:
    """The function itself is kept, with the draws' wins, and it is skipped
    once it no longer gives the lines it gave in the rehearsal."""
    sim, ctx = _probe()
    ctx.last_try_state = lambda: (_HERE, "m1")
    namespace: Dict[str, Any] = {"STEP": "0.5"}
    exec(  # pylint: disable=exec-used
        "def plan(s):\n"
        "    while not s.holds('ReachedHi(block0:block)'):\n"
        "        yield f'Move(block0:block)[{STEP}]'\n", namespace)
    sim.run(namespace["plan"], render=False)
    [kept] = ctx.last_try_plans
    assert kept.function is namespace["plan"]
    assert (kept.wins, kept.lost, kept.draws) == (4, 0, 4)
    assert last_try.best(ctx.last_try_plans, _HERE) is kept
    # A plan of text wins fewer draws here, and comes second.
    sim.reset().run("\n".join(["Move(block0:block)[0.5]"] * 2), render=False)
    assert [p.wins for p in ctx.last_try_plans] == [4, 2]
    namespace["STEP"] = "0.4"
    fallback = last_try.best(ctx.last_try_plans, _HERE)
    assert fallback is not None and fallback.function is None


def test_nothing_is_kept_without_the_flag_or_off_the_observation() -> None:
    """No state provider (the flag is off), a level that gets no try, and a
    rehearsal from a staged state keep nothing."""
    sim, ctx = _probe()
    sim.run(_until_goal(6), render=False)
    assert ctx.last_try_state is None and not ctx.last_try_plans
    ctx.last_try_state = lambda: None
    sim.reset().run(_until_goal(6), render=False)
    assert not ctx.last_try_plans
    ctx.last_try_state = lambda: (_HERE, "m1")
    sim.reset(mods={"block0": {"x": 0.3}}).run(_until_goal(6), render=False)
    assert not ctx.last_try_plans


# ── The try itself ─────────────────────────────────────────────────


def _play(tmp_path: Any, on_test: Callable[[Any, Any, PlayState, Any, str],
                                           None], **flags: Any) -> RunCard:
    """Win the training level, then hand the test level to ``on_test`` with the
    session, the tools, their state, the context and a winning plan."""
    env, approach, ctx = _setup(tmp_path, continual_last_try=True, **flags)
    driver = _Driver()

    def body(session: Any) -> None:
        state = PlayState()
        tools = build_continual_tools(ctx,
                                      session,
                                      state,
                                      save_render=lambda tag: None)
        text = _oracle_plan_text(approach, session.observe().level.task)
        if session.level_index == 0:
            assert "WIN" in _call(tools, "skills_execute_plan", plan=text)
            return

        def standing() -> Optional[Any]:
            card = session.level_card()
            if card.won or card.lost or card.last_try is not None:
                return None
            return _position(session), "m1"

        ctx.last_try_state = standing
        on_test(session, tools, state, ctx, text)
        if state.run_ended is not None:
            raise RunEnded(*state.run_ended)
        if state.pending_give_up is not None:
            session.executor.finish(state.pending_give_up)

    driver.body = body
    return ContinualRun(env, approach, driver).run()


def _position(session: Any) -> Any:
    ledger = session.observe().ledger
    return ledger.level_index, ledger.run_steps, ledger.run_resets


def _offer(ctx: Any, session: Any, text: str, **changes: Any) -> None:
    last_try.keep(
        ctx.last_try_plans,
        _plan(text,
              position=_position(session),
              predicates=set(ctx.predicates),
              **changes))


def test_a_try_that_wins_wins_the_run(tmp_path: Any) -> None:
    """The refusals of a request do not apply, and the card keeps the try."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:
        ctx.rehearsal_gate = lambda: True
        refused = _call(tools, "skills_execute_plan", plan=text)
        assert "rehearse this on the joint belief" in refused
        _offer(ctx, session, text, wins=8, lost=2)
        out = _call(tools, "give_up", note="stuck")
        assert not out.startswith("ERROR") and "It won the level" in out
        assert "8 of 16 draws won, 2 lost" in out
        assert state.pending_give_up is None

    card = _play(tmp_path, on_test)
    assert card.end_reason == "all_levels_won"
    tried = card.levels[1].last_try
    assert tried is not None and tried["end"] == "won"
    assert (tried["wins"], tried["lost"], tried["draws"]) == (8, 2, 16)
    assert tried["model"] == "m1" and tried["steps"] == card.levels[1].steps
    # The record survives the scorecard's file.
    again = RunCard.from_dict(json.loads(json.dumps(card.to_dict())))
    assert again.levels[1].last_try == tried
    assert again.levels[0].last_try is None


def test_a_try_that_loses_ends_the_run_as_lost(tmp_path: Any) -> None:
    """A test level has no resets, so a GAME_OVER in the try loses it."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:
        # The episode's step limit is reached inside the plan.
        session._run._runner._horizon = 1
        _offer(ctx, session, "\n".join([text.splitlines()[0]] * 3))
        out = _call(tools, "give_up", note="stuck")
        assert "The level is lost" in out
        assert state.pending_give_up is None

    card = _play(tmp_path, on_test)
    assert card.end_reason == "level_lost"
    tried = card.levels[1].last_try
    assert tried is not None and tried["end"] == "lost"


def test_a_try_that_settles_nothing_gives_control_back_once(
        tmp_path: Any) -> None:
    """The agent goes on from there; its next give-up ends the run, also with
    another plan at hand."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:
        first = text.splitlines()[0]
        _offer(ctx, session, first)
        out = _call(tools, "give_up", note="stuck")
        assert "the give-up does not count" in out
        assert f"What it did:\n{first.split('[')[0]}" in out
        assert "stopped after line 1: it had no more lines." in out
        assert "did not run" not in out
        assert state.pending_give_up is None
        steps = session.level_card().steps
        assert steps > 0
        # What it did is a recording of the level like any other.
        assert any(e["event"] == "invoke" for e in session.index_entries())
        _offer(ctx, session, text, wins=16)
        out = _call(tools, "give_up", note="still stuck")
        assert "Give-up recorded" in out
        assert session.level_card().steps == steps
        assert state.pending_give_up is not None

    card = _play(tmp_path, on_test)
    assert card.end_reason == "agent_ended"
    assert card.end_note == "still stuck"
    tried = card.levels[1].last_try
    assert tried is not None
    assert (tried["end"], tried["stop"], tried["lines"]) == ("neither",
                                                             "finished", 1)


def test_the_report_says_what_a_try_left_undone(tmp_path: Any) -> None:
    """The result of each line that ran, why the plan stopped, and the lines
    that did not run."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:
        del state
        goal = sorted(session.observe().level.task.goal, key=str)[0]
        lines = text.splitlines()
        assert len(lines) > 1
        _offer(ctx, session,
               "\n".join([f"{lines[0]} -> {{{goal}}}", *lines[1:]]))
        out = _call(tools, "give_up", note="stuck")
        assert f"DIVERGENCE: expected but absent: {goal}" in out
        assert "stopped after line 1: its expected outcome did not hold" in out
        assert "Lines that did not run:\n" + "\n".join(lines[1:]) in out

    _play(tmp_path, on_test)


def test_the_rest_of_a_plan_function_comes_from_its_rehearsal() -> None:
    """A function that yields one line at a time has not named the next one, so
    the lines its rehearsal shared stand in."""
    plan = _plan("A()[1]\nB()[2]\nC()[3]")
    text = last_try.play_details(plan, ["A: succeeded", "B: failed"],
                                 ["A()[1]", "B()[2]"], "failed", [])
    assert "after line 2: this skill failed." in text
    assert text.endswith("Lines that did not run:\nC()[3]\n"
                         "Your observation now shows in the hand: nothing.")
    # The lines that the function did choose come before those.
    text = last_try.play_details(plan, ["A: failed"], ["A()[1]", "D()[4]"],
                                 "failed", None)
    assert "did not run:\nD()[4]" in text and "in the hand" not in text


@pytest.mark.parametrize("env_name", [
    "pybullet_domino", "pybullet_boil", "pybullet_bridge", "pybullet_balloons",
    "pybullet_fan"
])
def test_the_hand_is_read_from_the_observation(env_name: str) -> None:
    """In any domain: each object with an ``is_held`` reading, one at a
    time."""
    utils.reset_config({
        "env": env_name,
        "num_train_tasks": 1,
        "num_test_tasks": 0
    })
    env = create_new_env(env_name, do_cache=False)
    try:
        frame = env.reset("train", 0).copy()
        readable = [o for o in frame if "is_held" in o.type.feature_names]
        assert last_try.held_objects(frame) == ([] if readable else None)
        for obj in readable:
            held = frame.copy()
            held.set(obj, "is_held", 1.0)
            assert last_try.held_objects(held) == [str(obj)]
    finally:
        env.dispose()


def test_the_agent_plays_the_last_try_itself(tmp_path: Any) -> None:
    """Under continual_last_try_by_agent the first give-up plays nothing: it
    hands the level back, and a request then needs its rehearsal and more won
    draws than lost ones."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:
        utils.update_config({
            "continual_rehearsal_safe_plan": True,
            "continual_rehearsal_runnable_plan": True,
        })
        ctx.rehearsal_gate = lambda: True

        def asked(wins: int, lost: int) -> str:
            ctx.live_rehearsals.append(
                LiveRehearsal(session.observe().frame,
                              text,
                              wins / 16,
                              wins=[k < wins for k in range(16)],
                              lost_lines=[None] * (16 - lost) + [0] * lost,
                              failed_lines=[None] * 6 + [0] * 10,
                              failures=[None] * 6 + ["slipped"] * 10))
            return _call(tools, "skills_execute_plan", plan=text)

        assert "cannot run this plan" in asked(6, 0)
        _offer(ctx, session, text, wins=8, lost=2)
        out = _call(tools, "give_up", note="stuck")
        assert not out.startswith("ERROR") and "one last try" in out
        assert "8 of 16 draws won, 2 lost" in out and text in out
        assert state.pending_give_up is None
        assert session.level_card().steps == 0
        ctx.live_rehearsals.clear()
        refused = _call(tools, "skills_execute_plan", plan=text)
        assert "rehearse this on the joint belief" in refused
        assert "more of its draws win than lose" in asked(3, 3)
        assert "WIN" in asked(6, 2)
        utils.update_config({
            "continual_rehearsal_safe_plan": False,
            "continual_rehearsal_runnable_plan": False,
        })

    card = _play(tmp_path, on_test, continual_last_try_by_agent=True)
    assert card.end_reason == "all_levels_won"
    tried = card.levels[1].last_try
    assert tried is not None
    assert (tried["by"], tried["end"], tried["note"]) == ("agent", "won",
                                                          "stuck")
    assert tried["steps"] == card.levels[1].steps > 0
    assert tried["best_plan"]["wins"] == 8
    again = RunCard.from_dict(json.loads(json.dumps(card.to_dict())))
    assert again.levels[1].last_try == tried


def test_the_last_try_runs_a_plan_whose_rehearsal_loses(tmp_path: Any) -> None:
    """Under continual_last_try_any_plan a request of the last try runs however
    many draws of its rehearsal lose; it still needs the rehearsal, and before
    the try the same rehearsal is refused."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:
        utils.update_config({"continual_rehearsal_safe_plan": True})
        ctx.rehearsal_gate = lambda: True

        def asked(wins: int, lost: int) -> str:
            ctx.live_rehearsals.append(
                LiveRehearsal(session.observe().frame,
                              text,
                              wins / 16,
                              wins=[k < wins for k in range(16)],
                              lost_lines=[None] * (16 - lost) + [0] * lost))
            return _call(tools, "skills_execute_plan", plan=text)

        refused = asked(0, 13)
        assert refused.startswith("ERROR") and "GAME_OVER" in refused
        out = _call(tools, "give_up", note="stuck")
        assert "A rehearsal that loses no longer stops a plan" in out
        assert "more of its draws win than lose" not in out
        assert state.pending_give_up is None
        ctx.live_rehearsals.clear()
        refused = _call(tools, "skills_execute_plan", plan=text)
        assert "rehearse this on the joint belief" in refused
        assert session.level_card().steps == 0
        assert "WIN" in asked(0, 13)
        utils.update_config({"continual_rehearsal_safe_plan": False})

    card = _play(tmp_path,
                 on_test,
                 continual_last_try_by_agent=True,
                 continual_last_try_any_plan=True)
    assert card.end_reason == "all_levels_won"
    tried = card.levels[1].last_try
    assert tried is not None
    assert (tried["by"], tried["end"]) == ("agent", "won")


def test_giving_up_in_the_agent_s_last_try_ends_the_run(tmp_path: Any) -> None:
    """The try needs no rehearsed plan, and there is one."""

    def on_test(_session: Any, tools: Any, state: PlayState, _ctx: Any,
                text: str) -> None:
        out = _call(tools, "give_up", note="stuck")
        assert "one last try" in out and "most wins" not in out
        assert state.pending_give_up is None
        _call(tools, "skills_execute_plan", plan=text.splitlines()[0])
        assert "Give-up recorded" in _call(tools, "give_up", note="done")
        assert state.pending_give_up is not None

    card = _play(tmp_path, on_test, continual_last_try_by_agent=True)
    assert card.end_reason == "agent_ended" and card.end_note == "done"
    tried = card.levels[1].last_try
    assert tried is not None and tried["end"] == "neither"
    assert tried["steps"] == card.levels[1].steps > 0


def test_giving_up_works_as_before_without_a_plan(tmp_path: Any) -> None:
    """No plan, or only one from an earlier position: the run ends."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:
        last_try.keep(ctx.last_try_plans, _plan(text, position=(1, 0, 0)))
        assert "Give-up recorded" in _call(tools, "give_up", note="stuck")
        assert session.level_card().steps == 0
        assert state.pending_give_up is not None

    card = _play(tmp_path, on_test)
    assert card.end_reason == "agent_ended"
    assert card.levels[1].last_try is None


def test_a_plan_function_chooses_from_the_real_observation(
        tmp_path: Any) -> None:
    """It yields its lines one by one and is asked again after each; a line
    that does not parse ends the try, and what ran stands."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:
        del state
        lines, seen = text.splitlines(), []
        block = next(o for o in session.observe().frame
                     if o.type.name == "block")

        def plan(s: Any) -> Any:
            for line in lines:
                seen.append(s.value(block.name, "pose"))
                yield line

        _offer(ctx, session, "", function=plan)
        out = _call(tools, "give_up", note="stuck")
        assert "It won the level" in out
        # Each line was chosen on a frame of its own.
        assert len(seen) == len(lines) > 0

    card = _play(tmp_path, on_test)
    tried = card.levels[1].last_try
    assert tried is not None and tried["plan_function"]
    assert card.end_reason == "all_levels_won"


def test_a_function_that_fails_gives_control_back(tmp_path: Any) -> None:
    """An error in the plan is no error of the give-up."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:

        def plan(_s: Any) -> Any:
            yield text.splitlines()[0]
            raise KeyError("gone")

        _offer(ctx, session, "", function=plan)
        out = _call(tools, "give_up", note="stuck")
        assert "the give-up does not count" in out
        assert state.pending_give_up is None

    card = _play(tmp_path, on_test)
    tried = card.levels[1].last_try
    assert tried is not None and tried["lines"] == 1
    assert tried["stop"].startswith("no next line")


@pytest.mark.parametrize("unreliable", [False, True])
def test_the_plan_s_own_conditions_stay_on(tmp_path: Any,
                                           unreliable: bool) -> None:
    """A start condition that does not hold stops the try, unless a draw won
    without it."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:
        del state
        atom = sorted(session.observe().level.task.goal, key=str)[0]
        objects = ", ".join(f"{o.name}:{o.type.name}" for o in atom.objects)
        lines = text.splitlines()
        lines[0] += f" start {{{atom.predicate.name}({objects})}}"
        broken = {(0, START, str(atom))} if unreliable else set()
        _offer(ctx, session, "\n".join(lines), unreliable=frozenset(broken))
        out = _call(tools, "give_up", note="stuck")
        assert ("It won the level" in out) == unreliable

    card = _play(tmp_path, on_test)
    tried = card.levels[1].last_try
    assert tried is not None
    assert tried["end"] == ("won" if unreliable else "neither")
    assert (tried["steps"] > 0) == unreliable


def test_the_step_cap_inside_a_try_ends_the_run(tmp_path: Any) -> None:
    """The run's own limits hold, and the card shows the try."""

    def on_test(session: Any, tools: Any, state: PlayState, ctx: Any,
                text: str) -> None:
        session._run.card.step_cap = session._run.card.total_steps + 1
        _offer(ctx, session, "\n".join([text.splitlines()[0]] * 3))
        out = _call(tools, "give_up", note="stuck")
        assert "RUN ENDED: step_cap" in out
        assert state.run_ended is not None

    card = _play(tmp_path, on_test)
    assert card.end_reason == "step_cap"
    tried = card.levels[1].last_try
    assert tried is not None and tried["end"] == "neither"


def test_the_flag_is_off_and_the_agent_is_not_told(tmp_path: Any) -> None:
    """Off by default, and give_up reads the same with it on."""
    env, approach, ctx = _setup(tmp_path)
    assert not CFG.continual_last_try
    texts: List[str] = []
    driver = _Driver()

    def body(session: Any) -> None:
        for flag in (False, True):
            CFG.continual_last_try = flag
            tools = build_continual_tools(ctx,
                                          session,
                                          PlayState(),
                                          save_render=lambda tag: None)
            texts.append(
                next(t for t in tools if t.name == "give_up").description)
        raise RunEnded("agent_ended", "")

    driver.body = body
    ContinualRun(env, approach, driver).run()
    assert texts[0] == texts[1]
    assert "last_try" in {f.name for f in dataclasses.fields(LevelCard)}
