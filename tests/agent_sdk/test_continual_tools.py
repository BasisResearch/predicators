"""Tests for the continual-protocol play tools over a real session on the cover
env, driven directly (no SDK)."""
import asyncio
import dataclasses
import glob
import json
import logging
import os
import re
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
import pytest
from gym.spaces import Box

from predicators import observation_noise, utils
from predicators.agent_sdk.belief_probe import BeliefProbe
from predicators.agent_sdk.play_prompts import build_model_contract, \
    build_play_query, build_play_system_prompt, render_data_status
from predicators.agent_sdk.tools.claim_check import ClaimCheck
from predicators.agent_sdk.tools.context import LiveRehearsal, ToolContext, \
    mark_notes_shown
from predicators.agent_sdk.tools.continual_tools import \
    ALL_CONTINUAL_TOOL_NAMES, CONTINUAL_TOOL_NAMES, PlayState, \
    build_continual_tools, context_status, format_observation, \
    parse_plan_conditions, parse_plan_lines, play_tool_names
from predicators.approaches import create_approach
from predicators.approaches.agent_continual_approach import \
    AgentContinualDirectApproach
from predicators.envs import create_new_env
from predicators.envs.pybullet_fan import PyBulletFanEnv
from predicators.ground_truth_models import get_gt_options
from predicators.observation_belief import BeliefFrame
from predicators.run.continual import ContinualRun, InvocationResult, \
    ProtocolSession, RunEnded, StepRefused
from predicators.run.episode import EpisodeState
from predicators.run.interaction import ExecutionProgress, PrimitiveAction
from predicators.run.scorecard import RunCard
from predicators.settings import CFG
from predicators.structs import Action, GroundAtom, ParameterizedOption, \
    State, _Option


class _Driver:
    """A controller that hands the session to the test body."""

    def __init__(self) -> None:
        self.session: Any = None
        self.body: Any = None

    def play_level(self, session: ProtocolSession) -> None:
        """Run the test body against the session."""
        self.session = session
        self.body(session)


def _setup(tmp_path: Any, **overrides: Any) -> Any:
    utils.reset_config({
        # The tests of the step accounting act with raw steps.
        "continual_raw_control_disallowed":
        "off",
        "env":
        "cover",
        "approach":
        "oracle",
        "seed":
        5,
        "num_train_tasks":
        1,
        "num_test_tasks":
        1,
        "horizon":
        30,
        "experiment_protocol":
        "continual",
        "continual_steps_per_level":
        100,
        "continual_render":
        False,
        "continual_runs_dir":
        os.path.join(str(tmp_path), "runs"),
        "experiment_id":
        "tools",
        **overrides,
    })
    env = create_new_env("cover", do_cache=False)
    options = get_gt_options(env.get_name())
    approach = create_approach("oracle", env.predicates, options, env.types,
                               env.action_space,
                               [t.task for t in env.get_train_tasks()])
    ctx = ToolContext(types=set(env.types),
                      predicates=set(env.predicates),
                      options=set(options),
                      env=env)
    return env, approach, ctx


def _call(tools: List[Any], name: str, **args: Any) -> str:
    tool = next(t for t in tools if t.name == name)
    result = asyncio.run(tool.handler(dict(args)))
    text = result["content"][0]["text"]
    if result.get("is_error"):
        return "ERROR: " + text
    return text


def _oracle_plan_text(approach: Any, task: Any) -> str:
    # A limit far above the usual second, for a busy machine.
    approach.solve(task, timeout=120)
    lines = []
    for opt in getattr(approach, "_last_plan"):
        objs = ", ".join(f"{o.name}:{o.type.name}" for o in opt.objects)
        params = ", ".join(f"{float(p):.6f}" for p in opt.params)
        lines.append(f"{opt.name}({objs})[{params}]")
    return "\n".join(lines)


@pytest.mark.parametrize("detail", [
    "GOAL: welded span1 within -0.0061 m of body 6 (table)",
    "GOAL: robot within -0.0354 m of switch_0",
    "GOAL: held object within -0.0033 m of domino_4",
    "Waypoint_1 penetrates faucet by 0.0082 m",
])
@pytest.mark.parametrize("via_plan", [False, True])
def test_controller_diagnostics_are_private(tmp_path: Any, monkeypatch: Any,
                                            detail: str,
                                            via_plan: bool) -> None:
    """Recorded leaks must not reach live skill tools or invocation records."""
    env, approach, ctx = _setup(tmp_path)
    driver = _Driver()

    def bad_policy(_state: Any) -> Any:
        raise utils.OptionExecutionFailure(detail)

    def body(session: ProtocolSession) -> None:
        plan = _oracle_plan_text(approach, session.observe().level.task)
        monkeypatch.setattr(utils, "option_plan_to_policy",
                            lambda *args, **kwargs: bad_policy)
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        if via_plan:
            out = _call(tools, "skills_execute_plan", plan=plan, note="audit")
        else:
            out = _call(tools,
                        "skills_invoke",
                        skill=plan.splitlines()[0],
                        note="audit")
        assert "failed after 0 steps" in out
        assert "requested motion could not be completed" in out
        entry = next(e for e in session.index_entries()
                     if e.get("event") == "invoke")
        assert entry["reason"] not in ("", detail)
        assert "welded" not in out and "within" not in out
        assert not re.search(r"0\.0061|0\.0354|0\.0033|0\.0082", out)
        assert entry["reason"] in out

    driver.body = body
    ContinualRun(env, approach, driver).run()


@pytest.mark.parametrize("env_name", [
    "pybullet_bridge", "pybullet_boil", "pybullet_fan", "pybullet_domino",
    "pybullet_balloons"
])
def test_shared_controller_references_are_public_api(env_name: str) -> None:
    """The MF arm supplies API documentation instead of engine source."""
    utils.reset_config({"env": env_name})
    approach = object.__new__(AgentContinualDirectApproach)
    references = approach._get_sandbox_reference_files()  # pylint: disable=protected-access
    assert references == {
        "skills.md": "predicators/agent_sdk/prompts/public_skills.md"
    }


def test_skill_policy_failure_is_private(tmp_path: Any) -> None:
    """Policy execution uses the same public failure boundary as skills."""
    env, approach, _ = _setup(tmp_path)
    driver = _Driver()

    def bad_policy(_state: Any) -> Any:
        raise utils.OptionExecutionFailure(
            "GOAL: welded span1 within -0.0061 m of body 6 (table)")

    def body(session: ProtocolSession) -> None:
        outcome = session.run_policy(bad_policy, "audit")
        assert outcome.status == "failed" and outcome.steps == 0
        assert "requested motion could not be completed" in outcome.reason
        assert "welded" not in outcome.reason and "0.0061" not in outcome.reason

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_tools_play_a_level_to_a_win(tmp_path: Any) -> None:
    """observe, list, execute the oracle plan, and the level is won; the win is
    reported and later charged calls are refused."""
    env, approach, ctx = _setup(tmp_path)
    seen: Dict[str, Any] = {}
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        state = PlayState()
        tools = build_continual_tools(ctx,
                                      session,
                                      state,
                                      save_render=lambda tag: None)
        assert [t.name for t in tools] == CONTINUAL_TOOL_NAMES
        assert "learn_run" not in CONTINUAL_TOOL_NAMES
        obs = _call(tools, "env_observe")
        assert "[episode] NOT_FINISHED" in obs
        assert "[atoms]" in obs and "[objects]" in obs and "[ledger]" in obs
        # The env's atoms are listed as the environment's, not the
        # arm's, even without a simulator env on the context.
        ctx.env = None
        obs = _call(tools, "env_observe")
        ctx.env = env
        assert "[your predicates]" not in obs
        assert "IsBlock(" in obs.split("[atoms]")[1].split("\n")[0]
        # The tool subset an arm declares is what it gets.
        subset = build_continual_tools(ctx,
                                       session,
                                       state,
                                       save_render=lambda tag: None,
                                       tool_names=["env_observe", "give_up"])
        assert [t.name for t in subset] == ["env_observe", "give_up"]
        listing = _call(tools, "skills_list")
        assert "PickPlace" in listing and "One skill per line" in listing
        plan = _oracle_plan_text(approach, session.observe().level.task)
        out = _call(tools, "skills_execute_plan", plan=plan, note="oracle")
        assert "episode: WIN" in out
        assert "[ledger]" in out
        assert state.charged_calls == len(plan.splitlines())
        # Sandbox accounting reaches the card on disk at once.
        session.record_sandbox("sim_rollouts", 2)
        cards = glob.glob(
            os.path.join(CFG.continual_runs_dir, "*", "*", "seed*", "run_*",
                         "scorecard.json"))
        assert len(cards) == 1
        with open(cards[0], "r", encoding="utf-8") as f:
            on_disk = json.load(f)
        assert on_disk["levels"][0]["sandbox"]["sim_rollouts"] == 2
        # Charged calls after the win are refused with guidance.
        refused = _call(tools, "skills_invoke", skill=plan.splitlines()[0])
        assert refused.startswith("ERROR") and "already won" in refused
        refused = _call(tools, "env_reset", note="again")
        assert "already won" in refused
        obs = _call(tools, "env_observe")
        assert "WIN" in obs and "Write your notes and stop" in obs
        assert "[context] size not reported yet" in obs
        seen["ok"] = True

    driver.body = body
    card = ContinualRun(env, approach, driver).run()
    assert seen["ok"]
    assert card.levels[0].won and card.levels[1].won


def test_tools_divergence_reset_and_errors(tmp_path: Any) -> None:
    """Expected outcomes, parse errors, game over then reset, learn and end-run
    requests, and the run-ended path."""
    env, approach, ctx = _setup(tmp_path, continual_steps_per_level=6)
    # Play under a two-step episode horizon so the episode ends in
    # GAME_OVER after two skills.
    first_task = env.get_train_tasks()[0].task
    plan = _oracle_plan_text(approach, first_task).splitlines()
    assert len(plan) >= 2
    utils.update_config({"continual_episode_horizon": 2})
    seen: Dict[str, Any] = {}
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        state = PlayState()
        tools = build_continual_tools(ctx,
                                      session,
                                      state,
                                      save_render=lambda tag: "./img.png")
        task = session.observe().level.task
        goal = ", ".join(str(a) for a in task.goal)
        # A wrong expectation is a divergence and stops the plan.
        annotated = plan[0] + " -> {" + goal + "}"
        out = _call(tools, "skills_execute_plan", plan=annotated)
        assert "DIVERGENCE" in out and "expected but absent" in out
        assert "your own tracks" not in out
        assert "[render] ./img.png" in out
        assert session.level_card().divergences == 1
        # A NOT expectation that holds is a divergence too.
        held = sorted(str(a) for a in session.observe().atoms)[0]
        out = _call(tools,
                    "skills_invoke",
                    skill=plan[1] + " -> {NOT " + held + "}")
        assert "DIVERGENCE" in out or "episode: GAME_OVER" in out
        # Parse errors are reported, not raised.
        bad = _call(tools, "skills_invoke", skill="Fly(robot:robot)[1]")
        assert bad.startswith("ERROR") and "parse" in bad
        bad = _call(tools, "skills_invoke", skill="PickPlace()[]")
        assert bad.startswith("ERROR") and "parameter" in bad
        # Horizon 2: the two steps above ended the episode.
        obs = _call(tools, "env_observe")
        assert "GAME_OVER" in obs
        refused = _call(tools, "env_step", action=[0.5])
        assert refused.startswith("ERROR") and "env_reset" in refused
        out = _call(tools, "env_reset", note="fresh start")
        assert "reset done" in out and "NOT_FINISHED" in out
        assert session.level_card().resets == 1
        # Wrong action shape is refused before anything is charged.
        refused = _call(tools, "env_step", action=[0.1, 0.2])
        assert "shape" in refused
        out = _call(tools, "env_step", action=[0.5])
        assert "step applied" in out
        # The run end is queued, never executed by the tool.
        assert "Give-up recorded" in _call(tools, "give_up", note="stop")
        assert state.pending_give_up is not None
        assert state.pending_give_up.note == "stop"
        # The step cap (6 per level, 2 levels = 12) is hit inside a tool:
        # the tool reports it and records the run end for the arm.
        for _ in range(40):
            out = _call(tools, "env_step", action=[0.5])
            if "RUN ENDED" in out:
                break
            if out.startswith("ERROR") and "env_reset" in out:
                out = _call(tools, "env_reset", note="again")
                if "RUN ENDED" in out:
                    break
        assert state.run_ended is not None
        assert state.run_ended[0] == "step_cap"
        assert "run has ended" in _call(tools, "env_observe")
        seen["ok"] = True
        raise RunEnded(*state.run_ended)

    driver.body = body
    card = ContinualRun(env, approach, driver).run()
    assert seen["ok"]
    assert card.end_reason == "step_cap"


def test_tools_on_a_level_without_resets(tmp_path: Any) -> None:
    """On a test level env_reset is refused without a charge, GAME_OVER ends
    the level as lost, and later charged calls say to stop."""
    env, approach, ctx = _setup(tmp_path)
    seen: Dict[str, Any] = {}
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        state = PlayState()
        tools = build_continual_tools(ctx,
                                      session,
                                      state,
                                      save_render=lambda tag: None)
        if session.level_index == 0:
            plan = _oracle_plan_text(approach, session.observe().level.task)
            out = _call(tools, "skills_execute_plan", plan=plan, note="oracle")
            assert "episode: WIN" in out
            # The test level plays under a two-step episode horizon.
            utils.update_config({"continual_episode_horizon": 2})
            return
        obs = _call(tools, "env_observe")
        assert "(test task 0, no resets)" in obs
        assert "(none on this level)" in obs
        refused = _call(tools, "env_reset", note="early")
        assert refused.startswith("ERROR") and "no resets" in refused
        assert session.level_card().steps == 0
        assert "step applied" in _call(tools, "env_step", action=[0.5])
        out = _call(tools, "env_step", action=[0.5])
        assert "GAME_OVER" in out and "lost" in out and "stop" in out
        assert session.level_card().lost
        refused = _call(tools, "env_step", action=[0.5])
        assert refused.startswith("ERROR") and "stop" in refused
        assert "env_reset" not in refused
        refused = _call(tools, "env_reset", note="again")
        assert refused.startswith("ERROR") and "lost" in refused
        seen["ok"] = True

    driver.body = body
    card = ContinualRun(env, approach, driver).run()
    assert seen["ok"] and card.end_reason == "level_lost"
    assert card.levels[0].won and card.levels[1].lost
    assert card.levels[1].steps == 2 and card.levels[1].resets == 0


def test_give_up_is_refused_on_a_training_level_under_its_flag(
        tmp_path: Any) -> None:
    """Under continual_refuse_training_give_up, give_up on a training level is
    refused with no charge and says to reset; on the test level it is recorded
    and ends the run."""
    env, approach, ctx = _setup(tmp_path,
                                continual_refuse_training_give_up=True)
    seen: Dict[str, Any] = {}
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        state = PlayState()
        tools = build_continual_tools(ctx,
                                      session,
                                      state,
                                      save_render=lambda tag: None)
        give_up = next(t for t in tools if t.name == "give_up")
        assert "Refused on a training level" in give_up.description
        if session.level_index == 0:
            refused = _call(tools, "give_up", note="stuck")
            assert refused.startswith("ERROR")
            assert "training level" in refused and "env_reset" in refused
            assert "the run ends by itself" in refused
            assert state.pending_give_up is None
            assert session.level_card().steps == 0
            # Under continual_give_up_refusal_no_idle the refusal does not
            # say that the run ends by itself, which read as leave to idle.
            utils.update_config({"continual_give_up_refusal_no_idle": True})
            refused = _call(tools, "give_up", note="stuck")
            utils.update_config({"continual_give_up_refusal_no_idle": False})
            assert refused.startswith("ERROR") and "env_reset" in refused
            assert "the run ends by itself" not in refused
            assert ("Reset and try another approach. Steps spent waiting "
                    "for the run to end add no recording and test no idea."
                    ) in refused
            assert state.pending_give_up is None
            assert session.level_card().steps == 0
            plan = _oracle_plan_text(approach, session.observe().level.task)
            out = _call(tools, "skills_execute_plan", plan=plan, note="oracle")
            assert "episode: WIN" in out
            return
        assert "Give-up recorded" in _call(tools, "give_up", note="stop")
        assert state.pending_give_up is not None
        seen["ok"] = True
        session.executor.finish(state.pending_give_up)

    driver.body = body
    card = ContinualRun(env, approach, driver).run()
    assert seen["ok"] and card.end_reason == "agent_ended"
    assert card.levels[0].won and not card.levels[1].won


def test_parse_plan_lines_and_formatting(tmp_path: Any) -> None:
    """Plan parsing grounds skills with expected outcomes; the prompt builders
    render."""
    env, approach, ctx = _setup(tmp_path)
    task = env.get_train_tasks()[0].task
    plan = _oracle_plan_text(approach, task)
    goal = sorted(str(a) for a in task.goal)[0]
    lines = plan.splitlines()
    text = lines[0] + " -> {" + goal + ", NOT " + goal + "}"
    parsed = parse_plan_lines(text, ctx, task)
    assert len(parsed) == 1
    option, expected, absent = parsed[0]
    assert option.name == "PickPlace"
    assert {str(a) for a in expected} == {goal}
    assert {str(a) for a in absent} == {goal}
    try:
        parse_plan_lines("", ctx, task)
        assert False, "empty text must not parse"
    except ValueError as e:
        assert "no skill line" in str(e)

    system = build_play_system_prompt(["run_python"] +
                                      list(CONTINUAL_TOOL_NAMES),
                                      base_sim_refs=["./reference/base.py"])
    for name in CONTINUAL_TOOL_NAMES:
        assert f"`{name}`" in system
    assert "counts one step and one reset" in system
    assert "Recover in place" in system
    assert "### Conversation rounds" in system and "`[context]`" in system
    assert "`handoff`" not in system and "`session_end`" not in system
    # The [context] line the tools and queries carry, from the streamed
    # usage and compaction entries the sandbox session feeds the context.
    assert context_status(ctx) == ("[context] size not reported yet; 0 turns "
                                   "this run; compacted 0x")
    ctx.note_stream_entry({
        "type": "assistant",
        "usage": {
            "input_tokens": 1000,
            "cache_read_input_tokens": 86000
        }
    })
    ctx.note_stream_entry({"type": "system", "subtype": "compact_boundary"})
    ctx.context_window_tokens = 200000
    assert context_status(ctx) == ("[context] ~87k tokens of 200k; 1 turns "
                                   "this run; compacted 1x")
    assert "## Model workbench" in system and "`sim`" in system
    assert "`sim.fit()`" in system and "## Decision workflow" in system
    assert "./reference/base.py" in system
    # The model-free arm's prompt describes neither a model nor tools it
    # does not have.
    free = build_play_system_prompt(list(CONTINUAL_TOOL_NAMES))
    assert "`run_python`" not in free
    assert "`sim`" not in free and "## Model workbench" not in free
    assert "simulator.py" not in free
    assert "`give_up`" in free and "./data/trajectories.pkl" in free
    data = render_data_status(n_episodes=3, n_steps=40)
    assert data.startswith("Recorded episodes so far: 3 (40 steps)")
    assert "belief" not in data and "arm" not in data
    assert "Skill grammar" in system and "./test_images/" in system
    status = "Your model: simulator.py v2"
    query = build_play_query(kind="first",
                             round_number=1,
                             level_number=1,
                             levels_total=2,
                             goal_nl="",
                             goal_atoms=[goal],
                             ledger="[ledger] x",
                             context="[context] c",
                             observation="obs",
                             skills="skills",
                             predicates="preds",
                             types="types",
                             model=status,
                             journal="",
                             attempts="")
    assert "first conversation round of the run" in query
    assert "(empty: no journal yet)" in query and "[context] c" in query
    assert "not expressible" not in query
    query2 = build_play_query(kind="resumed",
                              round_number=3,
                              level_number=2,
                              levels_total=2,
                              goal_nl="do it",
                              goal_atoms=[],
                              ledger="l",
                              context="c",
                              observation="o",
                              skills="s",
                              predicates="p",
                              types="t",
                              model=status,
                              journal="j",
                              attempts="a")
    assert "resumes after compute preemption" in query2
    assert "do it" in query2 and "\nj\n" in query2
    assert "not expressible in your predicates" in query2
    # A continuation is short: the conversation already holds the level.
    query3 = build_play_query(kind="continue",
                              round_number=2,
                              level_number=1,
                              levels_total=2,
                              goal_nl="topple the purple one",
                              goal_atoms=[goal],
                              ledger="l",
                              context="c",
                              observation="o",
                              skills="s",
                              predicates="p",
                              types="t",
                              model=status,
                              journal="j",
                              attempts="a")
    assert "you stopped" in query3 and "not settled" in query3
    assert "## Skills" not in query3 and "purple" not in query3

    # format_observation on a live session.
    driver = _Driver()
    seen: Dict[str, Any] = {}

    def body(session: ProtocolSession) -> None:
        obs = session.observe()
        text = format_observation(obs, ctx, with_state=False, render_path=None)
        assert text.startswith("[episode] NOT_FINISHED")
        assert "[objects]" not in text
        assert obs.state is EpisodeState.NOT_FINISHED
        seen["ok"] = True
        session.end_run("done")

    driver.body = body
    ContinualRun(env, approach, driver).run()
    assert seen["ok"]


def test_probe_reset_from_the_current_observation(tmp_path: Any) -> None:
    """``sim.reset(current=True)`` starts from the last real observation the
    session recorded, with overrides on top; without one it says so."""
    env, _, ctx = _setup(tmp_path)
    task = env.get_train_tasks()[0].task
    ctx.current_task = task
    probe = BeliefProbe(ctx)
    with pytest.raises(ValueError, match="No real observation"):
        probe.reset(current=True)
    with pytest.raises(ValueError, match="task_idx does not apply"):
        probe.reset(task_idx=0, current=True)
    block = sorted(task.init, key=str)[0]
    moved = task.init.copy()
    moved.set(block, "pose", 0.123)
    ctx.current_observation = moved
    probe.reset(current=True)
    assert probe.state(block.name)["pose"] == pytest.approx(0.123)
    assert probe.reset().state(block.name)["pose"] == \
        pytest.approx(task.init.get(block, "pose"))
    probe.reset(current=True, mods={block.name: {"pose": 0.456}})
    assert probe.state(block.name)["pose"] == pytest.approx(0.456)
    assert ctx.current_observation.get(block, "pose") == pytest.approx(0.123)


_DOMAIN_WORDS = re.compile(
    r"\b(glue|glued|weld|welded|jug|burner|kettle|domino|fan|bridge|span|"
    r"leg|busyboard|boil|lamp|button|breaker|coffee|cup)s?\b", re.IGNORECASE)


def test_model_contract_is_domain_general_and_only_for_the_model_arm() -> None:
    """The model arm's prompt carries the contract of its model files, by
    observability, naming no environment; the model-free arm's has none."""
    fo = build_model_contract(partially_observable=False)
    po = build_model_contract(
        partially_observable=True,
        physical_params_section="## Base-sim system identification\n- `mu`")
    for text in (fo, po):
        assert "## Model API reference" in text and "### `simulator.py`" in text
        assert "class MyDynamics(BaseSimulator):" in text
        assert "RESIDUAL_ENV = MyDynamics" in text
        assert "AGENT_PARAM_SPECS" in text and "RESIDUAL_FEATURES" in text
        assert "_domain_specific_step" in text
        assert "engine constraints" in text
        assert "geometric conditions" in text
        assert "ParamSpec(name, init_value, lo=None, hi=None" in text
        assert "LEARNED_PREDICATES = [" in text
        assert "`sim.predicates()`" in text and "`Wait` targets" in text
        assert "__" not in text.replace("__init__", "")
        assert not _DOMAIN_WORDS.search(text), _DOMAIN_WORDS.search(text)
        assert "RESIDUAL_RULES" not in text and "LATENT_INIT" not in text
    assert "### Hidden model state" not in fo
    assert "system identification" not in fo
    assert "### Hidden model state" in po and "MODEL_STATE_INIT = {}" in po
    assert "update_model_state" in po and "self.model_state" in po
    assert "latent=None" in po and "- `mu`" in po
    # Placed after the model section of the model arm's prompt only.
    system = build_play_system_prompt(["run_python"] +
                                      list(CONTINUAL_TOOL_NAMES),
                                      model_contract=po)
    assert system.index("## Model workbench") < system.index(
        "## Model API reference")
    assert system.index("## Run memory") < system.index(
        "## Model API reference")
    free = build_play_system_prompt(list(CONTINUAL_TOOL_NAMES),
                                    model_contract=po)
    assert "## Model API reference" not in free and "RESIDUAL_ENV" not in free


def test_an_invented_predicate_under_an_env_name_stays_the_arms(
        tmp_path: Any) -> None:
    """The vocabulary is matched by identity: a predicate the arm invents under
    the goal predicate's name neither reveals the goal atoms nor lists as the
    environment's, while the env's own object does both."""
    # pylint: disable=import-outside-toplevel,protected-access
    from predicators.agent_sdk.tools.continual_tools import _split_atoms, \
        visible_atoms, visible_goal
    from predicators.structs import Predicate
    env, _, ctx = _setup(tmp_path)
    task = env.get_train_tasks()[0].task
    state = task.init
    goal_pred = next(iter(task.goal)).predicate
    # With the env's own predicate object in the vocabulary the goal is
    # expressible and its atoms are the environment's.
    ctx.predicates = {goal_pred}
    assert visible_goal(ctx, task) == sorted(str(a) for a in task.goal)
    env_origin, invented = _split_atoms(ctx, visible_atoms(ctx, state),
                                        env.predicates)
    assert not invented and all(goal_pred.name in a for a in env_origin)
    # An invented look-alike: same name, same types, the arm's classifier.
    lookalike = Predicate(goal_pred.name, list(goal_pred.types),
                          lambda s, o: True)
    assert lookalike == goal_pred and lookalike is not goal_pred
    ctx.predicates = {lookalike}
    assert visible_goal(ctx, task) == []
    env_origin, invented = _split_atoms(ctx, visible_atoms(ctx, state),
                                        env.predicates)
    assert not env_origin and invented
    assert all(a.startswith(goal_pred.name + "(") for a in invented)


def test_observation_noise_in_the_prompts_and_the_frame(tmp_path: Any) -> None:
    """A declared channel is stated to both arms, explained to the model arm's
    fit, and repeated on every frame; an undeclared one is nowhere."""
    env, approach, ctx = _setup(tmp_path,
                                continual_obs_noise_position=0.005,
                                continual_obs_noise_orientation=0.02)
    model = build_play_system_prompt(["run_python"] +
                                     list(CONTINUAL_TOOL_NAMES))
    free = build_play_system_prompt(list(CONTINUAL_TOOL_NAMES))
    for system in (model, free):
        assert "## Observation noise" in system
        assert "sigma 0.005 m" in system and "sigma 0.02 rad" in system
        assert "costs a step" in system
    contract = build_model_contract(partially_observable=False)
    assert "### Observation noise and the fit" in contract
    assert "Do not smooth or filter the data" in contract
    seen: Dict[str, Any] = {}
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        text = format_observation(session.observe(),
                                  ctx,
                                  with_state=False,
                                  render_path=None)
        assert "[noise] position sigma 0.005 m, orientation sigma 0.02 rad" \
            in text
        seen["ok"] = True
        session.end_run("done")

    driver.body = body
    ContinualRun(env, approach, driver).run()
    assert seen["ok"]

    # Undeclared: the agent is told nothing, and neither is the fit.
    env, approach, ctx = _setup(tmp_path,
                                continual_obs_noise_position=0.005,
                                continual_obs_noise_declared=False)
    assert "## Observation noise" not in build_play_system_prompt(
        ["run_python"] + list(CONTINUAL_TOOL_NAMES))
    assert "Observation noise and the fit" not in build_model_contract(
        partially_observable=False)

    def body2(session: ProtocolSession) -> None:
        text = format_observation(session.observe(),
                                  ctx,
                                  with_state=False,
                                  render_path=None)
        assert "[noise]" not in text
        seen["ok2"] = True
        session.end_run("done")

    driver.body = body2
    ContinualRun(env, approach, driver).run()
    assert seen["ok2"]


def test_belief_lines_in_the_frame(tmp_path: Any, monkeypatch: Any) -> None:
    """Under the belief the frame text shows each object's smoothed features
    with their spread and the frames averaged, growing while objects rest."""
    monkeypatch.setattr(observation_noise, "POSITION_FEATURES",
                        frozenset({"pose"}))
    env, approach, ctx = _setup(tmp_path,
                                continual_obs_noise_position=0.002,
                                continual_belief_frame=True)
    seen: Dict[str, Any] = {}
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        obs = session.observe()
        assert obs.belief is not None
        text = format_observation(obs, ctx, with_state=True, render_path=None)
        assert "[belief] each object smoothed" in text
        assert "(1 frame)" in text
        zero = Action(np.zeros(env.action_space.shape, dtype=np.float32))
        session.step(zero)
        session.step(zero)
        text3 = format_observation(session.observe(),
                                   ctx,
                                   with_state=True,
                                   render_path=None)
        assert "(3 frames)" in text3
        assert "+-" in text3
        # Without the state block the belief lines stay out of the way.
        brief = format_observation(session.observe(),
                                   ctx,
                                   with_state=False,
                                   render_path=None)
        assert "[belief]" not in brief
        seen["ok"] = True
        session.end_run("done")

    driver.body = body
    ContinualRun(env, approach, driver).run()
    assert seen["ok"]
    # Off: no belief on the observation and nothing in the text.
    env, approach, ctx = _setup(tmp_path,
                                continual_obs_noise_position=0.002,
                                continual_belief_frame=False)

    def body_off(session: ProtocolSession) -> None:
        obs = session.observe()
        assert obs.belief is None
        text = format_observation(obs, ctx, with_state=True, render_path=None)
        assert "[belief]" not in text
        seen["off"] = True
        session.end_run("done")

    driver.body = body_off
    ContinualRun(env, approach, driver).run()
    assert seen["off"]


def test_play_tool_names_drop_raw_control_when_disabled() -> None:
    """No agent has env_step unless continual_raw_control_disallowed says so.

    With "test" and "off" the list is unchanged.
    """
    for where in ("off", "test"):
        utils.reset_config({"continual_raw_control_disallowed": where})
        assert play_tool_names(CONTINUAL_TOOL_NAMES) == CONTINUAL_TOOL_NAMES
    utils.reset_config({"continual_raw_control_disallowed": "never"})
    with pytest.raises(ValueError, match="one of"):
        play_tool_names(CONTINUAL_TOOL_NAMES)
    utils.reset_config()
    names = play_tool_names(CONTINUAL_TOOL_NAMES)
    assert "env_step" not in names
    assert names == [n for n in CONTINUAL_TOOL_NAMES if n != "env_step"]
    assert "skills_invoke" in names and "env_observe" in names


def test_skill_gate_refuses_without_charging(tmp_path: Any) -> None:
    """An installed ``ctx.skill_gate`` makes both skill tools refuse with its
    reason and charge nothing; with no gate they proceed."""
    env, approach, ctx = _setup(tmp_path)
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        ctx.skill_gate = lambda: "No deployable model yet."
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        for name, args in (("skills_invoke", {
                "skill": "x"
        }), ("skills_execute_plan", {
                "plan": "x"
        })):
            out = _call(tools, name, **args)
            assert out.startswith("ERROR")
            assert "No deployable model yet." in out
            assert "Nothing was charged" in out
        assert session.observe().ledger.level_steps == 0
        ctx.skill_gate = None
        out = _call(tools, "skills_invoke", skill="x")
        assert "Could not parse" in out

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_rehearsal_gate_waits_for_a_joint_rehearsal_of_the_request(
        tmp_path: Any) -> None:
    """With the rehearsal gate on, a skill request refuses, charging nothing,
    until a rehearsal on the joint belief from the current observation began
    with it: one from another observation or of another first step does not
    count, a matching one lets the request through, and the real step it takes
    changes the observation, so the next request needs a new one."""
    env, approach, ctx = _setup(tmp_path)
    first_task = env.get_train_tasks()[0].task
    plan = _oracle_plan_text(approach, first_task)
    line = plan.splitlines()[0]
    head, params = line.split("[", 1)
    values = [float(v) for v in params.rstrip("]").split(",")]
    other = head + "[" + ", ".join(f"{v + 0.01:.6f}" for v in values) + "]"
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        ctx.current_observation = session.observe().frame
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def refused(name: str, **args: Any) -> bool:
            out = _call(tools, name, **args)
            return (out.startswith("ERROR")
                    and "rehearse this on the joint belief" in out
                    and "Nothing was charged" in out)

        assert refused("skills_invoke", skill=line)
        assert refused("skills_execute_plan", plan=line)
        elsewhere = ctx.current_observation.copy()
        obj = next(iter(elsewhere))
        elsewhere.data[obj] = elsewhere.data[obj] + 0.5
        ctx.live_rehearsals.append(LiveRehearsal(elsewhere, plan, 0.9))
        assert refused("skills_invoke", skill=line)
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation, other, 0.9))
        assert refused("skills_invoke", skill=line)
        assert session.observe().ledger.level_steps == 0
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation, plan, 0.9))
        out = _call(tools, "skills_invoke", skill=line)
        assert "rehearse this on the joint belief" not in out
        assert session.observe().ledger.level_steps > 0
        assert refused("skills_invoke", skill=line)
        ctx.rehearsal_gate = lambda: False
        assert not refused("skills_invoke", skill=line)
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_a_reset_training_level_waits_as_a_test_level_does(
        tmp_path: Any) -> None:
    """Under the practise gate a skill request on a reset training level needs
    the model and a rehearsal, raw control needs the model, and the refusals
    charge nothing; the first attempt is free, and a low P-hat passes."""
    env, approach, ctx = _setup(tmp_path)
    plan = _oracle_plan_text(approach, env.get_train_tasks()[0].task)
    line = plan.splitlines()[0]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None,
                                      tool_names=ALL_CONTINUAL_TOOL_NAMES)
        ready = [False]

        def practising() -> bool:
            return session.observe().ledger.level_resets >= 1

        def skill_gate() -> Optional[str]:
            return "Write a model." if practising() and not ready[0] else None

        ctx.practise_gate = practising
        ctx.skill_gate = skill_gate
        ctx.live_rehearsals.clear()
        out = _call(tools, "skills_invoke", skill=line)
        assert "rehearse this" not in out and "Write a model" not in out
        assert session.observe().ledger.level_steps > 0
        _call(tools, "env_reset")
        steps = session.observe().ledger.run_steps
        ctx.current_observation = session.observe().frame
        action = [0.0] * session.action_space.shape[0]
        for out in (_call(tools, "skills_invoke",
                          skill=line), _call(tools, "env_step",
                                             action=action)):
            assert "Write a model." in out and "Nothing was charged" in out
        ready[0] = True
        out = _call(tools, "skills_invoke", skill=line)
        assert "reset without a win: rehearse this" in out
        assert session.observe().ledger.run_steps == steps
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation, plan, 0.0))
        out = _call(tools, "skills_invoke", skill=line)
        assert "rehearse this" not in out
        assert session.observe().ledger.run_steps > steps
        ctx.practise_gate = None
        ctx.skill_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_claim_check_holds_a_request_until_a_record_closes(
        tmp_path: Any) -> None:
    """A due claim check refuses a skill request for nothing; a record lets it
    through; on a test level an open record holds the step."""
    env, approach, ctx = _setup(tmp_path, continual_claim_check_resets=1)
    line = _oracle_plan_text(approach,
                             env.get_train_tasks()[0].task).splitlines()[0]
    driver = _Driver()
    record = {
        "claim": "c",
        "rules_out": "r",
        "direct_tests": [{
            "recording": 0,
            "what": "w"
        }],
        "what_varied": "nothing",
        "rival": "v",
        "next_experiment": "e",
        "predictions": {
            "claim": "a",
            "rival": "b"
        },
    }

    def body(session: ProtocolSession) -> None:
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None,
                                      tool_names=ALL_CONTINUAL_TOOL_NAMES)
        out = _call(tools, "claims_record", **record)
        assert out.startswith("ERROR") and "No claim check runs" in out
        ctx.claim_check = ClaimCheck()
        ctx.recording_count = lambda: 1
        ctx.live_rehearsals.clear()
        _call(tools, "env_reset")
        steps = session.observe().ledger.run_steps
        out = _call(tools, "skills_invoke", skill=line)
        assert "Claim check:" in out and "Nothing was charged" in out
        out = _call(tools, "skills_execute_plan", plan=line)
        assert "Claim check:" in out
        assert session.observe().ledger.run_steps == steps
        assert "Recorded as 0" in _call(tools, "claims_record", **record)
        out = _call(tools, "skills_invoke", skill=line)
        assert "Claim check:" not in out
        assert session.observe().ledger.run_steps > steps
        out = _call(tools,
                    "claims_resolve",
                    id=0,
                    verdict="refuted",
                    result="x")
        assert "resolved" in out
        ctx.claim_check = None
        ctx.recording_count = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def _wait_option() -> utils.SingletonParameterizedOption:
    """A one-step Wait skill for the cover env, whose actions place nothing
    where no block is held."""
    return utils.SingletonParameterizedOption(
        "Wait",
        lambda s, m, o, p: Action(np.zeros(1, dtype=np.float32)),
        params_space=Box(0.0, 1000.0, (1, )))


def test_rehearsal_gate_lets_the_wait_lines_that_end_a_request_through(
        tmp_path: Any) -> None:
    """The Wait lines that end a request need not match the rehearsed plan's: a
    rehearsal of the request's other lines lets it through whatever Wait
    follows them, while a Wait before a motion must match, since it changes the
    state the motion starts from."""
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    first_task = env.get_train_tasks()[0].task
    line = _oracle_plan_text(approach, first_task).splitlines()[0]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        ctx.current_observation = session.observe().frame
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def refused(plan: str) -> bool:
            out = _call(tools, "skills_execute_plan", plan=plan)
            return "rehearse this on the joint belief" in out

        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation,
                          "Wait()[20]\n" + line + "\nWait()[20]", 0.9))
        assert refused("Wait()[25]\n" + line)
        assert refused(line)
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation, line + "\nWait()[20]", 0.9))
        assert session.observe().ledger.level_steps == 0
        assert not refused(line + "\nWait()[25]\nWait()[5]")
        assert session.observe().ledger.level_steps > 0
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_the_still_start_gate_passes_a_load_that_moves_in_the_hand(
        tmp_path: Any, monkeypatch: Any) -> None:
    """Under continual_rehearsal_still_carried, the still-start gate passes a
    new plan when every moving body moves as one piece with the object in the
    hand; with a free body moving too, or with the setting off, it refuses."""
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    line = _oracle_plan_text(approach,
                             env.get_train_tasks()[0].task).splitlines()[0]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({
            "continual_rehearsal_still_start": True,
            "continual_rehearsal_still_carried": True,
            "continual_rehearsal_still_wait": 120,
        })
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        real_observe = session.observe
        carried: Dict[str, FrozenSet[str]] = {"names": frozenset()}

        def observe() -> Any:
            obs = real_observe()
            frame = _moving(obs.frame)
            return dataclasses.replace(obs,
                                       frame=frame,
                                       belief=BeliefFrame(
                                           frame, carried=carried["names"]))

        monkeypatch.setattr(session, "observe", observe)
        ctx.current_observation = session.observe().frame
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation,
                          line,
                          0.5,
                          lost_lines=[None, None]))

        def request() -> str:
            return _call(tools, "skills_invoke", skill=line)

        # block0 moves on its own.
        assert "a body is moving" in request()
        carried["names"] = frozenset({"block0"})
        utils.update_config({"continual_rehearsal_still_carried": False})
        assert "a body is moving" in request()
        assert session.observe().ledger.level_steps == 0
        utils.update_config({"continual_rehearsal_still_carried": True})
        out = request()
        assert "a body is moving" not in out
        assert session.observe().ledger.level_steps > 0
        utils.update_config({
            "continual_rehearsal_still_start": False,
            "continual_rehearsal_still_carried": False,
        })
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def _moving(frame: Any) -> Any:
    """``frame`` with a body the belief sees moving."""
    state = frame.copy()
    state.simulator_state = {
        "body_velocities": {
            "block0": ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0))
        }
    }
    return state


def test_the_safe_plan_gate_reads_the_whole_plan(tmp_path: Any) -> None:
    """Under continual_rehearsal_safe_plan, a draw lost at any line of the plan
    refuses the request, charging nothing; a plan no draw loses passes, and so
    does a Wait request."""
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    lines = _oracle_plan_text(approach,
                              env.get_train_tasks()[0].task).splitlines()
    assert len(lines) >= 2
    plan = lines[0] + "\n" + lines[1]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({"continual_rehearsal_safe_plan": True})
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        ctx.current_observation = session.observe().frame
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def refused(lost_lines: List[Optional[int]]) -> bool:
            ctx.live_rehearsals.append(
                LiveRehearsal(ctx.current_observation,
                              plan,
                              0.5,
                              lost_lines=lost_lines))
            out = _call(tools, "skills_invoke", skill=lines[0])
            return ("draws of this plan's rehearsal end the episode" in out
                    and "Nothing was charged" in out)

        # One lost draw, on a line the request does not reach yet.
        assert refused([1, None, None, None])
        assert session.observe().ledger.level_steps == 0
        assert "GAME_OVER" not in _call(tools,
                                        "skills_execute_plan",
                                        plan="Wait()[1]")
        # A lost added draw (belief_keep_cut_ranges) counts too, on a
        # rehearsal none of whose own draws is lost.
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation,
                          plan,
                          1.0,
                          lost_lines=[None] * 4,
                          added_changes=[{
                              "pop_z": 1.16
                          }, {
                              "pop_z": 1.2
                          }],
                          added_lost_lines=[1, None]))
        before = session.observe().ledger.level_steps
        out = _call(tools, "skills_invoke", skill=lines[0])
        assert "1 of the 6 draws of this plan's rehearsal end" in out
        assert "1 of them ran at values that your declared ranges no " \
            "longer hold" in out
        assert session.observe().ledger.level_steps == before
        assert not refused([None] * 4)
        assert session.observe().ledger.level_steps > 0
        utils.update_config({"continual_rehearsal_safe_plan": False})
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_the_runnable_plan_gate_refuses_a_plan_the_model_cannot_run(
        tmp_path: Any) -> None:
    """Under continual_rehearsal_runnable_plan, a request whose rehearsal
    stopped at a failed skill in more than half of its draws is refused,
    charging nothing; half or fewer pass, and so does a Wait request."""
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    lines = _oracle_plan_text(approach,
                              env.get_train_tasks()[0].task).splitlines()
    plan = lines[0] + "\n" + lines[1]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({"continual_rehearsal_runnable_plan": True})
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        ctx.current_observation = session.observe().frame
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def refused(failed_lines: List[Optional[int]]) -> bool:
            ctx.live_rehearsals.append(
                LiveRehearsal(ctx.current_observation,
                              plan,
                              0.0,
                              failed_lines=failed_lines,
                              failures=[
                                  None if line is None else "step 1: stuck"
                                  for line in failed_lines
                              ]))
            out = _call(tools, "skills_invoke", skill=lines[0])
            return ("the model cannot run this plan" in out
                    and "step 1: stuck" in out
                    and "Nothing was charged" in out)

        # Three of four draws stopped, at a line the request does not reach.
        assert refused([1, 1, 1, None])
        assert session.observe().ledger.level_steps == 0
        assert "cannot run" not in _call(tools,
                                         "skills_execute_plan",
                                         plan="Wait()[1]")
        steps = session.observe().ledger.level_steps
        # Half of the draws is not more than half.
        ctx.current_observation = session.observe().frame
        assert not refused([1, 1, None, None])
        assert session.observe().ledger.level_steps > steps
        utils.update_config({"continual_rehearsal_runnable_plan": False})
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_the_still_start_gate_waits_for_rest(tmp_path: Any,
                                             monkeypatch: Any) -> None:
    """Under continual_rehearsal_still_start, a new plan is refused while the
    belief sees a body moving, unless Wait lines alone lose more draws, and any
    plan passes after continual_rehearsal_still_wait steps."""
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    line = _oracle_plan_text(approach,
                             env.get_train_tasks()[0].task).splitlines()[0]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({
            "continual_rehearsal_still_start": True,
            "continual_rehearsal_safe_plan": True,
            "continual_rehearsal_still_wait": 3,
        })
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        real_observe = session.observe

        def observe() -> Any:
            obs = real_observe()
            return dataclasses.replace(obs, frame=_moving(obs.frame))

        monkeypatch.setattr(session, "observe", observe)
        ctx.current_observation = session.observe().frame
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation,
                          line,
                          0.5,
                          lost_lines=[None, 0]))

        def request() -> str:
            return _call(tools, "skills_invoke", skill=line)

        out = request()
        assert "a body is moving" in out and "Nothing was charged" in out
        # Waiting loses every draw, this plan only one: it is the safer
        # choice, under both gates.
        ctx.live_rehearsals.insert(
            0,
            LiveRehearsal(ctx.current_observation,
                          "Wait()[5]",
                          0.0,
                          lost_lines=[0, 0]))
        assert session.observe().ledger.level_steps == 0
        out = request()
        assert "a body is moving" not in out
        assert "draws of this plan's rehearsal" not in out
        assert session.observe().ledger.level_steps > 0
        utils.update_config({
            "continual_rehearsal_still_start": False,
            "continual_rehearsal_safe_plan": False,
            "continual_rehearsal_still_wait": 120,
        })
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_a_plan_that_wins_more_than_waiting_starts_while_a_body_moves(
        tmp_path: Any, monkeypatch: Any) -> None:
    """Under continual_moving_start_more_wins, the still start lets a plan
    through that wins in more draws than Wait lines alone, once their rehearsal
    shows how each draw ends; a lost draw still refuses it."""
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    line = _oracle_plan_text(approach,
                             env.get_train_tasks()[0].task).splitlines()[0]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({
            "continual_rehearsal_still_start": True,
            "continual_rehearsal_safe_plan": True,
        })
        ctx.rehearsal_gate = lambda: True
        real_observe = session.observe

        def observe() -> Any:
            obs = real_observe()
            return dataclasses.replace(obs, frame=_moving(obs.frame))

        monkeypatch.setattr(session, "observe", observe)
        ctx.current_observation = session.observe().frame
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def asked(
            wins: Sequence[bool],
            waiting: Optional[Sequence[bool]],
            lost: Sequence[Optional[int]] = (None, None),
            moving: Sequence[Sequence[int]] = ((), ())
        ) -> str:
            ctx.live_rehearsals.clear()
            ctx.live_rehearsals.append(
                LiveRehearsal(ctx.current_observation,
                              line,
                              0.5,
                              wins=list(wins),
                              lost_lines=list(lost)))
            if waiting is not None:
                ctx.live_rehearsals.append(
                    LiveRehearsal(ctx.current_observation,
                                  "Wait()[5]",
                                  0.0,
                                  wins=list(waiting),
                                  lost_lines=[None, None],
                                  scored=[True, True],
                                  lines_run=[[0], [0]],
                                  moving_lines=[list(m) for m in moving]))
            return _call(tools, "skills_invoke", skill=line)

        both, none = [True, True], [False, False]
        refusal = "a body is moving"
        assert refusal in asked(both, none)
        utils.update_config({"continual_moving_start_more_wins": True})
        out = asked(both, None)
        assert refusal in out and "or wins more, passes" in out
        assert refusal in asked(both, both)
        # The Wait lines ended before the scene did.
        assert refusal in asked(both, none, moving=([], [0]))
        out = asked([True, False], none, lost=(None, 0))
        assert refusal not in out and "end the episode in GAME_OVER" in out
        assert session.observe().ledger.level_steps == 0
        assert "Nothing was charged" not in asked(both, none)
        assert session.observe().ledger.level_steps > 0
        utils.update_config({
            "continual_rehearsal_still_start": False,
            "continual_rehearsal_safe_plan": False,
            "continual_moving_start_more_wins": False,
        })
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_the_game_over_gate_refuses_a_request_its_draws_lose(
        tmp_path: Any) -> None:
    """Under continual_rehearsal_game_over_gate, a rehearsed request is
    refused, charging nothing, when more than the gate's share of its
    rehearsal's scored draws end the episode in GAME_OVER during the request or
    the Wait lines right after it; losses in later lines do not count, a share
    at the limit lets it through, and a request that waits longer than its
    rehearsal did is refused."""
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    lines = _oracle_plan_text(approach,
                              env.get_train_tasks()[0].task).splitlines()
    assert len(lines) >= 2
    plan = lines[0] + "\nWait()[20]\n" + lines[1]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({"continual_rehearsal_game_over_gate": 0.25})
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        ctx.current_observation = session.observe().frame
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def refused(lost_lines: List[Optional[int]],
                    scored: Optional[List[bool]] = None) -> bool:
            ctx.live_rehearsals.append(
                LiveRehearsal(ctx.current_observation,
                              plan,
                              0.5,
                              lost_lines=lost_lines,
                              scored=scored or []))
            out = _call(tools, "skills_invoke", skill=lines[0])
            return ("end the episode in GAME_OVER" in out
                    and "Nothing was charged" in out)

        # Two of four draws lost during the request, or during the Wait the
        # rehearsed plan lets follow it.
        assert refused([0, 0, None, None])
        assert refused([1, 1, None, None])
        # Draws the evaluator did not score do not count: one of the one
        # scored draw is lost.
        assert refused([0, None, None, None], [True, False, False, False])
        # Draws whose scene still moved when the rehearsed Wait after the
        # request ended count as risk too: two of four, beside no loss.
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation,
                          plan,
                          0.5,
                          lost_lines=[None] * 4,
                          scored=[True] * 4,
                          moving_lines=[[0, 1], [1], [], [0]]))
        out = _call(tools, "skills_invoke", skill=lines[0])
        assert "the scene was still moving when the Wait lines" in out
        assert "Nothing was charged" in out
        # A request that waits longer than its rehearsal did is refused:
        # the draws say nothing about the steps beyond.
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation,
                          plan,
                          0.5,
                          lost_lines=[None] * 4))
        out = _call(tools,
                    "skills_execute_plan",
                    plan=lines[0] + "\nWait()[40]")
        assert "waits 40 steps after its last motion line" in out
        assert "waited 20" in out and "Nothing was charged" in out
        assert session.observe().ledger.level_steps == 0
        # Three lost only in the plan's later line, one during the request:
        # one of four is at the limit.
        assert not refused([2, 2, 2, 0])
        assert session.observe().ledger.level_steps > 0
        utils.update_config({"continual_rehearsal_game_over_gate": 0.0})
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_the_notes_gate_shows_a_rehearsal_s_unseen_notes_once(
        tmp_path: Any) -> None:
    """Under continual_rehearsal_notes_gate, a rehearsed request whose
    rehearsal ended with notes no output given to the agent showed in full is
    refused once, charging nothing, with the notes in the refusal, and the
    request sent again runs; a rehearsal whose notes an output showed lets its
    request through at once, and with the flag off nothing is refused."""
    env, approach, ctx = _setup(tmp_path)
    lines = _oracle_plan_text(approach,
                              env.get_train_tasks()[0].task).splitlines()
    assert len(lines) >= 2
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({"continual_rehearsal_notes_gate": True})
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        ctx.shown_notes.clear()
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def rehearse(plan: str, note: str) -> None:
            ctx.current_observation = session.observe().frame
            ctx.live_rehearsals.append(
                LiveRehearsal(ctx.current_observation, plan, 0.9,
                              notes=[note]))

        warning = "The rollout from the belief mean ends in GAME_OVER."
        rehearse("\n".join(lines), warning)
        out = _call(tools, "skills_invoke", skill=lines[0])
        assert out.startswith("ERROR") and "(P-hat 0.90)" in out
        assert f"NOTE: {warning}" in out and "Nothing was charged" in out
        assert session.observe().ledger.level_steps == 0
        out = _call(tools, "skills_invoke", skill=lines[0])
        assert "Nothing was charged" not in out
        steps = session.observe().ledger.level_steps
        assert steps > 0
        # Printed in full before the request: it runs at once. A note cut
        # short does not count as shown.
        rehearse("\n".join(lines[1:]), "No recording tests the model there.")
        mark_notes_shown(ctx.live_rehearsals, ctx.shown_notes,
                         "NOTE: No recording tests the model")
        assert "No recording tests the model there." not in ctx.shown_notes
        mark_notes_shown(
            ctx.live_rehearsals, ctx.shown_notes,
            "P-hat 0.9\nNOTE: No recording tests the model there.")
        out = _call(tools, "skills_execute_plan", plan=lines[1])
        assert "Nothing was charged" not in out
        assert session.observe().ledger.level_steps > steps
        utils.update_config({"continual_rehearsal_notes_gate": False})
        rehearse(lines[1], "A note nobody printed.")
        out = _call(tools, "skills_invoke", skill=lines[1])
        assert "no output of yours has shown" not in out
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


@pytest.mark.parametrize("case", [
    "calibrated", "surprised", "unreachable", "mean_covers", "prior", "edited",
    "broken", "stopped", "trailing_wait"
])
def test_predictive_check_scores_a_request_against_its_rehearsal(
        tmp_path: Any, monkeypatch: Any, caplog: Any, case: str) -> None:
    """A request that ran in full is scored against the rehearsal that began
    with it: an outcome within the draws adds nothing; one beyond them is
    reported and raises the fitted program's temperature floor so the outcome
    would lie two spreads out, unless the draws came from the prior or an
    earlier program.

    A check that fails says so beside the step's result, and a skill
    whose controller stopped short is not scored. A request whose last
    Wait line the rehearsal did not repeat is scored after the last line
    it did.
    """
    env, approach, ctx = _setup(tmp_path)
    first_task = env.get_train_tasks()[0].task
    plan = _oracle_plan_text(approach, first_task)
    line = plan.splitlines()[0]
    driver = _Driver()
    if case == "stopped":
        monkeypatch.setattr(InvocationResult, "status",
                            property(lambda self: "failed"))
    if case == "trailing_wait":
        ctx.options = set(ctx.options) | {_wait_option()}
    # The targets never move, so the rehearsal's prediction of their pose
    # decides the check.
    offset = 0.0 if case == "calibrated" else 0.2
    basis = {
        "prior": None,
        "edited": ("before edit", 2.0)
    }.get(case, ("program", 2.0))

    def body(session: ProtocolSession) -> None:
        ctx.live_rehearsals.clear()
        start = session.observe().frame
        target = next(o for o in start if o.type.name == "target")
        predicted: List[List[Optional[State]]] = []
        # Draws that agree exactly leave a miss out of reach of any
        # temperature.
        jitters = ((0.0, 0.0, 0.0, 0.0) if case == "unreachable" else
                   (-0.01, 0.0, 0.01, 0.005))
        for jitter in jitters:
            state = start.copy()
            state.set(target, "pose",
                      start.get(target, "pose") + offset + jitter)
            predicted.append([state])

        def features() -> Dict[str, List[str]]:
            if case == "broken":
                raise RuntimeError("no features")
            return {"target": ["pose"]}

        ctx.scored_features_provider = features
        ctx.prediction_basis_provider = lambda: (
            "program", max(2.0, ctx.predictive_temperature))
        # The rollout at the belief's mean left the targets where they are.
        mean_states: List[Optional[State]] = ([start.copy()]
                                              if case == "mean_covers" else [])
        ctx.live_rehearsals.append(
            LiveRehearsal(start, plan, 0.9, predicted, basis, mean_states))
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        with caplog.at_level(logging.INFO):
            if case == "trailing_wait":
                out = _call(tools,
                            "skills_execute_plan",
                            plan=line + "\nWait()[5]")
            else:
                out = _call(tools, "skills_invoke", skill=line)
        assert session.observe().ledger.level_steps > 0
        # Every check that runs is logged, surprising or not.
        logged = [
            r.getMessage() for r in caplog.records
            if r.getMessage().startswith("Prediction check: worst")
        ]
        assert len(logged) == (0 if case in ("broken", "stopped") else 1)
        if case in ("calibrated", "stopped"):
            assert "Prediction check" not in out
        elif case == "broken":
            assert out.splitlines()[0].startswith(line.split("(")[0])
            assert "Prediction check: could not be evaluated" in out
            assert "no features" in out
        else:
            assert "lies outside the rehearsal's draws" in out
            assert ("Prediction check: this outcome"
                    in out) is (case != "trailing_wait")
            assert f"{target.name}.pose is" in out
        if case == "unreachable":
            assert "barely move" in out and "stays as it was" in out
        if case == "mean_covers":
            assert "rollout at the belief's mean predicted it" in out
        if case == "trailing_wait":
            assert ("the outcome of line 1, the last the rehearsal "
                    "repeated, lies outside" in out)
        if case in ("surprised", "trailing_wait"):
            assert ctx.predictive_program == "program"
            assert ctx.predictive_temperature > 2.0 * 50
            assert "a refit keeps that temperature as a floor" in out
        else:
            assert ctx.predictive_program is None
            assert ctx.predictive_temperature == 1.0
        if case == "prior":
            assert "came from the prior" in out
        if case == "edited":
            assert "an earlier simulator.py" in out
        ctx.scored_features_provider = None
        ctx.prediction_basis_provider = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_wait_check_rehearses_a_wait_and_a_form_miss_holds_the_next_motion(
        tmp_path: Any, monkeypatch: Any) -> None:
    """Under continual_wait_check the harness rehearses a Wait the agent did
    not, and the predictive check scores it.

    Under continual_model_doubt_gate, an outcome no parameter value
    reaches then holds the next test-level motion until the model's
    program changes.
    """
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    plan = _oracle_plan_text(approach, env.get_train_tasks()[0].task)
    line = plan.splitlines()[0]
    driver = _Driver()
    program = ["program"]
    rehearsed: List[str] = []

    class _Probe:
        """Stands in for the probe: its rehearsal puts the targets 0.2 away in
        every draw."""

        def __init__(self, context: Any) -> None:
            self._ctx = context

        def reset(self, current: bool = False) -> "_Probe":
            """Start from the current observation."""
            assert current
            return self

        def run(self, text: str, render: bool = True) -> None:
            """Record the plan and file its rehearsal."""
            assert not render
            rehearsed.append(text)
            start = self._ctx.current_observation
            target = next(o for o in start if o.type.name == "target")
            draws: List[List[Optional[State]]] = []
            for _ in range(4):
                state = start.copy()
                state.set(target, "pose", start.get(target, "pose") + 0.2)
                draws.append([state])
            self._ctx.live_rehearsals.append(
                LiveRehearsal(start,
                              text,
                              0.0,
                              draws, ("program", 2.0),
                              notes=["a note of the harness's rehearsal"]))

    monkeypatch.setattr("predicators.agent_sdk.belief_probe.BeliefProbe",
                        _Probe)

    def body(session: ProtocolSession) -> None:
        utils.update_config({
            "continual_wait_check": True,
            "continual_wait_check_min_steps": 3,
            "continual_model_doubt_gate": True,
            "continual_rehearsal_notes_gate": True,
            "belief_joint_draws": 4,
        })
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        ctx.model_doubt = None
        ctx.current_observation = session.observe().frame
        ctx.scored_features_provider = lambda: {"target": ["pose"]}
        ctx.prediction_basis_provider = lambda: (program[0], 2.0)
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        # A Wait below the minimum is not rehearsed.
        out = _call(tools, "skills_execute_plan", plan="Wait()[2]")
        assert not rehearsed and "Prediction check" not in out
        ctx.current_observation = session.observe().frame
        out = _call(tools, "skills_execute_plan", plan="Wait()[5]")
        assert rehearsed == ["Wait()[5]"]
        assert "the harness rehearsed this Wait on your model" in out
        assert "barely move" in out
        assert "waits for a change of simulator.py" in out
        doubt: Any = ctx.model_doubt
        assert doubt is not None
        # The next motion waits; a Wait passes.
        ctx.current_observation = session.observe().frame
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation, line, 0.9))
        steps = session.observe().ledger.level_steps
        out = _call(tools, "skills_invoke", skill=line)
        assert "wrong in a way its parameters do not explain" in out
        assert "Nothing was charged" in out
        assert session.observe().ledger.level_steps == steps
        out = _call(tools, "skills_execute_plan", plan="Wait()[1]")
        assert "Nothing was charged" not in out
        # A changed model lifts it.
        program[0] = "repaired"
        ctx.current_observation = session.observe().frame
        ctx.live_rehearsals.append(
            LiveRehearsal(ctx.current_observation, line, 0.9))
        out = _call(tools, "skills_invoke", skill=line)
        assert "Nothing was charged" not in out
        assert ctx.model_doubt is None
        utils.update_config({
            "continual_wait_check": False,
            "continual_wait_check_min_steps": 10,
            "continual_model_doubt_gate": False,
            "continual_rehearsal_notes_gate": False,
            "belief_joint_draws": 0,
        })
        ctx.rehearsal_gate = None
        ctx.scored_features_provider = None
        ctx.prediction_basis_provider = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def _hold_option(steps: int = 4) -> ParameterizedOption:
    """A skill that holds still for ``steps`` steps."""

    def policy(state: State, memory: Dict, objects: Any, params: Any) -> Any:
        del state, objects, params
        memory["count"] = memory.get("count", 0) + 1
        return Action(np.zeros(1, dtype=np.float32))

    return ParameterizedOption("Hold", [], Box(0.0, 1.0, (0, )), policy,
                               lambda s, m, o, p: True,
                               lambda s, m, o, p: m.get("count", 0) >= steps)


def test_plan_line_conditions_parse(tmp_path: Any) -> None:
    """A plan line's start and during conditions parse beside its expected
    outcome, and leave the skill and its parameters as they are."""
    env, approach, ctx = _setup(tmp_path)
    task = env.get_train_tasks()[0].task
    line = _oracle_plan_text(approach, task).splitlines()[0]
    goal = sorted(str(a) for a in task.goal)[0]
    text = (f"{line} start {{NOT {goal}}} during {{{goal}}} "
            f"-> {{{goal}}}\n{line}")
    parsed = parse_plan_lines(text, ctx, task)
    plain = parse_plan_lines(line, ctx, task)
    assert len(parsed) == 2
    assert np.allclose(parsed[0][0].params, plain[0][0].params)
    assert {str(a) for a in parsed[0][1]} == {goal}
    first, second = parse_plan_conditions(text, ctx, task)
    assert not first.start and {str(a) for a in first.start_absent} == {goal}
    assert {str(a) for a in first.during} == {goal}
    assert not first.during_absent
    assert first.texts("start") == [f"NOT {goal}"]
    assert not second
    assert not first.without("start", [f"NOT {goal}"]).start_absent
    assert first.without("start", [f"NOT {goal}"]).during == first.during
    with pytest.raises(ValueError):
        parse_plan_conditions(f"{line} during {{NoSuchAtom(x:y)}}", ctx, task)


def test_conditions_hold_stop_and_check_a_real_skill(tmp_path: Any) -> None:
    """A start condition that does not hold leaves the skill unstarted and
    charges no step; a during-condition that fails on two steps in a row stops
    the skill.

    One a draw of the plan's rehearsal broke is not enforced. One every
    draw kept and the real step broke is reported, and under the model
    doubt gate it holds the next test-level motion.
    """
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_hold_option()}
    task = env.get_train_tasks()[0].task
    line = _oracle_plan_text(approach, task).splitlines()[0]
    goal = sorted(str(a) for a in task.goal)[0]
    hold = f"Hold()[] during {{{goal}}}"
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({"continual_model_doubt_gate": True})
        ctx.live_rehearsals.clear()
        ctx.model_doubt = None
        ctx.prediction_basis_provider = lambda: ("program", 1.0)
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        out = _call(tools, "skills_invoke", skill=f"{line} start {{{goal}}}")
        assert "unstarted after 0 steps" in out
        assert f"start condition did not hold: {goal}" in out
        assert session.observe().ledger.level_steps == 0
        out = _call(tools, "skills_invoke", skill=hold)
        assert "stopped after 2 steps" in out
        assert f"during-condition failed: {goal}" in out
        assert "Condition check" not in out
        assert session.observe().ledger.level_steps == 2
        # A draw of the rehearsal broke it: not enforced.
        ctx.live_rehearsals.append(
            LiveRehearsal(session.observe().frame,
                          hold,
                          0.5,
                          basis=("program", 1.0),
                          conditions={(0, "during", goal): (3, 4)}))
        out = _call(tools, "skills_execute_plan", plan=hold)
        assert "succeeded after 4 steps" in out
        assert "was not enforced: it held in 3 of 4 draws" in out
        assert ctx.model_doubt is None
        # Every draw kept it: the model did not predict the step.
        ctx.live_rehearsals.append(
            LiveRehearsal(session.observe().frame,
                          hold,
                          0.5,
                          basis=("program", 1.0),
                          conditions={(0, "during", goal): (4, 4)}))
        out = _call(tools, "skills_invoke", skill=hold)
        assert "stopped after 2 steps" in out
        assert (f"Condition check: line 1 (Hold()): during {{{goal}}} held in "
                "all 4 draws of the plan's rehearsal and failed in the real "
                "step.") in out
        assert "waits for a change of simulator.py" in out
        doubt: Any = ctx.model_doubt
        assert doubt is not None
        utils.update_config({"continual_model_doubt_gate": False})
        ctx.model_doubt = None
        ctx.prediction_basis_provider = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_a_test_level_motion_waits_for_conditions_its_rehearsal_keeps(
        tmp_path: Any) -> None:
    """Under continual_plan_conditions_required a motion request whose
    rehearsal no draw wins needs an expected outcome every draw reached, and
    once a rehearsal showed a lost draw it needs a during-condition every draw
    kept; a Wait request passes."""
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    line = _oracle_plan_text(approach,
                             env.get_train_tasks()[0].task).splitlines()[0]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({"continual_plan_conditions_required": True})
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        ctx.loss_seen = False
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def asked(p_hat: float, conditions: Dict[Any, Any]) -> str:
            ctx.live_rehearsals.append(
                LiveRehearsal(session.observe().frame,
                              line,
                              p_hat,
                              conditions=conditions))
            return _call(tools, "skills_invoke", skill=line)

        out = asked(0.0, {(0, "end", "X"): (3, 4)})
        assert "no draw of this plan's rehearsal wins" in out
        assert "Nothing was charged" in out
        assert "Nothing was charged" not in _call(tools,
                                                  "skills_execute_plan",
                                                  plan="Wait()[1]")
        ctx.loss_seen = True
        out = asked(0.5, {(0, "end", "X"): (4, 4)})
        assert "carries a during-condition that every draw kept" in out
        assert "Nothing was charged" in out
        steps = session.observe().ledger.level_steps
        out = asked(0.0, {(0, "end", "X"): (4, 4), (0, "during", "Y"): (4, 4)})
        assert "Nothing was charged" not in out
        assert session.observe().ledger.level_steps > steps
        utils.update_config({"continual_plan_conditions_required": False})
        ctx.rehearsal_gate = None
        ctx.loss_seen = False

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_score_conditions_reads_each_line_of_a_rollout() -> None:
    """A start condition is read on the state its line starts from, a during-
    condition on every state the line reached and an end condition on the state
    it left; a failed line leaves no outcome."""
    # pylint: disable=import-outside-toplevel
    from predicators.agent_sdk.sketch_types import SketchStep
    from predicators.agent_sdk.tools.verdicts import _EvalStateCollector, \
        condition_table, score_conditions
    from predicators.structs import Object, Predicate, Type
    block = Type("block", ["z"])
    obj = Object("b", block)
    high = Predicate("High", [block], lambda s, o: s.get(o[0], "z") > 0.5)
    atom = GroundAtom(high, [obj])

    def state(z: float) -> State:
        return State({obj: np.array([z])})

    collector = _EvalStateCollector(None, state(1.0))
    collector.states.extend([state(1.0), state(0.4), state(0.9), state(0.2)])
    collector.line_ends = [(0, 3), (1, 5)]
    option = _hold_option()
    step = SketchStep(option, [],
                      subgoal_atoms={atom},
                      start_atoms={atom},
                      during_atoms={atom},
                      during_neg_atoms=set())
    held = score_conditions([step, step], collector, None)
    assert held == {
        (0, "start", "High(b:block)"): True,
        (0, "during", "High(b:block)"): False,
        (0, "end", "High(b:block)"): False,
        (1, "start", "High(b:block)"): False,
        (1, "during", "High(b:block)"): False,
        (1, "end", "High(b:block)"): False,
    }
    failed = score_conditions([step, step], collector, 1)
    assert (1, "end", "High(b:block)") not in failed
    assert (1, "during", "High(b:block)") in failed
    table = condition_table([held, failed, {}])
    assert table[(0, "start", "High(b:block)")] == (2, 2)
    assert table[(1, "end", "High(b:block)")] == (0, 1)


@pytest.mark.parametrize("case", ["continues", "interrupted"])
def test_predictive_check_follows_a_plan_run_over_several_requests(
        tmp_path: Any, caplog: Any, case: str) -> None:
    """A request that continues the plan of the request before it, with nothing
    run in between, is scored against the same rehearsal's draws at the line it
    reaches: a Wait run on its own after the rehearsed line is checked where
    the plan put the scene, as if the plan had run as one request.

    Any other request in between ends the continuation, and the Wait is
    then not scored.
    """
    env, approach, ctx = _setup(tmp_path)
    first_task = env.get_train_tasks()[0].task
    line = _oracle_plan_text(approach, first_task).splitlines()[0]
    ctx.options = set(ctx.options) | {_wait_option()}
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        ctx.live_rehearsals.clear()
        start = session.observe().frame
        target = next(o for o in start if o.type.name == "target")
        # The targets never move: the draws put them right after the
        # line, and 0.2 off after the Wait that follows it.
        predicted: List[List[Optional[State]]] = []
        for jitter in (-0.01, 0.0, 0.01, 0.005):
            after_line, after_wait = start.copy(), start.copy()
            pose = start.get(target, "pose")
            after_line.set(target, "pose", pose + jitter)
            after_wait.set(target, "pose", pose + 0.2 + jitter)
            predicted.append([after_line, after_wait])
        ctx.scored_features_provider = lambda: {"target": ["pose"]}
        ctx.prediction_basis_provider = lambda: (
            "program", max(2.0, ctx.predictive_temperature))
        ctx.live_rehearsals.append(
            LiveRehearsal(start, line + "\nWait()[5]", 0.9, predicted,
                          ("program", 2.0)))
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        with caplog.at_level(logging.INFO):
            first = _call(tools, "skills_invoke", skill=line)
            if case == "interrupted":
                _call(tools, "skills_invoke", skill="Wait()[1]")
            second = _call(tools, "skills_invoke", skill="Wait()[5]")
        logged = [
            r.getMessage() for r in caplog.records
            if r.getMessage().startswith("Prediction check: worst")
        ]
        assert "Prediction check" not in first
        if case == "continues":
            assert len(logged) == 2
            assert ("Prediction check: this outcome, which continues the "
                    "rehearsed plan from its line 2 to its line 2, lies "
                    "outside the rehearsal's draws") in second
            assert f"{target.name}.pose is" in second
            assert ctx.predictive_program == "program"
            assert ctx.predictive_temperature > 2.0 * 50
        else:
            assert len(logged) == 1
            assert "Prediction check" not in second
            assert ctx.predictive_temperature == 1.0
        ctx.scored_features_provider = None
        ctx.prediction_basis_provider = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_a_rehearsal_must_repeat_a_request_up_to_its_last_motion() -> None:
    """A rehearsal must repeat a request's lines up to its last line other than
    Wait: Wait lines after it command no motion, so they need not match, and a
    request of Wait lines alone needs no rehearsal; a Wait before a motion
    changes the state the motion starts from, so it must match."""
    # pylint: disable-next=import-outside-toplevel
    from predicators.agent_sdk.tools.continual_tools import _motion_lines, \
        _shared_lines

    def line(
            name: str, *params: float
    ) -> Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]:
        option = utils.SingletonParameterizedOption(
            name,
            lambda s, m, o, p: Action(np.zeros(1, dtype=np.float32)),
            params_space=Box(-np.inf, np.inf, (len(params), )))
        return option.ground([], np.array(params, dtype=np.float32)), set(), \
            set()

    assert _motion_lines([line("Wait", 20)]) == 0
    assert _motion_lines([line("Wait", 20), line("Wait", 5)]) == 0
    assert _motion_lines([line("Wait", 20), line("Push", 0.1)]) == 2
    assert _motion_lines([line("Push", 0.1), line("Wait", 25)]) == 1
    rehearsed = [line("Push", 0.1), line("Wait", 20), line("Pick", 0.2)]
    assert _shared_lines(rehearsed, [line("Push", 0.1), line("Wait", 25)]) == 1
    assert _shared_lines(rehearsed, [line("Push", 0.1), line("Wait", 20)]) == 2
    assert _shared_lines(
        rehearsed, [line("Push", 0.1),
                    line("Wait", 25),
                    line("Pick", 0.2)]) == 1
    assert _shared_lines(rehearsed, [line("Push", 0.10002)]) == 1
    assert _shared_lines(rehearsed, [line("Push", 0.1002)]) == 0


def test_a_raw_jump_past_the_robots_speed_is_refused_uncharged(
        tmp_path: Any) -> None:
    """Under continual_raw_step_limit the action space shows how far each arm
    joint can move in one step (twice its velocity limit over the step's
    duration), and a primitive step past that is refused before anything is
    charged; a step within it is applied, and without the flag so is the
    jump."""
    utils.reset_config({
        "env":
        "pybullet_fan",
        "approach":
        "oracle",
        "seed":
        0,
        "num_train_tasks":
        1,
        "num_test_tasks":
        1,
        "experiment_protocol":
        "continual",
        "continual_render":
        False,
        "continual_runs_dir":
        os.path.join(str(tmp_path), "runs"),
        "experiment_id":
        "tools",
        "fan_train_num_walls_per_task": [0],
        "fan_test_num_walls_per_task": [0],
        "continual_raw_step_limit":
        True,
        "continual_raw_control_disallowed":
        "off",
    })
    env = PyBulletFanEnv(use_gui=False)
    options = get_gt_options(env.get_name())
    approach = create_approach("oracle", env.predicates, options, env.types,
                               env.action_space,
                               [t.task for t in env.get_train_tasks()])
    ctx = ToolContext(types=set(env.types),
                      predicates=set(env.predicates),
                      options=set(options),
                      env=env)
    seen: Dict[str, Any] = {}
    driver = _Driver()

    def joints(session: ProtocolSession) -> np.ndarray:
        frame = session.observe().frame
        assert isinstance(frame, utils.PyBulletState)
        return np.asarray(frame.joint_positions)

    def body(session: ProtocolSession) -> None:
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        assert "max_change_per_step" in next(
            t for t in tools if t.name == "env_step").description
        world = session._run._level_env  # pylint: disable=protected-access
        assert isinstance(world, PyBulletFanEnv)
        seconds = world.seconds_per_step()
        limits = session.action_spec["max_change_per_step"]
        assert limits == {
            joint.name: pytest.approx(2.0 * joint.speed * seconds, abs=1e-4)
            for joint in world.joint_speed_limits()
        }
        names = session.action_spec["joint_names"]
        assert set(limits) == {n for n in names if "finger" not in n}
        assert '"max_change_per_step"' in _call(tools, "env_observe")
        here = joints(session)
        first = names[0]
        jump = here.copy()
        jump[0] += 1.5 * limits[first]
        steps = session.level_card().steps
        out = _call(tools, "env_step", action=jump.tolist())
        assert out.startswith("ERROR: Step refused, nothing charged")
        assert f"{first} by " in out and " rad (limit " in out
        with pytest.raises(StepRefused):
            session.step(Action(jump.astype(np.float32)))
        assert session.level_card().steps == steps
        assert np.allclose(joints(session), here)
        within = here.copy()
        within[0] += limits[first]
        assert "step applied" in _call(tools,
                                       "env_step",
                                       action=within.tolist())
        assert session.level_card().steps == steps + 1
        utils.update_config({"continual_raw_step_limit": False})
        assert "max_change_per_step" not in session.action_spec
        assert "max_change_per_step" not in next(
            t for t in build_continual_tools(
                ctx, session, PlayState(), save_render=lambda tag: None)
            if t.name == "env_step").description
        here = joints(session)
        jump = here.copy()
        jump[0] += 1.5 * limits[first]
        assert "step applied" in _call(tools, "env_step", action=jump.tolist())
        assert session.level_card().steps == steps + 2
        seen["ok"] = True
        session.end_run("checked")

    driver.body = body
    try:
        card = ContinualRun(env, approach, driver).run()
    finally:
        env.dispose()
    assert seen["ok"]
    assert card.end_reason == "agent_ended"


def test_training_plan_waits_until_most_draws_win(tmp_path: Any) -> None:
    """Under continual_training_ready_gate a training-level request whose
    rehearsed plan wins in some draws and in fewer than 90% of them is refused,
    charging nothing.

    A plan no draw wins passes, as does a plan that wins in enough
    draws, and any plan once the run has used its share of the steps.
    """
    env, approach, ctx = _setup(tmp_path)
    task = env.get_train_tasks()[0].task
    line = _oracle_plan_text(approach, task).splitlines()[0]
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({"continual_training_ready_gate": True})
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def asked(wins: int) -> str:
            ctx.live_rehearsals.clear()
            ctx.live_rehearsals.append(
                LiveRehearsal(session.observe().frame,
                              line,
                              wins / 16,
                              wins=[index < wins for index in range(16)],
                              lost_lines=[None] * 16,
                              failed_lines=[None] * 16,
                              draw_params=[{
                                  "mass": 1.0 + index
                              } for index in range(16)]))
            return _call(tools, "skills_invoke", skill=line)

        assert session.observe().level.split == "train"
        steps = session.observe().ledger.level_steps
        # With a model that can rehearse, a motion request with no
        # rehearsal waits for one; without that gate it would run.
        ctx.training_rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        out = _call(tools, "skills_invoke", skill=line)
        assert out.count("Training level: rehearse this on the joint "
                         "belief first") == 1
        assert "Nothing was charged" in out
        assert session.observe().ledger.level_steps == steps
        out = asked(13)
        assert "wins in 13 of the 16 draws of its rehearsal, fewer than " \
            "90%" in out
        assert "draw 14 (mass=14); draw 15 (mass=15); draw 16 (mass=16)" in out
        assert "Nothing was charged" in out
        assert session.observe().ledger.level_steps == steps
        assert "After 50% of the run's steps" in out
        utils.update_config({"continual_training_learn_prompt": True})
        out = asked(13)
        assert "of the run's steps" not in out and "did not win: draw" in out
        utils.update_config({"continual_training_learn_prompt": False})
        # Past the share of the run's steps, the same plan passes.
        utils.update_config({"continual_training_ready_step_share": 0.0})
        assert "Nothing was charged" not in asked(13)
        utils.update_config({"continual_training_ready_step_share": 0.5})
        # An experiment (no draw wins) and a ready plan both run.
        for wins in (0, 15):
            if session.observe().level.split != "train":
                break
            assert "Nothing was charged" not in asked(wins)
        utils.update_config({"continual_training_ready_gate": False})
        ctx.training_rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_strict_conditions_gate_a_motion_request(tmp_path: Any) -> None:
    """Under continual_plan_conditions_strict a motion request needs a during-
    condition and an expected outcome, each kept by enough draws; an outcome
    that leads to a win; and conditions that show a failing draw.

    A Wait request passes.
    """
    # pylint: disable=import-outside-toplevel
    from predicators.agent_sdk.tools.verdicts import condition_table

    # pylint: enable=import-outside-toplevel
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    task = env.get_train_tasks()[0].task
    line = _oracle_plan_text(approach, task).splitlines()[0]
    goal = sorted(str(a) for a in task.goal)[0]
    request = f"{line} during {{NOT {goal}}} -> {{{goal}}}"
    during, end = (0, "during", f"NOT {goal}"), (0, "end", goal)
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({"continual_plan_conditions_strict": True})
        ctx.rehearsal_gate = lambda: True
        ctx.live_rehearsals.clear()
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def asked(text: str,
                  broken: Dict[Any, List[int]],
                  wins: int = 16,
                  lost: Optional[int] = None) -> str:
            draws = [{
                key: index not in broken.get(key, [])
                for key in (during, end)
            } for index in range(16)]
            ctx.live_rehearsals.append(
                LiveRehearsal(session.observe().frame,
                              text,
                              wins / 16,
                              conditions=condition_table(draws),
                              draw_conditions=draws,
                              wins=[index < wins for index in range(16)],
                              lost_lines=[
                                  0 if index == lost else None
                                  for index in range(16)
                              ],
                              failed_lines=[None] * 16,
                              draw_params=[{
                                  "mass": 1.0 + index
                              } for index in range(16)]))
            return _call(tools, "skills_invoke", skill=text)

        out = asked(line, {})
        assert "line 1 has no `during {...}`" in out
        assert "line 1 has no expected outcome" in out
        assert "Nothing was charged" in out
        # One failing draw in 16 is kept; two are too many, and named.
        out = asked(request, {during: [2, 3]})
        assert "holds in fewer than 15 of the 16 draws" in out
        assert "draw 3 (mass=3); draw 4 (mass=4)" in out
        out = asked(request, {}, wins=8)
        assert "8 go on to win the rehearsed plan, fewer than 75%" in out
        # Only with plan functions on does it name branches.
        assert "plan function" not in out
        utils.update_config({"continual_plan_function": True})
        out = asked(request, {}, wins=8)
        assert "rehearse a plan function that takes each ending" in out
        utils.update_config({"continual_plan_function": False})
        out = asked(request, {}, wins=15, lost=15)
        assert "would not show the failure" in out
        assert "draw 16 (mass=16)" in out
        # No draw fails, and the outcome is already true: it says nothing.
        idle = f"{line} during {{NOT {goal}}} -> {{NOT {goal}}}"
        out = _call(tools, "skills_invoke", skill=idle)
        assert "Nothing was charged" in out
        ctx.live_rehearsals.clear()
        ctx.live_rehearsals.append(
            LiveRehearsal(session.observe().frame,
                          idle,
                          1.0,
                          draw_conditions=[{
                              during: True,
                              (0, "end", f"NOT {goal}"): True
                          }] * 16,
                          wins=[True] * 16,
                          lost_lines=[None] * 16,
                          failed_lines=[None] * 16))
        out = _call(tools, "skills_invoke", skill=idle)
        assert "already holds before the request runs" in out
        # A request that ends its plan answers for the draws that miss the
        # goal. A plan function's draws go on after the lines they share,
        # so a request of those lines does not.
        for open_ended, reason in ((False, "would not show the failure"),
                                   (True, "already holds before")):
            ctx.live_rehearsals.clear()
            ctx.live_rehearsals.append(
                LiveRehearsal(session.observe().frame,
                              idle,
                              13 / 16,
                              draw_conditions=[{
                                  during: True,
                                  (0, "end", f"NOT {goal}"): True
                              }] * 16,
                              wins=[index < 13 for index in range(16)],
                              lost_lines=[None] * 16,
                              failed_lines=[None] * 16,
                              open_ended=open_ended))
            assert reason in _call(tools, "skills_invoke", skill=idle)
        assert "Nothing was charged" not in _call(tools,
                                                  "skills_execute_plan",
                                                  plan="Wait()[1]")
        # The failing draw breaks the during-condition: the request runs.
        steps = session.observe().ledger.level_steps
        out = asked(request, {during: [15]}, wins=15, lost=15)
        assert "Nothing was charged" not in out
        assert session.observe().ledger.level_steps > steps
        utils.update_config({"continual_plan_conditions_strict": False})
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_a_test_level_refuses_only_what_could_lose(tmp_path: Any) -> None:
    """Under continual_test_losses_only a request that few draws win runs once
    its rehearsal shows how each draw ends.

    The conditions and the rule against lost draws stay.
    """
    env, approach, ctx = _setup(tmp_path)
    ctx.options = set(ctx.options) | {_wait_option()}
    task = env.get_train_tasks()[0].task
    line = _oracle_plan_text(approach, task).splitlines()[0]
    goal = sorted(str(a) for a in task.goal)[0]
    request = f"{line} during {{NOT {goal}}} -> {{{goal}}}"
    during, end = (0, "during", f"NOT {goal}"), (0, "end", goal)
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({
            "continual_plan_conditions_strict": True,
            "continual_rehearsal_safe_plan": True,
            "continual_test_losses_only": True,
        })
        ctx.rehearsal_gate = lambda: True
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)

        def asked(wins: int,
                  moving: Sequence[int] = (),
                  waits: int = 20,
                  broken: Sequence[int] = (),
                  text: str = request,
                  lost: Optional[int] = None,
                  failed: Optional[int] = None) -> str:
            """The answer to ``text`` after a rehearsal of it and a Wait, whose
            draws ``moving`` still move at the end."""
            ctx.live_rehearsals.clear()
            ctx.live_rehearsals.append(
                LiveRehearsal(session.observe().frame,
                              f"{text}\nWait()[{waits}]",
                              wins / 16,
                              draw_conditions=[{
                                  during: index not in broken,
                                  end: True
                              } for index in range(16)],
                              wins=[index < wins for index in range(16)],
                              lost_lines=[
                                  1 if index == lost else None
                                  for index in range(16)
                              ],
                              failed_lines=[
                                  0 if index == failed else None
                                  for index in range(16)
                              ],
                              scored=[True] * 16,
                              lines_run=[[0, 1]] * 16,
                              moving_lines=[[1] if index in moving else []
                                            for index in range(16)]))
            return _call(tools, "skills_invoke", skill=text)

        # A draw that ends in motion leaves its end open.
        out = asked(3, moving=[2, 7])
        assert "1 of the 16 draws of this request's rehearsal end neither " \
            "won nor lost" in out
        assert "draw 8" in out and "Nothing was charged" in out
        # The other rules stay.
        assert "1 of the 16 draws of this plan's rehearsal end the episode " \
            "in GAME_OVER" in asked(3, lost=9)
        assert "holds in fewer than 15 of the 16 draws" in asked(3,
                                                                 broken=[0, 1])
        assert "would not show the failure" in asked(3, failed=9)
        assert "a motion request carries" in asked(3, text=line)
        steps = session.observe().ledger.level_steps
        assert steps == 0
        # No draw wins, and each comes to rest: an experiment that runs.
        assert "Nothing was charged" not in asked(0)
        assert session.observe().ledger.level_steps > steps
        # So does one whose scene never rests, after a long Wait.
        if session.observe().state.name == "NOT_FINISHED":
            assert "neither won nor lost" not in asked(0,
                                                       moving=range(16),
                                                       waits=120)
        utils.update_config({
            "continual_plan_conditions_strict": False,
            "continual_rehearsal_safe_plan": False,
            "continual_test_losses_only": False,
        })
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


@pytest.mark.parametrize("test_only", [False, True])
def test_an_experiment_on_a_reset_training_level(tmp_path: Any,
                                                 test_only: bool) -> None:
    """On a reset training level the strict conditions refuse a rehearsed
    request that no draw wins; under continual_strict_conditions_test_only it
    runs, with or without conditions.

    The rehearsal, the ready gate and the test level's rules stay.
    """
    env, approach, ctx = _setup(tmp_path)
    task = env.get_train_tasks()[0].task
    line = _oracle_plan_text(approach, task).splitlines()[0]
    goal = sorted(str(a) for a in task.goal)[0]
    request = f"{line} during {{NOT {goal}}} -> {{{goal}}}"
    during, end = (0, "during", f"NOT {goal}"), (0, "end", goal)
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        utils.update_config({
            "continual_plan_conditions_strict": True,
            "continual_strict_conditions_test_only": test_only,
            "continual_training_ready_gate": True,
        })
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        on_test = [False]
        ctx.practise_gate = lambda: not on_test[0]
        ctx.rehearsal_gate = lambda: on_test[0]

        def asked(text: str, wins: int) -> str:
            """The answer to ``text`` after a rehearsal ``wins`` draws win."""
            ctx.live_rehearsals.clear()
            ctx.live_rehearsals.append(
                LiveRehearsal(session.observe().frame,
                              text,
                              wins / 16,
                              draw_conditions=[{
                                  during: True,
                                  end: True
                              }] * 16,
                              wins=[index < wins for index in range(16)],
                              lost_lines=[None] * 16,
                              failed_lines=[None] * 16))
            return _call(tools, "skills_invoke", skill=text)

        # A request still needs its rehearsal, and a plan that wins in some
        # draws still waits until most of them win.
        ctx.live_rehearsals.clear()
        out = _call(tools, "skills_invoke", skill=request)
        assert "reset without a win: rehearse this" in out
        out = asked(request, 8)
        if test_only:
            assert "wins in 8 of the 16 draws of its rehearsal" in out
        else:
            assert "8 go on to win the rehearsed plan, fewer than 75%" in out
        assert "Nothing was charged" in out
        # The rules of a test level do not change.
        on_test[0] = True
        out = asked(request, 0)
        assert "Test level: of the 16 draws that reach this" in out
        assert "Test level: a motion request carries" in asked(line, 0)
        on_test[0] = False
        # A plan that no draw wins is an experiment.
        for text, reason in ((request, "0 go on to win the rehearsed plan"),
                             (line, "has no expected outcome")):
            steps = session.observe().ledger.level_steps
            out = asked(text, 0)
            assert (reason in out) != test_only
            assert ("Nothing was charged" in out) != test_only
            charged = session.observe().ledger.level_steps > steps
            assert charged == test_only
        utils.update_config({
            "continual_plan_conditions_strict": False,
            "continual_strict_conditions_test_only": False,
            "continual_training_ready_gate": False,
        })
        ctx.practise_gate = None
        ctx.rehearsal_gate = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


@pytest.mark.parametrize("where", ["off", "test", "all"])
def test_raw_control_is_refused_where_it_is_disallowed(tmp_path: Any,
                                                       where: str) -> None:
    """Under continual_raw_control_disallowed "all" no agent has env_step, even
    where a caller names it, and an observation shows no action space; under
    "test" a test level refuses it, charging nothing and naming the route.

    The executor refuses a raw action too, so the missing tool is not
    the only barrier. Skills run everywhere, and the scorecard records
    the setting.
    """
    env, approach, ctx = _setup(tmp_path,
                                continual_raw_control_disallowed=where)
    ctx.options = set(ctx.options) | {_wait_option()}
    plan = _oracle_plan_text(approach, env.get_train_tasks()[0].task)
    driver = _Driver()
    splits = []

    def body(session: ProtocolSession) -> None:
        split = session.observe().level.split
        splits.append(split)
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None,
                                      tool_names=CONTINUAL_TOOL_NAMES)
        allowed = where == "off" or (where == "test" and split == "train")
        assert ("env_step" in [t.name for t in tools]) == (where != "all")
        seen = _call(tools, "env_observe")
        assert ("action_space" in seen) == (where != "all")
        assert "joint_positions" in seen
        steps = session.level_card().steps
        if where != "all":
            out = _call(tools, "env_step", action=[0.5])
            assert ("step applied" in out) == allowed
            if not allowed:
                assert "skills_invoke" in out and "Wait" in out
                assert "Nothing was charged" in out
        if not allowed:
            progress = ExecutionProgress()
            with pytest.raises(StepRefused, match="not allowed"):
                asyncio.run(
                    session.executor.execute(
                        PrimitiveAction(Action(np.zeros(1, dtype=np.float32))),
                        progress))
            assert progress.attempts == 0
            assert session.level_card().steps == steps
        assert "succeeded" in _call(tools, "skills_invoke", skill="Wait()[1]")
        if split == "train":
            _call(tools, "skills_execute_plan", plan=plan)
        else:
            session.end_run("checked")

    driver.body = body
    try:
        card = ContinualRun(env, approach, driver).run()
        assert card.raw_control_disallowed == where
        assert RunCard.from_dict(card.to_dict()) == card
    finally:
        utils.reset_config()
        env.dispose()
    assert splits == ["train", "test"]


def test_real_lines_are_read_against_the_range_of_the_draws(
        tmp_path: Any) -> None:
    """Under continual_prediction_range_check a real plan line shows where the
    features the model scores ended against the draws of its rehearsal, with no
    word from the agent, and a training level keeps the checks; a line without
    a rehearsal gets none."""
    env, approach, ctx = _setup(tmp_path,
                                continual_prediction_range_check=True)
    task = env.get_train_tasks()[0].task
    line = _oracle_plan_text(approach, task).splitlines()[0]
    ctx.log_dir = str(tmp_path)
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        frame = session.observe().frame
        block = next(o for o in frame if o.name == "block0")
        ctx.scored_features_provider = lambda: {"block": ["grasp"]}
        draws: List[List[Optional[State]]] = []
        for value in (0.5, 0.501):
            draw = frame.copy()
            for obj in draw:
                if obj.type.name == "block":
                    draw.set(obj, "grasp", value)
            draws.append([draw])
        ctx.live_rehearsals.append(
            LiveRehearsal(frame, line, 1.0, line_states=draws))
        out = _call(tools, "skills_execute_plan", plan=line)
        after = session.observe().frame
        blocks = [o for o in after if o.type.name == "block"]
        assert f"Prediction check: {len(blocks)} of {len(blocks)}" in out
        assert f"{block.name}.grasp went" in out
        assert "OUTSIDE" in out and "does not predict" in out
        assert len(ctx.range_checks) == len(blocks)
        assert not any(c.counts for c in ctx.range_checks)
        with open(os.path.join(str(tmp_path), "prediction_range.jsonl"),
                  encoding="utf-8") as f:
            record = json.loads(f.readline())
        assert record["train"] and record["verdict"] == "outside"
        # No rehearsal covers the next request: no range, no check.
        ctx.live_rehearsals.clear()
        out = _call(tools, "skills_invoke", skill=line)
        assert "Prediction check" not in out
        assert len(ctx.range_checks) == len(blocks)
        ctx.scored_features_provider = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_the_range_check_leaves_out_a_line_that_ends_the_episode(
        tmp_path: Any) -> None:
    """A real line that ends the episode stopped before the draws' line did, so
    it gets no check, and a draw that lost by a line gives no range for it."""
    env, approach, ctx = _setup(tmp_path,
                                continual_prediction_range_check=True)
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        plan = _oracle_plan_text(approach, session.observe().level.task)
        count = len(plan.splitlines())
        assert count >= 2
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        frame = session.observe().frame
        ctx.scored_features_provider = lambda: {"block": ["grasp"]}
        draws: List[List[Optional[State]]] = []
        for value in (0.5, 0.501):
            draw = frame.copy()
            for obj in draw:
                if obj.type.name == "block":
                    draw.set(obj, "grasp", value)
            draws.append([draw] * count)
        ctx.live_rehearsals.append(
            LiveRehearsal(frame,
                          plan,
                          1.0,
                          line_states=draws,
                          lost_lines=[0, None]))
        _call(tools, "skills_execute_plan", plan=plan)
        assert session.observe().state.name == "WIN"
        assert ctx.range_checks
        assert {c.verdict for c in ctx.range_checks} == {"unpredicted"}
        assert not any(
            c.line.startswith(f"line {count} ") for c in ctx.range_checks)
        ctx.scored_features_provider = None

    driver.body = body
    ContinualRun(env, approach, driver).run()


def test_the_range_check_says_when_a_real_line_lost_the_level(
        tmp_path: Any) -> None:
    """A real line that loses the level gets no reading, and the note sets the
    loss against the draws: here none of them lost by that line."""
    env, approach, ctx = _setup(tmp_path,
                                continual_prediction_range_check=True)
    utils.update_config({"continual_episode_horizon": 1})
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        plan = _oracle_plan_text(approach, session.observe().level.task)
        assert len(plan.splitlines()) >= 2
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        frame = session.observe().frame
        ctx.scored_features_provider = lambda: {"block": ["grasp"]}
        ctx.live_rehearsals.append(
            LiveRehearsal(frame,
                          plan,
                          1.0,
                          line_states=[[frame.copy()], [frame.copy()]],
                          lost_lines=[None, None]))
        out = _call(tools, "skills_execute_plan", plan=plan)
        assert session.observe().state.name == "GAME_OVER"
        assert "Prediction check: line 1 (" in out
        assert "lost the level, so it has no reading above" in out
        assert "0 of the 2 draws" in out
        assert "did not predict this loss" in out
        assert "readings ended" not in out and not ctx.range_checks
        ctx.scored_features_provider = None
        session.end_run("checked")

    driver.body = body
    ContinualRun(env, approach, driver).run()
