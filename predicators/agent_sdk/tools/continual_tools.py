"""The env, skill, learning and session tools of a continual-protocol play
session (docs/protocol/design.md, section 5.1).

The tools translate agent commands into typed requests for the run's
``InteractionExecutor`` and format its results. The driver owns physical
execution, including the inner skill-plan and primitive-policy loops.
The protocol counts, records and enforces caps. Every tool result
carries the ledger. Give-up is deferred until the conversation has saved
its notes.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, \
    List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from predicators import utils
from predicators.agent_sdk import last_try, prediction_range, training_check
from predicators.agent_sdk.first_surprise import find_surprise
from predicators.agent_sdk.plan_function import PlanRun, PlanView
from predicators.agent_sdk.predictive_check import check_prediction, \
    point_predicts
from predicators.agent_sdk.primitive_policy import primitive_action, \
    primitive_observation
from predicators.agent_sdk.rollout_probe import _grounded_steps
from predicators.agent_sdk.sketch_parsing import parse_sketch_from_text
from predicators.agent_sdk.sketch_types import SketchStep
from predicators.agent_sdk.tools.context import LiveRehearsal, StartPlay, \
    ToolContext, kept_draws_needed, unrunnable_share
from predicators.agent_sdk.tools.digests import render_options_digest
from predicators.agent_sdk.tools.python_exec import _resolve_sandbox_file
from predicators.agent_sdk.tools.results import _error_result, _text_result
from predicators.agent_sdk.tools.reward_model import PREDICTION_STARTS, \
    level_task, load_prediction_file, score_prediction
from predicators.observation_belief import atom_fractions, \
    describe_fractions, uncertain_atoms
from predicators.observation_noise import ObservationNoise
from predicators.run.conditions import DURING, END, START, Conditions, \
    condition_text
from predicators.run.episode import EpisodeOver, EpisodeState
from predicators.run.interaction import SURPRISE, UNMET_WAIT, ExecutePlan, \
    ExecuteSkill, ExecutionObserver, ExecutionProgress, ExecutionRequest, \
    GiveUp, PrimitiveAction, RequestReset, SkillExecution, \
    raw_control_disallowed
from predicators.run.recording import RGBD_DIRNAME, states_close
from predicators.settings import CFG
from predicators.structs import GroundAtom, Predicate, State, Task, _Option, \
    excluded_object_type_names, step_option_labels

if TYPE_CHECKING:  # pragma: no cover - import cycle through approaches
    from predicators.run.continual import InvocationResult, \
        ProtocolObservation, ProtocolSession

CONTINUAL_TOOL_NAMES = [
    "env_observe",
    "env_step",
    "env_reset",
    "give_up",
    "skills_list",
    "skills_invoke",
    "skills_execute_plan",
]
# The tools of continual_claim_check.
CLAIM_TOOL_NAMES = ["claims_record", "claims_resolve"]
# The tool of continual_provide_reward_model on an arm with no run_python.
REWARD_MODEL_TOOL_NAMES = ["evaluate_trajectory"]
# The tool of continual_training_play_passed_plan.
PLAY_PASSED_TOOL_NAMES = ["play_passed_plan"]
ALL_CONTINUAL_TOOL_NAMES = (CONTINUAL_TOOL_NAMES + PLAY_PASSED_TOOL_NAMES +
                            CLAIM_TOOL_NAMES + REWARD_MODEL_TOOL_NAMES)
# The tool that drives the robot below the skill library.
RAW_CONTROL_TOOL_NAMES = ("env_step", )


def play_tool_names(names: Sequence[str]) -> List[str]:
    """An agent's tool list: the given names, minus the raw-control tools where
    ``continual_raw_control_disallowed`` rules them out on every level."""
    if raw_control_disallowed():
        return [n for n in names if n not in RAW_CONTROL_TOOL_NAMES]
    return list(names)


# How many draws a refusal names with their parameter values.
_DRAWS_NAMED = 4

# How the reason of a kept plan that gave no next line opens.
NO_NEXT_LINE = "no next line"

# How a refusal opens on a reset training level.
PRACTISE_HEAD = "This training level has been reset without a win:"

GRAMMAR = (
    "One skill per line: `Skill(obj:type, ...)[p1, p2] -> {Atom(obj:type), "
    "NOT Other(obj:type)}`. Exact params in `[]` (`[]` when the skill "
    "has none); the `-> {...}` expected outcome is optional.")

CONDITION_GRAMMAR = (
    "One skill per line: `Skill(obj:type, ...)[p1, p2] start {Atom(obj:type)} "
    "during {NOT Other(obj:type)} -> {Atom(obj:type), NOT Other(obj:type)}`. "
    "Exact params in `[]` (`[]` when the skill has none); the `start {...}` "
    "and `during {...}` conditions and the `-> {...}` expected outcome are "
    "optional.")


def plan_grammar() -> str:
    """The plan line syntax an arm is told: with the start and during
    conditions where the arm's plans carry them."""
    if CFG.continual_plan_conditions_required or \
            CFG.continual_plan_conditions_strict:
        return CONDITION_GRAMMAR
    return GRAMMAR


@dataclass
class PlayState:
    """What the tools record for the arm to act on after the query."""
    pending_give_up: Optional[GiveUp] = None
    run_ended: Optional[Tuple[str, str]] = None
    charged_calls: int = 0


# ── Formatting ─────────────────────────────────────────────────────


def visible_atoms(ctx: ToolContext, frame: State) -> Set[GroundAtom]:
    """The atoms of ``frame`` under the arm's predicate vocabulary.

    Under the protocol an arm starts with no env predicate (the
    allowlist ``agent_sim_learn_kept_predicates_names`` can hand it
    some) and must not see the env's full atom set through the
    observation; the protocol's own view of the env atoms stays in the
    recording for analysis.
    """
    return utils.abstract(frame, set(ctx.predicates))


def _identities(predicates: Iterable[Predicate]) -> Set[int]:
    """The predicate objects themselves, for membership by identity.

    ``Predicate`` compares by name and argument types, so a predicate
    the arm invents under an env predicate's name would otherwise pass
    as the env's: the goal atoms would surface the moment the arm
    guessed the name (domino m3, 2026-09-05, invented ``Toppled`` and
    was shown ``Toppled(domino_1)`` from then on) and its own classifier
    would be listed as the environment's. An env predicate the allowlist
    keeps is the env's own object, so identity keeps it env-origin.
    """
    return {id(p) for p in predicates}


def _split_atoms(
    ctx: ToolContext,
    atoms: Set[GroundAtom],
    env_predicates: Optional[Iterable[Predicate]] = None
) -> Tuple[List[str], List[str]]:
    """(env-origin atoms, invented atoms) as sorted strings.

    ``env_predicates`` are the env's own predicate objects (the session
    knows them); without them the simulator env on the context is
    asked, and an arm with neither sees every atom as its own. An atom
    is the env's only when its predicate IS one of them (see
    :func:`_identities`).
    """
    if env_predicates is None:
        env = ctx.env
        env_predicates = env.predicates if env is not None else set()
    env_ids = _identities(env_predicates)
    env_origin = sorted(str(a) for a in atoms if id(a.predicate) in env_ids)
    invented = sorted(str(a) for a in atoms if id(a.predicate) not in env_ids)
    return env_origin, invented


def visible_goal(ctx: ToolContext, task: Task) -> List[str]:
    """The goal atoms the arm's vocabulary can express, as strings.

    Expressible means the goal atom's predicate object is in the arm's
    vocabulary (an env predicate the allowlist kept), never a predicate
    of the arm's own that shares the name: the goal stays its
    description until then.
    """
    own = _identities(ctx.predicates)
    return sorted(str(a) for a in task.goal if id(a.predicate) in own)


def context_status(ctx: ToolContext) -> str:
    """The ``[context]`` line: what the run's conversation holds.

    Shown next to the ledger on every tool result and in every query, so
    the agent can journal ahead of a compaction instead of after one.
    """
    if ctx.context_tokens is None:
        size = "size not reported yet"
    else:
        size = f"~{ctx.context_tokens / 1000:.0f}k tokens"
        if ctx.context_window_tokens:
            size += f" of {ctx.context_window_tokens / 1000:.0f}k"
    return (f"[context] {size}; {ctx.context_turns} turns this run; "
            f"compacted {ctx.context_compactions}x")


def _hold_over_text(ctx: ToolContext) -> str:
    """What the agent hears once the hold of its won training level has used
    its share of the run's steps."""
    share = f"{CFG.continual_training_hold_step_share:.0%}"
    if training_check.missing(ctx) is None:
        return ("[check] You have won this level and a whole plan passed: "
                "write your notes and stop, and the next level opens.")
    if training_check.shortfall(ctx) is None:
        return (
            "[check] You have won this level and a whole plan passed, but " +
            ("this is still open: " if training_check.range_shortfall(ctx) else
             "conditions of yours are still untested: ") +
            f"{training_check.untested_conditions(ctx)}. {share} of the "
            "run's steps are used, so no more real steps are possible "
            "here. Write your notes and stop, and the next level opens.")
    return ("[check] You have won this level, but no whole plan has passed "
            f"its check. {training_check.shortfall(ctx)} {share} of the run's "
            "steps are used, so no more real steps are possible here, and "
            "the next level opens once you stop. " +
            ("A test level cannot be reset, so first"
             if CFG.continual_test_losses_only else
             "A test level allows no experiment, so first") +
            " improve your model on the recordings you "
            "have, and rehearse again. Then write your notes and stop.")


def format_observation(obs: "ProtocolObservation",
                       ctx: ToolContext,
                       *,
                       with_state: bool,
                       render_path: Optional[str],
                       env_predicates: Optional[Iterable[Predicate]] = None,
                       with_goal: bool = True,
                       with_budget: bool = True) -> str:
    """The observation as text (section 5.2); ``env_predicates`` as in
    :func:`_split_atoms`. Queries can omit goal and budget fields already
    supplied by their template; tool results include them by default.
    """
    lines = []
    if obs.state is EpisodeState.GAME_OVER and not obs.ledger.resets_allowed:
        lines.append(f"[episode] GAME_OVER ({obs.reason}); this level has "
                     "no resets, so it is over and lost. Write your notes "
                     "and stop.")
    elif obs.state is EpisodeState.GAME_OVER:
        lines.append(f"[episode] GAME_OVER ({obs.reason}); only env_reset "
                     "is valid now.")
    elif obs.held:
        share = f"{CFG.continual_training_win_share:.0%}"
        if obs.state is EpisodeState.WIN:
            lines.append("[episode] WIN: only env_reset is valid now, and "
                         "only for more experiments.")
        else:
            lines.append("[episode] NOT_FINISHED")
        waits = training_check.missing(ctx)
        if waits and training_check.hold_spent(obs.ledger.run_steps,
                                               obs.ledger.step_cap):
            lines.append(_hold_over_text(ctx))
        else:
            lines.append("[check] You have won this level and the win is "
                         "recorded. The next level opens once one whole "
                         "plan, the lines you ran joined together or another "
                         "plan, wins in a rehearsal from this level's start "
                         f"on your current model: in {share} of the draws, "
                         "losing none" +
                         (", and then wins for real from this level's start. "
                          if training_check.plays_passed_plan() else ". ") +
                         (waits or "One passed: write your notes and stop."))
    elif obs.state is EpisodeState.WIN:
        lines.append("[episode] WIN: the level is won. Write your notes "
                     "and stop.")
    else:
        lines.append("[episode] NOT_FINISHED")
    spec = obs.level
    goal = visible_goal(ctx, spec.task)
    goal_text = ", ".join(goal) if goal else (
        "(not expressible in your predicates; the goal description is "
        "the goal)")
    resets_note = "" if obs.ledger.resets_allowed else ", no resets"
    lines.append(f"[level] {spec.index + 1}/{obs.ledger.levels_total} "
                 f"({spec.split} task {spec.task_idx}{resets_note})")
    if with_goal:
        lines[-1] += f"; goal atoms: {goal_text}"
    if with_goal and spec.task.goal_nl:
        lines.append(f"[goal] {spec.task.goal_nl}")
    noise = ObservationNoise.from_cfg()
    if noise.enabled and noise.declared:
        lines.append(f"[noise] {noise.summary()}")
    if obs.unproven:
        lines.append("[unproven] The last training level ended without a "
                     "whole plan that passed its check. "
                     f"{obs.unproven} So trust your model less here: "
                     "rehearse with care and keep margins. The checks of this "
                     "level are the same as ever.")
    if obs.untested:
        lines.append("[untested] The last training level ended with "
                     f"conditions of yours untested: {obs.untested}. Your "
                     "model's rules for them are guesses, so keep your plan "
                     "well away from them.")
    if obs.evaluation is not None:
        lines.append(f"[evaluation] reward {obs.evaluation.reward:.3f}, "
                     f"terminated {obs.evaluation.terminated}")
    try:
        env_origin, invented = _split_atoms(ctx, visible_atoms(ctx, obs.frame),
                                            env_predicates)
        note = ""
    except Exception as e:  # pylint: disable=broad-except
        env_origin, invented = [], []
        note = f"(atoms could not be evaluated: {e})"
    lines.append("[atoms] " + (", ".join(env_origin) or note or "(none)"))
    if invented:
        lines.append("[your predicates] " + ", ".join(invented))
    if obs.belief is not None and CFG.continual_uncertainty_decisions:
        try:
            if ctx.joint_fractions_provider is not None:
                fractions = ctx.joint_fractions_provider()
            else:
                fractions = atom_fractions(
                    obs.belief, set(ctx.predicates),
                    int(CFG.continual_belief_draws),
                    np.random.default_rng(CFG.seed +
                                          7919 * int(obs.ledger.run_steps)))
            unsure = uncertain_atoms(fractions)
        except Exception as e:  # pylint: disable=broad-except
            fractions, unsure = {}, []
            lines.append(f"[atoms under the belief] (could not be "
                         f"evaluated: {e})")
        if unsure:
            lines.append(
                "[atoms under the belief] unsure: " +
                describe_fractions(fractions, unsure) +
                " (the fraction of belief draws on which the atom holds; "
                "atoms at 0 or 1 read as listed above)")
    if with_state:
        lines.append("[objects]")
        lines.append(obs.frame.dict_str(indent=2, num_decimal_points=4))
        if (obs.belief is not None
                and (obs.belief.frames_used or obs.belief.unmoved)
                and CFG.continual_uncertainty_decisions):
            kept = (", or at its exact first pose until something may have "
                    "moved it" if obs.belief.unmoved else "")
            lines.append("[belief] each object smoothed over the frames it "
                         f"rested through{kept} (value+-spread):")
            lines.extend(belief_object_lines(obs.frame, obs.belief))
    if obs.rgbd_frame:
        lines.append(f"[rgbd] ./{RGBD_DIRNAME}/{obs.rgbd_frame}")
    if render_path:
        lines.append(f"[render] {render_path}")
    if with_budget:
        lines.append(obs.ledger.footer())
        lines.append(context_status(ctx))
    return "\n".join(lines)


def belief_object_lines(frame: State, belief: Any) -> List[str]:
    """The ``[belief]`` block's line for each object the belief smoothed,
    leaving out the types every state listing hides
    (``excluded_object_type_names``)."""
    hidden = excluded_object_type_names()
    return [
        "  " + belief.object_line(obj)
        for obj in sorted(frame, key=lambda o: o.name)
        if belief.shows(obj) and obj.type.name not in hidden
    ]


def _atoms_change_line(before: Set[GroundAtom], after: Set[GroundAtom]) -> str:
    added = sorted(str(a) for a in after - before)
    removed = sorted(str(a) for a in before - after)
    if not added and not removed:
        return "  atoms: no change"
    parts = []
    if added:
        parts.append("+" + ", +".join(added))
    if removed:
        parts.append("-" + ", -".join(removed))
    return "  atoms changed: " + "; ".join(parts)


# ── Plan parsing ───────────────────────────────────────────────────


def parse_plan_lines(
    text: str,
    ctx: ToolContext,
    task: Task,
    predicates: Optional[Set[Predicate]] = None
) -> List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]]:
    """Parse plan text into grounded options with expected outcomes.

    ``predicates`` replaces the ones the arm has now. Raises
    ``ValueError`` naming the first line that does not parse or a
    parametrised skill given no exact parameters.
    """
    steps = parse_sketch_from_text(
        text,
        task,
        predicates=set(ctx.predicates if predicates is None else predicates),
        options=set(ctx.options),
        types=set(ctx.types),
        parse_continuous_params=True,
        strict=True)
    if not steps:
        raise ValueError("no skill line parsed. " + plan_grammar())
    out = []
    for step in steps:
        dim = int(np.prod(step.option.params_space.shape))
        if step.initial_params is None:
            if dim > 0:
                raise ValueError(f"{step.option.name} takes {dim} "
                                 "parameter(s); give exact values in `[]`")
            params = np.zeros(0, dtype=np.float32)
        else:
            params = np.asarray(step.initial_params, dtype=np.float32)
            if params.shape[0] != dim:
                raise ValueError(f"{step.option.name} takes {dim} "
                                 f"parameter(s), got {params.shape[0]}")
        option = step.option.ground(list(step.objects), params)
        expected = set(step.subgoal_atoms or set())
        absent = set(step.subgoal_neg_atoms or set())
        if option.name == "Wait":
            if expected:
                option.memory["wait_target_atoms"] = set(expected)
            if absent:
                option.memory["wait_target_neg_atoms"] = set(absent)
        out.append((option, expected, absent))
    return out


def parse_plan_conditions(
        text: str,
        ctx: ToolContext,
        task: Task,
        predicates: Optional[Set[Predicate]] = None) -> List[Conditions]:
    """The start and during conditions of each line of plan text, parallel to
    :func:`parse_plan_lines`'s lines."""
    steps = parse_sketch_from_text(
        text,
        task,
        predicates=set(ctx.predicates if predicates is None else predicates),
        options=set(ctx.options),
        types=set(ctx.types),
        parse_continuous_params=True,
        strict=True)
    return [
        Conditions(frozenset(step.start_atoms or ()),
                   frozenset(step.start_neg_atoms or ()),
                   frozenset(step.during_atoms or ()),
                   frozenset(step.during_neg_atoms or ())) for step in steps
    ]


# Two plan lines name the same request when their parameters agree to
# this tolerance (a value printed to four decimals and parsed back).
_SAME_PARAM_TOL = 1e-4


def _same_line(option: _Option, wanted: _Option) -> bool:
    """Whether two parsed plan lines name the same request: the same skill on
    the same objects with the same parameters."""
    return (option.name == wanted.name
            and [o.name
                 for o in option.objects] == [o.name for o in wanted.objects]
            and option.params.shape == wanted.params.shape and np.allclose(
                option.params, wanted.params, rtol=0.0, atol=_SAME_PARAM_TOL))


def _shared_lines(
        plan: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]],
        request: List[Tuple[_Option, Set[GroundAtom],
                            Set[GroundAtom]]]) -> int:
    """How many leading lines of the parsed ``request`` the parsed ``plan``
    begins with, in order."""
    count = 0
    for (option, _, _), (wanted, _, _) in zip(plan, request):
        if not _same_line(option, wanted):
            break
        count += 1
    return count


def _motion_lines(
        parsed: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]]) -> int:
    """How many leading lines of a parsed request a rehearsal must repeat:
    every line up to its last line other than Wait.

    Wait commands no motion, so the request runs as those lines and then
    a request of Wait lines alone, which passes the rehearsal gate. A
    request of Wait lines alone needs no rehearsal (0).
    """
    for index in range(len(parsed), 0, -1):
        if parsed[index - 1][0].name != "Wait":
            return index
    return 0


def _wait_steps(
    lines: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]]
) -> Optional[int]:
    """How many steps the Wait lines in ``lines`` ask for in all; None when one
    of them names no step count."""
    total = 0
    for option, _, _ in lines:
        if option.name != "Wait":
            continue
        if not option.params.size:
            return None
        total += int(round(float(option.params[0])))
    return total


class _RehearsalMatch(NamedTuple):
    """A rehearsal that let a request through, and how many of the request's
    leading lines its plan repeated, from its line ``start`` on (0 for a
    request that begins the plan; more for one that continues it)."""
    rehearsal: LiveRehearsal
    lines: int
    start: int = 0


class _PlanCursor:
    """Where the last scored request left its rehearsal's plan: the match, and
    the run's position (level, steps, resets) when the request ended; both None
    after any other request or action."""

    def __init__(self) -> None:
        self.match: Optional[_RehearsalMatch] = None
        self.position: Optional[Tuple[int, int, int]] = None

    def clear(self) -> None:
        """Forget the place."""
        self.match = None
        self.position = None


# ── Tools ──────────────────────────────────────────────────────────


def build_continual_tools(
    ctx: ToolContext,
    session: ProtocolSession,
    state: PlayState,
    *,
    save_render: Callable[[str], Optional[str]],
    tool_names: Optional[Sequence[str]] = None,
    advice: bool = True,
) -> List[Any]:
    """The ``SdkMcpTool`` instances of a play session.

    ``save_render(tag)`` saves a render of the current state into the
    sandbox and returns its sandbox-relative path, or ``None``. The
    model tools (``run_python`` with the ``sim`` probe) are attached by
    the arm, not built here. ``advice`` False leaves the advice on when
    to call a tool out of the descriptions, for the direct agents.
    """
    # pylint: disable=import-outside-toplevel
    from claude_agent_sdk import tool

    # pylint: enable=import-outside-toplevel
    wanted = set(
        play_tool_names(
            CONTINUAL_TOOL_NAMES if tool_names is None else tool_names))

    def _ended() -> Optional[Dict[str, Any]]:
        if session.executor.busy:
            return _error_result("A policy is running; wait for its call to "
                                 "finish before issuing another environment "
                                 "command." + _footer())
        if state.run_ended is not None:
            reason, note = state.run_ended
            return _error_result(f"The run has ended ({reason}"
                                 f"{': ' + note if note else ''}). Stop.")
        return None

    def _footer() -> str:
        try:
            return ("\n\n" + session.observe().ledger.footer() + "\n" +
                    context_status(ctx))
        except EpisodeOver:
            return ""

    def _hold_over() -> Optional[Dict[str, Any]]:
        """A refusal that charges nothing once the hold of a won training
        level has used its share of the run's steps
        (``continual_training_hold_step_share``): the rest is the next
        level's."""
        if not session.level_card().held:
            return None
        ledger = session.observe().ledger
        if not training_check.hold_spent(ledger.run_steps, ledger.step_cap):
            return None
        return _error_result("Refused: " + _hold_over_text(ctx) +
                             " Nothing was charged." + _footer())

    def _gated() -> Optional[Dict[str, Any]]:
        """The arm's skill gate, when it installed one: a refusal that charges
        nothing, or None when the skill may run."""
        if ctx.skill_gate is None:
            return None
        reason = ctx.skill_gate()
        if reason is None:
            return None
        return _error_result(reason + " Nothing was charged." + _footer())

    def _practising() -> bool:
        """Whether the level is a reset training level under
        ``continual_practise_after_reset``."""
        return ctx.practise_gate is not None and ctx.practise_gate()

    def _raw_gated() -> Optional[Dict[str, Any]]:
        """Raw control on a reset training level waits for the model too, so it
        is no way around the skill gate."""
        return _gated() if _practising() else None

    def _matching_rehearsal(
        parsed: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]]
    ) -> Optional[_RehearsalMatch]:
        """The newest rehearsal on the joint belief from the current
        observation whose plan begins with the request's lines up to its last
        line other than Wait (its first line, for a request of Wait lines
        alone), if any."""
        if not ctx.live_rehearsals:
            return None
        needed = max(_motion_lines(parsed), 1)
        # The live frame: a skill step does not refresh
        # ctx.current_observation, so that copy can be a step behind. The
        # comparison reads the observed features only, never the memory a
        # model infers.
        current = session.observe().frame
        for rehearsal in reversed(ctx.live_rehearsals):
            if not states_close(rehearsal.observation, current):
                continue
            try:
                rehearsed = parse_plan_lines(rehearsal.plan_text, ctx,
                                             _level_task())
            except ValueError:
                continue
            shared = _shared_lines(rehearsed, parsed)
            if shared >= needed:
                return _RehearsalMatch(rehearsal, shared)
        return None

    plan_cursor = _PlanCursor()

    def _position() -> Tuple[int, int, int]:
        ledger = session.observe().ledger
        return (ledger.level_index, ledger.run_steps, ledger.run_resets)

    def _continuing_rehearsal(
        parsed: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]]
    ) -> Optional[_RehearsalMatch]:
        """The rehearsal whose plan the request continues: the last scored
        request ran its lines up to here, nothing has run since, and the
        request repeats its next lines (a Wait that lets a released body
        settle, say).

        The request is then scored against that rehearsal's draws at the
        line it reaches, as if the plan had run as one request.
        """
        previous = plan_cursor.match
        if previous is None or plan_cursor.position is None:
            return None
        try:
            if _position() != plan_cursor.position:
                return None
            rehearsed = parse_plan_lines(previous.rehearsal.plan_text, ctx,
                                         _level_task())
        except (EpisodeOver, ValueError):
            return None
        start = previous.start + previous.lines
        shared = _shared_lines(rehearsed[start:], parsed)
        if shared < max(_motion_lines(parsed), 1):
            return None
        return _RehearsalMatch(previous.rehearsal, shared, start)

    def _advance_cursor(match: Optional[_RehearsalMatch], num_lines: int,
                        progress: ExecutionProgress) -> None:
        """Keep the request's place in its rehearsal's plan when the rehearsal
        repeated all of it and all of it ran; else forget it."""
        plan_cursor.clear()
        if match is None or match.lines != num_lines or \
                len(progress.skills) != num_lines or \
                any(skill.result.status != "succeeded"
                    for skill in progress.skills):
            return
        try:
            plan_cursor.position = _position()
        except EpisodeOver:
            return
        plan_cursor.match = match

    def _unrehearsed(
            parsed: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]],
            match: Optional[_RehearsalMatch]) -> Optional[Dict[str, Any]]:
        """The arm's rehearsal gate, when it installed one and it applies now:
        a refusal that charges nothing, unless a rehearsal on the joint belief
        from the current observation began with the request's lines up to its
        last line other than Wait (``match``).

        A request of Wait lines alone commands no motion and passes.
        Under ``continual_training_ready_gate`` a training level asks
        for the same once the model can rehearse
        (``training_rehearsal_gate``).
        """
        if _motion_lines(parsed) == 0 or match is not None:
            return None
        if _practising():
            head = PRACTISE_HEAD
        elif ctx.rehearsal_gate is not None and ctx.rehearsal_gate():
            head = "Test level:"
        elif (ctx.training_rehearsal_gate is not None
              and ctx.training_rehearsal_gate()):
            # A win here ends the level, so the plan that may win is
            # rehearsed first: _unready then sees its share of wins.
            head = "Training level:"
        else:
            return None
        return _error_result(
            f"{head} rehearse "
            "this on the joint belief first. In "
            "run_python, print(sim.reset(current=True).run(plan)) with a "
            "plan whose first lines are this request, best followed by the "
            "rest of your plan: a rehearsal on the joint draws from the "
            "current observation lets the request through, and its P-hat is "
            "yours to weigh. A request of Wait lines alone needs none, and "
            "the Wait lines that end a request need not match the rehearsed "
            "plan's; runs at the point estimate (draws=0) and runs from "
            "staged states do not count. Nothing was charged." + _footer())

    def _unready(parsed: List[Tuple[_Option, Set[GroundAtom],
                                    Set[GroundAtom]]],
                 match: Optional[_RehearsalMatch]) -> Optional[Dict[str, Any]]:
        """Under ``continual_training_ready_gate``, on a training level: a
        refusal that charges nothing when the request's rehearsed plan wins in
        some draws and in too few of them.

        A plan no draw wins is an experiment and passes. So does a
        request of Wait lines alone, and any plan once the run has used
        ``continual_training_ready_step_share`` of its steps.
        """
        if (not CFG.continual_training_ready_gate or match is None
                or _motion_lines(parsed) == 0):
            return None
        try:
            obs = session.observe()
        except EpisodeOver:
            return None
        if obs.held:
            # The level is won: another win ends nothing.
            return None
        ledger = obs.ledger
        spent = float(CFG.continual_training_ready_step_share)
        if obs.level.split != "train" or \
                ledger.run_steps >= spent * ledger.step_cap:
            return None
        wins = match.rehearsal.wins
        won, draws = sum(bool(win) for win in wins), len(wins)
        share = float(CFG.continual_training_win_share)
        if won == 0 or won >= share * draws - 1e-9:
            return None
        ends = "" if CFG.continual_training_learn_prompt else (
            f"After {spent:.0%} of the run's steps ({ledger.run_steps} of "
            f"{ledger.step_cap} so far) any plan passes. ")
        return _error_result(
            f"Training level: this plan wins in {won} of the {draws} draws "
            f"of its rehearsal, fewer than {share:.0%}. A win ends this "
            "level, and a test level " +
            ("cannot be reset" if CFG.
             continual_test_losses_only else "allows no experiment") +
            ": the model you "
            "take there must already predict your plans. The draws that "
            "do not win are worlds your data still allow. Read what "
            "separates them from the others, then run an experiment that "
            "tells them apart (a plan that no draw wins passes), update "
            "the model, and rehearse the winning plan again. If the model is "
            "wrong in those draws, repair it. " + ends + "Draws "
            "that did not win: " +
            _draw_names(match.rehearsal,
                        [draw for draw, win in enumerate(wins) if not win]) +
            ". Nothing was charged." + _footer())

    def _risky(parsed: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]],
               match: Optional[_RehearsalMatch]) -> Optional[Dict[str, Any]]:
        """Under ``continual_rehearsal_game_over_gate``, while the rehearsal
        gate applies: a refusal that charges nothing when more than that share
        of the matching rehearsal's scored draws end the episode in GAME_OVER
        during the request's lines or the Wait lines that directly follow them
        in the rehearsed plan, where the scene moves on its own, or, with the
        draws whose scene was still moving when those lines ended, could.

        Those Wait lines must cover the request's own: a request that
        waits longer than its rehearsal did is refused, since the draws
        say nothing about the steps beyond. A request of Wait lines
        alone commands no motion and passes: what it waits through is
        already under way.
        """
        limit = float(CFG.continual_rehearsal_game_over_gate)
        if (limit <= 0.0 or match is None or ctx.rehearsal_gate is None
                or not ctx.rehearsal_gate()):
            return None
        motion = _motion_lines(parsed)
        if motion == 0:
            return None
        rehearsal = match.rehearsal
        try:
            rehearsed = parse_plan_lines(rehearsal.plan_text, ctx,
                                         _level_task())
        except ValueError:
            rehearsed = []
        horizon = motion
        while (horizon < len(rehearsed)
               and rehearsed[horizon][0].name == "Wait"):
            horizon += 1
        asked = _wait_steps(parsed[motion:])
        covered = _wait_steps(rehearsed[motion:horizon])
        if asked is not None and covered is not None and asked > covered:
            return _error_result(
                f"Test level: this request waits {asked} steps after its "
                f"last motion line, and the rehearsal that let it through "
                f"waited {covered}; its draws say nothing about the steps "
                "beyond, where a GAME_OVER can still come. Rehearse the plan "
                "with at least that much Wait after that line. Nothing was "
                "charged." + _footer())
        count = len(rehearsal.lost_lines)
        flags = rehearsal.scored or [True] * count
        moving = rehearsal.moving_lines or [[]] * count
        draws = lost = unsettled = 0
        for line, done, moved in zip(rehearsal.lost_lines, flags, moving):
            if not done:
                continue
            draws += 1
            if line is not None and line < horizon:
                lost += 1
            elif horizon - 1 in moved:
                unsettled += 1
        if not draws:
            return None
        if lost > limit * draws:
            return _error_result(
                f"Test level: {lost} of the {draws} scored draws of the "
                "rehearsal that let this request through end the episode in "
                "GAME_OVER during it or the Wait lines that follow it, more "
                f"than the {limit:.0%} of draws a test-level step may risk; a "
                "GAME_OVER ends a test level. Rehearse a step whose draws "
                "avoid it, or, if your model is wrong there, repair it and "
                "rehearse again. Nothing was charged." + _footer())
        if lost + unsettled > limit * draws:
            return _error_result(
                f"Test level: in {unsettled} of the {draws} scored draws of "
                "the rehearsal that let this request through, the scene was "
                "still moving when the Wait lines after it ended, so they do "
                "not show how it ends; with the "
                f"{lost} lost in it, more than the {limit:.0%} of draws a "
                "test-level step may risk could still end in GAME_OVER, and "
                "what happens until the scene rests follows from this request. "
                "Rehearse it with more Wait after it, until the scene rests. "
                "Nothing was charged." + _footer())
        return None

    def _scene_moving() -> bool:
        """Whether the belief sees a body moving (the velocities
        ``observation_belief.with_motion`` records)."""
        sim_state = getattr(session.observe().frame, "simulator_state", None)
        if not isinstance(sim_state, dict):
            return False
        velocities = sim_state.get("body_velocities")
        return isinstance(velocities, dict) and any(
            any(linear) for linear, _ in velocities.values())

    def _only_the_load_moves() -> bool:
        """Under ``continual_rehearsal_still_carried``: whether every body the
        belief sees moving moves as one piece with the object in the hand
        (``BeliefFrame.carried``).

        Such a load does not come to rest while it is held.
        """
        if not CFG.continual_rehearsal_still_carried:
            return False
        observation = session.observe()
        belief = observation.belief
        sim_state = getattr(observation.frame, "simulator_state", None)
        if belief is None or not isinstance(sim_state, dict):
            return False
        velocities = sim_state.get("body_velocities")
        if not isinstance(velocities, dict):
            return False
        moving = {
            name
            for name, (linear, _) in velocities.items() if any(linear)
        }
        return bool(moving) and moving <= belief.carried

    def _scored_lost_lines(rehearsal: LiveRehearsal) -> List[Optional[int]]:
        """The lost line of each draw of ``rehearsal`` that the task's
        evaluator scored."""
        flags = rehearsal.scored or [True] * len(rehearsal.lost_lines)
        return [line for line, was in zip(rehearsal.lost_lines, flags) if was]

    def _lost_draws(match: _RehearsalMatch) -> int:
        """The draws of the match's rehearsal, the added ones too, lost at its
        next line or later."""
        return _lost_from(match.rehearsal.lost_lines, match) + _lost_from(
            match.rehearsal.added_lost_lines, match)

    def _lost_from(lines: Sequence[Optional[int]],
                   match: _RehearsalMatch) -> int:
        return sum(line is not None and line >= match.start for line in lines)

    def _waiting_rehearsal() -> Optional[LiveRehearsal]:
        """The newest rehearsal of Wait lines alone from the current
        observation, or None without one."""
        current = session.observe().frame
        for rehearsal in reversed(ctx.live_rehearsals):
            if not states_close(rehearsal.observation, current):
                continue
            try:
                rehearsed = parse_plan_lines(rehearsal.plan_text, ctx,
                                             _level_task())
            except ValueError:
                continue
            if rehearsed and _motion_lines(rehearsed) == 0:
                return rehearsal
        return None

    def _lost_waiting() -> Optional[int]:
        """The lost draws of that rehearsal, or None without one."""
        rehearsal = _waiting_rehearsal()
        if rehearsal is None:
            return None
        return sum(line is not None for line in rehearsal.lost_lines +
                   rehearsal.added_lost_lines)

    def _safer_than_waiting(match: Optional[_RehearsalMatch]) -> bool:
        """Whether the scene moves and the request loses fewer draws than doing
        nothing: then acting is the safer choice."""
        waiting = _lost_waiting()
        return (match is not None and waiting is not None and _scene_moving()
                and _lost_draws(match) < waiting)

    def _could_lose(rehearsal: LiveRehearsal) -> List[int]:
        """The draws whose rehearsal leaves open whether they lose the level:
        neither won nor lost, and with a body still moving where they ended.

        A draw that ran every line of a plan whose closing Wait lines
        ask for ``continual_rehearsal_still_wait`` steps counts as
        shown, for a scene that never rests.
        """
        try:
            rehearsed = parse_plan_lines(rehearsal.plan_text, ctx,
                                         _level_task())
        except ValueError:
            rehearsed = []
        waited = _wait_steps(rehearsed[_motion_lines(rehearsed):]) or 0
        long_wait = (waited >= CFG.continual_rehearsal_still_wait
                     and not rehearsal.open_ended)
        unknown = []
        for draw, won in enumerate(rehearsal.wins):
            if won or rehearsal.lost_lines[draw] is not None:
                continue
            ran = (rehearsal.lines_run[draw]
                   if draw < len(rehearsal.lines_run) else [])
            scored = (draw < len(rehearsal.scored) and rehearsal.scored[draw])
            if scored and ran and (
                    ran[-1] not in rehearsal.moving_lines[draw] or
                (long_wait and ran[-1] == len(rehearsed) - 1)):
                continue
            unknown.append(draw)
        return unknown

    def _wins_more_than_waiting(match: Optional[_RehearsalMatch]) -> bool:
        """Under ``continual_moving_start_more_wins``, whether the request's
        rehearsal wins in a larger share of draws than Wait lines alone do from
        the current observation, by the newest rehearsal of them that shows how
        each draw ends."""
        if not CFG.continual_moving_start_more_wins or match is None:
            return False
        waiting = _waiting_rehearsal()
        if waiting is None or not waiting.wins or _could_lose(waiting):
            return False
        wins = match.rehearsal.wins
        return bool(wins) and (sum(wins) / len(wins) >
                               sum(waiting.wins) / len(waiting.wins))

    def _unsafe_plan(
            parsed: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]],
            match: Optional[_RehearsalMatch]) -> Optional[Dict[str, Any]]:
        """Under ``continual_rehearsal_safe_plan``, while the rehearsal gate
        applies: a refusal that charges nothing when a draw of the request's
        rehearsal ends the episode in GAME_OVER at any later line of its plan.

        A request of Wait lines alone commands no motion and passes.
        """
        if (not CFG.continual_rehearsal_safe_plan or match is None
                or ctx.rehearsal_gate is None or not ctx.rehearsal_gate()
                or _motion_lines(parsed) == 0):
            return None
        lost = _lost_draws(match)
        if lost == 0 or _safer_than_waiting(match):
            return None
        rehearsal = match.rehearsal
        trying = _trying()
        if trying and (CFG.continual_last_try_any_plan
                       or sum(rehearsal.wins) > lost):
            # Not to act loses the level for certain.
            return None
        total = len(rehearsal.lost_lines) + len(rehearsal.added_lost_lines)
        head = (f"Test level: {lost} of the {total} "
                "draws of this plan's rehearsal end the episode in GAME_OVER, "
                "and a GAME_OVER ends a test level. ")
        added = _lost_from(rehearsal.added_lost_lines, match)
        if added:
            head += (f"{added} of them ran at values that your declared "
                     "ranges no longer hold and the recordings still allow "
                     "(the rehearsal's note names them). ")
        if trying:
            head += ("In your last try a plan passes when more of its draws "
                     f"win than lose, and {sum(rehearsal.wins)} of them win. ")
        if ctx.supplied_simulator:
            # The draws differ in their start state and planner seed alone.
            return _error_result(
                head + "A lost draw is a start the observations still allow. "
                "Find a plan no draw loses, or settle what separates the "
                "lost draws: frames of the scene at rest narrow where its "
                "bodies are. While the scene moves, a plan that loses fewer "
                "draws than a rehearsal of Wait lines alone passes. Nothing "
                "was charged." + _footer())
        return _error_result(
            head + "A lost draw is a world the "
            "data still allow. Find a plan no draw loses, or settle what "
            "separates the lost draws: repair the model if it is wrong "
            "there, or collect data that rules their parameters out. While "
            "the scene moves, a plan that loses fewer draws than a rehearsal "
            "of Wait lines alone passes. Nothing was charged." + _footer())

    def _unrunnable(
            parsed: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]],
            match: Optional[_RehearsalMatch]) -> Optional[Dict[str, Any]]:
        """Under ``continual_rehearsal_runnable_plan``, while the rehearsal
        gate applies: a refusal that charges nothing when a failed skill
        stopped more than half of the draws of the request's rehearsal at its
        next line or later, so the model did not run the plan.

        A request of Wait lines alone commands no motion and passes. So
        does a request whose own rehearsal ends before the failing line:
        the lines the model can run stay open.
        """
        if (not CFG.continual_rehearsal_runnable_plan or match is None
                or ctx.rehearsal_gate is None or not ctx.rehearsal_gate()
                or _motion_lines(parsed) == 0):
            return None
        rehearsal = match.rehearsal
        stopped = [(line, why) for line, why in zip(
            rehearsal.failed_lines, rehearsal.failures or [None] *
            len(rehearsal.failed_lines))
                   if line is not None and line >= match.start]
        draws = len(rehearsal.failed_lines)
        if not unrunnable_share(len(stopped), draws):
            return None
        line, why = stopped[0]
        return _error_result(
            f"Test level: the model cannot run this plan. A failed skill "
            f"stopped {len(stopped)} of the {draws} draws of its rehearsal "
            f"(the first at plan line {line + 1}: {why}), so the rehearsal "
            "does not show what the plan does, and its P-hat is not a "
            "prediction. This is a different result from a plan that runs "
            "and no draw wins. Find out why the skill fails in the model: "
            "run the lines before it with sim.run(plan, draws=0) and read "
            "where the model puts each body, and what it holds attached, "
            "against the observation. If the model is wrong there, repair "
            "it and rehearse again. If the real skill would fail in the "
            "same way, change the plan. A request of the lines the model "
            "can run, rehearsed on their own, passes. Nothing was charged." +
            _footer())

    def _trying() -> bool:
        """Whether the agent plays its last try on the level in progress
        (``continual_last_try_by_agent``)."""
        record = session.level_card().last_try
        return (bool(CFG.continual_last_try_by_agent) and record is not None
                and record.get("by") == "agent"
                and record.get("end") == "started")

    still_refused: Dict[str, int] = {}

    def _moving_start(
        parsed: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]],
        match: Optional[_RehearsalMatch],
        continuing: Optional[_RehearsalMatch],
    ) -> Optional[Dict[str, Any]]:
        """Under ``continual_rehearsal_still_start``, while the rehearsal gate
        applies: a refusal that charges nothing when a request starts a new
        plan while the belief sees a body moving.

        A request of Wait lines alone commands no motion and passes.
        """
        if (not CFG.continual_rehearsal_still_start
                or ctx.rehearsal_gate is None or not ctx.rehearsal_gate()
                or _motion_lines(parsed) == 0):
            return None
        if not _scene_moving():
            still_refused.clear()
            return None
        if continuing is not None or _safer_than_waiting(match) or \
                _wins_more_than_waiting(match):
            return None
        if _only_the_load_moves():
            return None
        steps = session.observe().ledger.run_steps
        first = still_refused.setdefault("first", steps)
        waited = steps - first
        if waited >= CFG.continual_rehearsal_still_wait:
            return None
        return _error_result(
            "Test level: a body is moving, so this new plan would start from "
            "a speed estimated from noisy frames. Send Wait lines until the "
            "scene rests, and rehearse the whole plan from rest. If waiting "
            "itself is the danger, " +
            ("or loses the chance to win, " if CFG.
             continual_moving_start_more_wins else "") +
            "rehearse Wait lines alone from here" +
            (", until the scene rests or for "
             f"{CFG.continual_rehearsal_still_wait} steps: a plan that loses "
             "fewer draws than they do, or wins more, passes. After " if CFG.
             continual_moving_start_more_wins else
             ": a plan that loses fewer draws than they do passes. After ") +
            f"{CFG.continual_rehearsal_still_wait} steps from this first "
            f"refusal ({waited} so far), any plan passes, for a scene that "
            "never rests. Nothing was charged." + _footer())

    def _unseen_notes(
            match: Optional[_RehearsalMatch]) -> Optional[Dict[str, Any]]:
        """Under ``continual_rehearsal_notes_gate``, while the rehearsal gate
        applies: a refusal that charges nothing when the rehearsal that let
        the request through ended with notes no output given to the agent
        has shown in full.

        The refusal shows them, so the request sent again runs.
        """
        practising = _practising()
        if (not CFG.continual_rehearsal_notes_gate or match is None
                or (not practising and
                    (ctx.rehearsal_gate is None or not ctx.rehearsal_gate()))):
            return None
        rehearsal = match.rehearsal
        unseen = [n for n in rehearsal.notes if n not in ctx.shown_notes]
        if not unseen:
            return None
        ctx.shown_notes.update(unseen)
        notes = "\n".join(f"NOTE: {note}" for note in unseen)
        return _error_result(
            f"{PRACTISE_HEAD if practising else 'Test level:'} the "
            "rehearsal that let this request through "
            f"(P-hat {rehearsal.p_hat:.2f}) ended with notes no output of "
            f"yours has shown:\n{notes}\nWeigh them before this step; send "
            "the request again to run it. Nothing was charged." + _footer())

    def _unclaimed(
            parsed: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]],
            match: Optional[_RehearsalMatch]) -> Optional[Dict[str, Any]]:
        """Under ``continual_claim_check``: a refusal that charges nothing when
        a record of the belief behind this request is due.

        A request of Wait lines alone commands no motion and passes.
        """
        check = ctx.claim_check
        if check is None or _motion_lines(parsed) == 0:
            return None
        obs = session.observe()
        p_hat = None if match is None else match.rehearsal.p_hat
        trigger = check.due(obs.level.split, obs.ledger.level_index,
                            obs.ledger.level_resets, p_hat)
        if trigger is not None:
            scored = [] if match is None else _scored_lost_lines(
                match.rehearsal)
            return _error_result(
                check.refusal(trigger,
                              obs.ledger.level_resets,
                              p_hat,
                              lost=sum(line is not None for line in scored),
                              scored=len(scored)) + " Nothing was charged." +
                _footer())
        # A test level has no resets, so a step there comes after the
        # experiment; a training level's experiment is itself a step.
        if obs.level.split == "test" and check.open_ids():
            return _error_result(
                "Claim check: call claims_resolve for the open records "
                f"before a step on a test level: {check.open_ids()}. Nothing "
                "was charged." + _footer())
        return None

    def _kept(rehearsal: LiveRehearsal,
              line: int,
              kind: str,
              text: Optional[str] = None) -> bool:
        """Whether ``rehearsal`` read a condition of ``kind`` on its plan line
        ``line`` (the one with ``text``, or any) in two draws or more and none
        broke it."""
        if _strict():
            # Enough of all draws: one that did not reach the line failed.
            total = len(rehearsal.draw_conditions)
            return any(key[0] == line and key[1] == kind and (
                text is None or key[2] == text) and total > 0
                       and held >= kept_draws_needed(total)
                       for key, (held, _) in rehearsal.conditions.items())
        return any(key[0] == line and key[1] == kind and (
            text is None or key[2] == text) and held == ran and ran >= 2
                   for key, (held, ran) in rehearsal.conditions.items())

    def _enforced(
        conditions: List[Conditions], match: Optional[_RehearsalMatch]
    ) -> Tuple[List[Conditions], List[str]]:
        """The request's conditions less the start and during conditions a draw
        of its rehearsal broke, and a line of text for each one left out."""
        if match is None or _strict():
            # Strict: where the rules apply, a request with a condition too
            # few draws kept was refused, so every condition that reaches here
            # is enforced.
            return conditions, []
        table = match.rehearsal.conditions
        kept: List[Conditions] = []
        notes: List[str] = []
        for index, line in enumerate(conditions):
            for kind in (START, DURING):
                broken = []
                for text in line.texts(kind):
                    held, ran = table.get((match.start + index, kind, text),
                                          (0, 0))
                    if held < ran:
                        broken.append(text)
                        notes.append(
                            f"line {index + 1} {kind} {{{text}}} was not "
                            f"enforced: it held in {held} of {ran} draws of "
                            "the plan's own rehearsal")
                line = line.without(kind, broken)
            kept.append(line)
        return kept, notes

    def _strict() -> bool:
        return bool(CFG.continual_plan_conditions_strict)

    def _draw_names(rehearsal: LiveRehearsal, draws: List[int]) -> str:
        """The draws ``draws`` of ``rehearsal`` by number, each with its
        parameter values, so a refusal says which worlds it is about."""
        shown = []
        for draw in draws[:_DRAWS_NAMED]:
            params = (rehearsal.draw_params[draw]
                      if draw < len(rehearsal.draw_params) else None)
            values = ", ".join(
                f"{name}={value:.4g}"
                for name, value in sorted((params or {}).items()))
            shown.append(f"draw {draw + 1}" +
                         (f" ({values})" if values else ""))
        more = len(draws) - len(shown)
        return "; ".join(shown) + (f"; and {more} more" if more > 0 else "")

    def _request_keys(parsed: List[Tuple[_Option, Set[GroundAtom],
                                         Set[GroundAtom]]],
                      own: List[Conditions],
                      start: int) -> List[Tuple[int, str, str]]:
        """Every condition the request carries, as its rehearsal keys it:

        ``(plan line, kind, text)``.
        """
        keys: List[Tuple[int, str, str]] = []
        for index, ((_, expected, absent), line) in enumerate(zip(parsed,
                                                                  own)):
            for kind in (START, DURING):
                keys.extend(
                    (start + index, kind, text) for text in line.texts(kind))
            keys.extend((start + index, END, condition_text(atom, False))
                        for atom in sorted(expected, key=str))
            keys.extend((start + index, END, condition_text(atom, True))
                        for atom in sorted(absent, key=str))
        return keys

    def _outcome_was_true(parsed: List[Tuple[_Option, Set[GroundAtom],
                                             Set[GroundAtom]]],
                          match: _RehearsalMatch) -> bool:
        """Whether the expected outcome of the request's last motion line
        already holds, in every draw that shows it, before the request's first
        line runs; False when no state shows it."""
        _, expected, absent = parsed[_motion_lines(parsed) - 1]
        rehearsal = match.rehearsal
        if match.start == 0:
            before: List[Optional[State]] = [rehearsal.observation]
        else:
            before = [
                states[match.start - 1] for states in rehearsal.line_states
                if len(states) >= match.start
            ]
        read = 0
        for frame in before:
            if frame is None:
                continue
            try:
                if not (all(atom.holds(frame) for atom in expected)
                        and not any(atom.holds(frame) for atom in absent)):
                    return False
            except Exception:  # pylint: disable=broad-except
                # A predicate that reads what this state lacks says nothing.
                continue
            read += 1
        return read > 0

    def _strict_conditions(parsed: List[Tuple[_Option, Set[GroundAtom],
                                              Set[GroundAtom]]],
                           match: Optional[_RehearsalMatch],
                           text: str) -> Optional[Dict[str, Any]]:
        """Under ``continual_plan_conditions_strict``, on a test level and,
        unless ``continual_strict_conditions_test_only``, on a reset training
        level: a refusal that charges nothing unless the request carries
        conditions that its rehearsal supports.

        Four checks, in order, each on the draws of the rehearsal that
        let the request through. (1) The last motion line carries an
        expected outcome, and each motion line a during-condition. (2)
        Each condition of the request holds in enough of all draws. (3)
        Enough of the draws that reach the expected outcome go on to win
        the rehearsed plan. (4) A draw that fails during the request
        breaks one of its conditions; with no such draw, the expected
        outcome must not hold already before the request.

        Under ``continual_test_losses_only`` a test level asks for less.
        In place of (3), no draw may leave open whether it loses
        (:func:`_could_lose`), and in (4) a missed goal is no failure.
        :func:`_unsafe_plan` refuses the lost draws themselves.

        A request of Wait lines alone commands no motion and passes.
        """
        motion = _motion_lines(parsed)
        practising = (_practising()
                      and not CFG.continual_strict_conditions_test_only)
        if (match is None or motion == 0
                or not (practising or (ctx.rehearsal_gate is not None
                                       and ctx.rehearsal_gate()))):
            return None
        head = PRACTISE_HEAD if practising else "Test level:"
        rehearsal = match.rehearsal
        own = parse_plan_conditions(text, ctx, _level_task())
        # (1) What the request must carry.
        missing = [
            f"line {index + 1} has no `during {{...}}`"
            for index in range(motion)
            if parsed[index][0].name != "Wait" and not own[index].texts(DURING)
        ]
        every = bool(CFG.continual_complete_outcomes)
        missing.extend(f"line {index + 1} has no expected outcome `-> {{...}}`"
                       for index in range(0 if every else motion - 1, motion)
                       if parsed[index][0].name != "Wait"
                       and not parsed[index][1] and not parsed[index][2])
        if missing:
            where = ("an expected outcome on each motion line" if every else
                     "an expected outcome on its last motion line")
            return _error_result(
                f"{head} a motion request carries a during-condition on each "
                f"motion line and {where}: {'; '.join(missing)}. The "
                "during-condition says what must stay true while the skill "
                "runs, and the real skill stops when it fails; the expected "
                f"outcome says what the {'line' if every else 'request'} must "
                "leave true for the rest of your plan. Write them in the plan "
                "you rehearse and in the request. Nothing was charged." +
                _footer())
        if CFG.continual_last_try_any_plan and _trying():
            # The rules below read what the rehearsal says of the plan, and
            # in the last try a rehearsal that loses stops no plan.
            return None
        # (2) Each condition holds in enough of all draws.
        total = len(rehearsal.draw_conditions)
        need = kept_draws_needed(total)
        keys = _request_keys(parsed, own, match.start)
        # On a test level a complete outcome may miss in some draws: the real
        # plan stops where it does. It must still be a rehearsed one, or it
        # would count below as broken in every failing draw.
        loose = bool(CFG.continual_complete_outcomes) and not practising
        weak = []
        for key in keys:
            if loose and key[1] == END and any(
                    key in held for held in rehearsal.draw_conditions):
                continue
            failed = [
                draw for draw, held in enumerate(rehearsal.draw_conditions)
                if not held.get(key, False)
            ]
            if total - len(failed) < need or total == 0:
                line, kind, what = key
                weak.append(
                    f"line {line - match.start + 1} "
                    f"{'-> ' if kind == END else kind + ' '}{{{what}}} held "
                    f"in {total - len(failed)} of {total} draws; it failed "
                    "or its line did not run in "
                    f"{_draw_names(rehearsal, failed)}")
        if weak:
            return _error_result(
                f"{head} a condition of this request holds in fewer than "
                f"{need} of the {total} draws of its rehearsal "
                f"({CFG.continual_condition_kept_share:.0%}), so the model "
                "does not expect it:\n  " + "\n  ".join(weak) +
                "\nA condition the rehearsed plan does not carry counts as "
                "held in no draw. The cause is the plan, the model, or the "
                "condition: read what differs in the named draws. Change the "
                "plan so the step works in them, repair the model if they "
                "are not real, or collect data that rules their parameters "
                "out. Do not weaken the condition until it says nothing. "
                "Nothing was charged." + _footer())
        # (3) The expected outcome leads to a win.
        last = match.start + motion - 1
        outcome = [key for key in keys if key[0] == last and key[1] == END]
        reached = [
            draw for draw, held in enumerate(rehearsal.draw_conditions) if all(
                held.get(key, False) for key in outcome)
        ]
        if loose:
            # Few draws may reach a loose outcome, so the wins are counted
            # over all of them.
            reached = list(range(total))
        won = [
            draw for draw in reached
            if draw < len(rehearsal.wins) and rehearsal.wins[draw]
        ]
        share = float(CFG.continual_rehearsal_win_share)
        losses_only = CFG.continual_test_losses_only and not practising
        if len(won) < share * len(reached) - 1e-9 and losses_only:
            unknown = [] if _trying() else _could_lose(rehearsal)
            if unknown:
                return _error_result(
                    f"{head} {len(unknown)} of the {total} draws of this "
                    "request's rehearsal end neither won nor lost, with a "
                    "body still moving, so they do not show whether this "
                    "request can lose the level. Rehearse the request "
                    "followed by Wait lines until the scene rests, or by "
                    f"{CFG.continual_rehearsal_still_wait} steps of Wait for "
                    "a scene that never rests. It passes when no draw is "
                    "lost, however few win. Draws still moving: "
                    f"{_draw_names(rehearsal, unknown)}. Nothing was "
                    "charged." + _footer())
        elif len(won) < share * len(reached) - 1e-9:
            stuck = [draw for draw in reached if draw not in won]
            branches = (
                " If the right ending depends on what you would see after "
                "this request, rehearse a plan function that takes each "
                "ending where the observation calls for it."
                if CFG.continual_plan_function else "")
            return _error_result(
                f"{head} of the {len(reached)} draws that reach this "
                f"request's expected outcome, {len(won)} go on to win the "
                f"rehearsed plan, fewer than {share:.0%}. The request is "
                "either a part of a plan whose rest the rehearsal did not "
                "run, or its expected outcome is too loose to lead to the "
                "goal. Rehearse the request followed by the rest of your "
                "plan, up to the goal; if the rest then fails, tighten the "
                "expected outcome to what the rest needs, or change the "
                f"plan.{branches} Draws that reached the outcome and did not "
                "win: "
                f"{_draw_names(rehearsal, stuck)}. Nothing was charged." +
                _footer())
        # (4) The conditions tell a failing draw from the others.
        try:
            rehearsed = parse_plan_lines(rehearsal.plan_text, ctx,
                                         _level_task())
        except ValueError:
            rehearsed = []
        end = match.start + len(parsed)
        # A plan function's draws go on after the lines they share, so a
        # request of those lines is a part of the plan.
        whole = (_motion_lines(rehearsed) <= end and not rehearsal.open_ended)
        bad, inside_draws = [], []
        for draw in range(total):
            lost = (rehearsal.lost_lines[draw]
                    if draw < len(rehearsal.lost_lines) else None)
            failed_at = (rehearsal.failed_lines[draw]
                         if draw < len(rehearsal.failed_lines) else None)
            inside = any(line is not None and match.start <= line < end
                         for line in (lost, failed_at))
            missed = whole and not (draw < len(rehearsal.wins)
                                    and rehearsal.wins[draw])
            if inside or missed:
                bad.append(draw)
            if inside:
                inside_draws.append(draw)
        caught = [
            draw for draw in bad
            if not all(rehearsal.draw_conditions[draw].get(key, False)
                       for key in keys)
        ]
        if losses_only and not caught:
            # A missed goal alone is no failure: the level goes on.
            bad = inside_draws
        if bad and not caught:
            return _error_result(
                f"{head} {len(bad)} draws of this request's rehearsal fail "
                "during it, and every condition of the request holds in each "
                "of them, so the conditions would not show the failure in "
                "the real step. Give a line a condition that is false in a "
                "failing draw at or before its failure, and true in the "
                f"others. Failing draws: {_draw_names(rehearsal, bad)}. "
                "Nothing was charged." + _footer())
        if not bad and _outcome_was_true(parsed, match):
            return _error_result(
                f"{head} the expected outcome on line {motion} already holds "
                "before the request runs, so it says nothing about what the "
                "request does. Write what the request changes. Nothing was "
                "charged." + _footer())
        return None

    def _unconditioned(parsed: List[Tuple[_Option, Set[GroundAtom],
                                          Set[GroundAtom]]],
                       match: Optional[_RehearsalMatch],
                       text: str = "") -> Optional[Dict[str, Any]]:
        """Under ``continual_plan_conditions_required``, while the rehearsal
        gate applies: a refusal that charges nothing when the request's
        rehearsal keeps no condition that would compare the real step with the
        model.

        A plan no draw wins needs an expected outcome on the request's last
        motion line that every draw reaches. Once a rehearsal of the session
        has shown a lost draw, a motion line needs a during- condition no draw
        breaks. A request of Wait lines alone commands no motion and passes.
        ``continual_plan_conditions_strict`` replaces these rules with
        :func:`_strict_conditions`.
        """
        if _strict():
            return _strict_conditions(parsed, match, text)
        motion = _motion_lines(parsed)
        if (not CFG.continual_plan_conditions_required or match is None
                or ctx.rehearsal_gate is None or not ctx.rehearsal_gate()
                or motion == 0):
            return None
        rehearsal = match.rehearsal
        last = match.start + motion - 1
        how = ("Write the condition in the plan you rehearse and in the "
               "request, with predicates from ./predicates.py (define one "
               "if none says it, then sim.predicates()), and choose one the "
               "rehearsal's report shows held in every draw. Nothing was "
               "charged.")
        if rehearsal.p_hat <= 0.0 and not _kept(rehearsal, last, END):
            return _error_result(
                "Test level: no draw of this plan's rehearsal wins, so the "
                "evaluator scores nothing this request does, and its line "
                f"{motion} carries no expected outcome that every draw "
                "reached. Without one, nothing compares the real step with "
                "your model. Give that line `-> {...}` with what the step "
                "must leave true for the rest of your plan (where a body "
                "ends, what stays attached, which switch is on). " + how +
                _footer())
        if ctx.loss_seen and not any(
                _kept(rehearsal, match.start + index, DURING)
                for index in range(motion)):
            return _error_result(
                "Test level: a rehearsal of this session showed a draw "
                "that ends the episode in GAME_OVER, so this level can be "
                "lost while a skill runs, and no motion line of this "
                "request carries a during-condition that every draw kept. "
                "Give a motion line `during {...}` with what must stay true "
                "while it runs (the body it carries stays held, no body "
                "leaves its support); the real skill stops when it fails, "
                "and you can replan from there. " + how + _footer())
        return None

    def _condition_note(match: Optional[_RehearsalMatch],
                        progress: ExecutionProgress) -> str:
        """What the plan's conditions say about the request that just ran: a
        condition that every draw of its rehearsal kept and the real step broke
        means the model did not predict the step, and raises the model
        doubt."""
        if match is None:
            return ""
        rehearsal = match.rehearsal
        notes: List[str] = []
        for index, skill in enumerate(progress.skills):
            result = skill.result
            line = match.start + index
            broken: List[Tuple[str, str]] = []
            reason = result.outcome.reason
            for kind, lead in ((START, "start condition did not hold: "),
                               (DURING, "during-condition failed: ")):
                if result.status in ("unstarted", "stopped") and \
                        reason.startswith(lead):
                    broken.extend((kind, text)
                                  for text in reason[len(lead):].split("; "))
            if result.status == "succeeded":
                broken.extend((END, condition_text(atom, False))
                              for atom in sorted(result.missing, key=str))
                broken.extend((END, condition_text(atom, True))
                              for atom in sorted(result.present, key=str))
            surprising = [(kind, text) for kind, text in broken
                          if _kept(rehearsal, line, kind, text)]
            if not surprising:
                continue
            what = ", ".join(
                f"{'-> ' if kind == END else kind + ' '}{{{text}}}"
                for kind, text in surprising)
            draws = max(ran for (key_line, _,
                                 _), (_, ran) in rehearsal.conditions.items()
                        if key_line == line)
            count = (f"at least {kept_draws_needed(draws)} of the {draws}"
                     if _strict() else f"all {draws}")
            summary = (f"line {index + 1} ({result.outcome.label}): {what} "
                       f"held in {count} draws of the plan's rehearsal "
                       "and failed in the real step.")
            notes.append("Condition check: " + summary +
                         " The model did not predict this step." +
                         _raise_doubt(rehearsal, summary))
        return ("\n" + "\n".join(notes)) if notes else ""

    def _range_note(match: Optional[_RehearsalMatch],
                    progress: ExecutionProgress) -> str:
        """Under ``continual_prediction_range_check``: the features the model
        scores, and the positions of the goal's objects, read after each real
        line of the request that just ran and set against the draws of the
        request's rehearsal (agent_sdk/prediction_range.py).

        A line no rehearsal covers has no range and gets no check. The
        checks of a training level are kept for the bar. Never raises,
        since the lines have run and been charged.
        """
        if not CFG.continual_prediction_range_check or match is None:
            return ""
        try:
            obs = session.observe()
            goal_objects = {
                o.name
                for atom in obs.level.task.goal for o in atom.objects
            }
            features = (ctx.scored_features_provider()
                        if ctx.scored_features_provider is not None else
                        None) or {}
            checks: List[prediction_range.Check] = []
            ended = ""
            for index, skill in enumerate(progress.skills):
                if index >= match.lines:
                    break
                line = match.start + index
                outcome = skill.result.outcome
                if outcome.episode_state is not EpisodeState.NOT_FINISHED:
                    # The line stopped where the episode ended, and the
                    # draws show the end of the whole line: it gets no
                    # reading, and the note says what the draws did by it.
                    if outcome.episode_state is EpisodeState.GAME_OVER:
                        lost_lines = _scored_lost_lines(match.rehearsal)
                        ended = prediction_range.lost_note(
                            f"line {index + 1} ({outcome.label})",
                            sum(at is not None and at <= line
                                for at in lost_lines), len(lost_lines))
                    break
                # A draw that lost by this line did not reach its end as
                # the real line did.
                gone = {
                    draw
                    for draw, at in enumerate(match.rehearsal.lost_lines)
                    if at is not None and at <= line
                }
                checks.extend(
                    prediction_range.line_checks(
                        f"line {index + 1} ({skill.result.outcome.label})",
                        features, skill.before, skill.after, [
                            None if draw in gone or line >= len(states) else
                            states[line] for draw, states in enumerate(
                                match.rehearsal.line_states)
                        ], goal_objects, ObservationNoise.from_cfg()))
            if not checks:
                return "\n" + ended if ended else ""
            train = obs.level.split == "train"
            if train:
                ctx.range_checks.extend(checks)
            prediction_range.log(ctx.log_dir, checks, train,
                                 obs.ledger.level_index)
            return "\n" + prediction_range.note(checks) + ("\n" + ended
                                                           if ended else "")
        except Exception:  # pylint: disable=broad-except
            logging.exception("Range check failed")
            return ""

    def _surprise(match: Optional[_RehearsalMatch], index: int) -> str:
        """Under ``continual_stop_at_surprise``: what the real level, after
        line ``index`` of the request that just ran it, contradicts of what
        every draw of the request's rehearsal agreed on; "" for nothing, and
        for a line the rehearsal does not cover.

        Never raises, since the line has run and been charged.
        """
        if not CFG.continual_stop_at_surprise or match is None or \
                index >= match.lines:
            return ""
        line = match.start + index
        rehearsal = match.rehearsal
        try:
            found = find_surprise([
                states[line] if line < len(states) else None
                for states in rehearsal.line_states
            ], rehearsal.draw_params,
                                  session.observed_draws(
                                      len(rehearsal.line_states)),
                                  ctx.predicates, ctx.joint_draw_scope)
        except Exception:  # pylint: disable=broad-except
            logging.exception("Surprise check failed")
            return ""
        if not found:
            return ""
        what = found.describe()
        logging.info("Surprise after plan line %d: %s", line, what)
        return what

    def _surprise_note(match: Optional[_RehearsalMatch],
                       progress: ExecutionProgress) -> str:
        """:func:`_surprise` of the last line of a request that ran to its end,
        as a note.

        It ends the request's place in the rehearsed plan, so the lines
        after it wait for a new rehearsal.
        """
        if progress.stop_reason or not progress.skills:
            return ""
        result = progress.skills[-1].result
        if result.status != "succeeded" or result.outcome.episode_state \
                is not EpisodeState.NOT_FINISHED:
            return ""
        what = _surprise(match, len(progress.skills) - 1)
        if not what:
            return ""
        plan_cursor.clear()
        return ("\nSurprise: after this request every draw of its rehearsal "
                f"was wrong on what you observe: {what}. Rehearse again from "
                "here before you go on with the plan.")

    def _current_program() -> Optional[str]:
        """The fitted program the joint draws come from now, or None."""
        provider = ctx.prediction_basis_provider
        current = provider() if provider is not None else None
        return None if current is None else current[0]

    def _raise_doubt(rehearsal: LiveRehearsal, what: str) -> str:
        """Under ``continual_model_doubt_gate``: record that the program
        ``rehearsal`` drew from mispredicted a real step in a way its
        parameters do not explain (``what``), and return the sentence that says
        so; "" when the gate is off or the model has changed since."""
        if not CFG.continual_model_doubt_gate or ctx.supplied_simulator \
                or rehearsal.basis is None:
            return ""
        program = rehearsal.basis[0]
        if _current_program() != program:
            return ""
        ctx.model_doubt = (program, what)
        return (" On a test level, your next motion request waits for a "
                "change of simulator.py that accounts for this.")

    def _doubted(
        parsed: List[Tuple[_Option, Set[GroundAtom], Set[GroundAtom]]]
    ) -> Optional[Dict[str, Any]]:
        """Under ``continual_model_doubt_gate``, while the rehearsal gate
        applies: a refusal that charges nothing while the model is still the
        program a real step showed to be wrong in form.

        A request of Wait lines alone commands no motion and passes.
        """
        doubt = ctx.model_doubt
        if doubt is None or not CFG.continual_model_doubt_gate:
            return None
        if _current_program() != doubt[0]:
            # The model changed: the doubt was about another program.
            ctx.model_doubt = None
            return None
        if (ctx.rehearsal_gate is None or not ctx.rehearsal_gate()
                or _motion_lines(parsed) == 0):
            return None
        return _error_result(
            "Test level: a real step showed that your model is wrong in a "
            f"way its parameters do not explain: {doubt[1]} A rehearsal on "
            "this model does not predict the next step either. Find the "
            "mechanism or the memory rule that gives the wrong state, "
            "change simulator.py, and rehearse again; this request passes "
            "once the model has changed. A request of Wait lines alone "
            "passes now. Nothing was charged." + _footer())

    def _wait_rehearsal(
            text: str, parsed: List[Tuple[_Option, Set[GroundAtom],
                                          Set[GroundAtom]]],
            scored: Optional[_RehearsalMatch]) -> Optional[_RehearsalMatch]:
        """Under ``continual_wait_check``, while the rehearsal gate applies:
        the rehearsal that scores a request of Wait lines alone, run by the
        harness on the joint belief when the agent ran none.

        Returns ``scored`` unchanged for any other request, and None
        when the model cannot rehearse the Wait.
        """
        if (not CFG.continual_wait_check or scored is not None
                or _motion_lines(parsed) != 0
                or ctx.scored_features_provider is None
                or int(CFG.belief_joint_draws) <= 0):
            return scored
        if not _practising() and (ctx.rehearsal_gate is None
                                  or not ctx.rehearsal_gate()):
            return None
        steps = _wait_steps(parsed)
        if steps is None or steps < int(CFG.continual_wait_check_min_steps):
            return None
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.belief_probe import BeliefProbe
        try:
            BeliefProbe(ctx).reset(current=True).run(text, render=False)
            found = _matching_rehearsal(parsed)
        except Exception as e:  # pylint: disable=broad-except
            # The Wait runs all the same; the log keeps why it went
            # unscored.
            logging.info("Wait check: no rehearsal of the Wait: %r", e)
            return None
        if found is not None:
            # Its notes are the harness's own; the agent has no report to
            # read them in, and they gate nothing.
            ctx.shown_notes.update(found.rehearsal.notes)
            auto_rehearsed.add(id(found.rehearsal))
        return found

    auto_rehearsed: Set[int] = set()

    def _prediction_note(match: Optional[_RehearsalMatch],
                         progress: ExecutionProgress) -> str:
        """The predictive check of a request, under the arm's
        continual_predictive_check: its outcome after the last line the
        rehearsal that let it through repeated, scored against that
        rehearsal's draws there.

        A surprise is reported and raises the fitted program's
        temperature floor; an outcome within the draws adds nothing. The
        step has run by now, so a failure of the check is reported in
        place of the check and never hides the step's result.
        """
        try:
            return _scored_prediction(match, progress)
        except Exception as e:  # pylint: disable=broad-except
            logging.exception("Prediction check failed")
            return f"\nPrediction check: could not be evaluated: {e!r}"

    def _scored_prediction(match: Optional[_RehearsalMatch],
                           progress: ExecutionProgress) -> str:
        """:func:`_prediction_note` without its guard."""
        provider = ctx.scored_features_provider
        if provider is None or match is None:
            return ""
        rehearsal, num_lines, start = match
        ran = progress.skills[:num_lines]
        # A plan that stopped at or before the last shared line, by a
        # divergence or the end of the episode, is not scored.
        if (not rehearsal.line_states or len(ran) < num_lines or
            (progress.stop_reason and len(progress.skills) <= num_lines)):
            return ""
        # A controller that stopped short ran a different step from the one
        # the draws rehearsed.
        if any(skill.result.status != "succeeded" for skill in ran):
            return ""
        outcome = ran[-1].result.outcome
        if outcome.episode_state is not EpisodeState.NOT_FINISHED:
            return ""
        predicted: List[State] = []
        line = start + num_lines
        for states in rehearsal.line_states:
            last = states[line - 1] if len(states) >= line else None
            if last is not None:
                predicted.append(last)
        features = provider()
        if len(predicted) < 2 or not features:
            return ""
        frame = ran[-1].after
        noise = ObservationNoise.from_cfg()
        widths = (ctx.feature_width_provider()
                  if ctx.feature_width_provider is not None else None)
        check = check_prediction(frame, predicted, features, noise, widths)
        if check is not None:
            # Every check, surprising or not, so a run's log shows how
            # calibrated its rehearsals were.
            name, feat = check.worst
            logging.info(
                "Prediction check: worst %s.%s at z %.3g against critical "
                "%.3g over %d features and %d draws; factor %.3g.", name, feat,
                check.z_max, check.critical, check.num_features,
                check.num_draws, check.needed)
        if check is None or not check.surprising:
            return ""
        name, feat = check.worst
        # Wait lines past the rehearsed ones leave the draws no prediction
        # of the request's end, so the check scores the last line they
        # predicted.
        if start:
            which = (f"this outcome, which continues the rehearsed plan from "
                     f"its line {start + 1} to its line {line},")
        elif len(progress.skills) == num_lines:
            which = "this outcome"
        else:
            which = (f"the outcome of line {num_lines}, the last the "
                     "rehearsal repeated,")
        summary = (f"{name}.{feat} was {check.observed:.4g} where the model's "
                   f"{check.num_draws} draws gave {check.mean:.4g} +- "
                   f"{check.spread:.2g}.")
        own = (" (the harness rehearsed this Wait on your model before it "
               "ran)" if id(rehearsal) in auto_rehearsed else "")
        text = (
            f"\nPrediction check: {which} lies outside the rehearsal's "
            f"draws{own}: {name}.{feat} is {check.observed:.4g} where the "
            f"{check.num_draws} draws gave {check.mean:.4g} +- "
            f"{check.spread:.2g}, {check.z_max:.1f} predictive spreads away "
            f"(a calibrated prediction stays within {check.critical:.1f} "
            f"over these {check.num_features} features).")
        point = (rehearsal.mean_states[line - 1]
                 if len(rehearsal.mean_states) >= line else None)
        if ctx.supplied_simulator:
            # The draws differ in their start state and planner seed alone,
            # and nothing changes the simulator. At a level's exact first
            # observation the start state is the same in every draw.
            varied = ("the planner seed and, once something has moved, the "
                      "start state" if noise.exact_first else
                      "the start state and the planner seed")
            return text + (
                f" The draws vary {varied}, and "
                "they stay as they are: the simulator did not predict this "
                "step, so weigh that before you rely on its rehearsal of a "
                "step like it.")
        if CFG.agent_sim_learn_fit_invisible:
            # This arm's draws follow the agent's declarations alone.
            if point is not None and point_predicts(frame, point, check.missed,
                                                    noise, check.num_features,
                                                    widths):
                return text + (
                    " The rehearsal's rollout at the declared values "
                    "predicted it, so the draws spread the wrong way: a "
                    "declared range lets a parameter go where this outcome "
                    "rules it out.")
            if check.out_of_reach:
                missed = ", ".join(f"{n}.{f}" for n, f in check.out_of_reach)
                text += (f" The parameters your declared ranges allow barely "
                         f"move {missed} toward the outcome: the model's "
                         "form, not its parameters' uncertainty, misses it "
                         "there.")
                text += _raise_doubt(rehearsal, summary)
            return text + (
                " The draws follow your declared values and ranges, so "
                "they stay as they are: widen a range or repair the model "
                "before you rely on the next rehearsal.")
        if point is not None and point_predicts(
                frame, point, check.missed, noise, check.num_features, widths):
            sampled = ("" if CFG.belief_material_lines else
                       " and samples over its plausible range")
            return text + (
                " The rehearsal's rollout at the belief's mean predicted "
                "it, so the draws spread the wrong way, through a factor "
                "this outcome rules out (a material the model leaves "
                f"undeclared{sampled}, say), and the temperature stays.")
        if check.out_of_reach:
            missed = ", ".join(f"{n}.{f}" for n, f in check.out_of_reach)
            text += (f" The parameters the belief allows barely move {missed} "
                     "toward the outcome at any temperature: the model's "
                     "form, not its parameters' uncertainty, misses it there.")
            text += _raise_doubt(rehearsal, summary)
        if check.inflation <= 1.0:
            return text + " The belief's temperature stays as it was."
        return text + _widen(rehearsal.basis, check.inflation)

    def _widen(basis: Optional[Tuple[str, float]], inflation: float) -> str:
        """Raise the temperature floor of the fitted program the surprised
        rehearsal drew from (``basis``) by ``inflation``, and say so."""
        if basis is None:
            return (" The draws came from the prior, before any fit of this "
                    "simulator.py, so the belief does not change.")
        provider = ctx.prediction_basis_provider
        current = provider() if provider is not None else None
        if provider is None or current is None or current[0] != basis[0]:
            return (" The rehearsal ran an earlier simulator.py, so the "
                    "belief does not change.")
        program, temperature = basis
        if ctx.predictive_program != program:
            ctx.predictive_program, ctx.predictive_temperature = program, 1.0
        ctx.predictive_temperature = max(ctx.predictive_temperature,
                                         temperature * inflation)
        after = provider()
        now = after[1] if after is not None else temperature
        return (" The fit understates this program's error on steps its "
                "recordings did not show, so its joint draws now come from "
                f"the belief at temperature {now:.3g} (this rehearsal drew "
                f"at {temperature:.3g}); a refit keeps that temperature as a "
                "floor, and an edit of simulator.py starts over.")

    def _resets_allowed() -> bool:
        try:
            return session.resets_allowed
        except EpisodeOver:
            return True

    def _protocol_error(e: Exception) -> Dict[str, Any]:
        # pylint: disable-next=import-outside-toplevel
        from predicators.run.continual import LevelAlreadyWon, LevelLost, \
            ResetUnavailable, RunEnded, StepRefused
        if isinstance(e, LevelAlreadyWon):
            return _error_result("The level is already won; nothing more "
                                 "can be charged on it. Write your notes "
                                 "and stop." + _footer())
        if isinstance(e, LevelLost):
            return _error_result("The level is lost: its episode ended in "
                                 "GAME_OVER and this level has no resets, "
                                 "so nothing more can be charged on it. "
                                 "Write your notes and stop." + _footer())
        if isinstance(e, ResetUnavailable):
            return _error_result(f"{e}. Nothing was charged. Continue the "
                                 "episode; if it ends in GAME_OVER, write "
                                 "your notes and stop." + _footer())
        if isinstance(e, StepRefused):
            return _error_result(f"{e}" + _footer())
        if isinstance(e, EpisodeOver):
            if _resets_allowed():
                return _error_result(f"{e}. Call env_reset to start a new "
                                     "episode." + _footer())
            return _error_result(f"{e}. This level has no resets, so it "
                                 "is over. Write your notes and stop." +
                                 _footer())
        if isinstance(e, RunEnded):
            state.run_ended = (e.reason, e.note)
            return _error_result(f"RUN ENDED: {e.reason}"
                                 f"{': ' + e.note if e.note else ''}. No "
                                 "further environment interaction is "
                                 "possible. Stop.")
        logging.exception("[continual tools] unexpected error")
        if isinstance(e, (ValueError, TypeError)):
            # The agent's own request was malformed (a wrong action shape,
            # an unparseable plan line): the message is about its input,
            # not about the environment, so it is safe and useful to show.
            return _error_result(f"Error: {type(e).__name__}: {e}" + _footer())
        # Anything else comes from inside the harness or a controller and
        # may carry private geometry; the details stay in the host log.
        return _error_result("The request could not be completed. Inspect "
                             "the observation before continuing." + _footer())

    env_predicates = list(session.env_predicates)

    async def _execute(request: ExecutionRequest,
                       progress: ExecutionProgress,
                       observer: Optional[ExecutionObserver] = None) -> None:

        def attempted() -> None:
            state.charged_calls += 1

        if ctx.before_real_action is not None:
            ctx.before_real_action()
        observer = observer or ExecutionObserver()
        observer.on_attempt = attempted
        trying = _trying()
        try:
            await session.executor.execute(request, progress, observer)
        finally:
            if trying:
                _record_try()

    def _skill_reporter(lines: List[str], total: int = 0) -> ExecutionObserver:
        before: Set[GroundAtom] = set()

        def started(frame: State) -> None:
            nonlocal before
            before = visible_atoms(ctx, frame)

        def finished(invocation: SkillExecution) -> None:
            after = visible_atoms(ctx, invocation.after)
            text = _format_result(invocation.result, before, after)
            prefix = f"[{len(lines) + 1}/{total}] " if total else ""
            lines.append(prefix + text)

        return ExecutionObserver(before_skill=started, after_skill=finished)

    def _image_lines(tag: str) -> List[str]:
        """The lines that name the current step's images."""
        lines = []
        if CFG.continual_rgbd_observation:
            frame = session.observe().rgbd_frame
            lines.append(f"[rgbd] ./{RGBD_DIRNAME}/{frame}")
        render = save_render(tag)
        if render:
            lines.append(f"[render] {render}")
        return lines

    def _observe_text(with_state: bool, tag: str) -> str:
        obs = session.observe()
        ctx.current_observation = obs.frame
        ctx.current_belief = obs.belief
        render = save_render(tag)
        text = format_observation(obs,
                                  ctx,
                                  with_state=with_state,
                                  render_path=render,
                                  env_predicates=env_predicates)
        # Skill agents need current proprioception too, including before
        # the first action and after reset. Avoid repeating object data.
        full = primitive_observation(session)
        control = {"joint_positions": full["joint_positions"]}
        if not raw_control_disallowed():
            control["action_space"] = full["action_space"]
        elif "joint_names" in full["action_space"]:
            # What the positions are of; the rest describes raw actions.
            control["joint_names"] = full["action_space"]["joint_names"]
        carried = getattr(obs.frame, "simulator_state", None)
        wrench = (carried.get("wrist_wrench")
                  if isinstance(carried, dict) else None)
        if wrench is not None:
            # The hand's force and torque reading (pybullet_wrist_wrench).
            control["wrist_wrench"] = [round(float(v), 3) for v in wrench]
        text = "[control] " + json.dumps(control) + "\n" + text
        return text

    def _level_task() -> Task:
        obs = session.observe()
        return dataclasses.replace(obs.level.task, init=obs.frame)

    @tool("env_observe",
          "The current observation: episode state, level and goal, the "
          "environment's atoms, your predicates' atoms, every object's "
          "features, current robot joint positions and " +
          ("their names, "
           if raw_control_disallowed() else "action-space order, ") +
          "a render of the scene, and the ledger. Free.", {
              "type": "object",
              "properties": {},
          })
    async def env_observe(args: Dict[str, Any]) -> Dict[str, Any]:
        del args
        ended = _ended()
        if ended is not None:
            return ended
        try:
            return _text_result(
                _observe_text(True, f"observe_{state.charged_calls:04d}"))
        except Exception as e:  # pylint: disable=broad-except
            return _protocol_error(e)

    # The protocol refuses a primitive step past the robot's speed.
    speed_rule = (" An action that moves a joint farther than its "
                  "max_change_per_step in the action space is refused, "
                  "uncharged." if CFG.continual_raw_step_limit else "")

    @tool(
        "env_step",
        "Apply ONE primitive action: a low-level action vector of the "
        "environment's action space. Counts one step." + speed_rule +
        (" Refused on a test level, uncharged."
         if raw_control_disallowed("test") else ""), {
             "type": "object",
             "properties": {
                 "action": {
                     "type": "array",
                     "items": {
                         "type": "number"
                     },
                     "description": "the action vector"
                 }
             },
             "required": ["action"],
         })
    async def env_step(args: Dict[str, Any]) -> Dict[str, Any]:
        ended = _ended() or _hold_over()
        if ended is not None:
            return ended
        gated = _raw_gated()
        if gated is not None:
            return gated
        try:
            action = primitive_action(args.get("action", []),
                                      session.action_space)
            progress = ExecutionProgress()
            await _execute(PrimitiveAction(action), progress)
            outcome = progress.step_outcome
            assert outcome is not None
            text = (f"step applied; episode {outcome.state.value}"
                    f"{' (' + outcome.reason + ')' if outcome.reason else ''}"
                    "\n" +
                    _observe_text(False, f"step_{state.charged_calls:04d}"))
            return _text_result(text)
        except Exception as e:  # pylint: disable=broad-except
            return _protocol_error(e)

    @tool(
        "env_reset",
        "Restart the current level from its initial state. Counts one " +
        ("step and one reset; a last resort, not a retry button (see the "
         "rules)." if advice else "step and one reset.") +
        " The only valid action after GAME_OVER on a level with "
        "resets; on a level the observation marks 'no resets' (test "
        "levels by default) it is refused and GAME_OVER ends the level.", {
            "type": "object",
            "properties": {
                "note": {
                    "type": "string",
                    "description": "why you are resetting (recorded)"
                }
            },
        })
    async def env_reset(args: Dict[str, Any]) -> Dict[str, Any]:
        ended = _ended() or _hold_over()
        if ended is not None:
            return ended
        try:
            await _execute(RequestReset(str(args.get("note", ""))),
                           ExecutionProgress())
            return _text_result(
                "reset done\n" +
                _observe_text(True, f"reset_{state.charged_calls:04d}"))
        except Exception as e:  # pylint: disable=broad-except
            return _protocol_error(e)

    async def _play_kept_plan(
        plan: last_try.KeptPlan,
        note: str,
        keep: Callable[[Dict[str, Any]], None],
        observer: Optional[ExecutionObserver] = None
    ) -> Tuple[str, str, PlanRun]:
        """Play ``plan`` in the real level as it was rehearsed, and return how
        its episode stands ("won", "lost" or "neither"), why the plan stopped,
        and the run of its lines.

        ``keep`` records the play before its first step and at its end,
        so a run that is cut off in it knows of it.
        """

        def parse(text: str, frame: State) -> List[SketchStep]:
            return parse_sketch_from_text(text,
                                          dataclasses.replace(_level_task(),
                                                              init=frame),
                                          predicates=plan.predicates,
                                          options=set(ctx.options),
                                          types=set(ctx.types),
                                          parse_continuous_params=True,
                                          strict=True)

        def chunks(view: PlanView) -> Iterator[str]:
            if plan.function is None:
                yield plan.text
            else:
                yield from plan.function(view)

        def next_skills(frame: State) -> List[ExecuteSkill]:
            """The plan's next lines from ``frame``; none once it ends."""
            first = len(source.lines)
            if not source.more(frame):
                return []
            text = "\n".join(source.lines[first:])
            task = _level_task()
            own = parse_plan_conditions(text, ctx, task, plan.predicates)
            return [
                ExecuteSkill(
                    option,
                    last_try.reliable_outcome(plan, line, expected, False),
                    note, last_try.reliable_outcome(plan, line, absent, True),
                    last_try.reliable_conditions(plan, line,
                                                 own[line - first]))
                for line, (option, expected, absent) in enumerate(
                    parse_plan_lines(text, ctx, task, plan.predicates), first)
            ]

        def standing() -> str:
            card = session.level_card()
            if card.split == "train":
                # A training level can be won already, and is never lost.
                episode = session.observe().state
                return ("won" if episode is EpisodeState.WIN else "lost"
                        if episode is EpisodeState.GAME_OVER else "neither")
            return "won" if card.won else "lost" if card.lost else "neither"

        def record(end: str, stop: str = "") -> None:
            keep({
                **plan.summary(), "end": end,
                "stop": stop,
                "lines": ran,
                "steps": session.level_card().steps - before
            })

        before, ran, stop = session.level_card().steps, 0, ""
        # The bound on a function's lines is not one on a text's.
        most = max(int(CFG.continual_plan_function_max_lines),
                   len(plan.text.splitlines()))
        source = PlanRun(chunks, parse,
                         lambda step: _grounded_steps([step])[0],
                         plan.predicates, most)
        plan_cursor.clear()
        record("started")
        try:
            while not stop:
                obs = session.observe()
                belief = obs.belief.frame if obs.belief is not None else None
                try:
                    skills = next_skills(
                        last_try.decision_frame(obs.frame, belief))
                except ValueError as e:
                    # A plan function's error is one too. What ran stands.
                    stop = f"{NO_NEXT_LINE}: {e}"
                    break
                if not skills:
                    stop = "finished"
                    break
                progress = ExecutionProgress()
                try:
                    await _execute(ExecutePlan(tuple(skills)), progress,
                                   observer)
                finally:
                    ran += len(progress.skills)
                stop = progress.stop_reason
        finally:
            source.close()
            record(standing(), stop)
        return standing(), stop, source

    def _record_try(stopped: bool = False) -> None:
        """Bring the record of the agent's last try up to date: how many steps
        it took, and how it ended, once it has.

        ``stopped`` says that the agent gave up in it.
        """
        card = session.level_card()
        record = dict(card.last_try or {})
        record["steps"] = card.steps - record["from_step"]
        if card.won or card.lost:
            record["end"] = "won" if card.won else "lost"
        elif stopped:
            record["end"] = "neither"
        session.record_last_try(record)

    async def _last_try(note: str) -> Optional[Dict[str, Any]]:
        """Under ``continual_last_try``, the answer to a give-up that a try of
        the best rehearsed plan comes before; None when none does.

        Under ``continual_last_try_by_agent`` the try is the agent's
        own: the answer hands the level back, and the next give-up ends
        it.
        """
        if _trying():
            _record_try(stopped=True)
            return None
        standing = (ctx.last_try_state()
                    if ctx.last_try_state is not None else None)
        plan = (last_try.best(ctx.last_try_plans, standing[0])
                if standing is not None else None)
        if standing is not None and CFG.continual_last_try_by_agent:
            logging.info("[Continual] last try by the agent before a give-up")
            session.record_last_try({
                "by":
                "agent",
                "end":
                "started",
                "note":
                note,
                "best_plan":
                None if plan is None else plan.summary(),
                "from_step":
                session.level_card().steps,
                "steps":
                0,
            })
            return _text_result(last_try.hand_back(plan) + _footer())
        if plan is None:
            return None
        logging.info(
            "[Continual] last try before a give-up: %d of %d draws won, %d "
            "lost", plan.wins, plan.draws, plan.lost)
        try:
            lines: List[str] = []
            end, stop, source = await _play_kept_plan(plan, note,
                                                      session.record_last_try,
                                                      _skill_reporter(lines))
            details = ""
            if end == "neither":
                # From the observation, never the true state; camera frames
                # alone (continual_rgbd_observation) carry no such reading.
                held = (None if CFG.continual_rgbd_observation else
                        last_try.held_objects(session.observe().frame))
                details = last_try.play_details(plan, lines, source.lines,
                                                stop, held)
            tag = f"last_try_{state.charged_calls:04d}"
            return _text_result("\n".join(
                [last_try.report(plan, end, details), *_image_lines(tag)]) +
                                _footer())
        except Exception as e:  # pylint: disable=broad-except
            return _protocol_error(e)

    @tool(
        "play_passed_plan",
        "Training levels only: reset the level and play for real, from its "
        "start, the latest whole plan that passed its rehearsal, as it was "
        "rehearsed. Counts the reset and the steps taken.", {
            "type": "object",
            "properties": {
                "note": {
                    "type": "string",
                    "description": "what this play tests (recorded)"
                }
            },
        })
    async def play_passed_plan(args: Dict[str, Any]) -> Dict[str, Any]:
        ended = _ended() or _hold_over()
        if ended is not None:
            return ended
        if ctx.won_for_real_provider is None:
            return _error_result(
                "Refused: this tool plays a plan on a training level, and "
                "this is a test level. Nothing was charged." + _footer())
        gated = _gated()
        if gated is not None:
            return gated
        if session.level_card().held and \
                training_check.plan_that_won(ctx) is not None:
            return _text_result(
                "A plan that passed its rehearsal has already won for real "
                "from this level's start, so it is not played again. " +
                (training_check.missing(ctx) or "Write your notes and stop, "
                 "and the next level opens.") + _footer())
        done = training_check.plan_to_play(ctx)
        if done is None or done.plan is None:
            return _error_result("Refused: no plan to play. " + (
                training_check.play_missing(ctx)
                or "Rehearse a whole plan from this level's start first: "
                "print(sim.reset().run(plan)) in run_python.") +
                                 " Nothing was charged." + _footer())
        plan = done.plan
        if not plan.runs_as_rehearsed():
            return _error_result(
                "Refused: the plan function no longer gives the lines of its "
                "rehearsal, so something it reads has changed. Rehearse it "
                "again. Nothing was charged." + _footer())
        note = str(args.get("note", "")) or "the plan that passed"
        lines: List[str] = []
        began = False

        def keep(record: Dict[str, Any]) -> None:
            nonlocal began
            session.record_plan_play(record, new=not began)
            began = True

        try:
            episode = session.level_card().current_episode
            if episode is None or episode.steps > 0:
                await _execute(RequestReset(note), ExecutionProgress())
            end, stop, source = await _play_kept_plan(plan, note, keep,
                                                      _skill_reporter(lines))
            done.failed_for_real = end != "won"
            ctx.start_plays.append(
                StartPlay(
                    done.knowledge,
                    won=end == "won",
                    # An error in a plan function says nothing of the model.
                    refutes=(end != "won"
                             and not stop.startswith(NO_NEXT_LINE)),
                    lines=done.lines,
                    choices=(source.frames, source.yields)))
            logging.info("[Continual] a plan that passed was played: %s (%s)",
                         end, stop)
            lines.append(last_try.play_report(plan, end, stop))
            waits = training_check.missing(ctx)
            lines.append(waits or "Write your notes and stop, and the next "
                         "level opens.")
            lines.extend(_image_lines(f"played_{state.charged_calls:04d}"))
            return _text_result("\n".join(lines) + _footer())
        except Exception as e:  # pylint: disable=broad-except
            return _protocol_error(e)

    give_up_refused = (" Refused on a training level, which can always be "
                       "reset."
                       if CFG.continual_refuse_training_give_up else "")

    @tool(
        "give_up",
        "Give up: end the run for this environment and forfeit every "
        "remaining level. Takes effect when you stop." +
        (" A last resort." if advice else "") + give_up_refused, {
            "type": "object",
            "properties": {
                "note": {
                    "type": "string",
                    "description": "why (recorded)"
                }
            },
            "required": ["note"],
        })
    async def give_up(args: Dict[str, Any]) -> Dict[str, Any]:
        ended = _ended()
        if ended is not None:
            return ended
        if session.level_card().held:
            over = _hold_over()
            if over is not None:
                return over
            return _error_result(
                "Refused: you have won this training level, and it stays "
                "open until one whole plan passes. " +
                (training_check.missing(ctx)
                 or "One passed: stop, and the next level opens.") + _footer())
        if CFG.continual_refuse_training_give_up and \
                session.observe().level.split == "train":
            return _error_result(
                "Refused: this is a training level. It can always be reset "
                "(env_reset, one step), and a reset keeps every file and "
                "recording, while giving up forfeits every remaining level, "
                "the test levels included. Reset and try another approach" +
                (". Steps spent waiting for the run to end add no recording "
                 "and test no idea." if CFG.continual_give_up_refusal_no_idle
                 else "; the run ends by itself when its steps or time run "
                 "out.") + _footer())
        note = str(args.get("note", "")) or "agent gave up"
        tried = await _last_try(note)
        if tried is not None:
            return tried
        state.pending_give_up = GiveUp(note)
        return _text_result("Give-up recorded. It takes effect when you "
                            "stop and forfeits every remaining level: "
                            "write your notes and stop.")

    @tool("skills_list",
          "The skill library: typed signatures, parameter meanings and "
          "ranges, and the plan-line grammar. Free.", {
              "type": "object",
              "properties": {},
          })
    async def skills_list(args: Dict[str, Any]) -> Dict[str, Any]:
        del args
        digest = render_options_digest(
            session.list_skills(), gt_options_ref_path=ctx.gt_options_ref_path)
        return _text_result(digest + "\n\n" + plan_grammar() + _footer())

    @tool(
        "skills_invoke",
        "Invoke ONE skill from one plan line and run it to termination. "
        "Counts the steps it took. Annotate the expected outcome with "
        "`-> {atoms}` so a divergence is recorded.", {
            "type": "object",
            "properties": {
                "skill": {
                    "type": "string",
                    "description": "one plan line"
                },
                "note": {
                    "type": "string",
                    "description": "what this invocation tests (recorded)"
                },
            },
            "required": ["skill"],
        })
    async def skills_invoke(args: Dict[str, Any]) -> Dict[str, Any]:
        ended = _ended() or _hold_over()
        if ended is not None:
            return ended
        gated = _gated()
        if gated is not None:
            return gated
        try:
            parsed = parse_plan_lines(str(args.get("skill", "")), ctx,
                                      _level_task())
        except ValueError as e:
            return _error_result(f"Could not parse the skill line: {e}" +
                                 _footer())
        if len(parsed) != 1:
            return _error_result("skills_invoke takes exactly one line; use "
                                 "skills_execute_plan for several." +
                                 _footer())
        match = _matching_rehearsal(parsed)
        # Under the still start, the lines of a running plan go on the
        # rehearsal that started it, from rest.
        continuing = (_continuing_rehearsal(parsed)
                      if CFG.continual_rehearsal_still_start else None)
        unrehearsed = _unrehearsed(parsed, match or continuing)
        if unrehearsed is not None:
            return unrehearsed
        trying = _trying()
        unrunnable = (None
                      if trying else _unrunnable(parsed, match or continuing))
        if unrunnable is not None:
            return unrunnable
        doubted = None if trying else _doubted(parsed)
        if doubted is not None:
            return doubted
        unconditioned = _unconditioned(parsed, match or continuing,
                                       str(args.get("skill", "")))
        if unconditioned is not None:
            return unconditioned
        moving = (None if trying else _moving_start(parsed, match, continuing))
        if moving is not None:
            return moving
        unsafe = _unsafe_plan(parsed, match or continuing)
        if unsafe is not None:
            return unsafe
        unready = _unready(parsed, match)
        if unready is not None:
            return unready
        risky = _risky(parsed, match)
        if risky is not None:
            return risky
        unseen = _unseen_notes(match)
        if unseen is not None:
            return unseen
        unclaimed = None if trying else _unclaimed(parsed, match)
        if unclaimed is not None:
            return unclaimed
        option, expected, absent = parsed[0]
        try:
            progress = ExecutionProgress()
            lines: List[str] = []
            scored = _wait_rehearsal(str(args.get("skill", "")), parsed, match
                                     or _continuing_rehearsal(parsed))
            conditions, left_out = _enforced(
                parse_plan_conditions(str(args.get("skill", "")), ctx,
                                      _level_task()), scored)
            plan_cursor.clear()
            await _execute(
                ExecuteSkill(option, expected, str(args.get("note", "")),
                             absent, conditions[0]), progress,
                _skill_reporter(lines))
            text = "\n".join(lines[:1] + left_out) + _condition_note(
                scored, progress) + _prediction_note(scored, progress)
            text += _range_note(scored, progress)
            _advance_cursor(scored, len(parsed), progress)
            text += _surprise_note(scored, progress)
            text = "\n".join(
                [text, *_image_lines(f"invoke_{state.charged_calls:04d}")])
            return _text_result(text + _footer())
        except Exception as e:  # pylint: disable=broad-except
            return _protocol_error(e)

    @tool(
        "skills_execute_plan",
        "Execute a plan: one skill per line, in order. Stops at a failed "
        "skill, at a divergence from an annotated expected outcome" +
        ("" if CFG.continual_complete_outcomes else
         " (unless stop_on_divergence is false)") +
        ", at WIN or at GAME_OVER. Counts the steps taken.", {
            "type": "object",
            "properties": {
                "plan": {
                    "type": "string",
                    "description": "plan text, one skill per line"
                },
                **({} if CFG.continual_complete_outcomes else {
                       "stop_on_divergence": {
                           "type": "boolean",
                           "description": "default true"
                       }
                   }),
                "note": {
                    "type": "string",
                    "description": "what this plan tests (recorded)"
                },
            },
            "required": ["plan"],
        })
    async def skills_execute_plan(args: Dict[str, Any]) -> Dict[str, Any]:
        ended = _ended() or _hold_over()
        if ended is not None:
            return ended
        gated = _gated()
        if gated is not None:
            return gated
        try:
            parsed = parse_plan_lines(str(args.get("plan", "")), ctx,
                                      _level_task())
        except ValueError as e:
            return _error_result(f"Could not parse the plan: {e}" + _footer())
        match = _matching_rehearsal(parsed)
        # Under the still start, the lines of a running plan go on the
        # rehearsal that started it, from rest.
        continuing = (_continuing_rehearsal(parsed)
                      if CFG.continual_rehearsal_still_start else None)
        unrehearsed = _unrehearsed(parsed, match or continuing)
        if unrehearsed is not None:
            return unrehearsed
        trying = _trying()
        unrunnable = (None
                      if trying else _unrunnable(parsed, match or continuing))
        if unrunnable is not None:
            return unrunnable
        doubted = None if trying else _doubted(parsed)
        if doubted is not None:
            return doubted
        unconditioned = _unconditioned(parsed, match or continuing,
                                       str(args.get("plan", "")))
        if unconditioned is not None:
            return unconditioned
        moving = (None if trying else _moving_start(parsed, match, continuing))
        if moving is not None:
            return moving
        unsafe = _unsafe_plan(parsed, match or continuing)
        if unsafe is not None:
            return unsafe
        unready = _unready(parsed, match)
        if unready is not None:
            return unready
        risky = _risky(parsed, match)
        if risky is not None:
            return risky
        unseen = _unseen_notes(match)
        if unseen is not None:
            return unseen
        unclaimed = None if trying else _unclaimed(parsed, match)
        if unclaimed is not None:
            return unclaimed
        stop = bool(CFG.continual_complete_outcomes
                    or args.get("stop_on_divergence", True))
        note = str(args.get("note", ""))
        progress = ExecutionProgress()
        lines: List[str] = []
        surprise = ""

        try:
            scored = _wait_rehearsal(str(args.get("plan", "")), parsed, match
                                     or _continuing_rehearsal(parsed))
            conditions, left_out = _enforced(
                parse_plan_conditions(str(args.get("plan", "")), ctx,
                                      _level_task()), scored)

            def surprised(index: int) -> bool:
                nonlocal surprise
                surprise = _surprise(scored, index)
                return bool(surprise)

            request = ExecutePlan(
                tuple(
                    ExecuteSkill(option, expected, note, absent, own)
                    for (option, expected,
                         absent), own in zip(parsed, conditions)), stop,
                surprised if stop else None)
            plan_cursor.clear()
            await _execute(request, progress,
                           _skill_reporter(lines, len(parsed)))
            count = len(progress.skills)
            if progress.stop_reason == "divergence":
                lines.append(f"plan stopped after skill {count}: divergence")
            elif progress.stop_reason == UNMET_WAIT:
                lines.append(
                    f"plan stopped after skill {count}: the condition of this "
                    "Wait did not come. The lines after it did not run, so "
                    "anything the plan had started is still running. No time "
                    "passes until your next request: look at the scene and "
                    "decide first what to do about that.")
            elif progress.stop_reason == SURPRISE:
                lines.append(
                    f"plan stopped after skill {count}: a surprise. Every "
                    "draw of the plan's rehearsal was wrong on what you "
                    f"observe: {surprise}. The lines after it did not run, so "
                    "anything the plan had started is still running. No time "
                    "passes until your next request: find out why, then "
                    "rehearse a plan from here.")
            elif progress.stop_reason not in ("", "terminal"):
                lines.append(f"plan stopped: skill {count} "
                             f"{progress.stop_reason}")
            lines.extend(left_out)
            checked = (_condition_note(scored, progress) +
                       _prediction_note(scored, progress))
            checked += _range_note(scored, progress)
            _advance_cursor(scored, len(parsed), progress)
            checked += _surprise_note(scored, progress)
            if checked:
                lines.append(checked.lstrip("\n"))
            lines.extend(_image_lines(f"plan_{state.charged_calls:04d}"))
            return _text_result("\n".join(lines) + _footer())
        except Exception as e:  # pylint: disable=broad-except
            if lines:
                partial = "\n".join(lines) + "\n"
                err = _protocol_error(e)
                err["content"][0]["text"] = partial + err["content"][0]["text"]
                return err
            return _protocol_error(e)

    def _claim_position() -> Dict[str, int]:
        ledger = session.observe().ledger
        return {
            "run_steps": ledger.run_steps,
            "rehearsals": len(ctx.live_rehearsals),
        }

    @tool(
        "claims_record",
        "Record the belief your next step leans on most, when a claim check "
        "asks for it. direct_tests lists the recordings that tested it "
        "directly. Free.", {
            "type":
            "object",
            "properties": {
                "claim": {
                    "type": "string",
                    "description": "the belief"
                },
                "rules_out": {
                    "type": "string",
                    "description": "the option or warning it sets aside"
                },
                "direct_tests": {
                    "type":
                    "array",
                    "description":
                    "each {recording: index as in " +
                    ("`trajectories`" if CFG.agent_sim_learn_fit_invisible else
                     "sim.fit(traj_idxs=...)") + ", what: what it showed}",
                    "items": {
                        "type": "object"
                    },
                },
                "what_varied": {
                    "type":
                    "string",
                    "description":
                    "what differed between those tests; say nothing "
                    "varied if so"
                },
                "rival": {
                    "type": "string",
                    "description": "another explanation of the same evidence"
                },
                "next_experiment": {
                    "type":
                    "string",
                    "description":
                    "the cheapest run that separates the claim from the "
                    "rival, real or rehearsed"
                },
                "predictions": {
                    "type":
                    "object",
                    "description":
                    "{claim: what it shows if the claim "
                    "holds, rival: what it shows if the rival does}",
                },
            },
            "required": [
                "claim", "rules_out", "direct_tests", "what_varied", "rival",
                "next_experiment", "predictions"
            ],
        })
    async def claims_record(args: Dict[str, Any]) -> Dict[str, Any]:
        ended = _ended()
        if ended is not None:
            return ended
        if ctx.claim_check is None or ctx.recording_count is None:
            return _error_result("No claim check runs here." + _footer())
        ledger = session.observe().ledger
        accepted, reply = ctx.claim_check.record(
            args,
            recordings=ctx.recording_count(),
            level=ledger.level_index,
            resets=ledger.level_resets,
            **_claim_position())
        return (_text_result if accepted else _error_result)(reply + _footer())

    @tool(
        "claims_resolve",
        "Close a claim record with what its experiment showed. Free.", {
            "type": "object",
            "properties": {
                "id": {
                    "type": "integer",
                    "description": "the record"
                },
                "verdict": {
                    "type": "string",
                    "description": "supported, refuted, unresolved or not_run"
                },
                "result": {
                    "type":
                    "string",
                    "description":
                    "what the experiment showed, or why it "
                    "did not run"
                },
            },
            "required": ["id", "verdict", "result"],
        })
    async def claims_resolve(args: Dict[str, Any]) -> Dict[str, Any]:
        ended = _ended()
        if ended is not None:
            return ended
        if ctx.claim_check is None:
            return _error_result("No claim check runs here." + _footer())
        closed, reply = ctx.claim_check.resolve(args, **_claim_position())
        return (_text_result if closed else _error_result)(reply + _footer())

    def _prediction_start(start: str) -> Tuple[List[State], List[Any]]:
        """The recorded states a prediction continues, with their labels; none
        for the level's initial state."""
        if start == "initial":
            return [], []
        if start == "episode":
            episodes = session.level_episodes()
            if episodes:
                episode = episodes[-1]
                return (list(episode["states"]),
                        list(step_option_labels(episode["actions"])))
        return [session.observe().frame], []

    @tool(
        "evaluate_trajectory",
        "Score a state sequence that you predict with a level's reward "
        "model. Free. The sequence is a start state followed by your "
        "predicted states. `states` holds one entry per predicted state: "
        "{object_name: {feature: value}} for the features that change from "
        "the state before it, {} for no change. `start` picks the start "
        "state: `observation` (the default) is the latest observation, "
        "`episode` is the current episode's recorded states and skill "
        "labels up to that observation, `initial` is the level's initial "
        "state. `actions` is optional: one label per predicted state, "
        "[\"Skill\", [\"object\", ...], [param, ...]], or null for a "
        "transition you do not attribute to a skill. `path` names a JSON "
        "file in the sandbox holding {\"states\": [...], \"actions\": "
        "[...]} in place of the two arguments. `task_idx` indexes the "
        "levels reached so far and scores from that level's initial state; "
        "omit it for the current level. Returns {\"reward\", \"solved\", "
        "\"note\"}. The tool reads only the states you give it. A rule "
        "that depends on how the physics plays out from a state is not "
        "checked: the verdict then has solved false and no success bonus, "
        "and `note` says so.", {
            "type": "object",
            "properties": {
                "states": {
                    "type":
                    "array",
                    "description":
                    "one {object_name: {feature: value}} entry per "
                    "predicted state",
                    "items": {
                        "type": "object"
                    },
                },
                "actions": {
                    "type": "array",
                    "description": "one label or null per predicted state",
                },
                "path": {
                    "type":
                    "string",
                    "description":
                    "a JSON file in the sandbox with `states` and, "
                    "optionally, `actions`",
                },
                "start": {
                    "type": "string",
                    "description": "observation (default), episode or initial"
                },
                "task_idx": {
                    "type":
                    "integer",
                    "description":
                    "a level reached so far; omit for the "
                    "current level"
                },
            },
        })
    async def evaluate_trajectory(args: Dict[str, Any]) -> Dict[str, Any]:
        ended = _ended()
        if ended is not None:
            return ended
        try:
            changes, labels = args.get("states"), args.get("actions")
            path = args.get("path") or ""
            if path:
                if changes is not None or labels is not None:
                    raise ValueError("Pass `path`, or `states` with optional "
                                     "`actions`.")
                if not ctx.sandbox_dir:
                    raise ValueError("`path` requires a sandbox.")
                resolved, err = _resolve_sandbox_file(path, ctx.sandbox_dir)
                if err is not None:
                    raise ValueError(err)
                changes, labels = load_prediction_file(resolved)
            task_idx = args.get("task_idx")
            if task_idx is not None:
                task_idx = int(task_idx)
            start = args.get("start") or ("observation"
                                          if task_idx is None else "initial")
            if start not in PREDICTION_STARTS:
                raise ValueError("`start` must be one of " +
                                 ", ".join(PREDICTION_STARTS) + ".")
            task = level_task(ctx.train_tasks, ctx.current_task, task_idx)
            if (start != "initial" and ctx.current_task is not None
                    and task is not ctx.current_task):
                raise ValueError("Another level is scored from its initial "
                                 "state: omit `start` or pass `initial`.")
            states, recorded = _prediction_start(start)
            verdict = score_prediction(
                task,
                states or [task.init],
                recorded,
                changes if changes is not None else [],
                labels,
                which="(current level)" if task_idx is None else task_idx)
        except ValueError as e:
            # The request was malformed: the message is about its input.
            return _error_result(f"{e}" + _footer())
        except Exception as e:  # pylint: disable=broad-except
            return _protocol_error(e)
        return _text_result(json.dumps(verdict) + _footer())

    all_tools = {
        "evaluate_trajectory": evaluate_trajectory,
        "claims_record": claims_record,
        "claims_resolve": claims_resolve,
        "play_passed_plan": play_passed_plan,
        "env_observe": env_observe,
        "env_step": env_step,
        "env_reset": env_reset,
        "give_up": give_up,
        "skills_list": skills_list,
        "skills_invoke": skills_invoke,
        "skills_execute_plan": skills_execute_plan,
    }
    return [all_tools[n] for n in ALL_CONTINUAL_TOOL_NAMES if n in wanted]


def _format_result(result: InvocationResult, before: Set[GroundAtom],
                   after: Set[GroundAtom]) -> str:
    o = result.outcome
    params = ", ".join(f"{float(p):.4g}" for p in o.option.params)
    head = (f"{o.option.simple_str()}[{params}]: {o.status} after "
            f"{o.steps} steps" + (f" ({o.reason})" if o.reason else ""))
    lines = [head]
    if o.episode_state is EpisodeState.WIN:
        lines.append("  episode: WIN")
    elif o.episode_state is EpisodeState.GAME_OVER:
        lines.append(f"  episode: GAME_OVER ({o.reason})")
    if result.expected or result.present or result.missing:
        if result.diverged:
            parts = []
            if result.missing:
                parts.append("expected but absent: " +
                             ", ".join(sorted(str(a) for a in result.missing)))
            if result.present:
                parts.append("expected absent but present: " +
                             ", ".join(sorted(str(a) for a in result.present)))
            lines.append("  DIVERGENCE: " + "; ".join(parts))
            if CFG.continual_rgbd_perception:
                lines.append(
                    "  This was judged on your own tracks from the images, "
                    "not on the true scene. Look at the latest images first: "
                    "if the outcome did happen, correct ./perception.py.")
        else:
            lines.append("  expected outcome held")
        if result.fractions:
            lines.append(
                "  under the belief (fraction of draws): " +
                describe_fractions(result.fractions, list(result.fractions)))
    lines.append(_atoms_change_line(before, after))
    return "\n".join(lines)
