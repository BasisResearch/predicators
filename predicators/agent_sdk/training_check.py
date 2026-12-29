"""The check of a won training level before the next one opens
(``continual_training_whole_plan_check``).

An agent may reach a training goal with several short requests and
Waits, each chosen after the last one landed. That shows that the goal
can be reached, not that its model can plan the way there, and a test
level needs such a plan from its start. So a won level is held until one
whole plan wins on the joint draws from the level's start state, on the
model as it is.

Under ``continual_training_play_passed_plan`` that plan must also win in the
real level, played from its start (``play_passed_plan``,
``tools/continual_tools.py``).
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, \
    Tuple

import numpy as np

from predicators.agent_sdk import prediction_range
from predicators.agent_sdk.tools.context import StartRehearsal, ToolContext
from predicators.settings import CFG
from predicators.structs import State

# The parameters a sensitivity check varies, widest first: two rollouts
# each, so a check costs at most one rehearsal of 16 draws.
_MAX_VARIED = 8
# A parameter counts as wide while the central 80% of its draws covers at
# least this share of what a uniform draw over its range would.
_WIDE_SHARE = 0.5
# A parameter matters to a plan when moving it moves a scored feature by at
# least this many of the fit's error widths.
_MATTERS_WIDTHS = 3.0


class ParamRange(NamedTuple):
    """A parameter's declared range, and whether it is on a log scale."""
    low: float
    high: float
    log: bool = False

    def scaled(self, value: float) -> float:
        """``value`` in the coordinates the fit works in."""
        return float(np.log(value)) if self.log else float(value)


class WideParam(NamedTuple):
    """A parameter the recordings have hardly narrowed: the 10% and 90% points
    of its draws, and their distance as a share of a uniform draw's."""
    name: str
    low: float
    high: float
    share: float


class Effect(NamedTuple):
    """What moving a parameter from its low to its high point does to a plan's
    outcome."""
    param: WideParam
    size: float
    what: str


def wide_params(draws: Sequence[Optional[Dict[str, float]]],
                ranges: Dict[str, ParamRange]) -> List[WideParam]:
    """The parameters of ``draws`` that are still wide, widest first."""
    found = []
    for name, limits in ranges.items():
        values = [d[name] for d in draws if d and name in d]
        if len(values) < 2 or limits.high <= limits.low or (limits.log and
                                                            limits.low <= 0.0):
            continue
        low, high = np.quantile([limits.scaled(v) for v in values], [0.1, 0.9])
        full = 0.8 * (limits.scaled(limits.high) - limits.scaled(limits.low))
        share = float((high - low) / full)
        if share < _WIDE_SHARE:
            continue
        ends = [low, high]
        if limits.log:
            ends = [float(np.exp(end)) for end in ends]
        found.append(WideParam(name, float(ends[0]), float(ends[1]), share))
    return sorted(found, key=lambda p: (-p.share, p.name))


def _outcome_change(low: Dict[str, Any], high: Dict[str, Any],
                    widths: Dict[Tuple[str, str], float]) -> Tuple[float, str]:
    """How far apart two rollouts end, in error widths, and where."""
    best, what = 0.0, ""
    if bool(low["success"]) != bool(high["success"]):
        best, what = float("inf"), "whether it wins"
    a, b = low.get("final"), high.get("final")
    if a is None or b is None or best:
        return best, what
    assert isinstance(a, State) and isinstance(b, State)
    others = {obj.name: obj for obj in b}
    for obj in a:
        for feature in obj.type.feature_names:
            width = widths.get((obj.type.name, feature), 0.0)
            if width <= 0.0 or obj.name not in others:
                continue
            gap = abs(
                float(a.get(obj, feature)) -
                float(b.get(others[obj.name], feature)))
            if gap / width > best:
                best, what = gap / width, f"{obj.name}.{feature} by {gap:.3g}"
    return best, what


def effects(params: Sequence[WideParam],
            run: Callable[[List[Dict[str, float]]], List[Dict[str, Any]]],
            widths: Dict[Tuple[str, str], float]) -> List[Effect]:
    """The parameters of ``params`` that matter to a plan, largest effect
    first: ``run`` rolls the plan out once per point, and two points differ in
    one parameter alone."""
    points = [{p.name: value} for p in params for value in (p.low, p.high)]
    records = run(points) if points else []
    found = []
    for i, param in enumerate(params):
        pair = records[2 * i:2 * i + 2]
        if len(pair) < 2:
            break
        size, what = _outcome_change(pair[0], pair[1], widths)
        if size >= _MATTERS_WIDTHS:
            found.append(Effect(param, size, what))
    return sorted(found, key=lambda e: -e.size)


def passes(done: StartRehearsal) -> bool:
    """Whether a plan rehearsed from the level's start wins in enough of a full
    set of draws and loses none."""
    share = float(CFG.continual_training_win_share)
    full = max(int(CFG.belief_joint_draws), 1)
    return len(done.wins) >= full and not done.lost and \
        sum(done.wins) >= share * len(done.wins) - 1e-9


def learn_reminder(done: StartRehearsal, held: bool) -> Optional[str]:
    """What a rehearsal from a training level's start that some draws fail
    calls for (``continual_training_learn_prompt``); None when it passes.

    Before the level is won (``held`` False) a plan no draw wins may be
    an experiment on its own, and gets no reminder.
    """
    if not CFG.continual_training_learn_prompt:
        return None
    won, num = sum(done.wins), len(done.wins)
    if passes(done) or (won == num and not done.lost) or \
            not (won or held):
        return None
    text = (f"{won} of {num} draws won, below the bar for leaving training. "
            if won < num else
            f"{done.lost} of {num} draws lost, so this plan does not leave "
            "training. ")
    find = ("Find what makes the failed draws differ from the won ones"
            if won else "Find what in your model stops the plan")
    return (text + find + ", test it in a training experiment, and update "
            "the model.")


def passing_plan(ctx: ToolContext) -> Optional[StartRehearsal]:
    """The latest plan that passes from the start of the level in progress on
    the model as it is now, or None."""
    now = ctx.knowledge_provider() if ctx.knowledge_provider else None
    return next((done for done in reversed(ctx.start_rehearsals)
                 if done.knowledge == now and passes(done)), None)


def line_key(step: Any, option: Any) -> Tuple[str, Tuple[float, ...], Any]:
    """What a plan line runs: its skill, its parameters, and for a Wait the
    outcome that ends it."""
    ends = ([
        sorted(str(a) for a in step.subgoal_atoms or ()),
        sorted(str(a) for a in step.subgoal_neg_atoms or ())
    ] if option.name == "Wait" else None)
    return (option.simple_str(), tuple(float(v) for v in option.params), ends)


def _entry_key(entry: Dict[str, Any]) -> Tuple[str, Tuple[float, ...], Any]:
    """:func:`line_key` of a skill call in the recording index."""
    skill = str(entry["skill"])
    ends = ([
        sorted(entry.get("expected") or ()),
        sorted(entry.get("expected_absent") or ())
    ] if skill.startswith("Wait(") else None)
    return skill, tuple(float(v) for v in entry["params"]), ends


def won_with_lines(lines: Sequence[Any], entries: Sequence[Dict[str, Any]],
                   episode_steps: Dict[int, int]) -> bool:
    """Whether an episode of the level was won from its first step by the plan
    whose line keys are ``lines``, in one request or in several.

    ``entries`` is the level's recording index and ``episode_steps`` the
    steps of each won episode. The win may come before the plan's last
    line. An episode with raw control, or with a skill that failed or
    stopped before the win, ran something else than the plan.
    """
    for episode, steps in episode_steps.items():
        ran = [
            e for e in entries
            if e.get("event") == "invoke" and e.get("episode") == episode
        ]
        if (ran and sum(int(e["steps"]) for e in ran) == steps
                and all(e["status"] == "succeeded" for e in ran[:-1])
                and [_entry_key(e) for e in ran] == list(lines[:len(ran)])):
            return True
    return False


def plays_passed_plan() -> bool:
    """Whether a passing plan must also win in the real level
    (``continual_training_play_passed_plan``)."""
    return bool(CFG.continual_training_play_passed_plan)


def plan_that_won(ctx: ToolContext) -> Optional[StartRehearsal]:
    """The latest plan that passes on the model as it is now and has won the
    level for real, or None."""
    now = ctx.knowledge_provider() if ctx.knowledge_provider else None
    won = ctx.won_for_real_provider
    if won is None:
        return None
    return next((done for done in reversed(ctx.start_rehearsals)
                 if done.knowledge == now and passes(done) and won(done)),
                None)


def _refuted(ctx: ToolContext) -> bool:
    """Whether a plan that passed on the model as it is now did not win for
    real."""
    now = ctx.knowledge_provider() if ctx.knowledge_provider else None
    return any(play.refutes and play.knowledge == now
               for play in ctx.start_plays)


def plan_to_play(ctx: ToolContext) -> Optional[StartRehearsal]:
    """The latest passing plan that is still to be played for real, or None:

    none passes, or one that passed on this model did not win.
    """
    if _refuted(ctx):
        return None
    now = ctx.knowledge_provider() if ctx.knowledge_provider else None
    return next(
        (done for done in reversed(ctx.start_rehearsals)
         if done.knowledge == now and passes(done) and not done.failed_for_real
         ), None)


_REFUTED = ("A plan that passed its rehearsal on this model did not win when "
            "it was played for real.")
PLAY_IT = ("Now play it for real: `play_passed_plan` resets the level and "
           "runs the plan from the start.")


def play_missing(ctx: ToolContext) -> Optional[str]:
    """Under ``continual_training_play_passed_plan``, what stands between the
    passing plans and a real win; None when one has won, or when none
    passes."""
    if not plays_passed_plan() or plan_that_won(ctx) is not None:
        return None
    if _refuted(ctx):
        return (f"{_REFUTED} So the model is wrong about that plan, and the "
                "recording is kept: find what differed, update and fit your "
                "model, and rehearse a whole plan again.")
    if plan_to_play(ctx) is None:
        return None
    return "A whole plan passed its rehearsal. " + PLAY_IT


def hold_can_end() -> bool:
    """Whether a hold can end without a passing plan
    (``continual_training_hold_step_share``)."""
    return float(CFG.continual_training_hold_step_share) < 1.0


def hold_spent(run_steps: int, step_cap: int) -> bool:
    """Whether the run has used the steps after which a hold ends without a
    passing plan."""
    share = float(CFG.continual_training_hold_step_share)
    return hold_can_end() and run_steps >= share * step_cap


def _best(ctx: ToolContext) -> Optional[str]:
    """How the best plan rehearsed from the start of the level in progress did
    on the model as it is now, or None without one."""
    now = ctx.knowledge_provider() if ctx.knowledge_provider else None
    tried = [done for done in ctx.start_rehearsals if done.knowledge == now]
    if not tried:
        return None
    best = max(tried,
               key=lambda done:
               (not done.lost, sum(done.wins) / max(len(done.wins), 1)))
    return (f"The best of {len(tried)} rehearsed from the start on the "
            f"current model won in {sum(best.wins)} of {len(best.wins)} "
            f"draws and lost {best.lost}.")


def shortfall(ctx: ToolContext) -> Optional[str]:
    """How far the won training level in progress is from its check, for the
    record; None once a whole plan has passed on a model that can act."""
    if _plan_missing(ctx) is None:
        return None
    if ctx.model_problem_provider is not None and \
            ctx.model_problem_provider() is not None:
        return "The model could not be used on a test level."
    if play_missing(ctx) is not None:
        return _REFUTED if _refuted(ctx) else (
            "A whole plan passed its rehearsal and was not played for real.")
    return _best(ctx) or ("No whole plan was rehearsed from the start on the "
                          "current model.")


def range_shortfall(ctx: ToolContext) -> str:
    """What the bar on the range checks still asks of the won training level in
    progress (``continual_prediction_training_bar``); empty when it is met,
    off, or the level is not the last training level."""
    if not (CFG.continual_prediction_range_check and
            CFG.continual_prediction_training_bar and ctx.range_bar_applies):
        return ""
    if not ctx.range_checks_loaded:
        # A resumed run starts with the checks its log holds.
        ctx.range_checks_loaded = True
        if not ctx.range_checks:
            ctx.range_checks.extend(prediction_range.load(ctx.log_dir))
    return prediction_range.shortfall(ctx.range_checks)


def untested_conditions(ctx: ToolContext) -> str:
    """The agent's conditions, and the bar on its range checks, that still hold
    the won training level in progress; empty when none does."""
    parts = []
    if ctx.goal_conditions_provider is not None:
        parts.append(ctx.goal_conditions_provider().short())
    parts.append(range_shortfall(ctx))
    return "; ".join(part for part in parts if part)


def missing(ctx: ToolContext) -> Optional[str]:
    """What the won training level in progress still waits for, and how to get
    there; None once nothing does.

    The conditions come first: an experiment on one can change the model
    a plan must pass on.
    """
    if ctx.goal_conditions_provider is not None:
        text = ctx.goal_conditions_provider().message()
        if text is not None:
            return text
    short = range_shortfall(ctx)
    if short:
        return ("Your model has not yet predicted enough of this level's "
                f"motions: {short}. While this level is held, reset it, "
                "rehearse and run motions of the goal's objects that differ "
                "from each other, and repair the model where a reading "
                "falls outside its range.")
    return _plan_missing(ctx)


def _plan_missing(ctx: ToolContext) -> Optional[str]:
    """What the whole plan of the won training level in progress still lacks;
    None once one has passed on a model that can act."""
    problem = (ctx.model_problem_provider()
               if ctx.model_problem_provider is not None else None)
    if problem is not None:
        return problem
    if plays_passed_plan():
        if plan_that_won(ctx) is not None:
            return None
        play = play_missing(ctx)
        if play is not None:
            return play
    elif passing_plan(ctx) is not None:
        return None
    text = _best(ctx) or (
        "Your model or its values changed after the last rehearsal from the "
        "start, so rehearse a whole plan again." if ctx.start_rehearsals else
        "No whole plan has been rehearsed from the start yet.")
    return (text + " In run_python, print(sim.reset().run(plan)). When no "
            "plan passes, reset the level, experiment, improve your "
            "model and rehearse again.")


def untested_effects(
        ctx: ToolContext, probe: Any, plan_text: str,
        draws: Sequence[Optional[Dict[str, float]]]) -> List[Effect]:
    """The parameters that the recordings have hardly narrowed and that change
    what ``plan_text`` does from the state ``probe`` is on, largest effect
    first; none when the model cannot say."""
    if ctx.param_ranges_provider is None or not plan_text:
        return []
    widths = ctx.feature_width_provider
    try:
        return effects(
            wide_params(draws, ctx.param_ranges_provider())[:_MAX_VARIED],
            lambda points: probe.run_points(plan_text, points, final=True),
            (widths() if widths is not None else None) or {})
    except Exception as e:  # pylint: disable=broad-except
        logging.info("Training check: no sensitivity check: %r", e)
        return []


def experiment_note(found: Sequence[Effect], passed: bool) -> Optional[str]:
    """What a rehearsal from the level's start says of the parameters ``found``
    (:func:`untested_effects`): which to measure, and how."""
    if not found:
        return None
    named = "; ".join(f"{effect.param.name} (from {effect.param.low:.3g} to "
                      f"{effect.param.high:.3g} it changes {effect.what})"
                      for effect in found)
    text = ("Your recordings have hardly narrowed parameters that change what "
            f"this plan does: {named}. ")
    if passed:
        return text + ("The plan passes here. The test level may be less "
                       "forgiving and " +
                       ("cannot be reset" if CFG.continual_test_losses_only
                        else "allows no experiment") + ", so weigh "
                       "measuring them before you go on. Running this plan "
                       "for real measures them.")
    return text + ("Running this plan for real, or its first lines, measures "
                   "them: reset, run it, update your model, and rehearse "
                   "again.")
