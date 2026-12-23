"""Task-evaluator verdict helpers."""
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pybullet

from predicators import utils
from predicators.agent_sdk.config import SessionConfig
from predicators.agent_sdk.tools.context import ToolContext
from predicators.run.conditions import DURING, END, START, condition_text
from predicators.run.episode import REST_TOL, REST_WINDOW, max_object_change
from predicators.structs import Action, State, Task, TaskEvaluator, \
    VLMPredicate

# A body moving more than this (metres a step, averaged over up to
# _MOVING_SPAN transitions) has not come to rest.
_MOVING_PER_STEP = 1e-3
_MOVING_SPAN = 5


def task_evaluator(task: Optional[Task]) -> Optional[TaskEvaluator]:
    """The rule that judges ``task``'s episodes: its own evaluator, or, for a
    task that has none, the goal-atom rule of ``BaseEnv.episode_terminated``
    (the episode ends, solved, once the goal atoms hold).

    None for a task with no goal atoms, or one whose goal a VLM judges.
    Rehearsals score their draws with it, so a task without an evaluator
    (Bridge, Boil) is judged by its own goal atoms; the agent's
    predicates need not express that goal (in EMPIRIC from assets they
    often do not). An env that adds a rule of its own outside the
    evaluator is judged more leniently here than in a real episode:
    Bridge also waits for the robot to clear the blocks and lets the
    structure settle before it counts.
    """
    if task is None:
        return None
    if task.evaluator is not None:
        return task.evaluator
    goal = set(task.goal)
    if not goal or any(
            isinstance(atom.predicate, VLMPredicate) for atom in goal):
        return None
    return TaskEvaluator(goal)


class _EvalStateCollector:
    """Per-step states + option labels of one rollout, for evaluator verdicts.

    The single collector behind every surface that scores a belief-sim
    rollout. The cascade certificate needs per-step states (topple-onset
    analysis); option-boundary states give garbage verdicts, so prefer
    the option model's ``last_trajectory`` and flag the verdict as
    coarse (``self.coarse``) when it is unavailable.
    """

    def __init__(self, option_model: Any, init_state: State) -> None:
        self._option_model = option_model
        self.states: List[State] = [init_state]
        self.labels: List[Any] = []
        # The action that led to each state after the first, None where the
        # model reports only where a skill ended.
        self.actions: List[Optional[Action]] = []
        self.coarse = False
        # Per plan line that ran, its index and how many states the rollout
        # had once it ended.
        self.line_ends: List[Tuple[int, int]] = []
        # Under ``continual_rehearsal_rest``, how many states the rollout
        # had where it won, at rest; what it did later does not count.
        self.won_at: Optional[int] = None

    def collect(self, outcome: Any) -> None:
        """Record one executed option's outcome.

        A skill that failed partway contributes the states it reached
        before failing (the option model's ``last_partial_trajectory``),
        as the real episode keeps them; one that took no action adds
        nothing.
        """
        if outcome.post_state is None:
            return
        opt = outcome.option
        label = (opt.name, tuple(o.name for o in opt.objects),
                 tuple(float(p) for p in opt.params))
        step_traj = getattr(self._option_model, "last_trajectory", None)
        if step_traj is None or len(step_traj.states) < 2:
            step_traj = getattr(self._option_model, "last_partial_trajectory",
                                None)
        pre_state = getattr(outcome, "pre_state", None)
        if step_traj is not None and len(step_traj.states) >= 2:
            self.states.extend(step_traj.states[1:])
            self.labels.extend([label] * len(step_traj.actions))
            self.actions.extend(step_traj.actions)
        elif getattr(outcome, "num_actions", None) == 0 and \
                pre_state is not None and \
                outcome.post_state.allclose(pre_state):
            return
        else:
            self.states.append(outcome.post_state)
            self.labels.append(label)
            self.actions.append(None)
            self.coarse = True

    def on_step(self, i: int, outcome: Any) -> None:
        """``execute_plan_forward`` ``on_step`` adapter."""
        self.collect(outcome)
        self.line_ends.append((i, len(self.states)))

    def first_terminal(self,
                       evaluator: Any,
                       prefix_states: Sequence[State],
                       count: Optional[int] = None) -> Optional[int]:
        """How many of the rollout's states lead up to the first one at which
        ``evaluator``, after ``prefix_states``, calls the episode terminated,
        won or lost; None when it never does. A real episode stops there, so a
        draw is judged on those states only. ``count`` reads the
        rollout's first ``count`` states alone.

        Found by halving: a terminal event, once in a trajectory, stays
        in every longer one.
        """
        prefix = list(prefix_states)
        low, high = 1, len(self.states) if count is None else count
        if not evaluator.terminated_trajectory(prefix + self.states[:high]):
            return None
        while low < high:
            middle = (low + high) // 2
            if evaluator.terminated_trajectory(prefix + self.states[:middle]):
                high = middle
            else:
                low = middle + 1
        return low

    def at_rest(self, count: int) -> bool:
        """Whether no object but the robot moved over the ``REST_WINDOW``
        transitions that led to the rollout's ``count``-th state."""
        if count <= REST_WINDOW:
            return False
        return all(
            max_object_change(
                self.states[at -
                            1], self.states[at], pose_only=True) <= REST_TOL
            for at in range(count - REST_WINDOW, count))

    def first_rest(self, evaluator: Any,
                   prefix_states: Sequence[State]) -> Optional[int]:
        """How many of the rollout's states lead up to the first one at which
        the episode, begun with ``prefix_states``, is over by the win rule and
        the scene is at rest."""
        seen = list(prefix_states)
        for count, state in enumerate(self.states, start=1):
            seen.append(state)
            if evaluator.terminated_trajectory(seen) and self.at_rest(count):
                return count
        return None

    def hold_until_rest(self, evaluator: Any, prefix_states: Sequence[State],
                        max_steps: int) -> None:
        """Go on after a plan that ends with the win rule met and something
        still moving: the robot holds its last command until the scene rests
        with the rule met, is lost, or ``max_steps`` actions ran."""
        hold = getattr(self._option_model, "hold_still", None)
        if (hold is None or self.coarse or not self.actions
                or self.actions[-1] is None):
            return
        seen = list(prefix_states) + self.states
        if (not evaluator.terminated_trajectory(seen)
                or any(evaluator.lost(state) for state in self.states)
                or self.first_rest(evaluator, prefix_states) is not None):
            return
        command = Action(self.actions[-1].arr.copy())
        for _ in range(max_steps):
            try:
                state = hold(self.states[-1], command)
            except (utils.EnvironmentFailure, pybullet.error) as e:
                logging.info("Holding still after a rehearsal stopped: %r", e)
                return
            self.states.append(state)
            self.actions.append(command)
            self.labels.append(self.labels[-1])
            seen.append(state)
            if evaluator.lost(state) or (self.at_rest(len(
                    self.states)) and evaluator.terminated_trajectory(seen)):
                return

    def judge(self,
              evaluator: Any,
              prefix_states: Sequence[State],
              prefix_labels: Sequence[Any],
              sim_env: Optional[Any] = None,
              rest: bool = False) -> Tuple[Dict[str, Any], Optional[int]]:
        """``evaluator``'s verdict on the episode, begun with the prefix, that
        the rollout goes on with, and how many of the rollout's states it has
        where it ends (None when it stays open).

        A state that loses the level before any win ends it, also when
        the scene comes back from it. Otherwise the win rule is read at
        the end of the rollout (:meth:`first_terminal`). With ``rest``,
        it is read at the first state that meets it at rest, and a loss
        before that state ends the episode; the verdict is still the one
        of the step at which the real level would end.
        """
        if rest:
            stop = self.first_rest(evaluator, prefix_states)
            before = self.states if stop is None else self.states[:stop]
            end = next((count for count, state in enumerate(before, start=1)
                        if evaluator.lost(state)), None)
            if end is None:
                end = self.first_terminal(evaluator, prefix_states, stop)
        else:
            stop = None
            end = first_loss(evaluator, self.states, prefix_states)
            if end is None:
                end = self.first_terminal(evaluator, prefix_states)
        upto = len(self.states) if end is None else end
        verdict = evaluate_states_with(
            evaluator,
            list(prefix_states) + self.states[:upto],
            list(prefix_labels) + self.labels[:upto - 1],
            sim_env=sim_env)
        if stop is not None and verdict["solved"]:
            self.won_at = stop
        return verdict, end

    def moving_at(self, count: int) -> bool:
        """Whether a body other than the robot was still moving at the
        rollout's ``count``-th state: over the last few transitions before it,
        some body's position changed by more than ``_MOVING_PER_STEP`` a step
        on average."""
        if count < 2:
            return False
        steps = min(_MOVING_SPAN, count - 1)
        last, first = self.states[count - 1], self.states[count - 1 - steps]
        names = {obj.name: obj for obj in first}
        for obj in last:
            if obj.type.name == "robot" or obj.name not in names:
                continue
            for feature in ("x", "y", "z"):
                if feature not in obj.type.feature_names:
                    continue
                change = abs(
                    float(last.get(obj, feature)) -
                    float(first.get(names[obj.name], feature)))
                if change > _MOVING_PER_STEP * steps:
                    return True
        return False

    def line_of(self, count: int) -> Optional[int]:
        """The plan line during which the rollout reached its ``count``-th
        state; None for the start state, which no line reached."""
        if count <= 1:
            return None
        for line, end in self.line_ends:
            if count <= end:
                return line
        # Past the last line: while the robot held still after it.
        return self.line_ends[-1][0] if self.line_ends else None


ConditionKey = Tuple[int, str, str]


def step_conditions(step: Any) -> List[Tuple[str, Any, bool]]:
    """The conditions one sketch step carries, as ``(kind, atom, absent)``:

    its start and during conditions and, as its end condition, the
    outcome it expects.
    """
    found: List[Tuple[str, Any, bool]] = []
    for kind, required, absent in (
        (START, step.start_atoms, step.start_neg_atoms),
        (DURING, step.during_atoms, step.during_neg_atoms),
        (END, step.subgoal_atoms, step.subgoal_neg_atoms),
    ):
        found.extend(
            (kind, atom, False) for atom in sorted(required or (), key=str))
        found.extend(
            (kind, atom, True) for atom in sorted(absent or (), key=str))
    return found


def score_conditions(sketch: Sequence[Any], collector: _EvalStateCollector,
                     failed_line: Optional[int]) -> Dict[ConditionKey, bool]:
    """Whether each condition of the plan lines that ran in one rollout held
    there, keyed by ``(line, kind, text)``.

    A start condition is read on the state its line starts from, a
    during-condition on every state the line reached, and an end
    condition on the state the line left, unless the line's skill failed
    (``failed_line``): it then left no outcome. A condition whose
    predicate raises on the model's state is left out.

    A rollout that won at rest before its plan's end (``won_at``) is read
    up to there: the episode is over, so a condition with no state left
    to break it counts as held.
    """
    held: Dict[ConditionKey, bool] = {}
    won_at = collector.won_at
    if won_at is not None:
        won_line = collector.line_of(won_at)
        assert won_line is not None
        for line in range(won_line, len(sketch)):
            for kind, atom, absent in step_conditions(sketch[line]):
                held[(line, kind, condition_text(atom, absent))] = True
    begin = 1
    for line, end in collector.line_ends:
        if line >= len(sketch) or (won_at is not None and begin >= won_at):
            break
        first = collector.states[begin - 1]
        ran = collector.states[begin:end]
        cut = won_at is not None and won_at < end
        if cut:
            ran = collector.states[begin:won_at]
        for kind, atom, absent in step_conditions(sketch[line]):
            if cut and kind == END:
                continue
            if kind == START:
                states = [first]
            elif kind == DURING:
                states = ran
            else:
                states = [] if line == failed_line else ran[-1:]
            if not states:
                continue
            try:
                ok = all(atom.holds(state) != absent for state in states)
            except Exception as e:  # pylint: disable=broad-except
                logging.info("Condition %s could not be read: %r", atom, e)
                continue
            held[(line, kind, condition_text(atom, absent))] = ok
        begin = end
    return held


def condition_table(
    draws: Sequence[Dict[ConditionKey, bool]]
) -> Dict[ConditionKey, Tuple[int, int]]:
    """Per condition, in how many of ``draws`` it held and in how many it was
    read (the line ran there)."""
    table: Dict[ConditionKey, Tuple[int, int]] = {}
    for held in draws:
        for key, ok in held.items():
            yes, ran = table.get(key, (0, 0))
            table[key] = (yes + int(ok), ran + 1)
    return table


def first_loss(
    evaluator: Any,
    states: Sequence[State],
    prefix_states: Sequence[State] = ()) -> Optional[int]:
    """How many of a rollout's ``states`` lead up to the first one that is a
    loss by itself (:meth:`TaskEvaluator.lost`), when the episode, begun with
    ``prefix_states``, has not ended before it; else None."""
    lost = next(
        (at for at, state in enumerate(states) if evaluator.lost(state)), None)
    if lost is None:
        return None
    seen = list(prefix_states)
    for state in states[:lost]:
        seen.append(state)
        if evaluator.terminated_trajectory(seen):
            return None
    return lost + 1


def evaluate_states_with(evaluator: Any,
                         states: Sequence[State],
                         step_options: Optional[Sequence[Any]],
                         sim_env: Optional[Any] = None) -> Dict[str, Any]:
    """Score a state/option-label sequence with a task's ``TaskEvaluator``.

    The single verdict surface: only booleans/scalars/reasons leave this
    function, never the evaluator object. Verdicts on belief-sim
    rollouts are exactly as trustworthy as the belief sim itself -
    including ``sim_env``, the belief env backing the rollout, passed
    through so physics-needing certificates (the domino counterfactual
    push probe) can probe with the same belief physics.
    ``note`` is the agent-facing sentence naming what a physics-
    replaying certificate simulated and on what substrate (see
    ``TaskEvaluator.verdict_note``); ``legitimate``/``reason`` are
    HARNESS-INTERNAL (logs), and ``terminated`` is agent-computable from
    the public goal atoms: agent-facing surfaces expose only the public
    (solved, reward) pair - the standard RL end-of-episode observables -
    so the agent must infer the scoring rules from the stated objective
    and the outcomes its rollouts earn.
    """
    ok, reason = evaluator._certify(states, step_options, sim_env=sim_env)  # pylint: disable=protected-access
    note_fn = getattr(evaluator, "verdict_note", None)
    note = note_fn(states, step_options, sim_env=sim_env) if note_fn else ""
    return {
        "terminated": evaluator.terminated_trajectory(states),
        "reward": evaluator.reward(states, step_options, sim_env=sim_env),
        "solved": evaluator.solved(states, step_options, sim_env=sim_env),
        "legitimate": ok,
        "reason": reason,
        # Agent-facing, unlike ``reason``: what a physics-replaying
        # certificate simulated (substrate and action), "" for a pure one.
        "note": note,
    }


def make_solved_check(
    evaluator: Any,
    sim_env: Optional[Any],
    on_reject: Optional[Callable[[float], None]] = None
) -> Callable[[List[State], List[Any], bool], Tuple[bool, str]]:
    """Build the evaluator gate used inside refinement searches.

    One policy for every surface (``BeliefProbe.refine`` and the
    explorer's refinement), so identical parameters can never get
    contradictory verdicts across tools: Only an explicit solved verdict
    on a full rollout passes. Missing per-step states and evaluator
    exceptions are unavailable checks, not task rejections or successful
    certificates. The search may keep sampling, but must never advertise
    those candidates as solved. ``on_reject`` is called with the
    rejected verdict's reward.
    """

    def solved_check(states: List[State], labels: List[Any],
                     coarse: bool) -> Tuple[bool, str]:
        if coarse:
            return False, "evaluator unavailable: per-step states missing"
        try:
            end = first_loss(evaluator, states) or len(states)
            v = evaluate_states_with(evaluator,
                                     states[:end],
                                     labels[:end - 1],
                                     sim_env=sim_env)
        except Exception as e:  # pylint: disable=broad-except
            logging.debug("In-search solved gate failed: %s", e)
            return False, f"evaluator unavailable: {type(e).__name__}"
        if v["solved"]:
            return True, ""
        if on_reject is not None:
            on_reject(v["reward"])
        return False, f"solved=False, reward={v['reward']:.2f}"

    return solved_check


def _sandbox_base(ctx: ToolContext) -> Optional[str]:
    """Host path of the agent-editable sandbox root.

    Resolves the sandbox base the same way the sampler-learning mixin
    does: the local sandbox lives under ``<log_dir>/sandbox``, the
    docker sandbox at ``ctx.sandbox_dir``, else the log dir itself.
    """
    if SessionConfig.from_cfg().use_local_sandbox and ctx.log_dir:
        return os.path.abspath(os.path.join(ctx.log_dir, "sandbox"))
    if ctx.sandbox_dir:
        return ctx.sandbox_dir
    return ctx.log_dir or None
