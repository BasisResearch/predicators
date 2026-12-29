"""The continual protocol loop: one agent, one environment, a scorecard.

See ``docs/protocol/design.md``. The run plays an env's levels in
order (its train tasks, then its test tasks). The only primitive is the
low-level env step; ``env.reset()`` is a step and a reset; skills are an
agent-side library invoked through the same session. Nothing in the
sandbox is charged. The harness never judges intent: it counts, records
and enforces the caps, and the ``RunCard`` is the result.

``ProtocolSession`` is the API a level player or an agent tool may call
(section 5.1). ``ContinualRun`` owns the level list, the episode runner,
the scorecard, the recordings and the resume path (section 6.6).
"""
from __future__ import annotations

import copy
import functools
import hashlib
import logging
import math
import os
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, \
    Set, Tuple

import numpy as np
from gym.spaces import Box

from predicators import utils
from predicators.approaches import ApproachFailure, ApproachTimeout, \
    BaseApproach
from predicators.code_sim_learning.model_state import memory_noise_note
from predicators.envs import BaseEnv
from predicators.observation_belief import BeliefFrame, atom_fractions, \
    belief_draw, change_point_belief, initial_frame_belief, likely_atoms, \
    smooth_frames, stand_fixed, stand_unmoved, with_motion
from predicators.observation_noise import ObservationNoise, noise_or_none, \
    step_rng
from predicators.rgbd import channel as rgbd
from predicators.rgbd import rgbd_tools, true_scene
from predicators.rgbd.perception import Command, Frame
from predicators.run import paths
from predicators.run.branch_view import BranchObserver
from predicators.run.conditions import DURING_PATIENCE, Conditions
from predicators.run.episode import EpisodeOver, EpisodeRunner, EpisodeState, \
    InvocationOutcome, StepOutcome, public_skill_failure
from predicators.run.interaction import RAW_CONTROL_DISALLOWED, \
    InteractionExecutor
from predicators.run.recording import RGBD_DIRNAME, LevelRecording, \
    restore_actions, sanitize_state, skill_record, states_close
from predicators.run.scorecard import EpisodeRecord, LevelCard, RunCard, \
    launch_claude_account
from predicators.settings import CFG
from predicators.start_poses import StartPoses
from predicators.structs import Action, Dataset, EnvironmentTask, \
    EpisodeEvaluation, GroundAtom, ParameterizedOption, Predicate, State, \
    Task, _Option, step_option_labels

LEVEL_ORDERS = ("train_then_test", "train_only", "test_only")


class RunEnded(Exception):
    """The run is over: a cap was hit, or the level player ended it."""

    def __init__(self, reason: str, note: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.note = note


class LevelOver(Exception):
    """A charged call was made on a level that is over (won or lost)."""


# The scorecard's end note of a run that ended while a won training level still
# waited for its whole-plan check.
HELD_NOTE = "held after training win, no passing rehearsal"


class LevelAlreadyWon(LevelOver):
    """A charged call was made on a level that is already won."""


class LevelLost(LevelOver):
    """A charged call was made on a level that ended in GAME_OVER with no reset
    available (section 4.6)."""


class ResetUnavailable(Exception):
    """The agent asked to reset a level that has no resets (section 4.6).

    Nothing is charged.
    """


class StepRefused(Exception):
    """The agent asked for a primitive step the robot cannot take in one step
    (``continual_raw_step_limit``).

    Nothing is charged.
    """


@dataclass(frozen=True)
class LevelSpec:
    """One level: a task of the env, with the goal the arm is shown."""
    index: int
    split: str
    task_idx: int
    env_task: EnvironmentTask
    task: Task

    @property
    def goal_strs(self) -> List[str]:
        """The goal atoms as sorted strings."""
        return sorted(str(a) for a in self.task.goal)


@dataclass(frozen=True)
class Ledger:
    """The pacing signal every tool result carries (section 5.1)."""
    level_index: int
    levels_total: int
    level_steps: int
    level_resets: int
    run_steps: int
    run_resets: int
    step_cap: int
    active_seconds: float
    # None when the run has no limit on its time; the footer then says
    # nothing of time.
    wall_clock_cap_seconds: Optional[float]
    # False on a level without resets (a test level, unless
    # continual_allow_test_resets): GAME_OVER ends it, lost.
    resets_allowed: bool = True
    # The episode in progress and, when the run puts a horizon on
    # episodes (continual_episode_horizon), that horizon: exhausting it
    # is GAME_OVER, which on a level without resets loses the level, so
    # the footer names it. None by default since 2026-09-06: the pooled
    # cap is the only step budget.
    episode_steps: int = 0
    horizon: Optional[int] = None

    @property
    def steps_remaining(self) -> int:
        """Steps left under the pooled cap."""
        return max(0, self.step_cap - self.run_steps)

    @property
    def episode_steps_remaining(self) -> Optional[int]:
        """Steps left in the episode before its horizon, if there is one."""
        if self.horizon is None:
            return None
        return max(0, self.horizon - self.episode_steps)

    def footer(self) -> str:
        """One line for tool results."""
        if self.wall_clock_cap_seconds is None:
            active = ""
        else:
            active = (f"; active {self.active_seconds / 3600.0:.2f}/"
                      f"{self.wall_clock_cap_seconds / 3600.0:.0f} h")
        if self.horizon is None:
            episode = ""
        else:
            ends = ("; it ends the level" if not self.resets_allowed else "")
            episode = (f"; episode {self.episode_steps}/{self.horizon} steps "
                       f"to its horizon{ends}")
        return (f"[ledger] level {self.level_index + 1}/{self.levels_total}; "
                f"steps {self.level_steps} this level, {self.run_steps} "
                f"this run, {self.steps_remaining} remaining; resets "
                f"{self.level_resets} this level, {self.run_resets} this "
                f"run{'' if self.resets_allowed else ' (none on this level)'}"
                f"{episode}{active}")


def wall_clock_cap_seconds() -> Optional[float]:
    """The run's limit on its active time, or None without one."""
    hours = CFG.continual_wall_clock_hours
    return float(hours) * 3600.0 if hours else None


@dataclass(frozen=True)
class ProtocolObservation:
    """The analogue of ARC's frame (section 5.2)."""
    state: EpisodeState
    reason: str
    level: LevelSpec
    frame: State
    atoms: Set[GroundAtom]
    evaluation: Optional[EpisodeEvaluation]
    ledger: Ledger
    skills: List[ParameterizedOption]
    # The execution-time belief beside the raw frame
    # (continual_belief_frame); None when off, exact, or the truth.
    belief: Optional[BeliefFrame] = None
    # Whether the level is won and waits for a whole plan that wins in
    # rehearsal (continual_training_whole_plan_check).
    held: bool = False
    # How far the last training level that opened without such a plan was
    # from it (continual_training_hold_step_share); empty when none did.
    unproven: str = ""
    # The file name of this step's camera frame
    # (continual_rgbd_observation).
    rgbd_frame: Optional[str] = None
    # The agent's own conditions which that level left untested
    # (continual_goal_conditions_check); empty when none.
    untested: str = ""


@dataclass(frozen=True)
class InvocationResult:
    """A skill invocation plus the protocol's view of it."""
    outcome: InvocationOutcome
    expected: Set[GroundAtom]
    missing: Set[GroundAtom]
    render: Optional[str]
    # Atoms the caller expected to be absent that hold afterwards.
    present: Set[GroundAtom] = field(default_factory=set)
    # Under the belief (continual_belief_frame): the fraction of belief
    # draws on which each atom the caller named holds; missing/present
    # are then the likelihood test's verdicts (below one half).
    fractions: Dict[GroundAtom, float] = field(default_factory=dict)

    @property
    def diverged(self) -> bool:
        """Whether the observed outcome differs from the expected one."""
        return bool(self.missing) or bool(self.present)

    @property
    def status(self) -> str:
        """The invoked skill controller's termination status."""
        return self.outcome.status


@dataclass(frozen=True)
class PolicyRunOutcome:
    """What running a closed-loop policy through the session produced."""
    steps: int
    invocations: int
    # "succeeded" (the policy ran out of plan), "failed" (it raised) or
    # "interrupted" (the episode ended: WIN or GAME_OVER).
    status: str
    reason: str
    episode_state: EpisodeState


def build_levels(env: BaseEnv, arm: str) -> List[LevelSpec]:
    """The env's levels in protocol order (section 4.1)."""
    order = CFG.continual_levels
    assert order in LEVEL_ORDERS, order
    specs: List[LevelSpec] = []
    if order in ("train_then_test", "train_only"):
        for i, env_task in enumerate(env.get_train_tasks()):
            specs.append(
                LevelSpec(len(specs), "train", i, env_task, env_task.task))
    if order in ("train_then_test", "test_only"):
        for i, env_task in enumerate(env.get_test_tasks()):
            # The oracle plans on the env's own goal; every other arm
            # sees the alternative goal, as run_testing does.
            shown = env_task if arm == "oracle" else \
                env_task.replace_goal_with_alt_goal()
            specs.append(LevelSpec(len(specs), "test", i, env_task,
                                   shown.task))
    return specs


# An arm joint may move in one primitive step at most this many times its
# velocity limit over the step's duration (see ContinualRun._raw_step_problem).
_RAW_STEP_SLACK = 2.0


def _step_change_limits(env: Optional[BaseEnv]) -> List[Tuple[Any, float]]:
    """Each arm joint ``env`` reports a velocity limit for, with the most it
    may move in one primitive step: ``_RAW_STEP_SLACK`` times that limit over
    the step's simulated duration.

    Empty when ``env`` reports neither.
    """
    joints = getattr(env, "joint_speed_limits", None)
    seconds = getattr(env, "seconds_per_step", None)
    if not callable(joints) or not callable(seconds):
        return []
    step = float(seconds())
    if step <= 0.0:
        return []
    return [(joint, _RAW_STEP_SLACK * joint.speed * step)
            for joint in joints()]


class ProtocolSession:
    """The env-facing API of the protocol (section 5.1).

    Every charged call counts, records, checks the caps and may raise
    ``RunEnded``; ``LevelOver`` (``LevelAlreadyWon``, ``LevelLost``),
    ``ResetUnavailable``, ``StepRefused`` and ``EpisodeOver`` are the
    protocol errors a caller must handle.
    """

    def __init__(self, run: "ContinualRun") -> None:
        self._run = run
        self._data_listener: Optional[Callable[[], None]] = None
        self.executor = InteractionExecutor(self)

    # -- The arm's data hook -------------------------------------------------

    def on_data_changed(self, listener: Optional[Callable[[], None]]) -> None:
        """Register (``None`` clears) the arm's callback for every charged call
        that changed the level's recording: a step, a reset, an invocation or a
        policy run, whether it returned or raised.

        The arm refreshes what it exposes over ``level_episodes`` from
        it (section 5.3), so the data the agent reads inside a round is
        the recording as it stands, not a snapshot from the round's
        start. A failing listener is logged and never fails the call.
        """
        self._data_listener = listener

    def _charged(self) -> Tuple[int, int]:
        card = self._run.card
        return card.total_steps, card.total_resets

    def _notify_if_changed(self, before: Tuple[int, int]) -> None:
        if self._data_listener is None or self._charged() == before:
            return
        # The step the agent is left at always has a frame.
        self._run.rgbd_frame()
        try:
            self._data_listener()
        except Exception:  # pylint: disable=broad-except
            logging.exception("[Continual] the arm's data listener failed; "
                              "its data is stale until the next charged call")

    # -- env.* ---------------------------------------------------------------

    def observe(self) -> ProtocolObservation:
        """The current observation.

        Free.
        """
        return self._run.observation()

    def joint_draws(
        self,
        num: int,
        fresh: bool = False,
        changes: Sequence[Dict[str, float]] = ()
    ) -> List[Tuple[Dict[str, float], State]]:
        """``num`` joint draws of the belief at the current decision point.

        Free. Each draw pairs one draw of the parameter belief with a
        state draw carrying the memory those parameters imply (see
        :meth:`ContinualRun.joint_draws`); the draws are fixed per
        decision point, so candidates compared there share them.
        ``fresh`` draws new parameters and states instead, fixed per
        decision point as well, for an estimate the selection of a
        candidate on the common draws does not bias. ``changes`` appends
        one draw each, a common draw with those parameters changed.
        """
        return self._run.joint_draws(num, fresh=fresh, changes=changes)

    def branch_observer(self, start: State, from_observation: bool,
                        draw: int) -> BranchObserver:
        """What the agent would observe during one draw of a rehearsal (see
        :meth:`ContinualRun.branch_observer`).

        Free.
        """
        return self._run.branch_observer(start, from_observation, draw)

    def joint_atom_fractions(self, num: int) -> Dict[GroundAtom, float]:
        """The fraction of ``num`` joint draws at the current decision point on
        which each atom holds.

        Free.
        """
        runner, lv = self._run._require_level()  # pylint: disable=protected-access
        rng = step_rng(
            CFG.seed,
            lv.index,
            self._run._episode_index(),  # pylint: disable=protected-access
            runner.num_steps,
            (3, ))
        return self._run.joint_atom_fractions(num, rng)

    def observed_draws(self, num: int) -> List[State]:
        """``num`` draws of the current state from the observations alone (see
        :meth:`ContinualRun.observed_draws`).

        Free.
        """
        return self._run.observed_draws(num)

    def memory_noise_note(self, redraws: int) -> Optional[str]:
        """Which entries of the model's memory another draw of the observation
        noise changes (see :meth:`ContinualRun.memory_noise_note`).

        Charges nothing.
        """
        return self._run.memory_noise_note(redraws)

    def episode_prefix(self,
                       smoothed: bool = False
                       ) -> Tuple[List[State], List[Any]]:
        """The current episode's frames and step labels so far.

        Free. The frames are the agent's observed views, or with
        ``smoothed`` the state factor's mean at each step; the labels
        name each recorded action's option (None for a primitive step).
        """
        return self._run.episode_prefix(smoothed)

    def observe_truth(self) -> ProtocolObservation:
        """The current observation with the true state as its frame.

        Free. For the reference arms only (the oracle plans and acts on
        the truth); an agent arm's tools never call it.
        """
        return self._run.observation(truth=True)

    def step(self, action: Action) -> StepOutcome:
        """One primitive action.

        One step. Refused with ``StepRefused`` under
        ``continual_raw_step_limit`` when an arm joint would move
        farther than the robot can in a step; nothing is charged then.
        """
        before = self._charged()
        try:
            return self._run.step(action)
        finally:
            self._notify_if_changed(before)

    def reset(self, note: str = "") -> ProtocolObservation:
        """Restart the current level.

        Starts a new environment episode on the same level. For continual
        agents this is a tool call within the current conversation round;
        it does not end that round or start a new conversation.

        One step plus one reset. Refused with ``ResetUnavailable`` on a
        level without resets (see ``resets_allowed``); nothing is
        charged then.
        """
        before = self._charged()
        try:
            return self._run.reset(note)
        finally:
            self._notify_if_changed(before)

    def end_run(self, note: str = "") -> None:
        """End the run for this env."""
        raise RunEnded("agent_ended", note)

    # -- skills.* ------------------------------------------------------------

    def list_skills(self) -> List[ParameterizedOption]:
        """The skill library."""
        return self._run.skills

    def invoke(self,
               option: _Option,
               expected: Optional[Set[GroundAtom]] = None,
               note: str = "",
               expected_absent: Optional[Set[GroundAtom]] = None,
               conditions: Optional[Conditions] = None) -> InvocationResult:
        """One skill invocation.

        ``conditions`` are the plan line's own: a start condition that
        does not hold leaves the skill unstarted, charging no step, and
        a during-condition that fails stops it.
        """
        before = self._charged()
        try:
            return self._run.invoke(option, expected or set(), note,
                                    expected_absent or set(), conditions)
        finally:
            self._notify_if_changed(before)

    def execute_plan(
        self,
        plan: Sequence[_Option],
        expected: Optional[Sequence[Set[GroundAtom]]] = None,
        stop_on_divergence: bool = True,
        note: str = "",
        expected_absent: Optional[Sequence[Set[GroundAtom]]] = None
    ) -> List[InvocationResult]:
        """Execute a plan by invoking its skills in order (section 5.1)."""
        results: List[InvocationResult] = []
        for i, option in enumerate(plan):
            exp = set(expected[i]) if expected is not None else set()
            absent = set(expected_absent[i]) if expected_absent else set()
            result = self.invoke(option, exp, note, absent)
            results.append(result)
            if result.status != "succeeded":
                break
            if stop_on_divergence and result.diverged:
                break
        return results

    # -- Level data for the arm ---------------------------------------------

    @property
    def levels(self) -> List[LevelSpec]:
        """The run's level list."""
        return self._run.levels

    def observed_tasks(self) -> List[Task]:
        """Reached tasks initialized from recorded public observations.

        Do not expose ``LevelSpec.task.init`` to agents: it is the
        evaluator's clean state, not a sample from the declared
        observation channel. Reuse episode zero's cached draw, including
        after a reset or resume.
        """
        tasks = []
        for k in range(self.level_index + 1):
            episodes = (self.level_episodes() if k == self.level_index else
                        self.previous_level_episodes(k))
            if not episodes or not episodes[0]["states"]:
                raise RuntimeError(f"No initial observation for level {k}")
            initial = self._run.level_initial_frame(
                k, [ep["states"] for ep in episodes if ep["states"]])
            tasks.append(self._run.observed_task(k, episodes[-1], initial))
        return tasks

    def forget_views(self) -> None:
        """Observe every recorded step anew, after the arm changed how it
        tracks objects in the camera frames."""
        self._run.forget_views()

    def opening_frame(self) -> Any:
        """The camera frame that opened the episode in progress, as the arm's
        perception reads it."""
        return self._run.opening_frame()

    def rgbd_dirs(self) -> List[str]:
        """Where the camera frames of the levels reached so far are; empty
        without ``continual_rgbd_observation``."""
        return self._run.rgbd_dirs()

    def execution_step_budget(self) -> int:
        """Remaining primitive actions before the next real execution cap."""
        ledger = self._run.ledger()
        episode = ledger.episode_steps_remaining
        return (ledger.steps_remaining if episode is None else min(
            ledger.steps_remaining, episode))

    @property
    def level_index(self) -> int:
        """The index of the level in progress."""
        return self._run.level_index

    @property
    def resets_allowed(self) -> bool:
        """Whether ``reset`` is available on the level in progress: always on a
        train level, on a test level only under ``continual_allow_test_resets``
        (section 4.6)."""
        return self._run.resets_allowed()

    @property
    def env_predicates(self) -> Set[Predicate]:
        """The env's own predicates; an observation lists their atoms first,
        apart from the arm's invented ones."""
        return self._run.env_predicates

    @property
    def action_space(self) -> Box:
        """The env's action space, the shape ``step`` takes."""
        return self._run.action_space

    @property
    def action_spec(self) -> Dict[str, Any]:
        """Observable actuator interface, without scene or dynamics data."""
        return self._run.action_spec

    def level_card(self) -> LevelCard:
        """The scorecard of the level in progress."""
        return self._run.level_card()

    def level_episodes(self) -> List[Dict[str, Any]]:
        """The episodes of the level in progress: ``states``, ``actions``,
        ``end``, ``reward``, ``terminated``, ``index``."""
        return self._run.level_episodes()

    def previous_level_episodes(self,
                                level_index: int) -> List[Dict[str, Any]]:
        """A finished level's episodes, read from its recording."""
        return self._run.previous_level_episodes(level_index)

    def previous_level_index_entries(self,
                                     level_index: int) -> List[Dict[str, Any]]:
        """A finished level's recording index."""
        return self._run.previous_level_index_entries(level_index)

    def index_entries(self) -> List[Dict[str, Any]]:
        """The recording index of the level in progress."""
        return self._run.index_entries()

    def start_draws(self, num: int) -> List[State]:
        """``num`` draws of where the bodies of the level in progress start."""
        return self._run.start_draws(num)

    def release_level(self, unproven: str = "", untested: str = "") -> None:
        """End the hold on the won level in progress (see
        ``continual_training_whole_plan_check``); ``unproven`` says how far it
        was from a passing plan, when none passed, and ``untested`` names the
        agent's conditions that still held it."""
        self._run.release_level(unproven, untested)

    def record_last_try(self, record: Dict[str, Any]) -> None:
        """Keep on the scorecard, at once, what the try before a give-up played
        and how it ended (``continual_last_try``)."""
        self._run.record_last_try(record)

    def record_plan_play(self, record: Dict[str, Any], new: bool) -> None:
        """Keep on the scorecard a real play of a plan that passed its
        rehearsal (``continual_training_play_passed_plan``): a ``new`` one, or
        how the last one ended."""
        self._run.record_plan_play(record, new)

    def last_try_used(self) -> bool:
        """Whether the run has had its try before a give-up, on any level."""
        return any(lv.last_try is not None for lv in self._run.card.levels)

    def check_caps(self) -> None:
        """End the run when its steps or its time are used up, for a player
        that works on without an environment step."""
        self._run.check_caps()

    def skill_record(self) -> Dict[str, Tuple[int, int]]:
        """Per skill name, how many of this run's real calls of it, over every
        level so far, succeeded and how many failed; a call an episode's end
        interrupted counts as neither."""
        try:
            current: Optional[int] = self.level_index
        except EpisodeOver:
            current = None  # between levels, or after the last
        finished = len(self.levels) if current is None else current
        entries = [
            entry for level in range(finished)
            for entry in self.previous_level_index_entries(level)
        ] + (self.index_entries() if current is not None else [])
        record: Dict[str, Tuple[int, int]] = {}
        for entry in entries:
            if entry.get("event") != "invoke":
                continue
            name = str(entry.get("skill", "")).split("(", 1)[0]
            done, failed = record.get(name, (0, 0))
            if entry.get("status") == "succeeded":
                record[name] = (done + 1, failed)
            elif entry.get("status") == "failed":
                record[name] = (done, failed + 1)
        return record

    def run_policy(self,
                   policy: Callable[[State], Action],
                   note: str = "") -> PolicyRunOutcome:
        """Step a closed-loop policy until it ends or the episode does.

        Skill invocations are detected from the option each action
        carries, so a policy built from an option plan is recorded
        exactly as the same plan sent through ``execute_plan``.
        """
        before = self._charged()
        try:
            return self._run.run_policy(policy, note)
        finally:
            self._notify_if_changed(before)

    # -- Bookkeeping hooks for the sandbox side ------------------------------

    def record_sandbox(self, key: str, delta: float = 1.0) -> None:
        """Accumulate a sandbox-usage counter on the current level."""
        self._run.record_sandbox(key, delta)

    def render(self, tag: str) -> Optional[str]:
        """Save a render of the current state; returns its path."""
        return self._run.render(tag)

    @property
    def abstract_predicates(self) -> Set[Predicate]:
        """Predicates used for abstraction and divergence checks."""
        return self._run.predicates

    @abstract_predicates.setter
    def abstract_predicates(self, preds: Set[Predicate]) -> None:
        self._run.predicates = preds


class ContinualRun:
    """One env run under the continual protocol."""

    def __init__(
            self,
            env: BaseEnv,
            approach: BaseApproach,
            level_player: Any,
            skills: Optional[Sequence[ParameterizedOption]] = None) -> None:
        self._env = env
        self._approach = approach
        self._level_player = level_player
        self._arm = approach.get_name()
        # The observation-noise channel (predicators/observation_noise.py),
        # None when observations are exact. Observed views are cached per
        # (level, episode, step) so the free observe(), an invocation's
        # atoms and the data file all show the one draw of that step.
        self._noise = noise_or_none(ObservationNoise.from_cfg())
        self._observed_views: Dict[Tuple[int, int, int], State] = {}
        # What nothing has moved since the exact first observation
        # (continual_exact_first_observation): the reader of the current
        # episode's observations, and the poses it kept after each step.
        self._start_poses_key: Optional[Tuple[int, int]] = None
        self._start_poses: Optional[StartPoses] = None
        self._start_poses_at: List[Dict[str, Dict[str, float]]] = []
        self._model_state_key: Optional[Any] = None
        self._model_state_tracker: Optional[Any] = None
        self._model_state_count = 0
        # The joint belief's per-draw memory: one tracker per parameter
        # draw, rebuilt when the level, episode, model or belief changes.
        self._draw_trackers: List[Optional[Any]] = []
        self._draw_tracker_key: Optional[Any] = None
        self._draw_tracker_count = 0
        # The memory under other draws of the observation noise
        # (memory_noise_note): one tracker per re-draw.
        self._redraw_trackers: List[Optional[Any]] = []
        self._redraw_tracker_key: Optional[Any] = None
        self._redraw_tracker_count = 0
        # The state factor's mean per (level, episode) and step, for the
        # smoothed episode prefix a rehearsal is scored on.
        self._prefix_cache: Dict[Tuple[int, int], Dict[int, State]] = {}
        # A level's pooled initial frame, keyed by the level and the
        # opening frames each of its episodes had (level_initial_frame).
        self._initial_cache: Dict[Tuple[int, Tuple[int, ...]],
                                  BeliefFrame] = {}
        # The execution-time belief (observation_belief.py) rides on a
        # declared channel only: with exact observations the frame is
        # the belief, and an undeclared channel is the agent's problem.
        self._belief_on = (bool(CFG.continual_belief_frame)
                           and self._noise is not None
                           and self._noise.declared)
        self._run_id = utils.get_config_path_str()
        self._levels = build_levels(env, self._arm)
        if skills is None:
            skills = _skill_library(env, approach)
        self._skills = sorted(skills, key=lambda o: o.name)
        # The episodes of finished levels, for the camera view of a step.
        self._earlier_episodes: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._rgbd: Optional[rgbd.RGBDChannel] = None
        if CFG.continual_rgbd_observation:
            rgbd.check_supported(self._arm, self._skills)
            true_scene.clear_true_scenes()
        self._predicates: Set[Predicate] = set(env.predicates)
        # One directory per run (predicators/run/paths.py): the scorecard,
        # the level recordings, the agent's files and the video.
        self._run_dir = paths.run_dir()
        self._card_path = paths.scorecard_path(self._run_dir)
        self._card = self._load_or_new_card()
        self._session = ProtocolSession(self)
        self._runner: Optional[EpisodeRunner] = None
        self._level_env: Optional[BaseEnv] = None
        self._fresh_env: Optional[BaseEnv] = None
        self._recording: Optional[LevelRecording] = None
        self._level_episodes: List[Dict[str, Any]] = []
        self._current: Optional[int] = None
        self._replaying = False
        # While a resume applies the steps its action log holds past the
        # checkpoint: they are charged and recorded, but already logged.
        self._logged_tail = False
        # While a skill runs, terminal index entries wait until after the
        # invocation's own entry so the index reads in order.
        self._in_invocation = False
        self._pending_terminal: Optional[Dict[str, Any]] = None
        self._tick = time.time()
        self._env_seconds_at_tick = 0.0
        self._steps_since_flush = 0

    # -- Public state ----------------------------------------------------

    @property
    def card(self) -> RunCard:
        """The scorecard."""
        return self._card

    @property
    def card_path(self) -> str:
        """Where the scorecard is written."""
        return self._card_path

    @property
    def run_dir(self) -> str:
        """The run's directory: scorecard, level recordings, agent files."""
        return self._run_dir

    @property
    def session(self) -> ProtocolSession:
        """The session handed to the level player."""
        return self._session

    @property
    def env_predicates(self) -> Set[Predicate]:
        """The env's own predicates."""
        return set(self._env.predicates)

    @property
    def action_space(self) -> Box:
        """The env's action space."""
        return self._env.action_space

    @property
    def action_spec(self) -> Dict[str, Any]:
        """The low-level control contract, shared by all agent arms."""
        # pylint: disable=import-outside-toplevel,protected-access
        from predicators.envs.pybullet_env import PyBulletEnv

        space = self.action_space
        spec: Dict[str, Any] = {"shape": list(space.shape)}
        for name, values in (("low", space.low), ("high", space.high)):
            bounds = values.astype(object)
            bounds[~np.isfinite(values)] = None
            spec[name] = bounds.tolist()
        if isinstance(self._env, PyBulletEnv):
            robot = self._env._pybullet_robot
            spec.update({
                "robot":
                robot.get_name(),
                "joint_names":
                robot.arm_joint_names,
                "control":
                "absolute joint position targets in joint_names "
                "order (radians for revolute joints, metres for prismatic "
                "joints); any trailing mobile-base controls are dx, dy, "
                "dtheta in metres, metres, radians",
                "physics_steps_per_action":
                CFG.pybullet_sim_steps_per_action,
            })
        if CFG.continual_raw_step_limit:
            limits = _step_change_limits(self._env)
            if limits:
                # Rounded down, so a step of the shown size is allowed.
                spec["max_change_per_step"] = {
                    joint.name: math.floor(limit * 1e4) / 1e4
                    for joint, limit in limits
                }
        return spec

    @property
    def skills(self) -> List[ParameterizedOption]:
        """The skill library."""
        return list(self._skills)

    @skills.setter
    def skills(self, options: Sequence[ParameterizedOption]) -> None:
        self._skills = sorted(options, key=lambda o: o.name)

    @property
    def predicates(self) -> Set[Predicate]:
        """Predicates used for abstraction and divergence checks."""
        return set(self._predicates)

    @predicates.setter
    def predicates(self, preds: Set[Predicate]) -> None:
        self._predicates = set(preds)
        if self._runner is not None:
            self._runner.predicates = self._predicates

    @property
    def levels(self) -> List[LevelSpec]:
        """The level list."""
        return list(self._levels)

    # -- The loop --------------------------------------------------------

    def run(self) -> RunCard:
        """Play the levels in order until the run ends."""
        logging.info(
            "[Continual] run %s: %d levels, step cap %d, wall-clock cap "
            "%s, scorecard %s", self._run_id, len(self._levels),
            self._card.step_cap, "none" if self._card.wall_clock_cap is None
            else f"{self._card.wall_clock_cap / 3600.0:.0f} h",
            self._card_path)
        try:
            while True:
                k = self._card.current_level_index()
                if k is None:
                    raise RunEnded("all_levels_won")
                self.check_caps()
                self._begin_level(k)
                lv = self._card.levels[k]
                try:
                    # A resume can finish the level from its logged steps.
                    if lv.held or not (lv.won or lv.lost):
                        self._level_player.play_level(self._session)
                finally:
                    self._end_level(k)
                if lv.lost:
                    raise RunEnded(
                        "level_lost", f"level {k + 1} ended in GAME_OVER "
                        "with no reset available")
                if not lv.won:
                    raise RunEnded(
                        "level_not_won",
                        "the level player returned without winning the level")
        except RunEnded as e:
            self._finish(e.reason, e.note)
        except BaseException:
            # Leave the card resumable: no end reason, latest counts.
            self._flush()
            raise
        return self._card

    # -- Session operations ---------------------------------------------

    def belief(self) -> Optional[BeliefFrame]:
        """The execution-time belief over the current frame: the observed views
        of the episode so far, smoothed per object over the frames it rested
        through (:func:`observation_belief.smooth_frames`).

        None when the belief is off (``continual_belief_frame``), the
        channel is exact or undeclared, or no episode is open.
        """
        if not self._belief_on or not self._level_episodes:
            return None
        _, lv = self._require_level()
        belief = self._belief_over(self._latest_views(), lv.index,
                                   self._unmoved_poses())
        return replace(belief, frame=self._execution_frame(belief.frame))

    def observed_draws(self, num: int) -> List[State]:
        """``num`` draws of the current state from the observed views alone,
        with no memory a model infers; the view itself, once, where the channel
        leaves no belief over it.

        The draws are fixed per decision point.
        """
        runner, lv = self._require_level()
        if not self._belief_on or not self._level_episodes:
            return [
                self._observed(runner.observation(), lv.index,
                               self._episode_index(), runner.num_steps)
            ]
        belief = self._belief_over(self._latest_views(), lv.index,
                                   self._unmoved_poses())
        rng = step_rng(CFG.seed, lv.index, self._episode_index(),
                       runner.num_steps, (8, ))
        return [belief_draw(belief, rng) for _ in range(num)]

    @staticmethod
    def _views_needed() -> int:
        """How many of the latest frames a belief reads."""
        needed = max(int(CFG.continual_belief_window), 1)
        if CFG.continual_belief_velocities:
            needed = max(needed, int(CFG.continual_belief_velocity_frames))
        return needed

    def _latest_views(self) -> List[State]:
        """The latest observed views of the episode, as many as a belief reads,
        oldest first."""
        _, lv = self._require_level()
        episode = self._level_episodes[-1]
        states = episode["states"][-self._views_needed():]
        offset = len(episode["states"]) - len(states)
        return [
            self._observed(s, lv.index, episode["episode"], offset + k)
            for k, s in enumerate(states)
        ]

    def _read_start_poses(self) -> Optional[StartPoses]:
        """The reader of which bodies nothing has moved since the current
        episode's exact first observation, brought up to its latest one; None
        without that observation."""
        if self._noise is None or not self._noise.exact_first or \
                not self._level_episodes:
            return None
        _, lv = self._require_level()
        episode = self._level_episodes[-1]
        key = (lv.index, episode["episode"])
        if key != self._start_poses_key or self._start_poses is None:
            self._start_poses_key = key
            self._start_poses = StartPoses(self._noise)
            self._start_poses_at = []
        states = episode["states"]
        for index in range(len(self._start_poses_at), len(states)):
            self._start_poses.step(
                self._observed(states[index], lv.index, episode["episode"],
                               index))
            self._start_poses_at.append(self._start_poses.poses())
        return self._start_poses

    def _unmoved_poses(self, step: int = -1) -> Dict[str, Dict[str, float]]:
        """The exact poses of the bodies nothing had moved by ``step`` of the
        current episode (default: its latest)."""
        if self._read_start_poses() is None or not self._start_poses_at:
            return {}
        return self._start_poses_at[step]

    def _belief_over(
            self, views: Sequence[State], level: int,
            unmoved: Mapping[str, Mapping[str, float]]) -> BeliefFrame:
        """The belief over the last of ``views``, the latest observed views of
        an episode on ``level``, oldest first; without the model's memory.

        ``unmoved`` gives the bodies known to stand at an exact pose.
        """
        assert self._noise is not None
        window = max(int(CFG.continual_belief_window), 1)
        frames = list(views)[-window:]
        if int(CFG.belief_joint_draws) > 0:
            belief = change_point_belief(
                frames, self._noise, window,
                float(CFG.continual_belief_motion_hazard))
        else:
            belief = smooth_frames(frames, self._noise, window,
                                   float(CFG.continual_belief_sigmas))
        belief = stand_fixed(belief, self._approach.fixed_object_poses(level),
                             self._noise)
        belief = stand_unmoved(belief, unmoved)
        if CFG.continual_belief_velocities:
            count = max(int(CFG.continual_belief_velocity_frames), 1)
            belief = with_motion(belief,
                                 list(views)[-count:],
                                 self._seconds_per_step(),
                                 bool(CFG.continual_belief_velocity_per_axis))
        return belief

    def branch_observer(self, start: State, from_observation: bool,
                        draw: int) -> BranchObserver:
        """What the agent would observe during draw ``draw`` of a rehearsal
        that starts from ``start`` (see :class:`BranchObserver`).

        The draw's frames go through the same steps as real ones: the
        noise channel, the belief, and the memory the model infers at
        the values the agent has. ``from_observation`` says that the
        draw starts at the current step, so its frames follow the
        episode's. Otherwise the first of them is a view of ``start``
        itself. The noise is fixed per decision point and draw.
        """
        runner, lv = self._require_level()
        level, episode, now = lv.index, self._episode_index(), runner.num_steps
        deployed = self._approach.rule_parameter_values()

        # A draw from the current step goes on with what the episode's
        # frames say of the bodies that have not moved. One from the level's
        # start opens an episode, so its first view is exact.
        reader = self._read_start_poses() if from_observation else None
        unmoved = reader.fork() if reader is not None else None
        opens = not from_observation and self._starts_level(start)
        if opens and self._noise is not None:
            unmoved = StartPoses(self._noise)

        def observe(state: State, step: int) -> State:
            bare = copy.copy(state)
            bare.latent = None
            view = self._view_of(bare,
                                 step_rng(CFG.seed, level, episode, now,
                                          (6, draw, step)),
                                 first=opens and step == 0)
            if unmoved is not None:
                unmoved.step(view)
            return view

        def believe(views: List[State]) -> State:
            if not self._belief_on:
                return views[-1]
            return self._belief_over(
                views, level,
                unmoved.poses() if unmoved is not None else {}).frame

        views: List[State] = []
        tracker = None
        if from_observation:
            views = self._latest_views()
            # Advances the shared tracker to the current step.
            self._execution_frame(views[-1])
            if self._model_state_tracker is not None:
                tracker = self._model_state_tracker.fork()
        elif self._approach.model_state_revision() is not None:
            tracker = self._approach.make_latent_tracker()
        observer = BranchObserver(
            views, observe, believe, tracker,
            lambda: self._approach.joint_draw_scope(deployed),
            self._views_needed())
        if not from_observation:
            observer.step(start, None)
            if tracker is not None and start.latent is not None:
                tracker.resume(start.latent)
        return observer

    def _starts_level(self, state: State) -> bool:
        """Whether ``state`` has every body where the exact first observation
        of the level in progress shows it, with the same readings."""
        if self._noise is None or not self._noise.exact_first or \
                not self._level_episodes:
            return False
        _, lv = self._require_level()
        episode = self._level_episodes[-1]
        first = self._observed(episode["states"][0], lv.index,
                               episode["episode"], 0)
        by_name = {obj.name: obj for obj in state}
        return all(obj.name in by_name and abs(
            float(first.get(obj, feat)) -
            float(state.get(by_name[obj.name], feat))) <= 1e-6 for obj in first
                   for feat in obj.type.feature_names
                   if self._noise.is_pose(obj.type, feat)
                   or self._noise.feature_sigma(obj.type, feat) > 0.0)

    def level_initial_frame(self, level: int,
                            episodes: Sequence[Sequence[State]]) -> State:
        """Level ``level``'s initial state as the agent sees it, from its
        episodes' observed views (``episodes``, each oldest first): episode
        zero's first frame, or under ``continual_pooled_level_init`` with the
        belief on, the pooled belief over every episode's opening frames
        (:func:`observation_belief.initial_frame_belief`)."""
        if not (CFG.continual_pooled_level_init and self._belief_on):
            return episodes[0][0].copy()
        return self._level_initial_belief(level, episodes).frame.copy()

    def _level_initial_belief(
            self, level: int,
            episodes: Sequence[Sequence[State]]) -> BeliefFrame:
        """The pooled belief over level ``level``'s initial state."""
        assert self._noise is not None
        window = max(int(CFG.continual_belief_window), 1)
        key = (level, tuple(min(len(frames), window) for frames in episodes))
        cached = self._initial_cache.get(key)
        if cached is None:
            cached = initial_frame_belief(
                episodes, self._noise, window,
                float(CFG.continual_belief_motion_hazard))
            self._initial_cache[key] = cached
        belief = stand_fixed(cached, self._approach.fixed_object_poses(level),
                             self._noise)
        # The first observation gives the exact start.
        start = StartPoses(self._noise)
        start.step(episodes[0][0])
        return stand_unmoved(belief, start.poses())

    def start_draws(self, num: int) -> List[State]:
        """Draws of the initial state of the level in progress, from the pooled
        belief over its episodes' opening frames.

        None without that belief (see :meth:`level_initial_frame`).
        Repeated calls return the same draws while no opening frame is
        added.
        """
        if not (CFG.continual_pooled_level_init and self._belief_on):
            return []
        _, lv = self._require_level()
        episodes = [
            ep["states"] for ep in self.level_episodes() if ep["states"]
        ]
        if not episodes:
            return []
        belief = self._level_initial_belief(lv.index, episodes)
        rng = step_rng(CFG.seed, lv.index, 0, 0, (5, ))
        return [belief_draw(belief, rng) for _ in range(num)]

    def release_level(self, unproven: str = "", untested: str = "") -> None:
        """End the hold on the won level in progress: the next level opens once
        its player returns.

        ``unproven`` says how far the level was from a passing plan,
        when none passed, and ``untested`` names the agent's conditions
        that still held it.
        """
        _, lv = self._require_level()
        assert lv.held
        self._tick_clock()
        lv.held = False
        lv.opened_unproven = unproven
        lv.opened_untested = untested
        self._close_episode("level_over")
        self._index({
            "event": "level_released",
            "episode": self._episode_index(),
            "level_steps": lv.steps,
            "held_steps": lv.held_steps,
            "held_resets": lv.held_resets,
            "held_seconds": round(lv.held_wall_clock),
            "unproven": unproven,
        })
        logging.info(
            "[Continual] won level %d: %s after %d more steps, %d resets and "
            "%.0f s", lv.index + 1,
            f"opened with no passing whole plan ({unproven})"
            if unproven else "a whole plan passed its rehearsal",
            lv.held_steps, lv.held_resets, lv.held_wall_clock)
        if untested:
            logging.info("[Continual] won level %d: conditions untested: %s",
                         lv.index + 1, untested)
        self._flush()

    def record_last_try(self, record: Dict[str, Any]) -> None:
        """Set the level's ``last_try`` record and write the scorecard."""
        # The level may have ended in the try, so its card is read directly.
        _, lv = self._require_level()
        lv.last_try = dict(record)
        self._index({
            "event": "last_try",
            "episode": self._episode_index(),
            "level_steps": lv.steps,
            **record,
        })
        self._flush()

    def record_plan_play(self, record: Dict[str, Any], new: bool) -> None:
        """Add to the level's ``plan_plays``, or replace the last of them, and
        write the scorecard."""
        _, lv = self._require_level()
        if new:
            lv.plan_plays.append(dict(record))
        else:
            lv.plan_plays[-1] = dict(record)
        self._index({
            "event": "plan_play",
            "episode": self._episode_index(),
            "level_steps": lv.steps,
            **record,
        })
        self._flush()

    def _raw_step_problem(self, runner: EpisodeRunner,
                          action: Action) -> Optional[str]:
        """Why the robot cannot take the primitive ``action`` in one step from
        where it is, or None.

        Under ``continual_raw_step_limit`` an arm joint may move by at
        most ``_RAW_STEP_SLACK`` times its velocity limit over the
        step's simulated duration. None when the check is off, the
        episode is over, or the level's env reports no joint limits.
        """
        if not CFG.continual_raw_step_limit or \
                runner.episode_state is not EpisodeState.NOT_FINISHED:
            return None
        current = getattr(runner.observation(), "joint_positions", None)
        if current is None:
            return None
        targets = np.asarray(action.arr, dtype=float)
        problems = []
        for joint, limit in _step_change_limits(self._level_env):
            k = joint.action_index
            if k >= min(len(targets), len(current)):
                continue
            move = abs(float(targets[k]) - float(current[k]))
            # The slack forgives a float32 action's rounding at the limit.
            if move > limit + 1e-6:
                problems.append(f"{joint.name} by {move:.3f} {joint.unit} "
                                f"(limit {limit:.3f})")
        if not problems:
            return None
        return ("Step refused, nothing charged: the action moves " +
                ", ".join(problems) + " in one step. A joint can move at "
                "most twice its velocity limit over a step's duration "
                "(max_change_per_step in the action space). In one step the "
                "position controller drives the arm straight to the target "
                "in joint space, faster than the robot can move, through "
                "whatever lies in the way. Move in smaller steps, or use a "
                "skill, which plans its path.")

    def _seconds_per_step(self) -> float:
        """The simulated seconds one env step covers on the current level, 0
        when its env does not say."""
        seconds = getattr(self._level_env, "seconds_per_step", None)
        return float(seconds()) if callable(seconds) else 0.0

    def joint_draws(
        self,
        num: int,
        rng: Optional[np.random.Generator] = None,
        fresh: bool = False,
        changes: Sequence[Dict[str, float]] = (),
    ) -> List[Tuple[Dict[str, float], State]]:
        """``num`` joint draws ``(theta_i, x_t_i)`` of the belief.

        ``theta_i`` is draw ``i`` of the approach's parameter belief
        (the empty dict when it has none, which leaves the deployed
        values); ``x_t_i`` is a draw of the state factor (the observed
        frame when the channel is exact) whose ``latent`` is the memory
        a tracker bound to ``theta_i`` built over the observed episode
        prefix. The default generator is keyed by the decision point, so
        repeated calls there return the same draws. ``fresh`` samples
        new parameter draws from the belief (and new states), with their
        own trackers. ``changes`` appends one more draw each: draw ``j``
        (the ``j``-th change takes the ``j``-th draw, in turn) at the
        changed parameter values, from the same state, with the memory
        those values imply.
        """
        runner, lv = self._require_level()
        if rng is None:
            rng = step_rng(CFG.seed, lv.index, self._episode_index(),
                           runner.num_steps, (4, ) if fresh else (2, ))
        belief = self.belief()
        if belief is None:
            frame = self._execution_frame(
                self._observed(runner.observation(), lv.index,
                               self._episode_index(), runner.num_steps))
        params_belief = self._approach.parameter_belief()
        count = max(int(num), 1)
        params: List[Dict[str, float]] = []
        if params_belief is not None:
            params = (params_belief.sample(rng, count)
                      if fresh else params_belief.draw_dicts())
        if not params:
            params = [{}]
        trackers = (self._fresh_draw_trackers(params) if fresh else
                    self._joint_draw_trackers(params_belief, params))
        draws: List[Tuple[Dict[str, float], State]] = []
        for i in range(count):
            theta = dict(params[i % len(params)])
            state = (belief_draw(belief, rng)
                     if belief is not None else frame.copy())
            tracker = trackers[i % len(trackers)] if trackers else None
            if tracker is not None and not tracker.failed:
                state.latent = copy.deepcopy(tracker.latent)
            draws.append((theta, state))
        changed = [({
            **draws[j % count][0],
            **change
        }, draws[j % count][1].copy()) for j, change in enumerate(changes)]
        if changed:
            trackers = self._fresh_draw_trackers([t for t, _ in changed])
            for (_, state), tracker in zip(changed, trackers):
                if tracker is not None and not tracker.failed:
                    state.latent = copy.deepcopy(tracker.latent)
        return draws + changed

    def _joint_draw_trackers(
            self, params_belief: Optional[Any],
            params: List[Dict[str, float]]) -> List[Optional[Any]]:
        """One memory tracker per parameter draw, advanced over the observed
        prefix of the current episode (see :meth:`_execution_frame`)."""
        revision = self._approach.model_state_revision()
        if revision is None or not self._level_episodes:
            return []
        _, lv = self._require_level()
        episode = self._level_episodes[-1]
        digest = None
        if params_belief is not None:
            draws = np.ascontiguousarray(params_belief.draws)
            digest = hashlib.sha256(
                repr(params_belief.names).encode() +
                draws.tobytes()).hexdigest()
        key = (lv.index, episode["episode"], revision, digest)
        if key != self._draw_tracker_key:
            self._draw_tracker_key = key
            self._draw_trackers = [
                self._approach.make_latent_tracker(params=theta)
                for theta in params
            ]
            self._draw_tracker_count = 0
        states, actions = episode["states"], episode["actions"]
        for index in range(self._draw_tracker_count, len(states)):
            observed = self._observed(states[index], lv.index,
                                      episode["episode"], index)
            for tracker in self._draw_trackers:
                if tracker is not None:
                    tracker.attach(observed,
                                   None if index == 0 else actions[index - 1])
        self._draw_tracker_count = len(states)
        return self._draw_trackers

    def memory_noise_note(self, redraws: int) -> Optional[str]:
        """Which entries of the model's memory end different when its update
        runs over the current episode under ``redraws`` other draws of the
        observation noise (see :func:`model_state.memory_noise_note`); None
        when none does, the observations are exact or the model keeps no
        memory.

        Each re-draw perturbs the episode's true states with its own
        generator, as the channel draws the agent's frames, so it shows
        what the agent's rule would have inferred from frames it could
        as well have seen. The text names memory entries alone. With
        cameras it perturbs the agent's own tracks, since a comparison
        with the true states would show the agent its perception errors.
        """
        revision = self._approach.model_state_revision()
        if (self._noise is None or redraws <= 0 or revision is None
                or not self._level_episodes):
            return None
        runner, lv = self._require_level()
        episode = self._level_episodes[-1]
        key = (lv.index, episode["episode"], revision, int(redraws))
        if key != self._redraw_tracker_key:
            self._redraw_tracker_key = key
            self._redraw_trackers = [
                self._approach.make_latent_tracker()
                for _ in range(int(redraws))
            ]
            self._redraw_tracker_count = 0
        states, actions = episode["states"], episode["actions"]
        for index in range(self._redraw_tracker_count, len(states)):
            action = None if index == 0 else actions[index - 1]
            source = states[index] if self._rgbd is None else self._observed(
                states[index], lv.index, episode["episode"], index)
            for k, tracker in enumerate(self._redraw_trackers):
                if tracker is None or tracker.failed:
                    continue
                view = self._noise.perturb(source,
                                           step_rng(CFG.seed, lv.index,
                                                    episode["episode"], index,
                                                    (7, k)),
                                           first=index == 0)
                if CFG.continual_belief_velocities:
                    sim_state = getattr(view, "simulator_state", None)
                    if isinstance(sim_state, dict):
                        sim_state.pop("body_velocities", None)
                tracker.attach(view, action)
        self._redraw_tracker_count = len(states)
        # The memory the agent's own frames gave.
        current = self._execution_frame(
            self._observed(runner.observation(), lv.index,
                           self._episode_index(), runner.num_steps))
        if current.latent is None:
            return None
        others = [
            tracker.latent for tracker in self._redraw_trackers
            if tracker is not None and not tracker.failed
            and tracker.latent is not None
        ]
        if not others:
            return None
        return memory_noise_note(current.latent, others, len(states))

    def episode_prefix(self,
                       smoothed: bool = False
                       ) -> Tuple[List[State], List[Any]]:
        """The current episode's frames and step labels (see
        :meth:`ProtocolSession.episode_prefix`)."""
        _, lv = self._require_level()
        if not self._level_episodes:
            return [], []
        episode = self._level_episodes[-1]
        states, actions = episode["states"], episode["actions"]
        frames = [
            self._observed(state, lv.index, episode["episode"], k)
            for k, state in enumerate(states)
        ]
        if smoothed and self._noise is not None:
            window = max(int(CFG.continual_belief_window), 1)
            cache = self._prefix_cache.setdefault(
                (lv.index, episode["episode"]), {})
            smooth: List[State] = []
            for k in range(len(frames)):
                if k not in cache:
                    cache[k] = stand_unmoved(
                        change_point_belief(
                            frames[max(0, k - window + 1):k + 1], self._noise,
                            window, float(CFG.continual_belief_motion_hazard)),
                        self._unmoved_poses(k)).frame
                smooth.append(cache[k])
            frames = smooth
        return frames, list(step_option_labels(actions))

    def _fresh_draw_trackers(
            self, params: List[Dict[str, float]]) -> List[Optional[Any]]:
        """Trackers for fresh parameter draws, built over the observed prefix
        now (not cached)."""
        if self._approach.model_state_revision() is None or \
                not self._level_episodes:
            return []
        _, lv = self._require_level()
        episode = self._level_episodes[-1]
        trackers = [
            self._approach.make_latent_tracker(params=theta)
            for theta in params
        ]
        states, actions = episode["states"], episode["actions"]
        for index, state in enumerate(states):
            observed = self._observed(state, lv.index, episode["episode"],
                                      index)
            for tracker in trackers:
                if tracker is not None:
                    tracker.attach(observed,
                                   None if index == 0 else actions[index - 1])
        return trackers

    def joint_atom_fractions(
            self, num: int,
            rng: np.random.Generator) -> Dict[GroundAtom, float]:
        """The fraction of ``num`` joint draws on which each atom holds, each
        draw read under its own parameters and memory; atoms that hold on no
        draw are absent."""
        counts: Dict[GroundAtom, int] = {}
        draws = self.joint_draws(num, rng)
        for theta, state in draws:
            with self._approach.joint_draw_scope(theta):
                atoms = utils.abstract(state, self._predicates)
            for atom in atoms:
                counts[atom] = counts.get(atom, 0) + 1
        return {atom: n / len(draws) for atom, n in counts.items()}

    def _condition_atoms(self, runner: EpisodeRunner,
                         lv: LevelCard) -> Set[GroundAtom]:
        """The atoms a plan line's own conditions are read on, at the current
        step: the agent's predicates on the state belief's frame when there is
        one (its estimate over the last frames, so one frame's noise does not
        break a condition), else on the agent's view; either with the memory
        the model infers."""
        view = self._observed(runner.observation(), lv.index,
                              self._episode_index(), runner.num_steps)
        belief = self.belief()
        frame = belief.frame if belief is not None else view
        return runner.abstract(self._execution_frame(frame))

    def _execution_frame(self, state: State) -> State:
        """Attach inferred memory without altering recorded or true frames.

        Replay only unseen observations. A model edit, refit, episode
        reset or resume starts a new tracker over the observed episode
        prefix. This uses the same cached noise draws as the agent's
        data.
        """
        revision = self._approach.model_state_revision()
        if revision is None or not self._level_episodes:
            return state
        _, lv = self._require_level()
        episode = self._level_episodes[-1]
        key = (lv.index, episode["episode"], revision)
        if key != self._model_state_key:
            self._model_state_key = key
            self._model_state_tracker = self._approach.make_latent_tracker()
            self._model_state_count = 0
        tracker = self._model_state_tracker
        if tracker is None:
            return state
        states, actions = episode["states"], episode["actions"]
        for index in range(self._model_state_count, len(states)):
            observed = self._observed(states[index], lv.index,
                                      episode["episode"], index)
            tracker.attach(observed,
                           None if index == 0 else actions[index - 1])
        self._model_state_count = len(states)
        if tracker.failed:
            return state
        inferred = state.copy()
        inferred.latent = tracker.latent
        return inferred

    def observation(self, *, truth: bool = False) -> ProtocolObservation:
        """The protocol observation of the current level.

        ``truth`` hands out the true state as the frame: the reference
        arms' view (the oracle is the exact-perception upper bound),
        never an agent's, which sees the sanitized view and, under the
        observation-noise channel, its draw.
        """
        runner, lv = self._require_level()
        true_state = runner.observation()
        frame = true_state if truth else self._observed(
            true_state, lv.index, self._episode_index(), runner.num_steps)
        if not truth:
            frame = self._execution_frame(frame)
        belief = None if truth else self.belief()
        if belief is not None and not CFG.continual_uncertainty_decisions:
            frame = belief.frame
        elif belief is not None and belief.velocities:
            # A rollout staged from the frame continues the motion the
            # belief sees, at its estimate.
            frame = frame.copy()
            sim_state = frame.simulator_state
            source = belief.frame.simulator_state
            if isinstance(sim_state, dict) and isinstance(source, dict):
                sim_state["body_velocities"] = dict(source["body_velocities"])
        evaluation = None
        if runner.episode_state is not EpisodeState.NOT_FINISHED:
            evaluation = runner.evaluate()
        return ProtocolObservation(
            state=runner.episode_state,
            reason=runner.reason,
            level=self._levels[lv.index],
            frame=frame,
            # The protocol's own view stays on the true state.
            atoms=utils.abstract(true_state, self._env.predicates),
            evaluation=evaluation,
            ledger=self.ledger(),
            skills=self.skills,
            belief=belief,
            held=lv.held,
            unproven=next((past.opened_unproven
                           for past in reversed(self._card.levels[:lv.index])
                           if past.opened_unproven), ""),
            rgbd_frame=None if truth else self.rgbd_frame(),
            untested=next((past.opened_untested
                           for past in reversed(self._card.levels[:lv.index])
                           if past.opened_untested), ""),
        )

    def rgbd_dirs(self) -> List[str]:
        """Where the camera frames of the levels reached so far are."""
        if self._rgbd is None or self._current is None:
            return []
        return [
            os.path.join(paths.level_dir(self._run_dir, k), RGBD_DIRNAME)
            for k in range(self._current + 1)
        ]

    def rgbd_frame(self) -> Optional[str]:
        """The file name of the current step's camera frame, stored now if it
        is not yet; None without the RGB-D channel."""
        if self._rgbd is None:
            return None
        runner, _ = self._require_level()
        return self._store_frame(runner.num_steps, runner.observation())

    def _store_frame(self, step: int, state: State) -> str:
        """Store the camera frame of ``step`` of the current episode, unless it
        is there, while the world stands at that step's true ``state``; its
        file name."""
        assert self._rgbd is not None
        _, lv = self._require_level()
        coordinates = (lv.index, self._episode_index(), step)
        name = rgbd.frame_name(*coordinates)
        path = os.path.join(self.rgbd_dirs()[-1], name)
        if not os.path.isfile(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            rgbd.save_frame(
                path,
                self._rgbd.capture(state, step_rng(CFG.seed, *coordinates)))
        return name

    def ledger(self) -> Ledger:
        """The current ledger."""
        _, lv = self._require_level()
        return Ledger(
            level_index=lv.index,
            levels_total=self._card.levels_total,
            level_steps=lv.steps,
            level_resets=lv.resets,
            run_steps=self._card.total_steps,
            run_resets=self._card.total_resets,
            step_cap=self._card.step_cap,
            active_seconds=self._active_seconds(),
            wall_clock_cap_seconds=self._card.wall_clock_cap,
            resets_allowed=self.resets_allowed(),
            episode_steps=(self._runner.num_steps
                           if self._runner is not None else 0),
            horizon=(self._runner.horizon
                     if self._runner is not None else None),
        )

    def step(self, action: Action) -> StepOutcome:
        """One charged primitive step."""
        runner, _ = self._require_open_level()
        problem = self._raw_step_problem(runner, action)
        if problem is not None:
            raise StepRefused(problem)
        # The runner's step listener charges and records the step.
        outcome = runner.step(action)
        if self._steps_since_flush >= CFG.continual_flush_every_steps:
            self._flush()
        self.check_caps()
        return outcome

    def reset(self, note: str = "", by: str = "agent") -> ProtocolObservation:
        """A charged reset of the current level."""
        runner, lv = self._require_open_level()
        if by == "agent" and not self.resets_allowed():
            raise ResetUnavailable(
                f"level {lv.index + 1} ({self._levels[lv.index].split}) has "
                "no resets: the level ends with its episode")
        self._close_episode("reset" if by == "agent" else by)
        runner.finish()
        if by == "agent":
            lv.steps += 1
            lv.resets += 1
            if lv.held:
                lv.held_steps += 1
                lv.held_resets += 1
        else:
            lv.harness_resets += 1
        spec = self._levels[lv.index]
        runner.reset(spec.split, spec.task_idx)
        self._open_episode(by)
        render = self.render(f"ep{self._episode_index():03d}_reset")
        self._index({
            "event": "reset",
            "by": by,
            "episode": self._episode_index(),
            "note": note,
            "state": runner.episode_state.value,
            "level_steps": lv.steps,
            "render": render,
        })
        self._flush()
        self.check_caps()
        return self.observation()

    def _observed(self, state: State, level: int, episode: int,
                  step: int) -> State:
        """The agent's view of ``state``, the true state at ``step`` of
        ``episode`` on ``level``.

        Never the true object: the view is the recording's sanitized
        form of the state (the observable data plus the robot's own
        joint data, no privileged block, no engine handles), so what a
        partially observable env hides (boil's heat) reaches neither the
        agent's data nor the belief simulator it seeds from a frame.
        Under exact observations that is all; otherwise the channel
        draws the step's noise on top, keyed by the run seed and the
        step's coordinates, so a replayed or resumed run observes the
        same frames. Either way the view is cached so every reader of
        one step (the free observe, the invocation's atoms, the data
        file) sees one object.
        """
        key = (level, episode, step)
        view = self._observed_views.get(key)
        if view is None:
            if self._rgbd is not None:
                view = self._camera_view(state, *key)
            else:
                view = self._view_of(state,
                                     step_rng(CFG.seed, level, episode, step),
                                     first=step == 0)
            self._observed_views[key] = view
        return view

    def _camera_view(self, state: State, level: int, episode: int,
                     step: int) -> State:
        """What the agent has of ``state`` through its cameras: the mask ids,
        and the features its own perception tracks once it has one."""
        assert self._rgbd is not None
        view = self._rgbd.view(state)
        tracks = self._approach.object_tracks()
        if tracks is None:
            return view
        states = self._episode_states(level, episode)
        # The newest step is observed before the recording has it.
        poses = tracks.poses(
            level, episode, step, lambda k: self._perception_frame(
                state if k == step else states[k], level, episode, k),
            functools.partial(self._perception_action, level, episode))
        return rgbd.tracked_state(view, poses, tracks.perception.features)

    def _episode_states(self, level: int, episode: int) -> Sequence[State]:
        """The true states of a recorded episode."""
        return self._recorded_episode(level, episode)["states"]

    def _perception_action(self, level: int, episode: int,
                           step: int) -> Command:
        """What the robot was commanded at a step, for the agent's
        perception."""
        actions = self._recorded_episode(level, episode)["actions"]
        if step < len(actions):
            action = actions[step]
        else:
            # The newest step is observed before the recording has it.
            action = self._require_level()[0].trajectory()[1][step]
        if isinstance(action, Action):
            return Command(action.arr, skill_record(action, 0))
        return Command(action["arr"], action.get("skill"))

    def _recorded_episode(self, level: int, episode: int) -> Dict[str, Any]:
        """A recorded episode: its true states, and its actions."""
        if level == self._current:
            return next(ep for ep in self._level_episodes
                        if ep["episode"] == episode)
        key = (level, episode)
        if key not in self._earlier_episodes:
            rec = LevelRecording(paths.level_dir(self._run_dir, level))
            try:
                episodes = rec.read_episodes()
            finally:
                rec.close()
            for ep in episodes:
                self._earlier_episodes[(level, ep["episode"])] = ep
        return self._earlier_episodes[key]

    def _perception_frame(self, state: State, level: int, episode: int,
                          step: int) -> Frame:
        """The stored camera frame of a step, for the agent's perception."""
        assert self._rgbd is not None
        path = os.path.join(paths.level_dir(self._run_dir,
                                            level), RGBD_DIRNAME,
                            rgbd.frame_name(level, episode, step))
        if not os.path.isfile(path):
            # Only the step the world stands at can still be captured.
            runner, lv = self._require_level()
            assert (level, episode, step) == (lv.index, self._episode_index(),
                                              runner.num_steps), path
            self.rgbd_frame()
        view = self._rgbd.view(state)
        robot = next(obj for obj in view if obj.type.name == "robot")
        objects = [obj for obj in view if obj is not robot]
        return Frame(views=rgbd_tools.load_frame(path),
                     mask_ids={
                         obj.name: int(view.get(obj, rgbd.MASK_FEATURE))
                         for obj in objects
                     },
                     robot={
                         f: float(view.get(robot, f))
                         for f in robot.type.feature_names
                     },
                     type_of={obj.name: obj.type.name
                              for obj in objects},
                     path=path)

    def opening_frame(self) -> Frame:
        """The camera frame that opened the episode in progress."""
        _, lv = self._require_level()
        episode = self._level_episodes[-1]
        return self._perception_frame(episode["states"][0], lv.index,
                                      episode["episode"], 0)

    def forget_views(self) -> None:
        """Drop every observed view and what was derived from one."""
        self._observed_views.clear()
        self._initial_cache.clear()
        self._prefix_cache.clear()
        self._model_state_key = None
        self._draw_tracker_key = None
        self._redraw_tracker_key = None

    def observed_task(self, level: int, episode: Dict[str, Any],
                      initial: State) -> Task:
        """Level ``level``'s task as the agent holds it, from its observed
        ``initial`` state.

        ``episode`` is the latest one. An arm that tracks objects names
        their poses in frames of its own, so its goal test and its win
        rule go through the harness's private translation, which the
        opening of that episode fixes.
        """
        task = self._levels[level].task
        if self._approach.object_tracks() is None:
            return replace(task, init=initial)
        true_opening = self._episode_states(level, episode["index"])[0]
        true_scene.set_true_scene(level, true_opening, episode["states"][0])
        return true_scene.tracked_task(task, initial, level)

    def _view_of(self,
                 state: State,
                 rng: np.random.Generator,
                 first: bool = False) -> State:
        """What the agent observes of ``state``, with the channel's noise drawn
        from ``rng``: a true state without cameras, or a state of its model.

        ``first`` is for the observation that opens an episode.
        """
        if self._noise is None:
            return sanitize_state(state)
        view = self._noise.perturb(state, rng, first)
        if CFG.continual_belief_velocities:
            # No reading shows a body's velocity.
            sim_state = getattr(view, "simulator_state", None)
            if isinstance(sim_state, dict):
                sim_state.pop("body_velocities", None)
        return view

    def invoke(self,
               option: _Option,
               expected: Set[GroundAtom],
               note: str,
               expected_absent: Optional[Set[GroundAtom]] = None,
               conditions: Optional[Conditions] = None) -> InvocationResult:
        """One charged skill invocation with an optional expected outcome and
        the plan line's conditions on the skill itself."""
        runner, lv = self._require_open_level()
        # Execution starts from a fresh grounding. The caller's
        # applicability check ran on its observed frame and may have left
        # memory behind (a singleton option pins the state it was checked
        # on), and a grounding executed before keeps caches from that
        # execution; neither belongs to this invocation, which runs on
        # the true state.
        fresh = option.parent.ground(list(option.objects), option.params)
        # Wait targets are declarative plan inputs, not controller caches.
        # Dropping them makes a counted Wait run to its cap even when the
        # same annotated rehearsal would stop on the target condition.
        wait_atoms: Optional[Callable[[], Set[GroundAtom]]] = None
        if fresh.name == "Wait":
            for key, atoms in (("wait_target_atoms", expected),
                               ("wait_target_neg_atoms", expected_absent
                                or set())):
                targets = option.memory.get(key, atoms)
                if targets:
                    fresh.memory[key] = set(targets)
                    if CFG.continual_wait_reads_observation:
                        wait_atoms = functools.partial(self._condition_atoms,
                                                       runner, lv)
        conditions = conditions or Conditions()
        broken = (conditions.broken_start(self._condition_atoms(runner, lv)) if
                  (conditions.start or conditions.start_absent) else [])
        failing = 0

        def monitor() -> Optional[str]:
            # A during-condition stops the skill once it has failed on
            # DURING_PATIENCE steps in a row.
            nonlocal failing
            now = conditions.broken_during(self._condition_atoms(runner, lv))
            failing = failing + 1 if now else 0
            if failing < DURING_PATIENCE:
                return None
            return "during-condition failed: " + "; ".join(now)

        self._in_invocation = True
        try:
            if broken:
                outcome = runner.unstarted_option(
                    fresh,
                    "start condition did not hold: " + "; ".join(broken))
            else:
                outcome = runner.run_option(
                    fresh, monitor if
                    (conditions.during or conditions.during_absent) else None,
                    wait_atoms)
        finally:
            self._in_invocation = False
        lv.skill_invocations += 1
        if outcome.status == "failed":
            lv.failed_skill_invocations += 1
        # The agent's atoms are read off its own view; ``env_atoms`` below
        # keeps the protocol's true view in the index.
        atoms_after = runner.abstract(
            self._observed(outcome.observation, lv.index,
                           self._episode_index(), runner.num_steps))
        missing = set(expected) - atoms_after
        present = set(expected_absent or set()) & atoms_after
        fractions: Dict[GroundAtom, float] = {}
        belief = self.belief()
        if belief is not None and not CFG.continual_uncertainty_decisions:
            point_atoms = runner.abstract(belief.frame)
            missing = set(expected) - point_atoms
            present = set(expected_absent or set()) & point_atoms
        joint = (int(CFG.belief_joint_draws) > 0
                 and CFG.continual_uncertainty_decisions)
        if (belief is not None or joint) and \
                CFG.continual_uncertainty_decisions and \
                (expected or expected_absent):
            # The likelihood test: an expected atom is missing when it
            # holds on fewer than half the draws of the belief, so a
            # frame's own noise never reads as a divergence. Under the
            # joint belief each draw also carries its own parameters and
            # memory (paper Section 3.4).
            monitor_rng = step_rng(CFG.seed, lv.index, self._episode_index(),
                                   runner.num_steps, (1, ))
            if joint:
                fractions = self.joint_atom_fractions(
                    int(CFG.belief_joint_draws), monitor_rng)
            else:
                assert belief is not None
                fractions = atom_fractions(belief, self._predicates,
                                           int(CFG.continual_belief_draws),
                                           monitor_rng)
            likely = likely_atoms(fractions)
            missing = set(expected) - likely
            present = set(expected_absent or set()) & likely
            fractions = {
                a: fractions.get(a, 0.0)
                for a in set(expected) | set(expected_absent or set())
            }
        if outcome.wait_met:
            # The Wait ended on its condition, as the rehearsal's did: a
            # second reading of the same frame does not overrule it.
            missing, present = set(), set()
        if missing or present:
            lv.divergences += 1
        render = self.render(f"ep{self._episode_index():03d}_s{lv.steps:06d}_"
                             f"{option.name}")
        self._index({
            "event":
            "invoke",
            "episode":
            self._episode_index(),
            "skill":
            option.simple_str(),
            "params": [float(v) for v in option.params],
            "status":
            outcome.status,
            "reason":
            outcome.reason,
            "steps":
            outcome.steps,
            "start_step":
            outcome.start_step,
            "end_step":
            outcome.end_step,
            "level_steps":
            lv.steps,
            "expected":
            sorted(str(a) for a in expected),
            "expected_absent":
            sorted(str(a) for a in expected_absent or ()),
            "start_conditions":
            conditions.texts("start"),
            "during_conditions":
            conditions.texts("during"),
            "missing":
            sorted(str(a) for a in missing),
            "present":
            sorted(str(a) for a in present),
            "atoms":
            sorted(str(a) for a in atoms_after),
            "env_atoms":
            sorted(
                str(a) for a in utils.abstract(outcome.observation,
                                               self._env.predicates)),
            "state":
            outcome.episode_state.value,
            "episode_reason":
            outcome.reason,
            "note":
            note,
            "render":
            render,
            "atom_fractions": {str(a): f
                               for a, f in fractions.items()},
            "belief_spread":
            belief.max_spread() if belief is not None else None,
        })
        if self._pending_terminal is not None:
            self._index(self._pending_terminal)
            self._pending_terminal = None
        self._flush()
        self.check_caps()
        return InvocationResult(outcome, set(expected), missing, render,
                                present, fractions)

    def run_policy(self, policy: Callable[[State], Action],
                   note: str) -> PolicyRunOutcome:
        """Charged execution of a closed-loop policy (see the session)."""
        runner, lv = self._require_open_level()
        if runner.episode_state is not EpisodeState.NOT_FINISHED:
            raise EpisodeOver(f"episode is {runner.episode_state.value} "
                              f"({runner.reason}); only reset is valid")
        run_start = lv.steps
        invocations = 0
        current: Optional[_Option] = None
        inv_start = lv.steps
        status, reason = "succeeded", ""
        self._in_invocation = True
        try:
            while _episode_open(runner):
                state = runner.observation()
                try:
                    act = policy(state)
                except (utils.OptionExecutionFailure, ApproachFailure,
                        ApproachTimeout) as e:
                    info = getattr(e, "info", None) or {}
                    exhausted = bool(info.get("plan_exhausted")) or \
                        "exhausted" in str(e).lower()
                    status = "succeeded" if exhausted else "failed"
                    reason = "" if exhausted else public_skill_failure(e)
                    break
                option = act.get_option() if act.has_option() else None
                if option is not current:
                    if current is not None:
                        self._policy_invocation_entry(current, "succeeded", "",
                                                      inv_start, lv.steps,
                                                      note)
                    current = option
                    inv_start = lv.steps
                    invocations += 1
                    lv.skill_invocations += 1
                runner.step(act)
        finally:
            self._in_invocation = False
        if not _episode_open(runner):
            status, reason = "interrupted", runner.reason
        if current is not None:
            last_status = status
            if status == "interrupted" and \
                    current.terminal(runner.observation()):
                last_status = "succeeded"
            if last_status == "failed":
                lv.failed_skill_invocations += 1
            self._policy_invocation_entry(current, last_status, reason,
                                          inv_start, lv.steps, note)
        if self._pending_terminal is not None:
            self._index(self._pending_terminal)
            self._pending_terminal = None
        self._flush()
        self.check_caps()
        return PolicyRunOutcome(lv.steps - run_start, invocations, status,
                                reason, runner.episode_state)

    def _policy_invocation_entry(self, option: _Option, status: str,
                                 reason: str, start: int, end: int,
                                 note: str) -> None:
        runner, lv = self._require_level()
        render = self.render(
            f"ep{self._episode_index():03d}_s{lv.steps:06d}_{option.name}")
        self._index({
            "event":
            "invoke",
            "via":
            "policy",
            "episode":
            self._episode_index(),
            "skill":
            option.simple_str(),
            "params": [float(v) for v in option.params],
            "status":
            status,
            "reason":
            reason,
            "steps":
            end - start,
            "start_step":
            start,
            "end_step":
            end,
            "level_steps":
            lv.steps,
            "expected": [],
            "missing": [],
            "atoms":
            sorted(str(a) for a in runner.abstract(runner.observation())),
            "state":
            runner.episode_state.value,
            "episode_reason":
            runner.reason,
            "note":
            note,
            "render":
            render,
            "atom_fractions": {},
            "belief_spread":
            self._belief_spread(),
        })

    def _belief_spread(self) -> Optional[float]:
        """The current belief's largest standard error, None without one."""
        belief = self.belief()
        return None if belief is None else belief.max_spread()

    def record_sandbox(self, key: str, delta: float) -> None:
        """Accumulate a sandbox-usage counter on the current level and write
        the card: sandbox work happens between env events, and the card on disk
        is what a viewer reads to tell a working run from a stalled one."""
        _, lv = self._require_level()
        self._card.add_sandbox(lv.index, key, delta)
        self._card.save(self._card_path)

    @property
    def level_index(self) -> int:
        """The index of the level in progress."""
        _, lv = self._require_level()
        return lv.index

    def level_card(self) -> LevelCard:
        """The scorecard of the level in progress."""
        _, lv = self._require_level()
        return lv

    def level_episodes(self) -> List[Dict[str, Any]]:
        """The in-memory episodes of the level in progress, joined with their
        scorecard records."""
        _, lv = self._require_level()
        records = {ep.index: ep for ep in lv.episodes}
        out = []
        for ep in self._level_episodes:
            rec = records.get(ep["episode"])
            out.append({
                "index":
                ep["episode"],
                "states": [
                    self._observed(s, lv.index, ep["episode"], k)
                    for k, s in enumerate(ep["states"])
                ],
                "actions":
                list(ep["actions"]),
                "end":
                ep.get("end", "in_progress"),
                "reward":
                rec.reward if rec is not None else None,
                "terminated":
                rec.terminated if rec is not None else None,
                "after_end":
                int(ep.get("after_end", 0)),
            })
        return out

    def previous_level_index_entries(self,
                                     level_index: int) -> List[Dict[str, Any]]:
        """A finished level's recording index."""
        path = paths.level_dir(self._run_dir, level_index)
        if not os.path.isdir(path):
            return []
        rec = LevelRecording(path)
        try:
            return rec.read_index()
        finally:
            rec.close()

    def previous_level_episodes(self,
                                level_index: int) -> List[Dict[str, Any]]:
        """A finished level's episodes with portable recorded skill
        identities."""
        path = paths.level_dir(self._run_dir, level_index)
        if not os.path.isdir(path):
            return []
        rec = LevelRecording(path)
        try:
            episodes = rec.read_episodes()
        finally:
            rec.close()
        records = {
            ep.index: ep
            for ep in self._card.levels[level_index].episodes
        }
        out = []
        for ep in episodes:
            r = records.get(ep["episode"])
            out.append({
                "index":
                ep["episode"],
                "states": [
                    self._observed(s, level_index, ep["episode"], k)
                    for k, s in enumerate(ep["states"])
                ],
                "actions":
                restore_actions(ep["actions"], ep["states"][0], self.skills),
                "end":
                ep.get("end", "in_progress"),
                "reward":
                r.reward if r is not None else None,
                "terminated":
                r.terminated if r is not None else None,
                "after_end":
                int(ep.get("after_end", 0)),
            })
        return out

    def index_entries(self) -> List[Dict[str, Any]]:
        """The recording index of the level in progress."""
        if self._recording is None:
            return []
        return self._recording.read_index()

    def render(self, tag: str) -> Optional[str]:
        """Save a render of the current state if rendering is on."""
        if not CFG.continual_render or self._recording is None or \
                self._level_env is None:
            return None
        if self._rgbd is not None:
            # The agent sees what its cameras see and no other view.
            name = self.rgbd_frame()
            assert name is not None
            return self._recording.save_render(
                tag, rgbd.colour_strip(os.path.join(self.rgbd_dirs()[-1],
                                                    name)))
        try:
            frames = self._level_env.render()
        except Exception as e:  # pylint: disable=broad-except
            logging.debug("[Continual] render skipped: %s", e)
            return None
        if not frames:
            return None
        return self._recording.save_render(tag, frames[0])

    # -- Level lifecycle -------------------------------------------------

    def _begin_level(self, k: int) -> None:
        spec = self._levels[k]
        lv = self._card.levels[k]
        self._current = k
        self._level_env = self._env
        self._fresh_env = None
        if CFG.test_fresh_env_per_episode:
            fresh = self._env.make_fresh_test_instance()
            if fresh is not None:
                self._fresh_env = fresh
                self._level_env = fresh
        if CFG.continual_rgbd_observation:
            self._rgbd = rgbd.RGBDChannel(self._level_env)
        self._runner = EpisodeRunner(
            self._level_env,
            horizon=CFG.continual_episode_horizon,
            max_option_steps=CFG.max_num_steps_option_rollout,
            predicates=self._predicates,
            abstract_state_transform=self._execution_frame)
        self._runner.add_step_listener(self._on_runner_step)
        self._recording = LevelRecording(paths.level_dir(self._run_dir, k))
        self._level_episodes = []
        self._tick = time.time()
        self._env_seconds_at_tick = 0.0
        if lv.attempted and self._recording.load_checkpoint() is not None:
            self._restore(k)
            return
        lv.attempted = True
        lv.started_at = time.time()
        logging.info("[Continual] level %d/%d begins: %s task %d, goal %s",
                     k + 1, len(self._levels), spec.split, spec.task_idx,
                     spec.goal_strs)
        self._runner.reset(spec.split, spec.task_idx)
        lv.episodes = []
        self._open_episode("level_start")
        render = self.render(f"ep{self._episode_index():03d}_start")
        self._index({
            "event":
            "level_start",
            "episode":
            0,
            "split":
            spec.split,
            "task_idx":
            spec.task_idx,
            "goal":
            spec.goal_strs,
            "goal_nl":
            spec.task.goal_nl or "",
            "state":
            self._runner.episode_state.value,
            "render":
            render,
            # The channel the level is observed through; the observed
            # frames are reproducible from it, the seed and the true
            # states in episodes.pkl, so they are not stored twice.
            "observation_noise": (None if self._noise is None else {
                "position": self._noise.position,
                "orientation": self._noise.orientation,
                "scalar": self._noise.scalar,
                "declared": self._noise.declared,
                "exact_first": self._noise.exact_first,
            }),
        })
        self._flush()

    def _restore(self, k: int) -> None:
        """Rebuild the level's live episode from its recording (6.6)."""
        assert self._runner is not None and self._recording is not None
        spec = self._levels[k]
        lv = self._card.levels[k]
        ckpt = self._recording.load_checkpoint()
        assert ckpt is not None
        episode, action_records = self._recording.read_current_action_records()
        action_arrs = [a["arr"] for a in action_records]
        # The action log is synced every step, the checkpoint and the card
        # only on a flush, so a run stopped between flushes (or whose
        # flush failed, as on a full disk) has logged steps past the
        # checkpoint. The replay is verified where the checkpoint was
        # taken; the logged rest is then applied as the steps it was.
        head = len(action_arrs)
        taken_at = ckpt.get("episode_steps")
        if (taken_at is not None and int(ckpt["episode"]) == episode
                and int(ckpt["steps"]) == lv.steps
                and 0 <= int(taken_at) <= len(action_arrs)):
            head = int(taken_at)
        now = time.time()
        lv.resumes += 1
        lv.preemptions += 1
        lv.downtime += max(0.0, now - float(ckpt["ts"]))
        logging.info(
            "[Continual] level %d resumes: replaying %d recorded steps of "
            "episode %d (downtime %.0f s)", k + 1, len(action_arrs), episode,
            now - float(ckpt["ts"]))
        self._replaying = True
        try:
            self._runner.reset(spec.split, spec.task_idx)
            actions = restore_actions(action_records,
                                      self._runner.observation(), self.skills)
            self._runner.replay(actions[:head])
        finally:
            self._replaying = False
        replayed = self._runner.num_steps
        state_ok = states_close(self._runner.observation(), ckpt["state"])
        ok = replayed == head and state_ok
        # Rebuild the in-memory episode list from the pickle so the
        # level's data stays complete across the resume.
        self._level_episodes = self._reload_episodes()
        if ok:
            logging.info(
                "[Continual] replay verified: %d steps, state "
                "matches the checkpoint", replayed)
            past = len(action_arrs) - head
            if past:
                # Charged and recorded as they happened (a win or a game
                # over among them included), without logging them twice.
                logging.info(
                    "[Continual] applying %d logged steps past the "
                    "checkpoint", past)
                self._logged_tail = True
                try:
                    self._runner.replay(actions[head:])
                finally:
                    self._logged_tail = False
            self._index({
                "event": "resume",
                "episode": episode,
                "replayed_steps": self._runner.num_steps,
                "past_checkpoint": past,
                "verified": True,
                "downtime": lv.downtime,
                "state": self._runner.episode_state.value,
            })
            self._flush()
            return
        logging.warning(
            "[Continual] replay diverged (replayed %d of %d steps, state "
            "match %s): harness reset of level %d", replayed, len(action_arrs),
            state_ok, k + 1)
        self._index({
            "event": "resume",
            "episode": episode,
            "replayed_steps": replayed,
            "verified": False,
            "downtime": lv.downtime,
        })
        self.reset("replay diverged after a resume", by="harness_reset")

    def _end_level(self, k: int) -> None:
        lv = self._card.levels[k]
        if (lv.won or lv.lost) and lv.finished_at is None:
            lv.finished_at = time.time()
        self._flush()
        if self._recording is not None:
            self._recording.close()
        if self._fresh_env is not None:
            self._fresh_env.dispose()
        self._fresh_env = None
        self._level_env = None
        self._runner = None
        self._recording = None
        self._current = None

    def _finish(self, reason: str, note: str) -> None:
        if any(lv.held for lv in self._card.levels):
            note = HELD_NOTE + (f"; {note}" if note else "")
        self._card.end_reason = reason
        self._card.end_note = note
        self._card.finished_at = time.time()
        self._card.save(self._card_path)
        logging.info(
            "[Continual] run ended: %s%s. Levels won %d/%d, steps %d, "
            "resets %d, active %.0f s, downtime %.0f s.", reason,
            f" ({note})" if note else "", self._card.levels_completed,
            self._card.levels_total, self._card.total_steps,
            self._card.total_resets, self._card.total_wall_clock,
            self._card.total_downtime)

    # -- Step accounting -------------------------------------------------

    def _on_runner_step(self, action: Action, outcome: StepOutcome) -> None:
        """Runner listener: every applied step is logged; charged unless it is
        a replay."""
        if self._replaying:
            return
        self._after_step(action, outcome)

    def _after_step(self, action: Action, outcome: StepOutcome) -> None:
        runner, lv = self._require_level()
        ep = lv.current_episode
        if ep is None:
            # A step outside an open episode cannot happen through the
            # session; guard anyway so the card never goes inconsistent.
            ep = EpisodeRecord(self._episode_index())
            lv.episodes.append(ep)
        lv.steps += 1
        if lv.held:
            lv.held_steps += 1
        ep.steps += 1
        self._steps_since_flush += 1
        assert self._recording is not None
        if not self._logged_tail:
            self._recording.append_step(ep.index, ep.steps - 1, action)
        self._level_episodes[-1]["actions"].append(action)
        self._level_episodes[-1]["states"].append(outcome.observation)
        if ep.steps % max(int(CFG.continual_rgbd_frame_stride), 1) == 0:
            self.rgbd_frame()
        if outcome.state is EpisodeState.WIN:
            self._on_win(runner, lv)
        elif outcome.state is EpisodeState.GAME_OVER:
            self._on_game_over(runner, lv)

    def _on_win(self, runner: EpisodeRunner, lv: LevelCard) -> None:
        if not lv.won:
            lv.won = True
            lv.won_at_step = lv.steps
            self._tick_clock()
            lv.held = (self._levels[lv.index].split == "train"
                       and self._approach.holds_won_training_levels())
        if lv.steps_before_first_win is None:
            lv.steps_before_first_win = lv.steps
            lv.resets_before_first_win = lv.resets
        self._close_episode("win", runner.evaluate())
        self._record_until_rest(runner)
        render = self.render(f"ep{self._episode_index():03d}_win")
        self._terminal_index({
            "event": "win",
            "episode": self._episode_index(),
            "level_steps": lv.steps,
            "render": render,
        })
        logging.info("[Continual] level %d WON after %d steps and %d resets",
                     lv.index + 1, lv.steps, lv.resets)
        self._flush()

    def _on_game_over(self, runner: EpisodeRunner, lv: LevelCard) -> None:
        reason = runner.reason
        lv.game_overs.append(reason)
        self._close_episode(f"game_over:{reason}", runner.evaluate())
        self._record_until_rest(runner)
        # With no reset available the level is over: lost (4.6).
        lost = not self.resets_allowed()
        if lost:
            lv.lost = True
            lv.finished_at = time.time()
        render = self.render(f"ep{self._episode_index():03d}_game_over")
        self._terminal_index({
            "event": "game_over",
            "episode": self._episode_index(),
            "reason": reason,
            "level_steps": lv.steps,
            "level_over": lost,
            "render": render,
        })
        logging.info(
            "[Continual] level %d GAME_OVER (%s) at level step %d%s",
            lv.index + 1, reason, lv.steps,
            "; the level has no resets, so it is lost" if lost else "")
        self._flush()

    def _record_until_rest(self, runner: EpisodeRunner) -> None:
        """Under ``continual_record_until_rest``, append the frames of the
        ended episode's bodies coming to rest to its recording (see
        ``EpisodeRunner.settle``).

        They are not level steps.
        """
        if not CFG.continual_record_until_rest or not self._level_episodes:
            return
        episode = self._level_episodes[-1]
        last = len(episode["states"]) - 1
        states, actions = runner.settle(
            CFG.continual_record_until_rest_max_steps,
            on_step=None if self._rgbd is None else
            lambda count, state: self._store_frame(last + count, state))
        if not states:
            return
        episode["after_end"] = episode.get("after_end", 0) + len(states)
        episode["states"].extend(states)
        episode["actions"].extend(actions)
        logging.info(
            "[Continual] recorded %d frames after the episode ended, "
            "until its bodies came to rest", len(states))

    # -- Episode records -------------------------------------------------

    def _episode_index(self) -> int:
        _, lv = self._require_level()
        return lv.episodes[-1].index if lv.episodes else 0

    def _open_episode(self, by: str) -> None:
        runner, lv = self._require_level()
        assert self._recording is not None
        index = (lv.episodes[-1].index + 1) if lv.episodes else 0
        lv.episodes.append(EpisodeRecord(index))
        self._recording.begin_episode(index, by)
        self._level_episodes.append({
            "episode": index,
            "end": "in_progress",
            "states": [runner.observation()],
            "actions": [],
        })
        self.rgbd_frame()
        if runner.episode_state is EpisodeState.WIN:
            self._on_win(runner, lv)
        elif runner.episode_state is EpisodeState.GAME_OVER:
            self._on_game_over(runner, lv)

    def _close_episode(self,
                       end: str,
                       evaluation: Optional[EpisodeEvaluation] = None) -> None:
        _, lv = self._require_level()
        ep = lv.current_episode
        if ep is None:
            return
        ep.end = end
        if evaluation is not None:
            ep.reward = float(evaluation.reward)
            ep.terminated = bool(evaluation.terminated)
            ep.rejected = bool(evaluation.rejected)
        if self._level_episodes:
            self._level_episodes[-1]["end"] = end

    def _reload_episodes(self) -> List[Dict[str, Any]]:
        """The level's episodes as recorded, for continuing the pickle."""
        assert self._recording is not None and self._runner is not None
        episodes: List[Dict[str, Any]] = []
        if os.path.isfile(self._recording.episodes_path):
            for ep in self._recording.read_episodes():
                episodes.append({
                    "episode":
                    ep["episode"],
                    "end":
                    ep["end"],
                    "states":
                    list(ep["states"]),
                    "actions":
                    restore_actions(ep["actions"], ep["states"][0],
                                    self.skills),
                })
        if episodes and episodes[-1]["end"] == "in_progress":
            # Replace the live episode with the replayed one: same
            # actions, states straight from the env.
            states, actions = self._runner.trajectory()
            episodes[-1]["states"] = states
            episodes[-1]["actions"] = actions
        elif not episodes:
            states, actions = self._runner.trajectory()
            episodes.append({
                "episode": self._episode_index(),
                "end": "in_progress",
                "states": states,
                "actions": actions,
            })
        return episodes

    # -- Persistence -----------------------------------------------------

    def _flush(self) -> None:
        self._tick_clock()
        self._card.save(self._card_path)
        if self._recording is not None and self._runner is not None and \
                self._level_episodes:
            _, lv = self._require_level()
            self._recording.flush(self._level_episodes,
                                  self._runner.observation(),
                                  self._episode_index(), lv.steps,
                                  self._runner.num_steps)
        self._steps_since_flush = 0

    def _terminal_index(self, entry: Dict[str, Any]) -> None:
        """A win/game-over entry: written now, or after the invocation that is
        running."""
        if self._in_invocation:
            self._pending_terminal = entry
        else:
            self._index(entry)

    def _index(self, entry: Dict[str, Any]) -> None:
        if self._recording is not None:
            entry = dict(entry)
            entry.setdefault("run_steps", self._card.total_steps)
            self._recording.append_index(entry)

    def _tick_clock(self) -> None:
        now = time.time()
        if self._current is not None:
            lv = self._card.levels[self._current]
            lv.wall_clock += now - self._tick
            if lv.held:
                lv.held_wall_clock += now - self._tick
            if self._runner is not None:
                env_seconds = self._runner.env_seconds
                lv.wall_clock_env += env_seconds - self._env_seconds_at_tick
                self._env_seconds_at_tick = env_seconds
        self._tick = now

    def _active_seconds(self) -> float:
        return self._card.total_wall_clock + (time.time() - self._tick)

    def check_caps(self) -> None:
        """Raise ``RunEnded`` once the run's steps or its time are used up."""
        if self._card.total_steps >= self._card.step_cap:
            raise RunEnded("step_cap")
        cap = self._card.wall_clock_cap
        if cap is not None and self._active_seconds() >= cap:
            raise RunEnded("wall_clock_cap")

    def _require_level(self) -> Tuple[EpisodeRunner, LevelCard]:
        if self._current is None or self._runner is None:
            raise EpisodeOver("no level is in progress")
        return self._runner, self._card.levels[self._current]

    def _require_open_level(self) -> Tuple[EpisodeRunner, LevelCard]:
        """The level in progress, for a charged call: it must not be over."""
        runner, lv = self._require_level()
        if lv.won and not lv.held:
            raise LevelAlreadyWon(f"level {lv.index + 1} is already won")
        if lv.lost:
            raise LevelLost(f"level {lv.index + 1} is lost: its episode "
                            "ended in GAME_OVER and the level has no resets")
        return runner, lv

    def resets_allowed(self) -> bool:
        """Whether the agent may reset the level in progress: always on a train
        level, on a test level only under ``continual_allow_test_resets``
        (section 4.6)."""
        _, lv = self._require_level()
        return self._levels[lv.index].split == "train" or \
            bool(CFG.continual_allow_test_resets)

    def _load_or_new_card(self) -> RunCard:
        """The scorecard in the run directory, when resuming it, else a new
        one.

        A run directory is never written over: a scorecard is only ever
        found here when ``--auto_resume`` adopted the directory
        (``paths.resumable_run_subdir``), and one whose level list no
        longer matches the env is an error, not a fresh start on top of
        another run's recordings. A resumed run is charged to this
        launch's Claude account from here on (a requeue may pick another
        one, scripts/engaging/claude_accounts.py).
        """
        if os.path.isfile(self._card_path):
            card = RunCard.load(self._card_path)
            if card.is_finished or not getattr(CFG, "auto_resume", False):
                raise RuntimeError(
                    f"{self._run_dir} already holds a run "
                    f"({card.end_reason or 'unfinished'}); a new run needs "
                    "a new run directory (leave CFG.run_subdir unset)")
            if len(card.levels) != len(self._levels):
                raise RuntimeError(
                    f"--auto_resume: {self._card_path} has "
                    f"{len(card.levels)} levels but the env now has "
                    f"{len(self._levels)}; the run cannot continue under "
                    "a different level list. Drop --auto_resume to start "
                    "a new run.")
            logging.info("[Continual] --auto_resume: resuming %s at level %s",
                         self._card_path, card.current_level_index())
            account = launch_claude_account()
            if account != card.claude_account:
                logging.info(
                    "[Continual] --auto_resume: the run moves from Claude "
                    "account %s to %s", card.claude_account or "(none)",
                    account or "(none)")
            card.use_claude_account(account)
            if card.raw_control_disallowed:
                # A run counts as free of raw control only when every one of
                # its launches was.
                card.raw_control_disallowed = min(
                    card.raw_control_disallowed,
                    CFG.continual_raw_control_disallowed,
                    key=RAW_CONTROL_DISALLOWED.index)
            return card
        levels = [
            LevelCard(index=s.index,
                      split=s.split,
                      task_idx=s.task_idx,
                      goal=s.goal_strs,
                      goal_nl=s.task.goal_nl or "") for s in self._levels
        ]
        return RunCard(
            run_id=self._run_id,
            env=CFG.env,
            seed=CFG.seed,
            arm=self._arm,
            levels=levels,
            step_cap=int(CFG.continual_steps_per_level * len(levels)),
            wall_clock_cap=wall_clock_cap_seconds(),
            config=CFG.experiment_id,
            obs_noise_position=float(CFG.continual_obs_noise_position),
            obs_noise_orientation=float(CFG.continual_obs_noise_orientation),
            obs_noise_scalar=float(CFG.continual_obs_noise_scalar),
            obs_noise_declared=bool(CFG.continual_obs_noise_declared),
            raw_control_disallowed=CFG.continual_raw_control_disallowed,
        )


def _episode_open(runner: EpisodeRunner) -> bool:
    """Whether the runner's episode is still in progress (a call, so mypy does
    not narrow the property across the stepping loop)."""
    return runner.episode_state is EpisodeState.NOT_FINISHED


def run_continual(env: BaseEnv,
                  approach: BaseApproach,
                  offline_dataset: Optional[Dataset] = None) -> RunCard:
    """Entry point from ``run_pipeline``: build the level player and play.

    Under ``--auto_resume`` (``maybe_auto_resume`` found a checkpoint
    and set ``load_approach``) the approach is loaded from its latest
    checkpoint before the run resumes. A learning arm gets the offline
    dataset through ``prepare_for_continual`` without a learning
    session: when to learn is the arm's decision.
    """
    # pylint: disable-next=import-outside-toplevel
    from predicators.run.level_players import create_level_player
    if CFG.load_approach and approach.is_learning_based:
        cycle = CFG.skip_until_cycle - 1 if CFG.skip_until_cycle > 0 \
            else None
        approach.load(cycle)
    prepare = getattr(approach, "prepare_for_continual", None)
    if prepare is not None:
        prepare(
            offline_dataset if offline_dataset is not None else Dataset([]))
    level_player = create_level_player(env, approach)
    run = ContinualRun(env, approach, level_player)
    card = run.run()
    if CFG.continual_make_video and card.is_finished:
        # pylint: disable-next=import-outside-toplevel
        from predicators.run.continual_video import make_run_video
        try:
            make_run_video(env, card, run.run_dir)
        except Exception:  # pylint: disable=broad-except
            # The video is a convenience; the run's result is the card.
            logging.exception("[Continual] run video failed")
    return card


def _skill_library(env: BaseEnv,
                   approach: BaseApproach) -> List[ParameterizedOption]:
    """The parameterised options the arm may invoke."""
    options = getattr(approach, "_initial_options", None)
    if options is not None:
        return sorted(options, key=lambda o: o.name)
    # pylint: disable-next=import-outside-toplevel
    from predicators.ground_truth_models import get_gt_options
    return sorted(get_gt_options(env.get_name()), key=lambda o: o.name)
