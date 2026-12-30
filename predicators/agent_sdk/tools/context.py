"""Shared mutable state between the approach and the MCP tools."""
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Optional, \
    Sequence, Set, Tuple

from predicators import utils
from predicators.agent_sdk.goal_conditions import Report as ConditionsReport
from predicators.agent_sdk.last_try import KeptPlan, Position
from predicators.agent_sdk.speed_support import RecordedSpeeds, SwitchFeatures
from predicators.agent_sdk.tools.claim_check import ClaimCheck
from predicators.option_model import _OptionModelBase
from predicators.run.branch_view import BranchObserver
from predicators.settings import CFG
from predicators.structs import CausalProcess, LowLevelTrajectory, \
    ParameterizedOption, Predicate, State, Task, Type


@dataclass
class LiveRehearsal:
    """A rehearsal on the joint draws from the live observation.

    ``line_states`` holds, per draw, its state after each plan line, or
    None where the line did not run cleanly in that draw: what the
    rehearsal predicted a request that starts the plan would leave
    behind. ``basis`` is the fitted program the draws came from and
    their temperature (see ``ToolContext.prediction_basis_provider``),
    or None when they came from the prior. ``mean_states`` are the line
    states of the rehearsal's rollout at the belief's mean.
    ``lost_lines`` says where each draw ended the episode in GAME_OVER.
    """
    observation: State
    plan_text: str
    p_hat: float
    line_states: List[List[Optional[State]]] = field(default_factory=list)
    basis: Optional[Tuple[str, float]] = None
    mean_states: List[Optional[State]] = field(default_factory=list)
    # Per draw, the plan line during which the task's evaluator first finds
    # the episode lost (GAME_OVER), or None for a draw it did not lose or
    # did not score.
    lost_lines: List[Optional[int]] = field(default_factory=list)
    # Per draw, whether the task's evaluator scored it: an unscored draw's
    # lost line is None too, and it says nothing about a GAME_OVER.
    scored: List[bool] = field(default_factory=list)
    # Per draw, the plan lines that ran, and those at whose end a body
    # other than the robot was still moving.
    lines_run: List[List[int]] = field(default_factory=list)
    moving_lines: List[List[int]] = field(default_factory=list)
    # The notes its report ended with, without their "NOTE: " lead.
    notes: List[str] = field(default_factory=list)
    # Per draw, the plan line at which a skill failed and stopped the draw
    # before the task's evaluator counted it solved, or None; and why.
    failed_lines: List[Optional[int]] = field(default_factory=list)
    failures: List[Optional[str]] = field(default_factory=list)
    # Per condition of the plan's lines, (line, kind, text) -> in how many
    # draws it held and in how many it was read. A real request enforces a
    # start or during condition unless a draw broke it here.
    conditions: Dict[Tuple[int, str, str],
                     Tuple[int, int]] = field(default_factory=dict)
    # Per draw: whether each condition it read held, whether it won the
    # plan (what P-hat counts), and its parameter values (None at the
    # reference point). The strict condition rules read these.
    draw_conditions: List[Dict[Tuple[int, str, str],
                               bool]] = field(default_factory=list)
    wins: List[bool] = field(default_factory=list)
    draw_params: List[Optional[Dict[str, float]]] = field(default_factory=list)
    # The added draws (ToolContext.added_draws_provider), which count in no
    # share above: the change each made and where it ended in GAME_OVER.
    added_changes: List[Dict[str, float]] = field(default_factory=list)
    added_lost_lines: List[Optional[int]] = field(default_factory=list)
    # Whether a draw ran lines beyond ``plan_text``: a plan function's draws
    # do, each its own, after the lines they share.
    open_ended: bool = False


@dataclass
class StartRehearsal:
    """A whole plan rehearsed on the joint draws from the start of the level in
    progress: what it rested on (``ToolContext.knowledge_provider``), which
    draws won, and how many ended in GAME_OVER."""
    knowledge: Any
    plan_text: str
    wins: List[bool]
    lost: int = 0
    # What playing it for real needs (continual_training_play_passed_plan):
    # the plan, and for plan text the keys of its lines
    # (``training_check.line_key``); None for a plan function.
    plan: Optional[KeptPlan] = None
    lines: Optional[List[Any]] = None
    # Whether it was played for real and stopped short of a win.
    failed_for_real: bool = False


@dataclass
class StartPlay:
    """One real play of a passing plan from the level's start
    (``continual_training_play_passed_plan``): the model it passed on, whether
    it won, whether it speaks against that model, the keys of a plan text's
    lines, and the frames a plan function chose from with its answers."""
    knowledge: Any
    won: bool
    refutes: bool
    lines: Optional[List[Any]]
    choices: Tuple[Sequence[State], Sequence[Optional[str]]]


def unrunnable_share(stopped: int, draws: int) -> bool:
    """Whether ``stopped`` draws out of ``draws`` are enough to say the model
    could not run the plan: more than half."""
    return 0 < draws < 2 * stopped


def kept_draws_needed(draws: int) -> int:
    """In how many of ``draws`` draws a condition must hold to count as kept
    under ``continual_plan_conditions_strict``: the share
    ``continual_condition_kept_share``, rounded up (15 of 16 at 0.9)."""
    return math.ceil(float(CFG.continual_condition_kept_share) * draws - 1e-9)


def mark_notes_shown(rehearsals: List[LiveRehearsal], shown: Set[str],
                     text: str) -> None:
    """Add to ``shown`` each note of ``rehearsals`` that ``text``, an output
    the agent was given, shows in full."""
    for rehearsal in rehearsals:
        shown.update(note for note in rehearsal.notes if note in text)


@dataclass
class ToolContext:
    """Shared mutable state between the approach and MCP tools."""
    types: Set[Type] = field(default_factory=set)
    predicates: Set[Predicate] = field(default_factory=set)
    processes: Set[CausalProcess] = field(default_factory=set)
    options: Set[ParameterizedOption] = field(default_factory=set)
    train_tasks: List[Task] = field(default_factory=list)
    offline_trajectories: List[LowLevelTrajectory] = field(
        default_factory=list)
    online_trajectories: List[LowLevelTrajectory] = field(default_factory=list)
    example_state: Optional[State] = None
    option_model: Optional[_OptionModelBase] = None
    # Synthesis-session override for the run_python probe: a lazy
    # builder over the CANDIDATE simulator.py (fresh LM fit, cached
    # until the file changes). When set, BeliefProbe executes against it
    # instead of ``option_model`` - which during synthesis is the stale
    # pre-synthesis model (real physics on cycle 1: a live-env leak).
    # Installed by the sim-learning approach around its synthesis
    # session only; None everywhere else (solve sessions, and
    # oracle-sim-program sampler sessions where ``option_model`` IS the
    # deployed belief model).
    probe_option_model_provider: Optional[Callable[[],
                                                   _OptionModelBase]] = None
    # The ``sim.fit`` backend for synthesis sessions: fits the candidate
    # simulator's PARAM_SPECS against the recorded data and returns the
    # report text (see ``SynthesisToolkit.fit_runner``). None in solve
    # sessions - the deployed belief model is fixed there, so the probe
    # rejects ``fit`` calls.
    probe_fit_provider: Optional[Callable[..., str]] = None
    # Standalone program models cannot request engine replay diagnostics.
    probe_engine_available: bool = True
    # ``sim`` calls this session refuses: method names (``refine``,
    # ``predicates``, ``render``, ...) plus the ``run`` modes ``trials``
    # (more than one trial) and ``render`` (per-step scene images, which
    # need the real engine). A comparison arm lists what its surface
    # withholds; the probe raises on a listed call instead of serving it.
    probe_disabled: FrozenSet[str] = frozenset()
    # ``sim`` methods this session's arm does not offer at all: the probe
    # has no such attribute and ``dir(sim)`` leaves it out (the arm with
    # the agent's own parameter belief has no ``fit``).
    probe_absent: FrozenSet[str] = frozenset()
    # The session's ``sim`` is a simulator the harness supplies and the
    # agent cannot change: a gate's refusal and a check's report then speak
    # of that simulator and its draws of the state, and of nothing the
    # agent could edit or estimate.
    supplied_simulator: bool = False
    # Synthesis-session loader behind ``sim.predicates()``: it reloads
    # the agent-authored predicates.py fresh, installs the result into
    # the approach so refinement sees the draft, and returns the report
    # text. Empty in sessions that do not offer the artifact.
    probe_artifact_loaders: Dict[str,
                                 Callable[...,
                                          str]] = field(default_factory=dict)
    # Synthesis sessions: which parameter values the candidate probe
    # model is running with - "fitted (<version>)" after a canonical
    # ``sim.fit`` of the current simulator.py, or an UNFITTED notice
    # (carried-over / declared init values) that every probe result
    # surfaces until the agent fits the file. None outside synthesis.
    probe_param_status: Optional[str] = None
    # Installed by the model arm under continual_require_model_on_test:
    # returns the reason the skill tools must refuse right now (no
    # deployable, fitted simulator.py on a test level), or None when
    # a skill may run. Nothing is charged for a refusal.
    skill_gate: Optional[Callable[[], Optional[str]]] = None
    # Installed by the model arm under continual_rehearsal_gate: whether
    # skill requests must first be rehearsed on the joint belief from the
    # current observation (a test level), or None when they never must.
    rehearsal_gate: Optional[Callable[[], bool]] = None
    # Installed by the model arm under continual_training_ready_gate:
    # whether skill requests on the training level in progress must first
    # be rehearsed in the same way (the model is ready to rehearse and the
    # run has steps left to learn with), or None when they never must.
    training_rehearsal_gate: Optional[Callable[[], bool]] = None
    # Installed under ``continual_training_whole_plan_check`` on a training
    # level: draws of the state the level starts from; the plans rehearsed
    # from there, newest last; what the model rests on now (the level, the
    # digest of its simulator.py and how many recorded steps its last fit
    # read); and whether the level is won and held.
    start_draws_provider: Optional[Callable[[int], List[State]]] = None
    start_rehearsals: List[StartRehearsal] = field(default_factory=list)
    knowledge_provider: Optional[Callable[[], Any]] = None
    level_held: Optional[Callable[[], bool]] = None
    # Under continual_training_play_passed_plan: whether a rehearsed plan has
    # won the level in progress for real, and the plays of this session.
    won_for_real_provider: Optional[Callable[[StartRehearsal], bool]] = None
    start_plays: List[StartPlay] = field(default_factory=list)
    # Why the model could not act on a test level now, with the repair.
    model_problem_provider: Optional[Callable[[], Optional[str]]] = None
    # Under ``continual_goal_conditions_check``, on the last training level:
    # where the agent's conditions for winning and losing stand.
    goal_conditions_provider: Optional[Callable[[], ConditionsReport]] = None
    # Under ``continual_prediction_range_check``: the range checks of the
    # real plan lines on the training levels so far, oldest first
    # (agent_sdk/prediction_range.py). The training bar reads them.
    range_checks: List[Any] = field(default_factory=list)
    range_checks_loaded: bool = False
    # Whether the level in progress is the last training level, where the
    # bar of ``continual_prediction_training_bar`` holds the win.
    range_bar_applies: bool = False
    # Under ``continual_training_experiment_hint``: the declared range of
    # each parameter a rollout's world applies.
    param_ranges_provider: Optional[Callable[[], Dict[str, Any]]] = None
    # Installed by the model arm under continual_practise_after_reset:
    # whether the level in progress is a training level with a reset and
    # no win, where skill requests wait as they do on a test level.
    practise_gate: Optional[Callable[[], bool]] = None
    # Installed by the model arm under continual_claim_check, with how
    # many recordings a record may cite.
    claim_check: Optional[ClaimCheck] = None
    recording_count: Optional[Callable[[], int]] = None
    # The joint-belief rehearsals run from the live observation this
    # session, newest last: what the rehearsal gate checks a request
    # against, and what the predictive check scores its outcome on.
    live_rehearsals: List["LiveRehearsal"] = field(default_factory=list)
    # Installed by the model arm under continual_last_try: where the run
    # stands and the digest of its model file, or None on a level that gets
    # no last try; and the plans kept for one, best first. They outlive a
    # round, unlike the list above.
    last_try_state: Optional[Callable[[],
                                      Optional[Tuple[Position,
                                                     Optional[str]]]]] = None
    last_try_plans: List[KeptPlan] = field(default_factory=list)
    # The rehearsal notes an output given to the agent has shown in full
    # this session (see continual_rehearsal_notes_gate).
    shown_notes: Set[str] = field(default_factory=set)
    # Under continual_model_doubt_gate: the fitted program a real step
    # showed to be wrong in form, with what the step showed, or None. A
    # test-level motion waits while the model is still that program.
    model_doubt: Optional[Tuple[str, str]] = None
    # Whether a rehearsal of this session showed a draw that ends the
    # episode in GAME_OVER: the level can be lost, so a test-level motion
    # carries a during-condition (continual_plan_conditions_required).
    loss_seen: bool = False
    # Installed by the model arm under continual_predictive_check: the
    # features the current model scores (type name -> feature names), or
    # None when no model is loaded; the predictive check compares those.
    scored_features_provider: Optional[Callable[[], Optional[Dict[
        str, List[str]]]]] = None
    # Installed with it: the width the fit's likelihood scores each scored
    # feature's error with, (type name, feature) -> width in the feature's
    # units, or None without a fit to read it from.
    feature_width_provider: Optional[Callable[[],
                                              Optional[Dict[Tuple[str, str],
                                                            float]]]] = None
    # Installed with it: each scored feature's range over every recorded
    # state, (type name, feature) -> (lowest, highest), or None without
    # recordings.
    recorded_ranges_provider: Optional[Callable[[], Optional[Dict[Tuple[
        str, str], Tuple[float, float]]]]] = None
    # Installed with it under continual_rehearsal_speed_note: the switch
    # features the recordings show and each body type's top speed under each
    # switch pattern, or None without recordings.
    recorded_speeds_provider: Optional[Callable[[], Optional[Tuple[
        SwitchFeatures, RecordedSpeeds]]]] = None
    # The canonical fit's reach-check reminder (continual_fit_reach_check):
    # the scored features whose replays at the fitted values stop short of
    # how far they went in the recordings, or None when the fit found none
    # or ran on another version of the model.
    reach_note_provider: Optional[Callable[[], Optional[str]]] = None
    # The canonical fit's reminder of the parameters whose most likely
    # value sits on an end of the declared range (continual_fit_bound_note),
    # or None when the fit found none or ran on another version of the
    # model.
    bound_note_provider: Optional[Callable[[], Optional[str]]] = None
    # Under continual_memory_noise_redraws: the note on the entries of the
    # model's memory that another draw of the observation noise over the
    # current episode would have changed, or None when none would.
    memory_noise_note_provider: Optional[Callable[[], Optional[str]]] = None
    # Installed with it: the fitted program the joint draws come from
    # (the digest of its simulator.py) and the temperature they are drawn
    # at, or None while they come from the prior.
    prediction_basis_provider: Optional[Callable[[], Optional[Tuple[
        str, float]]]] = None
    # The temperature the predictive check has found the joint draws of
    # the program ``predictive_program`` need: the parameter belief of
    # that program runs at least this hot (1 until a request's outcome
    # falls outside its rehearsal's draws).
    predictive_program: Optional[str] = None
    predictive_temperature: float = 1.0
    # Synthesis-session ``sim.residuals`` backend: computes the
    # per-feature residual report for the current simulator.py rules
    # (see ``SynthesisToolkit.residuals_runner``). None in solve
    # sessions - residuals are a learning diagnostic.
    probe_residuals_provider: Optional[Callable[..., str]] = None
    # Replay the current model on recorded actions without fitting or trimming.
    probe_validation_provider: Optional[Callable[..., str]] = None
    # The ``sim.score`` backend of a program-world-model synthesis
    # session (particle-filter pseudo-likelihood of the candidate
    # world_model.py on the recorded data); None everywhere else.
    probe_score_provider: Optional[Callable[..., str]] = None
    # Active-experiment info-gain scorer, synced from the learning
    # approach when info-seeking exploration is on:
    # ``(state, atoms) -> disagreement``. The probe passes it into
    # refinement so continuous-parameter search prefers candidates that
    # straddle the learned model's decision boundaries. None ⇒ plain
    # feasibility search (default).
    atom_disagreement_fn: Optional[Callable[[State, Any], float]] = None
    current_task: Optional[Task] = None
    # The last real observation of the level in progress (continual
    # play: every env tool result and the session query refresh it), so
    # ``sim.reset(current=True)`` can start a rollout from it.
    current_observation: Optional[State] = None
    # Refresh inferred memory after a model edit/refit before a current-state
    # probe. Continual MB sessions install this; other sessions keep None.
    current_observation_provider: Optional[Callable[[], State]] = None
    # Per skill name, this run's real calls that succeeded and failed so far
    # (ProtocolSession.skill_record); None outside continual play.
    skill_record_provider: Optional[Callable[[], Dict[str, Tuple[int,
                                                                 int]]]] = None
    execution_step_budget_provider: Optional[Callable[[], int]] = None
    # Arm-specific invariant checked before any charged continual request.
    before_real_action: Optional[Callable[[], None]] = None
    # The execution-time belief over it (observation_belief.BeliefFrame)
    # when the run carries one, so sim.run(belief_draws=K) draws from
    # the belief the agent was shown.
    current_belief: Optional[Any] = None
    # The joint belief (belief_joint_draws > 0): K joint draws
    # (theta_i, x_t_i) at the current decision point, each state carrying
    # the memory its parameters imply, and the fraction of those draws on
    # which each atom holds. Continual MB sessions install both.
    joint_draws_provider: Optional[Callable[..., List[Tuple[Dict[str, float],
                                                            State]]]] = None
    joint_fractions_provider: Optional[Callable[[], Dict[Any, float]]] = None
    # What the agent would observe during one draw of a rehearsal, from the
    # draw's start, whether it starts at the current observation, and its
    # number: a plan function chooses its lines from that.
    branch_observer_provider: Optional[Callable[[State, bool, int],
                                                BranchObserver]] = None
    # Under belief_keep_cut_ranges, up to ``num`` changes of one parameter
    # each, to a value its declared range no longer holds and the
    # recordings allow: a rehearsal's added draws.
    added_draws_provider: Optional[Callable[[int], List[Dict[str,
                                                             float]]]] = None
    # Which parameter names the env applies (the rest are rule parameters,
    # read through joint_draw_scope), the scope itself, and the current
    # episode's recorded frames and step labels for scoring a rehearsal
    # on the episode so far.
    physical_param_names_provider: Optional[Callable[[], Set[str]]] = None
    # The parameters of a joint draw the model does not declare (the
    # engine materials EMPIRIC from assets draws over their plausible
    # ranges), marked in a rehearsal's report as ones to declare.
    undeclared_param_names_provider: Optional[Callable[[], Set[str]]] = None
    joint_draw_scope: Optional[Callable[[Dict[str, float]], Any]] = None
    episode_prefix_provider: Optional[Callable[[], Tuple[List[State],
                                                         List[Any]]]] = None
    log_dir: Optional[str] = None
    env: Optional[Any] = None  # simulator env reference (for rendering)
    image_save_dir: Optional[str] = None  # sandbox path for rendered images
    sandbox_dir: Optional[str] = None  # sandbox root directory
    gt_options_ref_path: Optional[str] = None  # sandbox-relative ref file
    show_option_source: bool = True  # set False when using GT options
    iteration_id: int = 0  # current learning iteration (outer loop)
    turn_id: int = 0  # current query/turn within the session
    # Index of the test task currently being solved (0-based), mirroring
    # main.py's ``test_task_idx``. None outside the test phase. Threaded into
    # the saved session-log filename so test queries are attributable to a task.
    test_task_idx: Optional[int] = None
    test_call_id: int = 0  # incremented per probe rollout call
    # 0-based learning cycle (matching main.py's "ONLINE LEARNING CYCLE i";
    # -1 = the offline pass) while a synthesis (learn) session is active,
    # None otherwise. Set/cleared around the synthesis query so tools that
    # label output by phase (e.g. attempt-log headers) can attribute
    # entries to the learning cycle instead of "pre-test phase".
    learn_cycle_index: Optional[int] = None
    # Dynamic SdkMcpTool instances the approach attaches for a session
    # (the play tools, a round's run_python);
    # AgentBaseApproach._ensure_agent_session checks their names
    # against the declared tool list.
    extra_mcp_tools: list = field(default_factory=list)
    # Extra Claude Agent SDK ``HookMatcher`` instances applied to the
    # next session that's started. Read once at session start, then
    # frozen for the session's lifetime. Subclasses set this before
    # opening a fresh session and clear it on close.
    extra_session_hooks: Dict[str, list] = field(default_factory=dict)
    # Agent-session phase the tools are serving: "solve" or
    # "synthesis" (the model-writing rounds). Set by the session mixin
    # when it builds the session; None before any session exists.
    phase: Optional[str] = None
    # True when the approach will track the simulator's latent block at
    # execution (code_sim_learning.latent_tracker), so latent-reading
    # atoms are evaluable on real observations and refinement must keep
    # them as Wait targets; False (bare observations) strips them.
    latent_tracking_available: bool = False
    # Fresh-physics scope for validation rollouts: a callable returning a
    # context manager. While entered, ``ctx.option_model`` simulates on a
    # freshly constructed env instance instead of the shared session env,
    # whose reset cannot reconstruct state exactly (solver warm-start
    # state, velocity residuals), making repeated rollouts correlated
    # with each other and systematically offset from the fresh real env.
    # Accepts an optional ``physical_overrides`` keyword (a param-name ->
    # value dict applied to the fresh env on top of the identified
    # params) for the physics-sweep rollouts. Installed by
    # AgentSimLearningApproach (see ``_fresh_validation_env_scope``);
    # None ⇒ probe rollouts share the session env.
    validation_env_scope: Optional[Callable[..., Any]] = None
    # Candidate-aware counterpart: loads the deployed candidate before
    # cloning its physics and rebinds its option model for the whole rollout.
    # Never substitute the deployed model for a synthesis candidate.
    probe_validation_env_scope: Optional[Callable[..., Any]] = None
    # Physics-margin points: a zero-arg callable returning the current grid
    # of perturbations spanning +-1 posterior sigma of the identified
    # physical params (full override dicts, ascending; empty when no fit
    # with nonzero posterior width is deployed). A callable rather than a
    # stored list so the points always track the LATEST applied fit.
    # Installed by AgentSimLearningApproach; consumed by the sim.run
    # physics sweep.
    physics_margin_provider: Optional[Callable[[], List[Dict[str,
                                                             float]]]] = None
    # Round bookkeeping (a continual play round is one attempt):
    # ``attempt_start`` is a time.monotonic() value, surfaced in tool
    # results as the budget footer's elapsed time. None ⇒ no round in
    # flight.
    attempt_start: Optional[float] = None
    # Count of full-plan belief-sim rollouts this round (probe runs,
    # trials). Reset per round; shown in the budget footer so sweeps
    # carry a visible price.
    attempt_rollout_count: int = 0
    # The run's conversation as the play tools show it in the [context]
    # line (continual protocol): the prompt size of the latest assistant
    # turn (input plus cached tokens), the assistant turns so far, the
    # compactions the SDK performed, and the window size once the CLI
    # has reported one. Fed by note_stream_entry from the sandbox
    # session's receive loop; never reset within a run.
    context_tokens: Optional[int] = None
    context_turns: int = 0
    context_compactions: int = 0
    context_window_tokens: Optional[int] = None
    # Per-call deadline for the run_python call currently executing
    # (agent_sdk_python_call_timeout); enforced at the probe's
    # checkpoints. None ⇒ no call in flight.
    python_call_deadline: Optional[float] = None
    # Adaptive info-seeking trigger (agent_explorer_info_seeking_adaptive):
    # set True the first time the probe's physics sweep finds a plan's
    # success straddling the belief interval. While True the proactive
    # info-seeking apparatus (suggest_probes ranking,
    # disagreement guidance) is active; while False, and
    # under the adaptive flag, it stays dormant so easy levels pay no
    # info-seeking step tax. Ignored unless the adaptive flag is on.
    param_sensitive_refusal_pending: bool = False

    def execution_step_budget(self) -> int:
        """The live protocol allowance, or the phased protocol's horizon."""
        if self.execution_step_budget_provider is not None:
            return self.execution_step_budget_provider()
        return utils.real_episode_step_budget(self.phase)

    def info_seeking_active(self) -> bool:
        """Whether the proactive info-seeking apparatus should run now.

        Off when info-seeking exploration is disabled outright. On
        whenever it is enabled and the adaptive flag is off (the
        original always-on behaviour). Under the adaptive flag it turns
        on only once the probe's physics sweep has found a plan whose
        success straddles the belief interval this run
        (``param_sensitive_refusal_pending``), so the agent spends real
        steps reducing uncertainty only after a fragile plan has
        actually been found.
        """
        if not CFG.agent_explorer_info_seeking:
            return False
        if not CFG.agent_explorer_info_seeking_adaptive:
            return True
        return self.param_sensitive_refusal_pending

    def note_stream_entry(self, entry: Dict[str, Any]) -> None:
        """Fold one streamed SDK entry into the context counters."""
        kind = entry.get("type")
        if kind == "assistant":
            self.context_turns += 1
            usage = entry.get("usage") or {}
            total = sum(
                int(usage.get(key) or 0)
                for key in ("input_tokens", "cache_creation_input_tokens",
                            "cache_read_input_tokens"))
            if total > 0:
                self.context_tokens = total
        elif kind == "system" and entry.get("subtype") == "compact_boundary":
            self.context_compactions += 1

    def begin_attempt(self) -> None:
        """Start a round's bookkeeping: its clock and rollout count."""
        self.attempt_rollout_count = 0
        self.attempt_start = time.monotonic()

    def pause_attempt_clock(self, seconds: float) -> None:
        """Push every armed wall-clock mark ``seconds`` into the future.

        Called by the session manager after it slept out a usage limit,
        so the wait is charged to neither the round nor the run_python
        call in flight, and the budget footer's elapsed time stays
        honest.
        """
        if seconds <= 0:
            return
        if self.attempt_start is not None:
            self.attempt_start += seconds
        if self.python_call_deadline is not None:
            self.python_call_deadline += seconds


@contextmanager
def decorrelated_rollout_seed(rollout_idx: int) -> Iterator[None]:
    """Give one repeat rollout its own motion-planner seed.

    A fresh env per rollout is NOT sufficient for independent samples:
    every stochastic step of a rollout (BiRRT sampling, IK restarts)
    reads the constant ``CFG.seed`` at call time, so N fresh-env repeats
    of the same plan are bit-identical replays and "N/N reliable" is one
    effective sample. run_20260722_204632 (domino_high_friction_turn
    seed 2) captured a plan validated 13/13 that was a coin flip on the
    real episode; every trials-mode result in that run's sessions was
    0/N or N/N, never mixed. Offsetting the seed per rollout varies the
    planned motion paths within the tolerance the planner already
    accepts - the same execution variability that separates the
    validation context from the real episode - so repeats become a real
    sample of execution noise.

    ``rollout_idx`` 0 keeps the base seed: the canonical first rollout
    stays reproducible and single-run (``trials=1``) behavior is
    unchanged. Enter this scope AFTER any fresh env is created so env
    construction (and its task-cache key) still sees the base seed.
    """
    if rollout_idx == 0:
        yield
        return
    base_seed = CFG.seed
    CFG.seed = base_seed + rollout_idx
    try:
        yield
    finally:
        CFG.seed = base_seed


@contextmanager
def absolute_rollout_seed(seed: Optional[int]) -> Iterator[None]:
    """Run a scope at an explicit motion-planner seed (None = no-op).

    The agent-facing counterpart of ``decorrelated_rollout_seed``:
    validation repeats and probe trials REPORT the planner seed each
    rollout ran at, and this scope lets a follow-up call re-run a plan
    at exactly that seed - the only way to reproduce a seed-dependent
    failure (e.g. one FLAKY validation rollout out of five) instead of
    re-sampling and hoping to draw it again. Composes with
    ``decorrelated_rollout_seed``: enter this first, and trial ``i``
    runs at ``seed + i``. Enter AFTER any fresh env is created so env
    construction (and its task-cache key) still sees the base seed.
    """
    if seed is None:
        yield
        return
    base_seed = CFG.seed
    CFG.seed = seed
    try:
        yield
    finally:
        CFG.seed = base_seed
