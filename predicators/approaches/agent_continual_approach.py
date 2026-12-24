"""The LLM agent arms of the continual protocol (docs/protocol/design.md).

Both arms mix :class:`ContinualPlayMixin` (the play loop) in front of
the approach class that holds their machinery:

* ``AgentContinualApproach`` (``agent_continual``) is C1's learner
  (hybrid simulator synthesis, parameter fit, predicate invention) on
  ``AgentSimPredicateInventionApproach``. There is no separate learning
  conversation: every round carries the model workbench, so the same
  session that acts in the environment also writes ``simulator.py`` and
  ``predicates.py``, fits them with ``sim.fit`` and validates plans with
  ``sim.run`` / ``sim.refine``. The ``sim`` probe reads the current
  files, so an edit is live on the next call; after the session the arm
  reloads the files, deploys the fit and installs the invented
  predicates.
* ``AgentContinualDirectApproach`` (``agent_continual_direct``) is the
  Direct agent on ``AgentBaseApproach``: the same env and skill tools,
  sandbox and journal, but no belief model, no ``sim`` and no
  ``run_python``. What it knows comes from the recorded data and the
  real environment. Its name says nothing of what the arm leaves out:
  the agent can read its run folder's path.

Neither arm starts with a predicate: the observation is the object
features and a render, the goal is its natural-language description,
and the model-based arm invents predicates as it learns. The allowlist
``agent_sim_learn_kept_predicates_names`` hands either arm env
predicates when an experiment wants that.
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, FrozenSet, List, \
    Optional, Set, Tuple

from predicators.agent_sdk import journal as journal_mod
from predicators.agent_sdk import material_screen, training_check
from predicators.agent_sdk.belief_probe import ProbeBudgetExceeded
from predicators.agent_sdk.fit_status import format_fit_status
from predicators.agent_sdk.goal_conditions import Recording, Report, \
    check_conditions, load_conditions
from predicators.agent_sdk.predictive_check import MAX_INFLATION
from predicators.agent_sdk.sandbox_prompts import build_claude_md
from predicators.agent_sdk.sandbox_setup import ReferenceFiles
from predicators.agent_sdk.speed_support import RecordedSpeeds, \
    SwitchFeatures, recorded_speeds, scored_bodies, switch_features
from predicators.agent_sdk.tools.claim_check import ClaimCheck
from predicators.agent_sdk.tools.context import mark_notes_shown
from predicators.agent_sdk.tools.continual_tools import CLAIM_TOOL_NAMES, \
    CONTINUAL_TOOL_NAMES, PRACTISE_HEAD, REWARD_MODEL_TOOL_NAMES, \
    play_tool_names
from predicators.agent_sdk.tools.exploration import ProbeSurface
from predicators.agent_sdk.tools.sandbox_guard import \
    _screen_text_for_sandbox_escape
from predicators.agent_sdk.tools.synthesis import create_synthesis_tools
from predicators.agent_sdk.training_check import ParamRange
from predicators.approaches.agent_base_approach import AgentBaseApproach
from predicators.approaches.agent_sim_learning_approach import \
    count_residual_hits, residual_hint_from_hits, \
    resolve_kept_predicate_names
from predicators.approaches.agent_sim_predicate_invention_approach import \
    AgentSimPredicateInventionApproach, predicates_context
from predicators.approaches.continual_play_mixin import ContinualPlayMixin
from predicators.approaches.scene_package_mixin import ScenePackageMixin
from predicators.code_sim_learning.config import DEFAULT_NOISE_SIGMA, \
    SysIdConfig
from predicators.code_sim_learning.fit_space import ParamSpec
from predicators.code_sim_learning.parameter_belief import ParameterBelief
from predicators.code_sim_learning.rollout_env import dispose_env
from predicators.code_sim_learning.scene_manifest import files_only_legend
from predicators.code_sim_learning.trajectory_prep import \
    compute_residual_scaling
from predicators.code_sim_learning.utils import LearnedSimulator, \
    apply_rules, read_residual_env
from predicators.envs import create_new_env
from predicators.observation_noise import ObservationNoise
from predicators.option_model import _OptionModelBase, _OracleOptionModel
from predicators.run.episode import EpisodeOver
from predicators.settings import CFG
from predicators.structs import Action, LowLevelTrajectory, Predicate, State

if TYPE_CHECKING:  # pragma: no cover - the run package imports approaches
    from predicators.run.continual import ProtocolSession

# The env predicates an arm starts with unless the CFG allowlist hands
# it some: none.
NO_ENV_PREDICATES: FrozenSet[str] = frozenset()

# The agent's own helpers around the probe, loaded into the run_python
# namespace at every round start so they survive compaction and resume.
PROBE_EXTENSION_FILE = "probe_ext.py"

_Triple = Tuple[State, Action, State]


@dataclass
class _EpisodeTriples:
    """One recorded episode's transitions, their base-sim predictions and
    residual hits, extended as the episode grows.

    ``first_state`` names the episode: the recording keeps its state
    objects across syncs, so the first one identifies the episode and
    pins it against id reuse.
    """
    first_state: State
    obs: List[_Triple] = field(default_factory=list)
    base: List[_Triple] = field(default_factory=list)
    hits: Dict[Tuple[str, str], int] = field(default_factory=dict)


@dataclass
class _Workbench:
    """The model workbench's data over the run.

    The lists are what the ``run_python`` namespace, the synthesis
    toolkit and the probe hold by reference; every charged env call
    extends them in place (:meth:`AgentContinualApproach.
    _refresh_workbench`), so a fit, a rollout or the agent's own code
    sees the recording as it stands. The base env predicts the new
    transitions; it opens on first use and is released with the round.
    """
    trajectories: List[LowLevelTrajectory] = field(default_factory=list)
    obs_triples: List[_Triple] = field(default_factory=list)
    base_pred_triples: List[_Triple] = field(default_factory=list)
    inferred_hint: Dict[str, List[str]] = field(default_factory=dict)
    episodes: Dict[int, _EpisodeTriples] = field(default_factory=dict)
    env: Optional[Any] = None
    # The recording's shape (one action count per episode) at the last
    # refresh: a change invalidates the engine's memoized fits.
    fingerprint: Tuple[int, ...] = ()


# What one round stashes for its post-round finalize: the workbench, the
# synthesis paths, the extra artifact paths.
_RoundModel = Tuple[_Workbench, Any, Dict[str, str]]


class AgentContinualApproach(ContinualPlayMixin, ScenePackageMixin,
                             AgentSimPredicateInventionApproach):
    """C1's learner (hybrid simulator, parameter fit, predicate invention)
    playing under the continual protocol, modelling in the rounds it plays."""

    _save_suffix = "AgentContinual"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The workbench's data lives for the run (its base-sim
        # predictions are computed once per transition); the round's
        # paths are set in _round_extra_tools and consumed in
        # _after_round.
        self._workbench = _Workbench()
        self._round_model: Optional[_RoundModel] = None
        self._fit_version_before: Optional[str] = None
        self._episodes_at_last_fit = 0
        # What loading ./probe_ext.py did at the round's start, for the
        # query's model line.
        self._probe_ext_status = ""
        self._last_round_modelled = False
        # The last report of _goal_conditions, with what it rests on.
        self._conditions_report: Optional[Tuple[Any, Report]] = None

    @classmethod
    def get_name(cls) -> str:
        return "agent_continual"

    # -- The arm's declarations -------------------------------------------

    def _continual_tool_names(self) -> List[str]:
        claims = CLAIM_TOOL_NAMES if CFG.continual_claim_check else []
        return ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES) + claims

    def _resolve_kept_names(self) -> Optional[FrozenSet[str]]:
        """No env predicate by default under the protocol; the CFG allowlist
        can hand the agent some."""
        return resolve_kept_predicate_names(NO_ENV_PREDICATES)

    def _learning_cycle_index(self) -> int:
        """Snapshot files are tagged by round number, so
        ``simulator_versions/`` reads chronologically across the run."""
        return self._rounds_played

    def _play_system_prompt(self) -> str:
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.play_prompts import build_play_system_prompt
        return build_play_system_prompt(
            self._continual_tool_names(),
            base_sim_refs=self._base_sim_reference_paths(),
            model_contract=self._play_model_contract(),
            **self._play_prompt_options())

    def _play_model_contract(self, **options: Any) -> str:
        """The contract of the model files (docs/protocol/design.md, 5).

        Model memory follows CFG.partially_observable, the system-
        identification menu is the base env's. ``options`` are the
        frozen arms' keyword arguments for build_model_contract.
        """
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.play_prompts import build_model_contract
        return build_model_contract(
            partially_observable=CFG.partially_observable,
            physical_params_section=self._physical_params_prompt_section(),
            declared_params_only=CFG.agent_sim_learn_declared_params_only,
            **options)

    def _play_prompt_options(self) -> Dict[str, Any]:
        """Extra keyword arguments for build_play_system_prompt.

        The frozen arms pass their arm statement here.
        """
        if CFG.continual_provide_scene_package:
            return {"scene_package": True}
        return {}

    def _probe_surface(self) -> ProbeSurface:
        """What this arm's ``sim`` probe accepts (``run_python``'s
        description)."""
        return ProbeSurface(fit=self._fit_available(),
                            uncertainty=CFG.continual_uncertainty_decisions)

    def _no_model_section(self) -> str:
        """The play_query section shown while no model file exists."""
        return "no_model"

    def _fit_available(self) -> bool:
        """Whether the harness fits parameters in this arm.

        Frozen and no-fitting arms return False, so the query never asks
        for a refit that the probe would refuse.
        """
        return True

    def _model_status(self, session: ProtocolSession) -> str:
        n_eps, n_steps = self._episode_counts(session)
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.prompt_templates import render
        if self._current_simulator_version is None:
            status = render("play_query",
                            self._no_model_section(),
                            n_episodes=str(n_eps),
                            n_steps=str(n_steps))
        else:
            status = self._loaded_model_status(n_eps, n_steps)
        if self._probe_ext_status:
            status += f" {self._probe_ext_status}"
        unmoved = self._unmoved_readings_note(session)
        return status + (f"\n{unmoved}" if unmoved else "")

    def _unmoved_readings_note(self,
                               session: ProtocolSession) -> Optional[str]:
        """Under ``continual_unmoved_readings_note``, the readings that stood
        at zero in every recording, on the message that opens a level without
        resets; None on any other message, and where the agent's own conditions
        take its place (``continual_goal_conditions_check``)."""
        if not CFG.continual_unmoved_readings_note or self._level_rounds \
                or CFG.continual_goal_conditions_check:
            return None
        obs = session.observe()
        if obs.ledger.resets_allowed:
            return None
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.unmoved_readings import unmoved_note, \
            unmoved_readings
        return unmoved_note(
            unmoved_readings([t.states for t in self._get_all_trajectories()],
                             ObservationNoise.from_cfg(),
                             {obj.type.name
                              for obj in obs.frame}))

    def _loaded_model_status(self, n_eps: int, n_steps: int) -> str:
        """The play_query section shown once a model file exists."""
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.prompt_templates import render
        new = max(0, n_eps - self._episodes_at_last_fit)
        refit_note = (" Refit with `sim.fit()` before you rely on the "
                      "model." if new and self._fit_available() else "")
        return render("play_query",
                      "model_status",
                      simulator_version=self._current_simulator_version
                      or "none",
                      predicates_version=self._current_predicates_version
                      or "none",
                      fit_status=self._fit_status_text(),
                      n_episodes=str(n_eps),
                      n_steps=str(n_steps),
                      new_episodes=str(new),
                      refit_note=refit_note)

    def _round_was_productive(self, session: ProtocolSession, state: Any,
                              steps_before: int, steps_after: int) -> bool:
        del session, state
        return steps_after > steps_before or self._last_round_modelled

    def _round_record_extra(self, state: Any) -> str:
        del state
        if not self._last_round_modelled:
            return ""
        return (f"Model updated: simulator.py "
                f"{self._current_simulator_version}, predicates.py "
                f"{self._current_predicates_version or 'none'}; fit "
                f"{self._fit_status_text()}.")

    # -- The model workbench, installed per round -----------------

    def _round_extra_tools(self, session: ProtocolSession) -> List[Any]:
        """Build the model workbench for this round: the synthesis
        ``run_python`` over the recorded data and the ``sim`` probe on the
        agent's own ``simulator.py`` / ``predicates.py``.

        The probe reads the files fresh each call (``sim.fit`` publishes
        the fit, ``sim.run`` / ``sim.refine`` roll the candidate
        forward), so the agent models and validates in the conversation
        it acts in. :meth:`_after_round` deploys what it wrote.
        """
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.belief_probe import _check_time_budget, \
            build_probe_namespace, probe_class_name
        bench = self._workbench
        self._refresh_workbench()
        trajectories = bench.trajectories
        base_pred_triples = bench.base_pred_triples
        inferred_hint = bench.inferred_hint
        paths = self._resolve_synthesis_paths()
        extra_paths = self._compute_extra_synthesis_paths(paths.base)
        self._round_model = (bench, paths, extra_paths)
        self._fit_version_before = self._probe_fit_state().get("version")

        exec_ns = self._build_synthesis_exec_ns(trajectories)
        ctx = self._tool_context
        ctx.learn_cycle_index = self._learning_cycle_index()
        ctx.shown_notes.clear()
        toolkit = create_synthesis_tools(
            exec_ns,
            base_pred_triples,
            inferred_hint,
            simulator_file=paths.simulator_file,
            versions_dir=paths.versions_dir,
            approach=self,
            sandbox_dir=paths.base,
            sandbox_dir_for_agent=paths.sandbox_dir_for_agent,
            cycle_index_provider=self._learning_cycle_index,
            budget_check=lambda: _check_time_budget(self._tool_context),
            probe_surface=self._probe_surface(),
            # The notes gate lets a request through once the notes of its
            # rehearsal have been in an output the agent was given.
            output_observer=((lambda text: mark_notes_shown(
                ctx.live_rehearsals, ctx.shown_notes, text))
                             if CFG.continual_rehearsal_notes_gate else None),
        )
        self._install_extra_synthesis_surfaces(exec_ns, base_pred_triples,
                                               inferred_hint, extra_paths)
        candidate_provider = self._make_candidate_probe_model_provider(
            paths.simulator_file, trajectories)

        def probe_model() -> _OptionModelBase:
            # Before a candidate exists the probe runs the real skill
            # controllers over the visible base physics (hidden
            # mechanisms disabled), as the prompt says: reach, grasp
            # and collision feasibility rehearse from the first round.
            # Bridge seed 2 of the Sept 17, 2026 Sonnet pilots never
            # wrote a model and never rehearsed a pick; a `sim` that
            # raised without a file gave it no reason to.
            if os.path.isfile(paths.simulator_file):
                return candidate_provider()
            ctx.probe_param_status = (
                "no model yet: the visible base physics with hidden "
                "mechanisms disabled, running the real skill controllers")
            return self._base_physics_probe_model()

        ctx.probe_option_model_provider = probe_model
        ctx.probe_fit_provider = toolkit.fit_runner
        ctx.probe_validation_provider = toolkit.validation_runner
        ctx.probe_residuals_provider = toolkit.residuals_runner

        def current_observation() -> State:
            # Load a present candidate at its carried/declared values before
            # replaying observed memory. This never fits or takes a real step.
            if os.path.isfile(paths.simulator_file):
                assert ctx.probe_option_model_provider is not None
                ctx.probe_option_model_provider()
            obs = session.observe()
            ctx.current_belief = obs.belief
            return obs.frame

        ctx.current_observation_provider = current_observation
        ctx.skill_record_provider = session.skill_record
        if int(CFG.belief_joint_draws) > 0 and \
                CFG.continual_uncertainty_decisions:
            ctx.joint_draws_provider = session.joint_draws
            ctx.branch_observer_provider = session.branch_observer
            ctx.added_draws_provider = (self.added_draw_values if
                                        CFG.belief_keep_cut_ranges else None)
            ctx.joint_fractions_provider = lambda: session.joint_atom_fractions(
                int(CFG.belief_joint_draws))
            ctx.episode_prefix_provider = lambda: session.episode_prefix(
                smoothed=CFG.belief_prefix_frames == "smoothed")
        ctx.skill_gate = (self._make_skill_gate(session, paths.simulator_file,
                                                trajectories)
                          if CFG.continual_require_model_on_test else None)
        ctx.live_rehearsals.clear()
        ctx.model_doubt = None
        ctx.loss_seen = False
        ctx.practise_gate = (self._make_practise_gate(session)
                             if CFG.continual_practise_after_reset else None)
        ctx.claim_check = (ClaimCheck(
            os.path.join(self._get_log_dir(), "claims.jsonl"))
                           if CFG.continual_claim_check else None)
        ctx.recording_count = lambda: len(self._get_all_trajectories())
        # The gate asks for a joint rehearsal, so it needs joint draws.
        ctx.rehearsal_gate = (
            self._make_rehearsal_gate(session)
            if CFG.continual_rehearsal_gate and int(CFG.belief_joint_draws) > 0
            and CFG.continual_uncertainty_decisions else None)
        ctx.training_rehearsal_gate = (self._make_training_rehearsal_gate(
            session, paths.simulator_file,
            trajectories) if (CFG.continual_training_ready_gate
                              and ctx.rehearsal_gate is not None) else None)
        self._install_whole_plan_check(session)
        # The predictive check scores a request's outcome on the features
        # the current model scores, against draws whose program and
        # temperature each rehearsal records.
        check = CFG.continual_predictive_check
        ctx.scored_features_provider = self._scored_features if check else None
        ctx.feature_width_provider = self._feature_widths if check else None
        ctx.recorded_ranges_provider = (self._recorded_ranges
                                        if check else None)
        ctx.recorded_speeds_provider = (self._recorded_speeds if check
                                        and CFG.continual_rehearsal_speed_note
                                        else None)
        ctx.prediction_basis_provider = (self._prediction_basis
                                         if check else None)
        ctx.reach_note_provider = (self._reach_note
                                   if CFG.continual_fit_reach_check else None)
        ctx.bound_note_provider = (self._bound_note
                                   if CFG.continual_fit_bound_note else None)
        redraws = int(CFG.continual_memory_noise_redraws)
        ctx.memory_noise_note_provider = ((
            lambda: session.memory_noise_note(redraws))
                                          if redraws > 0 else None)
        probe_ns = build_probe_namespace(ctx)
        # The name the arm's agent knows its probe class by.
        probe_name = probe_class_name()
        exec_ns["sim"] = probe_ns["sim"]
        exec_ns[probe_name] = probe_ns[probe_name]
        ctx.material_screen = (self._make_material_screen(probe_ns[probe_name])
                               if CFG.belief_undeclared_material_screen else
                               None)
        self._load_probe_extension(exec_ns, paths.base)
        declared = set(self._get_synthesis_tool_names() or ())
        return [t for t in toolkit.tools if getattr(t, "name", "") in declared]

    def _load_probe_extension(self, exec_ns: Dict[str, Any],
                              sandbox_dir: str) -> None:
        """Run the agent's ``./probe_ext.py`` in the ``run_python`` namespace.

        The namespace is rebuilt every round and lost on a resume, so
        helpers the agent wraps around ``sim`` (sweeps, scoring loops,
        layout builders) vanished with the context unless it re-ran them
        by hand (domino m2 and m3, 2026-09-05, both rebuilt their
        helpers from the session log). The file's top-level definitions
        land next to ``sim``, ``trajectories`` and the rest, under the
        same sandbox screen as ``run_python`` code; what happened is
        reported in the query's model line (:meth:`_model_status`).
        """
        path = os.path.join(sandbox_dir, PROBE_EXTENSION_FILE)
        self._probe_ext_status = ""
        if not os.path.isfile(path):
            return
        with open(path, encoding="utf-8") as f:
            code = f.read()
        reason = _screen_text_for_sandbox_escape(code, sandbox_dir)
        if reason is not None:
            self._probe_ext_status = (
                f"`./{PROBE_EXTENSION_FILE}` was NOT loaded: the sandbox "
                f"guard blocked it ({reason}).")
            return
        before = set(exec_ns)
        prev_cwd = os.getcwd()
        try:
            os.chdir(sandbox_dir)
            exec(compile(code, f"./{PROBE_EXTENSION_FILE}", "exec"), exec_ns)  # pylint: disable=exec-used
        except Exception as e:  # pylint: disable=broad-except
            logging.warning("[Continual agent] %s failed to load: %s",
                            PROBE_EXTENSION_FILE, e)
            self._probe_ext_status = (
                f"`./{PROBE_EXTENSION_FILE}` failed to load "
                f"({type(e).__name__}: {e}); its definitions are missing "
                "from `run_python` until you fix it.")
            return
        finally:
            os.chdir(prev_cwd)
        names = sorted(n for n in set(exec_ns) - before
                       if not n.startswith("_"))
        listed = f" ({', '.join(names)})" if names else ""
        self._probe_ext_status = (
            f"`./{PROBE_EXTENSION_FILE}` loaded into `run_python`{listed}.")

    def _round_hooks(self, session: ProtocolSession) -> Dict[str, list]:
        del session
        if self._round_model is None:
            return {}
        _, paths, extra_paths = self._round_model
        targets = self._build_write_snapshot_targets(paths.simulator_file,
                                                     paths.versions_dir,
                                                     extra_paths)
        return self._build_synthesis_session_hooks(targets, paths.base)

    def _after_round(self, session: ProtocolSession, state: Any) -> None:
        """Deploy the round's files and parameter values without fitting."""
        del state
        self._last_round_modelled = False
        if self._round_model is None:
            return
        bench, paths, extra_paths = self._round_model
        try:
            self._deploy_session_model(session, bench.trajectories,
                                       bench.base_pred_triples,
                                       bench.inferred_hint, paths, extra_paths)
        except Exception as e:  # pylint: disable=broad-except
            logging.exception("[Continual agent] deploying the session's "
                              "model failed")
            self._append_model_journal(paths, f"deploy failed: {e}")
        finally:
            self._clear_probe_providers()
            self._round_model = None
            self._release_workbench_env()

    def _refresh_arm_data(self, session: ProtocolSession) -> None:
        del session
        self._refresh_workbench()

    def _deploy_session_model(self, session: ProtocolSession,
                              trajectories: List[LowLevelTrajectory],
                              base_pred_triples: List[Any],
                              inferred_hint: Dict[str, List[str]], paths: Any,
                              extra_paths: Dict[str, str]) -> None:
        loaded = self._load_synthesis_artifacts(trajectories, inferred_hint,
                                                paths, extra_paths)
        if loaded is None:
            # No loadable simulator.py this session: the prior model, if
            # any, still stands.
            return
        rules, specs, residual_features = loaded
        self._residual_rules = rules
        self._residual_features = residual_features
        self._fit_params_after_synthesis(rules, specs, base_pred_triples,
                                         residual_features)
        if self._residual_env_cls is not None or (
                self._residual_rules is not None and self._fitted_params):
            _rules, _params = self._residual_rules, self._fitted_params

            def _step_fn(s: State, c: Any) -> Any:
                return apply_rules(s, _rules, _params, cmds=c)

            self._learned_simulator = LearnedSimulator(
                step_fn=_step_fn, name="agent_synthesized")
            combined = self._build_combined_simulator(self._learned_simulator)
            self._option_model = self._build_option_model(combined)
        self._last_round_modelled = True
        fit_version = self._probe_fit_state().get("version")
        if fit_version is not None and fit_version != self._fit_version_before:
            self._episodes_at_last_fit = len(self._online_trajectories)
            session.record_sandbox("fits", 1)
        # The invented predicates the runner abstracts with (Wait
        # targets, divergence checks) follow the model.
        self._sync_tool_context()
        session.abstract_predicates = set(self._get_all_predicates())
        self._append_model_journal(
            paths, f"simulator {self._current_simulator_version}, predicates "
            f"{self._current_predicates_version}, {self._fit_status_text()}")

    def _clear_probe_providers(self) -> None:
        ctx = self._tool_context
        ctx.probe_option_model_provider = None
        ctx.probe_fit_provider = None
        ctx.added_draws_provider = None
        ctx.probe_validation_provider = None
        ctx.probe_residuals_provider = None
        ctx.current_observation_provider = None
        ctx.skill_record_provider = None
        ctx.skill_gate = None
        ctx.rehearsal_gate = None
        ctx.material_screen = None
        ctx.training_rehearsal_gate = None
        self._remove_whole_plan_check()
        ctx.scored_features_provider = None
        ctx.feature_width_provider = None
        ctx.recorded_ranges_provider = None
        ctx.recorded_speeds_provider = None
        ctx.prediction_basis_provider = None
        ctx.reach_note_provider = None
        ctx.bound_note_provider = None
        ctx.memory_noise_note_provider = None
        ctx.probe_param_status = None
        ctx.probe_artifact_loaders.clear()
        ctx.learn_cycle_index = None
        ctx.extra_session_hooks = {}

    # -- The test-level model gate ----------------------------------

    def _make_skill_gate(self, session: ProtocolSession, simulator_file: str,
                         trajectories: List[LowLevelTrajectory]) -> Any:
        """The ``ToolContext.skill_gate`` of this round under
        ``continual_require_model_on_test``: on a test level, and under
        ``continual_practise_after_reset`` on a reset train level, the
        skill tools refuse until :meth:`_model_readiness` is satisfied;
        on another train level (evidence collection) and once the level
        is over they never refuse."""
        practising = self._make_practise_gate(session)

        def gate() -> Optional[str]:
            try:
                split = session.observe().level.split
            except EpisodeOver:
                return None
            if split == "test":
                return self._model_readiness(simulator_file, trajectories)
            if practising():
                return self._model_readiness(simulator_file, trajectories,
                                             PRACTISE_HEAD)
            return None

        return gate

    @staticmethod
    def _make_practise_gate(session: ProtocolSession) -> Any:
        """The ``ToolContext.practise_gate`` of this round: under
        ``continual_practise_after_reset``, whether the level in progress is a
        train level the agent has reset.

        A won level is over, so a reset level in progress has no win;
        the first attempt stays free, since a model needs a recording.
        """

        def applies() -> bool:
            if not CFG.continual_practise_after_reset:
                return False
            try:
                obs = session.observe()
            except EpisodeOver:
                return False
            return (obs.level.split == "train" and obs.ledger.level_resets >= 1
                    and not obs.held)

        return applies

    @staticmethod
    def _make_rehearsal_gate(session: ProtocolSession) -> Any:
        """The ``ToolContext.rehearsal_gate`` of this round under
        ``continual_rehearsal_gate``: whether the level in progress is a test
        level, where a skill request waits for a rehearsal on the joint
        belief from the current observation; a train level (evidence
        collection) and a finished level never wait."""

        def applies() -> bool:
            try:
                return session.observe().level.split == "test"
            except EpisodeOver:
                return False

        return applies

    def _make_training_rehearsal_gate(
            self, session: ProtocolSession, simulator_file: str,
            trajectories: List[LowLevelTrajectory]) -> Any:
        """The ``ToolContext.training_rehearsal_gate`` of this round under
        ``continual_training_ready_gate``: whether a skill request on the
        level in progress waits for a rehearsal as on a test level.

        It does on a training level once the model could be deployed
        (:meth:`_model_readiness`), until the run has used
        ``continual_training_ready_step_share`` of its steps. Before
        there is such a model the level is evidence collection and
        nothing waits. Fan es1 seed 0 fitted its model seven times, won
        its training level with no rehearsal, and then had no test plan
        that passed the rehearsal gate.
        """

        def applies() -> bool:
            try:
                obs = session.observe()
            except EpisodeOver:
                return False
            ledger = obs.ledger
            spent = float(CFG.continual_training_ready_step_share)
            if obs.level.split != "train" or obs.held or \
                    ledger.run_steps >= spent * ledger.step_cap:
                return False
            return self._model_readiness(simulator_file, trajectories) is None

        return applies

    # -- The check of a won training level ------------------------------------

    def holds_won_training_levels(self) -> bool:
        """Whether a won training level waits for a whole plan that wins in
        rehearsal from its start (``continual_training_whole_plan_check``).

        The check needs joint draws.
        """
        return bool(CFG.continual_training_whole_plan_check
                    and int(CFG.belief_joint_draws) > 0
                    and CFG.continual_uncertainty_decisions)

    def _install_whole_plan_check(self, session: ProtocolSession) -> None:
        """Give the round's probe what the check needs on a training level."""
        ctx = self._tool_context
        level = session.level_index
        if not self.holds_won_training_levels() or \
                session.levels[level].split != "train":
            return
        ctx.start_draws_provider = session.start_draws
        ctx.knowledge_provider = lambda: self._knowledge(level)
        ctx.level_held = lambda: session.level_card().held
        simulator_file = self._resolve_synthesis_paths().simulator_file
        ctx.model_problem_provider = lambda: self._model_readiness(
            simulator_file, self._get_all_trajectories(), "Won training level:"
        )
        if CFG.continual_training_experiment_hint:
            ctx.param_ranges_provider = self._param_ranges
        if CFG.continual_goal_conditions_check and \
                level + 1 < len(session.levels) and \
                session.levels[level + 1].split == "test":
            ctx.goal_conditions_provider = \
                lambda: self._goal_conditions(session)

    def _remove_whole_plan_check(self) -> None:
        ctx = self._tool_context
        ctx.start_draws_provider = None
        ctx.knowledge_provider = None
        ctx.level_held = None
        ctx.model_problem_provider = None
        ctx.param_ranges_provider = None
        ctx.goal_conditions_provider = None

    def _knowledge(self,
                   level: int) -> Tuple[int, Optional[str], Optional[int]]:
        """What the model rests on now: the level, the digest of its file, and
        the recorded steps its last fit read."""
        state = self._probe_fit_state()
        digest = self._current_simulator_digest()
        fitted = (state.get("recorded_steps")
                  if state.get("digest") == digest else None)
        return level, digest, fitted

    def _whole_plan_shortfall(self, session: ProtocolSession) -> Optional[str]:
        ctx = self._tool_context
        # The round that ended took its providers with it.
        self._install_whole_plan_check(session)
        try:
            return training_check.shortfall(ctx)
        finally:
            self._remove_whole_plan_check()

    def _untested_conditions(self, session: ProtocolSession) -> str:
        self._install_whole_plan_check(session)
        try:
            return training_check.untested_conditions(self._tool_context)
        finally:
            self._remove_whole_plan_check()

    def _goal_conditions(self, session: ProtocolSession) -> Report:
        """Where the conditions ``predicates.py`` declares stand against the
        recordings of every training level.

        Read again when the file, its parameter values or the recordings
        changed.
        """
        path = os.path.join(self._resolve_synthesis_paths().base,
                            "predicates.py")
        code = None
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                code = f.read()
        ledger = session.observe().ledger
        key = (code, tuple(sorted(self._fitted_params.items())),
               ledger.run_steps, ledger.run_resets)
        if self._conditions_report is not None and \
                self._conditions_report[0] == key:
            return self._conditions_report[1]
        report = check_conditions(
            load_conditions(code, predicates_context(self)),
            self._training_recordings(session))
        self._conditions_report = (key, report)
        logging.info(
            "[Continual agent] conditions at step %d: problems %s; untested "
            "%s; reasons %s", ledger.run_steps, list(report.problems),
            [str(u) for u in report.untested], report.excused)
        return report

    def _training_recordings(self,
                             session: ProtocolSession) -> List[Recording]:
        """Every episode so far, numbered as ``sim.fit(traj_idxs=...)`` numbers
        the recordings."""
        episodes = [
            ep for level in range(session.level_index)
            for ep in session.previous_level_episodes(level)
        ] + session.level_episodes()
        first = len(self._offline_dataset.trajectories)
        return [
            Recording(first + k, ep["states"], ep["end"], ep["after_end"])
            for k, ep in enumerate(ep for ep in episodes if ep["actions"])
        ]

    def _param_ranges(self) -> Dict[str, ParamRange]:
        """The declared range of each parameter a rollout's world applies."""
        return {
            spec.name: ParamRange(float(spec.lo), float(spec.hi),
                                  spec.scale == "log")
            for spec in self._world_param_specs()
            if spec.lo is not None and spec.hi is not None
        }

    def _world_param_specs(self) -> List[ParamSpec]:
        """The parameters a rollout's world applies."""
        return list(self._physical_param_specs)

    def _scored_features(self) -> Optional[Dict[str, List[str]]]:
        """The features the loaded model's fit scores (its RESIDUAL_FEATURES),
        or None before a model loads."""
        declared = getattr(getattr(self, "_residual_env_cls", None),
                           "RESIDUAL_FEATURES", None)
        return declared if isinstance(declared, dict) else None

    def _recorded_ranges(
            self) -> Optional[Dict[Tuple[str, str], Tuple[float, float]]]:
        """Each feature the loaded model scores, over every recorded state:

        (type name, feature) -> (lowest, highest). Cached per scored set
        and recording count.
        """
        features = self._scored_features()
        if not features or not self._fit_trajectories:
            return None
        key = (tuple(sorted((t, tuple(f)) for t, f in features.items())),
               sum(len(traj.states) for traj in self._fit_trajectories))
        cached = getattr(self, "_recorded_range_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        ranges: Dict[Tuple[str, str], Tuple[float, float]] = {}
        for traj in self._fit_trajectories:
            for state in traj.states:
                for obj in state:
                    for feature in features.get(obj.type.name, ()):
                        if feature not in obj.type.feature_names:
                            continue
                        value = float(state.get(obj, feature))
                        lo, hi = ranges.get((obj.type.name, feature),
                                            (value, value))
                        ranges[(obj.type.name, feature)] = (min(lo, value),
                                                            max(hi, value))
        setattr(self, "_recorded_range_cache", (key, ranges))
        return ranges

    def _recorded_speeds(
            self) -> Optional[Tuple[SwitchFeatures, RecordedSpeeds]]:
        """The switch features the recordings show and each scored body type's
        top speed under each switch pattern.

        Cached per scored set and recording count.
        """
        features = self._scored_features()
        if not features or not self._fit_trajectories:
            return None
        key = (tuple(sorted((t, tuple(f)) for t, f in features.items())),
               sum(len(traj.states) for traj in self._fit_trajectories))
        cached = getattr(self, "_recorded_speed_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        recordings = [traj.states for traj in self._fit_trajectories]
        switches = switch_features(recordings)
        speeds = recorded_speeds(recordings, scored_bodies(features), switches)
        setattr(self, "_recorded_speed_cache", (key, (switches, speeds)))
        return switches, speeds

    def _reach_note(self) -> Optional[str]:
        """The reach check of the canonical fit, when that fit ran on
        ``simulator.py`` as it is now; None otherwise."""
        return self._fit_note("reach")

    def _bound_note(self) -> Optional[str]:
        """The canonical fit's parameters at a declared bound, when that fit
        ran on ``simulator.py`` as it is now; None otherwise."""
        return self._fit_note("bounds")

    def _fit_note(self, key: str) -> Optional[str]:
        """The canonical fit's reminder under ``key``, when that fit ran on
        ``simulator.py`` as it is now; None otherwise."""
        state = self._probe_fit_state()
        note = state.get(key)
        digest = self._current_simulator_digest()
        if not note or digest is None or state.get("digest") != digest:
            return None
        return str(note)

    def parameter_belief(self) -> Optional[ParameterBelief]:
        """The parameter belief, at no less than the temperature the
        predictive check has found the fitted program's draws need (see
        :meth:`ParameterBelief.inflated`); an edit of the program starts
        over."""
        belief, fitted = self._sourced_parameter_belief()
        factor = self._predictive_factor(belief, fitted)
        if belief is not None and factor > 1.0:
            return belief.inflated(factor)
        return belief

    def _predictive_factor(self, belief: Optional[ParameterBelief],
                           fitted: Optional[str]) -> float:
        """The factor that brings the belief the program ``fitted`` was fitted
        to up to the temperature the predictive check found it needs."""
        ctx = self._tool_context
        if (belief is None or fitted is None
                or fitted != ctx.predictive_program):
            return 1.0
        return float(
            min(max(1.0, ctx.predictive_temperature / belief.noise_scale),
                MAX_INFLATION))

    def _feature_widths(self) -> Optional[Dict[Tuple[str, str], float]]:
        """The width the fit's likelihood scores each scored feature's error
        with, in the feature's units: ``noise_sigma`` times the residual scale
        the fit computes from its recordings (their span, with the declared
        observation noise folded in).

        The predictive check expects an outcome within this much of each
        draw, as the fit's own model does. Cached per program and
        recording count.
        """
        features = self._scored_features()
        if not features:
            return None
        key = (self._current_simulator_digest(), len(self._fit_trajectories),
               tuple(sorted((t, tuple(f)) for t, f in features.items())))
        cached = getattr(self, "_feature_width_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        state = self._probe_fit_state()
        result = state.get("fit_result")
        sigma = float(
            getattr(result, "noise_sigma", None) or DEFAULT_NOISE_SIGMA)
        scaling = compute_residual_scaling(
            self._rollout_fit_trajectories(features),
            features,
            config=SysIdConfig.from_cfg(),
            noise_sigma=sigma)
        widths: Optional[Dict[Tuple[str, str], float]] = None
        if scaling is not None:
            widths = {(t, f): sigma * float(scaling.scales.get((t, f), 1.0))
                      for t, feats in features.items() for f in feats}
        setattr(self, "_feature_width_cache", (key, widths))
        return widths

    def _prediction_basis(self) -> Optional[Tuple[str, float]]:
        """The fitted program the joint draws come from and the temperature
        they are drawn at, or None while they come from the prior."""
        belief, fitted = self._sourced_parameter_belief()
        if belief is None or fitted is None:
            return None
        return fitted, belief.noise_scale * self._predictive_factor(
            belief, fitted)

    def _model_readiness(self,
                         simulator_file: str,
                         trajectories: List[LowLevelTrajectory],
                         level_head: str = "Test level:") -> Optional[str]:
        """Why the sandbox's ``simulator.py`` could not be deployed right now,
        or None when it could.

        Mirrors :meth:`_deploy_session_model`'s requirements so an
        artifact the gate accepts is one the round's end deploys: the
        file exists and execs, and it declares ``RESIDUAL_FEATURES``
        (the deploy asserts it; Boil and Fan Sonnet runs on Sept 16,
        2026 wrote models without it and ran on base physics). Fitting
        is the agent's call here: a round deploys an unfitted model at
        its carried or declared values. An arm whose parameters start
        from guesses also asks for a fit (:meth:`_fit_readiness`). Loads
        are cached by content digest so a sweep of ``skills_invoke``
        calls execs the file once.
        """
        # The arm whose text names no arm says what the request waits for.
        head = (f"{level_head} a skill request waits for your model. "
                if CFG.continual_point_values_only else
                f"{level_head} this arm acts through its model. ")
        if not os.path.isfile(simulator_file):
            return (head + "Write `./simulator.py` (RESIDUAL_ENV with "
                    "AGENT_PARAM_SPECS and RESIDUAL_FEATURES) in run_python "
                    "and rehearse the plan before invoking a skill.")
        with open(simulator_file, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        cache = getattr(self, "_readiness_cache_store", None)
        if cache is None:
            cache = {}
            setattr(self, "_readiness_cache_store", cache)
        if cache.get("digest") != digest:
            rules, specs, features, ns = \
                self._load_simulator_from_module_file(
                    simulator_file, trajectories)
            subclass = (read_residual_env(ns)
                        if isinstance(ns, dict) else None)
            cache.clear()
            cache.update(digest=digest,
                         loadable=rules is not None and specs is not None,
                         features=features is not None,
                         params=bool(specs)
                         or bool(getattr(subclass, "AGENT_PARAM_SPECS", [])))
        if not cache["loadable"]:
            return (head + "`./simulator.py` does not load (run "
                    "`sim.reset(current=True)` in run_python to see the "
                    "error); fix it first.")
        if not cache["features"]:
            scorer = ("the harness"
                      if CFG.agent_sim_learn_fit_invisible else "the fit")
            return (head + "`./simulator.py` declares no RESIDUAL_FEATURES, "
                    "so it cannot be deployed. Declare RESIDUAL_FEATURES on "
                    f"the subclass first: the observed features {scorer} "
                    "scores your model on, such as the poses forces move "
                    "and the readings your mechanisms change.")
        if cache["params"]:
            return self._fit_readiness(head, digest)
        return None

    def _fit_readiness(  # pylint: disable=useless-return
            self, head: str, digest: str) -> Optional[str]:
        """Why a loadable model with parameters must not act yet, given the
        digest of its file, or None; the supplied-base arms leave fitting to
        the agent."""
        del head, digest
        return None

    def _base_physics_probe_model(self) -> _OracleOptionModel:
        """The probe's model before a candidate ``simulator.py`` exists: the
        real skill controllers over the stock planning base env, the visible
        physics with hidden mechanisms disabled.

        A subclass model an earlier file installed is cleared first so
        the env is the stock one. Cached per base env instance.
        """
        self._install_residual_env_cls(None)
        cache = getattr(self, "_base_physics_model_cache", None)
        if cache is None or cache[0] is not self._base_env:
            model = _OracleOptionModel(self._initial_options,
                                       self._base_env.simulate)
            model.sim_env = self._base_env
            cache = (self._base_env, model)
            setattr(self, "_base_physics_model_cache", cache)
        return cache[1]

    def _material_screen_specs(self) -> List[ParamSpec]:
        """The engine materials the model does not declare and no joint draw
        varies, each with the scene's own value and its plausible range: what
        ``belief_undeclared_material_screen`` tests.

        None here.
        """
        return []

    def _make_material_screen(
            self,
            probe_factory: Callable[[],
                                    Any]) -> Callable[[str], Optional[str]]:
        """The ``ToolContext.material_screen`` of this round under
        ``belief_undeclared_material_screen`` (see
        :mod:`predicators.agent_sdk.material_screen`).

        The runs are the harness's: they do not count in the agent's
        rollout meter. A screen that cannot run (no observation, a broken
        model, a spent budget) never blocks a request: the failure is
        logged and the screen finds nothing.
        """
        ctx = self._tool_context

        def screen(plan_text: str) -> Optional[str]:
            specs = self._material_screen_specs()
            if not specs:
                return None
            points = material_screen.screen_points(specs)
            rollouts = ctx.attempt_rollout_count
            start = time.monotonic()
            try:
                probe = probe_factory()
                probe.reset(current=True)
                runs = probe.run_points(plan_text, points)
            # pylint: disable-next=broad-except
            except (Exception, ProbeBudgetExceeded) as e:
                logging.warning(
                    "[Continual agent] material screen skipped: %s: %s",
                    type(e).__name__, e)
                return None
            finally:
                ctx.attempt_rollout_count = rollouts
            seconds = time.monotonic() - start
            note = material_screen.screen_note(specs, points, runs)
            changed = material_screen.changed_materials(specs, points, runs)
            logging.info(
                "[Continual agent] material screen: %d materials, %d of %d "
                "points run in %.0f s, outcome changes with %s", len(specs),
                len(runs), len(points), seconds,
                [spec.name for spec, _ in changed] or "none")
            material_screen.log_screen(ctx.log_dir, plan_text, points, runs,
                                       seconds, note)
            return note

        return screen

    def _append_model_journal(self, paths: Any, outcome: str) -> None:
        journal_mod.append_entry(
            self._tool_context.sandbox_dir or self._get_log_dir(),
            f"Model after round {self._rounds_played + 1}",
            outcome,
            filename=journal_mod.ATTEMPTS_FILENAME)
        del paths

    # -- The workbench's data -----------------------------------------------

    def _refresh_workbench(self) -> None:
        """Bring the workbench's lists up to the recording, in place: the
        trajectory list, the transitions with their base-sim predictions
        (computed for the new transitions only), the residual-feature hint.

        Called when a round opens and after every charged env call
        inside it, so a fit, a rollout or the agent's own code over
        ``trajectories`` sees the episode in progress. The per-episode
        cache is keyed by the episode's first state object, which the
        recording keeps; an episode that comes back as new objects (a
        level reloaded from its pickle after a resume) is predicted once
        more.
        """
        bench = self._workbench
        bench.trajectories[:] = self._get_all_trajectories()
        # The engine slices the flat triples back into per-episode
        # groups by these lengths (a latent block threads within an
        # episode, never across); the list object keeps them current.
        self._fit_trajectories = bench.trajectories
        fingerprint = tuple(len(t.actions) for t in bench.trajectories)
        if fingerprint != bench.fingerprint:
            # New data invalidates the memoized whole fits and
            # explainability verdicts (the caches key trajectories by
            # segment lengths, so a grown episode must not answer from
            # its shorter self).
            bench.fingerprint = fingerprint
            self._explainability_cache.clear()
            self._sysid_fit_cache.clear()
        seen: Set[int] = set()
        obs_all: List[_Triple] = []
        base_all: List[_Triple] = []
        for traj in bench.trajectories:
            if not traj.actions:
                continue
            first = traj.states[0]
            key = id(first)
            ep = bench.episodes.get(key)
            if ep is None or ep.first_state is not first:
                ep = _EpisodeTriples(first)
                bench.episodes[key] = ep
            seen.add(key)
            done = len(ep.obs)
            if len(traj.actions) > done:
                new_obs = [(traj.states[i], traj.actions[i],
                            traj.states[i + 1])
                           for i in range(done, len(traj.actions))]
                new_base = self._base_predictions(new_obs)
                ep.obs.extend(new_obs)
                ep.base.extend(new_base)
                count_residual_hits(new_base, ep.hits)
            obs_all.extend(ep.obs)
            base_all.extend(ep.base)
        for key in [k for k in bench.episodes if k not in seen]:
            del bench.episodes[key]
        bench.obs_triples[:] = obs_all
        bench.base_pred_triples[:] = base_all
        hits: Dict[Tuple[str, str], int] = {}
        for ep in bench.episodes.values():
            for pair, n in ep.hits.items():
                hits[pair] = hits.get(pair, 0) + n
        hint = residual_hint_from_hits(hits)
        bench.inferred_hint.clear()
        bench.inferred_hint.update(hint)

    def _base_predictions(self, obs_triples: List[_Triple]) -> List[_Triple]:
        """The base sim's one-step prediction of each transition, on the
        workbench's own env (the visible physics with no hidden mechanism),
        opened on first use."""
        if not obs_triples:
            return []
        return self._compute_base_pred_triples(obs_triples,
                                               self._workbench_env())

    def _workbench_env(self) -> Any:
        """The workbench's own base-sim world (the visible physics with no
        hidden mechanism), opened on first use and released with the round."""
        bench = self._workbench
        if bench.env is None:
            bench.env = create_new_env(CFG.env,
                                       do_cache=False,
                                       use_gui=False,
                                       skip_residual_dynamics=True)
        return bench.env

    def _release_workbench_env(self) -> None:
        bench = self._workbench
        if bench.env is not None:
            dispose_env(bench.env)
            bench.env = None

    # -- The scene package (engine, manifest, assets) -----------------------

    def _scene_manifest_env(self) -> Tuple[Any, bool]:
        # The workbench's own base-sim world, released with the round.
        return self._workbench_env(), False

    def _get_sandbox_reference_files(self) -> ReferenceFiles:
        files = super()._get_sandbox_reference_files()
        if CFG.continual_provide_scene_package:
            files.update(self._scene_package_files())
        return files

    def _base_sim_reference_paths(self) -> List[str]:
        paths = super()._base_sim_reference_paths()
        if not CFG.continual_provide_scene_package:
            return paths
        package = self._scene_package_paths()
        names = {os.path.basename(path.split(" ")[0]) for path in package}
        # The twin's own core modules first, then the package; the
        # engine wrapper is listed once.
        return [path for path in paths if os.path.basename(path) not in names
                ] + package

    def _fit_status_text(self) -> str:
        """The last fit as one line for the prompt: the point estimate per
        parameter and the posterior sample count, never the raw result (its
        Jacobian dump is noise to the agent)."""
        result = getattr(self, "_last_fit_result", None)
        # A rule model's parameters are its PARAM_SPECS; a subclass model's
        # are its AGENT_PARAM_SPECS, which become the physical specs.
        declared = (list(getattr(self, "_param_specs", [])) +
                    list(getattr(self, "_physical_param_specs", [])))
        if result is None and declared:
            return ("UNFITTED for the current simulator.py; using carried "
                    "or declared parameter values. Call sim.fit() to fit")
        if result is None and getattr(self, "_residual_env_cls", None):
            return "no learnable parameters"
        published = self._probe_fit_state()
        if published:
            return format_fit_status(published)
        if result is None:
            return "no fit result"
        try:
            estimate = dict(result.point_estimate)
            n_samples = int(result.samples.shape[0])
        except (AttributeError, TypeError, ValueError, IndexError):
            return str(result)[:300]
        params = ", ".join(f"{k}={v:.4g}" for k, v in estimate.items())
        if CFG.continual_point_values_only:
            # This arm's line gives the fitted values alone.
            return f"fitted {len(estimate)} parameter(s): {params}"[:600]
        return (f"fitted {len(estimate)} parameter(s) from {n_samples} "
                f"posterior sample(s): {params}")[:600]

    # -- Parent-specific overrides ---------------------------------------

    def _get_agent_system_prompt(self) -> str:
        return self._play_system_prompt()

    def _extra_save_state(self) -> Dict[str, Any]:
        state = super()._extra_save_state()
        state.update(self._continual_save_state())
        state["episodes_at_last_fit"] = self._episodes_at_last_fit
        return state

    def _load_extra_save_state(self, save_dict: Dict[str, Any]) -> None:
        # The loop's counters first: rehydrating the model names the
        # restored files' versions by round.
        self._load_continual_save_state(save_dict)
        super()._load_extra_save_state(save_dict)
        self._episodes_at_last_fit = int(
            save_dict.get("episodes_at_last_fit", 0))


class AgentContinualDirectApproach(ContinualPlayMixin, ScenePackageMixin,
                                   AgentBaseApproach):
    """The Direct agent of the continual protocol: the env and skill tools, the
    sandbox and the journal, and nothing else.

    No belief model, no ``sim``, no ``run_python`` and no learning
    session; the agent's own code in the sandbox reads the recorded
    data. No simulator is built at all (see
    :meth:`_create_planner_option_model`). Under
    ``continual_provide_reward_model`` it also has the
    ``evaluate_trajectory`` tool: the level's reward model on states the
    agent predicts, with no engine behind it.

    Nothing the agent reads names what the arm leaves out: its prompt,
    its tools, its queries and its sandbox ``CLAUDE.md`` describe what it
    has (``tests/approaches/test_baseline_arm_wording.py``).
    """

    _save_suffix = "AgentContinualDirect"

    @classmethod
    def get_name(cls) -> str:
        return "agent_continual_direct"

    # -- The arm's declarations -------------------------------------------

    def _continual_tool_names(self) -> List[str]:
        names = play_tool_names(CONTINUAL_TOOL_NAMES)
        # The reward model scores object features, which no agent reads
        # under continual_rgbd_observation.
        if CFG.continual_provide_reward_model and \
                not CFG.continual_rgbd_observation:
            # The level's reward model, with no engine behind it.
            names += REWARD_MODEL_TOOL_NAMES
        return names

    def _tool_advice(self) -> bool:
        return False

    def _get_all_predicates(self) -> Set[Predicate]:
        """The arm's fixed vocabulary: the env predicates the allowlist keeps,
        none by default; it invents nothing."""
        names = resolve_kept_predicate_names(NO_ENV_PREDICATES)
        if names is None:
            return set(self._initial_predicates)
        return {p for p in self._initial_predicates if p.name in names}

    def _create_planner_option_model(self) -> Optional[_OptionModelBase]:
        """No simulator, whatever ``agent_planner_use_simulator`` says: the arm
        has no ``run_python`` and must never hold a model of the env."""
        return None

    # -- The scene package ------------------------------------------------

    def _get_sandbox_reference_files(self) -> ReferenceFiles:
        files = super()._get_sandbox_reference_files()
        if CFG.continual_provide_scene_package:
            files.update(self._scene_asset_files())
        if CFG.continual_rgbd_observation:
            files["rgbd_tools.py"] = "predicators/rgbd/rgbd_tools.py"
        return files

    def _scene_manifest_legend(self, legend: Dict[str, str]) -> Dict[str, str]:
        # The arm reads the scene files and has nothing to build on.
        return files_only_legend(legend)

    def _play_system_prompt(self) -> str:
        if not CFG.continual_provide_scene_package:
            return super()._play_system_prompt()
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.play_prompts import build_play_system_prompt
        return build_play_system_prompt(
            self._continual_tool_names(),
            base_sim_refs=self._scene_asset_paths(),
            scene_package=True)

    # -- What the agent reads about its data and its sandbox ---------------

    def _model_status_heading(self) -> str:
        # The status block holds the recorded data and nothing else.
        return "Recorded data"

    def _get_sandbox_claude_md(self) -> Optional[str]:
        # The sandbox rules name the tools this session has.
        return build_claude_md(
            run_python="run_python" in self._continual_tool_names())

    # -- Parent-specific overrides ---------------------------------------

    def _get_agent_system_prompt(self) -> str:
        return self._play_system_prompt()

    def _extra_save_state(self) -> Dict[str, Any]:
        state = super()._extra_save_state()
        state.update(self._continual_save_state())
        return state

    def _load_extra_save_state(self, save_dict: Dict[str, Any]) -> None:
        super()._load_extra_save_state(save_dict)
        self._load_continual_save_state(save_dict)
