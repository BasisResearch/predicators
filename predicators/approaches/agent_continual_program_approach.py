"""Standalone program dynamics inside the shared continual conversation."""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Callable, Dict, FrozenSet, List, \
    Optional

import numpy as np

from predicators.agent_sdk.belief_probe import _ProbeCore
from predicators.agent_sdk.play_prompts import render_grammar, \
    render_protocol, render_tool_list
from predicators.agent_sdk.prompt_templates import render
from predicators.agent_sdk.sandbox_setup import ReferenceFiles
from predicators.agent_sdk.tools import _SnapshotTarget
from predicators.agent_sdk.tools.continual_tools import CONTINUAL_TOOL_NAMES, \
    play_tool_names
from predicators.agent_sdk.tools.program_synthesis import \
    STANDALONE_NO_RECORDINGS_HINT, STANDALONE_PROBE_ABSENT, \
    STANDALONE_PROBE_DISABLED, STANDALONE_REWARD_MODEL_DESCRIPTION, \
    STANDALONE_RUN_PYTHON_BLURB, STANDALONE_RUN_PYTHON_DESCRIPTION, \
    CandidateLoader
from predicators.agent_sdk.tools.reward_model import \
    make_engine_free_evaluate_trajectory_fn, with_features
from predicators.agent_sdk.world_model_probe import WorldModelProbe
from predicators.approaches.agent_program_world_model_approach import \
    AgentProgramWorldModelApproach
from predicators.approaches.agent_sim_learning_approach import \
    resolve_kept_predicate_names
from predicators.approaches.continual_play_mixin import ContinualPlayMixin
from predicators.approaches.scene_package_mixin import ScenePackageMixin
from predicators.code_sim_learning.program_world_model import \
    ProgramOptionModel
from predicators.code_sim_learning.scene_manifest import files_only_legend
from predicators.observation_noise import ObservationNoise
from predicators.settings import CFG
from predicators.structs import LowLevelTrajectory, State

if TYPE_CHECKING:
    from predicators.run.continual import ProtocolSession


class AgentContinualProgramWorldModelApproach(ContinualPlayMixin,
                                              ScenePackageMixin,
                                              AgentProgramWorldModelApproach):
    """Learn skill transitions without a supplied physics simulator."""

    _save_suffix = "AgentContinualProgramWM"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._program_trajectories: List[LowLevelTrajectory] = []
        self._program_round: Optional[Any] = None
        # A program must be written before any simulated prediction.
        self._option_model = None
        self._tool_context.probe_engine_available = False
        self._tool_context.probe_absent = STANDALONE_PROBE_ABSENT

    @classmethod
    def get_name(cls) -> str:
        return "agent_continual_program_world_model"

    def _resolve_kept_names(self) -> Optional[FrozenSet[str]]:
        return resolve_kept_predicate_names(frozenset())

    def _continual_tool_names(self) -> List[str]:
        return ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)

    def _learning_cycle_index(self) -> int:
        return self._rounds_played

    def _program_tool_overrides(self) -> Dict[str, Any]:
        description = STANDALONE_RUN_PYTHON_DESCRIPTION
        if CFG.continual_provide_reward_model:
            description += STANDALONE_REWARD_MODEL_DESCRIPTION
        return {
            "run_python_description": description,
            "no_recordings_hint": STANDALONE_NO_RECORDINGS_HINT,
            # A traceback names the harness's files, functions and source
            # lines, and with them calls the arm does not have.
            "hide_harness_frames": True,
        }

    def _program_probe_disabled(self) -> FrozenSet[str]:
        # Close to WorldCoder: score the program on the data and roll a
        # plan through it once; plan search, repeated trials, predicate
        # scoring and engine renders of predicted states are withheld.
        # The agent's ``sim`` defines the arm's calls alone
        # (_program_probe_names), so it meets no refusal that names a
        # withheld one; this set and STANDALONE_PROBE_ABSENT keep the
        # probe core behind ``sim`` as narrow.
        return STANDALONE_PROBE_DISABLED

    def _program_probe_names(self) -> Dict[str, Any]:
        # The agent holds a probe with this arm's calls alone, whose
        # documentation, class name and module name say nothing else, and
        # no name for a probe class.
        return {"sim": WorldModelProbe(_ProbeCore(self._tool_context))}

    # -- Invented predicates (program_world_model_invent_predicates) -------
    # Off, the arm invents no predicate: the agent's predicates.py is
    # never loaded, scored or snapshotted, and nothing the agent reads
    # names it.

    def _install_extra_synthesis_surfaces(self, exec_ns: Dict[str, Any],
                                          base_pred_triples: List[Any],
                                          inferred_hint: Dict[str, List[str]],
                                          extra_paths: Dict[str, str]) -> None:
        if CFG.program_world_model_invent_predicates:
            super()._install_extra_synthesis_surfaces(exec_ns,
                                                      base_pred_triples,
                                                      inferred_hint,
                                                      extra_paths)

    def _build_write_snapshot_targets(
            self, simulator_file: str, versions_dir: str,
            extra_paths: Dict[str, str]) -> List[_SnapshotTarget]:
        targets = super()._build_write_snapshot_targets(
            simulator_file, versions_dir, extra_paths)
        if CFG.program_world_model_invent_predicates:
            return targets
        return [t for t in targets if t.artifact_name != "predicates"]

    def _post_synthesis_loading(self, extra_paths: Dict[str, str],
                                specs: List[Any]) -> None:
        if CFG.program_world_model_invent_predicates:
            super()._post_synthesis_loading(extra_paths, specs)

    def _rehydrate_extra_artifacts(self, base: str) -> None:
        if CFG.program_world_model_invent_predicates:
            super()._rehydrate_extra_artifacts(base)

    def _get_sandbox_reference_files(self) -> ReferenceFiles:
        files = {
            key: value
            for key, value in super()._get_sandbox_reference_files().items()
            if not key.startswith("base_sim/")
        }
        if CFG.continual_provide_scene_package:
            files.update(self._scene_asset_files())
        return files

    def _scene_manifest_legend(self, legend: Dict[str, str]) -> Dict[str, str]:
        # The arm reads the scene files and writes its whole model.
        return files_only_legend(legend)

    def _play_system_prompt(self) -> str:
        invent = CFG.program_world_model_invent_predicates
        sections = [
            render("play_system", "identity_model_free"),
            # The world model this arm writes is its own code, not the engine.
            render_protocol(simulator=False),
            # With no invented predicate, the reading of the atoms the
            # direct arms have.
            render("play_system",
                   "observations" if invent else "observations_model_free")
        ]
        noise = ObservationNoise.from_cfg()
        if noise.enabled and noise.declared:
            # With no belief shown, the noise text the direct arms have,
            # which names no belief estimate.
            sections.append(
                render(
                    "play_system",
                    "observation_noise" if CFG.continual_uncertainty_decisions
                    else "observation_noise_model_free",
                    noise_line=noise.describe() + "."))
        scene = CFG.continual_provide_scene_package
        kept_files = ("Keep world_model.py, predicates.py, and journal.md."
                      if invent else "Keep world_model.py and journal.md.")
        tool_names = play_tool_names(CONTINUAL_TOOL_NAMES)
        raw_control = ("\n" + render("play_program", "raw_control").strip()
                       if "env_step" in tool_names else "")
        sections += [
            render(
                "play_program",
                "workflow",
                raw_control=raw_control,
                supplied_line=render(
                    "play_program",
                    "supplied_scene_assets" if scene else "supplied_nothing")),
            render(
                "play_system",
                "tools",
                tool_list=f"- `run_python`: {STANDALONE_RUN_PYTHON_BLURB}\n" +
                render_tool_list(tool_names)),
            render_grammar(tool_names),
            render("play_system", "sandbox", model_files=kept_files),
            render("play_system", "journal_model_free"),
            render("play_system", "context"),
            # The contract's last paragraph ends with predicates.py's.
            render("play_program", "contract") +
            (" " +
             render("play_program", "contract_predicates") if invent else ""),
        ]
        if CFG.continual_provide_reward_model:
            sections.append(render("play_program", "reward_model"))
        if scene:
            sections.append(
                render("play_system",
                       "scene_refs_model_free",
                       ref_listing="\n".join(
                           f"- `{r}`"
                           for r in self._scene_asset_paths())).strip())
        return "\n\n".join(sections)

    def _get_agent_system_prompt(self) -> str:
        return self._play_system_prompt()

    def _model_status(self, session: ProtocolSession) -> str:
        n_eps, n_steps = self._episode_counts(session)
        if self._program is None:
            return render("play_query",
                          "no_world_model",
                          n_episodes=str(n_eps),
                          n_steps=str(n_steps))
        return render("play_query",
                      "world_model_status",
                      world_model_version=self._current_simulator_version
                      or "unversioned",
                      n_episodes=str(n_eps),
                      n_steps=str(n_steps))

    def _round_extra_tools(self, session: ProtocolSession) -> List[Any]:
        self._refresh_arm_data(session)
        paths = self._resolve_synthesis_paths()
        wm_paths = self._world_model_paths(paths)
        extra_paths = self._compute_extra_synthesis_paths(paths.base)
        self._program_round = (wm_paths, extra_paths)
        namespace = self._build_synthesis_exec_ns(self._program_trajectories)
        # The inherited evaluator can replay engine dynamics. Do not offer
        # that side channel in the standalone-model comparison.
        namespace.pop("evaluate_trajectory", None)
        # The declaration of a parameter for a harness fit: this arm's
        # model has none, and the class documents the fit.
        namespace.pop("ParamSpec", None)
        if CFG.continual_provide_reward_model:
            # The same public helper with no engine behind it: a rule that
            # replays physics is not checked, and the note says so.
            evaluate = make_engine_free_evaluate_trajectory_fn(
                self._level_task)
            # The agent can print the helper: its name alone, not the
            # name of the function that built it.
            evaluate.__qualname__ = evaluate.__name__
            namespace["evaluate_trajectory"] = evaluate
            namespace["with_features"] = with_features
        self._attach_program_session_state(namespace,
                                           self._program_trajectories, paths,
                                           wm_paths, extra_paths)
        self._tool_context.current_observation_provider = \
            lambda: self._current_program_observation(session)
        return list(self._tool_context.extra_mcp_tools)

    def _make_candidate_program_provider(
            self, load_candidate: CandidateLoader
    ) -> Callable[[], ProgramOptionModel]:
        provider = super()._make_candidate_program_provider(load_candidate)

        def current_model() -> ProgramOptionModel:
            model = provider()
            # Predicate materialization and particle draws must follow the
            # same candidate as planning, including edits within a round.
            self._program = model.program
            self._program_model = model
            self._option_model = model
            self._tool_context.option_model = model
            return model

        return current_model

    def _current_program_observation(self, session: ProtocolSession) -> State:
        """Replay this episode's observed skill prefix under the candidate.

        Recompute from the initial observation so model edits and
        checkpoint restoration cannot retain memory inferred under a
        different model. Recorded frames remain untouched and each
        transition starts from its actual noisy pre-observation, not a
        model-predicted trajectory.
        """
        provider = self._tool_context.probe_option_model_provider
        assert provider is not None
        candidate = provider()
        assert isinstance(candidate, ProgramOptionModel)
        obs = session.observe()
        self._tool_context.current_belief = obs.belief
        episode = session.level_episodes()[-1]
        states, actions = episode["states"], episode["actions"]
        if any(not action.has_option() for action in actions):
            raise ValueError(
                "The skill-level program cannot reconstruct memory after "
                "primitive actions. Use an explicit observed start with "
                "your inferred latent, or rehearse from the level start.")
        # Use a private RNG/model: asking for the same current frame twice
        # must not consume the planning model's stochastic rollout stream.
        replay = ProgramOptionModel(candidate.program, seed=CFG.seed)
        latent = replay.initial_latent(states[0],
                                       rng=np.random.default_rng(CFG.seed))
        index = 0
        while index < len(actions):
            option = actions[index].get_option()
            start = states[index].copy()
            start.latent = latent
            predicted, _ = replay.get_next_state_and_num_actions(
                start, copy.deepcopy(option))
            assert predicted.latent is not None
            latent = predicted.latent
            index += 1
            while (index < len(actions)
                   and actions[index].get_option() is option):
                index += 1
        current = obs.frame.copy()
        current.latent = latent
        return current

    def _round_hooks(self, session: ProtocolSession) -> Dict[str, list]:
        del session
        return self._tool_context.extra_session_hooks

    def _refresh_arm_data(self, session: ProtocolSession) -> None:
        del session
        self._program_trajectories[:] = self._get_all_trajectories()
        self._fit_trajectories = self._program_trajectories

    def _after_round(self, session: ProtocolSession, state: Any) -> None:
        del state
        try:
            if self._program_round is not None:
                program = self._load_program_artifacts(*self._program_round)
                if program is not None:
                    self._install_program(program)
                    self._sync_tool_context()
                    session.abstract_predicates = set(
                        self._get_all_predicates())
        finally:
            ctx = self._tool_context
            ctx.probe_option_model_provider = None
            ctx.probe_score_provider = None
            ctx.probe_fit_provider = None
            ctx.probe_validation_provider = None
            ctx.probe_residuals_provider = None
            ctx.probe_param_status = None
            ctx.current_observation_provider = None
            ctx.learn_cycle_index = None
            ctx.extra_session_hooks = {}
            self._program_round = None
            self._learning_mode = False

    def _extra_save_state(self) -> Dict[str, Any]:
        state = super()._extra_save_state()
        state.update(self._continual_save_state())
        return state

    def _load_extra_save_state(self, save_dict: Dict[str, Any]) -> None:
        # The loop's counters first: rehydrating the model names the
        # restored files' versions by round.
        self._load_continual_save_state(save_dict)
        super()._load_extra_save_state(save_dict)
