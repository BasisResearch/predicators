"""EMPIRIC with agent-built scenes, fitting and uncertainty intact.

Only generic robot infrastructure, reconstructed geometry and assets are
supplied. The model owns scene construction, observation mappings,
mechanisms, parameters and inferred memory.
"""
from __future__ import annotations

import hashlib
import logging
import os
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from predicators.agent_sdk.sandbox_setup import ReferenceFiles
from predicators.approaches.agent_continual_approach import \
    AgentContinualApproach
from predicators.approaches.rgbd_perception_mixin import RGBDPerceptionMixin
from predicators.code_sim_learning.fit_space import ParamSpec
from predicators.code_sim_learning.orchestrator import prior_parameter_belief
from predicators.code_sim_learning.parameter_belief import BeliefConfig, \
    ParameterBelief, join_beliefs, stable_seed
from predicators.code_sim_learning.scene_base import SceneBase, \
    scene_base_class
from predicators.code_sim_learning.utils import read_residual_env
from predicators.settings import CFG
from predicators.structs import LowLevelTrajectory, State, Type


def _box(lo: Optional[float], hi: Optional[float]) -> str:
    """A declared box as ``[lo, hi]``, an open end as -inf or inf."""
    low = "-inf" if lo is None else f"{lo:.4g}"
    high = "inf" if hi is None else f"{hi:.4g}"
    return f"[{low}, {high}]"


class AgentContinualFromAssetsApproach(RGBDPerceptionMixin,
                                       AgentContinualApproach):
    """Build the scene twin from the engine, the manifest and the assets."""

    _save_suffix = "AgentContinualFromAssets"
    # The model's physics starts from the agent's guesses: the fit's prior
    # spans each declared range (code_sim_learning_prior_spans_bounds), a
    # declared material's range covers at least its plausible range, and
    # rehearsal samples the engine materials the model does not declare
    # (unless belief_keep_undeclared_materials keeps them at the scene's
    # values).
    # The arms with no harness fit turn this off: they fit nothing, sample
    # nothing and keep the declared ranges.
    _belief_over_guesses = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if self._belief_over_guesses and \
                not CFG.code_sim_learning_prior_spans_bounds:
            raise ValueError(
                "EMPIRIC from assets fits parameters that start from the "
                "agent's guesses; run it with "
                "code_sim_learning_prior_spans_bounds (as the "
                "from_assets_opus entry of scripts/configs/empiric/"
                "approaches.yaml does)")
        self._scene_base: Optional[type] = None
        super().__init__(*args, **kwargs)
        # The domain twin never renders or predicts for this arm: the
        # probe has no world until the agent's simulator loads.
        self._tool_context.env = None
        self._tool_context.undeclared_param_names_provider = \
            self._undeclared_param_names

    @classmethod
    def get_name(cls) -> str:
        return "agent_continual_from_assets"

    def _create_initial_base_env(self, types: Set[Type]) -> Any:
        """Construct only robot infrastructure, never a domain twin."""
        return scene_base_class(CFG.env,
                                types,
                                "",
                                plausible_floor=self._belief_over_guesses)(
                                    use_gui=CFG.option_model_use_gui)

    def _make_planning_base_env(self, use_gui: bool = False) -> Any:
        """Every predictive world must use the agent's scene class."""
        cls = getattr(self, "_residual_env_cls", None)
        if cls is None:
            # A disconnected model still needs a substrate for bookkeeping.
            # Probe rollouts are refused by _base_physics_probe_model.
            return self._scene_base_class()(use_gui=use_gui)
        return cls(use_gui=use_gui, skip_residual_dynamics=False)

    # -- What the agent receives -------------------------------------------

    def _scene_base_class(self) -> type:
        if self._scene_base is None:
            asset_dir = os.path.join(self._resolve_synthesis_paths().base,
                                     "reference", "assets")
            self._scene_base = scene_base_class(
                CFG.env,
                self._types,
                asset_dir,
                plausible_floor=self._belief_over_guesses)
        return self._scene_base

    def _on_tracked_types_changed(self) -> None:
        # The scene base is bound to the types of the states it restores.
        self._scene_base = None
        self._tool_context.types = self._agent_types()

    def _simulator_load_namespace(self) -> Dict[str, Any]:
        namespace = super()._simulator_load_namespace()
        del namespace["BaseSimulator"]
        namespace["SceneBase"] = self._scene_base_class()
        return namespace

    def _load_simulator_from_module_file(
        self,
        path: str,
        trajectories: Optional[List[LowLevelTrajectory]] = None,
    ) -> Any:
        """Reject artifacts that do not construct their own scene."""
        result = super()._load_simulator_from_module_file(path, trajectories)
        namespace = result[3]
        if namespace is not None:
            cls = read_residual_env(namespace)
            if cls is None or not issubclass(cls, SceneBase):
                logging.warning(
                    "Assets-only models must export RESIDUAL_ENV as a "
                    "SceneBase subclass; rule-only and domain twins "
                    "are not supported.")
                return None, None, None, None
        return result

    def _get_sandbox_reference_files(self) -> ReferenceFiles:
        # The scene package plus the scene base the simulator subclasses;
        # no domain twin, so none of the twin's core modules.
        files = self._scene_package_files()
        files["base_sim/scene_base.py"] = self._standalone_source(
            "scene_base.py")
        if CFG.continual_rgbd_observation:
            files["rgbd_tools.py"] = "predicators/rgbd/rgbd_tools.py"
        return files

    def _base_sim_reference_paths(self) -> List[str]:
        paths = self._scene_package_paths()
        paths.insert(2, "./reference/base_sim/scene_base.py")
        if CFG.continual_rgbd_observation:
            paths.append("./reference/rgbd_tools.py")
        return paths

    # -- The prompt ---------------------------------------------------------

    def _play_prompt_options(self) -> Dict[str, Any]:
        return {"scene_built": True, "fit_gate": self._belief_over_guesses}

    def _play_model_contract(self, **options: Any) -> str:
        options.setdefault("sampled_materials", self._belief_over_guesses)
        return super()._play_model_contract(scene_built=True, **options)

    def _physical_params_prompt_section(self) -> str:
        # No supplied base, no supplied parameter menu.
        return ""

    def _no_model_section(self) -> str:
        if CFG.continual_rgbd_observation:
            return "no_model_cameras"
        return ("no_model_assets_loaded"
                if CFG.scene_manifest_loader else "no_model_assets")

    def _fit_status_text(self) -> str:
        """The fit status, then every declared range the plausible floor
        widened, so the agent knows what the fit and the belief cover."""
        status = super()._fit_status_text()
        widened = self._widened_ranges()
        if not widened:
            return status
        return (f"{status}; declared ranges widened to the engine's "
                f"plausible range: {', '.join(widened)}")

    def _fit_readiness(self, head: str, digest: str) -> Optional[str]:
        """On a test level, a model with parameters acts only once its current
        file is fitted: the starting values are the agent's guesses, and the
        belief that chooses the plan should come from the recordings."""
        if not self._belief_over_guesses or \
                self._probe_fit_state().get("digest") == digest:
            return None
        return (head + "`./simulator.py` has not been fitted in its current "
                "form. Call `sim.fit()` in run_python and read its report "
                "before invoking a skill; every edit of the file needs a new "
                "fit.")

    # -- Materials the model declares ----------------------------------------

    def _widened_ranges(self) -> List[str]:
        """``name [lo, hi] -> [lo, hi]`` for each declared parameter whose box
        the plausible floor widened."""
        cls = getattr(self, "_residual_env_cls", None)
        if cls is None:
            return []
        declared = {spec.name: spec for spec in cls.AGENT_PARAM_SPECS}
        notes = []
        for spec in self._physical_param_specs:
            own = declared.get(spec.name)
            if own is None or (own.lo, own.hi) == (spec.lo, spec.hi):
                continue
            notes.append(f"{spec.name} {_box(own.lo, own.hi)} -> "
                         f"{_box(spec.lo, spec.hi)}")
        return notes

    # -- Materials the model does not declare -------------------------------

    def _sampled_material_specs(self) -> List[ParamSpec]:
        """The engine materials of the agent's scene it does not declare, as
        rehearsal samples them; none before the scene loads.

        They are the current level's: its observed objects are bound in
        the planning world first, so a world built for a new model
        version, which has set no state yet, offers the same materials
        as one a rollout has used, and the belief's draws stay fixed at
        a decision point.

        None under ``belief_keep_undeclared_materials``: every draw then
        keeps the scene's own value of each.
        """
        if not self._belief_over_guesses or \
                CFG.belief_keep_undeclared_materials or \
                getattr(self, "_residual_env_cls", None) is None:
            return []
        sampler = getattr(self._base_env, "sampled_material_specs", None)
        if not callable(sampler):
            return []
        task = self._tool_context.current_task
        return list(sampler(list(task.init) if task is not None else []))

    def belief_free_specs(self) -> List[ParamSpec]:
        """Under ``belief_material_lines``, the engine materials the model does
        not declare, each at the scene's own value: a fit's belief traces their
        lines through its MAP, so the joint draws of them follow what the
        recordings show instead of the plausible range alone.

        The current level's objects are bound first, as for
        :meth:`_sampled_material_specs`.
        """
        if not CFG.belief_material_lines or not self._belief_over_guesses or \
                CFG.belief_keep_undeclared_materials or \
                getattr(self, "_residual_env_cls", None) is None:
            return []
        own = getattr(self._base_env, "own_material_specs", None)
        if not callable(own):
            return []
        task = self._tool_context.current_task
        return list(own(list(task.init) if task is not None else []))

    def _world_param_specs(self) -> List[ParamSpec]:
        return super()._world_param_specs() + self._sampled_material_specs()

    def _material_screen_specs(self) -> List[ParamSpec]:
        """Under ``belief_keep_undeclared_materials``, the engine materials the
        model does not declare, each at the scene's own value with its
        plausible range.

        The current level's objects are bound first, as for
        :meth:`_sampled_material_specs`.
        """
        if not CFG.belief_keep_undeclared_materials or \
                not self._belief_over_guesses or \
                getattr(self, "_residual_env_cls", None) is None:
            return []
        own = getattr(self._base_env, "own_material_specs", None)
        if not callable(own):
            return []
        task = self._tool_context.current_task
        return list(own(list(task.init) if task is not None else []))

    def _physical_param_names(self) -> Set[str]:
        return super()._physical_param_names() | self._undeclared_param_names()

    def _undeclared_param_names(self) -> Set[str]:
        """The engine materials the joint draws sample because the model does
        not declare them."""
        return {spec.name for spec in self._sampled_material_specs()}

    def parameter_belief(self) -> Optional[ParameterBelief]:
        """The model's belief joined with a factor for each engine material it
        does not declare and the fit did not trace a line for: never fitted,
        its prior over a plausible range.

        A plan whose success hangs on such a material then fails on some
        joint draws, and a physics sweep tests the ends of its range.
        """
        belief = super().parameter_belief()
        if belief is None:
            return belief
        # Materials the fit traced lines for (``belief_material_lines``)
        # are in the belief already.
        sampled = [
            spec for spec in self._sampled_material_specs()
            if spec.name not in belief.names
        ]
        if not sampled:
            return belief
        ranges = tuple(
            (spec.name, spec.init_value, spec.lo, spec.hi) for spec in sampled)
        fitted = hashlib.sha256(
            repr(belief.names).encode() +
            np.ascontiguousarray(belief.draws).tobytes()).hexdigest()
        key = ("sampled materials", fitted, ranges)
        cache = self._belief_cache()
        if key not in cache:
            if len(cache) > 8:
                cache.clear()
            prior = prior_parameter_belief(sampled, {},
                                           BeliefConfig.from_cfg(),
                                           seed=stable_seed(
                                               CFG.seed, "materials", ranges))
            cache[key] = join_beliefs(belief, prior)
        return cache[key]

    # -- No domain twin behind the probe -------------------------------------

    def _base_physics_probe_model(self) -> Any:
        if CFG.continual_rgbd_observation:
            raise RuntimeError(
                "run_python probe: `sim` has no world yet. Write "
                "./simulator.py (RESIDUAL_ENV, a SceneBase subclass whose "
                "initialize_pybullet builds the bodies you see in the camera "
                "frames) first; every rollout, reset and render runs inside "
                "it.")
        if CFG.scene_manifest_loader:
            raise RuntimeError(
                "run_python probe: `sim` has no world yet. Write "
                "./simulator.py (RESIDUAL_ENV, a SceneBase subclass; the "
                "base loads the scene's bodies) first; every rollout, reset "
                "and render runs inside it.")
        raise RuntimeError(
            "run_python probe: `sim` has no world yet. Write ./simulator.py "
            "(RESIDUAL_ENV, a SceneBase subclass whose initialize_pybullet "
            "loads the scene from reference/scene/scene_manifest.json and "
            "reference/assets/) first; every rollout, reset and render runs "
            "inside it.")

    def _base_predictions(
            self, obs_triples: List[Tuple[State, Any, State]]) -> List[Any]:
        # No engine predicts the recorded transitions for this arm: the
        # workbench's baseline is the recorded state itself, so the
        # residual hint names the features that changed at all.
        return list(obs_triples)

    def _install_residual_env_cls(self,
                                  residual_env_cls: Optional[type],
                                  content_key: Optional[str] = None) -> None:
        super()._install_residual_env_cls(residual_env_cls, content_key)
        # sim.render draws in the agent's own world, never the twin.
        self._tool_context.env = (self._base_env if getattr(
            self, "_residual_env_cls", None) is not None else None)

    def _sync_tool_context(self) -> None:
        super()._sync_tool_context()
        self._tool_context.env = (self._base_env if getattr(
            self, "_residual_env_cls", None) is not None else None)
