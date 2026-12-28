"""Configuration snapshot for the rollout system-identification stack.

:class:`SysIdConfig` freezes the ``code_sim_learning_*`` flags that the
sysID modules (:mod:`trajectory_prep`, :mod:`rollout_objective`,
:mod:`grid_seed`, :mod:`physical_sysid`) consume, so deep helpers take
plain values or a config object instead of reading the global ``CFG``.
Public entry points resolve ``config = config or SysIdConfig.from_cfg()``
at call time - never at import time - because tests reconfigure the
global settings via ``utils.reset_config`` between calls.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

from predicators.observation_noise import ObservationNoise
from predicators.settings import CFG, LAUNCH_CWD

# Width of the rollout objective's Gaussian likelihood on scaled
# residuals (dimensionless fractions of typical motion): the
# model-error floor, 5% of a feature's motion span.
DEFAULT_NOISE_SIGMA = 0.05


def _anchor_at_launch_cwd(path: str) -> str:
    """Resolve a relative CFG path against the process launch directory.

    Experiment yamls declare track manifests relative to the launch
    (repo) directory, but ``from_cfg`` may run inside ``run_python``'s
    exec window, whose working directory is the agent sandbox - a
    bare relative open() there misses the file and the track scorer
    silently falls back to per-step scoring. Absolute and empty paths
    pass through untouched.
    """
    if not path or os.path.isabs(path):
        return path
    return os.path.join(LAUNCH_CWD, path)


def _declared_observation_noise() -> Optional[ObservationNoise]:
    """The channel the fit may know about: enabled and declared."""
    noise = ObservationNoise.from_cfg()
    if noise.enabled and noise.declared:
        return noise
    return None


@dataclass(frozen=True)
class SysIdConfig:
    """Frozen view of the ``code_sim_learning_*`` flags used by sysID.

    Each field mirrors one CFG flag (see :meth:`from_cfg` for the
    mapping); the flags' semantics are documented in
    ``predicators/settings.py`` next to their defaults.
    """

    grid_seed_points: int
    grid_sweep_passes: int
    grid_refine_evals: int
    grid_flat_frac: float
    # The interval-first parameter belief (settings
    # code_sim_learning_interval_belief) and its flat-tolerance floor in
    # posterior sigmas (code_sim_learning_rollout_flat_sigmas).
    interval_belief: bool
    flat_sigmas: float
    min_posterior_width: float
    trim_rms_factor: float
    settle_tol: float
    settle_margin: int
    feature_scale_floor: float
    sensitivity_factor: float
    segment_min_rest_steps: int
    # The fit-side filter (settings code_sim_learning_rollout_noise_*):
    # sigma-relative windowed motion detection and denoised segment
    # starts under a declared channel.
    noise_filter: bool
    noise_window: int
    settle_sigmas: float
    huber_delta: float
    summary_weight: float
    consistency_factor: float
    # The Laplace evidence in the fit report (settings
    # code_sim_learning_fit_evidence).
    fit_evidence: bool
    score_observed_only: bool
    track_path: str
    onset_confirm_deg: float
    onset_deg: float
    onset_min_persist: int
    track_object_prefix: str
    track_fallback_fps: float
    track_wait_s: float
    track_frame_yaw: float
    track_frame_xy: Tuple[float, float]
    # The declared observation-noise channel, folded into the residual
    # scales (predicators/observation_noise.py); None when observations
    # are exact or the channel is undeclared.
    observation_noise: Optional[ObservationNoise] = None
    # The fit's starting values are the agent's guesses
    # (code_sim_learning_prior_spans_bounds), not calibrated baselines.
    anchors_are_guesses: bool = False
    # The global multi-start under guessed starting values (settings
    # code_sim_learning_rollout_global_design_points / _global_starts).
    global_design_points: int = 0
    global_starts: int = 0
    # Whether its local searches run side by side
    # (code_sim_learning_side_by_side_starts).
    side_by_side_starts: bool = False
    # Whether the local fit also starts from the values of the last
    # published fit (code_sim_learning_start_from_last_fit), and those
    # values as (name, value) pairs: per-call data, like ``deadline``, set
    # by the caller that knows the last fit.
    start_from_last_fit: bool = False
    last_fit: Tuple[Tuple[str, float], ...] = ()
    # Whether the basins of the global search are weighed per recorded
    # segment (belief_segment_temperature), as the parameter belief's lines
    # are.
    segment_temperature: bool = False
    # The time.monotonic() time by which the fit call must have returned
    # (the sim.fit tool's budget), or None for no limit. Not a flag: the
    # caller that owns the budget sets it (run_rollout_sysid).
    deadline: Optional[float] = None
    # Whether the search stops ahead of that deadline with the best point it
    # has scored (code_sim_learning_fit_best_at_limit).
    best_at_limit: bool = False

    @property
    def flat_band_frac(self) -> float:
        """The relative part of the flat band (``grid_flat_frac``), 0 when the
        anchors are guesses.

        The band lets a candidate within ``grid_flat_frac`` of the
        model-bias SSE count as data-equivalent, so the anchor-nearest
        one wins: a deference to the anchor beyond the prior, which a
        calibrated baseline earns and a guess does not. With guesses,
        data-equivalence is the likelihood floor alone
        (:func:`~predicators.code_sim_learning.grid_seed.flat_tolerance`),
        the scale the parameter belief scores with, so the fitted point
        stays inside the belief's high-density region.
        """
        return 0.0 if self.anchors_are_guesses else self.grid_flat_frac

    @classmethod
    def from_cfg(cls) -> SysIdConfig:
        """Snapshot the current global ``CFG`` flag values.

        Must be called at entry-point invocation time (never cached at
        import), so ``utils.reset_config`` in tests and experiment
        launchers takes effect.
        """
        return cls(
            grid_seed_points=CFG.code_sim_learning_rollout_grid_seed_points,
            grid_sweep_passes=(
                CFG.code_sim_learning_rollout_grid_sweep_passes),
            grid_refine_evals=(
                CFG.code_sim_learning_rollout_grid_refine_evals),
            grid_flat_frac=CFG.code_sim_learning_rollout_grid_flat_frac,
            interval_belief=CFG.code_sim_learning_interval_belief,
            flat_sigmas=CFG.code_sim_learning_rollout_flat_sigmas,
            min_posterior_width=(
                CFG.code_sim_learning_rollout_min_posterior_width),
            trim_rms_factor=CFG.code_sim_learning_rollout_trim_rms_factor,
            settle_tol=CFG.code_sim_learning_rollout_settle_tol,
            settle_margin=CFG.code_sim_learning_rollout_settle_margin,
            feature_scale_floor=(
                CFG.code_sim_learning_rollout_feature_scale_floor),
            sensitivity_factor=(
                CFG.code_sim_learning_rollout_sensitivity_factor),
            segment_min_rest_steps=(
                CFG.code_sim_learning_rollout_segment_min_rest_steps),
            noise_filter=CFG.code_sim_learning_rollout_noise_filter,
            noise_window=CFG.code_sim_learning_rollout_noise_window,
            settle_sigmas=CFG.code_sim_learning_rollout_settle_sigmas,
            huber_delta=CFG.code_sim_learning_rollout_huber_delta,
            summary_weight=CFG.code_sim_learning_rollout_summary_weight,
            consistency_factor=(
                CFG.code_sim_learning_rollout_consistency_factor),
            fit_evidence=CFG.code_sim_learning_fit_evidence,
            score_observed_only=(
                CFG.code_sim_learning_rollout_score_observed_only),
            track_path=_anchor_at_launch_cwd(
                CFG.code_sim_learning_rollout_track_path),
            onset_confirm_deg=CFG.code_sim_learning_onset_confirm_deg,
            onset_deg=CFG.code_sim_learning_onset_deg,
            onset_min_persist=CFG.code_sim_learning_onset_min_persist,
            track_object_prefix=CFG.code_sim_learning_track_object_prefix,
            track_fallback_fps=CFG.code_sim_learning_track_fallback_fps,
            track_wait_s=CFG.code_sim_learning_track_wait_s,
            track_frame_yaw=CFG.code_sim_learning_track_frame_yaw,
            track_frame_xy=tuple(CFG.code_sim_learning_track_frame_xy),
            observation_noise=_declared_observation_noise(),
            anchors_are_guesses=CFG.code_sim_learning_prior_spans_bounds,
            global_design_points=(
                CFG.code_sim_learning_rollout_global_design_points),
            global_starts=CFG.code_sim_learning_rollout_global_starts,
            side_by_side_starts=CFG.code_sim_learning_side_by_side_starts,
            start_from_last_fit=(CFG.code_sim_learning_start_from_last_fit),
            best_at_limit=CFG.code_sim_learning_fit_best_at_limit,
            segment_temperature=CFG.belief_segment_temperature,
        )
