"""System identification of PyBullet physical parameters by rollout matching.

The residual-rule fitting in :mod:`predicators.code_sim_learning.fitting` is
*teacher-forced and single-step*: it resets the base sim to each observed
``s_t`` and predicts one step. That is correct for slow residual features
(heating, filling) but wrong for **momentum-driven** dynamics such as a domino
cascade: the :class:`~predicators.structs.State` carries pose but no velocity,
so resetting to a mid-cascade state discards the angular momentum that produced
the next step, and the one-step prediction systematically under-rotates. No
friction/restitution value can repair that mismatch — physical parameters are
*invisible* to the teacher-forced objective.

This stack fits such parameters by matching a **free-running rollout**
instead: reset *once* to a trajectory's at-rest initial state, roll the base
sim forward under the recorded action sequence (so momentum accrues in-sim),
and compare the full per-step pose trajectory. Because the base sim and the
real environment are the same engine differing only in the fitted scalars, the
sum-of-squared-errors is ~0 at the true parameters, giving a well-specified
identification problem.

Design notes (mirroring MuJoCo's official ``mujoco.sysid`` toolbox):

* The agent declares a **sparse subset** of the parameters the env reveals
  (``env.get_physical_param_info()``) as ``PHYSICAL_PARAM_SPECS`` — never "all
  params by default". Undeclared parameters keep the env's built-in values.
* Physical parameters and learned-rule parameters are fit **jointly** in one
  posterior (one theta vector, one fit) so rules cannot silently absorb
  physics error and vice versa. With no rules the fit degenerates to pure
  physical identification; rule-only artifacts keep using the (cheaper)
  teacher-forced / recurrent objectives in ``fitting.py``.
* Non-identifiability is *reported*, not regularized away: the posterior
  contraction per parameter (:func:`identifiability_report`) is surfaced to
  the agent so it can drop null parameters from its declaration.

The interface deliberately mirrors :func:`training.fit_params` (declare an
initialization via :class:`ParamSpec`, a Gaussian prior around it, a Gaussian
likelihood) so the agent-facing flow is unchanged: pick an init, let the
solver refine it.

The stack is split across subsystem modules; this module keeps the fit
orchestrators and re-exports the public API so existing importers keep
working:

* :mod:`.config` - :class:`SysIdConfig`, the frozen snapshot of the
  ``code_sim_learning_*`` flags (resolved from ``CFG`` at entry time).
* :mod:`.rollout_env` - env-facing rollout plumbing:
  ``RolloutTrajectory``, :func:`rollout_states`, :func:`dispose_env`,
  :func:`physical_param_anchors`.
* :mod:`.trajectory_prep` - :func:`truncate_settled_tail`,
  :func:`split_at_rest_points`, :class:`ResidualScaling`,
  :func:`compute_residual_scaling`.
* :mod:`.rollout_objective` - :func:`compute_rollout_sse`,
  :func:`compute_rollout_residuals`, :func:`per_trajectory_rms`,
  :func:`fit_map_lm_rollout`.
* :mod:`.grid_seed` - the coordinate grid sweeps (LM-seed relocation and
  the :func:`min_explainable_rms` explainability sweep).
* :mod:`.identifiability` - :func:`identifiability_report`,
  :func:`select_trustworthy_params`, :func:`format_identifiability`.
* This module - :func:`fit_params_rollout` (grid seed + LM MAP + anchor
  ablation) and :func:`fit_params_rollout_trimmed` (explainability
  trimming + consistency loop).
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import qmc

from predicators.code_sim_learning.config import DEFAULT_NOISE_SIGMA, \
    SysIdConfig
from predicators.code_sim_learning.departures import segment_departures
from predicators.code_sim_learning.fit_space import FitResult, ParamSpec, \
    fit_space_bounds, from_fit_space, prior_widths, to_fit_space
from predicators.code_sim_learning.fit_time import SEARCH_SHARE, SWEEP_SHARE, \
    FitTimeUp, watch_search
from predicators.code_sim_learning.grid_seed import SweepScores, \
    _grid_seed_physical_specs, flat_tolerance, min_explainable_fits, \
    min_explainable_rms
from predicators.code_sim_learning.identifiability import NOISE_FLOOR_EVALS, \
    format_identifiability, identifiability_report, \
    select_trustworthy_params
from predicators.code_sim_learning.parameter_belief import \
    segment_temperatures, stable_seed
from predicators.code_sim_learning.rollout_env import RolloutTrajectory, \
    dispose_env, num_rollouts_run, physical_param_anchors, rollout_states
from predicators.code_sim_learning.rollout_objective import \
    compute_rollout_residuals, compute_rollout_sse, fit_map_lm_rollout, \
    per_trajectory_rms, rollout_sse_by_point, searches_side_by_side, \
    trajectory_terms_by_point
from predicators.code_sim_learning.trajectory_prep import ResidualScaling, \
    compute_residual_scaling, expected_noise_sse, split_at_rest_points, \
    truncate_settled_tail

logger = logging.getLogger(__name__)

# Re-exported public API of the split modules (see the module map in the
# docstring), so existing importers of this module keep working.
__all__ = [
    "RolloutTrajectory",
    "ResidualScaling",
    "SysIdConfig",
    "compute_residual_scaling",
    "compute_rollout_residuals",
    "compute_rollout_sse",
    "dispose_env",
    "fit_map_lm_rollout",
    "fit_params_rollout",
    "fit_params_rollout_trimmed",
    "format_identifiability",
    "identifiability_report",
    "min_explainable_fits",
    "min_explainable_rms",
    "per_trajectory_rms",
    "physical_param_anchors",
    "rollout_states",
    "select_trustworthy_params",
    "split_at_rest_points",
    "truncate_settled_tail",
]

# The fit's assumed measurement noise on dimensionless scaled residuals
# is ``DEFAULT_NOISE_SIGMA`` (imported from ``config``, re-exported here):
# the signature defaults below, the residual scaling and the sim.fit
# report's trimming-threshold math (agent_sdk/tools/synthesis.py) share
# that one constant so the reported cutoff can never drift from the one
# the trimmer applied.
# Prior width as a fraction of each param's box; shared by the rollout
# fit default and the pinned-at-init fallback result so the two cannot
# silently diverge.
_ROLLOUT_PRIOR_SIGMA_SCALE = 0.75

# Absolute RMS slack in the trim-consistency test, so exact ties and
# floating-point jitter never count as violations.
_CONSISTENCY_RMS_EPS = 1e-3


def _prior_center_and_widths(
        all_specs: Sequence[ParamSpec], anchors: Dict[str, float],
        prior_sigma_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """The fit-space prior centre (each parameter's anchor, else its declared
    init) and the prior widths, taken at the centre values."""
    center_values = np.array(
        [anchors.get(s.name, s.init_value) for s in all_specs], dtype=float)
    # Prior widths are computed at the CENTER values (the anchor spec),
    # so a linear param's width scales with its anchor, not with
    # whatever init the agent declared this call.
    center_specs = [
        dataclasses.replace(s, init_value=float(c))
        for s, c in zip(all_specs, center_values)
    ]
    return (to_fit_space(list(all_specs), center_values),
            prior_widths(center_specs, prior_sigma_scale))


def _search_box(all_specs: Sequence[ParamSpec], center_int: np.ndarray,
                prior_sigma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Every parameter's box in fit space; an unbounded side reaches two prior
    widths past the anchor."""
    lo, hi = fit_space_bounds(list(all_specs))
    lo = np.where(np.isfinite(lo), lo, center_int - 2.0 * prior_sigma)
    hi = np.where(np.isfinite(hi), hi, center_int + 2.0 * prior_sigma)
    return lo, hi


def _whole_box_design(
        all_specs: Sequence[ParamSpec], center_int: np.ndarray,
        prior_sigma: np.ndarray, num_points: int,
        trajectories: List[RolloutTrajectory]) -> List[Dict[str, float]]:
    """A scrambled Sobol design of ``num_points`` over every parameter's box in
    fit space, an unbounded side reaching two prior widths past the anchor;
    seeded by the parameter names and the recordings' lengths."""
    names = [s.name for s in all_specs]
    lo, hi = _search_box(all_specs, center_int, prior_sigma)
    seed = stable_seed("global design", names,
                       [len(actions) for _states, actions in trajectories])
    unit = qmc.Sobol(d=len(names), scramble=True,
                     seed=seed % (2**32)).random(num_points)
    return [
        dict(
            zip(names, (float(v)
                        for v in from_fit_space(list(all_specs), lo + row *
                                                (hi - lo))))) for row in unit
    ]


def _map_cost_fn(
        base_env: Any, trajectories: List[RolloutTrajectory],
        all_specs: Sequence[ParamSpec], physical_names: List[str],
        residual_features: Dict[str, List[str]], rules: Sequence[Any],
        latent_init: Any, scaling: Optional[ResidualScaling],
        noise_sigma: float, center_int: np.ndarray,
        prior_sigma: np.ndarray) -> Callable[[List[np.ndarray]], List[float]]:
    """The fit's MAP cost of parameter vectors: the replay SSE over ``2
    noise_sigma^2`` plus the prior term, the cost the LM minimizes."""
    names = [s.name for s in all_specs]

    def costs(thetas: List[np.ndarray]) -> List[float]:
        sses = rollout_sse_by_point(
            base_env, trajectories,
            [dict(zip(names, (float(v) for v in t))) for t in thetas],
            residual_features, physical_names, rules, latent_init, scaling)
        return [
            sse / (2.0 * noise_sigma**2) + 0.5 * float(
                np.sum(((to_fit_space(list(all_specs), t) - center_int) /
                        prior_sigma)**2)) for sse, t in zip(sses, thetas)
        ]

    return costs


def _snap_discrete(
        theta: np.ndarray, all_specs: Sequence[ParamSpec],
        cost_of: Callable[[List[np.ndarray]], List[float]]) -> np.ndarray:
    """``theta`` with each discrete parameter at a whole value.

    A discrete parameter is an index or a count the simulator rounds, so
    the LM can stop between two of its values (a binary switch at 0.5).
    Each one moves to the neighbouring whole value inside its box with
    the lower ``cost_of`` (the fit's own MAP cost), the others held.
    """
    theta = np.asarray(theta, dtype=float).copy()
    for i, spec in enumerate(all_specs):
        if not spec.discrete or float(theta[i]).is_integer():
            continue
        options = []
        for value in sorted({np.floor(theta[i]), np.ceil(theta[i])}):
            if ((spec.lo is None or value >= spec.lo)
                    and (spec.hi is None or value <= spec.hi)):
                option = theta.copy()
                option[i] = value
                options.append(option)
        if options:
            theta = options[int(np.argmin(cost_of(options)))]
    return theta


def _last_fit_start(
    config: SysIdConfig,
    physical_specs: Sequence[ParamSpec],
    rule_specs: Sequence[ParamSpec],
    declared: Optional[Dict[str, float]] = None
) -> Optional[Tuple[List[ParamSpec], List[ParamSpec]]]:
    """The specs with the last published fit's values as their start values
    (``config.last_fit``, under ``config.start_from_last_fit``); None when that
    gives no other start than the specs' own.

    Values carry over by parameter name. A value outside the range now
    declared moves to its nearest end, and a parameter that is gone is
    ignored. A parameter the last fit did not have takes its declared
    start value (``declared``, by name), not the value the grid sweep
    seeded in the specs: the sweep moved it with the other parameters at
    their declared values, and a version that adds a parameter whose
    declared value leaves the model as it was then starts at the last
    fit's error. A discrete parameter keeps its own start value: its
    choice is made by :func:`_snap_discrete`, not by the local fit.
    """
    if not config.start_from_last_fit or not config.last_fit:
        return None
    last = dict(config.last_fit)
    moved = False

    def started(specs: Sequence[ParamSpec]) -> List[ParamSpec]:
        nonlocal moved
        out = []
        for spec in specs:
            value = last.get(spec.name)
            if spec.discrete:
                out.append(spec)
                continue
            if value is None or not np.isfinite(value):
                own = (declared or {}).get(spec.name, spec.init_value)
                out.append(dataclasses.replace(spec, init_value=float(own)))
                continue
            value = float(
                np.clip(value, -np.inf if spec.lo is None else spec.lo,
                        np.inf if spec.hi is None else spec.hi))
            if value != float(spec.init_value):
                moved = True
            out.append(dataclasses.replace(spec, init_value=value))
        return out

    physical, rule = started(physical_specs), started(rule_specs)
    return (physical, rule) if moved else None


def fit_params_rollout(
    base_env: Any,
    trajectories: List[RolloutTrajectory],
    physical_specs: Sequence[ParamSpec],
    residual_features: Dict[str, List[str]],
    rules: Sequence[Any] = (),
    rule_specs: Sequence[ParamSpec] = (),
    latent_init: Any = None,
    noise_sigma: float = DEFAULT_NOISE_SIGMA,
    prior_sigma_scale: float = _ROLLOUT_PRIOR_SIGMA_SCALE,
    scaling: Optional[ResidualScaling] = None,
    anchors: Optional[Dict[str, float]] = None,
    config: Optional[SysIdConfig] = None,
) -> FitResult:
    """Jointly identify physical + rule params against rollout SSE.

    The fit is a grid-seeded, prior-folded Levenberg-Marquardt MAP
    point fit - always. (A rollout emcee branch existed historically
    behind ``code_sim_learning_rollout_num_mcmc_steps`` but was never
    enabled by any experiment; it was removed 2026-07 rather than
    carried as dead scaffolding. The identifiability verdicts come from
    the grid landscape and the curvature probe, and the info-seeking
    explorer's calibrated ensemble comes from the Laplace bundle at the
    LM MAP.) The forward model is a base-sim rollout
    (:func:`compute_rollout_sse`) rather than the per-step process
    rules, and theta concatenates ``physical_specs`` with
    ``rule_specs``.

    The Gaussian prior is centered on each param's ``anchors`` entry
    (the env-registry baseline, see :func:`physical_param_anchors`)
    when given, else on the declared init, and - unlike the historical
    likelihood-only LM - is folded into the LM objective itself
    (:func:`fit_map_lm_rollout`), so data-flat directions stay at their
    anchors instead of drifting on rollout noise.

    When the grid sweep ran, each physical param's sweep diagnostics
    (SSE span, same-theta noise floor from 3 repeated evaluations at
    the anchor point, and the data-equivalent ``flat_interval``) are
    attached as ``FitResult.sensitivity``. With
    ``code_sim_learning_rollout_sensitivity_factor`` > 0 they also
    drive the pre-fit sensitivity screen: a param whose span does not
    clear the noise floor is "insensitive" and its fitted value is
    withheld by :func:`select_trustworthy_params`.

    Serial only: a shared ``base_env`` instance is mutated per
    evaluation (and a factory-built fresh env lives inside one
    :func:`rollout_states` call), so no multiprocessing pool may be
    used.
    """
    config = config or SysIdConfig.from_cfg()
    all_specs = list(physical_specs) + list(rule_specs)
    assert all_specs, "fit_params_rollout needs at least one ParamSpec."
    physical_names = [s.name for s in physical_specs]
    names = [s.name for s in all_specs]
    scales = [getattr(s, "scale", "linear") for s in all_specs]
    anchors = anchors or {}
    center_int, prior_sigma = _prior_center_and_widths(all_specs, anchors,
                                                       prior_sigma_scale)

    fit_t0 = time.monotonic()
    n_start = num_rollouts_run()

    # The interval belief's flat-tolerance terms (grid_seed.flat_tolerance):
    # the declared channel's expected noise SSE, subtracted before the
    # relative tolerance is taken, and the likelihood-ratio floor. Both
    # 0 outside the interval belief, which keeps the legacy tolerance.
    noise_sse = 0.0
    sigma_tol = 0.0
    if config.interval_belief:
        noise_sse = expected_noise_sse(trajectories, residual_features,
                                       scaling, config)
        sigma_tol = (config.flat_sigmas * noise_sigma)**2
        logger.info(
            "Rollout sysID interval belief: flat tolerance measured above "
            "the expected noise SSE %.4g with a likelihood floor of %.4g "
            "(%.3g posterior sigma).", noise_sse, sigma_tol,
            config.flat_sigmas)

    # Coarse grid sweep to place the LM start in the right basin (see
    # _grid_seed_physical_specs for why LM alone can stall). Also
    # yields the per-param SSE spans and data-equivalent flat intervals
    # the sensitivity screen and the identifiability report consume.
    lm_physical_specs = list(physical_specs)
    sensitivity: Optional[Dict[str, Dict[str, Any]]] = None
    noise_floor: Optional[float] = None
    if (config.grid_seed_points > 0 and trajectories):
        # Same-theta noise floor at the anchor point (3 repeated evals).
        # Fresh-env rollouts are deterministic so this is normally 0.0;
        # it bounds the sweep's flat tolerance and the sensitivity
        # screen from below if nondeterminism ever returns.
        anchor_point = {
            s.name: anchors.get(s.name, s.init_value)
            for s in all_specs
        }
        floor_evals = [
            compute_rollout_sse(base_env, trajectories, anchor_point,
                                residual_features, physical_names, rules,
                                latent_init, scaling)
            for _ in range(NOISE_FLOOR_EVALS)
        ]
        noise_floor = float(np.max(floor_evals) - np.min(floor_evals))
        lm_physical_specs, sweep_info = _grid_seed_physical_specs(
            base_env,
            trajectories,
            physical_specs,
            residual_features,
            rules,
            rule_specs,
            latent_init,
            scaling=scaling,
            anchors=anchors,
            noise_floor=noise_floor,
            config=config,
            noise_sse=noise_sse,
            sigma_tol=sigma_tol)
        sens_factor = config.sensitivity_factor
        sensitivity = {}
        for name, info in sweep_info.items():
            entry: Dict[str, Any] = {
                "sse_span": info["span"],
                "noise_floor": noise_floor,
                "flat_interval": info["flat_interval"],
                "resolved_interval": info["resolved_interval"],
            }
            if sens_factor > 0:
                entry["sensitive"] = (info["span"] >
                                      sens_factor * max(noise_floor, 1e-12))
            sensitivity[name] = entry
        insensitive = sorted(n for n, d in sensitivity.items()
                             if not d.get("sensitive", True))
        if insensitive:
            logger.info(
                "Rollout sysID sensitivity screen: rollouts do not "
                "respond to %s anywhere in their boxes on this data "
                "(SSE span vs %.1f x noise floor %.4g); their fitted "
                "values will not be applied.", insensitive, sens_factor,
                noise_floor)

    n_grid = num_rollouts_run() - n_start

    # The grid-seeded, prior-folded LM MAP IS the fit. The Jacobian at
    # the MAP is kept on the result as the Laplace bundle for the
    # info-seeking explorer's calibrated ensemble.
    lm_notes: List[str] = []
    lm_flat: List[str] = []

    def lm_from(
        start_physical: Sequence[ParamSpec], start_rules: Sequence[ParamSpec]
    ) -> Tuple[np.ndarray, Optional[np.ndarray], List[str], List[str], float]:
        """The LM from these specs' ``init_value``s: its result, Jacobian,
        notes, box-flat parameters and seconds."""
        notes: List[str] = []
        flat: List[str] = []
        t0 = time.monotonic()
        theta, jac = fit_map_lm_rollout(base_env,
                                        trajectories,
                                        start_physical,
                                        residual_features,
                                        rules,
                                        start_rules,
                                        latent_init,
                                        scaling=scaling,
                                        prior_centers=center_int,
                                        prior_sigmas=prior_sigma,
                                        noise_sigma=noise_sigma,
                                        notes_out=notes,
                                        flat_params_out=flat)
        return theta, jac, notes, flat, time.monotonic() - t0

    # The starts of the local fit: the guesses (grid-seeded), and under
    # start_from_last_fit the values the last published fit ended at.
    starts: List[Tuple[str, List[ParamSpec],
                       List[ParamSpec]]] = [("the declared start values",
                                             list(lm_physical_specs),
                                             list(rule_specs))]
    last_start = _last_fit_start(
        config, lm_physical_specs, rule_specs, {
            s.name: float(s.init_value)
            for s in list(physical_specs) + list(rule_specs)
        })
    cost_fn = None
    if last_start is not None and trajectories:
        cost_fn = _map_cost_fn(base_env, trajectories, all_specs,
                               physical_names, residual_features, rules,
                               latent_init, scaling, noise_sigma, center_int,
                               prior_sigma)
        starts.append(("the last fit's values", ) + last_start)
        start_costs = cost_fn([
            np.array([s.init_value for s in physical + rule], dtype=float)
            for _, physical, rule in starts
        ])
        # The start that fits better goes first: when the time allows only
        # one local fit, it is the one that runs.
        if start_costs[1] < start_costs[0]:
            starts.reverse()
    lm_theta, lm_jac, first_notes, first_flat, lm_seconds = lm_from(
        starts[0][1], starts[0][2])
    lm_notes.extend(first_notes)
    lm_flat.extend(first_flat)
    start_note = ""
    if len(starts) > 1:
        assert cost_fn is not None
        clock = _SearchClock(config.deadline, fit_t0, n_start, lm_seconds)
        if not clock.allows(lm_seconds):
            start_note = (
                f"The fit started from {starts[0][0]}, which fit the "
                f"recordings better than {starts[1][0]} did; the time left "
                "allowed no second local fit from the other start.")
        else:
            theta2, jac2, notes2, flat2, seconds2 = lm_from(
                starts[1][1], starts[1][2])
            cost1, cost2 = cost_fn([
                np.asarray(lm_theta, dtype=float),
                np.asarray(theta2, dtype=float)
            ])
            winner = 0
            if cost2 < cost1:
                winner = 1
                lm_theta, lm_jac = theta2, jac2
                lm_notes[:] = notes2
                lm_flat[:] = flat2
            lm_seconds = max(lm_seconds, seconds2)
            same = abs(cost2 - cost1) <= 1e-3 * max(cost1, cost2, 1e-12)
            start_note = (
                "The fit ran from the declared start values and from the "
                f"last fit's values; the result is the one from "
                f"{starts[winner][0]}, " +
                ("and the other start ended at the same fit."
                 if same else "which fits better."))
        logger.info("Rollout sysID last-fit start: %s", start_note)
    # Box-flat verdicts from the LM bracket grid: for params without
    # grid-sweep coverage (rule params, or fits run with the grid
    # disabled), a measured flat-across-the-box SSE at the MAP is the
    # same box-wide insensitivity evidence the sweep supplies, so it
    # feeds the same INSENSITIVE verdict and whole-box interval - and
    # spares the identifiability probe its 2 rollout evals per such
    # param. A param the grid DID sweep keeps the sweep's verdict (the
    # sweep held the others at their anchors, the bracket at the MAP;
    # when they disagree the anchored measurement stands).
    if lm_flat:
        if sensitivity is None:
            sensitivity = {}
        spec_by_name = {s.name: s for s in all_specs}
        for flat_name in lm_flat:
            spec = spec_by_name.get(flat_name)
            if flat_name in sensitivity or spec is None:
                continue
            if spec.lo is None or spec.hi is None:
                continue
            sensitivity[flat_name] = {
                "flat_interval": [float(spec.lo),
                                  float(spec.hi)],
                "sensitive": False,
            }
    if trajectories and any(s.discrete for s in all_specs):
        lm_theta = _snap_discrete(
            lm_theta, all_specs,
            _map_cost_fn(base_env, trajectories, all_specs, physical_names,
                         residual_features, rules, latent_init, scaling,
                         noise_sigma, center_int, prior_sigma))
    basins: Optional[List[Tuple[Dict[str, float], float, float]]] = None
    misfit: Optional[float] = None
    search_note = ""
    if (config.anchors_are_guesses and config.global_design_points > 0
            and config.global_starts > 0 and trajectories):
        (lm_theta, lm_jac, basins, misfit, search_note) = _global_multistart(
            base_env, trajectories, all_specs, physical_specs, rule_specs,
            residual_features, rules, latent_init, scaling, center_int,
            prior_sigma, noise_sigma, config, (lm_theta, lm_jac), noise_sse,
            sigma_tol,
            _SearchClock(config.deadline, fit_t0, n_start, lm_seconds))
    elif config.anchors_are_guesses and trajectories and noise_sse > 0.0:
        # The same misfit the multi-start measures, at the local fit.
        map_sse = compute_rollout_sse(
            base_env, trajectories,
            dict(zip(names, (float(v) for v in lm_theta))), residual_features,
            physical_names, rules, latent_init, scaling)
        misfit = max(map_sse - noise_sse, sigma_tol)
    result = FitResult(names=names,
                       samples=np.asarray(lm_theta, dtype=float)[None, :],
                       log_probs=np.zeros(1),
                       jacobian=lm_jac,
                       noise_sigma=noise_sigma,
                       prior_sigma=prior_sigma,
                       scales=scales,
                       sensitivity=sensitivity,
                       lm_notes=lm_notes,
                       basins=basins,
                       misfit=misfit,
                       noise_sse=noise_sse if noise_sse > 0.0 else None,
                       search_note=" ".join(
                           filter(None, [start_note, search_note])))
    n_lm = num_rollouts_run() - n_start - n_grid
    # The ablation pins moved parameters back to their anchors, which
    # only calibrated baselines warrant; a guess has no claim beyond the
    # prior the fit already folds in.
    if (not config.anchors_are_guesses and config.grid_flat_frac > 0
            and trajectories):
        result = _anchor_backward_elimination(
            base_env,
            trajectories,
            physical_specs,
            rule_specs,
            residual_features,
            rules,
            latent_init,
            scaling,
            anchors,
            noise_sigma,
            prior_sigma_scale,
            result,
            noise_floor,
            config,
            noise_sse=noise_sse,
            sigma_tol=sigma_tol,
        )
    n_total = num_rollouts_run() - n_start
    if trajectories:
        logger.info(
            "Rollout sysID fit cost: %d rollouts (grid+floor %d, LM %d, "
            "ablation %d) in %.1fs.", n_total, n_grid, n_lm,
            n_total - n_grid - n_lm,
            time.monotonic() - fit_t0)
    return result


# Two multi-start results closer than this fraction of every parameter's
# fit-space box width are one basin.
_SAME_BASIN_FRACTION = 0.05

# The share of the time a fit call has left when its fit starts that the
# whole-box search may use; the rest is the report's and the belief's,
# which trace every basin.
_SEARCH_BUDGET_SHARE = 0.5


@dataclasses.dataclass(frozen=True)
class _SearchClock:
    """The whole-box search's time budget: ``deadline`` (monotonic, or None for
    no limit) is when the fit call must have returned, ``fit_t0`` and
    ``rollouts_before`` when and after how many rollouts the fit started, and
    ``lm_seconds`` how long the local LM took."""

    deadline: Optional[float]
    fit_t0: float
    rollouts_before: int
    lm_seconds: float

    @property
    def budget(self) -> float:
        """The seconds the fit had when it started (inf without a limit)."""
        if self.deadline is None:
            return float("inf")
        return max(0.0, self.deadline - self.fit_t0)

    def allows(self, seconds: float) -> bool:
        """Whether a phase projected to take ``seconds`` ends inside the
        search's share of the budget."""
        return (time.monotonic() + seconds <=
                self.fit_t0 + _SEARCH_BUDGET_SHARE * self.budget)

    def seconds_per_rollout(self) -> float:
        """The fit's wall time per rollout so far, waves included."""
        done = max(1, num_rollouts_run() - self.rollouts_before)
        return (time.monotonic() - self.fit_t0) / done


def _global_multistart(
    base_env: Any,
    trajectories: List[RolloutTrajectory],
    all_specs: Sequence[ParamSpec],
    physical_specs: Sequence[ParamSpec],
    rule_specs: Sequence[ParamSpec],
    residual_features: Dict[str, List[str]],
    rules: Sequence[Any],
    latent_init: Any,
    scaling: Optional[ResidualScaling],
    center_int: np.ndarray,
    prior_sigma: np.ndarray,
    noise_sigma: float,
    config: SysIdConfig,
    incumbent: Tuple[np.ndarray, Optional[np.ndarray]],
    noise_sse: float,
    sigma_tol: float,
    clock: _SearchClock,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[List[Tuple[Dict[
        str, float], float, float]]], Optional[float], str]:
    """Search the whole box for the fit when the starting values are guesses.

    A scrambled Sobol design of ``config.global_design_points`` over
    every parameter's box (fit space; an unbounded side reaches two
    prior widths past the anchor) is scored in one batch, and the
    rollout LM runs from the best ``config.global_starts`` design
    points. The incumbent (the fit from the guesses) and every LM result
    are compared on the cost the LM minimizes, the replay SSE over
    ``2 noise_sigma^2`` plus the prior term; the cheapest is the point
    estimate, returned with its Jacobian.

    The basins are the distinct results whose SSE lies within twice the
    model's own misfit of the point estimate's: the SSE the best fit
    leaves above the declared noise channel's expected SSE, or the
    likelihood floor when that is larger. Recordings the model fits no
    closer than that cannot prefer one of them, so the parameter belief
    mixes them, each weighted by ``exp(-dSSE / (2 misfit))``. The misfit
    is returned too: the belief's temperature counts it the same way.
    Without a declared noise channel (``noise_sse`` 0) the misfit is
    unknown: the point estimate is the only basin and the misfit None.

    The search improves on a fit that already exists, so it never makes
    the fit call overrun its budget (``clock``): the design and each LM
    start run only if they are projected to end within the search's
    share of it, timed by the fit so far. A search cut short says so in
    the returned note (empty when it ran in full); one that cannot
    afford the design and a start keeps the incumbent, whose misfit is
    still measured, and returns no basins.
    """
    names = [s.name for s in all_specs]
    physical_names = [s.name for s in physical_specs]
    design_seconds = (clock.seconds_per_rollout() *
                      config.global_design_points * len(trajectories))
    if not clock.allows(design_seconds + clock.lm_seconds):
        point = dict(zip(names, (float(v) for v in incumbent[0])))
        sse = rollout_sse_by_point(base_env, trajectories, [point],
                                   residual_features, physical_names, rules,
                                   latent_init, scaling)[0]
        incumbent_misfit = (max(sse - noise_sse, sigma_tol)
                            if noise_sse > 0.0 else None)
        note = (f"The whole-box search did not run: the fit had used "
                f"{time.monotonic() - clock.fit_t0:.0f} s of its "
                f"{clock.budget:.0f} s budget, and the design and one LM "
                f"start (about {design_seconds + clock.lm_seconds:.0f} s) "
                "would not have ended within half of it. The point estimate "
                "is the fit from the starting values; other parameter sets "
                "that fit the recordings about as well were not looked for.")
        logger.info("Rollout sysID global multi-start skipped: %s", note)
        return (np.asarray(incumbent[0], dtype=float), incumbent[1], None,
                incumbent_misfit, note)
    design = _whole_box_design(all_specs, center_int, prior_sigma,
                               config.global_design_points, trajectories)
    sses = rollout_sse_by_point(base_env, trajectories, design,
                                residual_features, physical_names, rules,
                                latent_init, scaling)

    def started_at(specs: Sequence[ParamSpec],
                   start: Dict[str, float]) -> List[ParamSpec]:
        return [
            dataclasses.replace(s,
                                init_value=float(
                                    np.clip(start[s.name],
                                            -np.inf if s.lo is None else s.lo,
                                            np.inf if s.hi is None else s.hi)))
            for s in specs
        ]

    def search_from(start: Dict[str, float]) -> Tuple[np.ndarray, Any, float]:
        """The LM from ``start``: its result, Jacobian and seconds."""
        lm_t0 = time.monotonic()
        theta, jac = fit_map_lm_rollout(base_env,
                                        trajectories,
                                        started_at(physical_specs, start),
                                        residual_features,
                                        rules,
                                        started_at(rule_specs, start),
                                        latent_init,
                                        scaling=scaling,
                                        prior_centers=center_int,
                                        prior_sigmas=prior_sigma,
                                        noise_sigma=noise_sigma)
        seconds = time.monotonic() - lm_t0
        if any(s.discrete for s in all_specs):
            theta = _snap_discrete(
                theta, all_specs,
                _map_cost_fn(base_env, trajectories, all_specs, physical_names,
                             residual_features, rules, latent_init, scaling,
                             noise_sigma, center_int, prior_sigma))
        return np.asarray(theta, dtype=float), jac, seconds

    thetas = [np.asarray(incumbent[0], dtype=float)]
    jacobians = [incumbent[1]]
    starts = np.argsort(np.asarray(sses), kind="stable")[:config.global_starts]
    lm_seconds = clock.lm_seconds
    note = ""
    ran = 0
    while ran < len(starts):
        # Side by side, as many starts as would also end in time one after
        # another.
        group = 1
        if config.side_by_side_starts:
            while ran + group < len(starts) and clock.allows(
                (group + 1) * lm_seconds):
                group += 1
        if not clock.allows(lm_seconds):
            note = (f"The whole-box search ran the LM from {ran} of its "
                    f"{len(starts)} best design points: another start (about "
                    f"{lm_seconds:.0f} s) would not have ended within half "
                    f"of the fit's {clock.budget:.0f} s budget.")
            logger.info("Rollout sysID global multi-start cut short: %s", note)
            break
        for theta, jac, seconds in searches_side_by_side([
                functools.partial(search_from, design[int(index)])
                for index in starts[ran:ran + group]
        ]):
            thetas.append(theta)
            jacobians.append(jac)
            lm_seconds = max(lm_seconds, seconds)
        ran += group
    points = [dict(zip(names, (float(v) for v in theta))) for theta in thetas]
    finals = rollout_sse_by_point(base_env, trajectories, points,
                                  residual_features, physical_names, rules,
                                  latent_init, scaling)
    costs = [
        sse / (2.0 * noise_sigma**2) + 0.5 * float(
            np.sum(((to_fit_space(list(all_specs), theta) - center_int) /
                    prior_sigma)**2)) for sse, theta in zip(finals, thetas)
    ]
    ranked = [int(i) for i in np.argsort(np.asarray(costs), kind="stable")]
    best = ranked[0]
    misfit: Optional[float] = None
    band = 0.0
    # How much worse than the best each point fits, in nats: the SSE gap
    # over twice the misfit, the misfit counted as one error; under
    # segment_temperature, each segment's gap over its own error, as the
    # belief's lines count them.
    gaps: List[float] = [0.0] * len(points)
    if noise_sse > 0.0:
        misfit = max(finals[best] - noise_sse, sigma_tol)
        band = 2.0 * misfit
        gaps = [(sse - finals[best]) / band for sse in finals]
        if config.segment_temperature:
            per_segment = _segment_gaps(base_env, trajectories, points, best,
                                        finals, residual_features,
                                        physical_names, rules, latent_init,
                                        scaling, config, noise_sigma)
            if per_segment is not None:
                gaps = per_segment
    lo, hi = _search_box(all_specs, center_int, prior_sigma)
    basins = _select_basins(
        points, [to_fit_space(list(all_specs), theta) for theta in thetas],
        finals, costs, gaps, best, misfit is not None, hi - lo)
    logger.info(
        "Rollout sysID global multi-start: %d design points (best SSE %.4g), "
        "LM from the best %d; SSE %.4g from the guesses, %s from the design "
        "starts; %d basin(s) within %.4g of the best.", len(design),
        float(np.min(sses)),
        len(thetas) - 1, finals[0], [round(float(s), 4) for s in finals[1:]],
        len(basins), band)
    return thetas[best], jacobians[best], basins, misfit, note


def _select_basins(
        points: List[Dict[str,
                          float]], zs: List[np.ndarray], finals: List[float],
        costs: List[float], gaps: List[float], best: int, weighed: bool,
        width: np.ndarray) -> List[Tuple[Dict[str, float], float, float]]:
    """The multi-start's basins as ``(point, SSE, weight)``, heaviest first.

    ``gaps`` say how many nats worse than some reference the recordings
    find each point; they are measured here from the point the
    recordings find most likely, which need not be ``best``: the cost
    that ranks ``best`` first also pays the prior, and under a
    temperature per segment a point with more summed SSE can fit better.
    A point within 1 nat of that one is a basin, weighted ``exp(-gap)``,
    unless it lies within ``_SAME_BASIN_FRACTION`` of ``width`` (fit
    space) of a basin already kept. ``best``, the fit's point estimate,
    always keeps its basin, at its own weight. Without ``weighed`` (no
    misfit measured), ``best`` is the one basin. The belief traces
    basins in the returned order, and a deadline drops the last ones.
    """
    lowest = min(gaps) if weighed else 0.0
    rel = [gap - lowest for gap in gaps]
    rest = sorted((i for i in range(len(points)) if i != best),
                  key=lambda i: (rel[i], costs[i]))
    basins: List[Tuple[Dict[str, float], float, float]] = []
    kept: List[np.ndarray] = []
    for i in [best] + rest:
        if i != best and (not weighed or rel[i] > 1.0):
            continue
        if any(
                np.all(np.abs(zs[i] - other) <= _SAME_BASIN_FRACTION * width)
                for other in kept):
            continue
        kept.append(zs[i])
        weight = float(np.exp(-rel[i])) if weighed else 1.0
        basins.append((points[i], float(finals[i]), weight))
    # Stable: equal weights keep the point estimate's basin first.
    basins.sort(key=lambda basin: -basin[2])
    return basins


def _segment_gaps(base_env: Any, trajectories: List[RolloutTrajectory],
                  points: List[Dict[str, float]], best: int,
                  finals: List[float], residual_features: Dict[str, List[str]],
                  physical_names: List[str], rules: Sequence[Any],
                  latent_init: Any, scaling: Optional[ResidualScaling],
                  config: SysIdConfig,
                  noise_sigma: float) -> Optional[List[float]]:
    """Per point, how many nats worse than ``points[best]`` the recordings find
    it, with each segment's error above its declared noise counted as one error
    that persists through that segment (``segment_temperatures``), and separate
    segments' gaps added up.

    None when the per-segment terms do not add up to the fit's SSE
    (``finals``), as under interval scoring.
    """
    per_point = trajectory_terms_by_point(base_env, trajectories, points,
                                          residual_features, physical_names,
                                          rules, latent_init, scaling, config)
    sses = [[float(np.dot(terms, terms)) for terms in row]
            for row in per_point]
    if any(
            abs(sum(row) - total) > 1e-6 * max(1.0, abs(total))
            for row, total in zip(sses, finals)):
        return None
    temperatures = segment_temperatures(
        sses[best], [len(terms) for terms in per_point[best]], [
            expected_noise_sse([trajectory], residual_features, scaling,
                               config) for trajectory in trajectories
        ], noise_sigma)
    return [
        sum((sse - top) / (2.0 * temperature * noise_sigma**2)
            for sse, top, temperature in zip(row, sses[best], temperatures))
        for row in sses
    ]


# A MAP within this fit-space distance of its anchor counts as unmoved
# (the prior-folded LM keeps data-flat directions exactly at the anchor,
# so this only absorbs float noise).
_ANCHOR_ABLATION_EPS = 1e-9


def _anchor_backward_elimination(
    base_env: Any,
    trajectories: List[RolloutTrajectory],
    physical_specs: Sequence[ParamSpec],
    rule_specs: Sequence[ParamSpec],
    residual_features: Dict[str, List[str]],
    rules: Sequence[Any],
    latent_init: Any,
    scaling: Optional[ResidualScaling],
    anchors: Dict[str, float],
    noise_sigma: float,
    prior_sigma_scale: float,
    result: FitResult,
    noise_floor: Optional[float],
    config: SysIdConfig,
    noise_sse: float = 0.0,
    sigma_tol: float = 0.0,
) -> FitResult:
    """Revert compensatory physical-param moves via anchor-pinned refits.

    The curvature probe measures LOCAL precision at the joint MAP: a
    co-adapted parameter set has real curvature in every direction, so
    a param that only moved to compensate another's overshoot still
    reads "identified" (run_20260721_205821 seed1: the coordinate sweep
    overshot lateral_friction past its true value, then restitution and
    spinning_friction moved 26x / 23x off their true values to
    compensate - all three "identified", and the resulting belief sim
    invalidated every downstream plan). The global test the probe
    cannot make: is there a DATA-EQUIVALENT solution with this param at
    its env-registry anchor? Greedy backward elimination answers it -
    for each moved param, refit the remaining params (warm-started at
    the current MAP, priors still centered on the anchors) with that
    param pinned at its anchor; accept a refit only when it is BOTH
    data-equivalent (SSE within the grid flat set's tolerance,
    ``max(noise_floor, grid_flat_frac * SSE)``) AND strictly closer to
    the standing belief (lower total fit-space prior cost) - the grid's
    anchor-nearest flat-set principle applied jointly, which also stops
    a symmetric ridge from merely swapping WHICH param carries the
    move. Among acceptable refits the one nearest the belief wins;
    repeat on the reduced set. A genuinely identified param is never
    touched: pinning it destroys the SSE by construction. Pinned params
    re-enter the returned result AT their anchors, listed in
    ``FitResult.anchor_ablation`` so the identifiability report renders
    them "anchored" instead of "identified".

    The returned result drops the Jacobian when anything was pinned
    (the reduced refit's columns no longer match the full param list);
    Laplace-ensemble consumers already handle ``jacobian=None``.
    """
    all_specs = list(physical_specs) + list(rule_specs)
    orig_by_name = {s.name: s for s in all_specs}
    point = dict(result.point_estimate)
    insensitive = {
        n
        for n, d in (result.sensitivity or {}).items()
        if not d.get("sensitive", True)
    }

    def sse_at(params: Dict[str, float], declared: List[str]) -> float:
        return compute_rollout_sse(base_env, trajectories, params,
                                   residual_features, declared, rules,
                                   latent_init, scaling)

    assert list(result.names) == [s.name for s in all_specs]
    assert result.prior_sigma is not None
    prior_sig = result.prior_sigma
    belief_values = np.array(
        [anchors.get(s.name, s.init_value) for s in all_specs], dtype=float)
    belief_z = to_fit_space(all_specs, belief_values)

    def prior_cost(pt: Dict[str, float]) -> float:
        """Total fit-space prior cost of a full param point (all specs)."""
        z = to_fit_space(all_specs, [pt[s.name] for s in all_specs])
        return float(np.sum(((z - belief_z) / prior_sig)**2))

    def refit_pinned(surviving: List[ParamSpec],
                     pins: Dict[str, float]) -> Dict[str, float]:
        """LM refit of the surviving physical + all rule params.

        Warm-started at the current point, with ``pins`` (the ablated
        params) held EXPLICITLY at their anchor values throughout the
        fit - so the SSE that justifies a revert is measured at exactly
        the value recorded and applied, whatever the env registry's
        defaults.
        """
        if not surviving and not rule_specs:
            # Nothing left to refit: the candidate is the pins alone.
            # (Calling LM with zero specs raises on the empty theta -
            # observed as 'zero-size array to reduction operation' on
            # run_20260722_123949 seed2 when 4 of 5 params ablated.)
            return {}
        warm_physical = [
            dataclasses.replace(s, init_value=float(point[s.name]))
            for s in surviving
        ]
        warm_rules = [
            dataclasses.replace(s, init_value=float(point[s.name]))
            for s in rule_specs
        ]
        specs = warm_physical + warm_rules
        # Prior centers stay at the anchors (declared inits for rule
        # params), NOT the warm starts, mirroring the main fit.
        center_values = np.array([
            anchors.get(s.name, orig_by_name[s.name].init_value) for s in specs
        ],
                                 dtype=float)
        center_specs = [
            dataclasses.replace(s, init_value=float(c))
            for s, c in zip(specs, center_values)
        ]
        theta, _ = fit_map_lm_rollout(
            base_env,
            trajectories,
            warm_physical,
            residual_features,
            rules,
            warm_rules,
            latent_init,
            scaling=scaling,
            prior_centers=to_fit_space(specs, center_values),
            prior_sigmas=prior_widths(center_specs, prior_sigma_scale),
            noise_sigma=noise_sigma,
            fixed_physical=pins)

        def point_of(values: np.ndarray) -> Dict[str, float]:
            return {s.name: float(v) for s, v in zip(specs, values)}

        def costs_of(options: List[np.ndarray]) -> List[float]:
            points = [{**point, **point_of(o), **pins} for o in options]
            declared = [s.name for s in surviving] + list(pins)
            return [
                sse_at(p, declared) + noise_sigma**2 * prior_cost(p)
                for p in points
            ]

        return point_of(_snap_discrete(theta, specs, costs_of))

    surviving = list(physical_specs)
    declared = [s.name for s in surviving]
    sse_curr = sse_at(point, declared)
    if noise_floor is None:
        floor_evals = [
            sse_at(point, declared) for _ in range(NOISE_FLOOR_EVALS - 1)
        ] + [sse_curr]
        noise_floor = float(np.max(floor_evals) - np.min(floor_evals))

    pinned: Dict[str, Dict[str, float]] = {}
    pinned_values: Dict[str, float] = {}
    while True:
        movable = []
        for s in surviving:
            if s.name in insensitive or s.name not in anchors:
                # Insensitive values are withheld anyway; a param
                # without a declared anchor has no baseline to pin to.
                continue
            dist = abs(
                to_fit_space([s], [point[s.name]])[0] -
                to_fit_space([s], [anchors[s.name]])[0])
            if dist > _ANCHOR_ABLATION_EPS:
                movable.append(s)
        if not movable:
            break
        # The grid flat set's tolerance (interval-belief terms included,
        # see grid_seed.flat_tolerance), so "data-equivalent" means the
        # same thing here as in the sweep.
        tol = flat_tolerance(sse_curr, noise_floor, config.flat_band_frac,
                             noise_sse, sigma_tol)
        cost_curr = prior_cost(point)
        best: Optional[Tuple[float, ParamSpec, Dict[str, float]]] = None
        best_cost = float("inf")
        for s in movable:
            reduced = [t for t in surviving if t is not s]
            pins = dict(pinned_values)
            pins[s.name] = float(anchors[s.name])
            declared = [t.name for t in reduced] + list(pins)
            # Cheap pre-test first: pin the param with everything else
            # UNCHANGED (one SSE eval). When the move was a small
            # compensatory drift - the common case, e.g. spinning
            # 0.4993 -> 0.5 on run_20260722_123949 seed2 - this alone
            # is data-equivalent and the LM refit (~a dozen full-
            # trajectory evals) is skipped. The refit still runs when
            # the cheap test fails, because data-equivalence may only
            # emerge after the OTHER params re-adjust.
            cheap_fit = {t.name: float(point[t.name]) for t in reduced}
            cheap_fit.update(
                {r.name: float(point[r.name])
                 for r in rule_specs})
            cand_sse = sse_at({**cheap_fit, **pins}, declared)
            if cand_sse <= sse_curr + tol:
                cand_fit = cheap_fit
            else:
                cand_fit = refit_pinned(reduced, pins)
                cand_sse = sse_at({**cand_fit, **pins}, declared)
            if cand_sse > sse_curr + tol:
                continue
            cand_point = dict(point)
            cand_point.update(cand_fit)
            cand_point[s.name] = float(anchors[s.name])
            cand_cost = prior_cost(cand_point)
            # Data-equivalent alone is not enough: on a symmetric ridge
            # it would merely swap WHICH param carries the move. Require
            # the refit to be strictly closer to the standing belief.
            if cand_cost + 1e-9 >= cost_curr:
                continue
            if cand_cost < best_cost:
                best = (cand_sse, s, cand_point)
                best_cost = cand_cost
        if best is None:
            break
        cand_sse, spec, cand_point = best
        anchor = anchors[spec.name]
        logger.info(
            "Rollout sysID anchor ablation: %s %.4g -> baseline %.4g is "
            "data-equivalent (SSE %.4g vs %.4g at the joint MAP, tol "
            "%.4g) and nearer the standing belief - the move was "
            "compensatory, reverting it.", spec.name, point[spec.name], anchor,
            cand_sse, sse_curr, tol)
        pinned[spec.name] = {
            "anchor": float(anchor),
            "fitted": float(point[spec.name]),
            "sse_map": float(sse_curr),
            "sse_pinned": float(cand_sse),
            "tol": float(tol),
        }
        pinned_values[spec.name] = float(anchor)
        surviving = [t for t in surviving if t is not spec]
        point = cand_point
        # The baseline stays at the running minimum ON PURPOSE: each
        # accepted revert may cost up to tol, and re-baselining to the
        # reduced point would let successive reverts drift the SSE
        # arbitrarily far in tol-sized steps. Anchoring to the minimum
        # bounds the CUMULATIVE degradation to ~tol of the original MAP
        # (conservative: a borderline second revert may be kept fitted).
        sse_curr = min(sse_curr, cand_sse)
    if not pinned:
        return result
    values = np.array([point[n] for n in result.names], dtype=float)
    return FitResult(names=list(result.names),
                     samples=values[None, :],
                     log_probs=np.zeros(1),
                     jacobian=None,
                     noise_sigma=result.noise_sigma,
                     prior_sigma=result.prior_sigma,
                     scales=result.scales,
                     sensitivity=result.sensitivity,
                     lm_notes=list(result.lm_notes),
                     anchor_ablation=pinned)


def _init_point_fit_result(all_specs: Sequence[ParamSpec],
                           noise_sigma: float) -> FitResult:
    """A single-sample FitResult pinned at the declared init values.

    Returned when trimming rejects every trajectory: no explainable data
    exists, so no fitted value — not even the pooled fit's — may leak to
    the caller. The identifiability probe on chaotic data can falsely
    report "identified" (chaos responds to everything at prior scale),
    so the guard alone is not sufficient protection; pinning the point
    estimate at the inits makes application a no-op regardless of the
    verdicts.
    """
    init_values = np.array([s.init_value for s in all_specs], dtype=float)
    prior_sigma = prior_widths(list(all_specs), _ROLLOUT_PRIOR_SIGMA_SCALE)
    return FitResult(names=[s.name for s in all_specs],
                     samples=init_values[None, :],
                     log_probs=np.zeros(1),
                     jacobian=None,
                     noise_sigma=noise_sigma,
                     prior_sigma=prior_sigma,
                     scales=[getattr(s, "scale", "linear") for s in all_specs])


def _fit_until(limit: float, fit: Callable[..., FitResult],
               trajectories: List[RolloutTrajectory],
               all_specs: Sequence[ParamSpec], anchors: Dict[str, float],
               noise_sigma: float, residual_features: Dict[str, List[str]],
               scaling: Optional[ResidualScaling], config: SysIdConfig,
               scored: Sequence[Tuple[Dict[str, float], float]]) -> FitResult:
    """``fit`` on ``trajectories``, or, once ``limit`` (``time.monotonic()``)
    is past, the best point scored until then, marked as unsettled.

    The best is the one with the lowest cost the LM minimizes, the
    replay SSE over ``2 noise_sigma^2`` plus the prior term. ``scored``
    gives points with their SSE from before the fit.
    """
    with watch_search(limit, trajectories) as seen:
        try:
            return fit(trajectories)
        except FitTimeUp:
            pass
    names = [s.name for s in all_specs]
    center_int, prior_sigma = _prior_center_and_widths(
        all_specs, anchors, _ROLLOUT_PRIOR_SIGMA_SCALE)
    result = dataclasses.replace(
        _init_point_fit_result(all_specs, noise_sigma),
        prior_sigma=prior_sigma,
        unsettled=True,
        search_note=("NOT SETTLED: the fit's time ran out in its search. The "
                     "values are the best it had tried, not where the search "
                     "would have ended, so a longer or smaller fit can move "
                     "them."))
    whole = [i for i, s in enumerate(all_specs) if s.discrete]

    def ranked(entry: Tuple[Dict[str, float], float]) -> Tuple[bool, float]:
        point, sse = entry
        theta = np.array([point[n] for n in names], dtype=float)
        shift = (to_fit_space(list(all_specs), theta) - center_int) / \
            prior_sigma
        # A discrete parameter between two of its values is no fit.
        return (any(not float(theta[i]).is_integer() for i in whole),
                sse / (2.0 * noise_sigma**2) + 0.5 * float(np.sum(shift**2)))

    points = [
        entry for entry in [*scored, *seen.points]
        if np.isfinite(entry[1]) and all(n in entry[0] for n in names)
    ]
    if not points:
        logger.warning("Rollout sysID: the fit's time ran out before any "
                       "point was scored; the declared inits stand.")
        return result
    best, sse = min(points, key=ranked)
    values = np.array([best[n] for n in names], dtype=float)
    values[whole] = np.round(values[whole])
    logger.warning(
        "Rollout sysID: the fit's time ran out in its search; the best of "
        "%d scored points stands (SSE %.6f).", len(points), sse)
    noise_sse, misfit = 0.0, None
    if config.interval_belief:
        noise_sse = expected_noise_sse(trajectories, residual_features,
                                       scaling, config)
        if config.anchors_are_guesses and noise_sse > 0.0:
            # The misfit a whole search measures at its best point.
            misfit = max(sse - noise_sse,
                         (config.flat_sigmas * noise_sigma)**2)
    return dataclasses.replace(result,
                               samples=values[None, :],
                               misfit=misfit,
                               noise_sse=noise_sse or None)


def _explainability_cache_key(
    physical_specs: Sequence[ParamSpec],
    rule_specs: Sequence[ParamSpec],
    trajectories: List[RolloutTrajectory],
    anchors: Dict[str, float],
    scaling: Optional[ResidualScaling],
    grid_seed_points: int,
    design_points: int = 0,
) -> Tuple:
    """Cache key for :func:`min_explainable_rms` verdicts within one phase.

    Everything the candidate grid and the scored data depend on: spec
    boxes/scales, anchors, grid resolution, the residual scaling, and
    the segment shapes. Rule-spec INIT values matter (rule params are
    not swept, so candidates hold them at their anchor-or-init).
    Trajectory identity is approximated by per-segment lengths - exact
    within one learn phase ONLY when every cache-sharing caller fits on
    the same full recording set (fixed recordings, deterministic
    segmentation). Callers fitting on data subsets (e.g. exploratory
    ``sim.fit(traj_idxs=...)``) must NOT share the cache: different
    subsets with equal-length segments collide.
    """
    return (
        tuple((s.name, s.lo, s.hi, getattr(s, "scale", "linear"))
              for s in physical_specs),
        tuple((s.name, s.init_value) for s in rule_specs),
        tuple(sorted(anchors.items())),
        grid_seed_points,
        design_points,
        scaling.signature() if scaling is not None else None,
        tuple(len(actions) for _states, actions in trajectories),
    )


def fit_params_rollout_trimmed(
    base_env: Any,
    trajectories: List[RolloutTrajectory],
    physical_specs: Sequence[ParamSpec],
    residual_features: Dict[str, List[str]],
    rules: Sequence[Any] = (),
    rule_specs: Sequence[ParamSpec] = (),
    latent_init: Any = None,
    noise_sigma: float = DEFAULT_NOISE_SIGMA,
    scaling: Optional[ResidualScaling] = None,
    anchors: Optional[Dict[str, float]] = None,
    rms_cache: Optional[Dict[Tuple, Tuple[List[float],
                                          List[Dict[str, float]]]]] = None,
    config: Optional[SysIdConfig] = None,
    rms_cache_tag: Any = None,
) -> Tuple[FitResult, List[RolloutTrajectory], List[float], List[Dict[str,
                                                                      float]]]:
    """Drop trajectories no parameters can explain, fit on the rest.

    Goodness-of-fit trimming: a chaotic recording (e.g. a center-height
    scraping push whose 500-step outcome is contact-chaos) has a large
    rollout residual at EVERY parameter value — it is unexplainable, and
    pooling it with clean recordings lets its parameter-independent
    noise outvote their signal (measured on run_20260706_111805: one
    such trajectory dragged the pooled friction fit to 0.34 vs the true
    0.1 that the clean trajectory alone recovers). Each trajectory's
    best-achievable RMS over a candidate param grid
    (:func:`min_explainable_rms` — judged against its own best params,
    NOT a pooled fit, which chaos poisons) is compared against
    ``noise_sigma`` scaled by
    ``CFG.code_sim_learning_rollout_trim_rms_factor``; unexplainable
    recordings are dropped before the fit ever sees them.

    ``scaling`` defaults to :func:`compute_residual_scaling` over the
    input trajectories, so the trimming threshold compares
    dimensionless RMS values. ``rms_cache`` (a caller-owned dict, e.g.
    per learn phase) memoizes the explainability sweep - the most
    expensive part of repeated ``sim.fit`` calls - under a
    key that captures everything the verdict depends on, which both
    saves rollouts and pins the verdict for identical inputs.
    ``rms_cache_tag`` names the model the verdicts are for (its
    simulator version, say) and joins that key: an edit of the model's
    code changes every recording's best-achievable RMS while its
    declarations and data stay the same.

    Returns ``(fit_result, surviving_trajectories, per_trajectory_rms,
    hull_candidates)`` — callers must compute their post-fit SSE /
    identifiability probe on the SURVIVORS, or a rejected trajectory's
    noise re-poisons the verdicts. If nothing survives, the survivor
    list is empty and the returned fit is pinned at the declared inits
    (see :func:`_init_point_fit_result`), so applying it is a no-op.

    ``hull_candidates`` records the disagreement the consistency loop
    resolved: whenever a survivor is dropped, the pre-drop joint fit
    and the dropped segment's own-best (grid-argmin) physical values
    are appended. The drop still anchors the POINT estimate on the
    cleanest data (dropping is right when a chaotic recording is
    accidentally explainable at wrong params - measured on
    run_20260706_111805), but the disagreement must survive as
    UNCERTAINTY: run_20260724_232411 seed1 dropped the solved cascade
    segment and shipped lateral_friction 1.0358 at the 0.1 sigma floor
    when the segment fits spanned [~0.27, ~1.04] around the true 0.5.
    Consumers fold these candidates into the physics-margin sweep (see
    :func:`identifiability.physics_sigma_points`), so what the drop
    removes from the mean reappears in the variance.
    """
    config = config or SysIdConfig.from_cfg()
    factor = config.trim_rms_factor
    all_specs = list(physical_specs) + list(rule_specs)
    if scaling is None:
        scaling = compute_residual_scaling(trajectories,
                                           residual_features,
                                           config=config,
                                           noise_sigma=noise_sigma)
    anchors = anchors or {}
    if not trajectories or factor <= 0:
        result = fit_params_rollout(base_env,
                                    trajectories,
                                    physical_specs,
                                    residual_features,
                                    rules=rules,
                                    rule_specs=rule_specs,
                                    latent_init=latent_init,
                                    noise_sigma=noise_sigma,
                                    scaling=scaling,
                                    anchors=anchors,
                                    config=config)
        return result, list(trajectories), [], []
    # Guessed starting values get no deference beyond the prior: a
    # recording counts as unexplainable only if no point of the whole-box
    # design explains it either, not just none near the guesses.
    design: List[Dict[str, float]] = []
    if config.anchors_are_guesses and config.global_design_points > 0:
        center_int, prior_sigma = _prior_center_and_widths(
            all_specs, anchors, _ROLLOUT_PRIOR_SIGMA_SCALE)
        design = _whole_box_design(all_specs, center_int, prior_sigma,
                                   config.global_design_points, trajectories)
    cache_key: Optional[Tuple] = None
    cached: Optional[Tuple[List[float], List[Dict[str, float]]]] = None
    if rms_cache is not None:
        cache_key = (rms_cache_tag, ) + _explainability_cache_key(
            physical_specs, rule_specs, trajectories, anchors, scaling,
            config.grid_seed_points, len(design))
        cached = rms_cache.get(cache_key)
        if cached is not None:
            logger.info(
                "Rollout sysID trimming: reusing cached explainability "
                "verdicts for this declaration/data signature.")
    sweep_t0 = time.monotonic()
    sweep_n0 = num_rollouts_run()
    limited = config.best_at_limit and config.deadline is not None
    swept = SweepScores()

    def share_of_time(share: float) -> float:
        assert config.deadline is not None
        return sweep_t0 + share * (config.deadline - sweep_t0)

    if cached is None:
        cached = min_explainable_fits(
            base_env,
            trajectories,
            physical_specs,
            residual_features,
            rules=rules,
            rule_specs=rule_specs,
            latent_init=latent_init,
            extra_candidates=design,
            scaling=scaling,
            anchors=anchors,
            config=config,
            limit=(share_of_time(SWEEP_SHARE) if limited else None),
            scored_out=swept if limited else None)
        if rms_cache is not None and cache_key is not None and \
                not swept.left_out:
            rms_cache[cache_key] = cached
        logger.info(
            "Rollout sysID explainability sweep cost: %d rollouts in "
            "%.1fs.",
            num_rollouts_run() - sweep_n0,
            time.monotonic() - sweep_t0)
    rms, argmins = cached
    threshold = factor * noise_sigma
    survivors = [t for t, r in zip(trajectories, rms) if r <= threshold]
    surv_argmins = [a for a, r in zip(argmins, rms) if r <= threshold]
    if len(survivors) < len(trajectories):
        logger.info(
            "Rollout sysID trimming: per-trajectory best RMS %s vs "
            "threshold %.4f (%g x noise %.3f) — dropping %d of %d "
            "unexplainable trajectories.", [f"{r:.4g}" for r in rms],
            threshold, factor, noise_sigma,
            len(trajectories) - len(survivors), len(trajectories))
    # Where the model's replay leaves each unexplainable segment, at the
    # segment's own best values: what the report tells the agent to repair.
    dropped = [i for i, r in enumerate(rms) if r > threshold]
    departures: Tuple[Any, ...] = ()
    if dropped:
        base = {s.name: anchors.get(s.name, s.init_value) for s in all_specs}
        departures = tuple(
            segment_departures(base_env, trajectories, dropped, [{
                **base,
                **argmins[i]
            } for i in dropped], residual_features,
                               [s.name for s in physical_specs], rules,
                               latent_init, scaling, config))
    sweep_note = "" if not swept.left_out else (
        f"The time limit left {swept.left_out} of the "
        f"{len(swept.sses) + swept.left_out} parameter sets untried that "
        "judge which recordings the model can explain, so a recording that "
        "was dropped may be one it explains.")
    if not survivors:
        logger.warning(
            "Rollout sysID trimming: NO trajectory is explainable at any "
            "parameter set tried; skipping the fit and pinning the result "
            "at the declared inits.")
        return dataclasses.replace(_init_point_fit_result(
            all_specs, noise_sigma),
                                   departures=departures,
                                   unsettled=bool(sweep_note),
                                   search_note=sweep_note), [], rms, []

    # Consistency loop. Explainability alone is not enough: a chaotic
    # recording can be ACCIDENTALLY explainable at wrong params (measured:
    # a quiet center-height shove reached best-RMS 0.034 at friction
    # ~1.34 while the clean topple's best sits at friction ~0.1), and
    # pooling two explainable-but-disagreeing recordings drags the fit
    # to a compromise nobody supports. Invariant on exit: every survivor
    # fits the FINAL params nearly as well as its own best params. When
    # violated, the least trustworthy survivor (largest best-achievable
    # RMS) is dropped and the fit reruns — anchoring the answer on the
    # cleanest data rather than the loudest.
    consistency = config.consistency_factor
    physical_names = [s.name for s in physical_specs]
    best = [r for r in rms if r <= threshold]
    hull_candidates: List[Dict[str, float]] = []
    fit = functools.partial(fit_params_rollout,
                            base_env,
                            physical_specs=physical_specs,
                            residual_features=residual_features,
                            rules=rules,
                            rule_specs=rule_specs,
                            latent_init=latent_init,
                            noise_sigma=noise_sigma,
                            scaling=scaling,
                            anchors=anchors,
                            config=config)
    while True:
        if limited:
            kept = [i for i, r in enumerate(rms) if r <= threshold]
            result = _fit_until(
                share_of_time(SEARCH_SHARE),
                fit,
                survivors,
                all_specs,
                anchors,
                noise_sigma,
                residual_features,
                scaling,
                config,
                # The sweep scored each recording alone.
                [(params, sum(sses[i] for i in kept))
                 for params, sses in swept.sses]
                if len(kept) == len(survivors) else [])
        else:
            result = fit(survivors)
        if len(survivors) <= 1 or consistency <= 0 or result.unsettled:
            break
        fit_rms = per_trajectory_rms(base_env, survivors,
                                     result.point_estimate, residual_features,
                                     physical_names, rules, latent_init,
                                     scaling)
        violated = [
            i for i in range(len(survivors))
            if fit_rms[i] > consistency * best[i] + _CONSISTENCY_RMS_EPS
        ]
        if not violated:
            break
        drop_idx = max(range(len(survivors)), key=lambda i: best[i])
        # The disagreement is real information about parameter
        # uncertainty even though the drop is right for the point
        # estimate: keep the pre-drop joint fit and the dropped
        # segment's own-best values as hull candidates for the margin
        # sweep.
        hull_candidates.append(
            {n: float(result.point_estimate[n])
             for n in physical_names})
        hull_candidates.append({
            n: float(v)
            for n, v in surv_argmins[drop_idx].items() if n in physical_names
        })
        logger.info(
            "Rollout sysID consistency: survivors disagree (RMS at joint "
            "fit %s vs own best %s); dropping the least trustworthy "
            "(index %d, best RMS %.4g, own-best params %s) and refitting; "
            "its preferred explanation stays in the uncertainty hull.",
            [f"{r:.4g}" for r in fit_rms], [f"{r:.4g}" for r in best],
            drop_idx, best[drop_idx],
            {k: f"{v:.4g}"
             for k, v in surv_argmins[drop_idx].items()})
        survivors.pop(drop_idx)
        best.pop(drop_idx)
        surv_argmins.pop(drop_idx)
    if sweep_note:
        result = dataclasses.replace(
            result,
            unsettled=True,
            search_note=" ".join(filter(None,
                                        [sweep_note, result.search_note])))
    return (dataclasses.replace(result, departures=departures), survivors, rms,
            hull_candidates)
