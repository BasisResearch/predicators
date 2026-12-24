"""One shared orchestration of the rollout system-ID flow.

The full fit pipeline (residual scaling, pre-SSE, explainability
trimming + consistency loop, identifiability report on the survivors,
trust selection) used to exist twice - once in the approach's
final-commit fit and once behind the agent's ``sim.fit`` tool - and the
two copies had to be kept in sync by hand (the ``sim_env`` omission bug
class). :func:`run_rollout_sysid` is now the single flow; the callers
only differ in what they do with the returned :class:`SysIdOutcome`
(the approach applies and records, the tool renders a report).

The orchestrator also memoizes the WHOLE fit per (artifact, data)
signature. The fit is a pure function of its inputs now that every
rollout runs in a fresh deterministic env, and agents hammer the
canonical ``sim.fit`` repeatedly within one learn phase (audited on
run_20260708_101431: 7 pipeline invocations in one phase, several on
identical artifact versions and identical data).
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from predicators.code_sim_learning.config import DEFAULT_NOISE_SIGMA, \
    SysIdConfig
from predicators.code_sim_learning.corrected_fit import corrected_inputs, \
    corrected_seed, finish_corrected_fit, why_not
from predicators.code_sim_learning.evidence import LaplaceEvidence, \
    laplace_log_evidence
from predicators.code_sim_learning.fit_space import FitResult, ParamSpec, \
    prior_widths, scalar_to_fit_space
from predicators.code_sim_learning.identifiability import \
    identifiability_report, select_trustworthy_params
from predicators.code_sim_learning.inference_result import \
    LegacyInferenceResult
from predicators.code_sim_learning.parameter_belief import BeliefConfig, \
    ParameterBelief, build_parameter_belief, mix_beliefs, prior_belief, \
    redrawn, stable_seed
from predicators.code_sim_learning.physical_sysid import \
    _ROLLOUT_PRIOR_SIGMA_SCALE, _explainability_cache_key, \
    _init_point_fit_result, fit_params_rollout_trimmed
from predicators.code_sim_learning.range_history import CutRange, DropsFn, \
    Range, judge_cut_values
from predicators.code_sim_learning.replay_handling import handled_replays
from predicators.code_sim_learning.replay_reuse import reuse_replays
from predicators.code_sim_learning.rollout_env import RolloutTrajectory, \
    fork_template, num_rollouts_run
from predicators.code_sim_learning.rollout_objective import \
    compute_rollout_residuals, compute_rollout_sse, \
    rollout_residuals_by_point, trajectory_terms_by_point
from predicators.code_sim_learning.trajectory_prep import ResidualScaling, \
    compute_residual_scaling, expected_noise_sse

logger = logging.getLogger(__name__)

# A report adjuster mutates the report in place (e.g. the approach's
# cross-cycle consistency check) before trust selection reads it. Its
# third argument is the fit's own SSE-at-theta probe (survivor set +
# shared scaling - the objective the fit minimized), None when no fit
# ran; the cross-cycle arbitration uses it to settle flagged jumps on
# evidence.
SseFn = Callable[[Dict[str, float]], float]
ReportAdjuster = Callable[
    [FitResult, Dict[str, Dict[str, Any]], Optional[SseFn]], None]


@dataclass
class SysIdOutcome:
    """Everything a caller needs from one rollout sysID run.

    ``report`` and ``applied`` are empty when no segment survived
    trimming (no fit ran; ``fit_result`` is pinned at the declared
    inits and ``post_sse`` is nan) - callers must then leave the
    planner's physical params untouched.
    """

    fit_result: FitResult
    report: Dict[str, Dict[str, Any]]
    fitted: Dict[str, float]
    applied: Dict[str, float]
    num_segments: int
    num_survivors: int
    traj_rms: List[float]
    pre_sse: float
    post_sse: float
    # Init-params SSE on the SAME survivor set ``post_sse`` is computed
    # on - the like-for-like baseline for any "reduction" claim.
    # ``pre_sse`` covers all segments, so pre/post ratios across the two
    # sets measure the trimming, not the fit (run_20260830: "74% SSE
    # reduction" reported while the optimizer moved no parameter).
    pre_sse_survivors: float = float("nan")
    hull_candidates: List[Dict[str, float]] = field(default_factory=list)
    from_cache: bool = False
    # The Laplace evidence at the MAP (code_sim_learning_fit_evidence);
    # None when off or when the fit carries no Jacobian.
    evidence: Optional[LaplaceEvidence] = None
    # The parameter factor of the joint belief (belief_joint_draws > 0):
    # the posterior along lines through the MAP, with its draws. When
    # present, ``applied`` is the MAP itself; the legacy trust selection
    # and report adjuster do not run.
    belief: Optional[ParameterBelief] = None
    # The parameters whose declared range is smaller than an earlier
    # version's, with what the recordings say of the values taken out
    # (run_rollout_sysid's cut_ranges).
    cut_ranges: List[CutRange] = field(default_factory=list)

    @property
    def inference(self) -> LegacyInferenceResult:
        """A versioned, isolated view without changing saved outcome fields."""
        return LegacyInferenceResult.from_outcome(self)


@dataclass
class _FitComputation:
    """The cacheable (adjuster- and selection-independent) fit core."""

    fit_result: FitResult
    report: Dict[str, Dict[str, Any]]
    num_survivors: int
    traj_rms: List[float] = field(default_factory=list)
    hull_candidates: List[Dict[str, float]] = field(default_factory=list)
    pre_sse: float = float("nan")
    post_sse: float = float("nan")
    # See SysIdOutcome.pre_sse_survivors.
    pre_sse_survivors: float = float("nan")
    # See SysIdOutcome.evidence.
    evidence: Optional[LaplaceEvidence] = None
    # SSE of an arbitrary joint theta on the fit's surviving segments
    # with the fit's own scaling (the closure identifiability_report
    # consumed); None when no fit ran. Cache-safe: it closes over the
    # env FACTORY and the survivor list, both stable per cache key.
    sse_fn: Optional[SseFn] = None
    # See SysIdOutcome.belief.
    belief: Optional[ParameterBelief] = None
    # See SysIdOutcome.cut_ranges.
    cut_ranges: List[CutRange] = field(default_factory=list)


# The free parameters' lines (run_rollout_sysid's belief_free_specs) are
# traced only while at least this share of the fit's elapsed time is left
# before its deadline: they cost about a third of a fit (EMPIRIC from
# assets, Fan: 1328 s against 1028 s), and a fit past its deadline yields
# nothing.
_FREE_LINE_TIME_SHARE = 0.5
# The share of the fit's time budget the belief's lines leave free before
# the deadline, for what the fit call does after them: a line cut short
# keeps its prior, while a fit stopped at its deadline returns nothing.
_BELIEF_DEADLINE_MARGIN = 0.05


def run_rollout_sysid(
        fit_env: Any,
        rollouts: List[RolloutTrajectory],
        physical_specs: Sequence[ParamSpec],
        residual_features: Dict[str, List[str]],
        *,
        rules: Sequence[Any] = (),
        rule_specs: Sequence[ParamSpec] = (),
        latent_init: Any = None,
        anchors: Optional[Dict[str, float]] = None,
        rms_cache: Optional[Dict[Tuple, Tuple[List[float],
                                              List[Dict[str, float]]]]] = None,
        fit_cache: Optional[Dict[Tuple, _FitComputation]] = None,
        fit_cache_key: Optional[Any] = None,
        report_adjuster: Optional[ReportAdjuster] = None,
        held: Optional[Dict[str, float]] = None,
        config: Optional[SysIdConfig] = None,
        belief_config: Optional[BeliefConfig] = None,
        belief_free_specs: Sequence[ParamSpec] = (),
        cut_ranges: Optional[Dict[str, Range]] = None) -> SysIdOutcome:
    """Run the full rollout sysID flow on recorded trajectories.

    ``fit_cache``/``fit_cache_key`` memoize the fit core: the key is
    ``fit_cache_key`` (an opaque artifact identity, e.g. the snapshot
    version tag - the RULES' identity, which the data signature cannot
    see) combined with the same declaration/data signature the
    explainability cache uses. Both must be provided for caching;
    callers fitting on data SUBSETS must pass a key that reflects the
    subset (or no cache), for the same reason the explainability cache
    excludes them. On a hit, the fit core is reused and only the
    (cheap, caller-dependent) adjuster + trust selection re-run - on a
    deep copy of the report, so one caller's adjustments never leak
    into another's.

    ``report_adjuster`` runs after the report is built and before trust
    selection (the approach's cross-cycle consistency check plugs in
    here); ``held`` is the currently-deployed value per param, consumed
    by the INCONSISTENT hold policy in
    :func:`select_trustworthy_params`.

    With ``belief_config.num_draws > 0`` the fit also builds the
    parameter factor of the joint belief (:mod:`.parameter_belief`) and
    applies the MAP as the nominal point; the report adjuster and the
    trust selection belong to the legacy uncertainty path and are
    skipped. ``belief_free_specs`` are parameters the fit holds at their
    ``init_value`` (the model's own value, e.g. an engine material the
    model does not declare) whose lines the belief traces as well, under
    the same Gaussian prior an unfitted parameter has, so its draws of
    them are conditioned on the recordings.

    ``cut_ranges`` gives the widest range an earlier version declared
    for each parameter whose range is smaller now. A fit with a belief
    then also asks the recordings about the values taken out (see
    :mod:`.range_history`).
    """
    # pylint: disable-next=import-outside-toplevel
    from predicators.settings import CFG
    config = config or SysIdConfig.from_cfg()
    belief_config = belief_config or BeliefConfig.from_cfg()
    anchors = anchors or {}
    t0 = time.monotonic()
    n0 = num_rollouts_run()
    physical_names = [s.name for s in physical_specs]
    init_params = {
        s.name: s.init_value
        for s in list(physical_specs) + list(rule_specs)
    }

    cache_key: Optional[Tuple] = None
    core: Optional[_FitComputation] = None
    if fit_cache is not None and fit_cache_key is not None:
        scaling_for_key = compute_residual_scaling(rollouts,
                                                   residual_features,
                                                   config=config)
        # The settings are part of the key: the same program and data give
        # another fit under another trimming limit or belief. The deadline
        # is a clock time, not a setting.
        cache_key = (fit_cache_key, repr(replace(config, deadline=None)),
                     repr(belief_config),
                     _explainability_cache_key(physical_specs, rule_specs,
                                               rollouts, anchors,
                                               scaling_for_key,
                                               config.grid_seed_points),
                     tuple((f.name, f.init_value, f.lo, f.hi, f.scale)
                           for f in belief_free_specs),
                     tuple(sorted((cut_ranges or {}).items())))
        core = fit_cache.get(cache_key)
        if core is not None:
            logger.info("Rollout sysID: reusing the cached fit for this "
                        "artifact/data signature (no rollouts spent).")

    from_cache = core is not None
    if core is None:
        # One template world serves every fork wave of the fit.
        with fork_template(fit_env), reuse_replays(bool(
                CFG.code_sim_learning_reuse_replays),
                                                   record_physics=True):
            if config.corrected_fit:
                reason = why_not(fit_env, rules, rule_specs, belief_free_specs,
                                 belief_config.num_draws, config)
                if reason is None:
                    core = _compute_corrected_fit(
                        fit_env, rollouts, physical_specs, residual_features,
                        latent_init, anchors, rms_cache, config, belief_config,
                        fit_cache_key, cut_ranges)
                else:
                    logger.warning("Corrected fit: %s; the standard fit runs.",
                                   reason)
            if core is None:
                core = _compute_fit(fit_env, rollouts, physical_specs,
                                    residual_features, rules, rule_specs,
                                    latent_init, anchors, rms_cache, config,
                                    belief_config, belief_free_specs,
                                    fit_cache_key, cut_ranges)
        if fit_cache is not None and cache_key is not None:
            fit_cache[cache_key] = core

    fitted = dict(core.fit_result.point_estimate)
    report = copy.deepcopy(core.report)
    applied: Dict[str, float] = {}
    belief = getattr(core, "belief", None)
    if core.num_survivors > 0 and belief is not None:
        applied = {n: float(fitted[n]) for n in physical_names}
    elif core.num_survivors > 0:
        if report_adjuster is not None:
            report_adjuster(core.fit_result, report, core.sse_fn)
        applied = select_trustworthy_params(fitted,
                                            init_params,
                                            physical_names,
                                            report,
                                            anchors,
                                            held=held)
        _log_data_health(report, physical_specs)
    logger.info("Rollout sysID orchestration total: %d rollouts in %.1fs%s.",
                num_rollouts_run() - n0,
                time.monotonic() - t0,
                " (fit cache hit)" if from_cache else "")
    return SysIdOutcome(
        fit_result=core.fit_result,
        report=report,
        fitted=fitted,
        applied=applied,
        num_segments=len(rollouts),
        num_survivors=core.num_survivors,
        traj_rms=list(core.traj_rms),
        pre_sse=core.pre_sse,
        post_sse=core.post_sse,
        # getattr: a _FitComputation unpickled from a pre-field
        # checkpoint restores its saved __dict__ without the default.
        pre_sse_survivors=getattr(core, "pre_sse_survivors", float("nan")),
        hull_candidates=list(core.hull_candidates),
        from_cache=from_cache,
        evidence=getattr(core, "evidence", None),
        belief=belief,
        cut_ranges=list(getattr(core, "cut_ranges", [])))


def _log_data_health(report: Dict[str, Dict[str, Any]],
                     physical_specs: Sequence[ParamSpec]) -> None:
    """Warn when candidate fits disagree far beyond the posterior width.

    The disagreement hull (per-segment fits recorded by the consistency
    loop, plus any cross-cycle candidates an adjuster appended) is the
    honest uncertainty of this fit. When its half-span dwarfs the
    reported posterior_std, the recordings prefer mutually-incompatible
    explanations - typically context-corrupted data (replans,
    reset-reconstruction deltas, warm-env micro-state) rather than a
    genuinely sharp posterior - and the point estimate should not be
    trusted to posterior_std precision. The margin sweep already covers
    the hull (see :func:`identifiability.physics_sigma_points`); this
    log line makes the condition visible to run audits.
    """
    spec_by_name = {s.name: s for s in physical_specs}
    for name, entry in report.items():
        spec = spec_by_name.get(name)
        cands = entry.get("candidate_values")
        if spec is None or not cands:
            continue
        width = float(entry.get("posterior_std", float("nan")))
        zs = [scalar_to_fit_space(spec, float(v)) for v in cands]
        half_span = (max(zs) - min(zs)) / 2.0
        if np.isfinite(width) and width > 0 and half_span > 2.0 * width:
            logger.warning(
                "Rollout sysID data-health: %s candidate fits span "
                "[%.4g, %.4g] (half-span %.3g in fit space vs "
                "posterior_std %.3g) - the recordings prefer "
                "mutually-incompatible explanations; the physics-margin "
                "sweep covers the whole hull.", name, min(cands), max(cands),
                half_span, width)


def _compute_fit(
    fit_env: Any,
    rollouts: List[RolloutTrajectory],
    physical_specs: Sequence[ParamSpec],
    residual_features: Dict[str, List[str]],
    rules: Sequence[Any],
    rule_specs: Sequence[ParamSpec],
    latent_init: Any,
    anchors: Dict[str, float],
    rms_cache: Optional[Dict[Tuple, Tuple[List[float], List[Dict[str,
                                                                 float]]]]],
    config: SysIdConfig,
    belief_config: Optional[BeliefConfig] = None,
    belief_free_specs: Sequence[ParamSpec] = (),
    model_tag: Any = None,
    cut_ranges: Optional[Dict[str, Range]] = None,
    scaling: Optional[ResidualScaling] = None,
    finish: Optional[
        Callable[[_FitComputation, List[RolloutTrajectory], float],
                 _FitComputation]] = None,
) -> _FitComputation:
    """The cacheable fit core: trim + fit + report on the survivors.

    ``scaling`` defaults to the rollouts' own. ``finish``, when given,
    completes the computation from it, the survivors and the fit's start
    time.

    ``model_tag`` (the fit cache key, e.g. the simulator version) keys
    the explainability verdicts in ``rms_cache`` too.
    """
    fit_t0 = time.monotonic()
    physical_names = [s.name for s in physical_specs]
    init_params = {
        s.name: s.init_value
        for s in list(physical_specs) + list(rule_specs)
    }
    # One scaling object per fit: every SSE/RMS below must share it or
    # their values are incomparable.
    if scaling is None:
        scaling = compute_residual_scaling(rollouts,
                                           residual_features,
                                           config=config)
    pre_sse = compute_rollout_sse(fit_env, rollouts, init_params,
                                  residual_features, physical_names, rules,
                                  latent_init, scaling)
    logger.info("Rollout sysID - pre-SSE: %.6f", pre_sse)
    result, survivors, rms, hull_candidates = fit_params_rollout_trimmed(
        fit_env,
        rollouts,
        physical_specs,
        residual_features,
        rules=rules,
        rule_specs=rule_specs,
        latent_init=latent_init,
        scaling=scaling,
        anchors=anchors,
        rms_cache=rms_cache,
        config=config,
        rms_cache_tag=model_tag)
    if not survivors:
        # NO fit ran (result is pinned at the declared inits). The
        # report and applied set stay empty so nothing computed on zero
        # surviving data can leak to the planner (chaos makes any
        # identifiability probe report "identified" for everything).
        return _FitComputation(fit_result=result,
                               report={},
                               num_survivors=0,
                               traj_rms=list(rms),
                               pre_sse=pre_sse,
                               post_sse=float("nan"))
    # Post-SSE and the identifiability report are computed on the
    # SURVIVING trajectories: a trimmed (unexplainable) recording would
    # otherwise re-poison the verdicts with its noise.
    fitted = result.point_estimate
    post_sse = compute_rollout_sse(fit_env, survivors, fitted,
                                   residual_features, physical_names, rules,
                                   latent_init, scaling)
    logger.info("Rollout sysID - post-SSE: %.6f", post_sse)
    # Init-params SSE on the SAME survivor set: the only baseline a
    # "reduction from the fit" claim may be measured against (see
    # SysIdOutcome.pre_sse_survivors). Costs len(survivors) extra
    # rollouts once per uncached fit; skipped when nothing was trimmed.
    if len(survivors) == len(rollouts):
        pre_sse_survivors = pre_sse
    else:
        pre_sse_survivors = compute_rollout_sse(fit_env, survivors,
                                                init_params, residual_features,
                                                physical_names, rules,
                                                latent_init, scaling)
        logger.info("Rollout sysID - pre-SSE on the %d survivors: %.6f",
                    len(survivors), pre_sse_survivors)

    def rollout_sse_fn(params: Dict[str, float]) -> float:
        return compute_rollout_sse(fit_env, survivors, params,
                                   residual_features, physical_names, rules,
                                   latent_init, scaling)

    all_specs = list(physical_specs) + list(rule_specs)
    report = identifiability_report(
        result,
        rollout_sse_fn,
        all_specs,
        num_explainable=len(survivors),
        min_posterior_width=(config.min_posterior_width),
        belief_interval=config.interval_belief,
        # The prior centres: the registry anchor where one is known,
        # else the declared init (what the fit's prior was centred on).
        anchors={s.name: anchors.get(s.name, s.init_value)
                 for s in all_specs})
    evidence: Optional[LaplaceEvidence] = None
    if config.fit_evidence:
        evidence = laplace_log_evidence(
            result, post_sse,
            {s.name: anchors.get(s.name, s.init_value)
             for s in all_specs}, all_specs)
        if evidence is not None:
            logger.info("Rollout sysID Laplace evidence: %s",
                        evidence.summary())
        else:
            logger.info("Rollout sysID Laplace evidence: unavailable (no "
                        "Jacobian at the MAP).")
    # The consistency loop's disagreement hull rides on the report so
    # every consumer of the fit (margin sweep, diagnostics, agents
    # reading sim.fit output) sees the same uncertainty evidence.
    for name in physical_names:
        vals = sorted({float(c[name])
                       for c in hull_candidates if name in c}
                      | {float(fitted[name])})
        if len(vals) > 1 and name in report:
            report[name]["candidate_values"] = vals
    belief: Optional[ParameterBelief] = None
    cut: List[CutRange] = []
    if belief_config is not None and belief_config.num_draws > 0:
        free_specs = list(belief_free_specs)
        now = time.monotonic()
        if free_specs and config.deadline is not None and \
                config.deadline - now < _FREE_LINE_TIME_SHARE * (now - fit_t0):
            logger.info(
                "Rollout sysID: the %d free parameters keep their priors; "
                "too little time is left before the fit's deadline to "
                "trace their lines.", len(free_specs))
            free_specs = []
        # The belief's lines move the free parameters too, so its replays
        # set them like the fitted ones.
        line_names = physical_names + [f.name for f in free_specs]

        def rollout_residuals_fn(params: Dict[str, float]) -> np.ndarray:
            return compute_rollout_residuals(fit_env, survivors, params,
                                             residual_features, line_names,
                                             rules, latent_init, scaling)

        def rollout_residuals_batch_fn(
                points: List[Dict[str, float]]) -> List[np.ndarray]:
            return rollout_residuals_by_point(fit_env, survivors, points,
                                              residual_features, line_names,
                                              rules, latent_init, scaling)

        belief_deadline: Optional[float] = None
        if config.deadline is not None:
            belief_deadline = config.deadline - _BELIEF_DEADLINE_MARGIN * (
                config.deadline - fit_t0)
        # pylint: disable-next=import-outside-toplevel
        from predicators.settings import CFG
        segments: Optional[Tuple[List[int], List[float]]] = None
        # Interval scoring scores each episode's events together, so its
        # residuals do not split by segment; without a declared noise
        # channel the objective adds an onset term only where a body moves,
        # so the terms a point scores depend on the point.
        if (CFG.belief_segment_temperature and not config.score_observed_only
                and config.observation_noise is not None):
            # How many residuals each surviving segment contributes (the
            # same at every point) and the SSE its declared noise alone
            # leaves: the belief then sets a temperature per segment.
            point = {
                **result.point_estimate,
                **{f.name: float(f.init_value)
                   for f in free_specs}
            }
            terms = trajectory_terms_by_point(fit_env, survivors, [point],
                                              residual_features, line_names,
                                              rules, latent_init, scaling)[0]
            segments = ([int(np.asarray(t).size) for t in terms], [
                expected_noise_sse([segment], residual_features, scaling,
                                   config) for segment in survivors
            ])
        belief = _build_belief(result, all_specs, anchors,
                               rollout_residuals_fn, belief_config,
                               len(survivors), rollout_residuals_batch_fn,
                               free_specs, belief_deadline, segments)
        if cut_ranges:

            def segment_sses(points: List[Dict[str, float]]) -> np.ndarray:
                """Per point, each surviving segment's SSE."""
                if segments is None:
                    return np.array([[float(np.dot(
                        r, r))] for r in rollout_residuals_batch_fn(points)])
                return np.array(
                    [[float(np.dot(t, t)) for t in terms]
                     for terms in trajectory_terms_by_point(
                         fit_env, survivors, points, residual_features,
                         line_names, rules, latent_init, scaling)])

            cut = _judge_cut_ranges(result, belief, all_specs, cut_ranges,
                                    segment_sses)
    core = _FitComputation(fit_result=result,
                           report=report,
                           num_survivors=len(survivors),
                           traj_rms=list(rms),
                           hull_candidates=list(hull_candidates),
                           pre_sse=pre_sse,
                           post_sse=post_sse,
                           pre_sse_survivors=pre_sse_survivors,
                           evidence=evidence,
                           sse_fn=rollout_sse_fn,
                           belief=belief,
                           cut_ranges=cut)
    return core if finish is None else finish(core, survivors, fit_t0)


def _compute_corrected_fit(
        fit_env: Any, rollouts: List[RolloutTrajectory],
        physical_specs: Sequence[ParamSpec],
        residual_features: Dict[str, List[str]], latent_init: Any,
        anchors: Dict[str, float],
        rms_cache: Optional[Dict[Tuple, Tuple[List[float],
                                              List[Dict[str, float]]]]],
        config: SysIdConfig, belief_config: BeliefConfig, model_tag: Any,
        cut_ranges: Optional[Dict[str, Range]]) -> Optional[_FitComputation]:
    """The fit core of :mod:`.corrected_fit`: :func:`_compute_fit`'s search
    over the motion's parameters on the corrected replays, then the joint
    draws; None when there is no motion to fit."""
    # pylint: disable-next=import-outside-toplevel
    from predicators.settings import CFG
    num_draws = belief_config.num_draws
    seed = corrected_seed(CFG.seed, [s.name for s in physical_specs],
                          len(rollouts))
    # The residuals' units are the standard fit's: the recordings' own.
    scaling = compute_residual_scaling(rollouts,
                                       residual_features,
                                       config=config)
    inputs = corrected_inputs(fit_env, rollouts, physical_specs, anchors,
                              residual_features, latent_init, num_draws, seed,
                              config)
    if inputs is None:
        return None
    motion_names = [s.name for s in inputs.motion]

    def finish(core: _FitComputation, survivors: List[RolloutTrajectory],
               fit_t0: float) -> _FitComputation:
        deadline: Optional[float] = None
        if config.deadline is not None:
            deadline = config.deadline - _BELIEF_DEADLINE_MARGIN * (
                config.deadline - fit_t0)

        def residuals(points: List[Dict[str, float]]) -> List[np.ndarray]:
            return rollout_residuals_by_point(fit_env, survivors, points,
                                              inputs.scored, motion_names, (),
                                              latent_init, scaling, config)

        def line_belief() -> ParameterBelief:
            return _build_belief(core.fit_result,
                                 inputs.motion,
                                 anchors,
                                 lambda point: residuals([point])[0],
                                 belief_config,
                                 len(survivors),
                                 residuals,
                                 deadline=deadline)

        done = finish_corrected_fit(fit_env, inputs, physical_specs, anchors,
                                    core.fit_result, core.post_sse, survivors,
                                    latent_init, scaling, line_belief,
                                    num_draws, seed, config, deadline)
        report = identifiability_report(
            done.result,
            None,
            physical_specs,
            num_explainable=len(survivors),
            min_posterior_width=config.min_posterior_width,
            belief_interval=config.interval_belief,
            anchors={
                s.name: anchors.get(s.name, s.init_value)
                for s in physical_specs
            })
        for name, entry in core.report.items():
            if "candidate_values" in entry:
                report[name]["candidate_values"] = entry["candidate_values"]

        def segment_sses(points: List[Dict[str, float]]) -> np.ndarray:
            """Per point, the surviving segments' SSE together."""
            return np.array([[float(np.dot(r, r))] for r in residuals(points)])

        # A range cut from a switch parameter is not judged: the motion's
        # replays follow the recorded switches whatever its value.
        widest = {
            name: wide
            for name, wide in (cut_ranges or {}).items()
            if name in motion_names
        }
        cut = (_judge_cut_ranges(done.result, done.belief, physical_specs,
                                 widest, segment_sses) if widest else [])
        return replace(
            core,
            fit_result=done.result,
            report=report,
            post_sse=done.post_sse,
            # The probe of this objective needs its handling.
            sse_fn=None,
            belief=done.belief,
            cut_ranges=cut)

    with handled_replays(inputs.handling):
        core = _compute_fit(fit_env,
                            inputs.trajectories,
                            inputs.motion,
                            inputs.scored, (), (),
                            latent_init,
                            anchors,
                            rms_cache,
                            config,
                            model_tag=(model_tag, inputs.handling,
                                       repr(inputs.scored)),
                            scaling=scaling,
                            finish=finish)
    if core.num_survivors == 0:
        core = replace(core,
                       fit_result=replace(
                           _init_point_fit_result(physical_specs,
                                                  DEFAULT_NOISE_SIGMA),
                           departures=core.fit_result.departures))
    return core


def _prior_widths_for(all_specs: Sequence[ParamSpec],
                      centers: Dict[str, float]) -> np.ndarray:
    """The fit's Gaussian prior widths (fit space), centred on ``centers``."""
    center_specs = [
        ParamSpec(s.name,
                  float(centers[s.name]),
                  lo=s.lo,
                  hi=s.hi,
                  scale=s.scale,
                  discrete=s.discrete) for s in all_specs
    ]
    return np.asarray(prior_widths(center_specs, _ROLLOUT_PRIOR_SIGMA_SCALE),
                      dtype=float)


def prior_parameter_belief(all_specs: Sequence[ParamSpec],
                           anchors: Dict[str, float], config: BeliefConfig,
                           seed: int) -> ParameterBelief:
    """``q(theta)`` before any fit of the current program: the fit's prior.

    The same Gaussian prior a rollout fit would fold in (centred on each
    parameter's anchor, else its declared init, with the fit's widths),
    restricted to the declared bounds. A program without parameters gets
    an empty belief whose draws are empty dicts.
    """
    centers = {s.name: anchors.get(s.name, s.init_value) for s in all_specs}
    sigmas = _prior_widths_for(all_specs, centers)
    return prior_belief(list(all_specs),
                        centers,
                        {s.name: float(w)
                         for s, w in zip(all_specs, sigmas)},
                        config=config,
                        seed=seed)


def _build_belief(
    result: FitResult,
    all_specs: Sequence[ParamSpec],
    anchors: Dict[str, float],
    residuals_fn: Callable[[Dict[str, float]], np.ndarray],
    belief_config: BeliefConfig,
    num_survivors: int,
    batch_residuals_fn: Optional[Callable[[List[Dict[str, float]]],
                                          List[np.ndarray]]] = None,
    free_specs: Sequence[ParamSpec] = (),
    deadline: Optional[float] = None,
    segments: Optional[Tuple[List[int],
                             List[float]]] = None) -> ParameterBelief:
    """The parameter factor around ``result``'s MAP, under its own prior.

    The prior is the one the fit folded in: centred on each parameter's
    anchor (else its declared init) with the fit's widths, recomputed
    the same way when the result does not carry them. Draws are seeded
    by the global seed and the fit's identity, so a cached fit reuses
    its draws. When the fit measured its misfit (the global multi-start
    did), every basin's factor counts it as one persistent error, the
    same scale that weighs the basins.

    ``free_specs`` (see ``run_rollout_sysid``'s ``belief_free_specs``)
    sit at their ``init_value`` in every basin's point, under the prior
    ``prior_parameter_belief`` gives an unfitted parameter, and get
    lines like the fitted parameters. ``deadline`` (``time.monotonic()``)
    stops the lines' tracing (see :func:`build_parameter_belief`).
    """
    # pylint: disable-next=import-outside-toplevel
    from predicators.settings import CFG
    centers = {s.name: anchors.get(s.name, s.init_value) for s in all_specs}
    sigmas = result.prior_sigma
    if sigmas is None or len(sigmas) != len(all_specs):
        sigmas = _prior_widths_for(all_specs, centers)
    fitted = result.point_estimate
    free = {f.name: float(f.init_value) for f in free_specs}
    prior_centers = {
        s.name: scalar_to_fit_space(s, float(centers[s.name]))
        for s in all_specs
    }
    prior_centers.update(
        {f.name: scalar_to_fit_space(f, free[f.name])
         for f in free_specs})
    prior_sigmas = {
        s.name: float(sigma)
        for s, sigma in zip(all_specs, sigmas)
    }
    prior_sigmas.update({
        f.name: float(sigma)
        for f, sigma in zip(free_specs, _prior_widths_for(free_specs, free))
    })

    def around(point: Dict[str, float], config: BeliefConfig,
               *seed_parts: Any) -> ParameterBelief:
        return build_parameter_belief(
            list(all_specs) + list(free_specs), {
                **point,
                **free
            },
            residuals_fn,
            noise_sigma=float(result.noise_sigma or DEFAULT_NOISE_SIGMA),
            prior_centers=prior_centers,
            prior_sigmas=prior_sigmas,
            config=config,
            seed=stable_seed(CFG.seed, sorted(point.items()), num_survivors,
                             *seed_parts),
            batch_residuals=batch_residuals_fn,
            misfit=float(result.misfit or 0.0),
            noise_sse=float(result.noise_sse or 0.0),
            free_names=free,
            deadline=deadline,
            segment_sizes=segments[0] if segments else (),
            segment_noise_sse=segments[1] if segments else ())

    basins = list(result.basins or [])
    if len(basins) <= 1:
        return around(fitted, belief_config)
    weights = [weight for _point, _sse, weight in basins]
    shares = _draw_shares(belief_config.num_draws, weights)
    # Best basin first; no basin starts that, by the longest one so far,
    # would end after the deadline: a basin left untraced is left out,
    # while one traced past the deadline would cost the whole fit.
    parts: List[ParameterBelief] = []
    longest = 0.0
    for index, ((point, _sse, _weight),
                share) in enumerate(zip(basins, shares)):
        if parts and deadline is not None and \
                time.monotonic() + longest > deadline:
            break
        start = time.monotonic()
        parts.append(
            around(point, replace(belief_config, num_draws=share), index))
        longest = max(longest, time.monotonic() - start)
    untraced = len(basins) - len(parts)
    if untraced:
        logger.warning(
            "Rollout sysID: the fit's deadline left %d of %d basins "
            "untraced; the belief mixes the %d traced.", untraced, len(basins),
            len(parts))
        weights = weights[:len(parts)]
        rng = np.random.default_rng(
            stable_seed(CFG.seed, sorted(fitted.items()), num_survivors,
                        "traced basins", len(parts)))
        parts = [
            redrawn(part, share, rng) for part, share in zip(
                parts, _draw_shares(belief_config.num_draws, weights))
        ]
    mixed = mix_beliefs(parts, weights)
    return replace(mixed, untraced_basins=untraced) if untraced else mixed


def _judge_cut_ranges(
    result: FitResult, belief: ParameterBelief, all_specs: Sequence[ParamSpec],
    cut_ranges: Dict[str,
                     Range], segment_sses: Callable[[List[Dict[str, float]]],
                                                    np.ndarray]
) -> List[CutRange]:
    """What the recordings say of the values taken out of the declared ranges
    (``cut_ranges``), around each basin the belief holds and at that basin's
    temperatures."""
    sigma2 = float(result.noise_sigma or DEFAULT_NOISE_SIGMA)**2

    def drops_around(point: Dict[str, float],
                     part: ParameterBelief) -> DropsFn:

        def drops(points: List[Dict[str, float]]) -> np.ndarray:
            sses = segment_sses([point] + points)
            temperatures = np.asarray(part.segment_temperatures
                                      or [part.noise_scale])
            if temperatures.size != sses.shape[1]:
                temperatures = np.array([part.noise_scale])
            return np.sum((sses[1:] - sses[0]) / (2.0 * temperatures * sigma2),
                          axis=1)

        return drops

    parts = belief.components or [belief]
    return judge_cut_values(
        all_specs, cut_ranges,
        [(dict(part.map_estimate), drops_around(dict(part.map_estimate), part))
         for part in parts])


def _draw_shares(total: int, weights: Sequence[float]) -> List[int]:
    """``total`` draws split in proportion to ``weights`` (largest remainder),
    at least one each when there are enough."""
    raw = np.asarray(weights, dtype=float) / float(np.sum(weights)) * total
    shares = np.floor(raw).astype(int)
    if total >= len(shares):
        shares = np.maximum(shares, 1)
    while int(shares.sum()) > total:
        shares[int(np.argmax(shares))] -= 1
    for index in np.argsort(-(raw - np.floor(raw)), kind="stable"):
        if int(shares.sum()) >= total:
            break
        shares[int(index)] += 1
    return [int(s) for s in shares]
