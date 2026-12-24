"""The corrected fit (``code_sim_learning_corrected_fit``).

The standard fit scores a free-running replay against every reading. Two kinds
of its error come from the recording's side: a start that the observation noise
left inside or above its support, and a switch that closes a step early or late
in the replay. The parameters of the motion bend to both. The corrected fit

1. settles the starts, within the noise (:mod:`.settled_starts`);
2. replays the motion with the recorded switches, and fits the parameters that
   only decide when a switch changes to those changes (:mod:`.switch_fit`);
3. searches the motion's parameters as the standard fit does;
4. draws the belief as whole parameter sets (:mod:`.joint_draws`).

Only the fit's own replays are handled this way. A rehearsal runs the agent's
model as it is, its own switch rule included, at the fitted values.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from predicators.code_sim_learning.config import DEFAULT_NOISE_SIGMA, \
    SysIdConfig
from predicators.code_sim_learning.fit_space import FitResult, ParamSpec, \
    from_fit_space
from predicators.code_sim_learning.joint_draws import JointDraws, WalkConfig, \
    draw_jointly
from predicators.code_sim_learning.parameter_belief import ParameterBelief, \
    joint_belief, stable_seed
from predicators.code_sim_learning.physical_sysid import \
    _ROLLOUT_PRIOR_SIGMA_SCALE, _prior_center_and_widths, _search_box
from predicators.code_sim_learning.replay_handling import ReplayHandling, \
    handled_replays
from predicators.code_sim_learning.rollout_env import RolloutTrajectory
from predicators.code_sim_learning.rollout_objective import \
    rollout_residuals_by_point, rollout_sse_by_point
from predicators.code_sim_learning.settled_starts import settled_starts
from predicators.code_sim_learning.switch_fit import Features, Point, \
    SwitchFit, SwitchRoles, fit_switches, switch_roles
from predicators.code_sim_learning.trajectory_prep import ResidualScaling

logger = logging.getLogger(__name__)

# The walkers of the joint draws, at least; a fresh draw of the belief is one
# of them.
_MIN_WALKERS = 32
# How many parameter sets the joint draws score.
_WALK = WalkConfig()
# The least misfit, as a share of the best fit's SSE, when the search did not
# measure one.
_MISFIT_SHARE = 0.25


@dataclass(frozen=True)
class CorrectedInputs:
    """What the motion's search runs on."""
    trajectories: List[RolloutTrajectory]
    handling: ReplayHandling
    # What the motion is scored on, by type.
    scored: Features
    # The motion's parameters, and the switches' with their fit.
    motion: List[ParamSpec]
    switch_specs: List[ParamSpec]
    switches: Optional[SwitchFit]


def why_not(fit_env: Any, rules: Sequence[Any],
            rule_specs: Sequence[ParamSpec], free_specs: Sequence[ParamSpec],
            num_draws: int, config: SysIdConfig) -> Optional[str]:
    """Why the corrected fit does not apply, or None when it does."""
    if config.observation_noise is None:
        return "no observation noise is declared"
    if rules or rule_specs:
        return "the model has rules"
    if free_specs:
        return "the belief traces parameters the fit holds"
    if config.score_observed_only:
        return "the fit scores observed intervals"
    if not callable(fit_env):
        return "the fit has no factory of fresh worlds"
    if num_draws <= 0:
        return "no belief is drawn"
    return None


def num_walkers(num_draws: int) -> int:
    """How many parameter sets back ``num_draws`` draws."""
    return max(_MIN_WALKERS, num_draws)


def _box_and_prior(
    specs: Sequence[ParamSpec], anchors: Dict[str, float]
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """The finite box and the Gaussian prior (centre, widths), in fit space."""
    center, sigma = _prior_center_and_widths(specs, anchors,
                                             _ROLLOUT_PRIOR_SIGMA_SCALE)
    return _search_box(specs, center, sigma), (center, sigma)


def corrected_inputs(factory: Any, trajectories: List[RolloutTrajectory],
                     specs: Sequence[ParamSpec], anchors: Dict[str, float],
                     features: Features, latent_init: Any, num_draws: int,
                     seed: int,
                     config: SysIdConfig) -> Optional[CorrectedInputs]:
    """Settle the starts, tell the switches from the motion and fit them; None
    when nothing is left for the motion's search."""
    assert config.observation_noise is not None
    settled = settled_starts(factory, trajectories, config.observation_noise)
    base = {s.name: float(s.init_value) for s in specs}
    (lo, hi), _ = _box_and_prior(specs, anchors)
    ends = []
    for i, spec in enumerate(specs):
        for bound in (lo[i], hi[i]):
            value = float(from_fit_space([spec], np.array([bound]))[0])
            ends.append({**base, spec.name: value})
    with handled_replays(ReplayHandling(settled=True)):
        roles: SwitchRoles = switch_roles(factory, settled, specs, ends, base,
                                          features, latent_init, config)
        kept = [i for i, s in enumerate(specs) if s.name in roles.switches]
        switch_specs = [specs[i] for i in kept]
        motion = [s for s in specs if s.name not in roles.switches]
        if not motion or not roles.scored:
            logger.warning("Corrected fit: no parameter or no reading of the "
                           "motion is left; the standard fit runs.")
            return None
        switches: Optional[SwitchFit] = None
        if switch_specs:
            switches = fit_switches(factory, settled, switch_specs,
                                    (lo[kept], hi[kept]), base,
                                    roles.readings, latent_init, config,
                                    num_walkers(num_draws), seed)
    held = tuple(sorted(switches.best.items())) if switches else ()
    logger.info(
        "Corrected fit: %d of %d starts settled; replays follow %s; switch "
        "parameters %s; the motion's %s are scored on %s.",
        sum(new[0][0] is not old[0][0]
            for new, old in zip(settled, trajectories)), len(settled),
        list(roles.follow), [s.name for s in switch_specs],
        [s.name for s in motion], roles.scored)
    return CorrectedInputs(
        settled, ReplayHandling(settled=True, follow=roles.follow, held=held),
        roles.scored, motion, switch_specs, switches)


@dataclass(frozen=True)
class CorrectedFit:
    """The corrected fit's result over all its parameters."""
    result: FitResult
    belief: ParameterBelief
    post_sse: float


def finish_corrected_fit(factory: Any, inputs: CorrectedInputs,
                         specs: Sequence[ParamSpec], anchors: Dict[str, float],
                         result: FitResult, post_sse: float,
                         survivors: List[RolloutTrajectory], latent_init: Any,
                         scaling: Optional[ResidualScaling], line_belief: Any,
                         num_draws: int, seed: int, config: SysIdConfig,
                         deadline: Optional[float]) -> CorrectedFit:
    """Draw the belief around the search's ``result`` and join the switches.

    Call it under ``inputs.handling``. ``line_belief()`` gives the
    standard belief over the motion's parameters, for a fit whose
    deadline leaves no time for the joint draws.
    """
    motion = inputs.motion
    names = [s.name for s in motion]
    point = result.point_estimate
    ends: List[Point] = [dict(p) for p, _sse, _w in result.basins or []]
    sigma2 = float(result.noise_sigma or DEFAULT_NOISE_SIGMA)**2
    noise_sse = float(result.noise_sse or 0.0)
    misfit = float(result.misfit
                   or max(post_sse - noise_sse, _MISFIT_SHARE * post_sse))
    misfit = max(misfit, sigma2)
    box, prior = _box_and_prior(motion, anchors)
    count = num_walkers(num_draws)

    def residuals(points: List[Point]) -> List[np.ndarray]:
        return rollout_residuals_by_point(factory, survivors, points,
                                          inputs.scored, names, (),
                                          latent_init, scaling, config)

    def sses(points: List[Point]) -> List[float]:
        return rollout_sse_by_point(factory, survivors, points, inputs.scored,
                                    names, (), latent_init, scaling, config)

    joint: Optional[JointDraws] = draw_jointly(motion,
                                               box,
                                               prior,
                                               ends or [point],
                                               residuals,
                                               sses,
                                               misfit,
                                               count,
                                               seed,
                                               config=_WALK,
                                               deadline=deadline)
    note = result.search_note
    evaluations = 0
    if joint is None:
        logger.warning("Corrected fit: the deadline leaves no time for the "
                       "joint draws; the belief traces lines.")
        rows = line_belief().sample(np.random.default_rng([seed, 13]), count)
        best = point
        cut = "The fit's time ran out before it drew parameter sets together."
    else:
        rows, best, post_sse = joint.points, joint.best, joint.best_sse
        evaluations = joint.evaluations
        cut = ("The fit's time ran out before its draws of the parameters "
               "had finished." if joint.cut_short else "")
    note = " ".join(part for part in (note, cut) if part)
    if inputs.switches is not None:
        rows = [{
            **row,
            **switch
        } for row, switch in zip(rows, inputs.switches.draws)]
        best = {**best, **inputs.switches.best}
    (lo, hi), (_, widths) = _box_and_prior(specs, anchors)
    samples = np.array([[row[s.name] for s in specs] for row in [best, *rows]])
    log_probs = np.full(len(samples), -1.0)
    log_probs[0] = 0.0
    belief = joint_belief(specs, (lo, hi),
                          best,
                          samples[1:],
                          num_draws,
                          noise_scale=max(1.0, misfit / sigma2),
                          misfit=misfit,
                          noise_sse=noise_sse,
                          evaluations=evaluations)
    # Sample 0 is the best set and the walkers follow, so the widths the
    # report reads are the belief's own.
    fitted = replace(result,
                     names=[s.name for s in specs],
                     samples=samples,
                     log_probs=log_probs,
                     jacobian=None,
                     prior_sigma=widths,
                     scales=[s.scale for s in specs],
                     basins=None,
                     search_note=note)
    return CorrectedFit(fitted, belief, post_sse)


def corrected_seed(seed: int, names: Sequence[str], num: int) -> int:
    """The seed of a corrected fit's own draws."""
    return stable_seed(seed, "corrected fit", tuple(names), num)
