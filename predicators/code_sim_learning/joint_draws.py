"""Draws of all of a fit's parameters together.

The parameter belief of :mod:`.parameter_belief` traces one line per parameter
through the best point and multiplies them. When parameters trade off against
each other (a stronger push against more friction) that product holds pairs the
recordings exclude and misses pairs they allow. Here whole parameter sets are
scored instead:

1. Bells around each end of the search, shaped by the replays' slopes there,
   propose sets. Every set is weighed by its own replay error and the prior,
   and the next round's bell follows the weighted sets.
2. A group of walkers, picked by weight, then moves by differences between its
   members (differential-evolution Markov chain), each move accepted by the
   posterior. The group follows whatever ridge the bells only approximated.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from predicators.code_sim_learning.fit_space import ParamSpec, \
    from_fit_space, param_bounds, to_fit_space

logger = logging.getLogger(__name__)

Point = Dict[str, float]
# Per point, its replays' residuals.
ResidualsByPoint = Callable[[List[Point]], List[np.ndarray]]
# Per point, their squared sum.
SseByPoint = Callable[[List[Point]], Sequence[float]]
# A bell: its centre and covariance.
_Bell = Tuple[np.ndarray, np.ndarray]

# The step of a slope, as a share of the box.
_SLOPE_STEP = 0.02
# Degrees of freedom of the bells' tails, and how much wider than the local
# posterior they are.
_TAIL = 5.0
_WIDEN = 1.5
# The least width of a bell and the jitter of a walker's move, as shares of
# the box.
_FLOOR = 1e-3
_JITTER = 0.01
# The share of later rounds drawn from the first bells.
_FIRST_BELLS = 0.25
# The parameters of a candidate that may be folded back into the box.
_MAX_FOLDS = 3
# The walkers are picked by weights softened until this many sets count.
_WALKERS_FROM = 20
# How often a walker tries the whole difference of two others, which takes it
# from one basin to another.
_WHOLE_JUMP = 0.15
# A round starts only when one this much longer than the longest so far would
# end by the deadline.
_ROUND_MARGIN = 1.2


@dataclass(frozen=True)
class WalkConfig:
    """How many sets the draws score."""
    size: int = 32
    rounds: int = 4
    walk: int = 6


@dataclass(frozen=True)
class JointDraws:
    """The walkers' parameter sets, and the best of all sets scored."""
    points: List[Point]
    best: Point
    best_sse: float
    evaluations: int
    # Whether the deadline stopped the walk early.
    cut_short: bool


def parameter_values(specs: Sequence[ParamSpec], row: np.ndarray) -> Point:
    """The values of a fit-space row; a discrete parameter's is rounded."""
    lo, hi = param_bounds(list(specs))
    values = np.asarray(from_fit_space(list(specs), row), dtype=float)
    return {
        s.name: float(np.clip(np.round(v), l, h) if s.discrete else v)
        for s, v, l, h in zip(specs, values, lo, hi)
    }


def softened(log_weights: np.ndarray, count: float) -> np.ndarray:
    """Normalized weights, raised to the largest power up to 1 that leaves at
    least ``count`` of them counting (the inverse of their squared sum)."""
    power = 1.0
    while True:
        weights = np.exp(power * (log_weights - log_weights.max()))
        weights /= weights.sum()
        if 1.0 / float(np.sum(weights**2)) >= count or power < 1e-4:
            return weights
        power *= 0.85


def _log_bell(rows: np.ndarray, bell: _Bell) -> np.ndarray:
    """The log density of ``bell`` at ``rows``, up to a constant."""
    center, cov = bell
    gap = rows - center
    squares = np.einsum("ij,jk,ik->i", gap, np.linalg.inv(cov), gap)
    return (-(_TAIL + center.size) / 2.0 * np.log1p(squares / _TAIL) -
            0.5 * np.linalg.slogdet(cov)[1])


def _log_mean(logs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The log of the weighted sum of ``exp(logs)`` over the first axis."""
    top = logs.max(axis=0)
    return top + np.log(np.einsum("i,ij->j", weights, np.exp(logs - top)))


class _Mixture:
    """Bells with their shares."""

    def __init__(self, bells: List[_Bell], shares: List[float]) -> None:
        self._bells, self._shares = bells, np.asarray(shares, dtype=float)
        self._roots = [np.linalg.cholesky(cov) for _, cov in bells]

    def log_density(self, rows: np.ndarray) -> np.ndarray:
        """The log density at ``rows``, up to a constant."""
        return _log_mean(np.stack([_log_bell(rows, b) for b in self._bells]),
                         self._shares)

    def sample(self, rng: np.random.Generator, size: int, lo: np.ndarray,
               hi: np.ndarray) -> np.ndarray:
        """``size`` rows in the box; one that leaves it through a few sides is
        folded back, so a corner keeps its chance."""
        rows: List[np.ndarray] = []
        while len(rows) < size:
            k = int(rng.choice(len(self._bells), p=self._shares))
            tail = np.sqrt(rng.chisquare(_TAIL) / _TAIL)
            row = (self._bells[k][0] +
                   self._roots[k] @ (rng.standard_normal(lo.size) / tail))
            outside = (row < lo) | (row > hi)
            if outside.sum() > _MAX_FOLDS:
                continue
            row = _folded(row, lo, hi)
            if ((row >= lo) & (row <= hi)).all():
                rows.append(row)
        return np.array(rows)


def _folded(rows: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    rows = np.where(rows < lo, 2 * lo - rows, rows)
    return np.where(rows > hi, 2 * hi - rows, rows)


def draw_jointly(specs: Sequence[ParamSpec],
                 box: Tuple[np.ndarray, np.ndarray],
                 prior: Tuple[np.ndarray, np.ndarray],
                 ends: Sequence[Point],
                 residuals: ResidualsByPoint,
                 sses: SseByPoint,
                 misfit: float,
                 num_walkers: int,
                 seed: int,
                 config: WalkConfig = WalkConfig(),
                 deadline: Optional[float] = None) -> Optional[JointDraws]:
    """Draw ``num_walkers`` parameter sets from the posterior ``exp(-SSE / (2
    misfit))`` times the Gaussian ``prior`` (centre, widths) in ``box``.

    ``box`` and ``prior`` are in fit space; ``ends`` are the search's
    ends, the best first. No round starts that would end after
    ``deadline`` (``time.monotonic()``), judged by the longest so far.
    None when that leaves too few sets to pick the walkers from.
    """
    lo, hi = box
    center, sigma = prior
    n, width = len(specs), hi - lo
    rng = np.random.default_rng([seed, 7])
    longest = 0.0

    def timed(score: Callable[[List[Point]], Sequence], rows: np.ndarray,
              share: float) -> Sequence:
        """Score ``rows``; ``share`` is a round's size over theirs."""
        nonlocal longest
        start = time.monotonic()
        out = score([parameter_values(specs, row) for row in rows])
        longest = max(longest, share * (time.monotonic() - start))
        return out

    def allows_round() -> bool:
        return (deadline is None
                or time.monotonic() + _ROUND_MARGIN * longest <= deadline)

    def log_prior(rows: np.ndarray) -> np.ndarray:
        return -0.5 * np.sum(((rows - center) / sigma)**2, axis=1)

    # The ends' slopes.
    starts = [
        np.clip(to_fit_space(list(specs), [end[s.name]
                                           for s in specs]), lo, hi)
        for end in ends
    ]
    stencil: List[np.ndarray] = []
    for start in starts:
        steps = _SLOPE_STEP * np.diag(width)
        moved = np.clip(np.stack([start + steps, start - steps], 1), lo, hi)
        stencil.extend([start, *moved.reshape(-1, n)])
    if not allows_round():
        return None
    at = [
        np.asarray(r, dtype=float)
        for r in timed(residuals, np.array(stencil), config.size /
                       len(stencil))
    ]
    bells: List[_Bell] = []
    end_sses = []
    stride = 2 * n + 1
    for e, start in enumerate(starts):
        first = e * stride
        slopes = []
        for i in range(n):
            up, down = first + 1 + 2 * i, first + 2 + 2 * i
            step = max(stencil[up][i] - stencil[down][i], 1e-12)
            slopes.append((at[up] - at[down]) / step)
        jac = np.stack(slopes, 1)
        cov = np.linalg.inv(jac.T @ jac / misfit +
                            np.diag(1.0 / sigma**2 + 12.0 / width**2))
        bells.append((start, _WIDEN**2 * cov + np.diag((_FLOOR * width)**2)))
        end_sses.append(float(np.dot(at[first], at[first])))

    # Rounds of whole sets.
    rows, scores = np.zeros((0, n)), np.zeros(0)
    log_weights = np.zeros(0)
    mixtures = [_Mixture(bells, [1.0 / len(bells)] * len(bells))]
    cut_short = False
    for _ in range(config.rounds):
        if not allows_round():
            cut_short = True
            break
        new = mixtures[-1].sample(rng, config.size, lo, hi)
        scores = np.concatenate([scores, timed(sses, new, 1.0)])
        rows = np.vstack([rows, new])
        # Each set is weighed over all rounds' mixtures together.
        proposed = _log_mean(np.stack([m.log_density(rows) for m in mixtures]),
                             np.full(len(mixtures), 1.0 / len(mixtures)))
        log_weights = (-scores / (2.0 * misfit) + log_prior(rows) - proposed)
        # The next bell follows the sets so far, their weights softened until
        # they can set its shape.
        weights = softened(log_weights, max(n + 2, len(rows) // 8))
        mean = weights @ rows
        cov = (rows - mean).T @ ((rows - mean) * weights[:, None])
        shrink = 0.3 * min(1.0, 4.0 * n / len(rows))
        cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov))
        mixtures.append(
            _Mixture(
                [*bells, (mean, 1.3 * cov + np.diag((_FLOOR * width)**2))],
                [_FIRST_BELLS / len(bells)] * len(bells) + [1 - _FIRST_BELLS]))
    if len(rows) < num_walkers:
        return None

    # The walk.
    weights = np.maximum(softened(log_weights, _WALKERS_FROM), 1e-9)
    picked = rng.choice(len(rows),
                        num_walkers,
                        replace=False,
                        p=weights / weights.sum())
    walkers, errors = rows[picked].copy(), scores[picked].copy()

    def log_posterior(at_rows: np.ndarray, at_sses: np.ndarray) -> np.ndarray:
        return -at_sses / (2.0 * misfit) + log_prior(at_rows)

    seen = [(rows, scores), (np.array(starts), np.array(end_sses))]
    now, accepted = log_posterior(walkers, errors), 0
    for _ in range(config.walk):
        if not allows_round():
            cut_short = True
            break
        pairs = np.array([
            rng.choice([j for j in range(num_walkers) if j != i],
                       2,
                       replace=False) for i in range(num_walkers)
        ])
        reach = np.where(
            rng.random(num_walkers) < _WHOLE_JUMP, 1.0,
            2.38 / np.sqrt(2.0 * n) * rng.uniform(0.5, 1.2, num_walkers))
        tried = walkers + reach[:, None] * (walkers[pairs[:, 0]] -
                                            walkers[pairs[:, 1]])
        tried += _JITTER * width * rng.standard_normal(tried.shape)
        tried = np.clip(_folded(tried, lo, hi), lo, hi)
        tried_sses = np.asarray(timed(sses, tried, config.size / num_walkers),
                                dtype=float)
        then = log_posterior(tried, tried_sses)
        seen.append((tried, tried_sses))
        ok = np.log(rng.random(num_walkers)) < then - now
        walkers[ok], errors[ok], now[ok] = tried[ok], tried_sses[ok], then[ok]
        accepted += int(ok.sum())
    all_rows = np.vstack([r for r, _ in seen])
    all_sses = np.concatenate([s for _, s in seen])
    top = int(np.argmax(log_posterior(all_rows, all_sses)))
    evaluations = len(all_rows) + len(stencil) - len(starts)
    logger.info(
        "Joint draws: %d walkers over %d parameters from %d parameter sets "
        "(%d moves accepted; SSE %.4g at the best set, %.4g at the walkers' "
        "median, %.4g at the search's end)%s.", num_walkers, n, evaluations,
        accepted, all_sses[top], float(np.median(errors)), end_sses[0],
        "; the deadline stopped it early" if cut_short else "")
    order = rng.permutation(num_walkers)
    return JointDraws([parameter_values(specs, walkers[i]) for i in order],
                      parameter_values(specs, all_rows[top]),
                      float(all_sses[top]), evaluations, cut_short)
