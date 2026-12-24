"""Two-valued readings, and the parameters that decide when they change.

A switch reads on or off, exactly. Scored at every step beside the
motion, a replay whose switch closes a step early or late collects error
that has nothing to do with how anything moves, and the motion's
parameters bend to it. Here the two are told apart by what the replays
do (:func:`switch_roles`): which readings a replay can follow, and which
parameters act on the motion only by way of them. Those parameters are
then fitted to the times at which the readings change
(:func:`fit_switches`), with the model's own rule for the switch.
"""
from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from predicators.code_sim_learning.config import SysIdConfig
from predicators.code_sim_learning.fit_space import ParamSpec, from_fit_space
from predicators.code_sim_learning.replay_handling import ReplayHandling, \
    active_handling, handled_replays, write_recorded
from predicators.code_sim_learning.rollout_env import RolloutTrajectory, \
    dispose_env
from predicators.code_sim_learning.rollout_objective import \
    replayed_readings_by_point

logger = logging.getLogger(__name__)

Features = Dict[str, List[str]]
Point = Dict[str, float]

# The parameter sets tried for the switches, spread over their ranges.
_CANDIDATES = 64
# A replayed change counts for a recorded one within this many steps of it.
_EVENT_SPAN = 10
# How many more missed changes make a candidate exp(1) times less likely.
_EVENT_NAT = 0.5
# Fewer recorded changes than this do not tell candidates apart.
_MIN_EVENTS = 3


@dataclass(frozen=True)
class SwitchRoles:
    """What a fit follows, scores and leaves to the switches."""
    # The objects whose recorded readings the replays follow.
    follow: Tuple[str, ...] = ()
    # The two-valued readings that they carry, by type.
    readings: Features = field(default_factory=dict)
    # What the motion is scored on, by type.
    scored: Features = field(default_factory=dict)
    # The parameters that act only by way of the followed readings.
    switches: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SwitchFit:
    """The switch parameters' best values, and draws of them."""
    best: Point
    draws: List[Point]
    num_events: int


def _reports_as_written(factory: Any, trajectories: List[RolloutTrajectory],
                        name: str, feature: str) -> bool:
    """Whether the model reports both values of a two-valued reading back as
    the recording wrote them; the model is the agent's code, so one that fails
    to take them is not followed on this reading."""
    for on in (False, True):
        found = next(((states[0], state) for states, _ in trajectories
                      for state in states
                      for obj in state if obj.name == name and (
                          float(state.get(obj, feature)) > 0.5) == on), None)
        if found is None:
            continue
        env = factory()
        try:
            # pylint: disable=protected-access
            env._set_state(found[0])
            write_recorded(env, found[1], frozenset([name]))
            now = env._get_state()
            value = next(
                float(now.get(obj, feature)) for obj in now
                if obj.name == name)
        except Exception as e:  # pylint: disable=broad-except
            logger.info(
                "Corrected fit: the model does not take a recorded "
                "%s of %s: %r", feature, name, e)
            return False
        finally:
            dispose_env(env)
        if (value > 0.5) != on:
            return False
    return True


def switch_roles(factory: Any, trajectories: List[RolloutTrajectory],
                 specs: Sequence[ParamSpec], ends: Sequence[Point],
                 base: Point, features: Features, latent_init: Any,
                 config: SysIdConfig) -> SwitchRoles:
    """Tell the switches from the motion.

    ``ends`` holds two far points per parameter of ``specs``, each
    moving that parameter alone from ``base``. A parameter belongs to
    the switches when it changes some followed reading, and changes the
    scored motion in no recording in which it leaves the readings as
    they are.
    """
    noise = config.observation_noise
    assert noise is not None
    types = {
        obj.name: obj.type
        for states, _ in trajectories for obj in states[0]
    }
    by_type: Dict[str, List[str]] = {}
    for name, obj_type in types.items():
        by_type.setdefault(obj_type.name, []).append(name)
    sample = {obj_type.name: obj_type for obj_type in types.values()}

    def exact(type_name: str, feature: str) -> bool:
        return noise.feature_sigma(sample[type_name], feature) <= 0

    pairs: List[Tuple[str, str]] = []
    for name, obj_type in types.items():
        for feature in features.get(obj_type.name, []):
            if not exact(obj_type.name, feature):
                continue
            values = {
                round(float(state.get(obj, feature)), 6)
                for states, _ in trajectories for state in states
                for obj in state if obj.name == name
            }
            if values == {0.0, 1.0}:
                pairs.append((name, feature))
    followed = {
        pair
        for pair in pairs if _reports_as_written(factory, trajectories, *pair)
    }
    follow = {name for name, _ in followed}
    # A type's reading leaves the score only when no object of the type still
    # needs it there.
    readings = {
        (types[name].name, feature)
        for name, feature in followed
        if all((other, feature) in followed or (other, feature) not in pairs
               for other in by_type[types[name].name])
    }
    if not readings:
        return SwitchRoles(scored=features)
    # A followed object's other exact readings are the recording's too.
    unscored = set(readings)
    for type_name in {type_name for type_name, _ in readings}:
        if all(name in follow for name in by_type[type_name]):
            unscored |= {(type_name, feature)
                         for feature in features[type_name]
                         if exact(type_name, feature)}

    replay = functools.partial(replayed_readings_by_point,
                               factory,
                               trajectories, [base, *ends],
                               latent_init=latent_init,
                               config=config)
    settled = active_handling().settled
    with handled_replays(ReplayHandling(settled, tuple(sorted(follow)))):
        following = replay(residual_features=features)
    with handled_replays(ReplayHandling(settled)):
        own = replay(residual_features=_by_type(readings))

    def same(replays: List[Any],
             point: int,
             recording: int,
             columns: Optional[Set[Tuple[str, str]]] = None) -> bool:
        names, at_base = replays[0][recording]
        _, at_point = replays[point][recording]
        keep = [
            k for k, column in enumerate(names)
            if columns is None or column in columns
        ]
        return np.array_equal(at_base[:, keep, 0], at_point[:, keep, 0])

    motion = {(name, feature)
              for name, obj_type in types.items()
              for feature in features.get(obj_type.name, [])
              if (obj_type.name, feature) not in unscored}
    recordings = range(len(trajectories))
    switches = []
    for i, spec in enumerate(specs):
        two = (1 + 2 * i, 2 + 2 * i)
        moves_reading = any(not same(own, k, r) for k in two
                            for r in recordings)
        moves_motion = any(not same(following, k, r, motion)
                           and same(following, k, r, followed) for k in two
                           for r in recordings)
        if moves_reading and not moves_motion:
            switches.append(spec.name)
    # A two-valued reading that no motion parameter changes adds a constant.
    motion_points = [
        1 + 2 * i + end for i, spec in enumerate(specs)
        if spec.name not in switches for end in (0, 1)
    ]
    for name, feature in pairs:
        type_name = types[name].name
        columns = {(other, feature) for other in by_type[type_name]}
        if all(
                same(following, k, r, columns) for k in motion_points
                for r in recordings):
            unscored.add((type_name, feature))
    scored = {
        type_name: [f for f in feats if (type_name, f) not in unscored]
        for type_name, feats in features.items()
    }
    return SwitchRoles(tuple(sorted(follow)), _by_type(readings),
                       {t: feats
                        for t, feats in scored.items() if feats},
                       tuple(switches))


def _by_type(pairs: Set[Tuple[str, str]]) -> Features:
    out: Features = {}
    for type_name, feature in sorted(pairs):
        out.setdefault(type_name, []).append(feature)
    return out


def _changes(readings: np.ndarray) -> List[Tuple[int, bool]]:
    on = np.asarray(readings) > 0.5
    return [(int(i), bool(on[i]))
            for i in np.nonzero(np.diff(on.astype(int)))[0] + 1]


def change_error(recorded: np.ndarray,
                 replayed: np.ndarray) -> Tuple[float, int]:
    """How far a replayed two-valued reading's changes are from the recorded
    ones, and how many were recorded.

    A missed or an extra change counts one, a matched one its distance
    over ``_EVENT_SPAN`` steps.
    """
    wanted, left = _changes(recorded), _changes(replayed)
    error = 0.0
    for step, on in wanted:
        near = [
            change for change in left
            if change[1] == on and abs(change[0] - step) <= _EVENT_SPAN
        ]
        if not near:
            error += 1.0
            continue
        match = near[int(np.argmin([abs(i - step) for i, _ in near]))]
        left.remove(match)
        error += abs(match[0] - step) / _EVENT_SPAN
    return error + len(left), len(wanted)


def fit_switches(factory: Any, trajectories: List[RolloutTrajectory],
                 specs: Sequence[ParamSpec], box: Tuple[np.ndarray,
                                                        np.ndarray],
                 base: Point, readings: Features, latent_init: Any,
                 config: SysIdConfig, num_draws: int, seed: int) -> SwitchFit:
    """Fit the switch parameters ``specs`` to when the recorded readings
    change, in replays that run the model's own switches.

    The starting values and a spread over ``box`` (fit space) are
    replayed. With enough recorded changes a draw is a candidate picked
    by how well it times them; with fewer, every candidate is as good.
    """
    rng = np.random.default_rng([seed, 11])
    lo, hi = box
    # One candidate in each of _CANDIDATES equal parts of every range.
    unit = (np.stack([rng.permutation(_CANDIDATES)
                      for _ in specs], 1) + rng.random(
                          (_CANDIDATES, len(specs)))) / _CANDIDATES
    names = [spec.name for spec in specs]
    candidates = [{name: base[name] for name in names}]
    for row in unit:
        values = from_fit_space(list(specs), lo + row * (hi - lo))
        candidates.append({
            spec.name: float(np.round(v)) if spec.discrete else float(v)
            for spec, v in zip(specs, values)
        })
    with handled_replays(ReplayHandling(active_handling().settled)):
        replays = replayed_readings_by_point(factory,
                                             trajectories, [{
                                                 **base,
                                                 **candidate
                                             } for candidate in candidates],
                                             residual_features=readings,
                                             latent_init=latent_init,
                                             config=config)
    errors, num_events = [], 0
    for by_recording in replays:
        scored = [
            change_error(values[:, k, 1], values[:, k, 0])
            for columns, values in by_recording for k in range(len(columns))
        ]
        errors.append(sum(error for error, _ in scored))
        num_events = sum(count for _, count in scored)
    gaps = np.asarray(errors) - min(errors)
    weights = (np.exp(-gaps / _EVENT_NAT)
               if num_events >= _MIN_EVENTS else np.ones(len(errors)))
    ticks = (np.arange(num_draws) + rng.random()) / max(num_draws, 1)
    picks = np.searchsorted(np.cumsum(weights / weights.sum()),
                            ticks).clip(max=len(candidates) - 1)
    best = candidates[int(np.argmin(errors))]
    logger.info(
        "Corrected fit: switch parameters %s set to %s by %d recorded "
        "changes (error %.3g, %.3g at the starting values).", names,
        {name: round(value, 5)
         for name, value in best.items()}, num_events, min(errors), errors[0])
    return SwitchFit(best,
                     [candidates[int(i)] for i in rng.permutation(picks)],
                     num_events)
