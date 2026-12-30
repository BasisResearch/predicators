"""The execution-time belief over the observed frame.

See docs/uncertainty/design.md, sections 3.3 and 3.6.

Under the observation-noise channel every frame is one noisy draw. An
object that has not moved for a while has been observed several times,
and the mean of those readings is a better estimate of where it is than
the latest frame: its standard error is the declared sigma over the
square root of the frames averaged. This module is that smoothed frame,
the spread that comes with it, draws from it (where the objects may
really be, given the observation) and the fraction of draws on which an
atom holds, which is what the observation text, the invocation monitor
and the belief probe read.

Two ways of judging how long an object has rested:

* :func:`change_point_belief`, the state factor ``q(x_base,t | H_t)`` of
  the joint belief (paper Section 3.2 and Appendix B.3): each object's
  noisy features are modelled as constant since the object last moved,
  under a prior uniform over each feature's recorded range and the
  declared Gaussian noise. The unknown run length ``r`` gets posterior
  weights by Bayesian online change-point detection (Adams and MacKay,
  2007) with a constant per-step motion hazard, over at most ``window``
  frames. Given ``r``, a feature is Gaussian around the mean of the last
  ``r`` frames with spread ``sigma / sqrt(r)``, up to truncation at the
  range; the belief is the mixture over ``r``, and draws pick ``r``
  first.
* :func:`smooth_frames`, the legacy rest test: an object is at rest over
  a window of frames when the means of the window's two halves differ by
  less than a few standard errors of that difference on every noisy
  feature.

Both read an object's frames through :func:`_readings`: a grasp or a
release starts a new run, and the hand carries a held object's readings
with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, \
    Sequence, Set, Tuple

import numpy as np
# SciPy exports ndtr and ndtri through compiled ufuncs.
# pylint: disable=no-name-in-module
from scipy.spatial.transform import Rotation
from scipy.special import ndtr, ndtri
from scipy.stats import chi2

# pylint: enable=no-name-in-module
from predicators import utils
from predicators.observation_noise import EXACT_TYPES, ObservationNoise
from predicators.structs import GroundAtom, Object, Predicate, State

# The features that give a body's pose.
POSE_FEATURES = ("x", "y", "z", "rot", "roll", "pitch", "yaw")
# A belief shows a fixed object as moved when a pose feature of it is off the
# scene's own value by more than _MOVED_SIGMAS of the declared observation
# noise (and _MOVED_ATOL), the rule by which the scene places its bodies.
_MOVED_SIGMAS = 4.0
_MOVED_ATOL = 1e-4

_POSITION = ("x", "y", "z")
# A feature's recorded (lo, hi) range.
Range = Tuple[float, float]


@dataclass(frozen=True)
class BeliefFrame:
    """The smoothed frame with its spread."""

    frame: State
    # (object name, feature) -> standard error of the smoothed value,
    # for every noisy feature; exact features are absent.
    spread: Dict[Tuple[str, str], float] = field(default_factory=dict)
    # object name -> frames averaged (1 = the latest frame only); under
    # the change-point belief, the most likely run length.
    frames_used: Dict[str, int] = field(default_factory=dict)
    # The change-point belief's mixture (empty under the legacy test):
    # object name -> posterior weights of run lengths 1..R, and
    # (object name, feature) -> the mean of the last r frames for each r.
    run_weights: Dict[str, np.ndarray] = field(default_factory=dict)
    run_means: Dict[Tuple[str, str], np.ndarray] = field(default_factory=dict)
    # (object name, feature) -> declared noise sigma, the (lo, hi) range
    # draws are truncated to, and which features are angles.
    sigmas: Dict[Tuple[str, str], float] = field(default_factory=dict)
    ranges: Dict[Tuple[str, str], Range] = field(default_factory=dict)
    angular: Set[Tuple[str, str]] = field(default_factory=set)
    # object name -> the (mean, standard error) of its linear velocity
    # along x, y and z, for the bodies seen moving at the frame
    # (:func:`with_motion`); a body absent here is at rest.
    velocities: Dict[str, Tuple[np.ndarray,
                                np.ndarray]] = field(default_factory=dict)
    # The moving bodies that keep their distance to the object in the
    # hand: they move as one piece with it (:func:`with_motion`).
    carried: FrozenSet[str] = frozenset()
    # The objects the scene's file has fixed in place, at the pose it gives
    # (:func:`stand_fixed`): no spread, and no draw moves them.
    fixed: Set[str] = field(default_factory=set)
    # The objects nothing has moved since the episode's exact first
    # observation, at the pose it gave (:func:`stand_unmoved`).
    unmoved: Set[str] = field(default_factory=set)
    # The (object name, feature) readings that are no poses and that the
    # exact first observation gives, at that observation alone.
    exact_readings: Set[Tuple[str, str]] = field(default_factory=set)

    def max_spread(self) -> float:
        """The largest standard error in the frame, 0 when exact."""
        return max(self.spread.values(), default=0.0)

    def shows(self, obj: Object) -> bool:
        """Whether the belief says more of ``obj`` than the latest frame."""
        return (obj.name in self.frames_used or obj.name in self.fixed
                or obj.name in self.unmoved)

    def object_line(self, obj: Object) -> str:
        """One object's belief in words: each noisy feature as ``value +-
        spread`` and the frames averaged."""
        parts = []
        for feat in obj.type.feature_names:
            key = (obj.name, feat)
            if key in self.spread:
                parts.append(f"{feat} {self.frame.get(obj, feat):.4f}+-"
                             f"{self.spread[key]:.4f}")
        if obj.name in self.fixed or obj.name in self.unmoved:
            why = ("fixed in the scene" if obj.name in self.fixed else
                   "not moved since the first observation")
            pose = ", ".join(f"{feat} {self.frame.get(obj, feat):.4f}"
                             for feat in POSE_FEATURES
                             if feat in obj.type.feature_names and (
                                 obj.name, feat) not in self.spread)
            parts.insert(0, f"{pose} ({why}, exact)")
            readings = ", ".join(f"{feat} {self.frame.get(obj, feat):.4f}"
                                 for feat in obj.type.feature_names
                                 if (obj.name, feat) in self.exact_readings)
            if readings:
                parts.insert(1, f"{readings} (first observation, exact)")
            if obj.name not in self.frames_used:
                return f"{obj.name}: " + ", ".join(parts)
        n = self.frames_used.get(obj.name, 1)
        return (f"{obj.name}: " + ", ".join(parts) +
                f" ({n} frame{'s' if n != 1 else ''})")


def _wrap(delta: np.ndarray) -> np.ndarray:
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def _feature_gap(a: float, b: float) -> float:
    """How far two readings of a feature are apart; a full turn apart is the
    same angle."""
    gap = abs(a - b)
    return min(gap, abs(gap - 2.0 * np.pi))


def _mean(values: np.ndarray, angular: bool) -> float:
    if angular:
        return float(
            np.arctan2(np.mean(np.sin(values)), np.mean(np.cos(values))))
    return float(values.mean())


def _prefix_sums(values: np.ndarray, angular: bool) -> np.ndarray:
    """Prefix sums of ``values`` (of their sines and cosines for an angle),
    with a leading zero row: ``sums[i]`` totals the first ``i`` values."""
    parts = ([np.sin(values), np.cos(values)] if angular else [values])
    return np.vstack(
        [np.concatenate([[0.0], np.cumsum(part)]) for part in parts]).T


def _run_means(sums: np.ndarray, end: int, runs: np.ndarray) -> np.ndarray:
    """For each run length ``r`` in ``runs``, :func:`_mean` of the ``r`` values
    before index ``end``, from :func:`_prefix_sums` output."""
    totals = sums[end] - sums[end - runs]
    if sums.shape[1] == 2:
        return np.arctan2(totals[:, 0], totals[:, 1])
    return totals[:, 0] / runs


def _rest_window(series: Dict[str, np.ndarray], sigmas_by_feat: Dict[str,
                                                                     float],
                 angular: Set[str], window: int, threshold: float) -> int:
    """The longest suffix (up to ``window`` frames) over which every noisy
    feature in ``series`` reads at rest: the means of the suffix's two halves
    differ by less than ``threshold`` standard errors of that difference."""
    total = len(next(iter(series.values())))
    best = 1
    for n in range(2, min(window, total) + 1):
        half = n // 2
        at_rest = True
        for feat, values in series.items():
            recent = values[-n:]
            first, second = recent[:n - half], recent[n - half:]
            delta = _mean(second, feat in angular) - _mean(
                first, feat in angular)
            if feat in angular:
                delta = float(_wrap(np.array([delta]))[0])
            err = sigmas_by_feat[feat] * np.sqrt(1.0 / len(first) +
                                                 1.0 / len(second))
            if abs(delta) > threshold * err:
                at_rest = False
                break
        if not at_rest:
            break
        best = n
    return best


# The hand turned about the vertical alone when its own axes lean apart by
# at most this many radians: then a held object's yaw turns with it.
_LEAN_TOL = 0.02
_YAWS = frozenset({"rot", "yaw"})


def _hand_pose(state: State) -> Optional[Tuple[np.ndarray, Rotation]]:
    """The hand's position and orientation in ``state``, or None without a
    robot whose features give its position."""
    for obj in state:
        names = obj.type.feature_names
        if obj.type.name in EXACT_TYPES and set(_POSITION) <= set(names):
            angles = [
                float(state.get(obj, f)) if f in names else 0.0
                for f in ("roll", "tilt", "wrist")
            ]
            return (np.array([float(state.get(obj, f)) for f in _POSITION]),
                    Rotation.from_euler("xyz", angles))
    return None


def _readings(frames: Sequence[State], name: str,
              noisy: Dict[str, float]) -> Dict[str, np.ndarray]:
    """The readings of object ``name``'s ``noisy`` features that say where it
    is at the last of ``frames``, oldest first.

    Who holds an object is observed exactly, and a grasp or a release
    moves it, so the readings before the latest of either are left out:
    a lift of a few noise sigmas is otherwise taken for noise about the
    place the object was picked from. The hand's pose is exact too, so
    each reading of an object in the hand is carried to where the hand
    has moved it since; it is left out, with those before it, when the
    hand has tipped the object, whose own angles do not follow then.
    """
    own = []
    for state in frames:
        match = [o for o in state if o.name == name]
        if match:
            own.append((state, match[0]))
    state, obj = own[-1]
    if "is_held" in obj.type.feature_names:
        gripped = [s.get(o, "is_held") > 0.5 for s, o in own]
        start = len(own) - 1
        while start > 0 and gripped[start - 1] == gripped[-1]:
            start -= 1
        own = own[start:]
        hand = _hand_pose(state)
        if gripped[-1] and hand is not None and set(_POSITION) <= set(noisy):
            return _carried_readings(own, noisy, hand)
    return {
        feat: np.array([float(s.get(o, feat)) for s, o in own])
        for feat in noisy
    }


def _carried_readings(own: Sequence[Tuple[State, Object]],
                      noisy: Dict[str, float],
                      hand: Tuple[np.ndarray, Rotation]) \
        -> Dict[str, np.ndarray]:
    """The readings ``own`` of an object the hand has held throughout, each
    carried by the hand's motion since then to its latest pose ``hand``."""
    rows: List[Dict[str, float]] = []
    for state, obj in reversed(own):
        then = _hand_pose(state)
        if then is None:
            break
        turn = hand[1] * then[1].inv()
        matrix = turn.as_matrix()
        if np.linalg.norm(matrix[:2, 2]) > _LEAN_TOL or matrix[2, 2] < 0.0:
            break
        row = {feat: float(state.get(obj, feat)) for feat in noisy}
        carried = hand[0] + turn.apply([row[f] for f in _POSITION] - then[0])
        row.update(zip(_POSITION, map(float, carried)))
        yaw = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
        for feat in _YAWS & set(noisy):
            row[feat] = float(_wrap(np.asarray(row[feat] + yaw)))
        rows.append(row)
    rows.reverse()
    return {feat: np.array([row[feat] for row in rows]) for feat in noisy}


def smooth_frames(frames: Sequence[State], noise: ObservationNoise,
                  window: int, sigmas: float) -> BeliefFrame:
    """The belief over the latest of ``frames`` (the observed views of one
    episode, oldest first).

    Per object, the belief is the mean of its noisy features over its
    rest window (:func:`_rest_window`), circular for angular features,
    with spread ``sigma / sqrt(n)``; objects of exact types and exact
    features keep the latest frame's values. ``window`` caps the frames
    averaged and ``sigmas`` is the rest test's threshold.
    """
    assert frames, "a belief needs at least one frame"
    latest = frames[-1]
    belief = latest.copy()
    spread: Dict[Tuple[str, str], float] = {}
    frames_used: Dict[str, int] = {}
    recent = list(frames[-max(int(window), 1):])
    for obj in latest:
        if obj.type.name in EXACT_TYPES:
            continue
        noisy = {
            feat: noise.feature_sigma(obj.type, feat)
            for feat in obj.type.feature_names
            if noise.feature_sigma(obj.type, feat) > 0.0
        }
        if not noisy:
            continue
        series = _readings(recent, obj.name, noisy)
        angular = set(getattr(obj.type, "angular_features", ()))
        n = _rest_window(series, noisy, angular, window, sigmas)
        frames_used[obj.name] = n
        for feat, sigma in noisy.items():
            values = series[feat][-n:]
            belief.set(obj, feat, _mean(values, feat in angular))
            spread[(obj.name, feat)] = float(sigma / np.sqrt(n))
    return BeliefFrame(frame=belief, spread=spread, frames_used=frames_used)


# The smallest range a feature's uniform prior spans, in noise sigmas: a
# scene whose objects all share one value (every yaw zero, say) must not
# make a jump of a few sigmas look like a move to anywhere.
_MIN_RANGE_SIGMAS = 10.0


def feature_ranges(frames: Sequence[State],
                   noise: ObservationNoise,
                   margin_sigmas: float = 2.0) -> Dict[str, Range]:
    """Each noisy feature's recorded range over ``frames`` and all objects.

    The prior of a feature after a move is uniform over this range: the
    span of the values the feature took in the recorded frames, widened
    by ``margin_sigmas`` noise sigmas on each side and to at least
    ``_MIN_RANGE_SIGMAS`` sigmas. Angles span the full circle.
    """
    values: Dict[str, List[float]] = {}
    sigma_of: Dict[str, float] = {}
    angles: Set[str] = set()
    for state in frames:
        for obj in state:
            if obj.type.name in EXACT_TYPES:
                continue
            angular = set(getattr(obj.type, "angular_features", ()))
            for feat in obj.type.feature_names:
                sigma = noise.feature_sigma(obj.type, feat)
                if sigma <= 0.0:
                    continue
                sigma_of[feat] = max(sigma_of.get(feat, 0.0), sigma)
                if feat in angular or feat in ("rot", "roll", "pitch", "yaw",
                                               "tilt", "wrist"):
                    angles.add(feat)
                values.setdefault(feat, []).append(float(state.get(obj, feat)))
    ranges: Dict[str, Range] = {}
    for feat, vals in values.items():
        if feat in angles:
            ranges[feat] = (-np.pi, np.pi)
            continue
        sigma = sigma_of[feat]
        lo = min(vals) - margin_sigmas * sigma
        hi = max(vals) + margin_sigmas * sigma
        short = _MIN_RANGE_SIGMAS * sigma - (hi - lo)
        if short > 0.0:
            lo, hi = lo - short / 2.0, hi + short / 2.0
        ranges[feat] = (lo, hi)
    return ranges


def _run_length_weights(series: Dict[str, np.ndarray],
                        sigmas_by_feat: Dict[str, float], angular: Set[str],
                        log_range: float, hazard: float) -> np.ndarray:
    """Posterior weights of run lengths 1..T after the last of T frames.

    Bayesian online change-point detection with a still-object model: a
    run's features are constant, observed under Gaussian noise, so the
    next frame's predictive under a run of ``r`` frames is Gaussian
    around their mean with variance ``sigma^2 (1 + 1/r)``; the first
    frame of a new run has density ``exp(-log_range)``, the uniform
    prior over the features' ranges. The first frame starts a run.
    """
    total = len(next(iter(series.values())))
    log_w = np.array([0.0])  # run length 1 after the first frame
    log_h, log_stay = np.log(hazard), np.log1p(-hazard)
    # Prefix sums make each run's mean one subtraction, so the pass is
    # quadratic in the frames rather than cubic.
    sums = {
        feat: _prefix_sums(values, feat in angular)
        for feat, values in series.items()
    }
    for t in range(1, total):
        # Predictive log density of frame t under each current run length.
        runs = np.arange(1, log_w.size + 1)
        pred = np.zeros(runs.size)
        for feat, values in series.items():
            sigma = sigmas_by_feat[feat]
            delta = values[t] - _run_means(sums[feat], t, runs)
            if feat in angular:
                delta = _wrap(delta)
            var = sigma**2 * (1.0 + 1.0 / runs)
            pred += -0.5 * (delta**2 / var + np.log(2.0 * np.pi * var))
        grow = log_w + log_stay + pred
        change = np.logaddexp.reduce(log_w + log_h) - log_range
        log_w = np.concatenate([[change], grow])
        log_w -= np.logaddexp.reduce(log_w)
    weights = np.exp(log_w)
    return weights / weights.sum()


def change_point_belief(
        frames: Sequence[State],
        noise: ObservationNoise,
        window: int,
        hazard: float,
        ranges: Optional[Dict[str, Range]] = None) -> BeliefFrame:
    """The state factor over the latest of ``frames`` (one episode's observed
    views, oldest first).

    Per object, jointly over its noisy features, the run-length weights
    of :func:`_run_length_weights` over at most ``window`` frames; each
    noisy feature's value is the mixture mean over run lengths and its
    spread the mixture's standard deviation. Objects of exact types and
    exact features keep the latest frame's values. ``ranges`` maps a
    feature to its recorded range (default: :func:`feature_ranges` over
    ``frames``).
    """
    assert frames, "a belief needs at least one frame"
    assert 0.0 < hazard < 1.0, hazard
    ranges = ranges if ranges is not None else feature_ranges(frames, noise)
    latest = frames[-1]
    belief = latest.copy()
    out = BeliefFrame(frame=belief)
    recent = list(frames[-max(int(window), 1):])
    for obj in latest:
        if obj.type.name in EXACT_TYPES:
            continue
        noisy = {
            feat: noise.feature_sigma(obj.type, feat)
            for feat in obj.type.feature_names
            if noise.feature_sigma(obj.type, feat) > 0.0
        }
        if not noisy:
            continue
        series = _readings(recent, obj.name, noisy)
        angular = set(getattr(obj.type, "angular_features", ())) | {
            f
            for f in noisy if ranges.get(f, (0.0, 0.0)) == (-np.pi, np.pi)
        }
        log_range = 0.0
        for feat in noisy:
            lo, hi = ranges.get(feat, (-np.inf, np.inf))
            width = hi - lo
            if not np.isfinite(width) or width <= 0.0:
                width = _MIN_RANGE_SIGMAS * noisy[feat]
            log_range += np.log(width)
        weights = _run_length_weights(series, noisy, angular, log_range,
                                      hazard)
        total = weights.size
        out.run_weights[obj.name] = weights
        out.frames_used[obj.name] = int(np.argmax(weights)) + 1
        runs = np.arange(1, total + 1)
        for feat, sigma in noisy.items():
            values = series[feat]
            # The mean of each run ending at the latest frame.
            means = _run_means(_prefix_sums(values, feat in angular), total,
                               runs)
            key = (obj.name, feat)
            out.run_means[key] = means
            out.sigmas[key] = float(sigma)
            out.ranges[key] = ranges.get(feat, (-np.inf, np.inf))
            if feat in angular:
                out.angular.add(key)
                mean = float(
                    np.arctan2(np.dot(weights, np.sin(means)),
                               np.dot(weights, np.cos(means))))
                offsets = _wrap(means - mean)
            else:
                mean = float(np.dot(weights, means))
                offsets = means - mean
            var = float(np.dot(weights, sigma**2 / runs + offsets**2))
            belief.set(obj, feat, mean)
            out.spread[key] = float(np.sqrt(max(var, 0.0)))
    return out


def initial_frame_belief(episodes: Sequence[Sequence[State]],
                         noise: ObservationNoise, window: int,
                         hazard: float) -> BeliefFrame:
    """The belief over a level's initial state, from the opening frames of
    every episode of the level (``episodes``, each its observed views, oldest
    first): every episode starts from that one state.

    Per episode, :func:`change_point_belief` over its first ``window``
    frames read backward, so the run that ends at the first frame is a
    body's rest since the episode began. The episodes' estimates of each
    noisy feature then pool by precision, each a Gaussian with its own
    spread (angles by their weighted circular mean). Exact features, and
    bodies of exact types, keep the first episode's first frame.

    Poses from the agent's own tracker (``noise.tracked``) may name the
    same pose in two ways, such as a box a half turn apart. An episode
    that reads a body otherwise than the first does, by more than the
    noise explains, is left out for that body: the mean of the two is a
    pose at which it never stood.
    """
    openings = [
        list(frames[:max(int(window), 1)]) for frames in episodes if frames
    ]
    assert openings, "a belief needs at least one frame"
    beliefs = [
        change_point_belief(list(reversed(frames)), noise, window, hazard)
        for frames in openings
    ]
    frame = openings[0][0].copy()
    out = BeliefFrame(frame=frame)
    by_name = [{o.name: o for o in b.frame} for b in beliefs]
    for obj in frame:
        if obj.type.name in EXACT_TYPES:
            continue
        pooled = [(b, names[obj.name]) for b, names in zip(beliefs, by_name)
                  if obj.name in names]
        if noise.tracked:
            pooled = [(b, body) for b, body in pooled if _reads_alike(
                pooled[0][0].frame, pooled[0][1], b.frame, body, noise)]
        for feat in obj.type.feature_names:
            key = (obj.name, feat)
            readings = [(float(b.frame.get(body, feat)), b.spread[key])
                        for b, body in pooled if key in b.spread]
            if not readings:
                continue
            values = np.array([v for v, _ in readings])
            weights = np.array([1.0 / max(sd, 1e-12)**2 for _, sd in readings])
            if any(key in b.angular for b in beliefs):
                mean = float(
                    np.arctan2(np.dot(weights, np.sin(values)),
                               np.dot(weights, np.cos(values))))
                out.angular.add(key)
            else:
                mean = float(np.dot(weights, values) / weights.sum())
            frame.set(obj, feat, mean)
            out.spread[key] = float(1.0 / np.sqrt(weights.sum()))
        out.frames_used[obj.name] = sum(
            b.frames_used.get(obj.name, 0) for b, _ in pooled)
    return out


def _reads_alike(first: State, body: Object, other: State, again: Object,
                 noise: ObservationNoise) -> bool:
    """Whether two states give a body the same pose, up to the noise."""
    return all(
        _feature_gap(float(first.get(body, feat)), float(other.get(
            again, feat))) <= _MOVED_SIGMAS *
        noise.feature_sigma(body.type, feat) + _MOVED_ATOL
        for feat in body.type.feature_names if feat in POSE_FEATURES)


def stand_fixed(belief: BeliefFrame, poses: Mapping[str, Mapping[str, float]],
                noise: ObservationNoise) -> BeliefFrame:
    """``belief`` with each object the scene's file has fixed in place at the
    exact pose the file gives (``poses``: object name -> pose features).

    Such an object stands there for the whole level, so its pose has no
    spread and no draw moves it, however few frames the belief has. An
    object whose observations put it elsewhere, by more than the noise
    explains, keeps the belief those observations give. That is judged
    on the belief, never on a draw: a draw adds its own noise to the
    frame's, and would show fixed objects as moved that nothing moved.
    """
    placed: Dict[str, Dict[str, float]] = {}
    for obj in belief.frame:
        stands = {
            feat: value
            for feat, value in poses.get(obj.name, {}).items()
            if feat in POSE_FEATURES and feat in obj.type.feature_names
        }
        if not stands or any(
                _feature_gap(float(belief.frame.get(obj, feat)), value) > max(
                    _MOVED_ATOL,
                    _MOVED_SIGMAS * noise.feature_sigma(obj.type, feat))
                for feat, value in stands.items()):
            continue
        placed[obj.name] = stands
    if not placed:
        return belief
    return replace(_pin(belief, placed), fixed=set(placed))


def stand_unmoved(belief: BeliefFrame,
                  poses: Mapping[str, Mapping[str, float]]) -> BeliefFrame:
    """``belief`` with each object of ``poses`` (object name -> features) at
    the exact values the episode's first observation gave it, without spread.

    ``poses`` holds the pose of the objects nothing has moved since, and
    at the first observation itself the other noisy readings too
    (:class:`start_poses.StartPoses`, which judges that). An object the
    scene's file has fixed keeps that label, and what the file gives.
    """
    placed: Dict[str, Dict[str, float]] = {}
    for name, values in poses.items():
        known = {
            feat: value
            for feat, value in values.items()
            if name not in belief.fixed or (name, feat) in belief.spread
        }
        if known:
            placed[name] = known
    if not placed:
        return belief
    readings = {
        (name, feat)
        for name, values in placed.items() for feat in values
        if feat not in POSE_FEATURES and (name, feat) not in belief.angular
    }
    return replace(_pin(belief, placed),
                   unmoved=set(placed) - belief.fixed,
                   exact_readings=readings)


def _pin(belief: BeliefFrame,
         placed: Mapping[str, Mapping[str, float]]) -> BeliefFrame:
    """``belief`` with each named feature of each named object at the given
    value, known exactly: no spread, and no draw moves it."""
    frame = belief.frame.copy()
    pinned: Set[Tuple[str, str]] = set()
    for obj in frame:
        for feat, value in placed.get(obj.name, {}).items():
            frame.set(obj, feat, value)
            pinned.add((obj.name, feat))
    spread = {k: v for k, v in belief.spread.items() if k not in pinned}
    # An object left without a noisy feature needs no frames.
    exact = set(placed) - {name for name, _ in spread}

    def _noisy(names: Iterable[str]) -> List[str]:
        return [name for name in names if name not in exact]

    return replace(
        belief,
        frame=frame,
        spread=spread,
        frames_used={
            n: belief.frames_used[n]
            for n in _noisy(belief.frames_used)
        },
        run_weights={
            n: belief.run_weights[n]
            for n in _noisy(belief.run_weights)
        },
        run_means={
            k: v
            for k, v in belief.run_means.items() if k not in pinned
        },
        sigmas={k: v
                for k, v in belief.sigmas.items() if k not in pinned},
        ranges={k: v
                for k, v in belief.ranges.items() if k not in pinned},
        angular=belief.angular - pinned)


# A body moves at the frame when a line through its recent readings has a
# slope that a body at rest would show by chance in at most _MOTION_P of
# its frames, over the _SPANS spans with_motion tries, and its readings
# stray from that line no more than the declared noise allows at
# _LINE_FIT_P (see with_motion). Bodies rest far more often than they move,
# and a velocity staged on a resting body moves it through every rollout,
# so the level is strict.
_MOTION_P = 1e-4
_SPANS = 2
_LINE_FIT_P = 0.01


def _line_velocity(
        values: np.ndarray,
        sigmas: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Per column of ``values`` (one reading per step, oldest first), the slope
    of the least-squares line and its standard error under the declared
    ``sigmas``, in units per step; None when the slopes, taken together, are as
    far from zero as a body at rest puts them more often than ``_MOTION_P /
    _SPANS`` (a chi-square test over the columns), or the readings stray from
    the line by more than the noise explains (a chi-square test at
    ``_LINE_FIT_P``): the body is at rest, or moves in a way no constant
    velocity describes, such as bobbing or stopping."""
    count = len(values)
    if count < 3:
        return None
    centred = np.arange(count) - (count - 1) / 2.0
    spread = float(np.sum(centred**2))
    slope = centred @ (values - values.mean(axis=0)) / spread
    error = sigmas / np.sqrt(spread)
    distance = float(np.sum((slope / error)**2))
    if chi2.sf(distance, values.shape[1]) > _MOTION_P / _SPANS:
        return None
    residuals = values - values.mean(axis=0) - np.outer(centred, slope)
    misfit = float(np.sum((residuals / sigmas)**2))
    if chi2.sf(misfit, values.shape[1] * (count - 2)) <= _LINE_FIT_P:
        return None
    return slope, error


# When a refit over every frame takes a curve in place of a line (its bend is
# this many standard errors from zero), and how much closer than that shape
# two separate lines, one per half, may fit (in squared noise units) before
# the change of speed counts as a sudden one. Chosen on simulated motion with
# 2 mm and 5 mm noise: steady, speeding up, slowing down, struck and starting.
_BEND_SIGMAS = 2.5
_SUDDEN_CHANGE = 4.0
# The fewest frames that refit takes: each half needs a line of its own.
_MIN_PER_AXIS = 8


def _straight(values: np.ndarray,
              sigma: float) -> Tuple[float, float, np.ndarray]:
    """The least-squares line through one axis's readings: its slope per step,
    the slope's standard error, and what it leaves of each reading."""
    centred = np.arange(len(values)) - (len(values) - 1) / 2.0
    spread = float(np.sum(centred**2))
    slope = float(centred @ values) / spread
    return slope, sigma / np.sqrt(spread), (values - values.mean() -
                                            slope * centred)


def _speed_now(values: np.ndarray,
               sigma: float) -> Optional[Tuple[float, float]]:
    """One axis's speed at the last of ``values`` (one reading per step) and
    its standard error, from all of them.

    The slope of their line, or, where they bend, the slope at the end
    of the parabola through them. None when neither explains them within
    the noise (``_LINE_FIT_P``), or two lines explain them clearly
    better, as after a hit: then only the latest readings tell the
    speed.
    """
    count = len(values)
    half = count // 2
    slope, error, rest = _straight(values, sigma)
    left = float(np.sum((rest / sigma)**2))
    broken = sum(
        float(np.sum((_straight(part, sigma)[2] / sigma)**2))
        for part in (values[:half], values[half:]))
    centred = np.arange(count) - (count - 1) / 2.0
    square = centred**2 - np.mean(centred**2)
    size = float(np.sqrt(np.sum(square**2)))
    bend = float(square @ values) / (sigma * size)
    allowed = broken + _SUDDEN_CHANGE
    freedom = count - 2
    if abs(bend) <= _BEND_SIGMAS:
        allowed += _BEND_SIGMAS**2
    else:
        left -= bend**2
        freedom -= 1
        at_end = 2.0 * float(centred[-1]) * sigma / size
        slope += bend * at_end
        error = float(np.hypot(error, at_end))
    if left > allowed or chi2.sf(left, freedom) <= _LINE_FIT_P:
        return None
    return slope, error


def _keeps_distance(body: np.ndarray, other: np.ndarray, sigma: float) -> bool:
    """Whether the distance between two bodies shows no trend over their
    readings (one row of x, y and z per step, oldest first): the slope of the
    least-squares line through the distances is one that readings with noise
    ``sigma`` on the distance give at a constant distance more often than
    ``_MOTION_P / _SPANS``, the level at which :func:`_line_velocity` calls a
    body moving."""
    distance = np.linalg.norm(body - other, axis=1)
    count = len(distance)
    centred = np.arange(count) - (count - 1) / 2.0
    spread = float(np.sum(centred**2))
    slope = float(centred @ (distance - distance.mean()) / spread)
    error = sigma / np.sqrt(spread)
    if error <= 0.0:
        return abs(slope) < 1e-9
    return bool(chi2.sf((slope / error)**2, 1) > _MOTION_P / _SPANS)


def _positions(frames: Sequence[State],
               name: str) -> Optional[List[List[float]]]:
    """The readings of x, y and z of the object named ``name`` in each of
    ``frames``, or None when a frame lacks it."""
    series = []
    for frame in frames:
        match = [o for o in frame if o.name == name]
        if not match:
            return None
        series.append([float(frame.get(match[0], f)) for f in _POSITION])
    return series


def with_motion(belief: BeliefFrame,
                frames: Sequence[State],
                seconds_per_step: float,
                per_axis: bool = False) -> BeliefFrame:
    """``belief`` with the linear velocity of each body it sees moving.

    The frames record positions only, so a rollout staged from them
    starts every body at rest, and a body rolling or sliding at the
    frame stops dead in the rehearsal. A body moves when a line through
    its readings of x, y and z explains them within the declared noise
    and has a slope that a body at rest would show in fewer than
    ``_MOTION_P`` of its frames (:func:`_line_velocity`): first over all
    of ``frames`` (oldest first, one per step), else over their latest
    half, for a body whose motion changed earlier. Its velocity is that
    slope, with the slope's standard error. The frame carries the
    estimate in ``simulator_state["body_velocities"]`` (no angular
    velocity, since no reading shows it, so a rolling body starts
    sliding), and :func:`belief_draw` draws around it. Every other body
    stays at rest, including one that bobs or has just stopped, whose
    velocity at the frame no line through its readings gives. So does
    the body in the hand: it moves only with the hand, which a skill
    leaves at rest, so the line through its readings is the motion of
    the skill before.

    With ``per_axis`` the same bodies move, but each axis then gets its
    speed from all of ``frames`` where a line or a parabola through its
    readings explains them (:func:`_speed_now`), so an axis that changes
    speed neither costs the others their frames nor lags behind.

    ``carried`` names the moving bodies that keep their distance to the
    body in the hand over the readings their velocity came from
    (:func:`_keeps_distance`): they move as one piece with it, as a
    glued row does that sags in the grasp. They keep their velocity.
    """
    if not frames or seconds_per_step <= 0.0 or not isinstance(
            getattr(belief.frame, "simulator_state", None), dict):
        return belief
    velocities: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    carried: Set[str] = set()
    held = utils.held_object(belief.frame)
    for obj in belief.frame:
        if obj == held:
            continue
        keys = [(obj.name, f) for f in _POSITION]
        if not all(k in belief.sigmas for k in keys):
            continue
        series = []
        for frame in frames:
            match = [o for o in frame if o.name == obj.name]
            if match:
                series.append(
                    [float(frame.get(match[0], f)) for f in _POSITION])
        if len(series) < 3:
            continue
        values = np.asarray(series)
        sigmas = np.array([belief.sigmas[k] for k in keys])
        # The _SPANS spans: every frame, then the latest half.
        for span in (len(values), len(values) // 2):
            fit = _line_velocity(values[-span:], sigmas)
            if fit is not None:
                velocity, error = fit
                if per_axis and len(values) >= _MIN_PER_AXIS:
                    for axis, sigma in enumerate(sigmas):
                        speed = _speed_now(values[:, axis], float(sigma))
                        if speed is not None:
                            velocity[axis], error[axis] = speed
                velocities[obj.name] = (velocity / seconds_per_step,
                                        error / seconds_per_step)
                # Only when every frame has both bodies do the rows of
                # the two series belong to the same steps.
                grip = None if held is None else _positions(frames, held.name)
                if grip is not None and len(series) == len(frames):
                    assert held is not None
                    # The noise on a distance is at most the noise of
                    # the two readings along the noisiest axis.
                    grip_sigmas = np.array([
                        belief.sigmas.get((held.name, f), 0.0)
                        for f in _POSITION
                    ])
                    sigma = float(np.sqrt(np.max(sigmas**2 + grip_sigmas**2)))
                    if _keeps_distance(values[-span:],
                                       np.asarray(grip)[-span:], sigma):
                        carried.add(obj.name)
                break
    if not velocities:
        return belief
    frame = belief.frame.copy()
    sim_state = frame.simulator_state
    assert isinstance(sim_state, dict)
    recorded = dict(sim_state.get("body_velocities") or {})
    for name, (mean, _) in velocities.items():
        recorded[name] = (tuple(float(v) for v in mean), (0.0, 0.0, 0.0))
    sim_state["body_velocities"] = recorded
    return replace(belief,
                   frame=frame,
                   velocities=velocities,
                   carried=frozenset(carried))


def _truncated_normal(mean: float, sd: float, lo: float, hi: float,
                      rng: np.random.Generator) -> float:
    """One draw of ``N(mean, sd^2)`` restricted to ``[lo, hi]``, by inverse
    CDF: the posterior of a feature whose prior is uniform on its range."""
    a, b = ndtr((lo - mean) / sd), ndtr((hi - mean) / sd)
    if b - a < 1e-12:
        # No mass the float CDF resolves: the nearer end of the range.
        return float(np.clip(mean, lo, hi))
    return float(np.clip(mean + sd * ndtri(rng.uniform(a, b)), lo, hi))


def _draw_velocities(belief: BeliefFrame, draw: State,
                     rng: np.random.Generator) -> None:
    """Set each moving body's velocity in ``draw`` to a draw around its
    estimate (see :func:`with_motion`)."""
    sim_state = getattr(draw, "simulator_state", None)
    if not belief.velocities or not isinstance(sim_state, dict):
        return
    recorded = dict(sim_state.get("body_velocities") or {})
    for name, (mean, sd) in belief.velocities.items():
        value = mean + sd * rng.standard_normal(mean.shape)
        recorded[name] = (tuple(float(v) for v in value), (0.0, 0.0, 0.0))
    sim_state["body_velocities"] = recorded


def belief_draw(belief: BeliefFrame, rng: np.random.Generator) -> State:
    """One draw of where the objects may really be.

    Under the change-point belief, each object's run length is drawn
    from its weights, then each noisy feature from a Gaussian around
    that run's mean with spread ``sigma / sqrt(r)``, truncated to the
    feature's range (angles wrapped). Under the legacy belief, the
    smoothed frame with each noisy feature jittered by its spread.
    """
    draw = belief.frame.copy()
    if belief.run_weights:
        for obj in draw:
            weights = belief.run_weights.get(obj.name)
            if weights is None:
                continue
            r = int(rng.choice(weights.size, p=weights)) + 1
            for feat in obj.type.feature_names:
                key = (obj.name, feat)
                means = belief.run_means.get(key)
                if means is None:
                    continue
                mean = float(means[r - 1])
                sd = belief.sigmas[key] / np.sqrt(r)
                if key in belief.angular:
                    value = float(_wrap(np.array([rng.normal(mean, sd)]))[0])
                else:
                    lo, hi = belief.ranges.get(key, (-np.inf, np.inf))
                    value = _truncated_normal(mean, sd, lo, hi, rng)
                draw.set(obj, feat, value)
        _draw_velocities(belief, draw, rng)
        return draw
    for obj in draw:
        for feat in obj.type.feature_names:
            sd = belief.spread.get((obj.name, feat), 0.0)
            if sd > 0.0:
                draw.set(obj, feat, draw.get(obj, feat) + rng.normal(0.0, sd))
    _draw_velocities(belief, draw, rng)
    return draw


def atom_fractions(belief: BeliefFrame, predicates: Set[Predicate],
                   num_draws: int,
                   rng: np.random.Generator) -> Dict[GroundAtom, float]:
    """The fraction of ``num_draws`` belief draws on which each atom of
    ``predicates`` holds; atoms that hold on no draw are absent."""
    counts: Dict[GroundAtom, int] = {}
    draws = max(int(num_draws), 1)
    for _ in range(draws):
        for atom in utils.abstract(belief_draw(belief, rng), predicates):
            counts[atom] = counts.get(atom, 0) + 1
    return {atom: n / draws for atom, n in counts.items()}


def likely_atoms(fractions: Dict[GroundAtom, float]) -> Set[GroundAtom]:
    """The atoms more likely to hold than not under the belief."""
    return {atom for atom, f in fractions.items() if f >= 0.5}


def describe_fractions(fractions: Dict[GroundAtom, float],
                       atoms: Sequence[GroundAtom]) -> str:
    """``atoms`` with their belief fractions, in words."""
    return ", ".join(f"{atom} {fractions.get(atom, 0.0):.2f}"
                     for atom in sorted(atoms, key=str))


def uncertain_atoms(fractions: Dict[GroundAtom, float]) -> List[GroundAtom]:
    """The atoms the belief is unsure about (fraction strictly between 0 and
    1), most uncertain first."""
    return sorted((a for a, f in fractions.items() if 0.0 < f < 1.0),
                  key=lambda a: (abs(fractions[a] - 0.5), str(a)))
