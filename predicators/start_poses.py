"""Which bodies still stand where an exact first observation showed them.

Under ``continual_exact_first_observation`` the first observation of an
episode is exact, and the later ones carry noise.
A body that nothing has moved is still at that pose, so the state belief
keeps it there without spread. :class:`StartPoses` reads an episode's
observations in order and drops a body as soon as it may have moved. It
reads what the agent observes and nothing else, so it adds no knowledge
of the true state.

A body is dropped when

* the observation says that it is held;
* its readings have shifted from the exact pose by more than the noise
  explains (a chi-square test on the means of its latest readings, over
  several spans, so that a large shift shows in one frame and a small
  one in many);
* the hand has come near it, or a body that was held or has shifted has.
  A light push can move a body by less than the noise shows for a long
  time, so nearness alone ends the exact pose;
* something in the scene has switched: a reading without noise that is no
  pose, such as whether a switch is on, has changed. A fan or a machine
  can move a body that nothing touches, and slowly at first, so this ends
  every body's exact pose. A change too small to be a switch does not
  count: a speed reading trembles while a scene settles onto its supports.

A dropped body stays dropped until the next episode. The belief then
rests on its readings, which are many by the time a hand arrives.

A noisy reading that is no pose, such as a level, is known exactly at the
first observation alone. Nothing need touch a body to change one, so no
observation shows that it still has its first value after a step.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.stats import chi2

from predicators.observation_noise import EXACT_TYPES, ObservationNoise
from predicators.structs import Object, State

_POSITION = ("x", "y", "z")
# The chance that the noise alone shows a shift, per body, span and step.
# With the spans below it stays under one in ten thousand for ten bodies
# over a level of 5,000 steps.
_SHIFT_P = 1e-10
# The numbers of latest readings whose means are tested.
_SPANS = (1, 2, 4, 8, 16, 32, 64, 128)
# The hand or a moving body may touch a body when their reference points are
# within this many metres, and half of each one's size where its features
# give it: the length of the fingers or of a toppling block, and a margin.
_REACH = 0.15
# How far the hand must have moved since the episode began to push anything.
_HAND_MOVED = 1e-3
# How far a noise-free reading that is no pose must be from its first value to
# count as a switch. A body at rest reads a speed of about 0.001 m/s in the
# first steps; a switch, a clip or a count changes by a whole number.
_SWITCHED = 0.01
# Features that give a body's size, as half lengths once scaled.
_SIZES = {
    "x_len": 0.5,
    "y_len": 0.5,
    "z_len": 0.5,
    "half_x": 1.0,
    "half_y": 1.0,
    "half_z": 1.0,
    "radius": 1.0,
}


def _position(state: State, obj: Object) -> Optional[np.ndarray]:
    """The object's position, or None for a type without one."""
    if not set(_POSITION) <= set(obj.type.feature_names):
        return None
    return np.array([float(state.get(obj, f)) for f in _POSITION])


def _half_size(state: State, obj: Object) -> float:
    """Half of the largest length the object's features give, else 0."""
    return max(
        (scale * float(state.get(obj, feat))
         for feat, scale in _SIZES.items() if feat in obj.type.feature_names),
        default=0.0)


class _Body:
    """One body's first pose, and its readings' offsets from it."""

    def __init__(self, state: State, obj: Object, sigmas: Dict[str,
                                                               float]) -> None:
        self.features = list(sigmas)
        self.pose = np.array([float(state.get(obj, f)) for f in sigmas])
        self.sigmas = np.array(list(sigmas.values()))
        self.angular = np.array([f not in _POSITION for f in sigmas])
        self.position = _position(state, obj)
        self.half_size = _half_size(state, obj)
        self.offsets: List[np.ndarray] = []

    def read(self, state: State, obj: Object) -> None:
        """Add one observation."""
        offset = np.array([float(state.get(obj, f))
                           for f in self.features]) - self.pose
        wrapped = (offset + np.pi) % (2.0 * np.pi) - np.pi
        offset = np.where(self.angular, wrapped, offset) / self.sigmas
        self.offsets = (self.offsets + [offset])[-_SPANS[-1]:]

    def shifted(self) -> bool:
        """Whether the readings stray from the pose by more than noise."""
        readings = np.asarray(self.offsets)
        limit = chi2.isf(_SHIFT_P, len(self.features))
        return any(
            float(np.sum(readings[-span:].sum(axis=0)**2)) / span > limit
            for span in _SPANS if span <= len(readings))


class StartPoses:
    """The bodies of one episode that nothing has moved since its exact first
    observation, and where they stand."""

    def __init__(self, noise: ObservationNoise) -> None:
        self._noise = noise
        self._bodies: Dict[str, _Body] = {}
        # The bodies that still stand at that pose.
        self._unmoved: Set[str] = set()
        # The noise-free readings that are no poses, by object and feature.
        self._switches: Dict[Tuple[str, str], float] = {}
        self._hand: Optional[np.ndarray] = None
        self._hand_moved = False
        # The bodies that were held or have shifted: they can push others.
        self._movers: Set[str] = set()
        self._started = False
        # The first observation's readings that are no poses, by object and
        # feature; none from the next observation on.
        self._readings: Dict[str, Dict[str, float]] = {}
        self._poses: Dict[str, Dict[str, float]] = {}

    def fork(self) -> "StartPoses":
        """A copy that can be stepped on its own."""
        return copy.deepcopy(self)

    def poses(self) -> Dict[str, Dict[str, float]]:
        """Object name -> the exact value of each of its noisy pose features,
        for the bodies that have not moved; at the first observation, of every
        noisy feature of every object."""
        return self._poses

    def step(self, view: State) -> None:
        """Read the episode's next observation; the first is the exact one."""
        if not self._noise.exact_first:
            return
        if not self._started:
            self._begin(view)
        else:
            self._watch(view)

    def _begin(self, view: State) -> None:
        self._started = True
        self._hand = self._hand_of(view)
        for obj in view:
            sigmas = {}
            for feat in obj.type.feature_names:
                sigma = self._noise.feature_sigma(obj.type, feat)
                if sigma <= 0.0:
                    continue
                if self._noise.is_pose(obj.type, feat):
                    sigmas[feat] = sigma
                else:
                    self._readings.setdefault(obj.name, {})[feat] = float(
                        view.get(obj, feat))
            if not sigmas:
                continue
            self._bodies[obj.name] = _Body(view, obj, sigmas)
            self._unmoved.add(obj.name)
            if self._held(view, obj):
                self._movers.add(obj.name)
        self._switches = self._switches_of(view)
        self._publish()

    def _watch(self, view: State) -> None:
        by_name = {obj.name: obj for obj in view}
        # A body that no longer stands at its first pose is still read, for
        # it may start to move and then push others.
        for name in set(self._bodies) - self._movers:
            obj = by_name.get(name)
            if obj is None:
                continue
            self._bodies[name].read(view, obj)
            if self._held(view, obj) or self._bodies[name].shifted():
                self._movers.add(name)
        still = (self._unmoved - self._movers) & set(by_name)
        if self._switched(view):
            still = set()
        pushers = self._pushers(view, by_name)
        still = {
            name
            for name in still if not self._near(self._bodies[name], pushers)
        }
        if still != self._unmoved or self._readings:
            self._unmoved = still
            self._readings = {}
            self._publish()

    def _pushers(self, view: State,
                 by_name: Dict[str, Object]) -> List[Tuple[np.ndarray, float]]:
        """The position and half size of everything that may push a body."""
        pushers: List[Tuple[np.ndarray, float]] = []
        hand = self._hand_of(view)
        if hand is not None and self._hand is not None:
            self._hand_moved |= bool(
                np.linalg.norm(hand - self._hand) > _HAND_MOVED)
            if self._hand_moved:
                pushers.append((hand, 0.0))
        for name in self._movers & set(by_name):
            place = _position(view, by_name[name])
            if place is not None:
                pushers.append((place, _half_size(view, by_name[name])))
        return pushers

    @staticmethod
    def _near(body: _Body, pushers: List[Tuple[np.ndarray, float]]) -> bool:
        return body.position is not None and any(
            float(np.linalg.norm(place - body.position)) < _REACH + size +
            body.half_size for place, size in pushers)

    def _publish(self) -> None:
        self._poses = {
            name: dict(
                zip(self._bodies[name].features,
                    map(float, self._bodies[name].pose)))
            for name in sorted(self._unmoved)
        }
        for name, readings in self._readings.items():
            self._poses.setdefault(name, {}).update(readings)

    def _switched(self, view: State) -> bool:
        """Whether a noise-free reading that is no pose has changed."""
        now = self._switches_of(view)
        return now.keys() != self._switches.keys() or any(
            abs(now[key] - first) > _SWITCHED
            for key, first in self._switches.items())

    def _switches_of(self, view: State) -> Dict[Tuple[str, str], float]:
        return {
            (obj.name, feat): float(view.get(obj, feat))
            for obj in view if obj.type.name not in EXACT_TYPES
            for feat in obj.type.feature_names
            if feat != "is_held" and not self._noise.is_pose(obj.type, feat)
            and self._noise.feature_sigma(obj.type, feat) <= 0.0
        }

    @staticmethod
    def _held(view: State, obj: Object) -> bool:
        return "is_held" in obj.type.feature_names and view.get(
            obj, "is_held") > 0.5

    @staticmethod
    def _hand_of(view: State) -> Optional[np.ndarray]:
        for obj in view:
            if obj.type.name in EXACT_TYPES:
                return _position(view, obj)
        return None
