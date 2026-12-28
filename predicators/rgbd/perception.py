"""The agent's own perception: from camera frames to object features.

With ``CFG.continual_rgbd_perception`` a modelling arm writes
``./perception.py`` in its sandbox. Its function ``track`` turns each
frame into a pose per object, and into any other features the agent
names in ``FEATURES``. The harness runs it over every recorded frame, in
order, and gives the results to the arm as its observed states: the fit,
the belief and the rehearsals read those and never the true ones.
"""
from __future__ import annotations

import hashlib
import logging
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, \
    Optional, Tuple

import numpy as np

from predicators.rgbd import rgbd_tools, rule_facts
from predicators.rgbd.channel import HELD_FEATURE, MASK_FEATURE, POSE_FEATURES

PERCEPTION_FILE = "perception.py"
_ENTRY_POINT = "track"
_OWN_FEATURES = "FEATURES"
# Names with a meaning of their own in every tracked state, and ``rot``,
# which the engine wrapper would take for the whole orientation.
_RESERVED = {*POSE_FEATURES, HELD_FEATURE, MASK_FEATURE, "rot"}
Poses = Dict[str, Dict[str, float]]


class PerceptionError(Exception):
    """The agent's perception file cannot be used, or failed on a frame."""


class Frame(NamedTuple):
    """What ``track`` is given about one step."""
    views: List[rgbd_tools.View]
    mask_ids: Dict[str, int]
    robot: Dict[str, float]
    type_of: Dict[str, str]  # object name -> type name


def _own_features(declared: Any,
                  known_types: Iterable[str]) -> Dict[str, Tuple[str, ...]]:
    """The agent's own features per type name, checked."""
    known = set(known_types)
    if not isinstance(declared, Mapping):
        raise PerceptionError(f"`{_OWN_FEATURES}` is no dictionary")
    out = {}
    for type_name, names in declared.items():
        if type_name not in known:
            raise PerceptionError(f"`{_OWN_FEATURES}` names the type "
                                  f"{type_name!r}, which no object has")
        if isinstance(names, str) or not all(
                isinstance(n, str) and n.isidentifier() for n in names):
            raise PerceptionError(f"`{_OWN_FEATURES}[{type_name!r}]` must be "
                                  "a list of feature names")
        clash = sorted(_RESERVED & set(names))
        if clash or len(set(names)) != len(names):
            raise PerceptionError(f"`{_OWN_FEATURES}[{type_name!r}]` repeats "
                                  f"or redefines a feature: {clash or names}")
        out[str(type_name)] = tuple(names)
    return out


class Perception:
    """One version of the agent's ``perception.py``."""

    def __init__(
        self,
        code: str,
        known_types: Iterable[str],
        filename: str = PERCEPTION_FILE,
        facts: Optional[Mapping[str, Mapping[str, rule_facts.RuleFact]]] = None
    ) -> None:
        self.digest = hashlib.sha256(code.encode()).hexdigest()
        namespace: Dict[str, Any] = {
            "np": np,
            "rgbd_tools": rgbd_tools,
            "__name__": "perception",
            "__file__": filename,
        }
        try:
            exec(compile(code, filename, "exec"), namespace)  # pylint: disable=exec-used
        except Exception as e:  # pylint: disable=broad-except
            raise PerceptionError(f"{type(e).__name__}: {e}") from e
        track = namespace.get(_ENTRY_POINT)
        if not callable(track):
            raise PerceptionError(f"it defines no function `{_ENTRY_POINT}`")
        self._track: Callable[..., Any] = track
        self.features = _own_features(namespace.get(_OWN_FEATURES, {}),
                                      known_types)
        lacking = rule_facts.missing(facts or {}, self.features)
        if lacking:
            raise PerceptionError(f"`{_OWN_FEATURES}` lacks what the win rule "
                                  f"reads: {', '.join(lacking)}")

    def poses(self, frame: Frame, previous: Optional[Poses]) -> Poses:
        """The pose and own features of every object of ``frame``.

        An object that ``track`` leaves out keeps its previous ones.
        """
        try:
            found = self._track(
                frame.views, dict(frame.mask_ids), dict(frame.robot),
                None if previous is None else
                {name: dict(pose)
                 for name, pose in previous.items()})
            return self._checked(found, frame, previous)
        except PerceptionError:
            raise
        except Exception as e:  # pylint: disable=broad-except
            raise PerceptionError(f"{type(e).__name__}: {e}") from e

    def _checked(self, found: Any, frame: Frame,
                 previous: Optional[Poses]) -> Poses:
        if not isinstance(found, Mapping):
            raise PerceptionError(f"`{_ENTRY_POINT}` returned no dictionary")
        unknown = sorted(set(found) - set(frame.mask_ids))
        if unknown:
            raise PerceptionError(f"it returned poses for {unknown}, which "
                                  "the state does not list")
        out: Poses = {}
        for name in frame.mask_ids:
            pose = found.get(name)
            if pose is None:
                if previous is None:
                    raise PerceptionError(
                        f"it returned no pose for {name} on the first frame "
                        "of an episode")
                out[name] = dict(previous[name])
                continue
            needed = (*POSE_FEATURES,
                      *self.features.get(frame.type_of[name], ()))
            missing = [f for f in needed if f not in pose]
            if missing:
                raise PerceptionError(f"its result for {name} lacks {missing}")
            values = {f: float(pose[f]) for f in needed}
            values[HELD_FEATURE] = float(pose.get(HELD_FEATURE, 0.0))
            if not all(np.isfinite(v) for v in values.values()):
                raise PerceptionError(f"its result for {name} is not finite")
            out[name] = values
        return out


class PoseTracks:
    """The poses one perception version gives for each recorded episode."""

    def __init__(self, perception: Perception) -> None:
        self.perception = perception
        # (level, episode) -> the poses at each step so far.
        self._tracks: Dict[Tuple[int, int], List[Poses]] = {}
        # What went wrong last, and on how many frames; the poses before
        # the failure were kept there.
        self.failures = 0
        self.last_failure = ""

    def poses(self, level: int, episode: int, step: int,
              load: Callable[[int], Frame]) -> Poses:
        """The poses at ``step``; ``load`` reads the frame of a step.

        A frame that ``track`` fails on keeps the poses before it, and
        on an episode's first frame each object stands at the middle of
        its points.
        """
        track = self._tracks.setdefault((level, episode), [])
        while len(track) <= step:
            index = len(track)
            previous = track[-1] if track else None
            frame = load(index)
            try:
                track.append(self.perception.poses(frame, previous))
            except PerceptionError as e:
                self.failures += 1
                self.last_failure = (f"level {level + 1}, episode {episode}, "
                                     f"step {index}: {e}")
                logging.warning("[rgbd] perception failed at %s",
                                self.last_failure)
                track.append(
                    self._middles(frame) if previous is None else previous)
        return track[step]

    def _middles(self, frame: Frame) -> Poses:
        """Each object upright at the middle of its points."""
        out = {}
        for name, mask_id in frame.mask_ids.items():
            points = rgbd_tools.object_points(frame.views, mask_id)
            middle = points.mean(axis=0) if len(points) else np.zeros(3)
            own = self.perception.features.get(frame.type_of[name], ())
            out[name] = {
                **dict.fromkeys((*POSE_FEATURES, HELD_FEATURE, *own), 0.0),
                **dict(zip("xyz", map(float, middle)))
            }
        return out
