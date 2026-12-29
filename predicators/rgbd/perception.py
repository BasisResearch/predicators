"""The agent's own perception: from camera frames to object features.

With ``CFG.continual_rgbd_perception`` a modelling arm writes
``./perception.py`` in its sandbox. Its function ``track`` turns each
frame into a pose per object, and into any other features the agent
names in ``FEATURES``. The harness runs it over every recorded frame, in
order, and gives the results to the arm as its observed states: the fit,
the belief and the rehearsals read those and never the true ones.

With ``CFG.continual_rgbd_history`` ``track`` also gets the episode so
far as a tuple of :class:`PastStep`. Which objects the cameras see is
then decided here, from the masks, and not by the agent's code. A file
that reads the actions runs a second time without them, so that a value
that comes from a command, and not from the images, is found.
"""
from __future__ import annotations

import functools
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, \
    Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from predicators.observation_noise import SEEN_FEATURE, fixed_objects
from predicators.rgbd import rgbd_tools, rule_facts
from predicators.rgbd.channel import HELD_FEATURE, MASK_FEATURE, \
    POSE_FEATURES, colour_features
from predicators.settings import CFG

PERCEPTION_FILE = "perception.py"
_ENTRY_POINT = "track"
_OWN_FEATURES = "FEATURES"
# Names with a meaning of their own in every tracked state, and ``rot``,
# which the engine wrapper would take for the whole orientation.
_RESERVED = {*POSE_FEATURES, HELD_FEATURE, MASK_FEATURE, "rot"}
Poses = Dict[str, Dict[str, float]]
# An object is unseen only below this share of the most pixels it has had in
# the episode: a small object never has many.
_UNSEEN_SHARE = 0.1
# How far a value may lie from the one found without the actions: the assumed
# pose errors, and this share of any other value.
_SAME_SHARE = 0.05
# How many earlier frames stay in memory; ``track`` mostly reads the last few.
_FRAMES_KEPT = 8


class PerceptionError(Exception):
    """The agent's perception file cannot be used, or failed on a frame."""


class Frame(NamedTuple):
    """What ``track`` is given about one step."""
    views: List[rgbd_tools.View]
    mask_ids: Dict[str, int]
    robot: Dict[str, float]
    type_of: Dict[str, str]  # object name -> type name
    path: str = ""  # the frame file


class Command(NamedTuple):
    """What the robot was told at one step."""
    action: np.ndarray
    skill: Optional[Dict[str, Any]]  # the skill it came from


@functools.lru_cache(maxsize=_FRAMES_KEPT)
def _stored_views(path: str) -> Tuple[rgbd_tools.View, ...]:
    """The images of an earlier frame; read-only, as several steps share
    them."""
    views = tuple(rgbd_tools.load_frame(path))
    for view in views:
        for array in (view.rgb, view.depth, view.mask):
            array.setflags(write=False)
    return views


class PastStep:
    """An earlier step of the episode, as ``track`` reads it."""

    def __init__(self, frame: Frame, result: Poses, command: Optional[Command],
                 on_action: Callable[[], None]) -> None:
        self._path = frame.path
        self._mask_ids = frame.mask_ids
        self._robot = frame.robot
        self._result = result
        self._command = command
        self._on_action = on_action

    @property
    def views(self) -> List[rgbd_tools.View]:
        """The images, loaded from the frame file when they are read."""
        return list(_stored_views(self._path))

    @property
    def mask_ids(self) -> Dict[str, int]:
        """Object name -> mask id."""
        return dict(self._mask_ids)

    @property
    def robot(self) -> Dict[str, float]:
        """The robot's readings."""
        return dict(self._robot)

    @property
    def result(self) -> Poses:
        """The object features that stand for this step."""
        return _copied(self._result)

    @property
    def action(self) -> Optional[np.ndarray]:
        """The action commanded at this step, which led to the next frame; None
        in the run without actions."""
        self._on_action()
        return None if self._command is None else np.array(
            self._command.action)

    @property
    def skill(self) -> Optional[Dict[str, Any]]:
        """The ``name``, ``objects`` and ``params`` of the skill the action
        came from; None without one, and in the run without actions."""
        self._on_action()
        if self._command is None or self._command.skill is None:
            return None
        return {
            key: self._command.skill[key]
            for key in ("name", "objects", "params")
        }


def _copied(poses: Poses) -> Poses:
    return {name: dict(pose) for name, pose in poses.items()}


def _own_features(declared: Any,
                  known_types: Iterable[str]) -> Dict[str, Tuple[str, ...]]:
    """The agent's own features per type name, checked."""
    known = set(known_types)
    reserved = _RESERVED | ({SEEN_FEATURE} if CFG.continual_rgbd_history else
                            set()) | set(colour_features())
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
        clash = sorted(reserved & set(names))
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
        self._source = (code, filename)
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
        self._known_types = tuple(known_types)
        self.features = _own_features(namespace.get(_OWN_FEATURES, {}),
                                      self._known_types)
        lacking = rule_facts.missing(facts or {}, self.features)
        if lacking:
            raise PerceptionError(f"`{_OWN_FEATURES}` lacks what the win rule "
                                  f"reads: {', '.join(lacking)}")

    def fresh(self) -> Perception:
        """The same version, which has seen no frame yet."""
        code, filename = self._source
        return Perception(code, self._known_types, filename)

    def poses(
        self,
        frame: Frame,
        previous: Optional[Poses],
        history: Sequence[PastStep] = ()) -> Poses:
        """The pose and own features of every object of ``frame``.

        An object that ``track`` leaves out keeps its previous ones.
        ``history`` holds the episode's earlier steps, oldest first.
        """
        extra = (tuple(history), ) if CFG.continual_rgbd_history else ()
        try:
            found = self._track(
                frame.views, dict(frame.mask_ids), dict(frame.robot),
                None if previous is None else _copied(previous), *extra)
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


@dataclass
class _Track:
    """One pass of a perception version over one episode."""
    perception: Perception
    # The features at each step so far.
    poses: List[Poses] = field(default_factory=list)
    history: List[PastStep] = field(default_factory=list)
    # Object name -> the most pixels it has had.
    most_pixels: Dict[str, int] = field(default_factory=dict)
    # Whether ``track`` has read an action.
    reads_actions: bool = False
    # The last frame, without its images.
    last_frame: Frame = Frame([], {}, {}, {})
    # The steps on which ``track`` failed.
    failed: Set[int] = field(default_factory=set)

    def note_action(self) -> None:
        """``track`` read an action."""
        self.reads_actions = True


class PoseTracks:
    """The poses one perception version gives for each recorded episode."""

    def __init__(self, perception: Perception) -> None:
        self.perception = perception
        # (level, episode) -> the pass over it so far, and the one without
        # the actions of an episode in which ``track`` read them.
        self._tracks: Dict[Tuple[int, int], _Track] = {}
        self._blind_tracks: Dict[Tuple[int, int], _Track] = {}
        # What went wrong last, and on how many frames; the poses before
        # the failure were kept there.
        self.failures = 0
        self.last_failure = ""
        # Object name -> on how many frames no camera saw it.
        self.unseen: Dict[str, int] = {}
        # "object.feature" of an object in view -> on how many frames the
        # pass without the actions gave another value, and the first of them.
        self.from_actions: Dict[str, Tuple[int, str]] = {}
        # On how many frames ``track`` failed only without the actions.
        self.blind_failures = 0

    def poses(self,
              level: int,
              episode: int,
              step: int,
              load: Callable[[int], Frame],
              command: Optional[Callable[[int], Command]] = None) -> Poses:
        """The poses at ``step``; ``load`` reads the frame of a step, and
        ``command`` what the robot was told at one.

        A frame that ``track`` fails on keeps the poses before it, and
        on an episode's first frame each object stands at the middle of
        its points.
        """
        key = (level, episode)
        track = self._tracks.setdefault(key, _Track(self.perception))
        while len(track.poses) <= step:
            index = len(track.poses)
            error = self._advance(track, load(index), command)
            if error is not None:
                self.failures += 1
                self.last_failure = (f"level {level + 1}, episode {episode}, "
                                     f"step {index}: {error}")
                logging.warning("[rgbd] perception failed at %s",
                                self.last_failure)
            for name, pose in track.poses[index].items():
                if pose.get(SEEN_FEATURE) == 0.0:
                    self.unseen[name] = self.unseen.get(name, 0) + 1
        if track.reads_actions:
            self._run_without_actions(key, load)
        return track.poses[step]

    def _advance(self, track: _Track, frame: Frame,
                 command: Optional[Callable[[int], Command]]) -> Optional[str]:
        """Run ``track`` over the next frame; what went wrong, if anything."""
        index = len(track.poses)
        previous = track.poses[-1] if track.poses else None
        if previous is not None and CFG.continual_rgbd_history:
            told = None if command is None else command(index - 1)
            track.history.append(
                PastStep(track.last_frame, previous, told, track.note_action))
        error = None
        try:
            poses = track.perception.poses(frame, previous, track.history)
        except PerceptionError as e:
            error = str(e)
            track.failed.add(index)
            poses = self._middles(frame) if previous is None else _copied(
                previous)
        for name in fixed_objects():
            if previous is not None:
                # A fixed part stands where the first frame showed it.
                poses[name] = dict(previous[name])
            poses[name][HELD_FEATURE] = 0.0
        if colour_features():
            first = _mean_colours(frame) if previous is None else previous
            for name, pose in poses.items():
                pose.update({f: first[name][f] for f in colour_features()})
        if CFG.continual_rgbd_history:
            _mark_seen(poses, frame, track.most_pixels)
            # The next step reads the images from the file.
            track.last_frame = frame._replace(views=[])
        track.poses.append(poses)
        return error

    def _run_without_actions(self, key: Tuple[int, int],
                             load: Callable[[int], Frame]) -> None:
        """Bring the pass without the actions up to the other one, and note
        where an object in view gets other values."""
        track = self._tracks[key]
        blind = self._blind_tracks.get(key)
        if blind is None:
            blind = self._blind_tracks[key] = _Track(self.perception.fresh())
        while len(blind.poses) < len(track.poses):
            index = len(blind.poses)
            self._advance(blind, load(index), None)
            if index in blind.failed:
                self.blind_failures += index not in track.failed
                continue
            for name, pose in track.poses[index].items():
                if pose[SEEN_FEATURE] == 0.0:
                    continue
                other = blind.poses[index][name]
                for feature in _differences(pose, other):
                    count, first = self.from_actions.get(
                        f"{name}.{feature}", (0, ""))
                    if not count:
                        first = (f"level {key[0] + 1}, episode {key[1]}, "
                                 f"step {index}")
                        if feature in pose:
                            first += (f": {pose[feature]:.4g} with them, "
                                      f"{other[feature]:.4g} without")
                    self.from_actions[f"{name}.{feature}"] = (count + 1, first)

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


def _mean_colours(frame: Frame) -> Poses:
    """The mean colour of each object's pixels over all cameras, 0 to 1; 0 for
    an object that no camera sees."""
    out = {}
    for name, mask_id in frame.mask_ids.items():
        pixels = np.concatenate(
            [view.rgb[view.mask == mask_id] for view in frame.views])
        mean = pixels.mean(axis=0) / 255.0 if len(pixels) else np.zeros(3)
        out[name] = dict(zip(colour_features(), map(float, mean)))
    return out


def _mark_seen(poses: Poses, frame: Frame, most_pixels: Dict[str,
                                                             int]) -> None:
    """Write into ``poses`` whether the cameras see each object."""
    counts: np.ndarray = np.zeros(max(frame.mask_ids.values(), default=0) + 1,
                                  dtype=int)
    for view in frame.views:
        counts += np.bincount(view.mask.ravel(),
                              minlength=len(counts))[:len(counts)]
    for name, mask_id in frame.mask_ids.items():
        pixels = int(counts[mask_id])
        most_pixels[name] = max(most_pixels.get(name, 0), pixels)
        unseen = pixels == 0 or (pixels < CFG.continual_rgbd_unseen_pixels and
                                 pixels < _UNSEEN_SHARE * most_pixels[name])
        poses[name][SEEN_FEATURE] = 0.0 if unseen else 1.0


def _differences(one: Mapping[str, float], other: Mapping[str,
                                                          float]) -> List[str]:
    """The features in which two results for an object differ by more than the
    errors assumed of them; "orientation" for the three angles."""
    found = []
    for feature, value in one.items():
        if feature in ("roll", "pitch", "yaw", SEEN_FEATURE):
            continue
        slack = CFG.continual_rgbd_pose_sigma if feature in POSE_FEATURES \
            else _SAME_SHARE * max(abs(value), abs(other[feature]))
        if abs(value - other[feature]) > slack:
            found.append(feature)
    turns = [
        Rotation.from_euler("xyz", [pose[f] for f in ("roll", "pitch", "yaw")])
        for pose in (one, other)
    ]
    if (turns[0].inv() *
            turns[1]).magnitude() > CFG.continual_rgbd_angle_sigma:
        found.append("orientation")
    return found
