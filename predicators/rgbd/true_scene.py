"""The harness's private link between tracked poses and the true features.

An arm that tracks poses from camera frames
(``predicators/rgbd/perception.py``) chooses its own frame on each
object, and its states hold no true feature. The skills and the task's
win rule read the true features. This module translates a state of the
arm's model for them. Each object's own frame is fixed to the true one
once per episode, from the first frame of the episode, where both poses
are known; after that a model state alone decides the translated pose.

Nothing here is for the agent. The agent holds tasks and options that
reach this module by a level number only, so no true value hangs on an
object it can read. What comes back to it is what a rehearsal already
reports: whether the skills ran and whether the plan won.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pybullet as p

from predicators.observation_noise import EXACT_TYPES
from predicators.rgbd import rule_facts
from predicators.rgbd.channel import HELD_FEATURE, is_tracked
from predicators.run.recording import sanitize_state
from predicators.structs import Action, Array, GroundAtom, Object, \
    ParameterizedOption, Predicate, State, StepOption, Task, TaskEvaluator, \
    Type
from predicators.utils import PyBulletState

_Pose = Tuple[Tuple[float, ...], Tuple[float, ...]]  # position, quaternion
_ANGLES = ("roll", "pitch", "yaw")
# How many translated states an evaluator keeps.
_MEMO_SIZE = 4096


def _pose_of(state: State, obj: Object) -> Optional[_Pose]:
    """The pose an object's features give; None for one without a place."""
    names = obj.type.feature_names
    if not {"x", "y", "z"} <= set(names):
        return None
    if "rot" in names:
        euler = (0.0, 0.0, float(state.get(obj, "rot")))
    else:
        euler = tuple(
            float(state.get(obj, f)) if f in names else 0.0
            for f in _ANGLES)  # type: ignore[assignment]
    place = tuple(float(state.get(obj, f)) for f in ("x", "y", "z"))
    return place, p.getQuaternionFromEuler(euler)


def _write_pose(state: State, obj: Object, pose: _Pose) -> None:
    names = obj.type.feature_names
    values = dict(zip(("x", "y", "z"), pose[0]))
    values.update(zip(_ANGLES, p.getEulerFromQuaternion(pose[1])))
    values["rot"] = values["yaw"]
    for feature, value in values.items():
        if feature in names:
            state.set(obj, feature, value)


class TrueScene:
    """One level's true features, and where each object's true frame sits in
    the frame the agent chose for it."""

    def __init__(self, true_state: State, tracked: State) -> None:
        self._true = sanitize_state(true_state)
        self._tracked = tracked.copy()
        own = {obj.name: obj for obj in tracked}
        # name -> the true frame in the agent's frame of the object.
        self._offsets: Dict[str, _Pose] = {}
        for obj in self._true:
            if obj.type.name in EXACT_TYPES or obj.name not in own:
                continue
            true_pose = _pose_of(self._true, obj)
            seen = _pose_of(tracked, own[obj.name])
            if true_pose is not None and seen is not None:
                self._offsets[obj.name] = p.multiplyTransforms(
                    *p.invertTransform(*seen), *true_pose)

    def to_true(self, state: State) -> State:
        """A model state with the true features' names and frames.

        The facts that the win rule reads
        (``predicators/rgbd/rule_facts.py``) come from the agent's
        features. Any other feature keeps its value at the start of the
        episode.
        """
        out = self._translate(state, self._true, self._offsets)
        own = {obj.name: obj for obj in state}
        for obj in out:
            if obj.name in own:
                rule_facts.write_true(out, obj, state, own[obj.name])
        return out

    def to_tracked(self, state: State) -> State:
        """The inverse of :meth:`to_true`."""
        inverse = {
            name: p.invertTransform(*offset)
            for name, offset in self._offsets.items()
        }
        return self._translate(state, self._tracked, inverse)

    @staticmethod
    def _translate(state: State, template: State,
                   offsets: Dict[str, _Pose]) -> State:
        own = {obj.name: obj for obj in state}
        out = State({
            obj: np.array(values, dtype=np.float64)
            for obj, values in template.data.items()
        })
        for obj in out:
            source = own.get(obj.name)
            if source is None:
                continue
            if obj.type.name in EXACT_TYPES:
                out.data[obj] = np.array(state[source], copy=True)
                continue
            pose = _pose_of(state, source)
            if pose is not None and obj.name in offsets:
                _write_pose(out, obj,
                            p.multiplyTransforms(*pose, *offsets[obj.name]))
            if HELD_FEATURE in obj.type.feature_names and \
                    HELD_FEATURE in source.type.feature_names:
                out.set(obj, HELD_FEATURE, state.get(source, HELD_FEATURE))
        return PyBulletState(out.data,
                             simulator_state=getattr(state, "simulator_state",
                                                     None),
                             latent=state.latent)

    def true_objects(self) -> Dict[str, Object]:
        """The level's objects with their true types, by name."""
        return {obj.name: obj for obj in self._true}


# level index -> its scene in the latest episode.
_SCENES: Dict[int, TrueScene] = {}
# The world an evaluator replays in, for each (model class, level).
_WORLD_CLASSES: Dict[Tuple[type, int], type] = {}
# The last model world wrapped, per level.
_WORLDS: Dict[int, Tuple[Any, Any]] = {}


def set_true_scene(level: int, true_state: State, tracked: State) -> None:
    """Fix a level's translation from one step where both states are known."""
    _SCENES[level] = TrueScene(true_state, tracked)


def clear_true_scenes() -> None:
    """Forget every level, at the start of a run."""
    _SCENES.clear()
    _WORLDS.clear()
    _WORLD_CLASSES.clear()


def _holds_tracked_poses(state: State) -> bool:
    return any(is_tracked(obj.type) for obj in state)


def _classifier(level: int, atom: GroundAtom) -> Callable[..., bool]:
    """The atom's own test on a translated state."""
    predicate, names = atom.predicate, [obj.name for obj in atom.objects]

    def holds(state: State, objects: Sequence[Object]) -> bool:
        del objects  # the atom is ground
        true_state = _SCENES[level].to_true(state)
        by_name = {obj.name: obj for obj in true_state}
        return predicate.holds(true_state, [by_name[n] for n in names])

    return holds


def _world_class(model_cls: type, level: int) -> type:
    """A class whose instances are worlds of ``model_cls`` that read and take
    states with the true features, for a win rule that replays a push."""
    key = (model_cls, level)
    if key in _WORLD_CLASSES:
        return _WORLD_CLASSES[key]

    class TranslatedWorld:
        """A model world behind the translation."""

        def __init__(self,
                     use_gui: bool = False,
                     world: Optional[Any] = None) -> None:
            self._world = (model_cls(
                use_gui=use_gui) if world is None else world)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._world, name)

        def _set_state(self, state: State) -> None:
            self._world._set_state(  # pylint: disable=protected-access
                _SCENES[level].to_tracked(state))

        def _get_state(self) -> State:
            # pylint: disable-next=protected-access
            return _SCENES[level].to_true(self._world._get_state())

        @property
        def probe_process_model_factory(self) -> Optional[Any]:
            """The rules to replay beside the engine: none, since a scene model
            holds its mechanisms itself."""
            factory = getattr(self._world, "probe_process_model_factory", None)
            assert factory is None
            return factory

    _WORLD_CLASSES[key] = TranslatedWorld
    return TranslatedWorld


def _world(level: int, sim_env: Optional[Any]) -> Optional[Any]:
    """``sim_env`` behind the translation; the same object while the world is
    the same, since an evaluator keys its verdicts on it."""
    if sim_env is None:
        return None
    last = _WORLDS.get(level)
    if last is None or last[0] is not sim_env:
        cls: Any = _world_class(type(sim_env), level)
        last = (sim_env, cls(world=sim_env))
        _WORLDS[level] = last
    return last[1]


class TrackedEvaluator(TaskEvaluator):
    """A task's own evaluator, on states that hold tracked poses."""

    def __init__(self, goal: Set[GroundAtom], inner: TaskEvaluator,
                 level: int) -> None:
        super().__init__(goal)
        self._inner = inner
        self._level = level

    def _states(self, states: Sequence[State]) -> List[State]:
        """The translated states; the same list for the same states, since an
        evaluator keys its verdicts on it."""
        memo = _memo(self._level)
        key = tuple(id(s) for s in states)
        if memo.key != key:
            memo.states = [memo.true_state(s) for s in states]
            memo.key = key
            memo.kept = list(states)
        return memo.states

    def terminated(self, state: State) -> bool:
        return self._inner.terminated(_memo(self._level).true_state(state))

    def terminated_trajectory(self, states: Sequence[State]) -> bool:
        return self._inner.terminated_trajectory(self._states(states))

    def reward(self,
               states: Sequence[State],
               step_options: Optional[Sequence[StepOption]],
               sim_env: Optional[Any] = None) -> float:
        return self._inner.reward(self._states(states), step_options,
                                  _world(self._level, sim_env))

    def solved(self,
               states: Sequence[State],
               step_options: Optional[Sequence[StepOption]],
               sim_env: Optional[Any] = None) -> bool:
        return self._inner.solved(self._states(states), step_options,
                                  _world(self._level, sim_env))

    def _certify(self,
                 states: Sequence[State],
                 step_options: Optional[Sequence[StepOption]],
                 sim_env: Optional[Any] = None) -> Tuple[bool, str]:
        # pylint: disable-next=protected-access
        return self._inner._certify(self._states(states), step_options,
                                    _world(self._level, sim_env))

    def verdict_note(self,
                     states: Sequence[State],
                     step_options: Optional[Sequence[StepOption]],
                     sim_env: Optional[Any] = None) -> str:
        return self._inner.verdict_note(self._states(states), step_options,
                                        _world(self._level, sim_env))

    def replay_unchecked(self,
                         states: Sequence[State],
                         step_options: Optional[Sequence[StepOption]],
                         sim_env: Optional[Any] = None) -> bool:
        return self._inner.replay_unchecked(self._states(states), step_options,
                                            _world(self._level, sim_env))

    def objective_description(self) -> str:
        return self._inner.objective_description()


class _Memo:
    """The states a level's evaluator translated last.

    It holds the model states too, so an id stays that state's.
    """

    def __init__(self, scene: TrueScene) -> None:
        self.scene = scene
        self.key: Tuple[int, ...] = ()
        self.kept: List[State] = []
        self.states: List[State] = []
        self._by_id: Dict[int, Tuple[State, State]] = {}

    def true_state(self, state: State) -> State:
        """``state`` translated, kept for the next question about it."""
        found = self._by_id.get(id(state))
        if found is None or found[0] is not state:
            if len(self._by_id) >= _MEMO_SIZE:
                self._by_id.clear()
            found = (state, self.scene.to_true(state))
            self._by_id[id(state)] = found
        return found[1]


_MEMOS: Dict[int, _Memo] = {}


def _memo(level: int) -> _Memo:
    scene = _SCENES[level]
    memo = _MEMOS.get(level)
    if memo is None or memo.scene is not scene:
        memo = _MEMOS[level] = _Memo(scene)
    return memo


def tracked_task(task: Task, init: State, level: int) -> Task:
    """``task`` as an arm that tracks poses holds it: from its own initial
    state, with goal atoms and a win rule that read its states."""
    types: Dict[str, Type] = {obj.type.name: obj.type for obj in init}
    objects = {obj.name: obj for obj in init}
    goal = set()
    for atom in task.goal:
        predicate = Predicate(atom.predicate.name,
                              [types[obj.type.name] for obj in atom.objects],
                              _classifier(level, atom))
        goal.add(GroundAtom(predicate,
                            [objects[o.name] for o in atom.objects]))
    inner = task.evaluator or TaskEvaluator(task.goal)
    return replace(task,
                   init=init,
                   goal=goal,
                   evaluator=TrackedEvaluator(goal, inner, level))


def skills_on_tracked_states(
        options: Set[ParameterizedOption],
        level_of: Callable[[], int]) -> Set[ParameterizedOption]:
    """The skills, able to run in a model whose states hold tracked poses.

    A skill plans its motion around the objects from their true shapes
    and frames, so it gets each state translated. A true state passes
    through as it is.
    """
    last: List[Tuple[State, TrueScene, State]] = []

    def translated(state: State) -> State:
        if not _holds_tracked_poses(state):
            return state
        scene = _SCENES[level_of()]
        if not last or last[0][0] is not state or last[0][1] is not scene:
            last[:] = [(state, scene, scene.to_true(state))]
        return last[0][2]

    def wrap(option: ParameterizedOption) -> ParameterizedOption:

        def policy(state: State, memory: Dict, objects: Sequence[Object],
                   params: Array) -> Action:
            return option.policy(translated(state), memory, objects, params)

        def initiable(state: State, memory: Dict, objects: Sequence[Object],
                      params: Array) -> bool:
            return option.initiable(translated(state), memory, objects, params)

        def terminal(state: State, memory: Dict, objects: Sequence[Object],
                     params: Array) -> bool:
            return option.terminal(translated(state), memory, objects, params)

        return replace(option,
                       policy=policy,
                       initiable=initiable,
                       terminal=terminal)

    return {wrap(option) for option in options}
