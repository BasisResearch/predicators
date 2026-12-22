"""Domain-general pick, place, push and move-to: the factory skills, with no
task knowledge.

Each environment's own (composite) skills wrap the skill factories with
a function that reads the target from the state: where a jug's handle
is, which way a switch slides. This module wraps the same factories with
a function that reads the target from the skill's own parameters. The
motion is the same, and it is the same in every environment; the agent
supplies the grasp pose, the release pose and the push stroke itself:

- ``MoveTo(robot)[x, y, z, yaw, travel_z]`` -- move above ``(x, y)`` at
  ``travel_z``, descend so that the held object's centre (the hand,
  when it holds nothing) is at the pose, and stay there. The fingers
  keep their width. A ``Wait`` after it holds the hand at the pose, and
  a second ``MoveTo`` takes it back up.
- ``Pick(robot)[x, y, z, yaw, travel_z, descend_fingers]`` -- move
  above ``(x, y)`` at ``travel_z`` with open fingers, set the fingers
  to ``descend_fingers``, descend to ``z``, close the fingers and lift
  3 cm.
- ``Place(robot)[x, y, z, yaw, travel_z]`` -- carry the held object at
  ``travel_z`` until its centre is above ``(x, y)``, lower the hand
  to ``z``, open the fingers and retreat straight up
  to ``travel_z``.
- ``Push(robot)[x, y, z, yaw, travel_z, push_distance]`` -- with closed
  fingers, descend to ``(x, y, z)`` and move the hand ``push_distance``
  along ``yaw``. A push that moves at least 2 cm and then stops
  against what it pushes is complete.
- ``Release(robot)[travel_z]`` -- open the fingers where the hand is and
  retreat straight up to ``travel_z``. It works from any pose, also when
  the hand or what it holds is pressed against something, where a skill
  that starts with a planned move cannot start.
- ``Wait(robot)[steps]`` -- the shared wait skill.

The parameters of each skill, in order:

- ``MoveTo``: ``x``, ``y``, ``z`` (where the centre of the held object
  goes, or the hand when it holds nothing), ``yaw`` (turn of the hand
  about the vertical axis), ``travel_z`` (travel height before the
  descent).
- ``Pick``: ``x``, ``y``, ``z`` (where the hand closes), ``yaw``,
  ``travel_z``, ``descend_fingers`` (value of the robot's fingers
  feature on the way down; the highest value is fully open).
- ``Place``: ``x``, ``y`` (where the centre of the held object goes),
  ``z`` (height of the hand when the fingers open), ``yaw``,
  ``travel_z``.
- ``Push``: ``x``, ``y``, ``z`` (where the hand comes down and the push
  starts), ``yaw`` (direction of the push: the hand moves along
  ``(sin(yaw), cos(yaw))``), ``travel_z``, ``push_distance`` (length of
  the push).
- ``Release``: ``travel_z``.
- ``Wait``: ``steps``.

Positions span the environment's workspace (the Push start and the
MoveTo target may lie a little outside it in x and y), yaw spans two
full turns and is wrapped, and
``descend_fingers`` spans the closed and the open finger value. Poses
are in the world frame, in metres and radians, so the agent reads them
off its (possibly noisy) observations; nothing here reads a target
object's pose out of the true state.

The skills make no choice for the agent beyond the motion: the lift
after a grasp is 3 cm, Pick does not check that the object rose, and
Place does not lower until contact. A Pick that ends with nothing in the
hand fails.

Selected with ``CFG.skill_library = "general"``. It is built on the same
skill configuration as the primitive library, so every environment that
supports that one can build it.
"""

from typing import Any, List, Sequence, Set, Tuple

import numpy as np

from predicators import utils
from predicators.ground_truth_models.skill_factories.base import SkillConfig, \
    build_params_space
from predicators.ground_truth_models.skill_factories.move_to import \
    create_move_to_skill
from predicators.ground_truth_models.skill_factories.pick import \
    create_pick_skill
from predicators.ground_truth_models.skill_factories.place import \
    create_place_skill, create_release_skill
from predicators.ground_truth_models.skill_factories.primitives import \
    _env_workspace  # pylint: disable=protected-access
from predicators.ground_truth_models.skill_factories.push import \
    create_push_skill
from predicators.ground_truth_models.skill_factories.wait import \
    create_wait_option
from predicators.structs import Array, Object, ParameterizedOption, State, Type

# Skill names of the general library, in the order the digest lists them
# (alphabetical, as render_options_digest sorts).
GENERAL_SKILL_NAMES = ("MoveTo", "Pick", "Place", "Push", "Release", "Wait")

# Angles are wrapped to -pi..pi inside the skills, so the range is a full
# turn each way: rot + pi / 2 of any object is a valid yaw as it is.
_ANGLE_BOUNDS = (-2 * np.pi, 2 * np.pi)
# Where travel_z is in the parameters of every skill that has it.
_TRAVEL_Z_INDEX = 4
# Where descend_fingers is in the Pick parameters.
_DESCEND_FINGERS_INDEX = 5
# Where push_distance is in the Push parameters, and its upper bound.
_PUSH_DISTANCE_INDEX = 5
_MAX_PUSH_DISTANCE = 0.3
# A push that stops before its end point counts as done when the hand
# has moved at least this far from the start point.
_MIN_PUSH_PROGRESS = 0.02
# A push starts behind the thing it pushes, which can stand at the edge
# of the workspace: the start point may lie this far outside it.
_PUSH_START_MARGIN = 0.1
# MoveTo places the centre of a held object, which can be wanted at the
# edge of the workspace with the hand inside it: the target may lie this
# far outside the workspace in x and y.
_MOVE_TO_MARGIN = 0.05
# How far Pick lifts after the grasp. The factory's 1 cm default can
# leave the hand grazing a close neighbour of the picked object.
_PICK_LIFT = 0.03

_YAW_NOTE = ("radians, in the convention of an object's rot feature: give "
             "an object's rot to line the hand up with that object")


def _pose_from_params(
    state: State,
    objects: Sequence[Object],
    params: Array,
    config: SkillConfig,
) -> Tuple[float, float, float, float]:
    """The ``(x, y, z, yaw)`` the caller gave as the first four params."""
    del state, objects, config
    x, y, z, yaw = (float(v) for v in params[:4])
    return x, y, z, float(np.arctan2(np.sin(yaw), np.cos(yaw)))


def _held_centre_pose_from_params(
    state: State,
    objects: Sequence[Object],
    params: Array,
    config: SkillConfig,
) -> Tuple[float, float, float, float]:
    """The hand pose that puts the held object's centre at the pose given as
    params; the pose itself when the hand holds nothing."""
    x, y, z, yaw = _pose_from_params(state, objects, params, config)
    robot = objects[0]
    held = utils.held_object(state)
    if held is None:
        return x, y, z, yaw
    return (x + state.get(robot, "x") - state.get(held, "x"),
            y + state.get(robot, "y") - state.get(held, "y"),
            z + state.get(robot, "z") - state.get(held, "z"), yaw)


def _descend_fingers_from_params(
    state: State,
    objects: Sequence[Object],
    params: Array,
    config: SkillConfig,
) -> float:
    """The finger value for the descent, as the caller gave it.

    The pick factory adds a slack to an object's half-width; it is taken
    off here so that the fingers go to the value given.
    """
    del state, objects
    slack = 0.5 * float(np.sqrt(config.move_to_pose_tol))
    return float(params[_DESCEND_FINGERS_INDEX]) - slack


def _push_distance_from_params(params: Array) -> float:
    return float(params[_PUSH_DISTANCE_INDEX])


def _push_moved_from_start(
    state: State,
    objects: Sequence[Object],
    params: Array,
    config: SkillConfig,
) -> bool:
    """Whether the hand has moved along the push from its start point.

    A push that asks for more distance than the pushed part can travel
    moves the part to its stop and then makes no more progress. That
    push did its work, so it counts as done. A hand that something stops
    at the start point has pushed nothing, and that push fails.
    """
    x, y, _, yaw = _pose_from_params(state, objects, params, config)
    moved = ((state.get(objects[0], "x") - x) * np.sin(yaw) +
             (state.get(objects[0], "y") - y) * np.cos(yaw))
    needed = min(_MIN_PUSH_PROGRESS, 0.5 * _push_distance_from_params(params))
    return bool(moved >= needed)


def _travel_z_from_params(params: Array, config: SkillConfig) -> float:
    del config
    return float(params[_TRAVEL_Z_INDEX])


def create_general_skills(
    config: SkillConfig,
    robot_type: Type,
    workspace: Sequence[Tuple[float, float]],
    finger_range: Tuple[float, float],
) -> Set[ParameterizedOption]:
    """The full general library for one environment.

    ``workspace`` is the ``(low, high)`` range of the hand's x, y and z.
    ``finger_range`` is the (closed, open) range of the robot's fingers
    feature.
    """
    fingers_lo, fingers_hi = sorted(finger_range)
    (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = workspace
    travel_z = ("travel_z (world z the hand travels at before it descends; "
                "it must clear everything on the way, the target included)",
                z_lo, z_hi)
    pick_params: List[Tuple[str, float, float]] = [
        ("x (world x of the grasp: where the hand closes)", x_lo, x_hi),
        ("y (world y of the grasp)", y_lo, y_hi),
        ("z (world z of the hand when it closes; too low puts the hand in "
         "contact with the object or its support, too high closes the "
         "fingers on nothing)", z_lo, z_hi),
        (f"yaw (turn of the hand about the vertical axis; {_YAW_NOTE})",
         *_ANGLE_BOUNDS),
        travel_z,
        ("descend_fingers (value of the robot's fingers feature that the "
         "hand holds on the way down to the grasp; the highest value is "
         "fully open, a lower value keeps the fingers closer to the "
         "object and clear of things that stand next to it, and a value "
         "below the object's half-width makes the fingers land on top "
         "of it)", fingers_lo, fingers_hi),
    ]
    place_params: List[Tuple[str, float, float]] = [
        ("x (world x for the centre of the held object)", x_lo, x_hi),
        ("y (world y for the centre of the held object)", y_lo, y_hi),
        ("z (world z of the hand, not of the held object, when the fingers "
         "open; the object drops from there to its support)", z_lo, z_hi),
        (f"yaw (turn of the hand at the release; {_YAW_NOTE})",
         *_ANGLE_BOUNDS),
        travel_z,
    ]
    push_params: List[Tuple[str, float, float]] = [
        ("x (world x where the hand comes down and the push starts)",
         x_lo - _PUSH_START_MARGIN, x_hi + _PUSH_START_MARGIN),
        ("y (world y where the push starts)", y_lo - _PUSH_START_MARGIN,
         y_hi + _PUSH_START_MARGIN),
        ("z (world z of the hand during the push)", z_lo, z_hi),
        ("yaw (direction of the push, radians: the hand moves along "
         "(sin(yaw), cos(yaw)) in the x-y plane)", *_ANGLE_BOUNDS),
        travel_z,
        ("push_distance (how far the hand moves along the push direction "
         "from the start point, in metres)", 0.0, _MAX_PUSH_DISTANCE),
    ]
    move_to_params: List[Tuple[str, float, float]] = [
        ("x (world x for the centre of the held object, or for the hand "
         "when it holds nothing)", x_lo - _MOVE_TO_MARGIN,
         x_hi + _MOVE_TO_MARGIN),
        ("y (world y for the same point)", y_lo - _MOVE_TO_MARGIN,
         y_hi + _MOVE_TO_MARGIN),
        ("z (world z for the same point)", z_lo, z_hi),
        (f"yaw (turn of the hand about the vertical axis; {_YAW_NOTE})",
         *_ANGLE_BOUNDS),
        travel_z,
    ]
    move_to_space, move_to_description = build_params_space(move_to_params)
    return {
        create_move_to_skill(name="MoveTo",
                             types=[robot_type],
                             params_space=move_to_space,
                             config=config,
                             get_target_pose_fn=_held_centre_pose_from_params,
                             params_description=move_to_description,
                             use_move_above=True,
                             validate_ik=True,
                             base_mode="home",
                             above_z_fn=_travel_z_from_params),
        create_pick_skill(
            name="Pick",
            types=[robot_type],
            config=config,
            get_target_pose_fn=_pose_from_params,
            approach_open=True,
            lift_dz=_PICK_LIFT,
            descend_finger_half_gap_fn=(_descend_fingers_from_params),
            pose_param_defs=pick_params,
            above_z_fn=_travel_z_from_params),
        create_place_skill(name="Place",
                           types=[robot_type],
                           config=config,
                           param_defs=place_params,
                           use_move_above=True,
                           compensate_held_offset=True,
                           retreat_from_release_point=True,
                           above_z_fn=_travel_z_from_params),
        create_push_skill(name="Push",
                          types=[robot_type],
                          config=config,
                          get_target_pose_fn=_pose_from_params,
                          pose_param_defs=push_params,
                          above_z_fn=_travel_z_from_params,
                          standard_params=False,
                          stroke_overshoot_fn=_push_distance_from_params,
                          stroke_verify_fn=_push_moved_from_start),
        create_release_skill(
            name="Release",
            types=[robot_type],
            config=config,
            param_def=(
                "travel_z (world z the hand rises to after the fingers open "
                "where the hand is; it works from any pose, also when the "
                "hand is jammed, and what the hand holds drops from there)",
                z_lo, z_hi)),
        create_wait_option("Wait", config, robot_type),
    }


def general_skills_for_env(env_cls: Any, config: SkillConfig,
                           robot_type: Type) -> Set[ParameterizedOption]:
    """The general library sized to a PyBullet env class's workspace
    (``x_lb``..``z_ub``)."""
    return create_general_skills(
        config, robot_type, _env_workspace(env_cls),
        (float(env_cls.closed_fingers), float(env_cls.open_fingers)))
