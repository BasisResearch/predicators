"""Push skill factory: creates a multi-phase push controller.

This module provides ``create_push_skill``, which builds a
``ParameterizedOption`` that pushes an object (e.g. domino, switch, button)
using a standard 4-waypoint trajectory:

  1. Closing the gripper.
  2. Moving above & behind the target at ``config.transport_z``.
  3. Descending to contact height (target z + ``contact_z_offset``).
  4. Pushing to the target position along its facing direction.
  5. Retreating to ``config.robot_home_pos``.
  6. Opening the gripper.

The "facing direction" is derived from the yaw returned by
``get_target_pose_fn`` as ``(sin(yaw), cos(yaw))``.  "Behind" means
opposite to the facing direction.

``config.robot_home_pos`` **must** be set.

Continuous parameters: ``(approach_distance, contact_z_offset)``

Example::

    from predicators.ground_truth_models.skill_factories import (
        SkillConfig, create_push_skill,
    )

    config = SkillConfig(
        robot=pybullet_robot,
        open_fingers_joint=pybullet_robot.open_fingers,
        closed_fingers_joint=pybullet_robot.closed_fingers,
        fingers_state_to_joint=MyEnv._fingers_state_to_joint,
        robot_home_pos=(MyEnv.robot_init_x, MyEnv.robot_init_y,
                        MyEnv.robot_init_z),
    )

    def _get_domino_pose(state, objects, params, config):
        _, domino = objects
        return (state.get(domino, "x"), state.get(domino, "y"),
                state.get(domino, "z"), state.get(domino, "rot"))

    Push = create_push_skill(
        name="Push",
        types=[robot_type, domino_type],
        config=config,
        get_target_pose_fn=_get_domino_pose,
    )
"""

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p

from predicators.ground_truth_models.skill_factories.base import Phase, \
    PhaseAction, PhaseSkill, SkillConfig, TargetPoseFn, build_params_space
from predicators.ground_truth_models.skill_factories.move_to import \
    make_move_to_phase
from predicators.pybullet_helpers.joint import JointPositions
from predicators.settings import CFG
from predicators.structs import Array, Object, ParameterizedOption, State, Type

# Canonical continuous parameters for Push. The approach upper bound
# leaves room for a side-oriented gripper (yaw offset 0),
# whose body extends along the approach axis: a descend waypoint closer
# than ~0.07 m can itself collide with the pushed object. That caveat is
# stated in the description because the tool-facing params text is the
# only place an agent learns the advertised range's usable interior.
_PUSH_PARAMS = [
    ("approach_distance (dist behind target along facing dir to start push; "
     "small values put the descend waypoint inside the gripper's own "
     "footprint along the approach axis, colliding with the target)", 0.00,
     0.10),
    ("contact_z_offset (height above target z for contact; near-zero values "
     "descend into the target/support and can stall, near-max values may "
     "pass over a short target)", 0.0, 0.11),
]


def resolve_ee_yaw_offset(config: SkillConfig) -> float:
    """The EE yaw offset Push should use, in radians.

    Which face of the gripper leads into the object is a property of the
    hand, so it comes from the robot unless the config forces one: a
    ``push_ee_yaw_offset`` entry in ``config.extra`` (one skill's own
    choice, e.g. fingers-first at a narrow handle the hand's width would
    not clear) or ``CFG.skill_push_ee_yaw_offset`` (every push at once).
    """
    if "push_ee_yaw_offset" in config.extra:
        return float(config.extra["push_ee_yaw_offset"])
    if CFG.skill_push_ee_yaw_offset is None:
        return config.robot.push_ee_yaw_offset
    return float(CFG.skill_push_ee_yaw_offset)


# Where the search for a home posture inside the joint limits starts from.
_HOME_NUM_STARTS = 200
_HOME_POSITION_TOL = 0.005  # metres
_HOME_ORIENTATION_TOL = 0.05  # radians


def home_joints(config: SkillConfig) -> JointPositions:
    """The arm's joint positions when a level starts, the same on every call.

    An env places the arm with ``reset_state``, whose iterative IK is
    deterministic but has mirror-image solutions that rounding decides
    between, so this makes the same call on the same float32 values.
    IKFast samples its solutions, so there the robot's home posture is
    used, which is solved on a fixed grid.

    That IK knows no joint limits, and actions are clipped to them. If a
    level starts outside them, this is the posture inside them that is
    nearest to it, of those that bring the hand to the same pose.
    """
    assert config.robot_home_pos is not None
    robot = config.robot
    if robot.ikfast_info() is not None:
        return list(robot.initial_joint_positions)
    orn = p.getQuaternionFromEuler(
        [0, config.robot_init_tilt, config.robot_init_wrist])
    robot.reset_state(
        np.array([*config.robot_home_pos, *orn, config.open_fingers_joint],
                 dtype=np.float32))
    start = np.array(robot.get_joints())
    low = np.array(robot.joint_lower_limits)
    high = np.array(robot.joint_upper_limits)
    if np.all((start >= low) & (start <= high)):
        return start.tolist()
    pose = robot.forward_kinematics(start.tolist())
    rng = np.random.default_rng(0)
    best = np.clip(start, low, high)
    best_gap = np.inf
    for i in range(_HOME_NUM_STARTS):
        spread = 1.5 * i / _HOME_NUM_STARTS
        joints = np.clip(start + rng.uniform(-spread, spread, len(start)), low,
                         high)
        for _ in range(3):
            robot.set_joints(joints.tolist())
            joints = np.array(
                robot.inverse_kinematics(pose,
                                         validate=False,
                                         set_joints=False))
        gap = float(np.abs(joints - start).max())
        if gap >= best_gap or np.any((joints < low) | (joints > high)):
            continue
        reached = robot.forward_kinematics(joints.tolist())
        miss = np.linalg.norm(np.subtract(reached.position, pose.position))
        dot = min(1.0, abs(np.dot(reached.orientation, pose.orientation)))
        if miss < _HOME_POSITION_TOL and \
                2 * np.arccos(dot) < _HOME_ORIENTATION_TOL:
            best, best_gap = joints, gap
    return best.tolist()


def create_push_skill(
    name: str,
    types: Sequence[Type],
    config: SkillConfig,
    get_target_pose_fn: TargetPoseFn,
    freeze_stroke: bool = False,
    extra_params: Sequence[Tuple[str, float, float]] = (),
    stroke_step_norm_fn: Optional[Callable[[Array], float]] = None,
    stroke_overshoot_fn: Optional[Callable[[Array], float]] = None,
    plan_transit: Optional[bool] = None,
    stroke_rise_fn: Optional[Callable[[State, Sequence[Object], Array],
                                      float]] = None,
    open_hand: bool = False,
    lift_before_retreat: bool = False,
    pose_param_defs: Sequence[Tuple[str, float, float]] = (),
    above_z_fn: Optional[Callable[[Array, SkillConfig], float]] = None,
    standard_params: bool = True,
    stroke_verify_fn: Optional[Callable[
        [State, Sequence[Object], Array, SkillConfig], bool]] = None,
) -> ParameterizedOption:
    """Create a multi-phase push skill with a standard 4-waypoint trajectory.

    Phases:
        0. **CloseFingers** -- Close the gripper before approaching.
        1. **Waypoint_0** -- Move above & behind the target at
           ``config.transport_z``, offset by ``approach_distance``
           opposite the facing direction.
        2. **Waypoint_1** -- Descend to contact height
           (target z + ``contact_z_offset``) at the same behind position.
        3. **Waypoint_2** -- Push forward to the target position.
        4. **Waypoint_3** -- Retreat to ``config.robot_home_pos``.
        5. **OpenFingers** -- Open the gripper.

    With ``CFG.skill_push_end_at_home_joints``, the retreat also turns the
    arm to the joint posture it has when a level starts, so that the next
    skill starts from the same posture after every push. When the arm is too
    far from that posture to turn on the way, a **HomeJoints** phase plans a
    path there after the retreat.

    Continuous parameters:
        ``(approach_distance, contact_z_offset)``

    Args:
        name: Option name used for logging and matching.
        types: Ordered object types.  First element must be the robot type.
        config: Shared skill configuration.  ``config.robot_home_pos`` and
            ``config.transport_z`` must be set.
        get_target_pose_fn: Callback returning ``(x, y, z, yaw)`` from
            ``(state, objects, params, config)``.  ``params`` will be empty.
        freeze_stroke: Aim the push stroke (Waypoint_2) at the target's
            pose on the stroke's first step and hold it. Required when
            the pushed body slides away on contact (a tile on ice): a
            stroke re-aimed every step chases the body to the arm's
            reach limit. A body that stays put (a switch, a domino that
            topples in place) needs no freeze.
        extra_params: Further ``(description, low, high)`` continuous
            parameters appended after the two standard ones. The
            waypoints ignore them; they are for ``stroke_step_norm_fn``
            and for the caller's own samplers.
        stroke_step_norm_fn: Makes the push stroke (Waypoint_2) a
            gentle stroke whose metres-per-step clamp is this function
            of the option's params (see ``Phase.step_norm_fn``): a push
            whose speed is a parameter, e.g. ``params[2] * dt`` with an
            extra ``speed`` parameter in m/s.
        stroke_verify_fn: When the push stroke stops short of its end
            point with the hand making no more progress, the stroke
            counts as done if this returns True (see
            ``Phase.verify_fn``); the skill goes on to its retreat. With
            None (the default) such a stroke fails the option.
        stroke_overshoot_fn: Carries the push stroke this far PAST the
            target pose along the facing direction, as a function of the
            option's params: a push-through, e.g. a plunger driven back
            by an extra ``depth`` parameter. The default stroke ends at
            the target pose itself.
        plan_transit: Whether the two transit waypoints (above and
            behind the target, the descend) use BiRRT. ``None`` defers
            to ``CFG.skill_phase_use_motion_planning``; ``False`` steps
            IK straight at them, for a probe that runs the push on a
            scratch simulator where speed matters more than clearance.
        stroke_rise_fn: Lifts the END of the push stroke this far above
            the contact height, as a function of ``(state, objects,
            params)``: a stroke along a chord rather than level, e.g.
            a hanging ball drawn back along its arc, whose centre rises
            as it is pulled. The default stroke stays level.
        open_hand: Push with the fingers OPEN rather than closed: no
            closing phase, the waypoints hold the hand open, no opening
            phase at the end. With the fingers leading (yaw offset 0)
            the open fingertips straddle a round object so it cannot
            slip sideways off the hand, e.g. a hanging ball drawn back
            along its arc.
        lift_before_retreat: Insert a waypoint straight above the
            stroke's end at ``config.transport_z`` before the retreat
            home, so the hand leaves a released body vertically rather
            than sweeping across its path, e.g. a drawn-back pendulum
            that swings forward the moment the hand lets go.
        pose_param_defs: Further continuous parameters placed BEFORE
            the two standard ones. ``get_target_pose_fn`` receives them
            as its ``params``: the caller reads the push pose from the
            parameters, not from the state. This is how the general
            skill library (``general.py``) builds a push that knows no
            object. Callbacks that take the option's params
            (``stroke_step_norm_fn``, ...) still receive all of them.
        above_z_fn: The height of the transit waypoints as a function
            of ``(params, config)``, in place of ``config.transport_z``.
        standard_params: Whether the option takes the two standard
            parameters. Without them both are zero: the hand comes
            down AT the target pose, and ``stroke_overshoot_fn`` gives
            the length of the stroke from there.

    Returns:
        A ``ParameterizedOption`` implementing the push skill.
    """
    if config.robot_home_pos is None:
        raise ValueError(
            "config.robot_home_pos must be set for create_push_skill.")

    params_space, params_description = build_params_space(
        list(pose_param_defs) +
        (list(_PUSH_PARAMS) if standard_params else []) + list(extra_params))
    n_pose = len(pose_param_defs)
    _empty = np.array([], dtype=np.float32)

    # -- Standard 4-waypoint trajectory ----------------------------------

    def _waypoints(
        ox: float,
        oy: float,
        oz: float,
        oyaw: float,
        cfg: SkillConfig,
        s_offset_x: float,
        s_offset_z: float,
        overshoot: float,
        robot_xy: Tuple[float, float],
        above_z: float,
    ) -> List[Tuple[float, float, float, float, str]]:
        assert cfg.robot_home_pos is not None
        obj_xy = np.array([ox, oy])
        facing = np.array([np.sin(oyaw), np.cos(oyaw)])
        behind_xy = obj_xy - facing * s_offset_x
        push_xy = obj_xy + facing * overshoot
        home_xy = np.array(cfg.robot_home_pos[:2])
        home_z = cfg.robot_home_pos[2]
        ee_yaw = oyaw + resolve_ee_yaw_offset(cfg)
        wps = [
            (*behind_xy, above_z, ee_yaw, "closed"),
            (*behind_xy, oz + s_offset_z, ee_yaw, "closed"),
            (*push_xy, oz + s_offset_z, ee_yaw, "closed"),
        ]
        if lift_before_retreat:
            # Straight up from wherever the hand is now.
            wps.append((*robot_xy, above_z, ee_yaw, "closed"))
        wps.append((*home_xy, home_z, ee_yaw, "closed"))
        return wps

    n_waypoints = 5 if lift_before_retreat else 4

    # -- Phase construction -----------------------------------------------

    def _close_fingers_target(
        state: State,
        objects: Sequence[Object],
        params: Array,
        cfg: SkillConfig,
    ) -> Tuple[float, float]:
        del params
        robot_obj = objects[0]
        current = cfg.fingers_state_to_joint(cfg.robot,
                                             state.get(robot_obj, "fingers"))
        target = cfg.closed_fingers_joint - 0.01
        return current, target

    def _open_fingers_target(
        state: State,
        objects: Sequence[Object],
        params: Array,
        cfg: SkillConfig,
    ) -> Tuple[float, float]:
        del params
        robot_obj = objects[0]
        current = cfg.fingers_state_to_joint(cfg.robot,
                                             state.get(robot_obj, "fingers"))
        target = cfg.open_fingers_joint
        return current, target

    def _make_waypoint_position_fn(
        waypoint_idx: int,
    ) -> Callable[[State, Sequence[Object], Array, SkillConfig], Tuple[
            float, float, float, float]]:

        def _get_target(
            state: State,
            objects: Sequence[Object],
            params: Array,
            cfg: SkillConfig,
        ) -> Tuple[float, float, float, float]:
            s_ox = float(params[n_pose]) if standard_params else 0.0
            s_oz = (float(params[n_pose + 1]) if standard_params else 0.0)
            overshoot = (0.0 if stroke_overshoot_fn is None else float(
                stroke_overshoot_fn(params)))
            x, y, z, yaw = get_target_pose_fn(
                state, objects, params[:n_pose] if n_pose else _empty, cfg)
            robot_xy = (float(state.get(objects[0], "x")),
                        float(state.get(objects[0], "y")))
            above_z = (cfg.transport_z if above_z_fn is None else float(
                above_z_fn(params, cfg)))
            wps = _waypoints(x, y, z, yaw, cfg, s_ox, s_oz, overshoot,
                             robot_xy, above_z)
            wx, wy, wz, wyaw, _ = wps[waypoint_idx]
            if waypoint_idx == 2 and stroke_rise_fn is not None:
                wz += float(stroke_rise_fn(state, objects, params))
            return wx, wy, wz, wyaw

        return _get_target

    hand = "open" if open_hand else "closed"
    phases: List[Phase] = []
    if not open_hand:
        phases.append(
            Phase(name="CloseFingers",
                  action_type=PhaseAction.CHANGE_FINGERS,
                  target_fn=_close_fingers_target,
                  finger_direction="close"))

    planned_approach = (CFG.skill_phase_use_motion_planning
                        if plan_transit is None else plan_transit)
    end_at_home_joints = (CFG.skill_push_end_at_home_joints
                          and planned_approach)

    for i in range(n_waypoints):
        # Waypoint_2 (push into target) and the waypoints after it (the
        # retreat from the target) expect robot-object contact, so
        # suppress collision diagnostics.
        #
        # They must also NOT be motion-planned: their goal poses sit at (or
        # inside) the pushed object, and BiRRT plans a COLLISION-FREE path.
        # What that does is a knife-edge of scene and hand geometry. If the
        # goal config registers as colliding (every sim scene so far),
        # planning fails and the ``expect_contact`` fallback quietly runs
        # incremental IK. If it squeaks past the ~1 mm
        # ``pybullet_birrt_contact_margin`` (the real captured scenes), BiRRT
        # SUCCEEDS by routing around -- measured: over the block's top, 59 mm
        # out to the side, past the block, then down onto the goal from the
        # far side, so the last hop struck the block AGAINST the push
        # direction and toppled it backwards. The direction of travel is the
        # payload of a stroke, and only stepping IK straight at the target
        # guarantees it -- identically in sim and on the real bench.
        #
        # Deliberately not fixed by dropping the pushed object from the
        # planner's collision set: the planner then remains free to detour
        # around a BYSTANDER near the stroke (the same wrong-direction strike
        # one object over), and the restricted Push variant grounds as
        # ``[robot]`` alone, where an index into ``objects`` silently misses.
        # A stroke that cannot go straight should fail and be resampled, not
        # rerouted.
        phases.append(
            make_move_to_phase(
                name=f"Waypoint_{i}",
                get_target_pose_fn=_make_waypoint_position_fn(i),
                finger_status=hand,
                expect_contact=(i >= 2),
                use_motion_planning=(False if i >= 2 else plan_transit),
                # Approach the stroke along a checked Cartesian descent,
                # as for grasp/place approaches. A joint-space shortcut can
                # bow into the target before the intentional contact phase.
                direct_descend=(i == 1 and planned_approach),
                allow_approach_detour=(i == 1 and planned_approach),
                freeze_target=(freeze_stroke and i == 2),
                verify_fn=(stroke_verify_fn if i == 2 else None),
                step_norm_fn=(stroke_step_norm_fn if i == 2 else None)))

    if end_at_home_joints:
        goal: List[JointPositions] = []

        def _goal_joints(cfg: SkillConfig) -> JointPositions:
            if not goal:
                goal.append(home_joints(cfg))
            return goal[0]

        def _home_pose(
            state: State,
            objects: Sequence[Object],
            params: Array,
            cfg: SkillConfig,
        ) -> Tuple[float, float, float, float]:
            del state, objects, params
            assert cfg.robot_home_pos is not None
            return (*cfg.robot_home_pos, cfg.robot_init_wrist)

        retreat = phases[-1]
        retreat.use_motion_planning = True
        retreat.goal_joints_fn = _goal_joints
        retreat.glide = True
        # Over at once after a glide. The push is done, so without a path
        # the hand's pose is enough.
        home = make_move_to_phase(name="HomeJoints",
                                  get_target_pose_fn=_home_pose,
                                  finger_status=hand,
                                  expect_contact=True,
                                  use_motion_planning=True)
        home.goal_joints_fn = _goal_joints
        phases.append(home)

    if not open_hand:
        phases.append(
            Phase(name="OpenFingers",
                  action_type=PhaseAction.CHANGE_FINGERS,
                  target_fn=_open_fingers_target,
                  finger_direction="open"))

    return PhaseSkill(name,
                      types,
                      params_space,
                      config,
                      phases,
                      params_description=params_description,
                      base_mode="home").build()
