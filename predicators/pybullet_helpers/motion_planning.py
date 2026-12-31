"""Motion Planning in PyBullet."""
from __future__ import annotations

from typing import Any, Collection, Dict, Iterator, List, Optional, Sequence, \
    Tuple

import numpy as np
import pybullet as p
from gym.spaces import Box
from numpy.typing import NDArray

from predicators import utils
from predicators.pybullet_helpers.geometry import Pose
from predicators.pybullet_helpers.inverse_kinematics import \
    InverseKinematicsError
from predicators.pybullet_helpers.joint import JointPositions
from predicators.pybullet_helpers.link import get_link_state
from predicators.pybullet_helpers.robots import SingleArmPyBulletRobot
from predicators.settings import CFG

# Escape allowance for ROBOT links already in modeled contact at the
# start configuration (see run_motion_planning): near the start, the
# path may keep such a contact, but never more than this much deeper
# than it began (meters).
_START_ESCAPE_DEPTH_SLACK = 0.003
# Deepest overlap a travel phase may give a body welded to the held
# object with a MOVABLE body that the held assembly does not touch at
# the start (meters). A setting may deepen
# ``CFG.pybullet_birrt_contact_margin`` to plan deliberate contacts of
# the gripped object itself (a pressed dab, a seated block); without
# this bound that depth also let a transit end with a carried row's far
# end, which hangs lower than the gripped block, several mm inside a
# standing block, and the row knocked it over. Equal to the default
# contact margin, so only a deepened margin is narrowed.
_HELD_NEW_CONTACT_MARGIN = -0.001
# Deepest robot-link start contact that still earns the start-escape
# allowance. Deliberately its own bound rather than the shallow
# held-object margin: the rule's motivating reconstruction error is a
# finger or wrist link 5-15 mm inside the object it just grasped or
# settled onto (execution-side sag and settle are not in the feature
# model), well beyond the ~6 mm shallow margin. The allowance is
# escape-only (never deeper than the start, only near the start), so a
# generous depth here cannot be exploited elsewhere on the path.
_ROBOT_START_ESCAPE_MAX_DEPTH = -0.02
# ... and only while within this max-abs joint distance of the start
# configuration (radians for revolute joints). Beyond it -- and at any
# goal further away -- full margins apply, so the allowance cannot be
# exploited elsewhere on the path. The same radius bounds how far a
# body's start-earned contact-partner status carries; see
# run_motion_planning.
_START_LOCAL_JOINT_RADIUS = 0.5
# Margin applied to a MOVABLE body whose contact-partner status was
# earned only at the start configuration, once the path has left that
# start neighborhood: touching stays legal, penetration does not.
_DEMOTED_PARTNER_MARGIN = 0.0
# A direct path's IK-chained waypoints must land on the straight line to
# within this (metres) after joint-limit clamping; a larger miss means
# the arm cannot track the line on its current branch.
_DIRECT_PATH_POSE_TOL = 0.002
# Corners of a direct path closer than this (metres) collapse into one.
_DIRECT_PATH_MIN_LEG = 1e-4


def _direct_cartesian_path(
    robot: SingleArmPyBulletRobot,
    initial_positions: JointPositions,
    target_positions: JointPositions,
    collision_fn: Any,
    penetration_report: Any,
    goal_finger_joint: Optional[float],
    diagnostics: List[str],
) -> Optional[Sequence[JointPositions]]:
    """The IK-chained straight Cartesian path of a direct descend.

    Three legs, each a straight line in Cartesian space: lift to the
    higher of the start and goal heights, cross to the goal xy at that
    height, descend to the goal. A descend from directly above has a
    millimetre-scale crossing and a vertical drop; a re-approach that
    starts low (a place stroke rewound after a failed verification)
    lifts before it moves sideways. Every ``CFG.pybullet_direct_path_step``
    metres along the legs the joints are solved by validated IK seeded
    from the previous sample, so the chain stays on one arm branch and
    the executed end effector follows the line instead of the arc a
    joint-space interpolation traces (a bridge grasp descent planned in
    joint space bowed 26 mm off its vertical and set a finger pad down
    on the standing block it was to straddle, 2026-09-07 seed 2).

    Refused (``None``, with the reason appended to ``diagnostics``) when
    IK loses the line, when joint-limit clamping pulls a sample off it,
    when consecutive samples differ by more than
    ``CFG.pybullet_direct_path_max_joint_step`` on any arm joint (a
    branch discontinuity the arm could only execute as a sweep), or
    when a sample penetrates a body past the hard contact margin
    (``collision_fn`` with ``hard_margin_only``). With
    ``goal_finger_joint`` the final configuration is also checked with
    the fingers at that width.
    """
    step = CFG.pybullet_direct_path_step
    max_joint_step = CFG.pybullet_direct_path_max_joint_step
    finger_idxs = {robot.left_finger_joint_idx, robot.right_finger_joint_idx}
    arm_idxs = [
        i for i in range(len(initial_positions)) if i not in finger_idxs
    ]
    limits = list(zip(robot.joint_lower_limits, robot.joint_upper_limits))
    start = robot.forward_kinematics(initial_positions)
    goal = robot.forward_kinematics(target_positions)
    sx, sy, sz = start.position
    gx, gy, gz = goal.position
    z_top = max(sz, gz)
    corners: List[NDArray] = [np.array(start.position, dtype=np.float64)]
    for corner in ((sx, sy, z_top), (gx, gy, z_top), (gx, gy, gz)):
        arr = np.array(corner, dtype=np.float64)
        if np.linalg.norm(arr - corners[-1]) > _DIRECT_PATH_MIN_LEG:
            corners.append(arr)
    samples: List[NDArray] = []
    for leg_start, leg_end in zip(corners, corners[1:]):
        num = max(1, int(np.ceil(np.linalg.norm(leg_end - leg_start) / step)))
        for i in range(1, num + 1):
            samples.append(leg_start + (leg_end - leg_start) * i / num)
    if not samples:
        return [list(initial_positions)]
    path: List[JointPositions] = [list(initial_positions)]
    prev = list(initial_positions)
    total = len(samples)
    for k, pos in enumerate(samples):
        where = (f"{k + 1}/{total} of the way, at ({pos[0]:.3f}, "
                 f"{pos[1]:.3f}, {pos[2]:.3f})")
        orn = p.getQuaternionSlerp(start.orientation, goal.orientation,
                                   (k + 1) / total)
        robot.set_joints(prev)
        try:
            solved = robot.inverse_kinematics(Pose(tuple(pos), orn),
                                              validate=True,
                                              set_joints=False)
        except InverseKinematicsError:
            diagnostics.append(f"DIRECT: IK cannot follow the straight path "
                               f"{where}")
            return None
        q = [
            float(np.clip(v, lo, hi)) if lo <= hi else float(v)
            for v, (lo, hi) in zip(solved, limits)
        ]
        for f_idx in finger_idxs:
            q[f_idx] = float(initial_positions[f_idx])
        reached = np.array(robot.forward_kinematics(q).position)
        if np.linalg.norm(reached - pos) > _DIRECT_PATH_POSE_TOL:
            diagnostics.append(f"DIRECT: a joint limit pulls the arm off the "
                               f"straight path {where}")
            return None
        joint_step = max(abs(q[i] - prev[i]) for i in arm_idxs)
        if joint_step > max_joint_step:
            diagnostics.append(
                f"DIRECT: the arm would have to flip branch ({joint_step:.2f} "
                f"rad on one joint in a {step * 1000:.0f} mm step) to follow "
                f"the straight path {where}")
            return None
        if collision_fn(q, hard_margin_only=True):
            diagnostics.append(f"DIRECT: the straight path penetrates a body "
                               f"{where}: {penetration_report(q)}")
            return None
        path.append(q)
        prev = q
    if goal_finger_joint is not None:
        release = list(path[-1])
        release[robot.left_finger_joint_idx] = goal_finger_joint
        release[robot.right_finger_joint_idx] = goal_finger_joint
        if collision_fn(release):
            diagnostics.append(
                "GOAL with fingers OPEN to release (the opening gripper needs "
                f"side clearance at the end of the straight path): "
                f"{penetration_report(release)}")
            return None
    return path


class _PlanningBudgetSpent(Exception):
    """The finer second search used all of its collision checks."""


def run_motion_planning(
    robot: SingleArmPyBulletRobot,
    initial_positions: JointPositions,
    target_positions: JointPositions,
    collision_bodies: Collection[int],
    seed: int,
    physics_client_id: int,
    held_object: Optional[int] = None,
    base_link_to_held_obj: Optional[NDArray] = None,
    held_attachments: Optional[Dict[int, Any]] = None,
    allow_shallow_held_object_contacts: bool = False,
    unbounded_shallow_bodies: Optional[Collection[int]] = None,
    goal_finger_joint: Optional[float] = None,
    held_bystander_clearance: Optional[float] = None,
    goal_candidates: Optional[Sequence[JointPositions]] = None,
    relaxed_direct: bool = False,
    bound_new_attachment_contacts: bool = False,
    direct_diagnostics: Optional[List[str]] = None,
    body_names: Optional[Dict[int, str]] = None,
) -> Optional[Sequence[JointPositions]]:
    """Run BiRRT to find a collision-free sequence of joint positions.

    Collision bodies near the robot or held object at the start or goal
    configuration are treated as intended contact partners and checked
    against ``CFG.pybullet_birrt_contact_margin``; all other bodies are
    bystanders from which the path must keep
    ``CFG.pybullet_birrt_bystander_clearance`` of separation.

    ``relaxed_direct`` is for a grasp or place descend (see
    ``Phase.direct_descend``): return the IK-chained straight Cartesian
    path to the goal pose (lift, cross, descend; see
    ``_direct_cartesian_path``) when nothing along it penetrates past
    the hard contact margin and the arm can track it on one branch,
    else ``None`` - bystander clearance is not applied and no detour is
    planned. The reason for a refusal is appended to
    ``direct_diagnostics`` when given, with bodies named through
    ``body_names`` (id -> name; unnamed ids print as ``body <id>``).

    Partner status earned SOLELY at the start configuration is local to
    it: a movable body the robot merely happens to begin near is checked
    with the hard margin only while the path stays within a joint-space
    radius of the start, and with a no-penetration margin beyond it.
    Contact the start forces on us says nothing about what the path may
    do to that body half a metre later, and the hard margin tolerates
    enough penetration to shove a free-standing object (a retreat after
    a glue dab repeatedly nudged an assembled row it had grazed on the
    way out). Static bodies keep their partner margin throughout -- they
    cannot be shoved, so grazing them is a modeling artifact rather than
    a physical event -- and goal-earned partners keep it too, since the
    path is deliberately approaching them.

    ``held_attachments`` maps bodies rigidly attached to the held object
    (e.g. the welded members of a glued assembly) to their
    base-link-relative transforms, in the same ``(position, orientation)``
    convention as ``base_link_to_held_obj``. They move with the arm and
    are collision-checked exactly like the held object itself, so a
    transported assembly cannot sweep an unchecked member through a
    bystander. They must not appear in ``collision_bodies``.

    When ``goal_finger_joint`` is given, the goal configuration is
    additionally checked with both finger joints at that value (e.g. a
    place phase whose next phase opens the gripper: the opening sweep is
    not otherwise planned, so a goal whose open fingers would hit a
    neighbor must be rejected here).

    ``held_bystander_clearance`` overrides
    ``CFG.pybullet_birrt_held_bystander_clearance`` (the wider berth the
    held object keeps from bodies the path never intends to approach).

    ``goal_candidates`` (optional) supplies pose-equivalent IK branches
    for the goal; the first collision-free one replaces
    ``target_positions`` as the planning goal. Branches reach the same
    end-effector pose with different arm configurations, so goal-config
    collision is a property of the BRANCH, not the pose -- selecting
    among them here removes the per-IK-seed luck from goal acceptance.

    ``bound_new_attachment_contacts`` is for a phase that travels to
    above its target, as opposed to the final approach from above. A
    movable body that the held assembly does not touch at the start is
    then a NEW contact: a welded attachment may overlap it by
    ``_HELD_NEW_CONTACT_MARGIN`` at most, however deep
    ``CFG.pybullet_birrt_contact_margin`` is set, so a transit cannot
    arrive with the far end of a carried row inside a standing object.
    The gripped object itself keeps the configured margin, and so does
    a set-down from above, where a welded body may seat on its support.

    ``unbounded_shallow_bodies`` (used with
    ``allow_shallow_held_object_contacts``): bodies -- static supports
    like tables, in addition to every body of mass 0 -- whose START-state
    contacts with the held assembly
    are allowed at ANY depth, not just down to the shallow margin. A
    lift-off phase legitimately begins with the held assembly resting
    on its support, and planning-time modeling artifacts can show that
    resting contact tens of mm deep (a welded row's outer span was
    once modeled 21 mm into the table it sat on); escaping away from a
    static support is always safe, whereas deep start penetration into
    a movable body still signals genuine trouble and keeps the margin.

    ROBOT links get an analogous (always-on) start-escape allowance: a
    robot-vs-body contact already present at the start configuration
    and no deeper than ``_ROBOT_START_ESCAPE_MAX_DEPTH`` does not
    reject the path near the start, as long as it never deepens beyond
    how it began (plus a
    small slack) and the configuration stays within a joint-space
    radius of the start. The planning scene is reconstructed from
    observable features, so a phase that begins right after a grasp or
    a settled place can model a finger or wrist link several mm inside
    the object it just touched; the start is a fact, and escaping from
    it is strictly better than the guaranteed option failure that
    rejecting it produces.

    Note that this function changes the state of the robot.
    """
    rng = np.random.default_rng(seed)
    # BiRRT plans in the arm-joint space. For mobile robots, action_space also
    # includes base-delta dims (appended last); strip them so sampled configs
    # match the arm joints that set_joints / forward_kinematics expect. For
    # fixed-base robots (base_action_dim == 0) this is a no-op.
    joint_space = robot.action_space
    base_dim = int(getattr(robot, "base_action_dim", 0))
    if base_dim > 0:
        joint_space = Box(low=np.asarray(joint_space.low[:-base_dim]),
                          high=np.asarray(joint_space.high[:-base_dim]),
                          dtype=np.float32)
    joint_space.seed(seed)
    num_interp = CFG.pybullet_birrt_extend_num_interp
    check_step = CFG.pybullet_birrt_path_check_step

    def _sample_fn(pt: JointPositions) -> JointPositions:
        new_pt: JointPositions = list(joint_space.sample())
        # Don't change the fingers.
        new_pt[robot.left_finger_joint_idx] = pt[robot.left_finger_joint_idx]
        new_pt[robot.right_finger_joint_idx] = pt[robot.right_finger_joint_idx]
        return new_pt

    # The held object and every body rigidly attached to it move with
    # the arm; collision-wise they form one assembly.
    held_assembly: List[Tuple[int, Any]] = []
    if held_object is not None:
        assert base_link_to_held_obj is not None
        held_assembly.append((held_object, base_link_to_held_obj))
        held_assembly.extend((held_attachments or {}).items())

    def _set_state(pt: JointPositions) -> None:
        robot.set_joints(pt)
        if held_assembly:
            world_to_base_link = get_link_state(
                robot.robot_id,
                robot.end_effector_id,
                physics_client_id=physics_client_id).com_pose
            for body, base_link_to_obj in held_assembly:
                world_to_obj = p.multiplyTransforms(world_to_base_link[0],
                                                    world_to_base_link[1],
                                                    base_link_to_obj[0],
                                                    base_link_to_obj[1])
                p.resetBasePositionAndOrientation(
                    body,
                    world_to_obj[0],
                    world_to_obj[1],
                    physicsClientId=physics_client_id)

    hard_margin = CFG.pybullet_birrt_contact_margin
    shallow_margin = CFG.pybullet_birrt_shallow_held_contact_margin
    bystander_clearance = CFG.pybullet_birrt_bystander_clearance

    # Body id -> the penetration depth the held assembly may keep
    # against it along the path (an escape allowance for contacts the
    # start config already has). Normal shallow-contact bodies get the
    # shallow margin; unbounded bodies (static supports) get whatever
    # depth the start shows, minus a little slack -- the start is
    # escapable at any modeled depth, but the path can never go DEEPER
    # than it began.
    allowed_shallow_held_margins: Dict[int, float] = {}
    if allow_shallow_held_object_contacts and held_assembly:
        _set_state(initial_positions)
        p.performCollisionDetection(physicsClientId=physics_client_id)
        for body in collision_bodies:
            penetrating: List[float] = []
            for assembly_body, _ in held_assembly:
                contacts = p.getContactPoints(
                    assembly_body, body, physicsClientId=physics_client_id)
                penetrating.extend(c[8] for c in contacts
                                   if c[8] < hard_margin)
            if not penetrating:
                continue
            start_depth = min(penetrating)
            if body in (unbounded_shallow_bodies or ()) or \
                    p.getDynamicsInfo(
                        body, -1, physicsClientId=physics_client_id)[0] == 0:
                allowed_shallow_held_margins[body] = min(
                    shallow_margin, start_depth - 0.003)
            elif start_depth >= shallow_margin:
                allowed_shallow_held_margins[body] = shallow_margin

    # Robot links, like the held assembly, can begin a phase already in
    # modeled contact: the planning scene is reconstructed from
    # observable features, and right after a grasp or a settled place
    # that reconstruction can show a finger or wrist link 5-15 mm
    # inside the object it just touched (execution-side sag and settle
    # are not in the feature model). The start configuration is a fact,
    # not a choice -- rejecting it fails the whole option with
    # certainty -- so a start contact no deeper than
    # _ROBOT_START_ESCAPE_MAX_DEPTH gets a per-body escape allowance:
    # near the start the path may
    # keep that contact, never more than _START_ESCAPE_DEPTH_SLACK
    # deeper than it began, and only within
    # _START_LOCAL_JOINT_RADIUS of the start configuration. Deeper
    # start penetration still signals genuine scene corruption and
    # keeps the hard rejection.
    allowed_robot_escape_margins: Dict[int, float] = {}
    _set_state(initial_positions)
    p.performCollisionDetection(physicsClientId=physics_client_id)
    for body in collision_bodies:
        contacts = p.getContactPoints(robot.robot_id,
                                      body,
                                      physicsClientId=physics_client_id)
        depths = [c[8] for c in contacts if c[8] < hard_margin]
        if not depths:
            continue
        start_depth = min(depths)
        if start_depth >= _ROBOT_START_ESCAPE_MAX_DEPTH:
            allowed_robot_escape_margins[body] = \
                start_depth - _START_ESCAPE_DEPTH_SLACK

    # Bodies the robot or held object starts or deliberately ends within
    # the clearance of are intended contact partners (support surfaces,
    # grasp targets, placement neighbors) and keep the hard margin;
    # every other body is a bystander from which the whole path must
    # keep ``bystander_clearance`` of separation, so that a "collision-
    # free" path cannot physically graze it (the hard margin tolerates
    # ~1mm of penetration, enough to topple a knife-edge object).
    #
    # The held object additionally gets the larger
    # ``pybullet_birrt_held_bystander_clearance`` against bodies the path
    # has no business approaching at all: unlike the position-controlled
    # robot links, the held object hangs on a grasp constraint and lags
    # the end effector's mid-path orientation swings by ~0.05 rad
    # (centimetres at the tip of a long object), so a plan that clears a
    # bystander by only ``bystander_clearance`` still physically grazes
    # it. Bodies already within the held clearance at the start or goal
    # keep the plain ``bystander_clearance`` so deliberately tight
    # placements (butt joints, chain neighbors) stay plannable.
    held_clearance = held_bystander_clearance \
        if held_bystander_clearance is not None \
        else CFG.pybullet_birrt_held_bystander_clearance
    held_body_clearances: dict = {}
    contact_partners: set = set(collision_bodies)
    # Movable bodies that earned partner status only at the start (see
    # the docstring): their hard margin expires with the start
    # neighborhood.
    demoted_partners: set = set()
    # Movable bodies the held assembly is not near at the start: a
    # contact of a welded attachment with one of them is new, and
    # bounded by _HELD_NEW_CONTACT_MARGIN in a travel phase.
    held_new_contact_bodies: set = set()
    if bystander_clearance > hard_margin:
        contact_partners = set()
        endpoint_partners: List[set] = [set(), set()]
        held_probe_radius = max(bystander_clearance, held_clearance)
        held_near_endpoint: set = set()
        held_start_partners: set = set()
        for endpoint_idx, pt in enumerate(
            (initial_positions, target_positions)):
            _set_state(pt)
            for body in collision_bodies:
                if p.getClosestPoints(robot.robot_id,
                                      body,
                                      bystander_clearance,
                                      physicsClientId=physics_client_id):
                    contact_partners.add(body)
                    endpoint_partners[endpoint_idx].add(body)
                # Evaluate held proximity at EVERY endpoint for EVERY
                # body, even one already a partner: partner status
                # (within the clearance) at EITHER endpoint must win,
                # and this probe also feeds held_near_endpoint and the
                # per-endpoint demotion bookkeeping. Skipping bodies
                # already seen near the other endpoint once made a
                # butt-joint neighbor 3.1 mm away at the start but
                # 1.8 mm away at the (re-aimed) goal a permanent
                # bystander; skipping bodies the robot is near left a
                # robot-earned start partner that the held assembly
                # deliberately approaches at the goal out of
                # endpoint_partners[1] (wrongly demoting it to the
                # zero margin) and out of held_near_endpoint (wrongly
                # holding an intended contact to the wide held
                # clearance).
                if not held_assembly:
                    continue
                held_dists: List[float] = []
                for assembly_body, _ in held_assembly:
                    held_pts = p.getClosestPoints(
                        assembly_body,
                        body,
                        held_probe_radius,
                        physicsClientId=physics_client_id)
                    held_dists.extend(held_pt[8] for held_pt in held_pts)
                if held_dists:
                    if min(held_dists) < bystander_clearance:
                        contact_partners.add(body)
                        endpoint_partners[endpoint_idx].add(body)
                        if endpoint_idx == 0:
                            held_start_partners.add(body)
                    held_near_endpoint.add(body)
        for body in endpoint_partners[0] - endpoint_partners[1]:
            # Base mass 0 marks a static body (table, wall): nothing the
            # path does can displace it, so its partner margin stands.
            if p.getDynamicsInfo(body, -1,
                                 physicsClientId=physics_client_id)[0] > 0:
                demoted_partners.add(body)
        if held_attachments and bound_new_attachment_contacts and \
                not relaxed_direct:
            held_new_contact_bodies = {
                body
                for body in collision_bodies
                if body not in held_start_partners and p.getDynamicsInfo(
                    body, -1, physicsClientId=physics_client_id)[0] > 0
            }
        if held_assembly and held_clearance > bystander_clearance:
            held_body_clearances = {
                body: held_clearance
                for body in collision_bodies if body not in held_near_endpoint
            }

    def _extend_fn(pt1: JointPositions,
                   pt2: JointPositions) -> Iterator[JointPositions]:
        pt1_arr = np.array(pt1)
        pt2_arr = np.array(pt2)
        # num_interp samples per started radian of the largest joint
        # move: a sub-radian segment is checked at num_interp points
        # however short it is. That density is what keeps a held object
        # from passing THROUGH a bystander between two checked samples
        # (a bottle transit sampled every 0.1 rad swept a standing leg
        # over, 2026-09-08). The replay thins the resulting micro-
        # waypoints on execution (PhaseSkill._execute_move_birrt), so
        # the density costs no env steps.
        # The spacing is in joint space, so it does not bound how far the
        # hand or a carried object moves between two samples; the final
        # path is therefore checked again more finely (_segment_clear).
        num = int(np.ceil(max(abs(pt1_arr - pt2_arr)))) * num_interp
        if num == 0:
            yield pt2
        for i in range(1, num + 1):
            yield list(pt1_arr * (1 - i / num) + pt2_arr * i / num)

    def _fine_extend_fn(pt1: JointPositions,
                        pt2: JointPositions) -> Iterator[JointPositions]:
        """Like _extend_fn, with samples at most check_step apart."""
        pt1_arr = np.array(pt1)
        pt2_arr = np.array(pt2)
        num = max(1, int(np.ceil(max(abs(pt1_arr - pt2_arr)) / check_step)))
        for i in range(1, num + 1):
            yield list(pt1_arr * (1 - i / num) + pt2_arr * i / num)

    def _collision_fn(pt: JointPositions,
                      hard_margin_only: bool = False) -> bool:
        _set_state(pt)
        p.performCollisionDetection(physicsClientId=physics_client_id)
        # Use a penetration margin to distinguish real collisions from
        # resting-on-surface contacts (e.g. a grasped object sitting on a
        # table, or a gripper touching a just-released object).
        # getContactPoints returns tuples where index 8 is contactDistance:
        # negative = penetration, ~0 = touching, positive = separation.
        # Contact partners fail only on penetration deeper than the hard
        # margin; bystanders additionally fail on separations below the
        # clearance (Bullet generates contact points out to its
        # contactBreakingThreshold, 0.02 by default, so millimetre-scale
        # positive distances are reported here).
        near_start = True
        if allowed_robot_escape_margins or demoted_partners:
            near_start = float(
                np.max(np.abs(np.subtract(
                    pt, initial_positions)))) < _START_LOCAL_JOINT_RADIUS
        robot_escape_active = bool(allowed_robot_escape_margins) and near_start
        for body in collision_bodies:
            margin = hard_margin if body in contact_partners \
                else bystander_clearance
            if not near_start and body in demoted_partners:
                margin = _DEMOTED_PARTNER_MARGIN
            if hard_margin_only:
                # A grasp descend (relaxed_direct): penetration fails,
                # proximity does not.
                margin = hard_margin
            robot_margin = margin
            if robot_escape_active and body in allowed_robot_escape_margins:
                robot_margin = allowed_robot_escape_margins[body]
            contacts = p.getContactPoints(robot.robot_id,
                                          body,
                                          physicsClientId=physics_client_id)
            if any(c[8] < robot_margin for c in contacts):
                return True
            for assembly_body, _ in held_assembly:
                # Clearances above Bullet's contactBreakingThreshold
                # (0.02 m) would be silently unenforced: getContactPoints
                # generates no points beyond it. Query closest points out
                # to the clearance instead when the held clearance
                # applies.
                held_margin = margin if hard_margin_only \
                    else held_body_clearances.get(body, margin)
                if assembly_body != held_object and \
                        body in held_new_contact_bodies:
                    held_margin = max(held_margin, _HELD_NEW_CONTACT_MARGIN)
                contacts = p.getClosestPoints(
                    assembly_body,
                    body,
                    held_margin,
                    physicsClientId=physics_client_id) \
                    if held_margin > 0 else p.getContactPoints(
                        assembly_body, body,
                        physicsClientId=physics_client_id)
                contact_distances = [c[8] for c in contacts]
                escape_margin = allowed_shallow_held_margins.get(body)
                if escape_margin is not None:
                    if any(d < escape_margin for d in contact_distances):
                        return True
                    continue
                if any(d < held_margin for d in contact_distances):
                    return True
        return False

    # Collision-aware goal selection: the caller may supply several
    # pose-equivalent IK branches (see _solve_goal_ik_candidates). The
    # branches reach the same end-effector pose but differ in arm
    # configuration, and they are NOT collision-equivalent: one grasp
    # branch can sweep a link ~6 cm through a neighboring block while
    # another clears it. Which branch a single IK solve lands on is
    # seed-dependent, so goal-config rejection used to be a per-seed
    # coin flip (a validation repeat failed with the robot modeled
    # 59 mm inside a standing leg at a grasp goal that other repeats
    # planned fine). Take the first branch whose goal configuration
    # (and fingers-open variant, when a release follows) is collision-
    # free; when none passes, keep the primary target so the caller's
    # failure diagnostics report its contacts.
    if goal_candidates is not None:
        for cand in goal_candidates:
            cand_list = list(cand)
            if _collision_fn(cand_list):
                continue
            if goal_finger_joint is not None:
                cand_release = list(cand_list)
                cand_release[robot.left_finger_joint_idx] = goal_finger_joint
                cand_release[robot.right_finger_joint_idx] = goal_finger_joint
                if _collision_fn(cand_release):
                    continue
            target_positions = cand_list
            break

    if goal_finger_joint is not None:
        release_config = list(target_positions)
        release_config[robot.left_finger_joint_idx] = goal_finger_joint
        release_config[robot.right_finger_joint_idx] = goal_finger_joint
        if _collision_fn(release_config):
            return None

    # The search asks for the distance to every node of its trees again and
    # again, so each configuration's position is computed once.
    ee_positions: Dict[Tuple[float, ...], Any] = {}

    def _ee_position(pt: JointPositions) -> Any:
        key = tuple(pt)
        if key not in ee_positions:
            ee_positions[key] = robot.forward_kinematics(pt).position
        return ee_positions[key]

    def _distance_fn(from_pt: JointPositions, to_pt: JointPositions) -> float:
        # NOTE: only using positions to calculate distance. Should use
        # orientations as well in the near future.
        return sum(np.subtract(_ee_position(from_pt), _ee_position(to_pt))**2)

    birrt = utils.BiRRT(_sample_fn,
                        _extend_fn,
                        _collision_fn,
                        _distance_fn,
                        rng,
                        num_attempts=CFG.pybullet_birrt_num_attempts,
                        num_iters=CFG.pybullet_birrt_num_iters,
                        smooth_amt=CFG.pybullet_birrt_smooth_amt)

    if relaxed_direct:
        # A grasp or place descend (see Phase.direct_descend): the
        # straight Cartesian path to the goal, or nothing. It is
        # accepted when nothing along it penetrates past the hard
        # contact margin; bystander clearance is deliberately not
        # applied, because the path starts directly above the target
        # and anything within clearance of it is the target or a body
        # butted against it. No planned detour: a descend that cannot
        # go straight down is a bad grasp pose, and a detour arrives
        # laterally at the target's height, which is the sweep that
        # knocks it away.
        def _penetration_report(pt: JointPositions) -> str:
            _set_state(pt)
            p.performCollisionDetection(physicsClientId=physics_client_id)
            probes: List[Tuple[int, str]] = [(robot.robot_id, "robot")]
            probes.extend((body, "held object") for body, _ in held_assembly)
            found = []
            for body in sorted(collision_bodies):
                name = (body_names or {}).get(body, f"body {body}")
                for probe, label in probes:
                    depths = [
                        c[8] for c in p.getContactPoints(
                            probe, body, physicsClientId=physics_client_id)
                        if c[8] < hard_margin
                    ]
                    if depths:
                        found.append(f"{label} {-min(depths) * 1000:.1f} mm "
                                     f"into {name}")
            return "; ".join(found) if found else "no penetration found"

        reasons: List[str] = []
        direct = _direct_cartesian_path(robot, initial_positions,
                                        target_positions, _collision_fn,
                                        _penetration_report, goal_finger_joint,
                                        reasons)
        if direct_diagnostics is not None:
            direct_diagnostics.extend(reasons)
        return direct
    ratio = max(1, CFG.pybullet_birrt_path_subsample_ratio)
    path = birrt.query(initial_positions, target_positions)
    if path is None:
        return None
    last = path[-1]
    path = [path[i] for i in range(0, len(path), ratio)]
    # Always include the final waypoint.
    if path[-1] is not last:
        path.append(last)
    if check_step <= 0:
        return path

    def _segment_clear(pt1: JointPositions, pt2: JointPositions) -> bool:
        return not any(_collision_fn(pt) for pt in _fine_extend_fn(pt1, pt2))

    if all(_segment_clear(a, b) for a, b in zip(path, path[1:])):
        return path

    # The path passes through a body between two of its samples (a carried
    # jug went 11 mm into a standing one between samples 9 cm apart, Boil,
    # 2026-12-31). Plan once more with samples close enough to see it. The
    # budget counts collision checks, not seconds, so that a plan does not
    # depend on the speed of the machine.
    checks_left = CFG.pybullet_birrt_replan_max_checks

    def _counted_collision_fn(pt: JointPositions) -> bool:
        nonlocal checks_left
        if checks_left <= 0:
            raise _PlanningBudgetSpent()
        checks_left -= 1
        return _collision_fn(pt)

    fine_birrt = utils.BiRRT(_sample_fn,
                             _fine_extend_fn,
                             _counted_collision_fn,
                             _distance_fn,
                             np.random.default_rng(seed),
                             num_attempts=CFG.pybullet_birrt_num_attempts,
                             num_iters=CFG.pybullet_birrt_num_iters,
                             smooth_amt=CFG.pybullet_birrt_smooth_amt)
    try:
        fine_path = fine_birrt.query(initial_positions, target_positions)
    except _PlanningBudgetSpent:
        return None
    if fine_path is None:
        return None
    # Thin it to about the spacing of a normal path, but take a shorter
    # step wherever the long one would cut a corner through a body.
    stride = max(1, int(round(ratio / (num_interp * check_step))))
    path = [fine_path[0]]
    i = 0
    while i < len(fine_path) - 1:
        step = min(stride, len(fine_path) - 1 - i)
        while step > 1 and not _segment_clear(fine_path[i],
                                              fine_path[i + step]):
            step //= 2
        i += step
        path.append(fine_path[i])
    return path
