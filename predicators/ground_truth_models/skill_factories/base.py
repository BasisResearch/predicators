"""Core abstractions for reusable parameterized skills."""
# pylint: disable=wrong-import-position,ungrouped-imports

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, Iterable, \
    List, Optional, Sequence, Set, Tuple, cast

if TYPE_CHECKING:
    from predicators.envs.pybullet_env import PyBulletEnv

import numpy as np
import pybullet as p
from gym.spaces import Box

from predicators import utils
from predicators.pybullet_helpers.controllers import \
    _build_action_from_joints, _robot_supports_base_action, \
    get_change_fingers_action, get_move_end_effector_to_pose_action
from predicators.pybullet_helpers.geometry import Pose
from predicators.pybullet_helpers.inverse_kinematics import \
    InverseKinematicsError
from predicators.pybullet_helpers.joint import JointPositions
from predicators.pybullet_helpers.link import get_link_state
from predicators.pybullet_helpers.motion_planning import run_motion_planning
from predicators.pybullet_helpers.robots.single_arm import \
    SingleArmPyBulletRobot
from predicators.settings import CFG
from predicators.structs import Action, Array, Object, ParameterizedOption, \
    State, Type


class PhaseAction(Enum):
    """The type of action a phase executes."""
    MOVE_TO_POSE = auto()
    CHANGE_FINGERS = auto()


# Process-wide cache of the simulator envs that skills use for
# collision-aware motion planning, one per env class. A PyBullet DIRECT
# client is never freed (nothing in this codebase calls p.disconnect), so
# constructing a fresh env per SkillConfig — which happens on every
# get_gt_options() call — leaks the entire physics world (~145MB for the
# domino env; the min-block K* probes call get_gt_options per probe and
# drove a run past 12GB). Sharing one env per class is safe because
# _plan_with_simulator re-syncs the full state via _set_state before every
# query. The cache is cleared on config updates (see
# utils.update_config_with_parser): env construction reads CFG, so a config
# change is exactly when a cached simulator goes stale. Evicted envs are
# dropped, not disconnected — SkillConfigs built earlier may still use them.
_SHARED_SIMULATOR_CACHE: Dict[type, Any] = {}


def shared_skill_simulator(env_cls: type) -> Any:
    """Return the process-wide shared motion-planning env for ``env_cls``."""
    sim = _SHARED_SIMULATOR_CACHE.get(env_cls)
    if sim is None:
        sim = env_cls(use_gui=False)
        _SHARED_SIMULATOR_CACHE[env_cls] = sim
    return sim


# Same rationale as _SHARED_SIMULATOR_CACHE, for the robot handle that
# SkillConfig needs: option factories used to call
# env_cls.initialize_pybullet() per get_options() call, leaking a full
# physics world each time even with motion planning off.
_SHARED_ROBOT_CACHE: Dict[type, Any] = {}


def shared_skill_robot(env_cls: Any) -> Any:
    """Return a process-wide robot handle for ``env_cls`` SkillConfigs, backed
    by one cached ``initialize_pybullet`` world per env class."""
    robot = _SHARED_ROBOT_CACHE.get(env_cls)
    if robot is None:
        _, robot, _ = env_cls.initialize_pybullet(using_gui=False)
        _SHARED_ROBOT_CACHE[env_cls] = robot
    return robot


def clear_shared_simulator_cache() -> None:
    """Drop cached skill simulators and robots; called on config changes."""
    _SHARED_SIMULATOR_CACHE.clear()
    _SHARED_ROBOT_CACHE.clear()


@dataclass(frozen=True)
class SkillConfig:
    """Configuration shared across all skill factories for one environment.

    Every skill factory function (``create_pick_skill``, ``create_place_skill``,
    etc.) takes a ``SkillConfig`` as its fourth argument.  Each environment
    options file creates one ``SkillConfig`` and passes it to all its skill
    factory calls.

    Example::

        config = SkillConfig(
            robot=pybullet_robot,
            open_fingers_joint=pybullet_robot.open_fingers,
            closed_fingers_joint=pybullet_robot.closed_fingers,
            fingers_state_to_joint=MyEnv._fingers_state_to_joint,
            robot_init_tilt=MyEnv.robot_init_tilt,   # default 0.0
            robot_init_wrist=MyEnv.robot_init_wrist,  # default 0.0
        )

    Attributes:
        robot: The PyBullet robot instance.
        open_fingers_joint: Joint value for fully open fingers.
        closed_fingers_joint: Joint value for fully closed fingers.
        fingers_state_to_joint: Callable that maps the finger *state feature*
            value to the corresponding joint value.  Signature:
            ``(robot, finger_state_value) -> joint_value``.  Typically
            ``MyEnv._fingers_state_to_joint``.
        collision_bodies: PyBullet body IDs to treat as obstacles during
            BiRRT planning.  Defaults to empty (no collision checking).
        move_to_pose_tol: Squared-distance tolerance for move-to-pose
            terminal (used when BiRRT falls back to incremental IK).
        finger_action_nudge_magnitude: Nudge magnitude for finger drift
            resistance in the wait option and during move phases.
        max_vel_norm: Maximum velocity norm for incremental IK EE movement.
        grasp_tol: Squared-distance tolerance for CHANGE_FINGERS terminal.
        ik_validate: Whether to validate IK solutions.
        robot_init_tilt: Default EE tilt (pitch) angle — the second Euler
            angle in ``[roll=0, pitch, yaw]``.
        robot_init_wrist: Default EE wrist (yaw) angle — the third Euler
            angle.  Usually 0.0 or ``-pi``.
        robot_home_pos: ``(x, y, z)`` home position the robot retreats to
            after push skills.  Required by ``create_push_skill``.
        transport_z: Safe Z height for transit above obstacles during
            pick, place, push, and pour skills.  Default ``0.7``.
        base_standoff: For mobile-base robots, the forward (y) distance at
            which the base parks in front of a reach target (with its x aligned
            to the target x), so the arm reaches it straight forward at a
            comfortable distance instead of sideways over the burner/a jug or
            fully extended.  ``None`` (default) disables base positioning; only
            mobile robots use it.
        base_y_max: Upper bound on the base y while positioning, to keep the
            base clear of the table front.  Default ``inf`` (no clamp).
        extra: Arbitrary dict for environment-specific constants that
            callbacks may need.  Access via ``config.extra["key"]``.
    """
    robot: SingleArmPyBulletRobot
    open_fingers_joint: float
    closed_fingers_joint: float
    fingers_state_to_joint: Callable[[SingleArmPyBulletRobot, float], float]
    collision_bodies: Tuple[int, ...] = ()
    move_to_pose_tol: float = 1e-4
    finger_action_nudge_magnitude: float = 1e-3
    max_vel_norm: float = 0.05
    grasp_tol: float = 5e-4
    ik_validate: bool = True
    robot_init_tilt: float = 0.0
    robot_init_wrist: float = 0.0
    robot_home_pos: Optional[Tuple[float, float, float]] = None
    transport_z: float = 0.7
    base_standoff: Optional[float] = None
    base_y_max: float = float("inf")
    base_align_x: bool = True
    base_home_xy: Optional[Tuple[float, float]] = None
    simulator: Optional[PyBulletEnv] = None
    collision_skip_types: Tuple[str, ...] = ()
    sim_extra_collision_bodies: Tuple[int, ...] = ()
    # Per-env override for the held object's bystander clearance during
    # BiRRT (metres); see pybullet_birrt_held_bystander_clearance in
    # settings.py. ``None`` (default) uses the global setting. Envs whose
    # bystanders topple from a graze (dominoes) should raise this above
    # pybullet_birrt_bystander_clearance; envs with tight corridors
    # cannot afford it.
    held_bystander_clearance: Optional[float] = None
    # Grasp-relative release for place skills: at the drop pose the
    # gripper opens GRADUALLY just until the simulator drops the grasp
    # constraint (observed as is_held flipping in the state), opens
    # ``_RELEASE_CLEAR_SLACK`` further so the pads clear the released
    # object, retreats HOLDING that width, and only fully opens back at
    # transport height. The release width therefore derives from the
    # measured grasp width of whatever is held - no per-object constant -
    # and the side clearance a placement needs shrinks from the full
    # opening span (±4 cm) to roughly the object thickness plus a few
    # millimetres. Requires the env to expose holding via an ``is_held``
    # object feature (all current place-skill envs do). False restores
    # the legacy full open at the drop pose.
    release_until_ungrasped: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)


def build_params_space(
    param_defs: Sequence[Tuple[str, float, float]],
) -> Tuple[Box, Tuple[str, ...]]:
    """Build a params_space and description from ``(name, low, high)`` tuples.

    Returns:
        ``(params_space, params_description)``
    """
    names = tuple(name for name, _, _ in param_defs)
    low = np.array([lo for _, lo, _ in param_defs], dtype=np.float64)
    high = np.array([hi for _, _, hi in param_defs], dtype=np.float64)
    return Box(low=low, high=high, dtype=np.float64), names


def _fmt_option_params(params: Array) -> str:
    """Render an option's continuous params for failure messages.

    Failure messages are the agent's only channel for learning which
    parameter values produced an infeasible target, so echo them
    compactly (``[0.05, 0.02]``; ``[]`` for parameter-free options).
    """
    return "[" + ", ".join(f"{float(v):.4g}" for v in params) + "]"


# ---------------------------------------------------------------------------
# Public type aliases
# ---------------------------------------------------------------------------

# Callback signature shared by ALL skill factory ``get_target_pose_fn`` args.
# (state, objects, params, config) -> (x, y, z, yaw)
TargetPoseFn = Callable[[State, Sequence[Object], Array, SkillConfig],
                        Tuple[float, float, float, float]]

# ---------------------------------------------------------------------------
# Internal type aliases for Phase target functions
# ---------------------------------------------------------------------------

# For MOVE_TO_POSE: returns (current_pose, target_pose, finger_status)
MoveToPoseTargetFn = Callable[[State, Sequence[Object], Array, SkillConfig],
                              Tuple[Pose, Pose, str]]

# For CHANGE_FINGERS: returns (current_val, target_val)
ChangeFingersTargetFn = Callable[[State, Sequence[Object], Array, SkillConfig],
                                 Tuple[float, float]]

# Memory keys used per phase, keyed by phase object id.
_BIRRT_TRAJ_KEY = "birrt_traj_{}"  # stores List[JointPositions] or None
_BIRRT_STEP_KEY = "birrt_step_{}"  # stores int index into trajectory
_BIRRT_DETOUR_KEY = "birrt_detour_{}"  # planned free-space approach detour
_BIRRT_FINGER_KEY = "birrt_finger_{}"  # stores finger_status str
_BIRRT_HOLD_KEY = "birrt_hold_{}"  # consecutive re-commands of a waypoint
_BIRRT_LAST_CMD_KEY = "birrt_last_cmd_{}"  # index of the waypoint last sent
_BIRRT_SETTLED_KEY = "birrt_settled_{}"  # replay tail done settling
# Between the planner seeds of one path's extra attempts: far more than the
# offsets that repeat rollouts add to CFG.seed (decorrelated_rollout_seed).
_PLAN_SEED_STRIDE = 100_003
_BIRRT_TAIL_REPLANS_KEY = "birrt_tail_replans_{}"  # replans for a moved target
_FINGER_TARGET_KEY = "finger_target_{}"  # anchored CHANGE_FINGERS target

# Grasp-relative release (SkillConfig.release_until_ungrasped): the
# opening commanded at the drop pose (anchored at the measured grasp
# width) while waiting for the simulator to drop the grasp constraint,
# and how much further the gripper opens once the release is observed so
# the pads clear the released object before the hold-width retreat. The
# open step must exceed every env's _finger_action_tol or that env never
# classifies the action as "opening" and never releases the constraint -
# all envs now share the base 1e-4, but grow's since-removed 5e-3
# override once silently swallowed a 2mm step (caught by its jug tests),
# so the step stays comfortably large. The planner's release-clearance
# check budgets the worst-case width: grasp + open step + clear slack +
# margin.
_RELEASE_OPEN_STEP = 0.01
# 8mm slack = ~4mm per-side pad clearance for a centered object. The
# pads are NOT generally centered on the released object: the grasp's
# IK residual offsets the EE from the object by several mm (and
# held-offset-compensated placements aim the OBJECT, not the EE), so a
# 4mm total slack left <2mm real clearance and the Retreat phase
# started in shallow contact with the just-released block (observed
# -1.5mm on bridge legs). The release-clearance check budgets this
# width at the drop pose, so denser scenes fail at planning, not
# execution.
_RELEASE_CLEAR_SLACK = 0.008
_RELEASE_CHECK_BUFFER = _RELEASE_OPEN_STEP + _RELEASE_CLEAR_SLACK + 0.002
# Goal-IK seeds tried before the random restarts (current joints, then
# home); their candidates lead the returned branch order, see
# PhaseSkill._solve_goal_ik_candidates.
_NUM_PRIORITY_GOAL_IK_SEEDS = 2
_IK_STALL_BEST_KEY = "ik_stall_best_{}"  # best EE-to-target distance seen
_DWELL_COUNT_KEY = "dwell_count_{}"  # post-terminal hold steps taken
_STROKE_BEST_KEY = "stroke_best_{}"  # gentle stroke: best EE distance
_STROKE_NOPROG_KEY = "stroke_noprog_{}"  # gentle stroke: no-progress steps
_IK_STALL_COUNT_KEY = "ik_stall_count_{}"  # steps since last improvement
_IK_STALL_DONE_KEY = "ik_stall_done_{}"  # stall accepted as arrival (verified)
_AIM_OFFSET_KEY = "aim_offset"  # option-scoped learned xy aim (meters)
_FROZEN_TARGET_KEY = "frozen_target_{}"  # Phase.freeze_target: (pose, fingers)


def _stroke_step_norm(phase: "Phase", params: Array) -> Optional[float]:
    """The phase's EE step clamp in metres, or None when it is not a gentle
    stroke: ``step_norm_fn`` of the params when set, else ``max_step_norm``."""
    if phase.step_norm_fn is not None:
        return float(phase.step_norm_fn(params))
    return phase.max_step_norm


_PHASE_RETRY_KEY = "phase_retries_{}"  # verified-advance retries used


@dataclass
class Phase:
    """A single phase in a multi-phase skill.

    Attributes:
        name: Human-readable phase name (for logging).
        action_type: Whether this phase moves the EE or changes fingers.
        target_fn: Callable that computes targets from state/objects/params.
            For MOVE_TO_POSE: returns (current_pose, target_pose, finger_status)
            For CHANGE_FINGERS: returns (current_val, target_val)
        terminal_fn: Optional custom terminal condition override.
            Signature: (state, objects, params, config) -> bool
        finger_tol: Tolerance for CHANGE_FINGERS terminal (defaults to
            config.grasp_tol if None).
        use_motion_planning: If True (default) and action_type is
            MOVE_TO_POSE, use BiRRT to plan a joint-space trajectory on the
            first call and cache it; subsequent calls pop waypoints from the
            cached plan. Falls back to incremental IK if planning fails.
            If False, always use incremental IK stepping.
    """
    name: str
    action_type: PhaseAction
    # Union[MoveToPoseTargetFn, ChangeFingersTargetFn]; typed as Any to
    # avoid Pylance issues when unpacking return tuples after runtime
    # dispatch on action_type.
    target_fn: Any
    terminal_fn: Optional[Callable[
        [State, Sequence[Object], Array, SkillConfig], bool]] = None
    finger_tol: Optional[float] = None
    # For CHANGE_FINGERS: "open" or "close". When set, the terminal uses
    # an asymmetric tolerance (must reach at least target − √tol when
    # opening, at most target + √tol when closing) instead of the
    # symmetric (target − current)² < tol — which can falsely accept a
    # state where fingers haven't moved off the opposite endpoint.
    finger_direction: Optional[str] = None
    use_motion_planning: bool = field(
        default_factory=lambda: CFG.skill_phase_use_motion_planning)
    expect_contact: bool = False
    allow_shallow_held_object_contacts: bool = False
    # Evaluate ``target_fn`` once, on the phase's first step, and hold
    # that target for the rest of the phase. A stroke aimed at a body
    # that moves on contact (a tile that slides away from the push)
    # must not chase it: re-aiming every step turns the stroke into a
    # pursuit that ends at the arm's reach limit instead of at the
    # planned contact point.
    freeze_target: bool = False
    # Force validated (iterative) IK for this phase's BiRRT goal pose, even
    # when CFG.pybullet_ik_validate is False. Unvalidated IK can return a goal
    # config whose EE pose is numerically close but whose gripper slightly
    # penetrates the very object being approached (the grasp target), making
    # BiRRT reject an otherwise-reachable grasp. Validating only this phase's
    # goal fixes that without the cost/regressions of globally validating
    # every transport/retreat IK.
    validate_ik: bool = False
    # A grasp or place descend: the previous phase parked the end
    # effector directly above the target, so the straight path down to
    # the (validated) goal configuration meets nothing but the target
    # and whatever is butted against it. The phase takes that path under
    # the hard contact margin alone - no bystander clearance - or fails;
    # it never plans a detour. The planner's clearance check used to
    # reject a descend between butted neighbours (a glued span row) and
    # return a detour arriving laterally at block-top height, which its
    # waypoint-resolution check accepted and the executed sweep did not
    # (bridge seed 3, 2026-09-04: planner seed 6 raked the target off
    # the table; the same plan ran clean on the real board). A descend
    # that cannot go straight down is a bad grasp pose, and the failure
    # names the blocking body so the caller can change the pose.
    # The path is a straight CARTESIAN line chained through IK
    # (motion_planning._direct_cartesian_path: lift, cross, descend),
    # replayed in short steps with the post-path convergence clamped to
    # the same step. A joint-space segment is an arc in the workspace:
    # a bridge grasp descent bowed 26 mm off its vertical, set a finger
    # pad on the standing block it was to straddle, and the unguarded
    # single-shot IK that then chased the toppling block flipped the
    # arm branch and swept it off the table (2026-09-07 seed 2).
    direct_descend: bool = False
    # Non-contact approaches may prefer a Cartesian descent without requiring
    # it: a joint-limit obstruction can instead be routed around by BiRRT.
    # Never enable this for a contact stroke or a constrained grasp/place.
    allow_approach_detour: bool = False
    # What a direct path does when the arm cannot follow it (the
    # tracking gate re-commands a waypoint past
    # CFG.pybullet_direct_path_max_hold_steps, or the post-path
    # convergence stalls): ``"fail"`` raises OptionExecutionFailure
    # naming the contact; ``"advance"`` moves on to the next phase from
    # wherever the path reached - a place descend blocked early hands
    # over to its settle stroke, whose verification then lifts and
    # re-approaches. Pressing on through the remaining waypoints is what
    # neither does: a held span stopped 40 mm short on a neighbour's
    # corner and the next 44 mm step launched the welded pair off the
    # table (2026-09-07 seed 1).
    on_blocked: str = "fail"
    # For a direct descend aimed at a body read from the scene (a grasp
    # target): abort with OptionExecutionFailure when that body has
    # moved this far (metres) from the pose the path was planned for.
    # A standing block that a finger pad has started to tip drops
    # millimetres at once; stopping there leaves it standing, chasing
    # its live pose knocks it over. Requires ``freeze_target``.
    disturbance_abort_tol: Optional[float] = None
    # Additionally collision-check this phase's BiRRT goal config with the
    # fingers OPEN. Set on a place descent whose next phase opens the
    # gripper: the opening sweep itself is not planned, so a drop pose
    # whose opening fingers would clip a neighbor (e.g. a domino placed
    # closer to the previous one than the finger span) must be rejected
    # at planning time, not discovered by toppling the neighbor.
    check_release_clearance: bool = False
    # For an incremental-IK lift clear of whatever it just released: a
    # step whose commanded orientation needs a joint past its limit is
    # solved for the position alone (the gripper ends a few degrees off
    # the commanded orientation) instead of letting the action's clip to
    # the limits pin that joint and push the end effector sideways. A
    # Fetch that has set a jug down close to its base holds the wrist
    # flex within 0.02 rad of its limit; each 5 cm of upright lift then
    # slid the open fingers 2-3 cm along the jug's handle into its body,
    # dragging the jug 3-8 cm off its placement (boil, 2026-09-25).
    relax_orientation_at_joint_limits: bool = False
    # For CHANGE_FINGERS phases whose target depends on the CURRENT finger
    # value (e.g. a grasp-relative release width of "current + slack"):
    # freeze the target at its first evaluation for the rest of the phase.
    # Without anchoring, "current + slack" ratchets - each step the fingers
    # open, the target moves further out, and the phase never terminates
    # short of fully open.
    anchor_finger_target: bool = False
    # Hold at the reached target for this many extra policy steps after
    # the phase's terminal condition first holds, before advancing to
    # the next phase (the policy keeps commanding the same target,
    # which is a hold). Use for "move there and DWELL" semantics --
    # e.g. a glue application that requires sustained tip proximity
    # rather than a drive-by crossing. Only delays PHASE advancement:
    # a dwell on the FINAL phase does not delay the option's overall
    # terminal (the counter lives in the policy, which stops running
    # once the option is terminal).
    dwell_steps: int = 0
    # Gentle-stroke mode for incremental-IK phases that deliberately seek
    # contact (e.g. a place's settle-to-contact). When set, this overrides
    # the EE step clamp (meters per step; default config.max_vel_norm), and
    # additionally arms the rails in _execute_gentle_stroke:
    #   - a joint-jump guard: a mm-scale EE step never legitimately needs a
    #     multi-radian joint move, but single-shot IK (the panda path) can
    #     return a wrist-flipped branch near contact; executing that action
    #     drags the held object through the scene, so the step is replaced
    #     by a hold-position action instead;
    #   - give-up advance: after a run of no-progress steps (pinned by
    #     the guard, blocked by a robot-side contact, or saturated at a
    #     joint limit) the stroke gives up and advances to the next
    #     phase (best-effort semantics: continuing from wherever it
    #     reached beats aborting the option);
    #   - a final-phase stroke keeps the incremental-IK stall abort
    #     (see _check_ik_stall) as its escape instead.
    max_step_norm: Optional[float] = None
    # A parameter-dependent step clamp: called with the option's params,
    # returns the metres per step for this phase and arms the gentle-
    # stroke rails exactly as a constant ``max_step_norm`` does. For a
    # stroke whose SPEED is a skill parameter (a push whose exit speed
    # sets how far the pushed body travels). Takes precedence over
    # ``max_step_norm`` when both are set.
    step_norm_fn: Optional[Callable[[Array], float]] = None
    # Verified advancement: when set, this phase only advances (on its
    # terminal condition OR a gentle stroke's give-up) if verify_fn
    # returns True on the current state. When it returns False and
    # retry budget remains, the skill REWINDS to the phase named
    # retry_to_phase (clearing the rewound phases' cached trajectories
    # and counters, but keeping any learned stroke bias) and re-runs
    # from there. Use for outcome-critical phases whose success the
    # terminal condition alone cannot certify -- e.g. a place's
    # settle-to-contact terminates on FIRST contact, which under a
    # plant-sag deflection can happen centimeters from the commanded
    # spot; verifying the held object's xy before release converts
    # that into a lift-and-re-descend. After max_retries unverified
    # attempts the phase advances anyway (best-effort).
    verify_fn: Optional[Callable[[State, Sequence[Object], Array, SkillConfig],
                                 bool]] = None
    retry_to_phase: Optional[str] = None
    max_retries: int = 0
    # When set, exhausting the verification budget raises
    # ``OptionExecutionFailure`` with this message instead of advancing
    # best-effort. Use for phases whose failed verification proves the
    # option's outcome is already lost -- e.g. a pick whose "grasped"
    # object did not rise with the gripper: pressing on only defers the
    # failure to a downstream option with less context to report it.
    verify_failure_msg: Optional[str] = None
    # What the phase must have reached when it ends. Called at its end; a
    # returned ``(detail, public)`` pair ends the option there with an
    # ``OptionExecutionFailure``: ``detail`` for the logs, ``public`` for
    # the agent (see ``utils.PUBLIC_REASON``). Unlike ``verify_fn`` it has
    # no retry, and a stalled stroke that meets it is still a stall.
    outcome_error_fn: Optional[Callable[[State], Optional[Tuple[str,
                                                                str]]]] = None
    # For a motion-planned MOVE_TO_POSE phase: end in these joint positions,
    # not in whichever arm posture IK finds for the hand's target. The phase
    # is over at once if the arm is there already. ``target_fn`` still gives
    # the hand's end pose, which the phase steps to by incremental IK when it
    # has no path (with ``expect_contact``).
    goal_joints_fn: Optional[Callable[[SkillConfig], JointPositions]] = None
    # How it gets there: False plans a collision-free path. True moves the
    # hand straight to its end pose and turns the arm on the way, unchecked,
    # as a retreat out of contact does (see ``_glide_to_joints``).
    glide: bool = False


class PhaseSkill:
    """A multi-phase controller that builds a ParameterizedOption.

    Each phase is executed sequentially. The skill advances to the next
    phase when the current phase's terminal condition is met. The overall
    skill terminates when the last phase is terminal.

    For MOVE_TO_POSE phases with use_motion_planning=True (the default),
    BiRRT plans a collision-free joint-space trajectory on the first call
    and caches it in the option memory dict. Subsequent calls pop waypoints
    from the cached plan one at a time. If BiRRT fails, the phase falls back
    to incremental IK delta-stepping.

    Usage:
        option = PhaseSkill("Pick", types, params_space, config, phases).build()
    """

    def __init__(self,
                 name: str,
                 types: Sequence[Type],
                 params_space: Box,
                 config: SkillConfig,
                 phases: List[Phase],
                 params_description: Optional[Tuple[str, ...]] = None,
                 base_mode: Optional[str] = None) -> None:
        assert len(phases) > 0
        self._name = name
        self._types = types
        self._params_space = params_space
        self._config = config
        self._phases = phases
        self._params_description = params_description
        # Mobile-base positioning mode for this skill (None disables it):
        #   "home"        park at the robot's home base (good offset to press a
        #                 switch; diagonal fixed-base reach for far targets).
        #   "align_left"  slide base x toward the target but not right of home
        #                 (frees the over-the-burner reach), forward in y.
        #   "diag"        keep base x at home, move forward in y (diagonal carry
        #                 that clears an adjacent jug / the faucet body).
        self._base_mode = base_mode
        # Collision diagnostics from the most recent failed BiRRT plan,
        # attached to the OptionExecutionFailure so agents learn which
        # object blocked the motion plan.
        self._last_plan_diagnostics: List[str] = []
        self._last_plan_used_detour = False

    def build(self) -> ParameterizedOption:
        """Build and return the ParameterizedOption."""
        return ParameterizedOption(
            self._name,
            types=self._types,
            params_space=self._params_space,
            policy=self._policy,
            initiable=self._initiable,
            terminal=self._terminal,
            params_description=self._params_description,
        )

    def _initiable(self, state: State, memory: Dict, objects: Sequence[Object],
                   params: Array) -> bool:
        del state, objects, params  # unused
        # A grounded option is re-executed by several callers (the
        # explorer's certified-plan replay, execution-monitor suffix
        # replans, validation rollouts). Everything this skill keeps in
        # memory - the BiRRT waypoint cache, the learned aim offset,
        # retry/dwell/stall counters, finger targets - describes ONE
        # execution; carried into the next one it drives the phases from
        # stale state (cached waypoints from a different start pose,
        # exhausted retries, a correction offset for a landing that never
        # happened). Start every execution clean.
        memory.clear()
        memory["phase_idx"] = 0
        return True

    def _policy(self, state: State, memory: Dict, objects: Sequence[Object],
                params: Array) -> Action:
        phase_idx = memory["phase_idx"]
        phase = self._phases[phase_idx]

        # Check if current phase is terminal → advance. A phase with
        # dwell_steps holds at its reached target for that many extra
        # policy steps before advancing (the policy keeps commanding the
        # same phase target, which is a hold). The counter lives here,
        # in the once-per-step policy, NOT in _phase_is_terminal --
        # terminal checks can run several times per step (policy +
        # monitors) and would over-count.
        if self._phase_is_terminal(phase, state, memory, objects, params):
            dwell_key = _DWELL_COUNT_KEY.format(id(phase))
            dwelled = memory.get(dwell_key, 0)
            if dwelled < phase.dwell_steps:
                memory[dwell_key] = dwelled + 1
                return self._execute_phase(phase, state, memory, objects,
                                           params)
            error = None if phase.outcome_error_fn is None else \
                phase.outcome_error_fn(state)
            if error is not None:
                detail, public = error
                raise utils.OptionExecutionFailure(
                    f"[{self._name}/{phase.name}] {detail}",
                    info={utils.PUBLIC_REASON: public})
            retry_action = self._maybe_retry_phase(phase, state, memory,
                                                   objects, params)
            if retry_action is not None:
                return retry_action
            phase_idx += 1
            memory["phase_idx"] = phase_idx
            if phase_idx >= len(self._phases):
                # Should not be called after overall terminal, but guard.
                phase_idx = len(self._phases) - 1
                memory["phase_idx"] = phase_idx
            phase = self._phases[phase_idx]
            if phase.goal_joints_fn is not None and \
                    phase_idx < len(self._phases) - 1 and \
                    self._phase_is_terminal(phase, state, memory, objects,
                                            params):
                # The arm is in the posture already: spend no step on it.
                phase_idx += 1
                memory["phase_idx"] = phase_idx
                phase = self._phases[phase_idx]
            logging.debug("[%s] Advanced to phase %d: %s", self._name,
                          phase_idx, phase.name)

        return self._execute_phase(phase, state, memory, objects, params)

    def _execute_phase(self, phase: Phase, state: State, memory: Dict,
                       objects: Sequence[Object], params: Array) -> Action:
        """Dispatch one policy step of ``phase`` by its action type."""
        if phase.action_type == PhaseAction.MOVE_TO_POSE:
            return self._execute_move(phase, state, memory, objects, params)
        assert phase.action_type == PhaseAction.CHANGE_FINGERS
        return self._execute_fingers(phase, state, memory, objects, params)

    def _finger_target(self, phase: Phase, state: State, memory: Dict,
                       objects: Sequence[Object],
                       params: Array) -> Tuple[float, float]:
        """(current, target) finger values for a CHANGE_FINGERS phase, freezing
        the target at its first evaluation when the phase asks for anchoring
        (grasp-relative targets would otherwise ratchet)."""
        current_val, target_val = phase.target_fn(state, objects, params,
                                                  self._config)
        if phase.anchor_finger_target:
            key = _FINGER_TARGET_KEY.format(id(phase))
            if key not in memory:
                memory[key] = target_val
            target_val = memory[key]
        return current_val, target_val

    def _terminal(self, state: State, memory: Dict, objects: Sequence[Object],
                  params: Array) -> bool:
        phase_idx = memory["phase_idx"]
        if phase_idx < len(self._phases) - 1:
            return False
        phase = self._phases[phase_idx]
        if not self._phase_is_terminal(phase, state, memory, objects, params):
            return False
        # Verified advancement for the FINAL phase: _policy's advance
        # path (where verify_fn normally runs) is never reached for it,
        # because executors check terminal before calling the policy. So
        # the option-level terminal enforces it: while a retry or an
        # honest failure is still pending, the option is not done -- the
        # next policy call resolves it (rewinds, or raises
        # verify_failure_msg). Only a best-effort phase (no failure
        # message, budget spent) terminates unverified. The same goes for
        # an outcome the phase did not reach (outcome_error_fn).
        if phase.outcome_error_fn is not None and \
                phase.outcome_error_fn(state) is not None:
            return False
        if phase.verify_fn is None:
            return True
        if phase.verify_fn(state, objects, params, self._config):
            return True
        used = memory.get(_PHASE_RETRY_KEY.format(id(phase)), 0)
        if used < phase.max_retries or phase.verify_failure_msg is not None:
            return False
        return True

    # ------------------------------------------------------------------
    # Phase terminal conditions
    # ------------------------------------------------------------------

    def _phase_is_terminal(self, phase: Phase, state: State, memory: Dict,
                           objects: Sequence[Object], params: Array) -> bool:
        """Check if a phase has reached its terminal condition."""
        # Custom terminal override takes priority.
        if phase.terminal_fn is not None:
            return phase.terminal_fn(state, objects, params, self._config)

        if phase.action_type == PhaseAction.CHANGE_FINGERS:
            current_val, target_val = self._finger_target(
                phase, state, memory, objects, params)
            tol = phase.finger_tol if phase.finger_tol is not None \
                else self._config.grasp_tol
            tol_lin = float(np.sqrt(tol))
            if phase.finger_direction == "open":
                return bool(current_val >= target_val - tol_lin)
            if phase.finger_direction == "close":
                return bool(current_val <= target_val + tol_lin)
            return bool((target_val - current_val)**2 < tol)

        # MOVE_TO_POSE
        if memory.get(_IK_STALL_DONE_KEY.format(id(phase))):
            # A verified stall (see _check_ik_stall) accepted the plant's
            # steady state as arrival; the pose terminal would hold the
            # phase open forever at the unreachable residual.
            return True
        if phase.use_motion_planning:
            return self._birrt_phase_is_terminal(phase, state, memory, objects,
                                                 params)
        return self._ik_phase_is_terminal(phase, state, memory, objects,
                                          params)

    def _birrt_phase_is_terminal(self, phase: Phase, state: State,
                                 memory: Dict, objects: Sequence[Object],
                                 params: Array) -> bool:
        """Terminal for a BiRRT-planned phase.

        Returns True when the cached trajectory is fully consumed, or
        when the fallback IK terminal is satisfied (BiRRT planning
        failed). Returns False if the trajectory hasn't been computed
        yet (first call).
        """
        pid = id(phase)
        traj_key = _BIRRT_TRAJ_KEY.format(pid)
        step_key = _BIRRT_STEP_KEY.format(pid)

        if traj_key not in memory:
            # Trajectory not yet computed — not terminal, unless the arm
            # is in the phase's goal posture already.
            if phase.goal_joints_fn is None:
                return False
            gap, _ = self._arm_joint_gap(
                phase.goal_joints_fn(self._config),
                cast(utils.PyBulletState, state).joint_positions)
            return gap <= self._goal_joints_tol

        traj = memory[traj_key]
        if traj is None:
            # BiRRT failed; use distance-based terminal (IK fallback mode).
            return self._ik_phase_is_terminal(phase, state, memory, objects,
                                              params)

        # All waypoints consumed — fall back to position-based terminal so
        # the phase doesn't end until the robot has actually converged to the
        # target (position control may lag behind the commanded trajectory,
        # and IK inaccuracy means the final waypoint may not exactly match
        # the target Cartesian pose).
        if memory[step_key] >= len(traj):
            if phase.goal_joints_fn is not None:
                # The posture is the goal, so the hand's position alone
                # does not end the phase. The holds bound the settling.
                pb_state = cast(utils.PyBulletState, state)
                gap, _ = self._arm_joint_gap(traj[-1],
                                             pb_state.joint_positions)
                holds = memory.get(_BIRRT_HOLD_KEY.format(pid), 0)
                return gap <= self._goal_joints_tol or \
                    holds >= CFG.pybullet_birrt_replay_max_hold_steps
            return self._ik_phase_is_terminal(phase, state, memory, objects,
                                              params)
        return False

    def _ik_phase_is_terminal(self, phase: Phase, state: State, memory: Dict,
                              objects: Sequence[Object],
                              params: Array) -> bool:
        """Distance-based terminal for incremental IK phases."""
        current_pose, target_pose, _ = self._phase_targets(
            phase, state, memory, objects, params)
        squared_dist = np.sum(
            np.square(np.subtract(current_pose.position,
                                  target_pose.position)))
        return bool(squared_dist < self._config.move_to_pose_tol)

    def _phase_targets(self, phase: Phase, state: State, memory: Dict,
                       objects: Sequence[Object],
                       params: Array) -> Tuple[Pose, Pose, str]:
        """``phase.target_fn`` with the option's learned aim offset applied to
        the target xy.

        The offset (see the aim learning in ``_maybe_retry_phase``) re-
        aims EVERY move target of the option upstream of a measured
        repeatable plant drift, so the approach phases arrive pre-
        compensated and the final contact stroke descends nearly
        vertically instead of having to outrun the sag laterally (a 3
        mm-clamped stroke cannot: its lateral command component tops out
        below the ~2 mm/step sag).
        """
        current_pose, target_pose, finger_status = phase.target_fn(
            state, objects, params, self._config)
        if phase.freeze_target:
            key = _FROZEN_TARGET_KEY.format(id(phase))
            frozen = memory.get(key)
            if frozen is None:
                memory[key] = (target_pose, finger_status)
            else:
                target_pose, finger_status = frozen
        aim = memory.get(_AIM_OFFSET_KEY)
        if aim is not None:
            target_pose = Pose(
                (target_pose.position[0] + aim[0],
                 target_pose.position[1] + aim[1], target_pose.position[2]),
                target_pose.orientation)
        return current_pose, target_pose, finger_status

    def _held_contact_liftoff_applies(self, phase: Phase, state: State,
                                      memory: Dict, objects: Sequence[Object],
                                      params: Array) -> bool:
        """Whether a BiRRT refusal should become an incremental-IK lift-off.

        True when the phase tolerates shallow held-object contact, its
        target lies ABOVE the current end effector (a retreat or lift,
        whose motion leaves the contact - a place descend carries the
        same tolerance flag but moves into its support, and pressing on
        with incremental IK there is not a lift-off), and the planner's
        diagnostics name ONLY start-configuration contacts of the held
        object: no goal contact (the target itself is infeasible) and no
        robot-body contact (the arm, not the payload, is wedged).
        """
        if not phase.allow_shallow_held_object_contacts:
            return False
        diags = self._last_plan_diagnostics
        if not diags:
            return False
        if not all(
                d.startswith("START: ") and not d.startswith("START: robot ")
                for d in diags):
            return False
        current_pose, target_pose, _ = self._phase_targets(
            phase, state, memory, objects, params)
        return target_pose.position[2] > current_pose.position[2] + 1e-3

    def _check_ik_stall(self, phase: Phase, state: State, memory: Dict,
                        objects: Sequence[Object], params: Array) -> None:
        """Abort the option when incremental IK stops making progress.

        Tracks the best end-effector-to-target distance in the option's
        memory; ``_ik_stall_window`` consecutive steps without improving
        it by ``_ik_stall_min_progress`` raise
        ``OptionExecutionFailure`` (the incremental-IK distance terminal
        can otherwise never fire, leaving the arm thrashing until the
        episode horizon).
        """
        current_pose, target_pose, _ = self._phase_targets(
            phase, state, memory, objects, params)
        dist = float(
            np.linalg.norm(
                np.subtract(current_pose.position, target_pose.position)))
        pid = id(phase)
        best_key = _IK_STALL_BEST_KEY.format(pid)
        count_key = _IK_STALL_COUNT_KEY.format(pid)
        best = memory.get(best_key)
        # Holding AT the target (a dwell, or a phase whose custom terminal
        # has not fired yet) is not a stall: there is no progress left to
        # make.
        at_target = dist * dist < self._config.move_to_pose_tol
        if best is None or at_target or \
                dist < best - self._ik_stall_min_progress:
            memory[best_key] = dist
            memory[count_key] = 0
            return
        memory[count_key] = memory.get(count_key, 0) + 1
        if memory[count_key] >= self._ik_stall_window:
            if phase.verify_fn is not None and phase.verify_fn(
                    state, objects, params, self._config):
                # The plant's steady state fell short of the pose target,
                # but the phase's own success criterion already holds -
                # the shortfall is sag, not obstruction, so arriving is
                # the honest verdict. Measured on the 2026-09-02 bridge
                # seed3 cycle-2 eval: lifting the welded 3-span row by
                # its middle block settled the EE at 10.0-10.4 mm from
                # the lift target against the 10 mm terminal tolerance -
                # object risen well past the verify bar - and the abort
                # turned a sub-millimeter residual into episode death (a
                # same-plan replay converged just inside and succeeded).
                logging.warning(
                    "[%s/%s] incremental-IK stalled %.3f m short of the "
                    "target, but the phase's verification already passes; "
                    "completing the phase at the plant's steady state "
                    "instead of aborting.", self._name, phase.name, dist)
                memory[_IK_STALL_DONE_KEY.format(pid)] = True
                return
            tgt = target_pose.position
            contact_report = self._stall_contact_report(
                cast(utils.PyBulletState, state))
            raise utils.OptionExecutionFailure(
                f"[{self._name}/{phase.name}] incremental-IK stalled: no "
                f"end-effector progress in {self._ik_stall_window} steps "
                f"({dist:.3f} m from the target ({tgt[0]:.3f}, {tgt[1]:.3f}, "
                f"{tgt[2]:.3f}) commanded by params "
                f"{_fmt_option_params(params)}); aborting option."
                f"{contact_report}")

    def _maybe_retry_phase(self,
                           phase: Phase,
                           state: State,
                           memory: Dict,
                           objects: Sequence[Object],
                           params: Array,
                           learn_aim: bool = True) -> Optional[Action]:
        """Verified advancement (see ``Phase.verify_fn``): when the finishing
        phase fails its verification and retry budget remains, rewind to
        ``phase.retry_to_phase`` and return that phase's next action; otherwise
        return None (advance normally).

        With ``learn_aim`` (a gentle stroke's terminal-time rewind), the
        stroke's xy error to its own target is folded into a per-phase
        AIM OFFSET before rewinding: the retried stroke steps toward
        ``target + aim``, so a repeatable plant drift (gravity+payload
        sag walks a bridge settle stroke ~15 mm toward the robot base,
        repeatable to ~1 mm) is cancelled FEEDFORWARD. Aiming upstream
        of the sag keeps the servo unstrained -- an earlier attempt at
        per-step anti-bias servoing held the stroke on target but stored
        ~8 mm of command strain, and the arm's relaxation snap at the
        instant the grasp constraint dropped dragged the released object
        ~5 mm through the still-close finger pads. Give-up rewinds
        (blocked strokes) pass ``learn_aim=False``: their error vector
        measures the obstruction, not the sag.
        """
        if phase.verify_fn is None:
            return None
        if phase.verify_fn(state, objects, params, self._config):
            return None
        retry_key = _PHASE_RETRY_KEY.format(id(phase))
        used = memory.get(retry_key, 0)
        if used >= phase.max_retries:
            if phase.verify_failure_msg is not None:
                raise utils.OptionExecutionFailure(
                    f"[{self._name}/{phase.name}] "
                    f"{phase.verify_failure_msg}")
            logging.debug(
                "[%s/%s] verification failed after %d retries; "
                "advancing best-effort.", self._name, phase.name, used)
            return None
        memory[retry_key] = used + 1
        if learn_aim and _stroke_step_norm(phase, params) is not None:
            # Error measured against the TRUE (unaimed) target: the aim
            # update law is aim -= (current - true_target), which
            # accumulates correctly across retries.
            current_pose, target_pose, _ = phase.target_fn(
                state, objects, params, self._config)
            aim = np.array(memory.get(_AIM_OFFSET_KEY, (0.0, 0.0)),
                           dtype=np.float64)
            err_xy = np.subtract(current_pose.position[:2],
                                 target_pose.position[:2])
            aim = aim - err_xy
            aim_norm = float(np.linalg.norm(aim))
            if aim_norm > self._stroke_aim_max:
                aim = aim * (self._stroke_aim_max / aim_norm)
            memory[_AIM_OFFSET_KEY] = (float(aim[0]), float(aim[1]))
            logging.debug(
                "[%s/%s] landing error (%.1f, %.1f) mm; retry aim "
                "offset (%.1f, %.1f) mm.", self._name, phase.name,
                err_xy[0] * 1000, err_xy[1] * 1000, aim[0] * 1000,
                aim[1] * 1000)
        assert phase.retry_to_phase is not None
        target_idx = next(i for i, ph in enumerate(self._phases)
                          if ph.name == phase.retry_to_phase)
        cur_idx = memory["phase_idx"]
        assert target_idx <= cur_idx
        for ph in self._phases[target_idx:cur_idx + 1]:
            self._clear_phase_memory(ph, memory)
        memory["phase_idx"] = target_idx
        logging.debug(
            "[%s/%s] verification failed; rewinding to phase "
            "%d: %s (retry %d/%d).", self._name, phase.name, target_idx,
            phase.retry_to_phase, used + 1, phase.max_retries)
        try:
            return self._execute_phase(self._phases[target_idx], state, memory,
                                       objects, params)
        except utils.OptionExecutionFailure as e:
            # The rewound phase could not even start (e.g. the re-aimed
            # descend goal of a deliberately flush placement now models
            # in collision). A retry is opportunistic: degrade to the
            # unverified advance (release where the stroke ended, the
            # pre-verification behavior) instead of aborting the option.
            if phase.verify_failure_msg is not None:
                raise utils.OptionExecutionFailure(
                    f"[{self._name}/{phase.name}] "
                    f"{phase.verify_failure_msg} "
                    f"(retry rewind also failed: {e})") from e
            logging.debug(
                "[%s/%s] retry rewind failed (%s); advancing "
                "best-effort.", self._name, phase.name, e)
            memory["phase_idx"] = cur_idx
            return None

    def _clear_phase_memory(self, phase: Phase, memory: Dict) -> None:
        """Drop a phase's cached trajectory and progress counters so a rewound
        phase re-plans and re-tracks from scratch.

        Deliberately KEEPS the option's aim offset (_AIM_OFFSET_KEY,
        option-scoped): it is the learned plant drift, and re-aiming
        the whole approach by it is exactly what makes a retried place
        land on target.
        """
        pid = id(phase)
        for key_fmt in (_BIRRT_TRAJ_KEY, _BIRRT_STEP_KEY, _BIRRT_FINGER_KEY,
                        _BIRRT_DETOUR_KEY, _BIRRT_HOLD_KEY,
                        _BIRRT_LAST_CMD_KEY, _BIRRT_SETTLED_KEY,
                        _BIRRT_TAIL_REPLANS_KEY, _FINGER_TARGET_KEY,
                        _DWELL_COUNT_KEY, _STROKE_BEST_KEY, _STROKE_NOPROG_KEY,
                        _IK_STALL_BEST_KEY, _IK_STALL_COUNT_KEY):
            memory.pop(key_fmt.format(pid), None)

    # ------------------------------------------------------------------
    # Phase execution
    # ------------------------------------------------------------------

    def _execute_move(self, phase: Phase, state: State, memory: Dict,
                      objects: Sequence[Object], params: Array) -> Action:
        """Dispatch to BiRRT or incremental IK based on phase flag.

        For mobile-base robots, first drive the base to a pose that puts
        the reach target in comfortable arm range (the arm BiRRT/IK then
        plans from the repositioned base).
        """
        base_action = self._maybe_drive_base(phase, state, memory, objects,
                                             params)
        if base_action is not None:
            return base_action
        if phase.use_motion_planning:
            return self._execute_move_birrt(phase, state, memory, objects,
                                            params)
        if _stroke_step_norm(phase, params) is not None:
            return self._execute_gentle_stroke(phase, state, memory, objects,
                                               params)
        # A plain incremental-IK phase has the same escape as the BiRRT
        # fallback: without it a blocked (or guard-pinned) stroke loops
        # until the option's step cap.
        self._check_ik_stall(phase, state, memory, objects, params)
        return self._execute_move_ik(phase, state, memory, objects, params)

    def _execute_gentle_stroke(self, phase: Phase, state: State, memory: Dict,
                               objects: Sequence[Object],
                               params: Array) -> Action:
        """One step of a gentle stroke (Phase.max_step_norm) with its rails.

        The joint-jump guard (every incremental-IK step carries it, see
        ``_guard_joint_jump``) never executes an IK branch flip: the
        step is replaced by a hold, which counts as no progress here.

        Give-up advance: when the EE makes no progress toward the
        stroke target for ``_gentle_stroke_giveup_steps`` consecutive
        steps -- pinned by the guard, blocked by a contact on the ROBOT
        itself (which a held-assembly contact terminal cannot see; a
        settle once stalled 25 steps this way and aborted the option),
        or saturated at a joint limit -- the stroke gives up and
        ADVANCES to the next phase. Gentle strokes are best-effort
        contact seeks below an already-validated pose, so continuing
        (e.g. releasing) from wherever the stroke reached is strictly
        better than aborting the option. A final-phase stroke has no
        next phase to advance to, so it keeps the incremental-IK stall
        abort as its escape instead.
        """
        phase_idx = memory["phase_idx"]
        if phase_idx >= len(self._phases) - 1:
            self._check_ik_stall(phase, state, memory, objects, params)
        else:
            current_pose, target_pose, _ = self._phase_targets(
                phase, state, memory, objects, params)
            dist = float(
                np.linalg.norm(
                    np.subtract(current_pose.position, target_pose.position)))
            best_key = _STROKE_BEST_KEY.format(id(phase))
            count_key = _STROKE_NOPROG_KEY.format(id(phase))
            best = memory.get(best_key)
            if best is None or dist < best - self._ik_stall_min_progress:
                memory[best_key] = dist
                memory[count_key] = 0
            else:
                memory[count_key] = memory.get(count_key, 0) + 1
                if memory[count_key] >= self._gentle_stroke_giveup_steps:
                    # A blocked stroke is exactly what verified
                    # advancement exists for: prefer a rewind (lift and
                    # re-approach) over advancing from wherever it got
                    # stuck, while retry budget remains. No aim
                    # learning here: a blocked stroke's error measures
                    # the obstruction, not the plant's sag.
                    retry_action = self._maybe_retry_phase(phase,
                                                           state,
                                                           memory,
                                                           objects,
                                                           params,
                                                           learn_aim=False)
                    if retry_action is not None:
                        return retry_action
                    memory["phase_idx"] = phase_idx + 1
                    nxt = self._phases[phase_idx + 1]
                    logging.debug(
                        "[%s/%s] stroke made no progress for %d steps "
                        "(%.3f m short of the target); advancing to "
                        "phase %d: %s", self._name, phase.name,
                        self._gentle_stroke_giveup_steps, dist, phase_idx + 1,
                        nxt.name)
                    return self._execute_phase(nxt, state, memory, objects,
                                               params)
        return self._execute_move_ik(phase, state, memory, objects, params)

    # Mobile-base positioning. Before the first reach of an option, drive the
    # (kinematic) base to park `base_standoff` in front of the reach target with
    # its x aligned to the target x (base y clamped to base_y_max to stay clear
    # of the table), so the arm reaches *straight forward at a comfortable
    # distance* rather than sideways/over the burner or fully extended. The base
    # pose is a deterministic function of the option params, so it is
    # reproducible across refinement samples (unlike a per-sample search) and
    # adds just one base-drive step per option. Enabled per-env by setting
    # base_standoff; only active for mobile robots (e.g. mobile_fetch), a no-op
    # for fixed bases.
    _base_pos_tol: ClassVar[float] = 0.02  # xy tol to call the base positioned
    _base_step: ClassVar[float] = 0.08  # max base xy move per step (smooth)

    # Incremental-IK stall abort: when a phase is running on incremental IK
    # (BiRRT-failed fallback, or converging after a consumed trajectory) and
    # the end effector gets no closer to the phase target than its best
    # distance so far (by at least ``_ik_stall_min_progress``) for
    # ``_ik_stall_window`` consecutive steps, the option aborts with an
    # ``OptionExecutionFailure`` instead of flailing until the episode
    # horizon (where the thrashing arm bulldozes the scene).
    _ik_stall_window: ClassVar[int] = 25
    # BiRRT replay: a waypoint closer than this (radians, any arm joint)
    # to the current joints is skipped in favour of the next one that
    # asks for a real move (see the thinning in _execute_move_birrt).
    _birrt_min_command_step: ClassVar[float] = 0.01
    # ... and the last waypoint (the validated goal configuration) is
    # re-commanded until every arm joint is within this (radians) of it,
    # a tighter settle than the mid-path tracking gate.
    _birrt_final_track_tol: ClassVar[float] = 0.005
    # How close (radians) every arm joint has to be at the end of a phase
    # with ``goal_joints_fn``.
    _goal_joints_tol: ClassVar[float] = 0.02
    # A glide to such joints (see _glide_to_joints): the most an arm joint
    # turns in a step (radians, the speed of a replayed path) and in all.
    # Joints further apart than that are of another arm branch.
    _glide_joint_step: ClassVar[float] = 0.2
    _glide_max_turn: ClassVar[float] = 4.0
    # Fresh plans a phase may make, per entry, when its target moved
    # after its path was planned (see _converge_or_replan).
    _tail_replan_budget: ClassVar[int] = 1
    # Random in-limit IK restarts for the BiRRT goal solve, tried after
    # the current-joints and home seeds (see _solve_goal_ik_candidates).
    _goal_ik_num_restarts: ClassVar[int] = 8
    # Escalated restart count for the goal solve, used when the normal
    # solve found no branch, or only branches that put the goal
    # configuration in collision (see _plan_with_simulator). PyBullet's IK
    # ignores the joint limits: at a pose close to the robot three starts
    # in four end past the elbow's limit, so eight restarts can all miss.
    # A grasp pose in clutter can need an arm branch that eight restarts
    # never sample.
    _goal_ik_escalated_num_restarts: ClassVar[int] = 32
    _ik_stall_min_progress: ClassVar[float] = 2e-3  # meters

    def _maybe_drive_base(self, phase: Phase, state: State, memory: Dict,
                          objects: Sequence[Object],
                          params: Array) -> Optional[Action]:
        """Return a one-step base-drive Action that stands the base in front of
        this option's reach target; None once positioned (or for fixed-base
        robots / when base positioning is disabled)."""
        robot = self._config.robot
        if self._config.base_standoff is None \
                or self._base_mode is None \
                or not _robot_supports_base_action(robot):
            return None
        pb_state = cast(utils.PyBulletState, state)
        sim_state = pb_state.simulator_state
        if not isinstance(sim_state, dict) or "base_pose" not in sim_state:
            return None
        if memory.get("_base_pos_done", False):
            return None
        (cur_x, cur_y, _), _ = sim_state["base_pose"]
        home_xy = self._config.base_home_xy
        if self._base_mode == "home" and home_xy is not None:
            # Push: park at the robot's home base, which sits diagonally off the
            # switch (offset opposite the push direction and in front) so the
            # arm presses it naturally. Head-on (x-aligned) pins the arm near a
            # singularity and makes the push wander off target.
            target_bx, target_by = home_xy
        else:
            _, target_pose, _ = self._phase_targets(phase, state, memory,
                                                    objects, params)
            home_x = home_xy[0] if home_xy is not None else (
                self._config.robot_home_pos[0]
                if self._config.robot_home_pos is not None else float(cur_x))
            stay_home = False
            if self._base_mode == "align_left":
                # Pick: slide x toward the target but never to the right of
                # home. The over-the-burner reach only happens for targets left
                # of home; right targets (front jug, jug under the faucet) keep
                # home's diagonal approach, which clears the faucet body.
                target_bx = min(float(target_pose.position[0]), home_x)
            elif self._base_mode == "approach":
                # Pick a jug that may sit beside another jug (the 2-jug boil
                # tasks). Reposition only when a second jug actually blocks the
                # reach -- one sitting close to the target in both x and y, so
                # reaching it from home would sweep the arm across it (the jug0-
                # vs-jug1 grasp/lift collision a fixed base cannot avoid). Then
                # stand to the target's far side from that jug, offset laterally
                # (NOT x-aligned, which pins this arm at a singularity -- see
                # the "home" push note). With no blocker, keep home's diagonal
                # approach: moving the base in would only risk that singularity
                # (e.g. re-picking a jug under the faucet, with no neighbor).
                tx = float(target_pose.position[0])
                ty = float(target_pose.position[1])
                blocker_x: Optional[float] = None
                for other in state:
                    if other.type.name != "jug" or other in objects:
                        continue
                    ox = float(state.get(other, "x"))
                    oy = float(state.get(other, "y"))
                    if abs(ox - tx) < 0.4 and abs(oy - ty) < 0.4:
                        blocker_x = ox
                        break
                if blocker_x is None:
                    target_bx = home_x
                    stay_home = True
                else:
                    side = 1.0 if tx >= blocker_x else -1.0
                    target_bx = tx + side * 0.15
            else:
                # Place ("diag"): keep base x at home and only move forward in
                # y, so the carry stays diagonal (clearing an adjacent jug or
                # the faucet body) yet close enough for a comfortable reach.
                target_bx = home_x
            if stay_home:
                # No reposition needed: return to (or stay at) the home base so
                # the reach keeps home's well-conditioned diagonal geometry.
                target_by = home_xy[1] if home_xy is not None else float(cur_y)
            else:
                target_by = min(
                    float(target_pose.position[1]) -
                    self._config.base_standoff, self._config.base_y_max)
        dx, dy = target_bx - cur_x, target_by - cur_y
        dist = float(np.hypot(dx, dy))
        if dist < self._base_pos_tol:
            memory["_base_pos_done"] = True
            return None
        # Move the base toward the target in small increments rather than one
        # teleport, so a held jug follows the grasp constraint smoothly instead
        # of being yanked across the jump (which destabilizes the carry).
        if dist > self._base_step:
            dx *= self._base_step / dist
            dy *= self._base_step / dist
        base_delta = np.array([dx, dy, 0.0], dtype=np.float32)
        return _build_action_from_joints(robot, pb_state.joint_positions,
                                         base_delta)

    def _execute_move_birrt(self, phase: Phase, state: State, memory: Dict,
                            objects: Sequence[Object],
                            params: Array) -> Action:
        """Execute a MOVE_TO_POSE phase using BiRRT with lazy plan caching.

        On the first call for this phase:
          1. Compute the target joint positions via IK.
          2. Run BiRRT from the current joint positions to the target.
          3. Cache the resulting trajectory (or None on failure).
          4. Cache the finger_status for nudging during trajectory replay.

        On subsequent calls, pop the next waypoint from the cached trajectory
        and return the corresponding joint-position action, applying a small
        finger nudge matching the phase's finger_status (same as incremental
        IK) to prevent drift and allow finger transitions during movement.
        Once the trajectory is consumed, settle on its last waypoint, then
        converge to the target by incremental IK; a convergence step that
        would jump plans afresh instead (see ``_converge_or_replan``).

        Falls back to incremental IK if BiRRT planning fails.
        """
        pid = id(phase)
        traj_key = _BIRRT_TRAJ_KEY.format(pid)
        step_key = _BIRRT_STEP_KEY.format(pid)
        finger_key = _BIRRT_FINGER_KEY.format(pid)

        pb_state = cast(utils.PyBulletState, state)
        robot = self._config.robot

        if traj_key not in memory:
            # --- First call: plan the trajectory. ---
            _, target_pose, finger_status = self._phase_targets(
                phase, state, memory, objects, params)
            memory[finger_key] = finger_status

            self._last_plan_diagnostics = []
            self._last_plan_used_detour = False
            traj: Optional[Sequence[JointPositions]]
            if phase.glide and phase.goal_joints_fn is not None:
                traj = self._glide_to_joints(
                    pb_state, phase.goal_joints_fn(self._config))
            elif self._config.simulator is not None:
                traj = self._plan_with_simulator(pb_state, target_pose,
                                                 phase.name,
                                                 phase.expect_contact, objects,
                                                 phase)
            else:
                traj = self._plan_without_simulator(pb_state, target_pose,
                                                    phase.name, phase)
            memory[_BIRRT_DETOUR_KEY.format(pid)] = self._last_plan_used_detour

            if traj is None:
                if phase.expect_contact:
                    logging.debug(
                        "[%s/%s] BiRRT failed; falling back to "
                        "incremental IK.", self._name, phase.name)
                    memory[traj_key] = None
                elif self._held_contact_liftoff_applies(
                        phase, state, memory, objects, params):
                    # A retreat/lift (tolerates shallow held-object
                    # contact, target above the end effector) whose ONLY
                    # blocker is the held object pressed into a bystander
                    # at the start: the phase's motion leaves that
                    # contact, so refusing to plan from it aborts the
                    # safest move available.
                    # Incremental IK lifts straight off toward the
                    # phase target under the stall guard. Measured on the
                    # 2026-09-02 bridge seed3 rerun: a glue dab's bottle
                    # tip settled 6.5 mm into a block (past the 5 mm
                    # shallow allowance) and the retreat's refusal ended
                    # a belief-certified episode with the dab already
                    # delivered.
                    logging.warning(
                        "[%s/%s] BiRRT refused a start in held-object "
                        "contact (%s); lifting off with incremental IK "
                        "instead of aborting.", self._name, phase.name,
                        "; ".join(self._last_plan_diagnostics))
                    memory[traj_key] = None
                else:
                    detail = ""
                    no_ik = any(
                        d.startswith("IK")
                        for d in self._last_plan_diagnostics)
                    if self._last_plan_diagnostics and not no_ik:
                        clearance = max(CFG.pybullet_birrt_contact_margin,
                                        CFG.pybullet_birrt_bystander_clearance)
                        detail = (
                            " Blocking contacts: " +
                            "; ".join(self._last_plan_diagnostics) +
                            ". Each distance is the gap to the named body, "
                            "negative when the pose is inside it; the "
                            f"planner asks for {clearance:.4f} m, so the "
                            "pose must move away from each named body by "
                            "that much less its distance.")
                    if no_ik:
                        raise utils.OptionExecutionFailure(
                            f"[{self._name}/{phase.name}] IK failed: the arm "
                            "cannot reach the pose commanded by this option's "
                            f"parameters {_fmt_option_params(params)} "
                            f"({'; '.join(self._last_plan_diagnostics)}). "
                            "Nothing blocks the way - adjust the parameters.")
                    # A GOAL-config contact means the pose commanded by the
                    # option's parameters is itself infeasible - no path
                    # could ever reach it, so say that instead of blaming
                    # path planning.
                    info = None
                    if any(
                            d.startswith("GOAL")
                            for d in self._last_plan_diagnostics):
                        headline = (
                            "target configuration in collision: the pose "
                            "commanded by this option's parameters "
                            f"{_fmt_option_params(params)} is itself in "
                            "contact - adjust the parameters, not the path")
                    elif any(
                            d.startswith("DIRECT")
                            for d in self._last_plan_diagnostics):
                        headline = (
                            "the straight path down to the pose commanded "
                            "by this option's parameters "
                            f"{_fmt_option_params(params)} cannot be taken "
                            "(this phase never plans a detour) - adjust the "
                            "parameters")
                    elif any(
                            d.startswith("START")
                            for d in self._last_plan_diagnostics):
                        headline = (
                            "start configuration in collision: the robot "
                            "begins this phase already in contact")
                        info = {
                            utils.PUBLIC_REASON:
                            "The move could not start: the hand, or what it "
                            "holds, is pressed against something."
                        }
                    else:
                        headline = ("motion planning failed (no "
                                    "collision-free path)")
                    raise utils.OptionExecutionFailure(
                        f"[{self._name}/{phase.name}] BiRRT collision: "
                        f"{headline}.{detail}",
                        info=info)
            else:
                # Skip the first waypoint — BiRRT includes the start
                # position (current joints) as traj[0].  Commanding the
                # robot to stay at its current position is a no-op that
                # triggers the option-model "option got stuck" check
                # (option_model_terminate_on_repeat), aborting the option
                # after a single step.
                traj_list = list(traj)
                memory[traj_key] = traj_list[1:] if len(traj_list) > 1 \
                    else traj_list
            memory[step_key] = 0

            # Restore robot joints — run_motion_planning leaves them at an
            # arbitrary configuration used during collision checking.
            robot.set_joints(pb_state.joint_positions)

        traj = memory[traj_key]
        direct_path = phase.direct_descend and not memory.get(
            _BIRRT_DETOUR_KEY.format(pid), False)
        if phase.disturbance_abort_tol is not None:
            self._check_target_disturbance(phase, state, memory, objects,
                                           params)
        if traj is None:
            # BiRRT failed — fall back to incremental IK.
            self._check_ik_stall(phase, state, memory, objects, params)
            return self._execute_move_ik(phase, state, memory, objects, params)

        # --- Pop next waypoint from cached trajectory. ---
        step = memory[step_key]

        finger_idx_l = robot.left_finger_joint_idx
        finger_idx_r = robot.right_finger_joint_idx
        hold_key = _BIRRT_HOLD_KEY.format(pid)
        last_cmd_key = _BIRRT_LAST_CMD_KEY.format(pid)

        if step >= len(traj):
            # Trajectory fully consumed. Settle on the last waypoint
            # first: it is the validated goal configuration, and the
            # mid-path tracking tolerance leaves the arm up to a
            # centimetre short of it at the edge of reach, where the
            # IK convergence below can refuse the last step (boil jug
            # pick, 2026-09-08). Then converge by incremental IK to the
            # exact target pose (the goal solve may be slightly off it).
            # The settle happens once, before the first convergence
            # step. Every convergence step moves the arm off the last
            # waypoint, so settling again pulled it straight back, and
            # the two took turns for as long as the hold budget lasted:
            # a glue dab's dwell rocked 0.06 rad out and back every
            # third step (bridge r14 seed 0, 2026-10-19).
            settled_key = _BIRRT_SETTLED_KEY.format(pid)
            if not memory.get(settled_key, False):
                last = traj[-1]
                settle_err, _ = self._arm_joint_gap(last,
                                                    pb_state.joint_positions)
                holds = memory.get(hold_key, 0)
                if settle_err > self._birrt_final_track_tol and \
                        holds < CFG.pybullet_birrt_replay_max_hold_steps:
                    memory[hold_key] = holds + 1
                    return self._waypoint_action(pb_state, memory[finger_key],
                                                 last)
                memory[settled_key] = True
            if phase.allow_approach_detour and not phase.expect_contact:
                # Finishing a checked path is not permission to take an
                # unchecked IK correction through the scene. Replan once
                # from the measured arm pose, retaining the requested goal.
                # Keep this option-local budget across trajectory resets.
                replan_key = f"approach_replans_{pid}"
                if memory.get(replan_key, 0) >= 1:
                    raise utils.OptionExecutionFailure(
                        f"[{self._name}/{phase.name}] checked approach "
                        "did not converge after replanning; refusing "
                        "unchecked final motion")
                memory[replan_key] = memory.get(replan_key, 0) + 1
                self._clear_phase_memory(phase, memory)
                return self._execute_move_birrt(phase, state, memory, objects,
                                                params)
            try:
                self._check_ik_stall(phase, state, memory, objects, params)
            except utils.OptionExecutionFailure as e:
                blocked = self._direct_path_blocked(phase, state, memory,
                                                    objects, params,
                                                    f"converging: {e}")
                if blocked is not None:
                    return blocked
                raise
            action = self._execute_move_ik(phase, state, memory, objects,
                                           params)
            return self._converge_or_replan(phase, state, memory, objects,
                                            params, action)

        # Tracking gate: re-command the previous waypoint until the arm has
        # converged to it. Advancing one waypoint per control step regardless
        # of tracking error lets position control lag several waypoints
        # behind and cut corners off the collision-checked path — enough to
        # swing a held object centimetres past the planner's bystander
        # clearance. A hold cap keeps an unreachable waypoint from stalling
        # the phase forever; on a direct path an unreachable waypoint
        # means the arm is blocked, and the phase reacts to that
        # (Phase.on_blocked) instead of pressing on.
        # Thin the micro-waypoints: the planner samples every segment at
        # num_interp points however short it is (its collision checks
        # need that), so a 1 cm lift arrives as 10-20 waypoints a
        # fraction of a millimetre apart. Commanding each one costs an
        # env step for no motion, and the first one moves the arm by
        # less than the option model's repeat tolerance, which read a
        # healthy Pick as 'got stuck' (seed-dependent, 2026-09-07).
        # Skip ahead to the first waypoint that asks for a real move; the
        # skipped ones lie within that move on the checked segment.
        min_step = self._birrt_min_command_step
        while step < len(traj) - 1 and max(
                abs(float(cmd) - float(cur)) for idx,
            (cmd, cur) in enumerate(zip(traj[step], pb_state.joint_positions))
                if idx not in (finger_idx_l, finger_idx_r)) < min_step:
            step += 1
        target_joints = traj[step]
        track_tol = CFG.pybullet_birrt_replay_track_tol
        last_cmd = memory.get(last_cmd_key)
        if track_tol > 0 and last_cmd is not None:
            # Against the waypoint last COMMANDED (thinning may have
            # skipped the ones in between).
            prev_cmd = traj[last_cmd]
            arm_err = max(
                abs(cur - cmd) for idx, (
                    cur,
                    cmd) in enumerate(zip(pb_state.joint_positions, prev_cmd))
                if idx not in (finger_idx_l, finger_idx_r))
            max_hold = (CFG.pybullet_direct_path_max_hold_steps if direct_path
                        else CFG.pybullet_birrt_replay_max_hold_steps)
            if arm_err > track_tol and memory.get(hold_key, 0) < max_hold:
                memory[hold_key] = memory.get(hold_key, 0) + 1
                target_joints = prev_cmd
            elif arm_err > track_tol and direct_path and \
                    self._ee_short_of(pb_state, prev_cmd) > \
                    CFG.pybullet_direct_path_step:
                # Blocked, not sagging: an arm that has settled within a
                # path step of the waypoint (position control droops a
                # centimetre at the edge of reach) carries on; one still
                # a full step or more short after the holds is stopped
                # by something.
                blocked = self._direct_path_blocked(
                    phase, state, memory, objects, params,
                    f"waypoint {step}/{len(traj)} stayed {arm_err:.2f} rad "
                    f"out of reach for {max_hold} steps")
                assert blocked is not None
                return blocked
            else:
                memory[hold_key] = 0
                memory[step_key] = step + 1
                memory[last_cmd_key] = step
        else:
            memory[step_key] = step + 1
            memory[last_cmd_key] = step
        return self._waypoint_action(pb_state, memory[finger_key],
                                     target_joints)

    def _converge_or_replan(self, phase: Phase, state: State, memory: Dict,
                            objects: Sequence[Object], params: Array,
                            action: Action) -> Action:
        """The tail's convergence step ``action``, or a replan if it jumps.

        ``action`` is meant to correct the small residual the goal solve
        left. One that moves an arm joint further than
        ``_ik_joint_jump_max`` does something else: the phase target
        moved after the path was planned, and incremental IK takes the
        whole difference in one step, since it applies the full target
        orientation at once. The joint-jump guard lets such a step
        through when the orientation change accounts for it, which is
        right for an incremental-IK phase but not after a checked path.
        A pick planned its approach toward a standing leg read while it
        was still falling, whose yaw feature then swung 2.1 rad as the
        leg came upright; the step swung the wrist 1.84 rad and the
        settle pulled it straight back (bridge r15 seed 1, 2026-10-19).
        So plan a checked path from where the arm is to the live target,
        once per entry into the phase, and fail if the target is still
        out of one step's reach at the end of that path.
        """
        pb_state = cast(utils.PyBulletState, state)
        move, joint_idx = self._arm_joint_move(pb_state, action)
        if move <= self._ik_joint_jump_max:
            return action
        replan_key = _BIRRT_TAIL_REPLANS_KEY.format(id(phase))
        replans = memory.get(replan_key, 0)
        if replans >= self._tail_replan_budget:
            raise utils.OptionExecutionFailure(
                f"[{self._name}/{phase.name}] the target moved after the "
                f"path to it was planned: reaching it from the end of the "
                f"path needs {move:.2f} rad on joint {joint_idx} in one "
                f"step, even after {replans} replan(s) (params "
                f"{_fmt_option_params(params)}); refusing the jump.")
        logging.debug(
            "[%s/%s] converging needs %.2f rad on joint %d in one step: "
            "the target moved after the path was planned; replanning.",
            self._name, phase.name, move, joint_idx)
        self._clear_phase_memory(phase, memory)
        memory[replan_key] = replans + 1
        return self._execute_move_birrt(phase, state, memory, objects, params)

    def _waypoint_action(self, pb_state: utils.PyBulletState,
                         finger_status: str,
                         target_joints: JointPositions) -> Action:
        """The action commanding a replayed waypoint.

        Applies the finger nudge matching the phase's finger_status,
        identical to what incremental IK does in controllers.py: it
        prevents finger drift and lets finger transitions (open to
        closed) happen gradually during the replay.
        """
        robot = self._config.robot
        finger_idx_l = robot.left_finger_joint_idx
        finger_idx_r = robot.right_finger_joint_idx
        joint_action = list(target_joints)
        current_fingers = pb_state.joint_positions[finger_idx_l]
        if finger_status == "open":
            finger_delta = self._config.finger_action_nudge_magnitude
        elif finger_status == "hold":
            finger_delta = 0.0
        else:
            finger_delta = -self._config.finger_action_nudge_magnitude
        f_action = current_fingers + finger_delta
        joint_action[finger_idx_l] = f_action
        joint_action[finger_idx_r] = f_action
        # _build_action_from_joints pads zero base deltas for mobile robots
        # (BiRRT replays a fixed-base arm trajectory) and is a no-op clip for
        # fixed-base robots, keeping the action shape matched to the robot's
        # action space.
        return _build_action_from_joints(robot, joint_action)

    def _ee_short_of(self, pb_state: utils.PyBulletState,
                     joints: JointPositions) -> float:
        """Metres between the arm's end effector and where ``joints`` would put
        it (forward kinematics on the config robot)."""
        robot = self._config.robot
        actual = np.array(
            robot.forward_kinematics(list(pb_state.joint_positions)).position)
        wanted = np.array(robot.forward_kinematics(list(joints)).position)
        return float(np.linalg.norm(actual - wanted))

    def _direct_path_blocked(self, phase: Phase, state: State, memory: Dict,
                             objects: Sequence[Object], params: Array,
                             why: str) -> Optional[Action]:
        """React to a direct path the arm cannot follow (Phase.on_blocked).

        ``"advance"`` (a non-final phase): move on to the next phase
        from wherever the path reached and return its first action.
        ``"fail"`` (or a final phase): raise OptionExecutionFailure with
        the contact report. Returns None for a phase that is not a
        direct path, so the caller keeps its own handling.
        """
        if not phase.direct_descend:
            return None
        phase_idx = memory["phase_idx"]
        pb_state = cast(utils.PyBulletState, state)
        if phase.on_blocked == "advance" and \
                phase_idx < len(self._phases) - 1:
            nxt = self._phases[phase_idx + 1]
            logging.debug(
                "[%s/%s] the straight path is blocked (%s); advancing to "
                "phase %d: %s from where it reached.", self._name, phase.name,
                why, phase_idx + 1, nxt.name)
            memory["phase_idx"] = phase_idx + 1
            return self._execute_phase(nxt, state, memory, objects, params)
        current_pose, target_pose, _ = self._phase_targets(
            phase, state, memory, objects, params)
        dist = float(
            np.linalg.norm(
                np.subtract(current_pose.position, target_pose.position)))
        raise utils.OptionExecutionFailure(
            f"[{self._name}/{phase.name}] the straight path is blocked "
            f"({why}; {dist:.3f} m short of the target commanded by params "
            f"{_fmt_option_params(params)}); aborting before the arm shoves "
            f"what is in its way.{self._stall_contact_report(pb_state)}")

    def _check_target_disturbance(self, phase: Phase, state: State,
                                  memory: Dict, objects: Sequence[Object],
                                  params: Array) -> None:
        """Abort a direct descend whose target has moved since it was planned
        (Phase.disturbance_abort_tol): the live target pose against the
        frozen one, ignoring the option's aim offset (applied to both)."""
        frozen = memory.get(_FROZEN_TARGET_KEY.format(id(phase)))
        if frozen is None:
            return
        _, live, _ = phase.target_fn(state, objects, params, self._config)
        moved = float(
            np.linalg.norm(np.subtract(live.position, frozen[0].position)))
        assert phase.disturbance_abort_tol is not None
        if moved <= phase.disturbance_abort_tol:
            return
        pb_state = cast(utils.PyBulletState, state)
        raise utils.OptionExecutionFailure(
            f"[{self._name}/{phase.name}] the descent disturbed its target: "
            f"it moved {moved * 1000:.1f} mm from the pose the path was "
            f"planned for (params {_fmt_option_params(params)}); aborting "
            "before it topples - approach it again from directly above, "
            "or at a different grasp height."
            f"{self._stall_contact_report(pb_state)}")

    # ------------------------------------------------------------------
    # BiRRT planning helpers
    # ------------------------------------------------------------------

    # Non-physical types that have no PyBullet body and should be skipped
    # when collecting collision bodies.
    _SKIP_TYPES = frozenset({
        "robot",
        "loc",
        "angle",
        "human",
        "side",
        "direction",
    })

    @staticmethod
    def _collect_sim_objects(sim: PyBulletEnv) -> Dict[str, Object]:
        """Collect all Objects with body IDs from a PyBulletEnv instance."""
        obj_map: Dict[str, Object] = {}
        # Scan instance attributes for Object instances with body IDs.
        for attr_val in sim.__dict__.values():
            if isinstance(attr_val, Object) and attr_val.id is not None:
                obj_map[attr_val.name] = attr_val
            elif isinstance(attr_val, (list, tuple)):
                for item in attr_val:
                    if isinstance(item, Object) and item.id is not None:
                        obj_map[item.name] = item
        # Composed envs: also enumerate component objects.
        for comp in getattr(sim, '_components', []):
            for obj in comp.get_objects():
                obj_map[obj.name] = obj
        # Always include the robot.
        obj_map[sim._robot.name] = sim._robot  # pylint: disable=protected-access
        return obj_map

    def _glide_to_joints(
            self, pb_state: utils.PyBulletState,
            goal: JointPositions) -> Optional[Sequence[JointPositions]]:
        """Joint positions, one per step, that bring the arm to ``goal`` while
        the hand moves straight to where ``goal`` puts it.

        The same hand pose can go with many arm postures. IK stepped
        from the current joints ends in one that depends on where the
        arm came from. Here each step's IK starts from a blend of the
        current joints and ``goal``, so the arm turns to the goal
        posture while the hand travels. It takes as many steps as the
        hand's travel or the largest joint move needs, whichever is
        more. None if the postures are too far apart, or no such path is
        smooth.
        """
        robot = self._config.robot
        fingers = (robot.left_finger_joint_idx, robot.right_finger_joint_idx)
        start = np.array(pb_state.joint_positions)
        end = np.array(goal)
        end[list(fingers)] = start[list(fingers)]
        start_pose = robot.forward_kinematics(start.tolist())
        end_pose = robot.forward_kinematics(end.tolist())
        turn, _ = self._arm_joint_gap(start, end)
        if turn > self._glide_max_turn:
            return None
        travel = np.linalg.norm(
            np.subtract(end_pose.position, start_pose.position))
        least = max(1, int(np.ceil(travel / self._config.max_vel_norm)),
                    int(np.ceil(turn / self._glide_joint_step)))
        # The hand's turn, about one axis. It has two ways round, and takes the
        # one that the joints take.
        _, back = p.invertTransform((0, 0, 0), start_pose.orientation)
        _, turned = p.multiplyTransforms((0, 0, 0), end_pose.orientation,
                                         (0, 0, 0), back)
        axis, angle = p.getAxisAngleFromQuaternion(turned)

        def _orientation(part: float, total: float) -> Any:
            return p.multiplyTransforms(
                (0, 0, 0), p.getQuaternionFromAxisAngle(axis, part * total),
                (0, 0, 0), start_pose.orientation)[1]

        halfway = robot.forward_kinematics(
            ((start + end) / 2).tolist()).orientation
        angle = max(
            (angle, angle - 2 * np.pi),
            key=lambda total: abs(np.dot(_orientation(0.5, total), halfway)))
        traj: List[JointPositions] = []
        for num_steps in range(least, 2 * least + 1):
            traj = [start.tolist()]
            for i in range(1, num_steps):
                part = i / num_steps
                position = (1 - part) * np.array(start_pose.position) + \
                    part * np.array(end_pose.position)
                robot.set_joints(((1 - part) * start + part * end).tolist())
                try:
                    joints = robot.inverse_kinematics(Pose(
                        tuple(position), _orientation(part, angle)),
                                                      validate=False,
                                                      set_joints=False)
                except InverseKinematicsError:
                    break
                traj.append(joints)
            else:
                traj.append(end.tolist())
                if max(
                        self._arm_joint_gap(a, b)[0] for a, b in zip(
                            traj, traj[1:])) <= 1.5 * self._glide_joint_step:
                    return traj
        logging.debug("[%s] no smooth way to the goal posture.", self._name)
        return None

    def _plan_without_simulator(
        self,
        pb_state: utils.PyBulletState,
        target_pose: Pose,
        phase_name: str,
        phase: Optional[Phase] = None,
    ) -> Optional[Sequence[JointPositions]]:
        """Plan using the config robot's physics client (no collision
        bodies)."""
        robot = self._config.robot
        robot.set_joints(pb_state.joint_positions)
        try:
            if phase is not None and phase.goal_joints_fn is not None:
                target_joints: JointPositions = phase.goal_joints_fn(
                    self._config)
            else:
                target_joints = robot.inverse_kinematics(
                    target_pose,
                    validate=self._config.ik_validate,
                    set_joints=True)
        except InverseKinematicsError:
            pos = target_pose.position
            logging.warning(
                "[%s/%s] IK failed for BiRRT target "
                "(%.3f, %.3f, %.3f); falling back to incremental IK.",
                self._name, phase_name, pos[0], pos[1], pos[2])
            return None

        return run_motion_planning(
            robot=robot,
            initial_positions=pb_state.joint_positions,
            target_positions=target_joints,
            collision_bodies=self._config.collision_bodies,
            seed=CFG.seed,
            physics_client_id=robot.physics_client_id,
        )

    @staticmethod
    def _sim_table_ids(sim: Any) -> Set[int]:
        """The sim env's static support (table) body ids, if any."""
        if hasattr(sim, '_table_ids'):
            return set(sim._table_ids)  # pylint: disable=protected-access
        if hasattr(sim, '_table') and sim._table.id is not None:  # pylint: disable=protected-access
            return {sim._table.id}  # pylint: disable=protected-access
        return set()

    def _sim_collision_context(
        self, pb_state: utils.PyBulletState
    ) -> Tuple[utils.PyBulletState, set, Dict[int, str], Optional[int], Dict[
            int, Any]]:
        """Remap ``pb_state`` onto the planning simulator and collect its
        collision bodies.

        Resets the simulator to the remapped state as a side effect.
        Returns ``(remapped_state, collision_bodies, body_names,
        held_object, held_attachments)``, where ``held_attachments``
        maps each body weld-attached to the held object to its end-
        effector-relative transform (see ``run_motion_planning``).
        Requires ``self._config.simulator``.
        """
        sim = self._config.simulator
        assert sim is not None

        # 1. Build name -> simulator Object mapping
        sim_obj_map = self._collect_sim_objects(sim)

        # 2. Remap state: simulator Objects with original feature values
        new_state_data: Dict[Object, Any] = {}
        for orig_obj, features in pb_state.data.items():
            sim_obj = sim_obj_map.get(orig_obj.name)
            if sim_obj is not None:
                new_state_data[sim_obj] = features.copy()

        # Carry the privileged (hidden) channel into the planning state.
        # Under partial observability the attachment slots that encode
        # glue-bond welds live ONLY there (they are stripped from the
        # observable features), and the planning simulator's _set_state
        # rebuilds weld constraints from them; dropping the channel made
        # the planner blind to every bonded follower of the held object,
        # so a carried assembly's outer members swept unchecked through
        # standing bystanders (bridge_v2 007/traj5: the welded row raked
        # leg0 during a "collision-free" transit). Ground-truth skills
        # are env-side machinery and may read privileged state; the
        # channel is keyed by object NAME, which the sim remap preserves.
        remapped_state = utils.PyBulletState(
            new_state_data,
            simulator_state=pb_state.simulator_state,
            privileged=pb_state.privileged)

        # 3. Reset simulator to current state
        sim._set_state(remapped_state)  # pylint: disable=protected-access

        # 4. Collect collision body IDs (exclude held objects and
        #    non-physical types) and find the held object.
        collision_bodies: set = set()
        body_names: Dict[int, str] = {}
        held_object: Optional[int] = None
        for orig_obj in pb_state:
            if orig_obj.type.name in self._SKIP_TYPES or \
                    orig_obj.type.name in self._config.collision_skip_types:
                continue
            sim_obj = sim_obj_map.get(orig_obj.name)
            if sim_obj is None or sim_obj.id is None:
                continue
            body_names[sim_obj.id] = orig_obj.name
            if "is_held" in orig_obj.type.feature_names and \
                    pb_state.get(orig_obj, "is_held") > 0.5:
                held_object = sim_obj.id
                continue
            collision_bodies.add(sim_obj.id)

        # 4a. Bodies weld-attached to the held object (e.g. a glued assembly
        #     transported as a rigid unit, see pybullet_bridge) travel with
        #     the grasped body, so treating them as static obstacles would
        #     make every transport plan collide immediately. Remove them from
        #     the obstacle set and instead hand them to the motion planner as
        #     rigid attachments of the held object (posed with the arm and
        #     collision-checked like the held object itself). Their
        #     end-effector-relative transforms chain the held object's grasp
        #     transform with the welds' IDEAL relative frames -- live partner
        #     poses would snapshot whatever pendulum transient the carried
        #     assembly is mid-swing through (an outer span was captured
        #     19 mm low right after a lift, failing a descend goal the
        #     settled assembly clears).
        held_attachments: Dict[int, Any] = {}
        if held_object is not None:
            get_welded = getattr(sim, "get_welded_partner_ids", None)
            if get_welded is not None:
                welded_ids = set(get_welded(held_object))
                collision_bodies -= welded_ids
                if welded_ids:
                    client = sim._physics_client_id  # pylint: disable=protected-access
                    held_to_base_link = sim._held_obj_to_base_link  # pylint: disable=protected-access
                    get_transforms = getattr(sim,
                                             "get_welded_partner_transforms",
                                             None)
                    if get_transforms is not None and \
                            held_to_base_link is not None:
                        base_link_to_held = p.invertTransform(
                            held_to_base_link[0], held_to_base_link[1])
                        held_to_partners = get_transforms(held_object)
                        for welded_id, held_to_obj in held_to_partners.items():
                            held_attachments[welded_id] = p.multiplyTransforms(
                                base_link_to_held[0], base_link_to_held[1],
                                held_to_obj[0], held_to_obj[1])
                    else:
                        # Fallback for envs without ideal weld frames:
                        # live-pose capture relative to the end effector.
                        planning_robot = sim._pybullet_robot  # pylint: disable=protected-access
                        planning_robot.set_joints(pb_state.joint_positions)
                        world_to_base_link = get_link_state(
                            planning_robot.robot_id,
                            planning_robot.end_effector_id,
                            physics_client_id=client).com_pose
                        base_link_to_world = p.invertTransform(
                            world_to_base_link[0], world_to_base_link[1])
                        for welded_id in welded_ids:
                            world_to_obj = p.getBasePositionAndOrientation(
                                welded_id, physicsClientId=client)
                            held_attachments[welded_id] = \
                                p.multiplyTransforms(
                                    base_link_to_world[0],
                                    base_link_to_world[1], world_to_obj[0],
                                    world_to_obj[1])

        # 4b. Add tables if present.
        collision_bodies.update(self._sim_table_ids(sim))

        # 4c. Add extra sim collision bodies (e.g. virtual buffer zones).
        collision_bodies.update(self._config.sim_extra_collision_bodies)

        # 4d. Add environment-specific extra collision bodies (e.g. liquid
        #     blocks in Grow that aren't tracked as state Objects).
        collision_bodies.update(sim.get_extra_collision_ids())

        return remapped_state, collision_bodies, body_names, held_object, \
            held_attachments

    def _stall_contact_report(self, pb_state: utils.PyBulletState) -> str:
        """Name the bodies the robot is touching when incremental IK stalls.

        A stall usually means an obstacle sits between the end effector
        and the phase target, so the contacting bodies are the best
        available explanation. Runs on the planning simulator; returns
        ``""`` when no simulator is configured or nothing is in contact
        (or the report fails - this is a best-effort diagnostic on an
        error path).
        """
        if self._config.simulator is None:
            return ""
        try:
            sim = self._config.simulator
            _, collision_bodies, body_names, held_object, held_attachments = \
                self._sim_collision_context(pb_state)
            planning_robot = sim._pybullet_robot  # pylint: disable=protected-access
            planning_robot.set_joints(pb_state.joint_positions)
            client = sim._physics_client_id  # pylint: disable=protected-access
            p.performCollisionDetection(physicsClientId=client)
            # Report against the wider (positive) threshold, mirroring
            # _log_collision_diagnostics: pybullet_birrt_contact_margin is
            # the NEGATIVE penetration allowance (-1mm), and a stall
            # typically presses at ~0 separation - filtering by the
            # negative margin would report nothing exactly when the agent
            # needs the blocker named.
            margin = max(CFG.pybullet_birrt_contact_margin,
                         CFG.pybullet_birrt_bystander_clearance)
            probes = [(planning_robot.robot_id, "robot"),
                      (held_object, "held object")]
            probes.extend(
                (attached_id,
                 f"welded {body_names.get(attached_id, attached_id)}")
                for attached_id in held_attachments)
            touching = []
            for body in sorted(collision_bodies):
                label = body_names.get(body, f"body {body}")
                for probe, probe_label in probes:
                    if probe is None:
                        continue
                    contacts = p.getContactPoints(probe,
                                                  body,
                                                  physicsClientId=client)
                    if any(c[8] < margin for c in contacts):
                        min_dist = min(c[8] for c in contacts)
                        touching.append(f"{probe_label} within "
                                        f"{min_dist:.4f} m of {label}")
        except Exception:  # pylint: disable=broad-except
            return ""
        if not touching:
            return ""
        return " In contact: " + "; ".join(touching) + "."

    def _plan_with_simulator(
        self,
        pb_state: utils.PyBulletState,
        target_pose: Pose,
        phase_name: str,
        expect_contact: bool = False,
        objects: Sequence[Object] = (),
        phase: Optional[Phase] = None,
    ) -> Optional[Sequence[JointPositions]]:
        """Plan using the simulator env for collision-aware motion planning.

        Remaps the current state onto the simulator's objects, resets
        the simulator, collects collision body IDs, and runs IK + BiRRT
        on the simulator's physics client.
        """
        del objects  # Unused; kept for a uniform planner signature.
        sim = self._config.simulator
        assert sim is not None
        remapped_state, collision_bodies, body_names, held_object, \
            held_attachments = self._sim_collision_context(pb_state)

        # 5. IK + motion planning on simulator's robot
        planning_robot = sim._pybullet_robot  # pylint: disable=protected-access
        planning_robot.set_joints(pb_state.joint_positions)

        # Compute base_link_to_held_obj if an object is held (needed both for
        # motion planning and the collision-aware IK below).
        base_link_to_held_obj = None
        if held_object is not None and sim._held_obj_to_base_link is not None:  # pylint: disable=protected-access
            base_link_to_held_obj = p.invertTransform(
                *sim._held_obj_to_base_link)  # pylint: disable=protected-access

        # Validate the goal IK when globally enabled, or when this phase
        # requests it (e.g. a grasp approach, where an imprecise goal config
        # clips the target object and BiRRT then rejects a reachable grasp).
        validate_goal_ik = self._config.ik_validate or (phase is not None
                                                        and phase.validate_ik)
        goal_candidates: List[JointPositions] = []
        # Each solve of the goal: whether to validate, and the restarts.
        solves: List[Tuple[bool, Optional[int]]] = [
            (validate_goal_ik, None),
            (True, self._goal_ik_escalated_num_restarts),
        ]
        if phase is not None and phase.goal_joints_fn is not None:
            # The goal is an arm posture already, so nothing is solved.
            goal_candidates = [phase.goal_joints_fn(self._config)]
            solves = []
        # A contact phase has incremental IK to fall back on. Any other
        # phase fails without a goal, so it starts from more places first.
        for validate, num_restarts in solves:
            try:
                goal_candidates = self._solve_goal_ik_candidates(
                    planning_robot,
                    target_pose,
                    pb_state.joint_positions,
                    validate,
                    num_restarts=num_restarts)
            except InverseKinematicsError as e:
                pos = target_pose.position
                logging.warning(
                    "[%s/%s] IK failed for BiRRT target "
                    "(%.3f, %.3f, %.3f): %s", self._name, phase_name, pos[0],
                    pos[1], pos[2], e)
                if expect_contact:
                    return None
            else:
                break
        if not goal_candidates:
            self._last_plan_diagnostics = [
                "IK: no arm configuration within the joint limits was found "
                "at that pose, from "
                f"{_NUM_PRIORITY_GOAL_IK_SEEDS} set and "
                f"{self._goal_ik_escalated_num_restarts} random starts"
            ]
            return None
        target_joints: JointPositions = goal_candidates[0]
        goal_finger_joint = None
        if phase is not None and phase.check_release_clearance:
            # Check the width the fingers actually reach at the drop pose:
            # with a grasp-relative release, the measured grasp width plus
            # the worst-case release travel; else the legacy full open.
            if self._config.release_until_ungrasped:
                grasp_width = pb_state.joint_positions[
                    planning_robot.left_finger_joint_idx]
                goal_finger_joint = min(self._config.open_fingers_joint,
                                        grasp_width + _RELEASE_CHECK_BUFFER)
            else:
                goal_finger_joint = self._config.open_fingers_joint

        direct_diagnostics: List[str] = []

        def _plan(
            candidates: List[JointPositions],
            direct: Optional[bool] = None,
            seed_offset: int = 0,
        ) -> Optional[Sequence[JointPositions]]:
            direct_diagnostics.clear()
            if direct is None:
                direct = phase.direct_descend if phase is not None else False
            traj = run_motion_planning(
                robot=planning_robot,
                initial_positions=pb_state.joint_positions,
                target_positions=candidates[0],
                collision_bodies=collision_bodies,
                seed=CFG.seed + seed_offset,
                physics_client_id=sim._physics_client_id,  # pylint: disable=protected-access
                held_object=held_object,
                base_link_to_held_obj=base_link_to_held_obj,
                held_attachments=held_attachments,
                allow_shallow_held_object_contacts=(
                    phase.allow_shallow_held_object_contacts
                    if phase is not None else False),
                unbounded_shallow_bodies=self._sim_table_ids(sim),
                goal_finger_joint=goal_finger_joint,
                held_bystander_clearance=(
                    self._config.held_bystander_clearance),
                goal_candidates=candidates,
                relaxed_direct=direct,
                # The phases that may leave a resting contact are the
                # ones that travel (MoveAbove, Retreat); the approach
                # from above that follows them may seat a carried row.
                bound_new_attachment_contacts=(
                    phase.allow_shallow_held_object_contacts
                    if phase is not None else False),
                direct_diagnostics=direct_diagnostics,
                body_names=body_names,
            )
            if traj is None and direct and phase is not None and \
                    phase.allow_approach_detour and not expect_contact:
                # A preferred Cartesian approach may be kinematically
                # impossible from this arm branch. A checked free-space
                # route is legitimate before contact, but never substitute
                # an unchecked IK stroke for it.
                traj = _plan(candidates, direct=False, seed_offset=seed_offset)
                if traj is not None:
                    self._last_plan_used_detour = True
                    direct_diagnostics.clear()
            return traj

        def _resolve_goal_ik(
            num_restarts: Optional[int] = None
        ) -> Optional[List[JointPositions]]:
            """Re-solve the goal IK from a clean scene, or None if it fails."""
            sim._set_state(remapped_state)  # pylint: disable=protected-access
            planning_robot.set_joints(pb_state.joint_positions)
            try:
                return self._solve_goal_ik_candidates(
                    planning_robot,
                    target_pose,
                    pb_state.joint_positions,
                    validate=True,
                    num_restarts=num_restarts)
            except InverseKinematicsError:
                return None

        def _diagnose(goal_joints: JointPositions,
                      log_errors: bool) -> List[str]:
            return self._log_collision_diagnostics(
                planning_robot,
                sim._physics_client_id,  # pylint: disable=protected-access
                pb_state.joint_positions,
                goal_joints,
                collision_bodies,
                held_object,
                base_link_to_held_obj,
                phase_name,
                body_names=body_names,
                goal_finger_joint=goal_finger_joint,
                held_attachments=held_attachments,
                log_errors=log_errors)

        traj = _plan(goal_candidates)

        if traj is None and not validate_goal_ik and \
                (phase is None or phase.goal_joints_fn is None):
            # The unvalidated goal solve may have accepted a one-shot IK
            # branch whose carried object is in collision. Before declaring
            # the option infeasible, retry with the fully validated goal-IK
            # stack (same restart machinery), which can land a different
            # in-limit branch whose goal configuration is collision-free.
            validated_candidates = _resolve_goal_ik()
            if validated_candidates is not None and \
                    validated_candidates != goal_candidates:
                traj = _plan(validated_candidates)
                if traj is not None:
                    target_joints = validated_candidates[0]
                goal_candidates = validated_candidates

        diagnostics: List[str] = []
        if traj is None and not expect_contact:
            diagnostics = _diagnose(target_joints, log_errors=False)
            if any(d.startswith("GOAL") for d in diagnostics):
                # The goal CONFIGURATION, not the path, is what failed --
                # and unlike the start, the goal configuration is a
                # choice: the same end-effector pose is reachable by
                # several arm branches, which are pose-equivalent but not
                # collision-equivalent. When every branch the normal
                # solve sampled sits in clutter (a grasp goal 15 mm
                # inside a leg, with the target object parked beside it),
                # sample many more branches before calling the pose
                # infeasible.
                escalated = _resolve_goal_ik(
                    num_restarts=self._goal_ik_escalated_num_restarts)
                if escalated is not None and escalated != goal_candidates:
                    traj = _plan(escalated)
                    if traj is not None:
                        target_joints = escalated[0]
                    else:
                        diagnostics = _diagnose(escalated[0], log_errors=False)
                        diagnostics.append(
                            f"GOAL: none of the {len(escalated)} distinct "
                            "arm configurations that reach this pose is "
                            "collision-free, so the pose itself sits in "
                            "clutter (no path or arm branch can fix it)")

        if traj is None and not expect_contact and not diagnostics and \
                not direct_diagnostics:
            # Nothing blocks the start or the goal: the planner's random
            # samples ran out before they joined the two. Other samples can
            # still find a path. A model's rollout and the real skill both
            # plan here, so a rehearsal retries as the real run does.
            for attempt in range(1, CFG.skill_motion_plan_extra_seeds + 1):
                traj = _plan(goal_candidates,
                             seed_offset=attempt * _PLAN_SEED_STRIDE)
                if traj is not None:
                    logging.info(
                        "[%s/%s] motion planning found a path with extra "
                        "seed %d.", self._name, phase_name, attempt)
                    break

        if traj is None and not expect_contact:
            # A direct path's own refusal reason (where along the line,
            # and what it ran into) leads; the goal-config contacts
            # follow, since the pose itself may still be fine.
            diagnostics = list(direct_diagnostics) + diagnostics
            # Debug, not error: a refused pose is a normal search
            # outcome during sampling/refinement retries (hundreds per
            # run), and the diagnostics reach the agent-facing failure
            # reason via _last_plan_diagnostics either way.
            for diag in diagnostics:
                logging.debug("[%s/%s] %s", self._name, phase_name, diag)
            self._last_plan_diagnostics = diagnostics

        return traj

    def _solve_goal_ik_candidates(
            self,
            planning_robot: SingleArmPyBulletRobot,
            target_pose: Pose,
            current_joints: JointPositions,
            validate: bool,
            num_restarts: Optional[int] = None) -> List[JointPositions]:
        """All distinct pose-accurate goal configs, ordered by seed priority.

        PyBullet IK is a one-shot approximation with no accuracy
        guarantee (a far seed can miss by centimeters) and it ignores
        joint limits, following the branch of its seed configuration.
        Position control clamps to the limits at execution, so BiRRT
        would plan to a configuration whose executed end effector misses
        the target pose: the goal-config collision check then tests the
        wrong pose (a carried object can falsely "collide" with the
        table it was meant to hover over), and the distance-based phase
        terminal never fires. Every candidate is therefore accepted only
        when its limit-clamped version hits the pose within
        ``move_to_pose_tol`` under forward kinematics. When ``validate``
        is False, the cheap unvalidated one-shot is tried first and the
        SAME seed escalates to validated (iterated) IK if it misses.
        Seeds: the current joints, the home configuration, then
        deterministic random in-limit restarts.

        ALL accepted candidates are returned (deduplicated): which arm
        BRANCH a single solve lands on is seed-dependent, and branches
        are pose-equivalent but not collision-equivalent -- one grasp
        branch can sweep a link 6 cm through a neighboring block while
        another clears it. ``run_motion_planning`` picks the first
        collision-free candidate (see its ``goal_candidates``), turning
        that per-seed coin flip into a deterministic choice.

        Because that pick is first-past-the-post, ORDER is a safety
        property, not a formality. The two priority seeds (current
        joints, then home) lead, and the random restarts follow sorted
        by joint distance from the current configuration, so the chosen
        branch is the least contorted one that clears. A far branch
        reaches the same end-effector pose by swinging the whole arm
        through the scene: legal to within the contact margin, but it
        grazes what it passes and leaves the following phases starting
        from an awkward configuration. Unsorted, a wider restart pool
        makes that outcome MORE likely, exactly when the pool was
        widened because the scene is cluttered. Raise
        ``InverseKinematicsError`` when no seed produces an acceptable
        config. ``num_restarts`` overrides ``_goal_ik_num_restarts``
        (the caller escalates it when every branch found collides).
        """
        limits = list(
            zip(planning_robot.joint_lower_limits,
                planning_robot.joint_upper_limits))
        seeds: List[JointPositions] = [
            list(current_joints),
            list(planning_robot.initial_joint_positions),
        ]
        rng = np.random.default_rng(CFG.seed)
        if num_restarts is None:
            num_restarts = self._goal_ik_num_restarts
        for _ in range(num_restarts):
            seeds.append([
                float(rng.uniform(lo, hi))
                if np.isfinite(lo) and np.isfinite(hi) and lo <= hi else float(
                    rng.uniform(cur - np.pi, cur + np.pi))
                for (lo, hi), cur in zip(limits, current_joints)
            ])
        candidates: List[JointPositions] = []
        # Candidates from the two priority seeds keep the lead; the
        # restart-derived ones are ordered by proximity below.
        num_priority_candidates = 0
        best_err = float("inf")
        for seed_idx, seed in enumerate(seeds):
            for attempt_validate in ((True, ) if validate else (False, True)):
                planning_robot.set_joints(seed)
                try:
                    candidate = planning_robot.inverse_kinematics(
                        target_pose,
                        validate=attempt_validate,
                        set_joints=True)
                except InverseKinematicsError:
                    continue
                clamped = [
                    float(np.clip(v, lo, hi)) if lo <= hi else float(v)
                    for v, (lo, hi) in zip(candidate, limits)
                ]
                ee_position = planning_robot.forward_kinematics(
                    clamped).position
                err = float(
                    np.sum(
                        np.square(
                            np.subtract(ee_position, target_pose.position))))
                if err < self._config.move_to_pose_tol:
                    # IK leaves the finger joints wherever the seed put
                    # them (they do not move the EE pose, so the
                    # accuracy check above is indifferent), and the
                    # restart seeds randomize every joint - so restart-
                    # derived candidates would carry arbitrary finger
                    # values. The chosen candidate's goal is collision-
                    # checked (and the goal-side BiRRT tree grown) at
                    # those values while replay drives the fingers per
                    # finger_status, so pin them to the current finger
                    # positions; this also keeps the dedup below from
                    # treating arm-identical branches as distinct.
                    for f_idx in (planning_robot.left_finger_joint_idx,
                                  planning_robot.right_finger_joint_idx):
                        clamped[f_idx] = float(current_joints[f_idx])
                    if not any(
                            max(abs(a - b)
                                for a, b in zip(clamped, prior)) < 1e-3
                            for prior in candidates):
                        candidates.append(clamped)
                        if seed_idx < _NUM_PRIORITY_GOAL_IK_SEEDS:
                            num_priority_candidates += 1
                    break
                best_err = min(best_err, err)
        if not candidates:
            raise InverseKinematicsError(
                f"Goal IK missed the target pose from all {len(seeds)} seeds "
                f"(best squared FK error after limit clamping {best_err:.6f})."
            )
        return candidates[:num_priority_candidates] + sorted(
            candidates[num_priority_candidates:],
            key=lambda cand: max(
                abs(a - b) for a, b in zip(cand, current_joints)))

    def _log_collision_diagnostics(
        self,
        planning_robot: SingleArmPyBulletRobot,
        physics_client_id: int,
        start_joints: JointPositions,
        goal_joints: JointPositions,
        collision_bodies: set,
        held_object: Optional[int],
        base_link_to_held_obj: Optional[Any],
        phase_name: str,
        body_names: Optional[Dict[int, str]] = None,
        goal_finger_joint: Optional[float] = None,
        held_attachments: Optional[Dict[int, Any]] = None,
        log_errors: bool = True,
    ) -> List[str]:
        """Log which collision bodies cause start/goal collisions.

        Returns the diagnostic strings so callers can attach them to the
        ``OptionExecutionFailure`` - in the agent's sandbox that message
        is the only channel through which it learns WHICH object blocked
        the motion plan (and hence how to adjust its target pose).

        ``log_errors=False`` computes the same strings quietly, for
        callers that inspect them before deciding whether the failure is
        final (see the goal-branch escalation in _plan_with_simulator).
        """
        diagnostics: List[str] = []

        def _body_label(body: int) -> str:
            if body_names and body in body_names:
                return body_names[body]
            body_name = ""
            try:
                body_name = p.getBodyInfo(
                    body, physicsClientId=physics_client_id)[1].decode()
            except Exception:  # pylint: disable=broad-except
                pass
            return f"body {body} ({body_name})"

        held_assembly: List[Tuple[int, Any, str]] = []
        if held_object is not None and base_link_to_held_obj is not None:
            held_assembly.append(
                (held_object, base_link_to_held_obj, "held object"))
            held_assembly.extend(
                (attached_id, transform,
                 f"welded {(body_names or {}).get(attached_id, attached_id)}")
                for attached_id, transform in (held_attachments or {}).items())

        def _check(joints: JointPositions, label: str) -> None:
            planning_robot.set_joints(joints)
            if held_assembly:
                wt_bl = get_link_state(
                    planning_robot.robot_id,
                    planning_robot.end_effector_id,
                    physics_client_id=physics_client_id).com_pose
                for assembly_body, base_link_to_obj, _ in held_assembly:
                    wt_obj = p.multiplyTransforms(wt_bl[0], wt_bl[1],
                                                  base_link_to_obj[0],
                                                  base_link_to_obj[1])
                    p.resetBasePositionAndOrientation(
                        assembly_body,
                        wt_obj[0],
                        wt_obj[1],
                        physicsClientId=physics_client_id)
            p.performCollisionDetection(physicsClientId=physics_client_id)
            # Report against the wider of the two thresholds so that
            # bystander-clearance failures (positive separations) are
            # explained, not just hard penetrations.
            margin = max(CFG.pybullet_birrt_contact_margin,
                         CFG.pybullet_birrt_bystander_clearance)
            for body in collision_bodies:
                contacts = p.getContactPoints(
                    planning_robot.robot_id,
                    body,
                    physicsClientId=physics_client_id)
                if any(c[8] < margin for c in contacts):
                    min_dist = min(c[8] for c in contacts)
                    diagnostics.append(
                        f"{label}: robot within {min_dist:.4f} m of "
                        f"{_body_label(body)}")
                for assembly_body, _, assembly_label in held_assembly:
                    contacts = p.getContactPoints(
                        assembly_body, body, physicsClientId=physics_client_id)
                    if any(c[8] < margin for c in contacts):
                        min_dist = min(c[8] for c in contacts)
                        diagnostics.append(
                            f"{label}: {assembly_label} within "
                            f"{min_dist:.4f} m of {_body_label(body)}")

        _check(start_joints, "START")
        _check(goal_joints, "GOAL")
        if goal_finger_joint is not None:
            release_joints = list(goal_joints)
            release_joints[planning_robot.left_finger_joint_idx] = \
                goal_finger_joint
            release_joints[planning_robot.right_finger_joint_idx] = \
                goal_finger_joint
            _check(
                release_joints,
                "GOAL with fingers OPEN to release (the opening "
                "gripper needs side clearance at the drop pose)")
        if log_errors:
            # ERROR is correct HERE, unlike the demoted _plan failure
            # site: ``log_errors`` is this method's contract for
            # final-failure emission - every in-run caller goes through
            # ``_diagnose(..., log_errors=False)`` and stays quiet, so
            # the loud path never fires during sampling/refinement
            # retries and cannot spam a run's log.
            for diag in diagnostics:
                logging.error("[%s/%s] %s", self._name, phase_name, diag)
        return diagnostics

    # Joint-jump guard (every incremental-IK step, see _guard_joint_jump):
    # any single arm joint asked to move further than this in one step,
    # beyond the orientation change the step itself commands, is a
    # branch flip, not tracking.
    _ik_joint_jump_max: ClassVar[float] = 0.5  # radians
    # Consecutive no-progress steps before a non-final gentle stroke
    # gives up and advances to the next phase (see
    # _execute_gentle_stroke).
    _gentle_stroke_giveup_steps: ClassVar[int] = 8
    # Safety clamp on the learned aim offset (meters); see
    # _maybe_retry_phase's aim learning and _phase_targets.
    _stroke_aim_max: ClassVar[float] = 0.03

    def _execute_move_ik(self, phase: Phase, state: State, memory: Dict,
                         objects: Sequence[Object], params: Array) -> Action:
        """Execute a MOVE_TO_POSE phase using incremental IK delta-stepping."""
        pb_state = cast(utils.PyBulletState, state)
        robot = self._config.robot
        robot.set_joints(pb_state.joint_positions)
        current_pose, target_pose, finger_status = self._phase_targets(
            phase, state, memory, objects, params)
        try:
            action = self._move_ik_action(phase, params, pb_state,
                                          current_pose, target_pose,
                                          finger_status)
        except utils.OptionExecutionFailure as e:
            # The iterated solve refuses a step it cannot land within
            # tolerance - at the edge of reach the commanded orientation
            # is not exactly attainable, and a phase converging its last
            # centimetre there died of it (boil jug pick, 2026-09-08).
            # The one-shot solve always answers; the guard below vets
            # it, and the stall abort ends a step that makes no progress.
            if not self._config.ik_validate:
                cur = current_pose.position
                tgt = target_pose.position
                raise utils.OptionExecutionFailure(
                    f"[{self._name}/{phase.name}] IK failed. "
                    f"current=({cur[0]:.3f}, {cur[1]:.3f}, {cur[2]:.3f}), "
                    f"target=({tgt[0]:.3f}, {tgt[1]:.3f}, {tgt[2]:.3f}), "
                    f"params={params.tolist()}") from e
            try:
                action = self._move_ik_action(phase,
                                              params,
                                              pb_state,
                                              current_pose,
                                              target_pose,
                                              finger_status,
                                              validate=False)
            except utils.OptionExecutionFailure as e2:
                cur = current_pose.position
                tgt = target_pose.position
                raise utils.OptionExecutionFailure(
                    f"[{self._name}/{phase.name}] IK failed. "
                    f"current=({cur[0]:.3f}, {cur[1]:.3f}, {cur[2]:.3f}), "
                    f"target=({tgt[0]:.3f}, {tgt[1]:.3f}, {tgt[2]:.3f}), "
                    f"params={params.tolist()}") from e2
            logging.debug(
                "[%s/%s] iterated IK could not land the step; taking the "
                "one-shot solve.", self._name, phase.name)
            return self._guard_joint_jump(phase, pb_state, target_pose, action)
        if self._joint_jump(pb_state, target_pose, action) is None:
            return action
        # A flip from the one-shot solve: the iterated solve walks from
        # the current joints and stays on their branch far more often.
        if not self._config.ik_validate:
            try:
                retried: Optional[Action] = self._move_ik_action(phase,
                                                                 params,
                                                                 pb_state,
                                                                 current_pose,
                                                                 target_pose,
                                                                 finger_status,
                                                                 validate=True)
            except utils.OptionExecutionFailure:
                retried = None
            if retried is not None and self._joint_jump(
                    pb_state, target_pose, retried) is None:
                return retried
        return self._guard_joint_jump(phase, pb_state, target_pose, action)

    def _joint_jump(self, pb_state: utils.PyBulletState, target_pose: Pose,
                    action: Action) -> Optional[str]:
        """Describe ``action`` as an IK branch flip, or None when it is
        tracking.

        Any single arm joint asked to move further than
        ``_ik_joint_jump_max`` in one step is a flip - beyond the
        orientation change the step itself commands: incremental IK
        applies the full target orientation at once, so a legitimate
        wrist re-orientation is a large joint move that is not a flip.
        That change is measured from the arm's ACTUAL end-effector
        orientation (forward kinematics of the current joints), not the
        state's roll-free pose features, which would hide a wrist-roll
        correction and pin it.
        """
        robot = self._config.robot
        arm_delta, joint_idx = self._arm_joint_move(pb_state, action)
        if arm_delta <= self._ik_joint_jump_max:
            return None
        actual = robot.forward_kinematics(list(
            pb_state.joint_positions)).orientation
        dot = abs(float(np.dot(actual, target_pose.orientation)))
        orientation_delta = 2.0 * float(np.arccos(np.clip(dot, -1.0, 1.0)))
        if arm_delta <= self._ik_joint_jump_max + orientation_delta:
            return None
        return (f"{arm_delta:.2f} rad on joint {joint_idx} for a step whose "
                f"orientation change is {orientation_delta:.2f} rad")

    def _arm_joint_move(self, pb_state: utils.PyBulletState,
                        action: Action) -> Tuple[float, int]:
        """The largest move ``action`` asks of one arm joint (fingers aside)
        from the current joints, and that joint's index."""
        return self._arm_joint_gap(action.arr, pb_state.joint_positions)

    def _arm_joint_gap(self, joints: Iterable[float],
                       other: Iterable[float]) -> Tuple[float, int]:
        """The largest difference between two joint vectors on one arm joint
        (fingers aside), and that joint's index."""
        robot = self._config.robot
        finger_idxs = (robot.left_finger_joint_idx,
                       robot.right_finger_joint_idx)
        return max((abs(float(a) - float(b)), i)
                   for i, (a, b) in enumerate(zip(joints, other))
                   if i not in finger_idxs)

    def _guard_joint_jump(self, phase: Phase, pb_state: utils.PyBulletState,
                          target_pose: Pose, action: Action) -> Action:
        """Never execute an IK branch flip: hold instead.

        Single-shot IK follows the branch of its seed configuration but
        can land on another near contact or near the reach limit,
        answering a centimetre-scale end-effector step with a multi-
        radian joint move. Executing that action sweeps the arm through
        the scene (a wrist flip once batted a released block across the
        table; a 1.14 rad flip while a grasp descent chased a tipping
        block flung it off the table, 2026-09-07). The step is replaced
        by a hold-position action, which the stall abort counts as no
        progress, so a pinned phase ends honestly instead of flailing.
        """
        why = self._joint_jump(pb_state, target_pose, action)
        if why is None:
            return action
        robot = self._config.robot
        logging.debug("[%s/%s] IK joint jump suppressed (%s); holding.",
                      self._name, phase.name, why)
        fingers = pb_state.joint_positions[robot.left_finger_joint_idx]
        return get_change_fingers_action(robot, pb_state.joint_positions,
                                         fingers, fingers,
                                         self._config.max_vel_norm)

    def _move_ik_action(self,
                        phase: Phase,
                        params: Array,
                        pb_state: utils.PyBulletState,
                        current_pose: Pose,
                        target_pose: Pose,
                        finger_status: str,
                        validate: Optional[bool] = None) -> Action:
        """One incremental-IK step toward the phase target.

        ``validate`` overrides the config's IK validation for this one
        solve (the iterated solve, when the one-shot answer flipped the
        arm branch).
        """
        robot = self._config.robot
        step_norm = _stroke_step_norm(phase, params)
        if step_norm is None and phase.direct_descend:
            # Converging after a direct path (or its refusal) keeps the
            # path's own step: a full-size step here is the 44 mm snap
            # that launched a welded pair off the table.
            step_norm = min(self._config.max_vel_norm,
                            CFG.pybullet_direct_path_step)
        if validate is None:
            validate = self._config.ik_validate
        return get_move_end_effector_to_pose_action(
            robot=robot,
            current_joint_positions=pb_state.joint_positions,
            current_pose=current_pose,
            target_pose=target_pose,
            finger_status=finger_status,
            max_vel_norm=(step_norm if step_norm is not None else
                          self._config.max_vel_norm),
            finger_action_nudge_magnitude=(
                self._config.finger_action_nudge_magnitude),
            validate=validate,
            # Base positioning is handled once per option by
            # _maybe_drive_base; keep incremental IK arm-only so the base
            # doesn't drift during contact phases (e.g. a switch push).
            move_base=False,
            relax_orientation_at_joint_limits=(
                phase.relax_orientation_at_joint_limits),
        )

    def _execute_fingers(self, phase: Phase, state: State, memory: Dict,
                         objects: Sequence[Object], params: Array) -> Action:
        """Execute a CHANGE_FINGERS phase."""
        pb_state = cast(utils.PyBulletState, state)
        current_val, target_val = self._finger_target(phase, state, memory,
                                                      objects, params)
        return get_change_fingers_action(
            self._config.robot,
            pb_state.joint_positions,
            current_val,
            target_val,
            self._config.max_vel_norm,
        )
