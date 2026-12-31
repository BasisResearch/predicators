"""Tests for predicators/ground_truth_models/skill_factories/.

Covers: SkillConfig, Phase, PhaseSkill, create_wait_option,
        make_move_to_phase, create_move_to_skill,
        create_pick_skill, create_place_skill, create_push_skill.
"""
import logging
from dataclasses import replace

import numpy as np
import pybullet as p
import pytest
from gym.spaces import Box

from predicators import utils
from predicators.ground_truth_models.skill_factories import base as skill_base
from predicators.ground_truth_models.skill_factories.base import \
    _BIRRT_HOLD_KEY, _BIRRT_STEP_KEY, _BIRRT_TRAJ_KEY, Phase, PhaseAction, \
    PhaseSkill, SkillConfig, _fmt_option_params
from predicators.ground_truth_models.skill_factories.move_to import \
    _get_finger_status, create_move_to_skill, make_move_to_phase
from predicators.ground_truth_models.skill_factories.pick import \
    create_pick_skill
from predicators.ground_truth_models.skill_factories.place import \
    create_place_skill
from predicators.ground_truth_models.skill_factories.push import \
    create_push_skill, resolve_ee_yaw_offset
from predicators.ground_truth_models.skill_factories.wait import \
    create_wait_option
from predicators.pybullet_helpers.controllers import \
    get_move_end_effector_to_pose_action
from predicators.pybullet_helpers.geometry import Pose
from predicators.pybullet_helpers.inverse_kinematics import \
    InverseKinematicsError
from predicators.pybullet_helpers.objects import create_pybullet_block
from predicators.pybullet_helpers.robots import \
    create_single_arm_pybullet_robot
from predicators.settings import CFG
from predicators.structs import Action, GroundAtom, Object, \
    ParameterizedOption, Predicate, Type

# ---------------------------------------------------------------------------
# Type definitions reused across tests
# ---------------------------------------------------------------------------
_ROBOT_TYPE = Type("robot", ["x", "y", "z", "tilt", "wrist", "fingers"])
_OBJ_TYPE = Type("obj", ["x", "y", "z"])

# Finger state values matching PyBulletEnv class-var conventions for Fetch.
_OPEN_STATE = 0.04  # open_fingers feature value
_CLOSED_STATE = 0.01  # closed_fingers feature value

# EE pose used to home the Fetch robot.
_EE_HOME = (1.35, 0.75, 0.75)
_EE_HOME_ORN = None  # computed on first use


def _get_ee_home_pose() -> Pose:
    orn = p.getQuaternionFromEuler([0.0, np.pi / 2, -np.pi])
    return Pose(_EE_HOME, orn)


# ---------------------------------------------------------------------------
# Module-scoped fixture: create a Fetch robot exactly once for all tests.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _default_config():
    """Start every test from the default settings.

    Settings are global, so a test in another file can leave its own
    behind.
    """
    utils.reset_config({"seed": 123})


@pytest.fixture(scope="module", name="robot_scene")
def _setup_robot_scene():
    """Connect to PyBullet DIRECT, create a Fetch robot, yield both."""
    utils.reset_config({"seed": 123})
    physics_client_id = p.connect(p.DIRECT)
    robot = create_single_arm_pybullet_robot("fetch", physics_client_id,
                                             _get_ee_home_pose())
    yield physics_client_id, robot
    p.disconnect(physics_client_id)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fingers_state_to_joint(robot, finger_state: float) -> float:
    """Nearest open/closed joint value — mirrors
    PyBulletEnv._fingers_state_to_joint."""
    open_j = robot.open_fingers
    closed_j = robot.closed_fingers
    if abs(finger_state - open_j) <= abs(finger_state - closed_j):
        return open_j
    return closed_j


def _make_config(robot) -> SkillConfig:
    return SkillConfig(
        robot=robot,
        open_fingers_joint=robot.open_fingers,
        closed_fingers_joint=robot.closed_fingers,
        fingers_state_to_joint=_fingers_state_to_joint,
    )


def _make_robot_obj() -> Object:
    return Object("robot0", _ROBOT_TYPE)


def _make_obj() -> Object:
    return Object("obj0", _OBJ_TYPE)


def _phases_of(opt: ParameterizedOption):
    """The PhaseSkill phases behind a built option (its policy is the skill's
    bound method)."""
    return opt.policy.__self__._phases  # type: ignore[attr-defined]  # pylint: disable=protected-access


def _build_state(
    robot_obj: Object,
    robot,
    ee_x: float,
    ee_y: float,
    ee_z: float,
    finger_state: float = _OPEN_STATE,
    obj: Object = None,  # type: ignore[assignment]
    obj_xyz=(0.0, 0.0, 0.0),
) -> utils.PyBulletState:
    """Build a PyBulletState at the specified EE position.

    Uses the robot's initial joint positions as the simulator state.
    When the EE position equals the home position, the state is fully
    self-consistent (joint positions match the EE pose in state
    features).
    """
    tilt = np.pi / 2
    wrist = -np.pi
    data = {
        robot_obj:
        np.array([ee_x, ee_y, ee_z, tilt, wrist, finger_state],
                 dtype=np.float32)
    }
    if obj is not None:
        data[obj] = np.array(obj_xyz, dtype=np.float32)
    joint_positions = list(robot.initial_joint_positions)
    return utils.PyBulletState(data, simulator_state=joint_positions)


def _make_home_state(
    robot_obj: Object,
    robot,
    finger_state: float = _OPEN_STATE,
    obj: Object = None,  # type: ignore[assignment]
    obj_xyz=(0.0, 0.0, 0.0),
) -> utils.PyBulletState:
    """Build a fully self-consistent PyBulletState at the robot's home pose.

    Resets the robot to its cached initial joint positions and reads the
    actual EE state from PyBullet, so that joint_positions and EE
    features are always mutually consistent regardless of prior robot
    manipulation.
    """
    robot.set_joints(robot.initial_joint_positions)
    raw = robot.get_state()  # [rx, ry, rz, qx, qy, qz, qw, rf]
    rx, ry, rz, qx, qy, qz, qw, _ = raw
    tilt_val = p.getEulerFromQuaternion([qx, qy, qz, qw])[1]
    wrist_val = p.getEulerFromQuaternion([qx, qy, qz, qw])[2]
    data = {
        robot_obj:
        np.array([rx, ry, rz, tilt_val, wrist_val, finger_state],
                 dtype=np.float32)
    }
    if obj is not None:
        data[obj] = np.array(obj_xyz, dtype=np.float32)
    return utils.PyBulletState(data,
                               simulator_state=list(
                                   robot.initial_joint_positions))


def _state_at_joints(robot_obj: Object, robot, joints) -> utils.PyBulletState:
    """A self-consistent PyBulletState with the arm at ``joints``: the EE
    features are its forward kinematics."""
    robot.set_joints(list(joints))
    rx, ry, rz, qx, qy, qz, qw, _ = robot.get_state()
    _, tilt, wrist = p.getEulerFromQuaternion([qx, qy, qz, qw])
    data = {
        robot_obj:
        np.array([rx, ry, rz, tilt, wrist, _OPEN_STATE], dtype=np.float32)
    }
    return utils.PyBulletState(data, simulator_state=list(joints))


# ===========================================================================
# 1. SkillConfig
# ===========================================================================


class TestSkillConfig:
    """TestSkillConfig class."""

    def test_required_fields_stored(self, robot_scene):
        """Test required fields stored."""
        _, robot = robot_scene
        cfg = SkillConfig(
            robot=robot,
            open_fingers_joint=robot.open_fingers,
            closed_fingers_joint=robot.closed_fingers,
            fingers_state_to_joint=_fingers_state_to_joint,
        )
        assert cfg.robot is robot
        assert cfg.open_fingers_joint == robot.open_fingers
        assert cfg.closed_fingers_joint == robot.closed_fingers

    def test_default_tolerances(self, robot_scene):
        """Test default tolerances."""
        _, robot = robot_scene
        cfg = _make_config(robot)
        assert cfg.move_to_pose_tol == pytest.approx(1e-4)
        assert cfg.max_vel_norm == pytest.approx(0.05)
        assert cfg.grasp_tol == pytest.approx(5e-4)
        assert cfg.collision_bodies == ()
        assert cfg.ik_validate is True
        assert cfg.robot_init_tilt == pytest.approx(0.0)
        assert cfg.robot_init_wrist == pytest.approx(0.0)

    def test_extra_dict_stored(self, robot_scene):
        """Test extra dict stored."""
        _, robot = robot_scene
        cfg = SkillConfig(
            robot=robot,
            open_fingers_joint=robot.open_fingers,
            closed_fingers_joint=robot.closed_fingers,
            fingers_state_to_joint=_fingers_state_to_joint,
            extra={"my_key": 42},
        )
        assert cfg.extra["my_key"] == 42

    def test_custom_tolerances(self, robot_scene):
        """Test custom tolerances."""
        _, robot = robot_scene
        cfg = SkillConfig(
            robot=robot,
            open_fingers_joint=robot.open_fingers,
            closed_fingers_joint=robot.closed_fingers,
            fingers_state_to_joint=_fingers_state_to_joint,
            move_to_pose_tol=5e-5,
            max_vel_norm=0.02,
            grasp_tol=2e-3,
        )
        assert cfg.move_to_pose_tol == pytest.approx(5e-5)
        assert cfg.max_vel_norm == pytest.approx(0.02)
        assert cfg.grasp_tol == pytest.approx(2e-3)


# ===========================================================================
# 2. Phase dataclass
# ===========================================================================


class TestPhase:
    """TestPhase class."""

    def test_move_to_pose_phase(self):
        """Test move to pose phase."""
        # The motion-planning default is read from CFG, which an earlier
        # test may have left set.
        utils.reset_config({"seed": 123})

        def dummy_target(_state, _objects, _params, _cfg):
            return None, None, "open"

        phase = Phase(name="TestMove",
                      action_type=PhaseAction.MOVE_TO_POSE,
                      target_fn=dummy_target)
        assert phase.name == "TestMove"
        assert phase.action_type == PhaseAction.MOVE_TO_POSE
        assert phase.terminal_fn is None
        assert phase.use_motion_planning is False  # default from CFG
        assert not phase.allow_shallow_held_object_contacts

    def test_change_fingers_phase(self):
        """Test change fingers phase."""

        def dummy_target(_state, _objects, _params, _cfg):
            return 0.04, 0.01

        phase = Phase(name="Grasp",
                      action_type=PhaseAction.CHANGE_FINGERS,
                      target_fn=dummy_target)
        assert phase.action_type == PhaseAction.CHANGE_FINGERS

    def test_custom_terminal_fn_stored(self):
        """Test custom terminal fn stored."""

        def my_terminal(_state, _objects, _params, _cfg):
            return True

        phase = Phase(
            name="CustomPhase",
            action_type=PhaseAction.CHANGE_FINGERS,
            target_fn=lambda s, o, p_, c: (0.0, 0.0),
            terminal_fn=my_terminal,
        )
        assert phase.terminal_fn is my_terminal

    def test_no_motion_planning_flag(self):
        """Test no motion planning flag."""
        phase = Phase(
            name="IKMove",
            action_type=PhaseAction.MOVE_TO_POSE,
            target_fn=lambda s, o, p_, c: (None, None, "open"),
            use_motion_planning=False,
        )
        assert phase.use_motion_planning is False

    def test_move_to_phase_collision_metadata(self):
        """Test move-to phase stores collision metadata."""

        def dummy_pose(_state, _objects, _params, _cfg):
            return 0.0, 0.0, 0.0, 0.0

        phase = make_move_to_phase(
            "Move",
            dummy_pose,
            allow_shallow_held_object_contacts=True,
        )

        assert phase.allow_shallow_held_object_contacts


# ===========================================================================
# 3. PhaseSkill — structure and public-interface behaviour
# ===========================================================================


class TestPhaseSkill:
    """TestPhaseSkill class."""

    def _make_single_ik_skill(self, robot, target_pos):
        """One IK-mode MOVE_TO_POSE phase (no BiRRT, predictable terminal)."""
        config = _make_config(robot)
        robot_obj = _make_robot_obj()

        def target_fn(state, _objects, _params, cfg):
            x = state.get(robot_obj, "x")
            y = state.get(robot_obj, "y")
            z = state.get(robot_obj, "z")
            tilt = state.get(robot_obj, "tilt")
            wrist = state.get(robot_obj, "wrist")
            orn = p.getQuaternionFromEuler([0, tilt, wrist])
            current = Pose((x, y, z), orn)
            orn_tgt = p.getQuaternionFromEuler([0, cfg.robot_init_tilt, 0.0])
            target = Pose(target_pos, orn_tgt)
            return current, target, "open"

        phase = Phase(
            name="Move",
            action_type=PhaseAction.MOVE_TO_POSE,
            target_fn=target_fn,
            use_motion_planning=False,
        )
        skill = PhaseSkill("Test", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase])
        return skill, robot_obj, phase

    def _make_single_cf_skill(self, robot, current_val, target_val):
        """One CHANGE_FINGERS phase with fixed current/target."""
        config = _make_config(robot)

        def target_fn(_state, _objects, _params, _cfg):
            return current_val, target_val

        phase = Phase(
            name="CF",
            action_type=PhaseAction.CHANGE_FINGERS,
            target_fn=target_fn,
        )
        skill = PhaseSkill("TestCF", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase])
        return skill, phase

    def test_build_returns_parameterized_option(self, robot_scene):
        """Test build returns parameterized option."""
        _, robot = robot_scene
        skill, _robot_obj, _ = self._make_single_ik_skill(robot, _EE_HOME)
        opt = skill.build()
        assert isinstance(opt, ParameterizedOption)

    def test_build_name_and_types(self, robot_scene):
        """Test build name and types."""
        _, robot = robot_scene
        skill, _robot_obj, _ = self._make_single_ik_skill(robot, _EE_HOME)
        opt = skill.build()
        assert opt.name == "Test"
        assert opt.types == [_ROBOT_TYPE]

    def test_initiable_sets_phase_idx_zero(self, robot_scene):
        """Test initiable sets phase idx zero."""
        _, robot = robot_scene
        skill, _robot_obj, _ = self._make_single_ik_skill(robot, _EE_HOME)
        opt = skill.build()
        grounded = opt.ground([_make_robot_obj()], np.zeros(0))
        state = _build_state(_make_robot_obj(), robot, *_EE_HOME)
        assert grounded.initiable(state)
        assert grounded.memory["phase_idx"] == 0

    def test_initiable_starts_every_execution_clean(self, robot_scene):
        """Re-running a grounded option must not inherit the previous
        execution's memory (BiRRT waypoint cache, aim offset, retry and stall
        counters).

        The explorer's certified-plan replay re-executes the very
        objects the first episode ran; with stale memory the skills
        popped cached waypoints and exhausted retries, and 10 of 11
        replays of a plan that had just solved the task failed.
        """
        _, robot = robot_scene
        skill, _robot_obj, _ = self._make_single_ik_skill(robot, _EE_HOME)
        opt = skill.build()
        grounded = opt.ground([_make_robot_obj()], np.zeros(0))
        state = _build_state(_make_robot_obj(), robot, *_EE_HOME)
        assert grounded.initiable(state)
        grounded.memory["phase_idx"] = 3
        grounded.memory["aim_offset"] = (0.01, -0.02)
        grounded.memory["birrt_traj_123"] = [np.zeros(7)]
        grounded.memory["phase_retries_123"] = 2
        assert grounded.initiable(state)
        assert grounded.memory == {"phase_idx": 0}

    def test_change_fingers_terminal_when_at_target(self, robot_scene):
        """Test change fingers terminal when at target."""
        _, robot = robot_scene
        # current == target → (target-current)^2 = 0 < grasp_tol
        skill, _ = self._make_single_cf_skill(robot, 0.04, 0.04)
        opt = skill.build()
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        grounded.initiable(state)
        assert grounded.terminal(state)

    def test_change_fingers_not_terminal_when_far(self, robot_scene):
        """Test change fingers not terminal when far."""
        _, robot = robot_scene
        # current=0.04, target=0.00 → (0.00-0.04)^2 = 1.6e-3 > 1e-3
        skill, _ = self._make_single_cf_skill(robot, 0.04, 0.00)
        opt = skill.build()
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        grounded.initiable(state)
        assert not grounded.terminal(state)

    def test_ik_terminal_when_at_target(self, robot_scene):
        """Test ik terminal when at target."""
        _, robot = robot_scene
        # Target == current EE position → distance = 0 < tol
        skill, robot_obj, _ = self._make_single_ik_skill(robot, _EE_HOME)
        opt = skill.build()
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        grounded.initiable(state)
        assert grounded.terminal(state)

    def test_ik_not_terminal_when_far(self, robot_scene):
        """Test ik not terminal when far."""
        _, robot = robot_scene
        # Target is far from current EE (0.3m away in z)
        far_target = (_EE_HOME[0], _EE_HOME[1], _EE_HOME[2] - 0.3)
        skill, robot_obj, _ = self._make_single_ik_skill(robot, far_target)
        opt = skill.build()
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        grounded.initiable(state)
        assert not grounded.terminal(state)

    def test_multi_phase_terminal_only_on_last(self, robot_scene):
        """With 2 phases, terminal is False even when phase 0 would be
        terminal."""
        _, robot = robot_scene
        config = _make_config(robot)

        # Phase 0: CHANGE_FINGERS, immediately terminal (current==target).
        phase0 = Phase(
            name="CF",
            action_type=PhaseAction.CHANGE_FINGERS,
            target_fn=lambda s, o, p_, c: (0.04, 0.04),
        )
        # Phase 1: CHANGE_FINGERS, NOT terminal (current 0.04, target 0.00).
        phase1 = Phase(
            name="CF2",
            action_type=PhaseAction.CHANGE_FINGERS,
            target_fn=lambda s, o, p_, c: (0.04, 0.00),
        )
        skill = PhaseSkill("TwoPhase", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase0, phase1])
        opt = skill.build()
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        grounded.initiable(state)
        # Phase 0 is terminal, but we're on phase 0 of 2 → overall not terminal.
        assert not grounded.terminal(state)

    def test_policy_advances_phase_when_terminal(self, robot_scene):
        """Calling policy when phase is terminal bumps phase_idx."""
        _, robot = robot_scene
        config = _make_config(robot)

        # Phase 0: immediately terminal.
        phase0 = Phase(
            name="CF0",
            action_type=PhaseAction.CHANGE_FINGERS,
            target_fn=lambda s, o, p_, c: (0.04, 0.04),
        )
        # Phase 1: not terminal.
        phase1 = Phase(
            name="CF1",
            action_type=PhaseAction.CHANGE_FINGERS,
            target_fn=lambda s, o, p_, c: (0.04, 0.00),
        )
        skill = PhaseSkill("Advance", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase0, phase1])
        opt = skill.build()
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj,
                             robot,
                             *_EE_HOME,
                             finger_state=_OPEN_STATE)
        grounded.initiable(state)
        assert grounded.memory["phase_idx"] == 0
        # Phase 0 is terminal; policy should advance to phase 1.
        grounded.policy(state)
        assert grounded.memory["phase_idx"] == 1

    def test_custom_terminal_fn_overrides_default(self, robot_scene):
        """A custom terminal_fn takes precedence over distance-based
        terminal."""
        _, robot = robot_scene
        config = _make_config(robot)
        call_count = {"n": 0}

        def my_terminal(_state, _objects, _params, _cfg):
            call_count["n"] += 1
            return True

        phase = Phase(
            name="Custom",
            action_type=PhaseAction.CHANGE_FINGERS,
            target_fn=lambda s, o, p_, c:
            (0.04, 0.00),  # would not be terminal
            terminal_fn=my_terminal,
        )
        skill = PhaseSkill("CustomTerm", [_ROBOT_TYPE], Box(0, 1, (0, )),
                           config, [phase])
        opt = skill.build()
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        grounded.initiable(state)
        assert grounded.terminal(state)  # custom fn returns True
        assert call_count["n"] >= 1


# ===========================================================================
# 4. BiRRT trajectory caching and IK fallback
# ===========================================================================


class TestBiRRT:
    """Integration tests requiring a real PyBullet robot."""

    def test_birrt_not_terminal_before_first_policy_call(self, robot_scene):
        """With BiRRT mode, terminal is False until the first policy call."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        config = _make_config(robot)
        robot_obj = _make_robot_obj()

        def target_fn(_state, _objects, _params, _cfg):
            orn = p.getQuaternionFromEuler([0, 0, 0])
            return Pose(_EE_HOME, orn), Pose(_EE_HOME, orn), "open"

        phase = Phase("Move",
                      PhaseAction.MOVE_TO_POSE,
                      target_fn,
                      use_motion_planning=True)
        skill = PhaseSkill("BT", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase])
        opt = skill.build()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        grounded.initiable(state)
        # No trajectory in memory yet → NOT terminal.
        assert not grounded.terminal(state)

    def test_birrt_caches_trajectory_after_first_policy_call(
            self, robot_scene):
        """After the first policy call, a trajectory is cached in memory."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        config = _make_config(robot)
        robot_obj = _make_robot_obj()
        home_orn = p.getQuaternionFromEuler([0, np.pi / 2, -np.pi])

        def target_fn(state, _objects, _params, _cfg):
            current_orn = p.getQuaternionFromEuler([
                0,
                state.get(robot_obj, "tilt"),
                state.get(robot_obj, "wrist"),
            ])
            current = Pose(
                (state.get(robot_obj, "x"), state.get(
                    robot_obj, "y"), state.get(robot_obj, "z")),
                current_orn,
            )
            # Target = home, same as current, so BiRRT trivially succeeds.
            target = Pose(_EE_HOME, home_orn)
            return current, target, "open"

        phase = Phase("Move",
                      PhaseAction.MOVE_TO_POSE,
                      target_fn,
                      use_motion_planning=True)
        skill = PhaseSkill("BT", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase])
        opt = skill.build()
        grounded = opt.ground([robot_obj], np.zeros(0))

        state = _make_home_state(robot_obj, robot)
        grounded.initiable(state)

        action = grounded.policy(state)
        assert isinstance(action, Action)
        assert action.arr.shape == robot.action_space.shape

        # Trajectory should now be cached.
        traj_key = _BIRRT_TRAJ_KEY.format(id(phase))
        assert traj_key in grounded.memory

    def test_birrt_terminal_after_trajectory_exhausted(self, robot_scene):
        """Terminal becomes True once all trajectory waypoints are consumed."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        config = _make_config(robot)
        robot_obj = _make_robot_obj()
        home_orn = p.getQuaternionFromEuler([0, np.pi / 2, -np.pi])

        def target_fn(state, _objects, _params, _cfg):
            current_orn = p.getQuaternionFromEuler([
                0,
                state.get(robot_obj, "tilt"),
                state.get(robot_obj, "wrist"),
            ])
            current = Pose(
                (state.get(robot_obj, "x"), state.get(
                    robot_obj, "y"), state.get(robot_obj, "z")),
                current_orn,
            )
            # Same-position target → BiRRT path is short (a few waypoints).
            return current, Pose(_EE_HOME, home_orn), "open"

        phase = Phase("Move",
                      PhaseAction.MOVE_TO_POSE,
                      target_fn,
                      use_motion_planning=True)
        skill = PhaseSkill("BT", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase])
        opt = skill.build()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _make_home_state(robot_obj, robot)
        grounded.initiable(state)

        assert not grounded.terminal(state)  # no traj yet

        # Consume waypoints by calling policy until terminal.
        # Path length varies with IK rounding; 50 steps is more than enough.
        for _ in range(50):
            if grounded.terminal(state):
                break
            grounded.policy(state)
        else:
            pytest.fail(
                "BiRRT terminal never became True after 50 policy calls")

        assert grounded.terminal(state)

    def test_birrt_fallback_to_ik_when_traj_is_none(self, robot_scene):
        """When memory[traj_key]=None (BiRRT failure), policy uses IK fallback.

        We inject the failure directly into memory rather than depending
        on BiRRT actually failing, which is non-deterministic with
        limited budgets and no collision obstacles.
        """
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        config = _make_config(robot)
        robot_obj = _make_robot_obj()
        home_orn = p.getQuaternionFromEuler([0, np.pi / 2, -np.pi])
        target_pos = (_EE_HOME[0], _EE_HOME[1], _EE_HOME[2] - 0.15)

        def target_fn(state, _objects, _params, _cfg):
            current_orn = p.getQuaternionFromEuler([
                0,
                state.get(robot_obj, "tilt"),
                state.get(robot_obj, "wrist"),
            ])
            current = Pose((state.get(robot_obj, "x"), state.get(
                robot_obj, "y"), state.get(robot_obj, "z")), current_orn)
            target = Pose(target_pos, home_orn)
            return current, target, "open"

        phase = Phase("Move",
                      PhaseAction.MOVE_TO_POSE,
                      target_fn,
                      use_motion_planning=True)
        skill = PhaseSkill("FB", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase])
        opt = skill.build()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _make_home_state(robot_obj, robot)
        grounded.initiable(state)

        # Simulate BiRRT failure: set traj = None in memory.
        traj_key = _BIRRT_TRAJ_KEY.format(id(phase))
        step_key = _BIRRT_STEP_KEY.format(id(phase))
        grounded.memory[traj_key] = None
        grounded.memory[step_key] = 0

        # Policy must not raise — IK fallback is activated.
        action = grounded.policy(state)
        assert isinstance(action, Action)
        assert robot.action_space.contains(action.arr)

        # Fallback terminal is distance-based: target 0.15m away → not terminal.
        assert not grounded.terminal(state)


# ===========================================================================
# 4b. Executor rails: joint-jump guard, stall abort, direct paths
# ===========================================================================


def _flipped_action(joints, robot, delta: float) -> Action:
    """The joints with one arm joint moved by ``delta`` (a branch flip when
    ``delta`` is large)."""
    arr = np.array(joints, dtype=np.float32)
    arm_idx = next(i for i in range(len(arr))
                   if i not in (robot.left_finger_joint_idx,
                                robot.right_finger_joint_idx))
    arr[arm_idx] += delta
    return Action(arr)


class TestExecutorRails:
    """Rails every incremental-IK step and every direct path carries."""

    def _ik_skill(self, robot, target_pos, wrist_delta=0.0, dwell_steps=0):
        config = _make_config(robot)
        robot_obj = _make_robot_obj()

        def target_fn(state, _objects, _params, cfg):
            del cfg
            orn = p.getQuaternionFromEuler([
                0,
                state.get(robot_obj, "tilt"),
                state.get(robot_obj, "wrist")
            ])
            current = Pose((state.get(robot_obj, "x"), state.get(
                robot_obj, "y"), state.get(robot_obj, "z")), orn)
            orn_tgt = p.getQuaternionFromEuler([
                0,
                state.get(robot_obj, "tilt"),
                state.get(robot_obj, "wrist") + wrist_delta
            ])
            return current, Pose(target_pos, orn_tgt), "open"

        phase = Phase(name="Move",
                      action_type=PhaseAction.MOVE_TO_POSE,
                      target_fn=target_fn,
                      use_motion_planning=False,
                      dwell_steps=dwell_steps)
        skill = PhaseSkill("Rails", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase])
        return skill.build(), robot_obj, phase

    def test_joint_jump_guard_holds_on_a_branch_flip(self, robot_scene,
                                                     monkeypatch):
        """An IK step that flips the arm branch (a 1 rad joint move for a plain
        positional step) is replaced by a hold; the same move is allowed when
        the step itself commands a wrist re-orientation of that size."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        below = (_EE_HOME[0], _EE_HOME[1], _EE_HOME[2] - 0.05)
        monkeypatch.setattr(
            skill_base, "get_move_end_effector_to_pose_action", lambda **kw:
            _flipped_action(kw["current_joint_positions"], robot, 1.0))
        opt, robot_obj, _ = self._ik_skill(robot, below)
        state = _make_home_state(robot_obj, robot)
        grounded = opt.ground([robot_obj], np.zeros(0))
        assert grounded.initiable(state)
        held = grounded.policy(state)
        assert np.allclose(held.arr, state.joint_positions, atol=1e-6)
        # The same joint move with a 1.2 rad wrist re-orientation in the
        # step is tracking, not a flip.
        opt, robot_obj, _ = self._ik_skill(robot, below, wrist_delta=1.2)
        grounded = opt.ground([robot_obj], np.zeros(0))
        assert grounded.initiable(state)
        moved = grounded.policy(state)
        assert not np.allclose(moved.arr, state.joint_positions, atol=1e-3)

    def test_plain_ik_phase_stall_aborts(self, robot_scene, monkeypatch):
        """A plain incremental-IK phase that makes no progress aborts with the
        stall message after the stall window, instead of looping to the
        option's step cap."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        below = (_EE_HOME[0], _EE_HOME[1], _EE_HOME[2] - 0.15)
        monkeypatch.setattr(
            skill_base, "get_move_end_effector_to_pose_action",
            lambda **kw: Action(
                np.array(kw["current_joint_positions"], dtype=np.float32)))
        opt, robot_obj, _ = self._ik_skill(robot, below)
        state = _make_home_state(robot_obj, robot)
        grounded = opt.ground([robot_obj], np.zeros(0))
        assert grounded.initiable(state)
        window = PhaseSkill._ik_stall_window  # pylint: disable=protected-access
        for _ in range(window):
            grounded.policy(state)
        with pytest.raises(utils.OptionExecutionFailure) as exc:
            grounded.policy(state)
        assert "incremental-IK stalled" in str(exc.value)

    def test_holding_at_the_target_is_not_a_stall(self, robot_scene,
                                                  monkeypatch):
        """A dwell at the reached target outlasts the stall window without
        aborting: there is no progress left to make."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        monkeypatch.setattr(
            skill_base, "get_move_end_effector_to_pose_action",
            lambda **kw: Action(
                np.array(kw["current_joint_positions"], dtype=np.float32)))
        robot_obj = _make_robot_obj()
        state = _make_home_state(robot_obj, robot)
        at_home = (state.get(robot_obj,
                             "x"), state.get(robot_obj,
                                             "y"), state.get(robot_obj, "z"))
        dwell = PhaseSkill._ik_stall_window + 10  # pylint: disable=protected-access
        opt, robot_obj, _ = self._ik_skill(robot, at_home, dwell_steps=dwell)
        grounded = opt.ground([robot_obj], np.zeros(0))
        assert grounded.initiable(state)
        for _ in range(dwell + 5):
            grounded.policy(state)
        assert grounded.terminal(state)

    def _direct_skill(self,
                      robot,
                      obj,
                      on_blocked="fail",
                      disturbance_abort_tol=None):
        """A direct descend at ``obj`` followed by a finger phase."""
        config = _make_config(robot)

        def target(state, _objects, _params, _cfg):
            return (state.get(obj, "x"), state.get(obj,
                                                   "y"), state.get(obj,
                                                                   "z"), 0.0)

        descend = make_move_to_phase(
            "Descend",
            target,
            "open",
            direct_descend=True,
            use_motion_planning=True,
            on_blocked=on_blocked,
            disturbance_abort_tol=(disturbance_abort_tol))
        fingers = Phase(name="Grasp",
                        action_type=PhaseAction.CHANGE_FINGERS,
                        target_fn=lambda *_: (_OPEN_STATE, _CLOSED_STATE),
                        finger_direction="close")
        skill = PhaseSkill("Direct", [_ROBOT_TYPE, _OBJ_TYPE],
                           Box(0, 1, (0, )), config, [descend, fingers])
        return skill.build(), descend

    def test_direct_descend_aborts_when_its_target_moves(self, robot_scene):
        """The target is frozen when the path is planned; once the live target
        has moved past the tolerance the descend aborts instead of chasing
        it."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        robot_obj, obj = _make_robot_obj(), _make_obj()
        below = (_EE_HOME[0], _EE_HOME[1], _EE_HOME[2] - 0.20)
        opt, _ = self._direct_skill(robot, obj, disturbance_abort_tol=0.004)
        state = _make_home_state(robot_obj, robot, obj=obj, obj_xyz=below)
        grounded = opt.ground([robot_obj, obj], np.zeros(0))
        assert grounded.initiable(state)
        grounded.policy(state)  # plans; freezes the target
        nudged = state.copy()
        nudged.set(obj, "y", below[1] + 0.002)
        grounded.policy(nudged)  # within tolerance: carries on
        tipped = state.copy()
        tipped.set(obj, "z", below[2] - 0.006)
        with pytest.raises(utils.OptionExecutionFailure) as exc:
            grounded.policy(tipped)
        assert "disturbed its target" in str(exc.value)
        assert "6.0 mm" in str(exc.value)

    def test_replay_thins_micro_waypoints(self, robot_scene):
        """Waypoints within the minimum command step of the current joints are
        skipped: the first commanded action is a real move, and a planned
        micro-step path does not cost one env step per sample."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        robot_obj, obj = _make_robot_obj(), _make_obj()
        below = (_EE_HOME[0], _EE_HOME[1], _EE_HOME[2] - 0.20)
        state = _make_home_state(robot_obj, robot, obj=obj, obj_xyz=below)
        opt, descend = self._direct_skill(robot, obj)
        grounded = opt.ground([robot_obj, obj], np.zeros(0))
        assert grounded.initiable(state)
        pid = id(descend)
        micro = [
            list(_flipped_action(state.joint_positions, robot, 0.001 * k).arr)
            for k in range(1, 9)
        ]
        real = list(_flipped_action(state.joint_positions, robot, 0.05).arr)
        grounded.memory[_BIRRT_TRAJ_KEY.format(pid)] = micro + [real]
        grounded.memory[_BIRRT_STEP_KEY.format(pid)] = 0
        grounded.memory[f"birrt_finger_{pid}"] = "open"
        action = grounded.policy(state)
        arm = [
            i for i in range(len(real))
            if i not in (robot.left_finger_joint_idx,
                         robot.right_finger_joint_idx)
        ]
        assert np.allclose(action.arr[arm], np.array(real)[arm], atol=1e-6)
        assert grounded.memory[_BIRRT_STEP_KEY.format(pid)] == len(micro) + 1

    def test_direct_path_blocked_advances_or_fails(self, robot_scene):
        """A waypoint the arm cannot reach within the direct hold cap means the
        path is blocked: ``on_blocked="advance"`` hands over to the next phase
        from where the arm is, ``"fail"`` aborts naming the shortfall.

        Neither presses on through the remaining waypoints.
        """
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        robot_obj, obj = _make_robot_obj(), _make_obj()
        below = (_EE_HOME[0], _EE_HOME[1], _EE_HOME[2] - 0.20)
        state = _make_home_state(robot_obj, robot, obj=obj, obj_xyz=below)
        far = list(state.joint_positions)
        far_action = _flipped_action(far, robot, 0.4)
        for on_blocked, expect_failure in (("advance", False), ("fail", True)):
            opt, descend = self._direct_skill(robot,
                                              obj,
                                              on_blocked=on_blocked)
            grounded = opt.ground([robot_obj, obj], np.zeros(0))
            assert grounded.initiable(state)
            # The arm sits at its start while the previous waypoint (0.4
            # rad away) has been re-commanded up to the direct hold cap.
            pid = id(descend)
            grounded.memory[_BIRRT_TRAJ_KEY.format(pid)] = [
                list(far_action.arr),
                list(far_action.arr)
            ]
            grounded.memory[_BIRRT_STEP_KEY.format(pid)] = 1
            grounded.memory[f"birrt_last_cmd_{pid}"] = 0
            grounded.memory[_BIRRT_HOLD_KEY.format(pid)] = \
                CFG.pybullet_direct_path_max_hold_steps
            grounded.memory[f"birrt_finger_{pid}"] = "open"
            if expect_failure:
                with pytest.raises(utils.OptionExecutionFailure) as exc:
                    grounded.policy(state)
                assert "straight path is blocked" in str(exc.value)
                assert "out of reach" in str(exc.value)
            else:
                action = grounded.policy(state)
                assert isinstance(action, Action)
                assert grounded.memory["phase_idx"] == 1

    def test_free_space_detour_keeps_its_tracking_budget(self, robot_scene):
        """A valid detour is not aborted under the shorter descent budget."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        robot_obj, obj = _make_robot_obj(), _make_obj()
        state = _make_home_state(robot_obj,
                                 robot,
                                 obj=obj,
                                 obj_xyz=(1.35, 0.75, 0.5))
        opt, phase = self._direct_skill(robot, obj, on_blocked="fail")
        grounded = opt.ground([robot_obj, obj], np.zeros(0))
        assert grounded.initiable(state)
        pid = id(phase)
        far = list(_flipped_action(state.joint_positions, robot, 0.4).arr)
        grounded.memory.update({
            _BIRRT_TRAJ_KEY.format(pid): [far, far],
            _BIRRT_STEP_KEY.format(pid): 1,
            _BIRRT_HOLD_KEY.format(pid):
            CFG.pybullet_direct_path_max_hold_steps,
            f"birrt_last_cmd_{pid}": 0,
            f"birrt_finger_{pid}": "open",
            f"birrt_detour_{pid}": True,
        })
        action = grounded.policy(state)
        assert isinstance(action, Action)
        assert grounded.memory[_BIRRT_STEP_KEY.format(pid)] == 1

    def _tail_skill(self, robot, target):
        """A one-phase planned move whose target, ``target["pose"]``, is read
        live on every step, like a target computed from the scene; and its
        option, grounded at the end of a replayed path that sits at the home
        pose."""
        robot_obj = _make_robot_obj()

        def target_fn(state, _objects, _params, _cfg):
            orn = p.getQuaternionFromEuler([
                0,
                state.get(robot_obj, "tilt"),
                state.get(robot_obj, "wrist")
            ])
            current = Pose((state.get(robot_obj, "x"), state.get(
                robot_obj, "y"), state.get(robot_obj, "z")), orn)
            return current, target["pose"], "open"

        phase = Phase(name="MoveAbove",
                      action_type=PhaseAction.MOVE_TO_POSE,
                      target_fn=target_fn,
                      use_motion_planning=True)
        skill = PhaseSkill("Tail", [_ROBOT_TYPE], Box(0, 1, (0, )),
                           _make_config(robot), [phase])
        state = _make_home_state(robot_obj, robot)
        grounded = skill.build().ground([robot_obj], np.zeros(0))
        assert grounded.initiable(state)
        pid = id(phase)
        grounded.memory[_BIRRT_TRAJ_KEY.format(pid)] = [
            list(state.joint_positions)
        ]
        grounded.memory[_BIRRT_STEP_KEY.format(pid)] = 1
        grounded.memory[f"birrt_finger_{pid}"] = "open"
        return skill, grounded, robot_obj, state

    def test_replay_tail_replans_a_target_that_moved(self, robot_scene,
                                                     monkeypatch):
        """A target that turned after its path was planned is not reached by
        one incremental-IK step that swings the wrist through the turn (bridge
        r15 seed 1: 1.84 rad out and back between two actions).

        The phase plans a fresh path from where the arm is, once, and
        fails if the end of that path still needs such a jump.
        """
        # pylint: disable=protected-access
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        target = {}
        skill, grounded, robot_obj, state = self._tail_skill(robot, target)
        joints = list(state.joint_positions)
        home = robot.forward_kinematics(joints)
        # Since the path was planned, the target turned 2.1 rad about the
        # vertical and rose 2 cm (out of the terminal's reach).
        turned = p.multiplyTransforms((0, 0, 0),
                                      p.getQuaternionFromEuler((0, 0, 2.1)),
                                      (0, 0, 0), home.orientation)[1]
        target["pose"] = Pose(
            (home.position[0], home.position[1], home.position[2] + 0.02),
            turned)
        arm = [
            i for i in range(len(joints))
            if i not in (robot.left_finger_joint_idx,
                         robot.right_finger_joint_idx)
        ]
        # The fresh path only gets the wrist 0.1 rad round.
        path_end = list(joints)
        path_end[arm[-1]] += 0.1
        planned = []

        def plan(*_args):
            planned.append(True)
            return [joints, path_end]

        monkeypatch.setattr(skill, "_plan_without_simulator", plan)
        action = grounded.policy(state)
        assert len(planned) == 1
        assert max(abs(float(action.arr[i]) - joints[i])
                   for i in arm) <= PhaseSkill._ik_joint_jump_max
        assert np.allclose(action.arr[arm], np.array(path_end)[arm])
        # At the end of the fresh path the target is still a jump away.
        with pytest.raises(utils.OptionExecutionFailure,
                           match="target moved after the path"):
            grounded.policy(_state_at_joints(robot_obj, robot, path_end))
        assert len(planned) == 1

    def test_replay_tail_settles_once(self, robot_scene):
        """At the end of a replayed path the arm settles on the last waypoint,
        then converges to the target: a convergence step is not undone by
        settling again (bridge r14 seed 0: a dwell rocked 0.06 rad out and back
        every third step)."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        target = {}
        _, grounded, robot_obj, state = self._tail_skill(robot, target)
        joints = np.array(state.joint_positions)
        home = robot.forward_kinematics(list(joints))
        target["pose"] = Pose(
            (home.position[0], home.position[1], home.position[2] + 0.07),
            home.orientation)
        arm = [
            i for i in range(len(joints))
            if i not in (robot.left_finger_joint_idx,
                         robot.right_finger_joint_idx)
        ]
        # Short of the last waypoint: settle on it.
        short = joints.copy()
        short[arm[0]] += 0.02
        action = grounded.policy(_state_at_joints(robot_obj, robot, short))
        assert np.allclose(action.arr[arm], joints[arm], atol=1e-6)
        # On it: the first convergence step, 5 cm of the 7 cm up.
        action = grounded.policy(state)
        stepped = np.array(action.arr, dtype=np.float64)
        assert not np.allclose(stepped[arm], joints[arm], atol=1e-3)
        # Where that step took the arm: converge on, not back.
        action = grounded.policy(_state_at_joints(robot_obj, robot, stepped))
        assert not np.allclose(action.arr[arm], joints[arm], atol=1e-3)


# ===========================================================================
# 5. Wait option
# ===========================================================================


class TestWaitOption:
    """TestWaitOption class."""

    def test_timed_wait_subgoal_and_rollout_parity(self, robot_scene):
        """Timed waits stop early on targets and agree across execution
        models."""
        # pylint: disable=import-outside-toplevel,protected-access
        from predicators.option_model import _OracleOptionModel
        _, robot = robot_scene
        opt = create_wait_option("Wait", _make_config(robot), _ROBOT_TYPE)
        obj = _make_robot_obj()
        initial = _build_state(obj, robot, *_EE_HOME)
        initial.set(obj, "x", 0.0)
        ready = Predicate("Ready", [_ROBOT_TYPE],
                          lambda s, os: s.get(os[0], "x") >= 2)
        atom = GroundAtom(ready, [obj])
        utils.update_config({
            "wait_option_terminate_on_atom_change": True,
            "wait_option_max_steps": 20,
            "max_num_steps_option_rollout": 20,
            "option_model_terminate_on_repeat": True
        })

        def simulate(state, action):
            del action
            result = state.copy()
            result.set(obj, "x", state.get(obj, "x") + 1)
            return result

        class Model(_OracleOptionModel):
            """Use the actual Wait with a deterministic observable clock."""

            def __init__(self):  # pylint: disable=super-init-not-called
                self._name_to_parameterized_option = {"Wait": opt}
                self._simulator = simulate
                self._abstract_function = lambda s: utils.abstract(s, {ready})

        for targeted, expected in ((False, 5), (True, 2)):
            option = opt.ground([obj], np.array([5.0]))
            if targeted:
                option.memory["wait_target_atoms"] = {atom}
            model = Model()
            _, predicted = model.get_next_state_and_num_actions(
                initial, option)
            assert predicted == expected
            policy = utils.option_plan_to_policy(
                [option],
                abstract_function=lambda s: utils.abstract(s, {ready}))
            current = initial
            for _ in range(expected):
                current = simulate(current, policy(current))
            with pytest.raises(utils.OptionExecutionFailure):
                policy(current)
        # A stationary scene still consumes the requested steps in a rollout.
        model = Model()
        model._simulator = lambda s, a: s.copy()
        _, predicted = model.get_next_state_and_num_actions(
            initial, opt.ground([obj], np.array([3.0])))
        assert predicted == 3

    def test_timed_wait_reinitializes_and_rejects_fractional_steps(
            self, robot_scene):
        """Reusing a grounded wait resets its count; malformed counts fail."""
        _, robot = robot_scene
        opt = create_wait_option("Wait", _make_config(robot), _ROBOT_TYPE)
        obj = _make_robot_obj()
        state = _build_state(obj, robot, *_EE_HOME)
        option = opt.ground([obj], np.array([1.0]))
        for _ in range(2):
            assert option.initiable(state)
            assert not option.terminal(state)
            assert not option.terminal(state)
            option.policy(state)
            assert option.terminal(state)
        with pytest.raises(ValueError, match="integer"):
            opt.ground([obj], np.array([1.5])).initiable(state)

    def test_wait_always_initiable(self, robot_scene):
        """Test wait always initiable."""
        _, robot = robot_scene
        config = _make_config(robot)
        opt = create_wait_option("Wait", config, _ROBOT_TYPE)
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        assert grounded.initiable(state)

    def test_wait_never_terminal(self, robot_scene):
        """Test wait never terminal."""
        _, robot = robot_scene
        config = _make_config(robot)
        opt = create_wait_option("Wait", config, _ROBOT_TYPE)
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        for _ in range(5):
            assert not grounded.terminal(state)

    def test_unbounded_wait_never_terminates_on_a_frozen_scene(
            self, robot_scene):
        """An unbounded Wait never stops on its own, frozen scene or not: the
        skill does not inspect the physical scene, so stopping is left to the
        executor's targets, atom changes, and step cap."""
        _, robot = robot_scene
        config = _make_config(robot)
        opt = create_wait_option("Wait", config, _ROBOT_TYPE)
        robot_obj = _make_robot_obj()
        block = Object("block0", _OBJ_TYPE)
        grounded = opt.ground([robot_obj], np.zeros(0))
        for _ in range(6):
            state = _build_state(robot_obj,
                                 robot,
                                 *_EE_HOME,
                                 obj=block,
                                 obj_xyz=(0.5, 0.0, 0.0))
            assert not grounded.terminal(state)

    @pytest.mark.parametrize("closed", [True, False])
    def test_a_held_object_never_opens_the_hand_and_keeps_its_grip(
            self, robot_scene, closed):
        """With an object in the hand, fingers near closed keep pressing on it,
        and fingers near open, on a wide object, stay where they are."""
        _, robot = robot_scene
        config = _make_config(robot)
        block_type = Type("block", ["is_held"])
        robot_obj, block = _make_robot_obj(), Object("block0", block_type)
        finger = _CLOSED_STATE if closed else _OPEN_STATE
        state = _build_state(robot_obj, robot, *_EE_HOME, finger_state=finger)
        state.data[block] = np.array([1.0], dtype=np.float32)
        option = create_wait_option("Wait",
                                    config, _ROBOT_TYPE).ground([robot_obj],
                                                                np.zeros(0))
        assert option.initiable(state)
        moved = option.policy(state).arr[robot.left_finger_joint_idx] - \
            state.joint_positions[robot.left_finger_joint_idx]
        nudge = config.finger_action_nudge_magnitude
        assert moved == pytest.approx(-nudge if closed else 0.0, abs=1e-6)
        assert _get_finger_status(state, robot_obj,
                                  config) == ("closed" if closed else "hold")

    def test_wait_custom_name(self, robot_scene):
        """Test wait custom name."""
        _, robot = robot_scene
        config = _make_config(robot)
        opt = create_wait_option("Idle", config, _ROBOT_TYPE)
        assert opt.name == "Idle"

    def test_wait_default_name(self, robot_scene):
        """Test wait default name."""
        _, robot = robot_scene
        config = _make_config(robot)
        opt = create_wait_option("Wait", config, _ROBOT_TYPE)
        assert opt.name == "Wait"

    def test_wait_policy_nudges_fingers_open(self, robot_scene):
        """When fingers are open, the action should nudge them more open."""
        _, robot = robot_scene
        config = _make_config(robot)
        opt = create_wait_option("Wait", config, _ROBOT_TYPE)
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj,
                             robot,
                             *_EE_HOME,
                             finger_state=_OPEN_STATE)
        action = grounded.policy(state)
        l_idx = robot.left_finger_joint_idx
        # Finger nudge should be positive (open direction).
        initial_fingers = state.joint_positions[l_idx]
        assert action.arr[l_idx] > initial_fingers

    def test_wait_policy_nudges_fingers_closed(self, robot_scene):
        """When fingers are closed, the action should nudge them more
        closed."""
        _, robot = robot_scene
        config = _make_config(robot)
        opt = create_wait_option("Wait", config, _ROBOT_TYPE)
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj,
                             robot,
                             *_EE_HOME,
                             finger_state=_CLOSED_STATE)
        action = grounded.policy(state)
        l_idx = robot.left_finger_joint_idx
        initial_fingers = state.joint_positions[l_idx]
        # Finger nudge should be negative (closed direction).
        assert action.arr[l_idx] < initial_fingers

    def test_wait_policy_action_within_bounds(self, robot_scene):
        """The action returned by wait must lie within the robot's action
        space."""
        _, robot = robot_scene
        config = _make_config(robot)
        opt = create_wait_option("Wait", config, _ROBOT_TYPE)
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        action = grounded.policy(state)
        assert robot.action_space.contains(action.arr)

    def test_wait_non_finger_joints_unchanged(self, robot_scene):
        """Wait must not move any joints except the two finger joints."""
        _, robot = robot_scene
        config = _make_config(robot)
        opt = create_wait_option("Wait", config, _ROBOT_TYPE)
        robot_obj = _make_robot_obj()
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _build_state(robot_obj, robot, *_EE_HOME)
        action = grounded.policy(state)
        l_idx = robot.left_finger_joint_idx
        r_idx = robot.right_finger_joint_idx
        for i, (act, orig) in enumerate(zip(action.arr,
                                            state.joint_positions)):
            if i not in (l_idx, r_idx):
                assert act == pytest.approx(orig, abs=1e-6), \
                    f"Joint {i} should not change in wait policy"


# ===========================================================================
# 6. make_move_to_phase
# ===========================================================================


class TestMakeMoveToPosePhase:
    """TestMakeMoveToPosePhase class."""

    def test_returns_phase_with_move_action_type(self):
        """Test returns phase with move action type."""
        phase = make_move_to_phase(
            "MoveTest",
            get_target_pose_fn=lambda s, o, p_, c: (1.0, 2.0, 3.0, 0.0),
            finger_status="open",
        )
        assert isinstance(phase, Phase)
        assert phase.action_type == PhaseAction.MOVE_TO_POSE
        assert phase.name == "MoveTest"
        assert phase.use_motion_planning is False  # default from CFG

    def test_explicit_open_finger_status(self, robot_scene):
        """Test explicit open finger status."""
        _, robot = robot_scene
        config = _make_config(robot)
        robot_obj = _make_robot_obj()
        phase = make_move_to_phase(
            "OpenMove",
            get_target_pose_fn=lambda s, o, p_, c: (*_EE_HOME, 0.0),
            finger_status="open",
        )
        state = _build_state(robot_obj,
                             robot,
                             *_EE_HOME,
                             finger_state=_CLOSED_STATE)  # state says closed
        _, _, returned_status = phase.target_fn(state, [robot_obj],
                                                np.zeros(0), config)
        assert returned_status == "open"  # explicit overrides state

    def test_explicit_closed_finger_status(self, robot_scene):
        """Test explicit closed finger status."""
        _, robot = robot_scene
        config = _make_config(robot)
        robot_obj = _make_robot_obj()
        phase = make_move_to_phase(
            "ClosedMove",
            get_target_pose_fn=lambda s, o, p_, c: (*_EE_HOME, 0.0),
            finger_status="closed",
        )
        state = _build_state(robot_obj,
                             robot,
                             *_EE_HOME,
                             finger_state=_OPEN_STATE)  # state says open
        _, _, returned_status = phase.target_fn(state, [robot_obj],
                                                np.zeros(0), config)
        assert returned_status == "closed"

    def test_inferred_open_finger_status(self, robot_scene):
        """When finger_status=None, infers 'open' from state with open
        fingers."""
        _, robot = robot_scene
        config = _make_config(robot)
        robot_obj = _make_robot_obj()
        phase = make_move_to_phase(
            "InferOpen",
            get_target_pose_fn=lambda s, o, p_, c: (*_EE_HOME, 0.0),
            finger_status=None,
        )
        state = _build_state(robot_obj,
                             robot,
                             *_EE_HOME,
                             finger_state=_OPEN_STATE)
        _, _, returned_status = phase.target_fn(state, [robot_obj],
                                                np.zeros(0), config)
        assert returned_status == "open"

    def test_inferred_closed_finger_status(self, robot_scene):
        """When finger_status=None, infers 'closed' from state with closed
        fingers."""
        _, robot = robot_scene
        config = _make_config(robot)
        robot_obj = _make_robot_obj()
        phase = make_move_to_phase(
            "InferClosed",
            get_target_pose_fn=lambda s, o, p_, c: (*_EE_HOME, 0.0),
            finger_status=None,
        )
        state = _build_state(robot_obj,
                             robot,
                             *_EE_HOME,
                             finger_state=_CLOSED_STATE)
        _, _, returned_status = phase.target_fn(state, [robot_obj],
                                                np.zeros(0), config)
        assert returned_status == "closed"

    def test_target_position_is_forwarded(self, robot_scene):
        """The target (x, y, z, yaw) from get_target_pose_fn is used."""
        _, robot = robot_scene
        config = _make_config(robot)
        robot_obj = _make_robot_obj()
        custom_target = (1.1, 2.2, 3.3, 0.5)
        phase = make_move_to_phase(
            "TargetCheck",
            get_target_pose_fn=lambda s, o, p_, c: custom_target,
        )
        state = _build_state(robot_obj, robot, *_EE_HOME)
        _, target_pose, _ = phase.target_fn(state, [robot_obj], np.zeros(0),
                                            config)
        assert target_pose.position == pytest.approx(custom_target[:3],
                                                     abs=1e-6)


# ===========================================================================
# 7. create_move_to_skill
# ===========================================================================


class TestCreateMoveToPoseSkill:
    """TestCreateMoveToPoseSkill class."""

    def test_returns_parameterized_option(self, robot_scene):
        """Test returns parameterized option."""
        _, robot = robot_scene
        config = _make_config(robot)
        opt = create_move_to_skill(
            "Move",
            [_ROBOT_TYPE],
            Box(0, 1, (0, )),
            config,
            get_target_pose_fn=lambda s, o, p_, c: (*_EE_HOME, 0.0),
        )
        assert isinstance(opt, ParameterizedOption)
        assert opt.name == "Move"

    def test_policy_returns_valid_action(self, robot_scene):
        """Test policy returns valid action."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        config = _make_config(robot)
        robot_obj = _make_robot_obj()
        opt = create_move_to_skill(
            "Move",
            [_ROBOT_TYPE],
            Box(0, 1, (0, )),
            config,
            get_target_pose_fn=lambda s, o, p_, c: (*_EE_HOME, 0.0),
        )
        grounded = opt.ground([robot_obj], np.zeros(0))
        state = _make_home_state(robot_obj, robot)
        grounded.initiable(state)
        action = grounded.policy(state)
        assert isinstance(action, Action)
        assert robot.action_space.contains(action.arr)


# ===========================================================================
# 8. create_pick_skill — structure
# ===========================================================================


class TestCreatePickSkill:
    """TestCreatePickSkill class."""

    def _make_pick(self, robot):
        config = SkillConfig(
            robot=robot,
            open_fingers_joint=robot.open_fingers,
            closed_fingers_joint=robot.closed_fingers,
            fingers_state_to_joint=_fingers_state_to_joint,
            transport_z=0.8,
        )
        return create_pick_skill(
            name="Pick",
            types=[_ROBOT_TYPE, _OBJ_TYPE],
            config=config,
            get_target_pose_fn=lambda s, o, p_, c: (1.35, 0.75, 0.4, 0.0),
        )

    def test_returns_parameterized_option(self, robot_scene):
        """Test returns parameterized option."""
        _, robot = robot_scene
        opt = self._make_pick(robot)
        assert isinstance(opt, ParameterizedOption)
        assert opt.name == "Pick"

    def test_default_descends_fully_open(self, robot_scene):
        """Without a half-gap callback the pick keeps its four phases and
        descends with the fingers opening."""
        _, robot = robot_scene
        config = SkillConfig(
            robot=robot,
            open_fingers_joint=robot.open_fingers,
            closed_fingers_joint=robot.closed_fingers,
            fingers_state_to_joint=_fingers_state_to_joint,
            transport_z=0.8,
        )
        opt = create_pick_skill(
            name="Pick",
            types=[_ROBOT_TYPE, _OBJ_TYPE],
            config=config,
            get_target_pose_fn=lambda s, o, p_, c: (1.35, 0.75, 0.4, 0.0),
        )
        assert [ph.name for ph in _phases_of(opt)
                ] == ["MoveAbove", "MoveToGrasp", "Grasp", "LiftSlightly"]

    def test_lift_rises_from_the_grasp_pose(self, robot_scene):
        """LiftSlightly rises straight up from the pose the descent ended at,
        wherever the held object has moved since.

        A grasp that shifts or turns the object carries it with the
        gripper, so a lift target read from the object moves with every
        step the arm takes toward it and is never reached: Boil's
        PickJug stalled this way in agent-built scenes, where the grasp
        landed a few millimetres off the handle.
        """
        _, robot = robot_scene
        config = SkillConfig(
            robot=robot,
            open_fingers_joint=robot.open_fingers,
            closed_fingers_joint=robot.closed_fingers,
            fingers_state_to_joint=_fingers_state_to_joint,
            transport_z=0.8,
        )
        opt = create_pick_skill(
            name="Pick",
            types=[_ROBOT_TYPE, _OBJ_TYPE],
            config=config,
            get_target_pose_fn=lambda s, o, p_, c:
            (s.get(o[1], "x"), s.get(o[1], "y"), s.get(o[1], "z"), 0.0),
            lift_dz=0.02,
        )
        phases = {ph.name: ph for ph in _phases_of(opt)}
        robot_obj = _make_robot_obj()
        obj = _make_obj()
        params = np.array([0.03], dtype=np.float32)
        resting = _make_home_state(robot_obj,
                                   robot,
                                   obj=obj,
                                   obj_xyz=(1.35, 0.75, 0.4))
        _, grasp, _ = phases["MoveToGrasp"].target_fn(resting,
                                                      [robot_obj, obj], params,
                                                      config)
        # The closing fingers pushed the object 2 cm along y and it now
        # hangs from the gripper.
        held = _make_home_state(robot_obj,
                                robot,
                                obj=obj,
                                obj_xyz=(1.35, 0.77, 0.41))
        _, lift, _ = phases["LiftSlightly"].target_fn(held, [robot_obj, obj],
                                                      params, config)
        assert np.allclose(lift.position[:2], grasp.position[:2])
        assert abs(lift.position[2] - (grasp.position[2] + 0.02)) < 1e-9
        assert np.allclose(lift.orientation, grasp.orientation)

    def test_half_gap_adds_pre_open_and_holds_width(self, robot_scene):
        """With a half-gap callback a PreOpen finger phase precedes the
        descent, the descent holds the width, and the PreOpen target is half-
        gap + half the pose tolerance, clipped to the finger range."""
        _, robot = robot_scene
        config = SkillConfig(
            robot=robot,
            open_fingers_joint=robot.open_fingers,
            closed_fingers_joint=robot.closed_fingers,
            fingers_state_to_joint=_fingers_state_to_joint,
            transport_z=0.8,
        )
        opt = create_pick_skill(
            name="Pick",
            types=[_ROBOT_TYPE, _OBJ_TYPE],
            config=config,
            get_target_pose_fn=lambda s, o, p_, c: (1.35, 0.75, 0.4, 0.0),
            approach_open=True,
            descend_finger_half_gap_fn=lambda s, o, p_, c: 0.02,
        )
        phases = {ph.name: ph for ph in _phases_of(opt)}
        assert list(phases) == [
            "MoveAbove", "PreOpen", "MoveToGrasp", "Grasp", "LiftSlightly"
        ]
        assert phases["PreOpen"].action_type == PhaseAction.CHANGE_FINGERS
        assert phases["PreOpen"].finger_direction == "close"
        robot_obj = _make_robot_obj()
        obj = _make_obj()
        state = _make_home_state(robot_obj,
                                 robot,
                                 obj=obj,
                                 obj_xyz=(1.35, 0.75, 0.4))
        _, target = phases["PreOpen"].target_fn(state, [robot_obj, obj],
                                                np.zeros(1, dtype=np.float32),
                                                config)
        expected = _fingers_state_to_joint(
            robot, 0.02 + 0.5 * float(np.sqrt(config.move_to_pose_tol)))
        assert abs(target - expected) < 1e-9
        # The descent holds the pre-set width instead of opening.
        _, _, status = phases["MoveToGrasp"].target_fn(
            state, [robot_obj, obj], np.zeros(1, dtype=np.float32), config)
        assert status == "hold"
        # A half gap wider than the hand clips to fully open.
        wide = create_pick_skill(
            name="PickWide",
            types=[_ROBOT_TYPE, _OBJ_TYPE],
            config=config,
            get_target_pose_fn=lambda s, o, p_, c: (1.35, 0.75, 0.4, 0.0),
            approach_open=True,
            descend_finger_half_gap_fn=lambda s, o, p_, c: 10.0,
        )
        _, target = {ph.name: ph
                     for ph in _phases_of(wide)
                     }["PreOpen"].target_fn(state, [robot_obj, obj],
                                            np.zeros(1, dtype=np.float32),
                                            config)
        assert abs(target -
                   max(robot.open_fingers, robot.closed_fingers)) < 1e-9

    def test_pick_policy_returns_valid_action(self, robot_scene):
        """Test pick policy returns valid action."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        robot_obj = _make_robot_obj()
        obj = _make_obj()
        opt = self._make_pick(robot)
        # Pick params: (grasp_z_offset) — use 0.02
        grounded = opt.ground([robot_obj, obj],
                              np.array([0.02], dtype=np.float32))
        state = _make_home_state(robot_obj,
                                 robot,
                                 obj=obj,
                                 obj_xyz=(1.35, 0.75, 0.4))
        grounded.initiable(state)
        action = grounded.policy(state)
        assert isinstance(action, Action)
        assert robot.action_space.contains(action.arr)


# ===========================================================================
# 9. create_place_skill — structure
# ===========================================================================


def test_approach_final_correction_replans_once(robot_scene, monkeypatch):
    """A non-contact approach never ends with an unchecked IK correction."""
    # pylint: disable=protected-access
    _, robot = robot_scene
    utils.reset_config({"seed": 123})
    robot_obj = _make_robot_obj()
    state = _make_home_state(robot_obj, robot)
    phase = make_move_to_phase("Approach",
                               lambda *_: (1.35, 0.75, 0.5, 0.0),
                               direct_descend=True,
                               allow_approach_detour=True,
                               use_motion_planning=True)
    skill = PhaseSkill("Approach", [_ROBOT_TYPE], Box(0, 1, (0, )),
                       _make_config(robot), [phase])
    joints = list(state.joint_positions)
    memory = {
        _BIRRT_TRAJ_KEY.format(id(phase)): [joints],
        _BIRRT_STEP_KEY.format(id(phase)): 1,
        f"birrt_finger_{id(phase)}": "open",
    }
    planned = []

    def plan(*_args):
        planned.append(True)
        return [joints, joints]

    def unchecked(*_args):
        pytest.fail("Non-contact final correction used unchecked IK")

    monkeypatch.setattr(skill, "_plan_without_simulator", plan)
    monkeypatch.setattr(skill, "_execute_move_ik", unchecked)
    action = skill._execute_move_birrt(phase, state, memory, [robot_obj],
                                       np.zeros(0))
    assert isinstance(action, Action)
    assert len(planned) == 1
    memory[_BIRRT_STEP_KEY.format(id(phase))] = 1
    with pytest.raises(utils.OptionExecutionFailure, match="after replanning"):
        skill._execute_move_birrt(phase, state, memory, [robot_obj],
                                  np.zeros(0))


class TestCreatePlaceSkill:
    """TestCreatePlaceSkill class."""

    def _make_place(self, robot):
        config = SkillConfig(
            robot=robot,
            open_fingers_joint=robot.open_fingers,
            closed_fingers_joint=robot.closed_fingers,
            fingers_state_to_joint=_fingers_state_to_joint,
            transport_z=0.8,
        )
        return create_place_skill(
            name="Place",
            types=[_ROBOT_TYPE],
            config=config,
        )

    def test_returns_parameterized_option(self, robot_scene):
        """Test returns parameterized option."""
        _, robot = robot_scene
        opt = self._make_place(robot)
        assert isinstance(opt, ParameterizedOption)
        assert opt.name == "Place"

    def test_place_policy_returns_valid_action(self, robot_scene):
        """Test place policy returns valid action."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        robot_obj = _make_robot_obj()
        opt = self._make_place(robot)
        # Place params: (target_x, target_y, release_z, target_yaw)
        grounded = opt.ground([robot_obj],
                              np.array([0.75, 1.35, 0.55, 0.0],
                                       dtype=np.float32))
        state = _make_home_state(robot_obj, robot)
        grounded.initiable(state)
        action = grounded.policy(state)
        assert isinstance(action, Action)
        assert robot.action_space.contains(action.arr)


class TestPlaceHeldOffsetAndRetreat:
    """The held-object compensation and the Retreat of create_place_skill."""

    # A Fetch that set a Boil jug down close to its base (jug centre
    # (0.566, 1.262), place yaw -1.894, 2026-09-25) holds its wrist flex
    # 0.02 rad from the joint limit; an upright lift from there needs the
    # wrist past it.
    _DROP_JOINTS = [
        0.865, 0.7169, 0.9022, -1.6912, -0.7811, 2.1432, -3.1408, 0.0112,
        0.0106
    ]
    _DROP_YAW = -1.8942

    @pytest.fixture(scope="class", name="boil_fetch")
    def _boil_fetch(self):
        """A Fetch on the Boil base pose, in its own client."""
        client = p.connect(p.DIRECT)
        robot = create_single_arm_pybullet_robot(
            "fetch",
            client,
            Pose((0.75, 1.35, 0.85),
                 p.getQuaternionFromEuler([0.0, np.pi / 2, -np.pi / 2])),
            base_pose=Pose((0.75, 0.65, 0.0),
                           p.getQuaternionFromEuler([0.0, 0.0, np.pi / 2])))
        yield robot
        p.disconnect(client)

    def _lift(self, robot, relax):
        """One 5 cm upright lift step from the drop configuration."""
        start = robot.forward_kinematics(self._DROP_JOINTS)
        up = Pose(
            (start.position[0], start.position[1], start.position[2] + 0.05),
            p.getQuaternionFromEuler([0.0, np.pi / 2, self._DROP_YAW]))
        action = get_move_end_effector_to_pose_action(
            robot=robot,
            current_joint_positions=self._DROP_JOINTS,
            current_pose=start,
            target_pose=up,
            finger_status="hold",
            max_vel_norm=0.05,
            finger_action_nudge_magnitude=1e-3,
            validate=True,
            move_base=False,
            relax_orientation_at_joint_limits=relax)
        return up, robot.forward_kinematics(list(action.arr))

    def test_upright_lift_at_the_wrist_limit_slides_sideways(self, boil_fetch):
        """Clipped to the wrist limit, the upright step lands centimetres off
        its vertical."""
        up, reached = self._lift(boil_fetch, relax=False)
        assert np.hypot(reached.position[0] - up.position[0],
                        reached.position[1] - up.position[1]) > 0.01

    def test_relaxed_lift_goes_straight_up(self, boil_fetch):
        """Solved for the position alone, the step reaches the point above."""
        up, reached = self._lift(boil_fetch, relax=True)
        assert np.allclose(reached.position, up.position, atol=2e-3)

    def test_retreat_from_release_point(self, robot_scene):
        """Under retreat_from_release_point both Retreat variants lift from the
        release point, relaxing the orientation at a joint limit; by default
        they follow the gripper."""
        _, robot = robot_scene
        for release_until_ungrasped in (True, False):
            config = replace(_make_config(robot),
                             release_until_ungrasped=release_until_ungrasped)
            for anchored in (True, False):
                opt = create_place_skill("Place", [_ROBOT_TYPE],
                                         config,
                                         retreat_from_release_point=anchored)
                retreats = [
                    ph for ph in _phases_of(opt) if ph.name == "Retreat"
                ]
                assert len(retreats) == 1
                assert retreats[0].freeze_target == anchored
                assert retreats[0].relax_orientation_at_joint_limits == \
                    anchored

    def test_held_offset_turns_with_the_gripper(self, robot_scene):
        """The drop target, evaluated before the gripper turns, uses the offset
        the held object will have at the target yaw."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        held_type = Type("held", ["x", "y", "z", "is_held"])
        robot_obj, held = _make_robot_obj(), Object("held0", held_type)
        config = _make_config(robot)
        opt = create_place_skill("Place", [_ROBOT_TYPE],
                                 config,
                                 compensate_held_offset=True)
        # The home gripper points down at yaw -pi; the held object hangs
        # 8 cm behind the end effector along world x.
        state = _make_home_state(robot_obj, robot)
        ee = (state.get(robot_obj,
                        "x"), state.get(robot_obj,
                                        "y"), state.get(robot_obj, "z"))
        state = _make_home_state(robot_obj,
                                 robot,
                                 obj=held,
                                 obj_xyz=(ee[0] - 0.08, ee[1], ee[2] - 0.03,
                                          1.0))
        drop = _phases_of(opt)[0]
        assert drop.name == "MoveToDrop"
        # A quarter turn to yaw -pi/2 carries the offset from +x to +y.
        params = np.array([0.75, 1.35, 0.55, -np.pi / 2], dtype=np.float32)
        _, target, _ = drop.target_fn(state, [robot_obj], params, config)
        assert np.allclose(target.position[:2], (0.75, 1.35 + 0.08), atol=1e-3)
        # No turn, no rotation.
        params = np.array([0.75, 1.35, 0.55, -np.pi], dtype=np.float32)
        _, target, _ = drop.target_fn(state, [robot_obj], params, config)
        assert np.allclose(target.position[:2], (0.75 + 0.08, 1.35), atol=1e-3)


# ===========================================================================
# 10. create_push_skill — structure
# ===========================================================================


class TestCreatePushSkill:
    """TestCreatePushSkill class."""

    @staticmethod
    def _make_push_config(robot):
        # robot_home_pos is required for create_push_skill
        return SkillConfig(
            robot=robot,
            open_fingers_joint=robot.open_fingers,
            closed_fingers_joint=robot.closed_fingers,
            fingers_state_to_joint=_fingers_state_to_joint,
            robot_home_pos=_EE_HOME,
            transport_z=0.8,
        )

    def _make_push(self, robot):
        """Make push."""
        config = self._make_push_config(robot)
        return create_push_skill(
            name="Push",
            types=[_ROBOT_TYPE, _OBJ_TYPE],
            config=config,
            get_target_pose_fn=lambda s, o, p_, c: (1.35, 0.75, 0.4, 0.0),
        )

    def test_returns_parameterized_option(self, robot_scene):
        """Test returns parameterized option."""
        _, robot = robot_scene
        opt = self._make_push(robot)
        assert isinstance(opt, ParameterizedOption)
        assert opt.name == "Push"

    def test_push_policy_close_fingers_returns_valid_action(self, robot_scene):
        """First call lands in CloseFingers phase -> action within bounds."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123})
        robot_obj = _make_robot_obj()
        obj = _make_obj()
        opt = self._make_push(robot)
        # Push params: (approach_distance, contact_z_offset)
        grounded = opt.ground([robot_obj, obj],
                              np.array([0.05, 0.02], dtype=np.float32))
        state = _build_state(robot_obj,
                             robot,
                             *_EE_HOME,
                             finger_state=_OPEN_STATE,
                             obj=obj,
                             obj_xyz=(1.35, 0.75, 0.4))
        grounded.initiable(state)
        action = grounded.policy(state)
        assert isinstance(action, Action)
        assert robot.action_space.contains(action.arr)

    def test_ee_yaw_offset_comes_from_the_robot(self, robot_scene):
        """With no config override, the hand decides the push orientation."""
        _, robot = robot_scene
        utils.reset_config({"seed": 123, "skill_push_ee_yaw_offset": None})
        config = self._make_push_config(robot)
        # The fetch pushes with the 0.0 default.
        assert resolve_ee_yaw_offset(config) == robot.push_ee_yaw_offset == 0.0

    def test_ee_yaw_offset_config_override_wins(self, robot_scene):
        """Setting the flag forces one offset regardless of the robot."""
        _, robot = robot_scene
        utils.reset_config({
            "seed": 123,
            "skill_push_ee_yaw_offset": np.pi / 2
        })
        config = self._make_push_config(robot)
        assert resolve_ee_yaw_offset(config) == pytest.approx(np.pi / 2)
        assert robot.push_ee_yaw_offset == 0.0
        utils.reset_config({"seed": 123})

    def test_contact_phases_never_motion_planned(self, robot_scene):
        """Waypoint_2 (stroke) and Waypoint_3 (retreat) step IK straight at the
        target even when the config turns motion planning on.

        A collision-free planner asked for a goal pose inside the pushed
        object either fails or detours around it and strikes it from the
        wrong side, so only the free-space phases may follow the config.
        """
        _, robot = robot_scene
        utils.reset_config({
            "seed": 123,
            "skill_phase_use_motion_planning": True,
        })
        opt = self._make_push(robot)
        skill = opt.policy.__self__
        phases = {ph.name: ph for ph in skill._phases}  # pylint: disable=protected-access
        assert phases["Waypoint_0"].use_motion_planning
        assert phases["Waypoint_1"].use_motion_planning
        assert not phases["Waypoint_2"].use_motion_planning
        assert not phases["Waypoint_3"].use_motion_planning
        utils.reset_config({"seed": 123})


def test_fmt_option_params():
    """Params render compactly for failure messages, including empty."""
    assert _fmt_option_params(np.zeros(0, dtype=np.float32)) == "[]"
    assert _fmt_option_params(np.array([0.05, 0.02],
                                       dtype=np.float32)) == "[0.05, 0.02]"


class TestIkStallAbort:
    """Incremental-IK stall detection (_check_ik_stall)."""

    def _make_skill_and_phase(self, robot, target_pos):
        config = _make_config(robot)
        robot_obj = _make_robot_obj()

        def target_fn(state, _objects, _params, _cfg):
            x = state.get(robot_obj, "x")
            y = state.get(robot_obj, "y")
            z = state.get(robot_obj, "z")
            orn = p.getQuaternionFromEuler([0, np.pi / 2, -np.pi])
            return Pose((x, y, z), orn), Pose(target_pos, orn), "open"

        phase = Phase(
            name="Waypoint",
            action_type=PhaseAction.MOVE_TO_POSE,
            target_fn=target_fn,
            use_motion_planning=True,
            expect_contact=True,
        )
        skill = PhaseSkill("Push", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase])
        return skill, phase, robot_obj

    def test_stall_raises_after_window(self, robot_scene):
        """No end-effector progress for a full window aborts the option."""
        _, robot = robot_scene
        target = (_EE_HOME[0] + 0.5, _EE_HOME[1], _EE_HOME[2])
        skill, phase, robot_obj = self._make_skill_and_phase(robot, target)
        state = _build_state(robot_obj, robot, *_EE_HOME)
        memory: dict = {}
        params = np.zeros(0, dtype=np.float32)
        # First call initializes the best distance; the next window-1
        # no-progress calls only count up.
        for _ in range(PhaseSkill._ik_stall_window):  # pylint: disable=protected-access
            skill._check_ik_stall(phase, state, memory, [robot_obj], params)  # pylint: disable=protected-access
        with pytest.raises(utils.OptionExecutionFailure) as e:
            skill._check_ik_stall(phase, state, memory, [robot_obj], params)  # pylint: disable=protected-access
        assert "incremental-IK stalled" in str(e.value)
        # The message names the phase target and echoes the option params
        # (the agent's only channel for diagnosing which values failed).
        assert "m from the target (" in str(e.value)
        assert "commanded by params []" in str(e.value)

    def test_progress_resets_counter(self, robot_scene):
        """Steady progress toward the target never trips the abort."""
        _, robot = robot_scene
        target = (_EE_HOME[0] + 0.5, _EE_HOME[1], _EE_HOME[2])
        skill, phase, robot_obj = self._make_skill_and_phase(robot, target)
        memory: dict = {}
        params = np.zeros(0, dtype=np.float32)
        # 5 mm of progress per step (> _ik_stall_min_progress) for three
        # windows' worth of steps: no abort.
        for i in range(3 * PhaseSkill._ik_stall_window):  # pylint: disable=protected-access
            state = _build_state(robot_obj, robot, _EE_HOME[0] + 0.005 * i,
                                 _EE_HOME[1], _EE_HOME[2])
            skill._check_ik_stall(phase, state, memory, [robot_obj], params)  # pylint: disable=protected-access

    def test_stall_with_passing_verify_completes_phase(self, robot_scene,
                                                       caplog):
        """A stall on a phase whose own verification already holds is accepted
        as arrival: the phase terminates instead of aborting.

        Regression for the 2026-09-02 bridge seed3 cycle-2 eval: lifting
        the welded 3-span row settled the end effector 10.0-10.4 mm from
        the lift target against the 10 mm terminal tolerance - the object
        risen well past the lift-verify bar - and the abort turned a
        sub-millimeter sag residual into episode death.
        """
        _, robot = robot_scene
        target = (_EE_HOME[0] + 0.5, _EE_HOME[1], _EE_HOME[2])
        skill, phase, robot_obj = self._make_skill_and_phase(robot, target)
        object.__setattr__(phase, "verify_fn",
                           lambda state, objs, params, cfg: True)
        state = _build_state(robot_obj, robot, *_EE_HOME)
        memory: dict = {}
        params = np.zeros(0, dtype=np.float32)
        for _ in range(PhaseSkill._ik_stall_window):  # pylint: disable=protected-access
            skill._check_ik_stall(phase, state, memory, [robot_obj], params)  # pylint: disable=protected-access
        assert not skill._phase_is_terminal(  # pylint: disable=protected-access
            phase, state, memory, [robot_obj], params)
        with caplog.at_level("WARNING"):
            # Window expiry: no raise, the phase completes.
            skill._check_ik_stall(phase, state, memory, [robot_obj], params)  # pylint: disable=protected-access
        assert skill._phase_is_terminal(  # pylint: disable=protected-access
            phase, state, memory, [robot_obj], params)
        assert any("verification already passes" in r.getMessage()
                   for r in caplog.records)

    def test_stall_with_failing_verify_still_aborts(self, robot_scene):
        """A failing verification keeps the honest stall abort."""
        _, robot = robot_scene
        target = (_EE_HOME[0] + 0.5, _EE_HOME[1], _EE_HOME[2])
        skill, phase, robot_obj = self._make_skill_and_phase(robot, target)
        object.__setattr__(phase, "verify_fn",
                           lambda state, objs, params, cfg: False)
        state = _build_state(robot_obj, robot, *_EE_HOME)
        memory: dict = {}
        params = np.zeros(0, dtype=np.float32)
        for _ in range(PhaseSkill._ik_stall_window):  # pylint: disable=protected-access
            skill._check_ik_stall(phase, state, memory, [robot_obj], params)  # pylint: disable=protected-access
        with pytest.raises(utils.OptionExecutionFailure):
            skill._check_ik_stall(phase, state, memory, [robot_obj], params)  # pylint: disable=protected-access


class TestHeldContactLiftoff:
    """A retreat-type phase refused by BiRRT for a held-object START contact
    lifts off with incremental IK instead of aborting."""

    def _make(self, robot, diagnostics, allow_shallow, target_dz=0.05):
        config = _make_config(robot)
        # Any non-None simulator selects the simulator planning branch;
        # the planner itself is stubbed below.
        object.__setattr__(config, "simulator", object())
        robot_obj = _make_robot_obj()
        home_orn = p.getQuaternionFromEuler([0, np.pi / 2, -np.pi])

        def target_fn(state, _objects, _params, _cfg):
            x = state.get(robot_obj, "x")
            y = state.get(robot_obj, "y")
            z = state.get(robot_obj, "z")
            return (Pose((x, y, z),
                         home_orn), Pose((x, y, z + target_dz),
                                         home_orn), "hold")

        phase = Phase(
            name="Retreat",
            action_type=PhaseAction.MOVE_TO_POSE,
            target_fn=target_fn,
            use_motion_planning=True,
            allow_shallow_held_object_contacts=allow_shallow,
        )
        skill = PhaseSkill("Dab", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                           [phase])

        def _refuse(*_args, **_kwargs):
            # A planner refusal: no trajectory, diagnostics recorded.
            skill._last_plan_diagnostics = list(diagnostics)  # pylint: disable=protected-access

        # setattr, not a plain assignment: astroid would otherwise infer
        # the real method as None-returning across files and flag its
        # callers in base.py (assignment-from-none).
        setattr(skill, "_plan_with_simulator", _refuse)
        return skill, phase, robot_obj

    def test_held_object_start_contact_lifts_off(self, robot_scene, caplog):
        """Held-object start contact on an upward retreat: incremental-IK
        fallback, no raise, a warning naming the contact."""
        _, robot = robot_scene
        skill, phase, robot_obj = self._make(
            robot, ["START: held object within -0.0065 m of span1"], True)
        state = _build_state(robot_obj, robot, *_EE_HOME)
        memory: dict = {}
        params = np.zeros(0, dtype=np.float32)
        with caplog.at_level("WARNING"):
            action = skill._execute_move_birrt(  # pylint: disable=protected-access
                phase, state, memory, [robot_obj], params)
        assert isinstance(action, Action)
        assert memory[_BIRRT_TRAJ_KEY.format(id(phase))] is None
        assert any("lifting off" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize(
        "diagnostics, allow_shallow, target_dz",
        [
            (["START: held object within -0.0065 m of span1"], False, 0.05),
            (["START: robot within -0.0040 m of span1"], True, 0.05),
            (["GOAL: held object within -0.0065 m of span1"], True, 0.05),
            ([
                "START: held object within -0.0065 m of span1",
                "GOAL: robot within -0.0099 m of span1"
            ], True, 0.05),
            # A descend (target below the end effector) moves INTO the
            # contact: a place descend carries the shallow-contact flag too
            # (bridge seed3 2026-09-02: the welded row seated 7-17 mm into
            # the legs), and pressing on is not a lift-off.
            (["START: welded span0 within -0.0075 m of leg0"], True, -0.05),
        ])
    def test_other_refusals_still_abort(self, robot_scene, diagnostics,
                                        allow_shallow, target_dz):
        """Robot-body contact, goal contact, a downward target, or a phase that
        does not tolerate held contact keep the honest planner refusal."""
        _, robot = robot_scene
        skill, phase, robot_obj = self._make(robot, diagnostics, allow_shallow,
                                             target_dz)
        state = _build_state(robot_obj, robot, *_EE_HOME)
        with pytest.raises(utils.OptionExecutionFailure, match="BiRRT"):
            skill._execute_move_birrt(  # pylint: disable=protected-access
                phase, state, {}, [robot_obj], np.zeros(0, dtype=np.float32))


# ---------------------------------------------------------------------------
# PhaseSkill._solve_goal_ik_candidates acceptance logic
# ---------------------------------------------------------------------------


class _FakeGoalIkRobot:
    """Scripted stand-in for the planning robot in goal-IK tests.

    The unvalidated one-shot IK returns an in-limits branch whose true
    forward kinematics misses the target by ``one_shot_error_m`` meters;
    validated IK returns a branch that hits the target exactly.
    """

    joint_lower_limits = [-3.0] * 7
    joint_upper_limits = [3.0] * 7
    initial_joint_positions = [0.0] * 7
    # Accepted candidates get their finger entries pinned to the current
    # finger positions (IK leaves fingers wherever the seed put them).
    left_finger_joint_idx = 5
    right_finger_joint_idx = 6

    def __init__(self, target_pose: Pose, one_shot_error_m: float) -> None:
        self._target = target_pose
        self._one_shot_error_m = one_shot_error_m
        self.validated_calls = 0

    def set_joints(self, joints):
        """No-op; the fake tracks nothing."""

    def inverse_kinematics(self, target_pose, validate, set_joints=True):
        """Scripted joints; validated calls get the good solution."""
        del target_pose, set_joints  # scripted result
        if validate:
            self.validated_calls += 1
            return [0.1] * 7
        return [0.2] * 7

    def forward_kinematics(self, joints):
        """Good joints hit the target; others land short by the error."""
        x, y, z = self._target.position
        if joints == [0.1] * 7:
            return Pose((x, y, z))
        return Pose((x, y, z - self._one_shot_error_m))


# Seed count inside _solve_goal_ik_candidates: current joints, home,
# then the random restarts. Every seed is tried (branch collection).
_GOAL_IK_NUM_SEEDS = 2 + PhaseSkill._goal_ik_num_restarts  # pylint: disable=protected-access


class TestSolveGoalIkCandidates:
    """Every accepted goal config must hit the pose under FK, and all distinct
    pose-accurate branches are collected (deduplicated)."""

    def _make_skill(self, robot) -> PhaseSkill:
        config = _make_config(robot)
        phase = Phase(
            name="MoveToDrop",
            action_type=PhaseAction.MOVE_TO_POSE,
            target_fn=lambda *args: None,
            use_motion_planning=True,
        )
        return PhaseSkill("Place", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                          [phase])

    def test_inaccurate_one_shot_escalates_to_validated(self, robot_scene):
        """An in-limits one-shot whose FK misses by centimeters must be
        rejected and the same seed re-solved with validated IK.

        Regression test for run_20260716_133656: with
        ``pybullet_ik_validate False`` a 5.7 cm one-shot residual used
        to be accepted without any FK check, so BiRRT's goal collision
        check placed the carried domino inside the table and refused a
        valid Place.
        """
        _, robot = robot_scene
        skill = self._make_skill(robot)
        target = Pose((0.77, 1.34, 0.55))
        fake = _FakeGoalIkRobot(target, one_shot_error_m=0.057)
        result = skill._solve_goal_ik_candidates(  # pylint: disable=protected-access
            fake,
            target, [0.5] * 7,
            validate=False)
        # The validated branch is the only accurate one; every seed
        # escalates to it and dedup collapses them to one candidate
        # (fingers pinned to the current joints).
        assert result == [[0.1] * 5 + [0.5] * 2]
        assert fake.validated_calls == _GOAL_IK_NUM_SEEDS

    def test_accurate_one_shot_keeps_fast_path(self, robot_scene):
        """A one-shot within tolerance is accepted with no validated IK."""
        _, robot = robot_scene
        skill = self._make_skill(robot)
        target = Pose((0.77, 1.34, 0.55))
        fake = _FakeGoalIkRobot(target, one_shot_error_m=0.002)
        result = skill._solve_goal_ik_candidates(  # pylint: disable=protected-access
            fake,
            target, [0.5] * 7,
            validate=False)
        assert result == [[0.2] * 5 + [0.5] * 2]
        assert fake.validated_calls == 0

    def test_distinct_branches_are_all_collected(self, robot_scene):
        """Pose-equivalent but distinct arm branches must ALL be returned, in
        seed order, so the motion planner can pick the first collision-free one
        (branches are not collision-equivalent: one grasp branch swept a link 6
        cm through a neighboring leg while another cleared it)."""
        _, robot = robot_scene
        skill = self._make_skill(robot)
        target = Pose((0.77, 1.34, 0.55))
        fake = _FakeGoalIkRobot(target, one_shot_error_m=0.0)
        branches = [[0.1 * (i % 3)] * 7 for i in range(_GOAL_IK_NUM_SEEDS)]
        fake.inverse_kinematics = (  # type: ignore
            lambda *a, _it=iter(branches), **k: next(_it))
        fake.forward_kinematics = (  # type: ignore
            lambda joints: Pose(target.position))
        result = skill._solve_goal_ik_candidates(  # pylint: disable=protected-access
            fake,
            target, [0.5] * 7,
            validate=False)
        assert result == [
            [0.0] * 5 + [0.5] * 2,
            [0.1] * 5 + [0.5] * 2,
            [0.2] * 5 + [0.5] * 2,
        ]

    def test_all_branches_inaccurate_raises(self, robot_scene):
        """When no branch hits the pose, goal IK raises instead of handing
        BiRRT a wrong goal configuration."""
        _, robot = robot_scene
        skill = self._make_skill(robot)
        target = Pose((0.77, 1.34, 0.55))
        fake = _FakeGoalIkRobot(target, one_shot_error_m=0.057)
        fake.forward_kinematics = lambda joints: Pose(  # type: ignore
            (target.position[0], target.position[1], target.position[2] - 0.057
             ))
        with pytest.raises(InverseKinematicsError):
            skill._solve_goal_ik_candidates(  # pylint: disable=protected-access
                fake,
                target, [0.5] * 7,
                validate=False)

    def test_escalated_restarts_extend_the_branch_set(self, robot_scene):
        """More restarts only ever ADD branches, in the same order.

        When every branch of the normal solve puts the goal
        configuration in collision, ``_plan_with_simulator`` re-solves
        with ``_goal_ik_escalated_num_restarts``. That is only worth
        doing if the escalated solve is a superset of the normal one:
        the deterministic seed prefix is unchanged, so a branch that
        already failed is not re-planned, and only genuinely new
        configurations are tried.
        """
        _, robot = robot_scene
        skill = self._make_skill(robot)
        target = Pose((0.77, 1.34, 0.55))
        escalated_restarts = PhaseSkill._goal_ik_escalated_num_restarts  # pylint: disable=protected-access

        def _make_fake():
            fake = _FakeGoalIkRobot(target, one_shot_error_m=0.0)
            branches = [[0.01 * i] * 7 for i in range(2 + escalated_restarts)]
            fake.inverse_kinematics = (  # type: ignore
                lambda *a, _it=iter(branches), **k: next(_it))
            fake.forward_kinematics = (  # type: ignore
                lambda joints: Pose(target.position))
            return fake

        default = skill._solve_goal_ik_candidates(  # pylint: disable=protected-access
            _make_fake(),
            target, [0.5] * 7,
            validate=True)
        escalated = skill._solve_goal_ik_candidates(  # pylint: disable=protected-access
            _make_fake(),
            target, [0.5] * 7,
            validate=True,
            num_restarts=escalated_restarts)
        assert len(default) == _GOAL_IK_NUM_SEEDS
        assert len(escalated) == 2 + escalated_restarts
        # The two priority seeds still lead, and every branch the normal
        # solve found is still offered; the restart-derived ones are
        # ordered by proximity to the current configuration, so a wider
        # pool cannot push a NEARER branch behind a contorted one.
        assert escalated[:2] == default[:2]
        assert all(cand in escalated for cand in default)
        current = [0.5] * 7
        spread = [
            max(abs(a - b) for a, b in zip(cand, current))
            for cand in escalated[2:]
        ]
        assert spread == sorted(spread)


class TestCollisionDiagnosticsLogging:
    """The diagnostics can be computed quietly, before the failure is known to
    be final."""

    def _make_skill(self, robot) -> PhaseSkill:
        config = _make_config(robot)
        phase = Phase(
            name="MoveToGrasp",
            action_type=PhaseAction.MOVE_TO_POSE,
            target_fn=lambda *args: None,
            use_motion_planning=True,
        )
        return PhaseSkill("Pick", [_ROBOT_TYPE], Box(0, 1, (0, )), config,
                          [phase])

    def test_log_errors_false_reports_without_logging(self, robot_scene,
                                                      caplog):
        """``log_errors=False`` returns the same strings but logs nothing.

        ``_plan_with_simulator`` inspects the diagnostics to decide
        whether to escalate the goal-IK branch search; escalating can
        turn the failure into a success, so the ERROR lines must not be
        emitted until the failure is final.
        """
        physics_client_id, robot = robot_scene
        skill = self._make_skill(robot)
        robot.reset_state(
            tuple(_EE_HOME) + tuple(_get_ee_home_pose().orientation) +
            (robot.open_fingers, ))
        joints = robot.get_joints()
        # A block straddling the gripper guarantees START contacts.
        block_id = create_pybullet_block(color=(1.0, 0.0, 0.0, 1.0),
                                         half_extents=(0.05, 0.05, 0.05),
                                         mass=0,
                                         friction=1,
                                         orientation=[0., 0., 0., 1.],
                                         physics_client_id=physics_client_id)
        p.resetBasePositionAndOrientation(block_id,
                                          _EE_HOME, [0., 0., 0., 1.],
                                          physicsClientId=physics_client_id)
        try:
            with caplog.at_level(logging.ERROR):
                quiet = skill._log_collision_diagnostics(  # pylint: disable=protected-access
                    robot,
                    physics_client_id,
                    joints,
                    joints, {block_id},
                    None,
                    None,
                    "MoveToGrasp",
                    log_errors=False)
                assert quiet
                assert not caplog.records
                loud = skill._log_collision_diagnostics(  # pylint: disable=protected-access
                    robot, physics_client_id, joints, joints, {block_id}, None,
                    None, "MoveToGrasp")
            assert loud == quiet
            assert len(caplog.records) == len(loud)
        finally:
            p.removeBody(block_id, physicsClientId=physics_client_id)
