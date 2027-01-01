"""Tests for the RGB-D observation channel (predicators/rgbd)."""
# pylint: disable=protected-access
import os
import pickle
from typing import Any, Dict, List

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.agent_sdk import play_prompts
from predicators.agent_sdk.sandbox_setup import trajectories_path
from predicators.approaches import create_approach
from predicators.envs import create_new_env
from predicators.ground_truth_models import get_gt_options
from predicators.observation_noise import ObservationNoise
from predicators.rgbd import rgbd_tools
from predicators.rgbd.channel import MASK_FEATURE, ROBOT_ID, Camera, \
    RGBDChannel, check_supported, look, masked_type, masked_types, \
    tracked_type
from predicators.run.continual import ContinualRun
from predicators.run.level_players import create_level_player
from predicators.structs import Dataset, Type
from tests.approaches.test_agent_continual_direct_approach import _call, \
    _config, _result

_SMALL = {
    "continual_rgbd_observation": True,
    "continual_rgbd_num_cameras": 3,
    "continual_rgbd_width": 320,
    "continual_rgbd_height": 240,
}


def _domino(tmp_path: Any, **overrides: Any) -> Any:
    _config(
        tmp_path, **{
            "env": "pybullet_domino",
            "skill_library": "general",
            "agent_sim_learn_kept_predicates_names": [],
            **_SMALL,
            **overrides
        })
    return create_new_env("pybullet_domino", do_cache=False, use_gui=False)


def _box_surface(rotation: np.ndarray, center: np.ndarray,
                 size: np.ndarray) -> np.ndarray:
    """Points on the top and two sides of a box."""
    rng = np.random.default_rng(0)
    parts = []
    for axis in range(3):
        local = rng.uniform(-0.5, 0.5, size=(400, 3))
        local[:, axis] = 0.5
        parts.append(local * size)
    return np.concatenate(parts) @ rotation.T + center


def test_fit_box_recovers_a_box() -> None:
    """Three visible faces fix the pose and the size."""
    angle = 0.4
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]])
    center = np.array([0.7, 1.3, 0.5])
    size = np.array([0.07, 0.015, 0.15])
    fit = rgbd_tools.fit_box(_box_surface(rotation, center, size))
    assert fit is not None
    assert np.allclose(fit.center, center, atol=2e-3)
    assert np.allclose(np.sort(fit.size), np.sort(size), atol=3e-3)
    assert rgbd_tools.fit_box(np.zeros((5, 3))) is None


def test_view_holds_mask_ids_and_the_robot_only(tmp_path: Any) -> None:
    """No object feature and no simulator fact about an object is left."""
    env = _domino(tmp_path)
    state = env.reset("test", 0)
    view = RGBDChannel(env).view(state)
    objects = [o for o in view if o.type.name != "robot"]
    assert objects
    for obj in objects:
        assert list(obj.type.feature_names) == [MASK_FEATURE]
    ids = [int(view.get(o, MASK_FEATURE)) for o in objects]
    assert len(set(ids)) == len(ids) and min(ids) > ROBOT_ID
    robot = next(o for o in view if o.type.name == "robot")
    true_robot = next(o for o in state if o.type.name == "robot")
    assert np.array_equal(view[robot], state[true_robot])
    readings: Any = view.simulator_state
    assert "joint_positions" in readings
    assert set(readings) <= {"joint_positions", "base_pose", "wrist_wrench"}


@pytest.mark.parametrize("env_name,names", [
    ("pybullet_domino", ["table"]),
    ("pybullet_balloons", ["table", "ceiling"]),
    ("pybullet_fan", ["table"]),
    ("pybullet_boil", ["table"]),
    ("pybullet_bridge", ["table"]),
])
def test_fixed_parts_join_the_agents_list(tmp_path: Any, env_name: str,
                                          names: List[str]) -> None:
    """A named fixed part is an object of the agent's view alone: with a mask
    id after the others', and pixels where it stands."""
    env = _domino(tmp_path, env=env_name, continual_rgbd_depth_noise=0.0)
    if env_name != "pybullet_domino":
        env = create_new_env(env_name, do_cache=False, use_gui=False)
    state = env.reset("test", 0)
    channel = RGBDChannel(env)
    before = channel.mask_ids(state)
    assert not set(names) & {o.name for o in channel.view(state)}
    assert not set(names) & {t.name for t in masked_types(env.types)}
    utils.update_config({"continual_rgbd_fixed_objects": names})
    ids = channel.mask_ids(state)
    assert ids == {
        **before,
        **{n: max(before.values()) + 1 + i
           for i, n in enumerate(names)}
    }
    view = channel.view(state)
    for name in names:
        obj = next(o for o in view if o.name == name)
        assert obj.type.name == name and obj.type in masked_types(env.types)
        assert list(obj.type.feature_names) == [MASK_FEATURE]
        noise = ObservationNoise(position=0.1, orientation=0.1)
        assert noise.feature_sigma(tracked_type(obj.type), "x") == 0.0
    assert not set(names) & {o.name for o in state}
    path = os.path.join(str(tmp_path), "frame.npz")
    np.savez(path, **channel.capture(state, np.random.default_rng(0)))
    views = rgbd_tools.load_frame(path)
    points = rgbd_tools.object_points(views, ids["table"])
    assert len(points) > 1000
    # Its top is its highest and largest face.
    assert abs(points[:, 2].max() - 0.4) < 0.01
    if "ceiling" in names:
        assert rgbd_tools.object_points(views, ids["ceiling"])[:, 2].min() > 1


@pytest.mark.parametrize("yaw,pitch,roll,width,height,fov",
                         [(30, -40, 0, 320, 240, 60),
                          (120, -25, 0, 320, 240, 45),
                          (200, -60, 25, 240, 240, 70)])
def test_points_lie_on_the_faces_they_show(yaw: float, pitch: float,
                                           roll: float, width: int,
                                           height: int, fov: float) -> None:
    """The intrinsics place each pixel on the ray its depth was taken along:

    with exact depth, the points of a box lie on its faces to a
    hundredth of a millimetre, in rows and in columns.
    """
    half = np.array([0.3, 0.25, 0.2])
    center = np.array([0.0, 0.0, 0.2])
    client = p.connect(p.DIRECT)
    try:
        shape = p.createCollisionShape(p.GEOM_BOX,
                                       halfExtents=half.tolist(),
                                       physicsClientId=client)
        looks = p.createVisualShape(p.GEOM_BOX,
                                    halfExtents=half.tolist(),
                                    physicsClientId=client)
        box = p.createMultiBody(0,
                                shape,
                                looks,
                                center.tolist(),
                                physicsClientId=client)
        cam = Camera(
            "camera0",
            tuple(
                p.computeViewMatrixFromYawPitchRoll([0.0, 0.0, 0.3], 1.3, yaw,
                                                    pitch, roll, 2)), fov,
            width, height)
        colour, depth, body = look(cam, client)
    finally:
        p.disconnect(client)
    view = rgbd_tools.View("camera0", colour, depth, (body == box).astype(int),
                           cam.intrinsics, cam.camera_to_world)
    outside = np.abs(view.points(1) - center) - half
    face = np.argmax(outside, axis=1)
    # Leave out the points near an edge, where the nearest face is not the
    # one the pixel shows.
    others = np.sort(outside, axis=1)[:, 1]
    inner = others < -0.03
    seen = set(face[inner].tolist())
    assert len(seen) == 3, seen
    distance = outside[np.arange(len(face)), face][inner]
    assert np.max(np.abs(distance)) < 1e-5


def test_masked_points_lie_on_the_objects(tmp_path: Any) -> None:
    """With no depth noise, the points of a mask give the true position."""
    env = _domino(tmp_path,
                  continual_rgbd_depth_noise=0.0,
                  continual_rgbd_edge_dropout=0.0)
    state = env.reset("test", 0)
    channel = RGBDChannel(env)
    arrays = channel.capture(state, np.random.default_rng(0))
    path = os.path.join(str(tmp_path), "frame.npz")
    np.savez_compressed(path, **arrays)
    views = rgbd_tools.load_frame(path)
    assert [v.camera
            for v in views] == ["camera0", "camera1", "camera2", "wrist"]
    ids = channel.mask_ids(state)
    dominoes = [o for o in state if o.type.name == "domino"]
    assert dominoes
    for obj in dominoes:
        fit = rgbd_tools.fit_box(rgbd_tools.object_points(
            views, ids[obj.name]))
        assert fit is not None
        true = np.array([state.get(obj, f) for f in ("x", "y", "z")])
        assert np.linalg.norm(fit.center - true) < 5e-3, obj


def test_wrist_camera_moves_with_the_hand_and_can_be_left_out(
        tmp_path: Any) -> None:
    """Its pose follows the arm, its points agree with the world, and its own
    flag removes it."""
    env = _domino(tmp_path,
                  continual_rgbd_depth_noise=0.0,
                  continual_rgbd_edge_dropout=0.0)
    env.reset("test", 0)
    channel = RGBDChannel(env)
    before = channel.cameras()
    robot = env._pybullet_robot
    joints = list(robot.get_joints())
    joints[0] += 0.3
    robot.set_joints(joints)
    after = channel.cameras()
    assert before[:3] == after[:3]
    moved = after[3].camera_to_world[:3, 3] - before[3].camera_to_world[:3, 3]
    assert np.linalg.norm(moved) > 0.05
    utils.update_config({"continual_rgbd_wrist_camera": False})
    assert [c.name for c in channel.cameras()] == \
        ["camera0", "camera1", "camera2"]


def test_wrist_points_agree_with_the_fixed_cameras(tmp_path: Any) -> None:
    """The wrist camera sees the scene, and its points lie on the same
    objects."""
    env = _domino(tmp_path,
                  continual_rgbd_depth_noise=0.0,
                  continual_rgbd_edge_dropout=0.0)
    state = env.reset("test", 0)
    channel = RGBDChannel(env)
    path = os.path.join(str(tmp_path), "frame.npz")
    np.savez_compressed(path, **channel.capture(state,
                                                np.random.default_rng(0)))
    views = rgbd_tools.load_frame(path)
    ids = channel.mask_ids(state)
    seen = 0
    for obj in (o for o in state if o.type.name == "domino"):
        wrist = views[3].points(ids[obj.name])
        fit = rgbd_tools.fit_box(
            rgbd_tools.object_points(views[:3], ids[obj.name]))
        if len(wrist) < 30:
            continue
        assert fit is not None
        seen += 1
        local = np.abs((wrist - fit.center) @ fit.rotation) - fit.size / 2
        assert np.median(local.max(axis=1)) < 4e-3
        assert np.percentile(local.max(axis=1), 95) < 8e-3
    assert seen > 0


def test_unsupported_runs_are_refused(tmp_path: Any) -> None:
    """Arms that read features or assets do not start."""
    _config(tmp_path, **_SMALL)
    check_supported("agent_continual_direct", [])
    with pytest.raises(ValueError, match="supports .* only"):
        check_supported("agent_continual_program_world_model", [])
    utils.update_config({"continual_exact_first_observation": True})
    with pytest.raises(ValueError, match="exact_first_observation"):
        check_supported("agent_continual_direct", [])
    utils.update_config({"continual_exact_first_observation": False})
    utils.update_config({"continual_provide_scene_package": True})
    with pytest.raises(ValueError, match="no object assets"):
        check_supported("agent_continual_direct", [])


def test_feature_noise_is_off_with_the_channel(tmp_path: Any) -> None:
    """The depth images carry the noise, and robot types keep features."""
    _config(tmp_path, continual_obs_noise_position=0.01)
    assert ObservationNoise.from_cfg().enabled
    utils.update_config({"continual_rgbd_observation": True})
    assert not ObservationNoise.from_cfg().enabled
    robot = Type("robot", ["x", "fingers"])
    assert masked_type(robot) is robot


def test_direct_agent_plays_from_frames(tmp_path: Any) -> None:
    """A scripted agent reads frames and mask ids, and its data holds no object
    feature."""
    env = _domino(tmp_path,
                  continual_render=True,
                  continual_rgbd_frame_stride=3,
                  continual_provide_reward_model=True)
    options = get_gt_options(env.get_name())
    approach: Any = create_approach("agent_continual_direct", env.predicates,
                                    options, env.types, env.action_space,
                                    [t.task for t in env.get_train_tasks()])
    messages: List[str] = []

    def fake_query(message: str, **_kwargs: Any) -> List[Dict[str, Any]]:
        messages.append(message)
        ctx = approach._tool_context
        assert "evaluate_trajectory" not in [
            t.name for t in ctx.extra_mcp_tools
        ]
        frames = os.path.join(ctx.sandbox_dir, "rgbd")
        assert os.listdir(frames) == ["L01_e000_s00000.npz"]
        out = _call(approach,
                    "skills_execute_plan",
                    plan="Wait(robot:robot)[7]")
        assert "[rgbd] ./rgbd/L01_e000_s00007.npz" in out, out
        assert sorted(os.listdir(frames)) == [
            f"L01_e000_s{k:05d}.npz" for k in (0, 3, 6, 7)
        ]
        views = rgbd_tools.load_frame(
            os.path.join(frames, "L01_e000_s00007.npz"))
        assert (views[0].mask == ROBOT_ID).any()
        with open(trajectories_path(ctx.sandbox_dir), "rb") as f:
            data = pickle.load(f)
        for state in data[0]["states"]:
            for obj in state:
                assert obj.type.name == "robot" or \
                    list(obj.type.feature_names) == [MASK_FEATURE]
        assert os.path.isfile(
            os.path.join(ctx.sandbox_dir, "reference", "rgbd_tools.py"))
        _call(approach, "give_up", note="enough")
        return _result()

    approach._query_agent_sync = fake_query
    approach.prepare_for_continual(Dataset([]))
    run = ContinualRun(env, approach, create_level_player(env, approach))
    assert run.run().end_reason == "agent_ended"
    assert "domino: [mask_id]" in messages[0]
    assert "[rgbd] ./rgbd/L01_e000_s00000.npz" in messages[0]
    prompt = approach._play_system_prompt()
    assert "rgbd_tools.py" in prompt and "__" not in prompt
    assert "You choose which features to use" in prompt
    assert "Depth noise has a sigma of about 2.7 mm at one metre" in prompt
    assert "  Pixels at the edges of objects often have no reading." in prompt


def test_a_wet_glue_patch_can_carry_its_blocks_mask_id(tmp_path: Any) -> None:
    """The patch of wet glue is a body of its own with no object.

    Its pixels carry no object's id, or with the setting its block's.
    """
    _domino(tmp_path, env="pybullet_bridge", continual_rgbd_depth_noise=0.0)
    env: Any = create_new_env("pybullet_bridge", do_cache=False, use_gui=False)
    state = env.reset("train", 0)
    span = next(o for o in state if o.name == "span0")
    state.set(span, "glue_top", 1.0)
    env._set_state(state)  # pylint: disable=protected-access
    channel = RGBDChannel(env)
    span_id = channel.mask_ids(state)["span0"]

    def _shot() -> Any:
        return channel.capture(state, np.random.default_rng(0))

    off = _shot()
    red, green, blue = (off["rgb"][..., i].astype(int) for i in range(3))
    yellow = (red > 180) & (green > 150) & (blue < 110)
    hole = yellow & (off["mask"] == 0)
    assert hole.sum() > 50
    assert not (yellow & (off["mask"] == span_id)).any()
    utils.update_config({"continual_rgbd_marks_in_masks": True})
    on = _shot()
    assert (on["mask"][hole] == span_id).all()
    # Nothing else changes: not the picture, and no other object's pixels.
    assert (on["rgb"] == off["rgb"]).all()
    changed = on["mask"] != off["mask"]
    assert (off["mask"][changed] == 0).all()
    assert (on["mask"][changed] == span_id).all()


def test_a_glue_patch_can_fade_in_before_the_face_is_wet(
        tmp_path: Any) -> None:
    """A face with a glue value below wet shows nothing, or with the setting a
    fainter patch that carries its block's id and goes when the value does."""
    _domino(tmp_path,
            env="pybullet_bridge",
            continual_rgbd_depth_noise=0.0,
            continual_rgbd_marks_in_masks=True)
    env: Any = create_new_env("pybullet_bridge", do_cache=False, use_gui=False)
    state = env.reset("train", 0)
    span = next(o for o in state if o.name == "span0")
    channel = RGBDChannel(env)
    span_id = channel.mask_ids(state)["span0"]

    def _shot(value: float) -> Any:
        state.set(span, "glue_top", value)
        env._set_state(state)  # pylint: disable=protected-access
        return channel.capture(state, np.random.default_rng(0))

    dry = _shot(0.0)
    assert (_shot(0.2)["rgb"] == dry["rgb"]).all()
    assert (_shot(0.4)["rgb"] == dry["rgb"]).all()
    utils.update_config({"bridge_glue_patch_fades_in": True})
    wet = _shot(1.0)
    patch = np.abs(wet["rgb"].astype(int) -
                   dry["rgb"].astype(int)).sum(axis=-1) > 60
    assert patch.sum() > 50

    def _step_from_dry(shot: Any) -> float:
        diff = shot["rgb"].astype(int) - dry["rgb"].astype(int)
        return float(np.abs(diff).sum(axis=-1)[patch].mean())

    first, second = _shot(0.2), _shot(0.4)
    assert 30 < _step_from_dry(first) < _step_from_dry(second) < \
        _step_from_dry(wet)
    assert (first["mask"][patch] == span_id).all()
    assert (second["mask"][patch] == span_id).all()
    # Without the mask setting the faint patch is no object, as a wet one.
    utils.update_config({"continual_rgbd_marks_in_masks": False})
    assert (_shot(0.4)["mask"][patch] == 0).all()
    assert (_shot(0.4)["rgb"] == second["rgb"]).all()
    # A value that returns to zero takes the patch away again.
    assert (_shot(0.0)["rgb"] == dry["rgb"]).all()


@pytest.mark.parametrize("noise, dropout", [(0.0, 0.0), (0.0, 0.5),
                                            (0.002, 0.0)])
def test_the_prompt_tells_of_the_depth_errors_the_run_has(
        tmp_path: Any, noise: float, dropout: float) -> None:
    """The depth noise and the lost edge readings are each named only when the
    cameras have them."""
    _config(tmp_path,
            **_SMALL,
            continual_rgbd_depth_noise=noise,
            continual_rgbd_edge_dropout=dropout)
    text = play_prompts._depth_noise_lines()
    assert ("Depth noise has a sigma of about 2 mm" in text) == (noise > 0)
    assert ("Depth has no noise" in text) == (noise == 0)
    assert ("Pixels at the edges" in text) == (dropout > 0)
    assert text.startswith("- ") and "__" not in text
