"""The RGB-D observation channel of the continual protocol.

With ``CFG.continual_rgbd_observation`` the agent reads no object
features. Its state names each object that has a body and gives one
feature, ``mask_id``: the number that object's pixels carry in the mask
images. Everything else about an object is in the images. The robot's own
state stays, as it reads its own joints. The masks are the simulator's.

The skills still run on the true state, and the evaluator still judges
it. Neither goes through this module.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import numpy as np
import pybullet as p

from predicators.observation_noise import EXACT_TYPES, SEEN_FEATURE, \
    fixed_objects
from predicators.rgbd import rgbd_tools
from predicators.run.recording import sanitize_state
from predicators.settings import CFG
from predicators.structs import Object, ParameterizedOption, State, Type
from predicators.utils import PyBulletState

MASK_FEATURE = "mask_id"
# What an arm that tracks objects in the frames has per object, beside the
# mask id and any features of its own (predicators/rgbd/perception.py): the
# pose of a frame it chose on the object, and whether the hand holds it.
POSE_FEATURES = ("x", "y", "z", "roll", "pitch", "yaw")
HELD_FEATURE = "is_held"
# The mean colour of an object's pixels on an episode's first frame, 0 to 1
# (continual_rgbd_mean_colour).
_COLOUR_FEATURES = ("mean_red", "mean_green", "mean_blue")
# Mask values with a fixed meaning; objects follow from _FIRST_OBJECT_ID.
NO_OBJECT = 0
ROBOT_ID = 1
_FIRST_OBJECT_ID = 2
_NEAR, _FAR = 0.05, 6.0
# The robot's own readings: the only entries of a simulator state that an
# observation keeps. Welds and body speeds are facts about the objects.
_ROBOT_READINGS = ("joint_positions", "base_pose", "wrist_wrench")
# Where a world keeps the bodies of a fixed part; the first one it has counts.
_FIXED_BODIES = {
    "table": ("_switch_bench_id", "_table_ids", "_table_id"),
    "ceiling": ("_ceiling_id", ),
}
# getCameraImage packs the body id in the low bits of a mask pixel.
_BODY_BITS = (1 << 24) - 1
# The wrist camera in the frame of the gripper link, whose x axis runs along
# the fingers and whose y axis is the way they open. It sits beside the
# wrist, on the side away from the forearm, and looks at a point between and
# just past the fingertips.
_WRIST_EYE = (-0.08, 0.0, -0.09)
_WRIST_TARGET = (0.12, 0.0, 0.0)
_WRIST_UP = (0.0, 0.0, -1.0)
WRIST_CAMERA = "wrist"
# Camera axes: OpenGL looks along -z with y up, the files along +z with y
# down.
_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass(frozen=True)
class Camera:
    """A calibrated camera where it stands now."""
    name: str
    view_matrix: Tuple[float, ...]
    fov: float
    width: int
    height: int

    @property
    def intrinsics(self) -> np.ndarray:
        """The 3 x 3 pinhole matrix, in pixels.

        The centre of pixel (column, row) is the image point (column +
        0.5, row + 0.5). The engine's software renderer takes the depth
        of that pixel along the ray through (column, row + 1) of an
        image centred on the optical axis, so the principal point lies
        half a pixel from the image's centre in each direction.
        """
        focal = 0.5 * self.height / np.tan(np.radians(self.fov) / 2)
        return np.array([[focal, 0.0, self.width / 2 + 0.5],
                         [0.0, focal, self.height / 2 - 0.5], [0.0, 0.0, 1.0]])

    @property
    def camera_to_world(self) -> np.ndarray:
        """The camera's 4 x 4 pose: x right, y down, z forward."""
        # The engine lists the matrix column by column.
        view = np.array(self.view_matrix).reshape(4, 4).T
        return np.linalg.inv(view) @ _FLIP


def camera_of(view: rgbd_tools.View) -> Camera:
    """The camera that took ``view``."""
    height, width = view.depth.shape
    engine = np.linalg.inv(view.camera_to_world @ _FLIP)
    fov = 2 * np.degrees(np.arctan(0.5 * height / view.intrinsics[1, 1]))
    return Camera(view.camera, tuple(engine.T.ravel()), float(fov), width,
                  height)


def masked_type(typ: Type) -> Type:
    """``typ`` as the agent sees it: the robot's own type, or the mask id."""
    if typ.name in EXACT_TYPES:
        return typ
    return Type(typ.name, [MASK_FEATURE])


def masked_types(types: Iterable[Type]) -> Set[Type]:
    """The types the agent reads about."""
    return {masked_type(typ) for typ in (*types, *_fixed_types(types))}


def _fixed_types(types: Iterable[Type]) -> Set[Type]:
    """The types of the fixed parts in the agent's object list, which ``types``
    must not have."""
    names = set(fixed_objects())
    taken = sorted(names & {typ.name for typ in types})
    if taken:
        raise ValueError(f"the world has a type of its own named {taken}")
    return {Type(name, []) for name in names}


def colour_features() -> Tuple[str, ...]:
    """The colour features that the harness measures for each object."""
    return _COLOUR_FEATURES if CFG.continual_rgbd_mean_colour else ()


def tracked_type(typ: Type, own: Sequence[str] = ()) -> Type:
    """``typ`` for an arm that tracks objects: the robot's own type, or the
    pose the arm's perception gives and the arm's ``own`` features."""
    if typ.name in EXACT_TYPES:
        return typ
    seen = (SEEN_FEATURE, ) if CFG.continual_rgbd_history else ()
    return Type(typ.name, [
        *POSE_FEATURES, HELD_FEATURE, MASK_FEATURE, *seen, *colour_features(),
        *own
    ],
                angular_features=("roll", "pitch", "yaw"))


def tracked_types(types: Iterable[Type],
                  own: Mapping[str, Sequence[str]]) -> Set[Type]:
    """The types of the states an arm that tracks objects works with; ``own``
    maps a type's name to the arm's own features."""
    return {
        tracked_type(typ, own.get(typ.name, ()))
        for typ in (*types, *_fixed_types(types))
    }


def is_tracked(typ: Type) -> bool:
    """Whether a type is one that :func:`tracked_type` made for an object."""
    return typ.name not in EXACT_TYPES and \
        {*POSE_FEATURES, MASK_FEATURE} <= set(typ.feature_names)


def tracked_state(view: State, tracked: Mapping[str, Mapping[str, float]],
                  own: Mapping[str, Sequence[str]]) -> State:
    """The observation ``view`` with each object's tracked features beside its
    mask id."""
    data = {}
    for obj, values in view.data.items():
        if obj.type.name in EXACT_TYPES:
            data[obj] = values.copy()
            continue
        features = {**tracked[obj.name], MASK_FEATURE: values[0]}
        typ = tracked_type(obj.type, own.get(obj.type.name, ()))
        data[Object(obj.name,
                    typ)] = np.array([features[f] for f in typ.feature_names],
                                     dtype=np.float64)
    sim_state: Any = getattr(view, "simulator_state", None)
    if isinstance(sim_state, dict):
        sim_state = dict(sim_state)
    return PyBulletState(data, simulator_state=sim_state)


def _bodies(obj: Object) -> List[int]:
    """The engine bodies that make up an object."""
    # A fan object stands for a whole row of fans.
    row = obj.sim_data.get("fan_ids")
    if row:
        return [int(body) for body in row]
    body = obj.sim_data.get("id")
    return [] if body is None else [int(body)]


class RGBDChannel:
    """Renders a world's cameras and masks a state's object features."""

    def __init__(self, env: Any) -> None:
        # pylint: disable=protected-access
        self._env = env
        count = int(CFG.continual_rgbd_num_cameras)
        assert count > 0
        self._fixed_cameras = [
            Camera(name=f"camera{i}",
                   view_matrix=tuple(
                       p.computeViewMatrixFromYawPitchRoll(
                           env._camera_target,
                           float(CFG.continual_rgbd_camera_distance),
                           180.0 + i * 360.0 / count,
                           float(CFG.continual_rgbd_camera_pitch), 0.0, 2)),
                   fov=float(CFG.continual_rgbd_camera_fov),
                   width=int(CFG.continual_rgbd_width),
                   height=int(CFG.continual_rgbd_height)) for i in range(count)
        ]

    def cameras(self) -> List[Camera]:
        """The cameras where they stand now, in the order of a frame file."""
        if not CFG.continual_rgbd_wrist_camera:
            return list(self._fixed_cameras)
        return self._fixed_cameras + [self._wrist_camera()]

    def _wrist_camera(self) -> Camera:
        """The camera that moves with the hand."""
        # pylint: disable-next=protected-access
        robot, client = self._env._pybullet_robot, self._env._physics_client_id
        link = p.getLinkState(robot.robot_id,
                              robot.end_effector_id,
                              computeForwardKinematics=True,
                              physicsClientId=client)
        turn = np.array(p.getMatrixFromQuaternion(link[5])).reshape(3, 3)
        eye, target = (turn @ np.array(point) + link[4]
                       for point in (_WRIST_EYE, _WRIST_TARGET))
        view = p.computeViewMatrix(eye.tolist(), target.tolist(),
                                   (turn @ np.array(_WRIST_UP)).tolist())
        return Camera(name=WRIST_CAMERA,
                      view_matrix=tuple(view),
                      fov=float(CFG.continual_rgbd_wrist_camera_fov),
                      width=int(CFG.continual_rgbd_width),
                      height=int(CFG.continual_rgbd_height))

    def _env_objects(self) -> Dict[str, Object]:
        """The world's objects by name; a state's copies carry no body id."""
        # pylint: disable-next=protected-access
        return self._env._body_objects

    def mask_ids(self, state: State) -> Dict[str, int]:
        """The mask id of each object of ``state`` that has a body.

        Ids follow the names' order, so a level's ids never change. The
        fixed parts that the agent's list names come after the objects.
        """
        known = self._env_objects()
        names = sorted(obj.name for obj in state
                       if obj.type.name not in EXACT_TYPES
                       and obj.name in known and _bodies(known[obj.name]))
        names += fixed_objects()
        return {name: _FIRST_OBJECT_ID + i for i, name in enumerate(names)}

    def _bodies_of(self, name: str) -> List[int]:
        """The engine bodies of an entry of :meth:`mask_ids`."""
        if name not in fixed_objects():
            return _bodies(self._env_objects()[name])
        for attribute in _FIXED_BODIES[name]:
            bodies = getattr(self._env, attribute, None)
            if bodies is not None:
                return [int(b) for b in np.atleast_1d(bodies)]
        raise ValueError(f"{type(self._env).__name__} has no {name}")

    def view(self, state: State) -> State:
        """``state`` as the agent observes it: the robot, and mask ids."""
        clean = sanitize_state(state)
        ids = self.mask_ids(state)
        data = {}
        for obj, values in clean.data.items():
            if obj.type.name in EXACT_TYPES:
                data[obj] = values
            elif obj.name in ids:
                data[Object(obj.name, masked_type(obj.type))] = np.array(
                    [ids[obj.name]], dtype=np.float32)
        for name in fixed_objects():
            data[Object(name,
                        Type(name,
                             [MASK_FEATURE]))] = np.array([ids[name]],
                                                          dtype=np.float32)
        sim_state: Any = clean.simulator_state
        if sim_state is None:
            return State(data)
        if not isinstance(sim_state, dict):
            # A bare list of the robot's joint positions.
            return PyBulletState(data, simulator_state=sim_state)
        return PyBulletState(data,
                             simulator_state={
                                 key: sim_state[key]
                                 for key in _ROBOT_READINGS if key in sim_state
                             })

    def capture(self, state: State,
                rng: np.random.Generator) -> Dict[str, Any]:
        """The arrays of a frame file: the world as it stands now, which is the
        true ``state``, through every camera."""
        # pylint: disable=protected-access
        client = self._env._physics_client_id
        labels = {self._env._pybullet_robot.robot_id: ROBOT_ID}
        marks = self._env.mark_bodies() \
            if CFG.continual_rgbd_marks_in_masks else {}
        for name, mask_id in self.mask_ids(state).items():
            for body in self._bodies_of(name) + marks.get(name, []):
                labels[body] = mask_id
        cameras = self.cameras()
        shots = [self._shoot(cam, client, labels, rng) for cam in cameras]
        return {
            "cameras": np.array([cam.name for cam in cameras]),
            "rgb": np.stack([shot[0] for shot in shots]),
            "depth_mm": np.stack([shot[1] for shot in shots]),
            "mask": np.stack([shot[2] for shot in shots]),
            "intrinsics": np.stack([cam.intrinsics for cam in cameras]),
            "camera_to_world":
            np.stack([cam.camera_to_world for cam in cameras]),
        }

    @staticmethod
    def _shoot(cam: Camera, client: int, labels: Dict[int, int],
               rng: np.random.Generator) -> Tuple[np.ndarray, ...]:
        """One camera's colour, depth in whole millimetres, and mask."""
        colour, exact, body = look(cam, client)
        depth, edge_lost = _sensor(exact, rng)
        depth[np.isinf(exact) | edge_lost] = 0.0
        mask = np.full(body.shape, NO_OBJECT, dtype=np.uint8)
        for body_id, mask_id in labels.items():
            mask[body == body_id] = mask_id
        millimetres = np.clip(np.rint(depth * 1000.0), 0, 65535)
        return colour, millimetres.astype(np.uint16), mask


def look(cam: Camera,
         client: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What a camera sees of an engine world: colour, exact depth in metres
    (infinite past the far end of its range), and the body at each pixel (-1
    for none)."""
    shape = (cam.height, cam.width)
    projection = p.computeProjectionMatrixFOV(cam.fov, cam.width / cam.height,
                                              _NEAR, _FAR)
    _, _, rgb, buffer, seg = p.getCameraImage(cam.width,
                                              cam.height,
                                              cam.view_matrix,
                                              projection,
                                              renderer=p.ER_TINY_RENDERER,
                                              physicsClientId=client)
    colour = np.asarray(rgb, dtype=np.uint8).reshape(*shape, 4)[..., :3]
    raw = np.asarray(buffer, dtype=np.float64).reshape(shape)
    depth = _FAR * _NEAR / (_FAR - (_FAR - _NEAR) * raw)
    depth[raw >= 1.0 - 1e-9] = np.inf
    pixels = np.asarray(seg, dtype=np.int64).reshape(shape)
    body = np.where(pixels >= 0, pixels & _BODY_BITS, -1)
    return colour.copy(), depth, body


def _sensor(depth: np.ndarray,
            rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """``depth`` as a stereo camera reads it, and the pixels it loses: noise
    that grows with the square of the distance, and lost readings where the
    depth jumps."""
    sigma = float(CFG.continual_rgbd_depth_noise)
    dropout = float(CFG.continual_rgbd_edge_dropout)
    lost = np.zeros(depth.shape, dtype=bool)
    if dropout > 0.0:
        edges = np.zeros(depth.shape, dtype=bool)
        jump = float(CFG.continual_rgbd_edge_jump)
        down = np.abs(np.diff(depth, axis=0)) > jump
        right = np.abs(np.diff(depth, axis=1)) > jump
        edges[:-1] |= down
        edges[1:] |= down
        edges[:, :-1] |= right
        edges[:, 1:] |= right
        lost = edges & (rng.random(depth.shape) < dropout)
    noisy = depth.copy()
    if sigma > 0.0:
        noisy += rng.normal(size=depth.shape) * sigma * depth**2
    return noisy, lost


# The arms that run on this channel, and whether each tracks poses.
_SUPPORTED_ARMS = {
    "agent_continual_direct": False,
    "agent_continual_from_assets": True,
}
# What gives an arm facts about the scene that its cameras do not.
_SCENE_FLAGS = ("continual_provide_scene_package",
                "continual_provide_level_scenes", "scene_manifest_loader")


def check_supported(arm: str, skills: Sequence[ParameterizedOption]) -> None:
    """Raise when the run cannot use this channel.

    The other arms read object features or the scene assets.
    """
    if arm not in _SUPPORTED_ARMS:
        raise ValueError("continual_rgbd_observation supports "
                         f"{' and '.join(sorted(_SUPPORTED_ARMS))} only, "
                         f"not {arm}")
    if bool(CFG.continual_rgbd_perception) != _SUPPORTED_ARMS[arm]:
        raise ValueError(
            f"{arm} needs continual_rgbd_perception to be "
            f"{_SUPPORTED_ARMS[arm]}: an arm with a model tracks object "
            "poses with its own code, and the Direct arm has no model")
    on = [name for name in _SCENE_FLAGS if getattr(CFG, name)]
    if on:
        raise ValueError("continual_rgbd_observation gives no object assets: "
                         f"turn off {' and '.join(on)}")
    if CFG.continual_exact_first_observation:
        raise ValueError("continual_rgbd_observation gives no exact pose: "
                         "turn off continual_exact_first_observation")
    if CFG.continual_rgbd_perception and \
            int(CFG.continual_rgbd_frame_stride) != 1:
        raise ValueError("continual_rgbd_perception needs a frame of every "
                         "step: set continual_rgbd_frame_stride to 1")
    named = sorted(skill.name for skill in skills
                   if any(typ.name not in EXACT_TYPES for typ in skill.types))
    if named:
        raise ValueError("continual_rgbd_observation needs skills that take "
                         f"no object, but these do: {', '.join(named)}")


def frame_name(level: int, episode: int, step: int) -> str:
    """The file name of one step's frame; levels count from 1, as the agent
    reads them."""
    return f"L{level + 1:02d}_e{episode:03d}_s{step:05d}.npz"


def save_frame(path: str, arrays: Dict[str, Any]) -> None:
    """Write a frame file whole or not at all."""
    part = path + ".part"
    with open(part, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(part, path)


def colour_strip(path: str) -> np.ndarray:
    """The colour images of a frame file, side by side."""
    with np.load(path) as data:
        return np.concatenate(list(data["rgb"]), axis=1)
