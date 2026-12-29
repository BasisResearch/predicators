"""Tests for the comparison of an agent's scene with the camera images."""
# pylint: disable=protected-access
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

import numpy as np
import pybullet as p

from predicators.rgbd.channel import _FLIP, Camera, camera_of, look
from predicators.rgbd.rgbd_tools import View
from predicators.rgbd.scene_check import EXTRA, HEIGHT, LACKS, SceneCheck, \
    check_scene

_FLOOR = ([2.0, 2.0, 0.01], [0.0, 0.0, -0.01])
_LEFT = ([0.2, 0.2, 0.1], [0.0, -0.21, 0.1])
_RIGHT = ([0.2, 0.2, 0.1], [0.0, 0.21, 0.1])
_IDS = {"left": 2, "right": 3}


def _world(boxes: Dict[str, Any], masses: Any = None) -> Any:
    """A world with these boxes, given as half extents and middle."""
    client = p.connect(p.DIRECT)
    bodies = {}
    for name, (half, middle) in boxes.items():
        shape = p.createVisualShape(p.GEOM_BOX,
                                    halfExtents=half,
                                    physicsClientId=client)
        bodies[name] = p.createMultiBody((masses or {}).get(name, 0.0),
                                         -1,
                                         shape,
                                         middle,
                                         physicsClientId=client)
    return SimpleNamespace(_physics_client_id=client,
                           bodies=bodies,
                           _pybullet_robot=SimpleNamespace(robot_id=-2))


def _views(world: Any) -> List[View]:
    """What two cameras with noisy depth see of ``world``."""
    rng = np.random.default_rng(0)
    client, views = world._physics_client_id, []
    for name, eye in (("camera0", (1.0, 0.2, 0.9)), ("camera1", (-0.4, 1.0,
                                                                 0.9))):
        matrix = p.computeViewMatrix(eye, (0, 0, 0.1), (0, 0, 1))
        focal = 240 / np.tan(np.radians(45.0) / 2)
        colour, depth, body = look(Camera(name, matrix, 45.0, 640, 480),
                                   client)
        noisy = np.where(np.isinf(depth), 0.0,
                         depth + rng.normal(0, 0.0027, depth.shape))
        mask = np.zeros(body.shape, dtype=np.uint8)
        for key, mask_id in _IDS.items():
            if key in world.bodies:
                mask[body == world.bodies[key]] = mask_id
        views.append(
            View(name, colour, noisy.astype(np.float32), mask,
                 np.array([[focal, 0, 320], [0, focal, 240], [0, 0, 1.0]]),
                 np.linalg.inv(np.reshape(matrix, (4, 4)).T) @ _FLIP))
        again = camera_of(views[-1])
        assert np.allclose(again.view_matrix, matrix, atol=1e-6)
        assert np.isclose(again.fov, 45.0)
    return views


def _check(real: Dict[str, Any],
           scene: Dict[str, Any],
           masses: Any = None) -> SceneCheck:
    real_world, scene_world = _world(real), _world(scene, masses)
    try:
        return check_scene(_views(real_world), _IDS, scene_world)
    finally:
        for world in (real_world, scene_world):
            p.disconnect(world._physics_client_id)


def _kinds(check: SceneCheck, name: str) -> Sequence[str]:
    return [d.kind for d in check.differences if d.name == name]


def test_scene_check() -> None:
    """An exact scene gives nothing; a short box, an extra one, a height step
    and a filled gap are each found, and named by the object there."""
    real = {"floor": _FLOOR, "left": _LEFT, "right": _RIGHT}
    exact = _check(real, real)
    assert not exact.differences and "The depths agree" in exact.text()
    assert exact.picture.shape[1] == 640  # two cameras at half size

    short = _check(real, {**real, "right": ([0.2, 0.1, 0.1], [0, 0.11, 0.1])})
    assert LACKS in _kinds(short, "right")
    found = next(d for d in short.differences if d.name == "right")
    assert np.isclose(found.low[1], 0.21, atol=0.02)
    assert np.isclose(found.high[1], 0.41, atol=0.02)
    assert "`right` where your scene has nothing" in short.text()
    assert short.block()["mimeType"] == "image/png"
    assert short.signature() != exact.signature()

    extra = _check({"floor": _FLOOR, "left": _LEFT}, real)
    assert EXTRA in _kinds(extra, "right")

    raised = {**real, "left": ([0.2, 0.2, 0.1], [0.0, -0.21, 0.104])}
    step = next(d for d in _check(real, raised).differences
                if (d.kind, d.name) == (HEIGHT, "left"))
    assert np.isclose(step.higher, -0.004, atol=0.001)
    assert "lower in the images" in step.text()
    # A body that can move stands where the tracks put it.
    assert HEIGHT not in _kinds(_check(real, raised, {"left": 0.1}), "left")

    filled = {**real, "filler": ([0.2, 0.012, 0.1], [0.0, 0.0, 0.1])}
    assert _check(real, filled).differences
