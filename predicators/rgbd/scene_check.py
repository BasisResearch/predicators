"""Where an agent's scene differs from what its cameras saw.

An arm that models the scene from camera frames writes down sizes and
places of things that nothing compares with the images afterwards: a table
that is too short, a gap that is missing. This module draws the arm's scene
from the poses of the real cameras and compares the depths pixel by pixel.
It uses the arm's own frame and the arm's own scene and nothing else.

The robot is left out. A body that is free to move stands where the arm's
tracks put it, a few millimetres off, so its height is not compared.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pybullet as p
from PIL import Image
from scipy import ndimage

from predicators.rgbd.channel import NO_OBJECT, ROBOT_ID, camera_of, look
from predicators.rgbd.rgbd_tools import View

# Depths further apart than this (metres) are two different surfaces; closer
# ones are one surface at two heights.
_OTHER_SURFACE = 0.02
# The smallest height difference that is reported, in metres, and the width in
# pixels of the square whose mean height it is judged on: one pixel's depth
# noise is as large as the difference. The second pair is for narrow places.
_STEP, _WIDE = 0.0025, 13
_STEP_NARROW, _NARROW = 0.004, 3
_BEHIND = 0.05
# A model surface is level where its height varies by less than this (metres)
# between neighbouring pixels.
_LEVEL = 0.0008
# The fewest pixels of a reported area.
_FEWEST = 60
_FEWEST_STEP = 600
_FEWEST_NARROW = 40
# Pixels beside the robot that are left out too.
_MARGIN = 5
# Areas of the same thing closer than this (metres) are one, across cameras.
_TOGETHER = 0.03
# How many things are listed with a place, of other surfaces and of heights.
_LISTED = 5

LACKS, EXTRA, HEIGHT = "lacks", "extra", "height"


@dataclass(frozen=True, eq=False)
class Difference:
    """One area where the images and the scene disagree."""
    kind: str
    # The object there, "" for something without a label or name.
    name: str
    # The corners of the area in the world, in metres.
    low: np.ndarray
    high: np.ndarray
    # camera -> the share of its image.
    share: Mapping[str, float]
    # For HEIGHT, how much higher the images have the surface, in metres.
    higher: float = 0.0

    @property
    def size(self) -> float:
        """How much of the images it takes up."""
        return sum(self.share.values())

    def text(self) -> str:
        """The difference in words."""
        thing = f"`{self.name}`" if self.name else "something without a label"
        where = ", ".join(f"{axis} {lo:.3f} to {hi:.3f}"
                          for axis, lo, hi in zip("xyz", self.low, self.high))
        seen = ", ".join(f"{100 * share:.1f}% of {camera}"
                         for camera, share in self.share.items())
        if self.kind == LACKS:
            what = f"the images show {thing} where your scene has nothing"
        elif self.kind == EXTRA:
            thing = f"`{self.name}`" if self.name else "a body without a name"
            what = f"your scene has {thing} where the images see past it"
        else:
            way = "higher" if self.higher > 0 else "lower"
            what = (f"the top of {thing} is {1000 * abs(self.higher):.1f} mm "
                    f"{way} in the images")
        return f"{what}: within {where} ({seen})"


@dataclass(frozen=True)
class SceneCheck:
    """The outcome for one frame."""
    differences: List[Difference]
    # The real images, the scene from the same cameras, and the places where
    # they disagree in red.
    picture: np.ndarray

    def signature(self) -> Tuple[Any, ...]:
        """What makes two outcomes the same for the reader."""
        return tuple(
            sorted((d.kind, d.name, *np.round(d.low, 2), *np.round(d.high, 2),
                    round(d.higher, 3)) for d in self.differences))

    def block(self) -> Dict[str, Any]:
        """The picture as part of a tool result."""
        out = io.BytesIO()
        image = Image.fromarray(self.picture)  # type: ignore[no-untyped-call]
        image.save(out, format="PNG")
        data = base64.standard_b64encode(out.getvalue()).decode("ascii")
        return {"type": "image", "data": data, "mimeType": "image/png"}

    def text(self) -> str:
        """What the agent is told."""
        head = ("[scene check] Your scene, drawn from the real cameras, "
                "against the frame that opened the episode.")
        if not self.differences:
            return (f"{head} The depths agree: no other surface, and no level "
                    f"one off by {1000 * _STEP:g} mm or more.")
        lines = [f"{head} The depths disagree here:"]
        for heights in (False, True):
            alike: Dict[Tuple[str, str], List[Difference]] = {}
            for area in self.differences:
                if (area.kind == HEIGHT) == heights:
                    alike.setdefault((area.kind, area.name), []).append(area)
            groups = list(alike.values())
            for group in groups[:_LISTED]:
                line = f"- {group[0].text()}"
                if len(group) > 1:
                    line += f"; smaller places like it: {len(group) - 1}"
                lines.append(line)
            if len(groups) > _LISTED:
                rest = dict.fromkeys(f"`{group[0].name}`" if group[0].
                                     name else "something without a name"
                                     for group in groups[_LISTED:])
                lines.append(f"- smaller: {', '.join(rest)}")
        return "\n".join(lines)


def _can_move(body: int, client: int) -> bool:
    """Whether a body of the scene moves as a whole under forces.

    A switch on a fixed base stays, whatever its lever does.
    """
    return bool(p.getDynamicsInfo(body, -1, physicsClientId=client)[0] > 0)


def check_scene(views: Sequence[View], mask_ids: Mapping[str, int],
                world: Any) -> SceneCheck:
    """Compare a frame with ``world``, an instance of the arm's scene that
    stands in the frame's state."""
    # pylint: disable=protected-access
    client = world._physics_client_id
    body_names = {
        body: name
        for name, body in world.bodies.items() if isinstance(body, int)
    }
    moving = {
        body
        for body in (p.getBodyUniqueId(i, physicsClientId=client)
                     for i in range(p.getNumBodies(physicsClientId=client)))
        if _can_move(body, client)
    }
    names = {mask_id: name for name, mask_id in mask_ids.items()}
    moving_ids = {
        mask_id
        for mask_id, name in names.items() if world.bodies.get(name) in moving
    }
    robot = world._pybullet_robot.robot_id
    found: List[Difference] = []
    columns = []
    for view in views:
        colour, depth, body = look(camera_of(view), client)
        hidden = (view.mask == ROBOT_ID) | (body == robot)
        free = np.isin(view.mask, list(moving_ids)) | np.isin(
            body, list(moving))
        other, areas = _compare(view, depth, body, hidden, free, names,
                                body_names)
        found += areas
        marked = colour.copy()
        marked[other] = (255, 0, 0)
        columns.append(np.concatenate([view.rgb, colour, marked])[::2, ::2])
    together = _joined(found)
    together.sort(key=lambda d: (d.kind == HEIGHT, -d.size))
    return SceneCheck(together, np.concatenate(columns, axis=1))


def _world_points(view: View, depth: np.ndarray) -> np.ndarray:
    """The world point (H, W, 3) of each pixel at the given depths."""
    rows, cols = np.indices(depth.shape)
    x = (cols + 0.5 - view.intrinsics[0, 2]) / view.intrinsics[0, 0]
    y = (rows + 0.5 - view.intrinsics[1, 2]) / view.intrinsics[1, 1]
    local = np.stack([x, y, np.ones_like(x)], axis=-1) * depth[..., None]
    return local @ view.camera_to_world[:3, :3].T + view.camera_to_world[:3, 3]


def _mean(values: np.ndarray, where: np.ndarray, width: int) -> np.ndarray:
    """The mean of ``values`` over the pixels of ``where`` in the square around
    each pixel; 0 where fewer than half of the square counts."""
    share = ndimage.uniform_filter(where.astype(float), width)
    total = ndimage.uniform_filter(np.where(where, values, 0.0), width)
    return np.where(share > 0.5, total / np.maximum(share, 1e-9), 0.0)


def _large(where: np.ndarray, fewest: int) -> np.ndarray:
    """``where`` without its connected areas of fewer than ``fewest``
    pixels."""
    parts, _ = ndimage.label(where)
    counts = np.bincount(parts.ravel())
    counts[0] = 0
    return counts[parts] >= fewest


def _compare(
        view: View, depth: np.ndarray, body: np.ndarray, hidden: np.ndarray,
        free: np.ndarray, names: Dict[int, str],
        body_names: Dict[int, str]) -> Tuple[np.ndarray, List[Difference]]:
    """The pixels of one camera that disagree, and their areas."""
    beside_robot = ndimage.binary_dilation(hidden, iterations=_MARGIN)
    usable = (view.depth > 0) & np.logical_not(beside_robot)
    real = _world_points(view, view.depth.astype(float))
    scene = _world_points(view, np.where(np.isinf(depth), 0.0, depth))
    nearer = usable & (view.depth < depth - _OTHER_SURFACE)
    farther = usable & (view.depth > depth + _OTHER_SURFACE)
    same = usable & ~nearer & ~farther
    marked = np.zeros(depth.shape, dtype=bool)
    areas: List[Difference] = []
    for kind, where, points, label_of in (
        (LACKS, nearer, real, view.mask),
        (EXTRA, farther, scene, body),
    ):
        # Edges lose readings: a pixel counts by the ones around it that
        # have one. Then lines of one or two pixels go, which are edges a
        # few millimetres apart.
        votes = ndimage.uniform_filter(where.astype(float), 3)
        voters = ndimage.uniform_filter(usable.astype(float), 3)
        solid = (votes > 0.5 * voters) & (voters > 0.3)
        solid = _large(ndimage.binary_opening(solid, np.ones((3, 3))), _FEWEST)
        marked |= solid
        for label in np.unique(label_of[solid & where]):
            name = (names.get(int(label), "")
                    if kind == LACKS else body_names.get(int(label), ""))
            areas += _areas(view.camera, kind, name,
                            solid & where & (label_of == label), points,
                            _FEWEST)
    # Level surfaces: the mean height difference around each pixel.
    # The height of level surfaces: over a wide square a small difference,
    # over a narrow one a larger difference such as a gap. Beside another
    # surface, a pixel can show the side of an edge.
    height = scene[..., 2]
    flat = usable & ~free & (ndimage.maximum_filter(height, 3) -
                             ndimage.minimum_filter(height, 3) < _LEVEL * 3)
    # In a gap the images see the side of it, which is up to a few
    # centimetres behind a surface that has no gap.
    beside = flat & (np.abs(view.depth - np.where(np.isinf(depth), 0.0, depth))
                     < _BEHIND)
    for level, width, step, fewest in ((flat & same, _WIDE, _STEP,
                                        _FEWEST_STEP),
                                       (beside, _NARROW, _STEP_NARROW,
                                        _FEWEST_NARROW)):
        beside_other = ndimage.binary_dilation(marked, np.ones((width, width)))
        inner = level & np.logical_not(beside_other)
        off = _mean(real[..., 2] - height, inner, width)
        for sign in (1, -1):
            where = ndimage.binary_opening(inner & (sign * off > step),
                                           np.ones((3, 3)))
            marked |= where
            for label in np.unique(view.mask[where]):
                areas += _areas(view.camera, HEIGHT, names.get(int(label), ""),
                                where & (view.mask == label), real, fewest,
                                off)
    return marked, areas


def _areas(camera: str,
           kind: str,
           name: str,
           where: np.ndarray,
           points: np.ndarray,
           fewest: int,
           off: Optional[np.ndarray] = None) -> List[Difference]:
    """The connected areas of ``where`` with at least ``fewest`` pixels."""
    parts, _ = ndimage.label(ndimage.binary_closing(where, np.ones((5, 5))))
    out = []
    counts = np.bincount(parts[where])
    for part in np.flatnonzero(counts >= fewest):
        if part == NO_OBJECT:
            continue
        inside = where & (parts == part)
        low, high = np.percentile(points[inside], [1, 99], axis=0)
        out.append(
            Difference(kind, name, low, high,
                       {camera: float(counts[part]) / where.size},
                       0.0 if off is None else float(off[inside].mean())))
    return out


def _joined(found: List[Difference]) -> List[Difference]:
    """The areas with those of the same thing that touch made one."""
    out: List[Difference] = []
    for area in found:
        while True:
            near = next((o for o in out if (o.kind, o.name, o.higher > 0) == (
                area.kind, area.name, area.higher > 0) and np.all(
                    o.low <= area.high + _TOGETHER) and np.all(
                        area.low <= o.high + _TOGETHER)), None)
            if near is None:
                break
            out.remove(near)
            share = dict(near.share)
            for camera, part in area.share.items():
                share[camera] = share.get(camera, 0.0) + part
            weight = area.size / (area.size + near.size)
            area = replace(area,
                           low=np.minimum(area.low, near.low),
                           high=np.maximum(area.high, near.high),
                           share=share,
                           higher=weight * area.higher +
                           (1 - weight) * near.higher)
        out.append(area)
    return out
