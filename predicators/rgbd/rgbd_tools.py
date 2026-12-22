"""Read RGB-D frames and turn masked depth pixels into points and boxes.

A frame file (``.npz``) holds one environment step as every camera saw it.
``load_frame(path)`` returns one :class:`View` per camera. Positions are
in the world frame, in metres: the frame the skills' parameters use.

This file needs only numpy and scipy, and knows nothing about the scene.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull  # pylint: disable=no-name-in-module
from scipy.spatial.transform import Rotation

# A box needs this many points to be fitted.
_MIN_POINTS = 30
# The residual, in metres, past which a point counts as an outlier.
_OUTLIER_SCALE = 0.003
_MIN_HALF_SIZE = 2e-3


@dataclass(frozen=True)
class View:
    """What one camera saw at one step."""
    camera: str
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) metres along the optical axis, 0 = no reading
    mask: np.ndarray  # (H, W) mask ids, 0 = no listed object
    intrinsics: np.ndarray  # 3 x 3; pixel (column, row) = K (x, y, z) / z
    camera_to_world: np.ndarray  # 4 x 4; camera x right, y down, z forward

    def points(self, mask_id: Optional[int] = None) -> np.ndarray:
        """World points (N x 3) of the pixels with a depth reading, of one mask
        or of the whole image."""
        chosen = self.depth > 0
        if mask_id is not None:
            chosen &= self.mask == int(mask_id)
        rows, cols = np.nonzero(chosen)
        z = self.depth[rows, cols].astype(float)
        x = (cols + 0.5 - self.intrinsics[0, 2]) * z / self.intrinsics[0, 0]
        y = (rows + 0.5 - self.intrinsics[1, 2]) * z / self.intrinsics[1, 1]
        local = np.stack([x, y, z], axis=1)
        return local @ self.camera_to_world[:3, :3].T + \
            self.camera_to_world[:3, 3]


@dataclass(frozen=True)
class BoxFit:
    """A box fitted to points."""
    center: np.ndarray
    rotation: np.ndarray  # 3 x 3; its columns are the box's axes
    size: np.ndarray  # full lengths along those axes
    rms: float  # root mean square distance of the points to the surface
    num_points: int


def load_frame(path: str) -> List[View]:
    """The views stored in a frame file."""
    with np.load(path) as data:
        return [
            View(str(name), data["rgb"][i],
                 data["depth_mm"][i].astype(np.float32) / 1000.0,
                 data["mask"][i].astype(int), data["intrinsics"][i],
                 data["camera_to_world"][i])
            for i, name in enumerate(data["cameras"])
        ]


def object_points(views: Sequence[View], mask_id: int) -> np.ndarray:
    """The world points of one mask from every camera."""
    return np.concatenate([view.points(mask_id) for view in views])


def _surface_distance(points: np.ndarray, center: np.ndarray,
                      rotation: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Signed distance of points to a box's surface."""
    gap = np.abs((points - center) @ rotation) - half
    outside = np.linalg.norm(np.maximum(gap, 0.0), axis=1)
    return outside + np.minimum(gap.max(axis=1), 0.0)


def _smallest_rectangle_angle(xy: np.ndarray) -> float:
    """The turn of the smallest rectangle around points in a plane."""
    hull = xy[ConvexHull(xy).vertices]
    edges = np.diff(np.vstack([hull, hull[:1]]), axis=0)
    best_area, best_angle = np.inf, 0.0
    for angle in np.arctan2(edges[:, 1], edges[:, 0]):
        cos, sin = np.cos(angle), np.sin(angle)
        spans = np.ptp(hull @ np.array([[cos, -sin], [sin, cos]]), axis=0)
        if spans[0] * spans[1] < best_area:
            best_area, best_angle = float(spans[0] * spans[1]), float(angle)
    return best_angle


def fit_box(points: np.ndarray, max_points: int = 600) -> Optional[BoxFit]:
    """The box whose surface lies nearest the points; None for too few points.

    No camera sees the face an object rests on, so the box ends at the
    lowest point seen. A side that no camera sees well makes the size
    along it uncertain.
    """
    if len(points) < _MIN_POINTS:
        return None
    chosen = points
    if len(points) > max_points:
        rng = np.random.default_rng(0)
        chosen = points[rng.choice(len(points), max_points, replace=False)]
    upright = Rotation.from_euler("z", _smallest_rectangle_angle(
        chosen[:, :2])).as_matrix()
    axes = np.linalg.svd(chosen - chosen.mean(axis=0),
                         full_matrices=False)[2].T
    axes[:, 2] *= np.sign(np.linalg.det(axes))
    solutions = []
    for start in (upright, axes):
        local = chosen @ start
        low, high = np.percentile(local, [1, 99], axis=0)
        guess = np.concatenate([
            start @ ((low + high) / 2),
            np.zeros(3),
            np.log(np.maximum((high - low) / 2, _MIN_HALF_SIZE))
        ])

        def residuals(x: np.ndarray, start: np.ndarray = start) -> np.ndarray:
            half = np.exp(x[6:])
            rotation = start @ Rotation.from_rotvec(x[3:6]).as_matrix()
            distance = _surface_distance(chosen, x[:3], rotation, half)
            # A size no point constrains stays small.
            return np.concatenate([distance, 0.02 * half])

        solution = least_squares(residuals,
                                 guess,
                                 loss="soft_l1",
                                 f_scale=_OUTLIER_SCALE,
                                 max_nfev=60)
        solutions.append((solution.cost, solution.x, start))
    _, x, start = min(solutions, key=lambda item: item[0])
    half = np.exp(x[6:])
    rotation = start @ Rotation.from_rotvec(x[3:6]).as_matrix()
    distance = _surface_distance(points, x[:3], rotation, half)
    return BoxFit(center=x[:3],
                  rotation=rotation,
                  size=2.0 * half,
                  rms=float(np.sqrt(np.mean(distance**2))),
                  num_points=len(points))
