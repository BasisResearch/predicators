"""The observation-noise channel of the continual protocol.

Design: ``docs/uncertainty/design.md``, section 3.1. Every arm sees
the env state through this channel: object positions and orientations
carry additive zero-mean Gaussian noise, and so do scalar readings (a
level, a volume, any feature a Type declares as a sensor) under the
scalar class, additive and unclipped; discrete features, switch states
and the robot's own state (proprioception) stay exact, and everything
the harness judges (the evaluators, the level index) keeps the true
state.
One draw per env step, keyed by run seed, level, episode and step, so a
run is reproducible and a resumed run re-observes the same frames.

The same object tells the fit how much of a residual the observation
noise explains (:meth:`ObservationNoise.residual_scale`), which is what
makes the channel principled rather than a nuisance: the likelihood the
fit maximises carries the noise it was declared with.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Iterable, Optional, Tuple

import numpy as np

from predicators.run.recording import sanitize_state
from predicators.settings import CFG
from predicators.structs import Object, State, Type

# Feature classes. Positions are metres; orientations are radians, and a
# Type's own ``angular_features`` extend the orientation class; scalar
# readings are in the feature's own units, and a Type's own
# ``sensor_features`` extend the scalar class.
POSITION_FEATURES = frozenset({"x", "y", "z"})
SCALAR_FEATURES = frozenset(
    {"bubbling_level", "water_volume", "spilled_level"})
ORIENTATION_FEATURES = frozenset(
    {"rot", "roll", "pitch", "yaw", "tilt", "wrist"})
# Types observed exactly: the robot reads its own joints.
EXACT_TYPES = frozenset({"robot"})
# 1 while the cameras see an object that the agent tracks in their images,
# and 0 while they see almost nothing of it (predicators/rgbd/perception.py,
# which decides it from the mask). Its other features are then a guess.
SEEN_FEATURE = "is_seen"


def fixed_objects() -> Tuple[str, ...]:
    """The names of the fixed parts that the agent's object list has.

    Each is the only object of a type of the same name.
    """
    if not CFG.continual_rgbd_observation:
        return ()
    return tuple(CFG.continual_rgbd_fixed_objects)


def is_unseen(state: State, obj: Object) -> bool:
    """Whether ``state`` marks ``obj`` as one no camera sees: what it says of
    the object is then no observation, and no fit or check compares a model
    with it."""
    return SEEN_FEATURE in obj.type.feature_names and \
        state.get(obj, SEEN_FEATURE) < 0.5


@dataclass(frozen=True)
class ObservationNoise:
    """Per-feature-class sigmas of the channel; zeros disable it."""
    position: float = 0.0
    orientation: float = 0.0
    # The scalar class: readings of a continuous quantity, in the
    # feature's own units, additive and unclipped (a level can read
    # above 1 or below 0).
    scalar: float = 0.0
    # Whether the agent's contract states the sigmas (the base case) or
    # the agent has to find the noise itself (the harder ablation).
    declared: bool = True
    # Whether an episode's first observation is exact.
    exact_first: bool = False
    # Names of features that carry no noise although their class does.
    exact_features: FrozenSet[str] = frozenset()
    # Whether the poses are the agent's own estimates from camera images;
    # the sigmas are then the errors that the fit and the belief assume.
    tracked: bool = False

    @classmethod
    def from_cfg(cls) -> "ObservationNoise":
        """The channel the current flags describe."""
        if CFG.continual_rgbd_observation:
            # No object feature is observed; the depth images have the
            # noise (predicators/rgbd/channel.py). An arm that tracks
            # poses from them has the error of its own estimates.
            tracks = bool(CFG.continual_rgbd_perception)
            return cls(
                float(CFG.continual_rgbd_pose_sigma) if tracks else 0.0,
                float(CFG.continual_rgbd_angle_sigma) if tracks else 0.0,
                0.0,
                bool(CFG.continual_obs_noise_declared),
                tracked=tracks)
        return cls(position=float(CFG.continual_obs_noise_position),
                   orientation=float(CFG.continual_obs_noise_orientation),
                   scalar=float(CFG.continual_obs_noise_scalar),
                   declared=bool(CFG.continual_obs_noise_declared),
                   exact_first=bool(CFG.continual_exact_first_observation),
                   exact_features=frozenset(CFG.continual_obs_exact_features))

    @property
    def enabled(self) -> bool:
        """Whether any feature class carries noise."""
        return (self.position > 0.0 or self.orientation > 0.0
                or self.scalar > 0.0)

    def feature_sigma(self, obj_type: Type, feat: str) -> float:
        """The sigma of ``feat`` on an object of ``obj_type``; 0 if exact."""
        if obj_type.name in EXACT_TYPES or feat in self.exact_features or \
                obj_type.name in fixed_objects():
            return 0.0
        if feat in POSITION_FEATURES:
            return self.position
        if feat in ORIENTATION_FEATURES or feat in getattr(
                obj_type, "angular_features", ()):
            return self.orientation
        if feat in SCALAR_FEATURES or feat in getattr(obj_type,
                                                      "sensor_features", ()):
            return self.scalar
        return 0.0

    @staticmethod
    def is_pose(obj_type: Type, feat: str) -> bool:
        """Whether ``feat`` belongs to the position or orientation class."""
        return (feat in POSITION_FEATURES or feat in ORIENTATION_FEATURES
                or feat in getattr(obj_type, "angular_features", ()))

    def residual_scale(self, obj_type: Type, feat: str, motion_scale: float,
                       noise_sigma: float) -> float:
        """The residual scale that folds this feature's observation noise into
        the fit's likelihood.

        The rollout objective scores ``(pred - obs) / scale`` under a
        Gaussian of width ``noise_sigma``, so it assumes a residual std
        of ``noise_sigma * motion_scale`` (the model-error floor, a
        fraction of typical motion). Observation noise adds its own
        variance: ``std^2 = (noise_sigma * motion_scale)^2 + sigma_f^2``,
        which the objective reproduces with ``scale = sqrt(motion_scale^2
        + (sigma_f / noise_sigma)^2)`` and ``noise_sigma`` unchanged.
        Every RMS threshold keeps its meaning (a multiple of the total
        noise) and a pure-noise residual never reads as model error.
        """
        sigma = self.feature_sigma(obj_type, feat)
        if sigma <= 0.0:
            return motion_scale
        assert noise_sigma > 0.0, noise_sigma
        return float(np.sqrt(motion_scale**2 + (sigma / noise_sigma)**2))

    def summary(self) -> str:
        """The frame's one-line reminder."""
        parts = []
        if self.position > 0.0:
            parts.append(f"position sigma {self.position:g} m")
        if self.orientation > 0.0:
            parts.append(f"orientation sigma {self.orientation:g} rad")
        if self.scalar > 0.0:
            parts.append(f"reading sigma {self.scalar:g}")
        exact = "exact poses and readings" if self.scalar > 0.0 else \
            "exact poses"
        first = (f"; {exact} in the first observation of each attempt"
                 if self.exact_first else "")
        return (", ".join(parts) +
                " on object features (robot exact; one draw per step" + first +
                ")")

    def describe(self) -> str:
        """One line for prompts and reports."""
        if not self.enabled:
            return "observations are exact"
        parts = []
        if self.position > 0.0:
            parts.append(f"positions (x, y, z) sigma {self.position:g} m")
        if self.orientation > 0.0:
            parts.append(f"orientations (rot, roll, pitch, yaw) sigma "
                         f"{self.orientation:g} rad")
        if self.scalar > 0.0:
            names = [
                name
                for name in ("bubbling_level", "water_volume", "spilled_level")
                if name not in self.exact_features
            ]
            parts.append(
                f"scalar readings ({', '.join(names)} and any declared "
                "sensor feature) sigma "
                f"{self.scalar:g} in the reading's own units, additive and "
                "unclipped, so a level can read outside its nominal range")
        if self.tracked:
            return ("The poses in your states are the estimates that "
                    "`./perception.py` makes from the images. Fits and "
                    "rehearsals assume Gaussian errors in them: " +
                    "; ".join(parts) + ". Your real errors can be larger, and "
                    "can stay the same over many frames. Switch states and "
                    "all other features of the objects are your own reading "
                    "of the images: fits and rehearsals take them as exact, "
                    "but they can be wrong. The robot's own state is exact. "
                    "There is one frame per env step, so re-reading an "
                    "observation without stepping returns the same images")
        return ("Gaussian observation noise on every non-robot object: " +
                "; ".join(parts) + "; " +
                "".join(f"{name}, " for name in sorted(self.exact_features)) +
                "discrete features, switch states and "
                "the robot's own state are exact; one draw per env step, so "
                "re-reading an observation without stepping returns the "
                "same values" + self._first_line())

    def _first_line(self) -> str:
        """What the first observation of an attempt shows, as a sentence that
        follows :meth:`describe`'s; empty when it is noisy as well."""
        if not self.exact_first or not self.enabled:
            return ""
        readings = (" and the exact value of every reading"
                    if self.scalar > 0.0 else "")
        return (". The first observation of each level, and the first after "
                f"each reset, gives the exact pose of every object{readings}; "
                "later ones have noise")

    def perturb(self,
                state: State,
                rng: np.random.Generator,
                first: bool = False) -> State:
        """A copy of ``state`` as the agent observes it.

        ``first`` says that ``state`` opens an episode: under
        ``exact_first`` it gets no noise at all.

        Noisy features get one fresh draw each; the rest of ``data`` and
        the ``latent`` block are copied unchanged. The copy is the
        recording's sanitized form: a PyBullet state keeps its class and
        the robot's own joint data (proprioception is exact, and the
        base simulator reads the fingers from it on every step), while
        the env-only channels (``privileged``, engine handles) are
        dropped, so neither the belief simulator nor the data the agent
        reads can carry the true state under the view.
        """
        view = sanitize_state(state)
        exact = first and self.exact_first
        for obj, arr in view.data.items():
            if exact or obj.type.name in EXACT_TYPES:
                continue
            for i, feat in enumerate(obj.type.feature_names):
                sigma = self.feature_sigma(obj.type, feat)
                if sigma > 0.0:
                    arr[i] += rng.normal(0.0, sigma)
        if state.latent is not None:
            view.latent = dict(state.latent)
        return view


def step_rng(seed: int,
             level: int,
             episode: int,
             step: int,
             extra: Iterable[int] = ()) -> np.random.Generator:
    """The generator of one observation's draw.

    Keyed by the run seed and the observation's coordinates so the same
    step of the same run always observes the same frame, whether it is
    replayed, resumed or rendered offline.
    """
    key = [int(seed), int(level), int(episode), int(step), *map(int, extra)]
    return np.random.default_rng(np.random.SeedSequence(key))


def noise_or_none(
        noise: Optional[ObservationNoise]) -> Optional[ObservationNoise]:
    """``noise`` when it carries any sigma, else None (exact observations)."""
    if noise is None or not noise.enabled:
        return None
    return noise
