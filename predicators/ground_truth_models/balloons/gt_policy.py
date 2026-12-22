"""The ground-truth policy of the balloons domain.

Choose which clips to open, in what order and how long to wait between
them, then push the clips open and let the box come to rest in the band.

What the policy knows and an agent has to learn: how hard each colour
pulls, how the pull fades with height, and how heavy each box is. These
give the height where a set of balloons holds the box. That is not enough
to win: the box rises past its resting height before it settles, and a
balloon that touches the ceiling bursts. So the policy rolls the ascent of
the box forward for each order and each timing, and takes the plan that
stays farthest from the ceiling.
"""
from itertools import permutations, product
from typing import List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from predicators.envs.pybullet_balloons import GRAVITY, PyBulletBalloonsEnv
from predicators.ground_truth_models.gt_policy import GroundTruthPolicy, \
    PolicyStuck, SkillProgram, objects_of, push, wait
from predicators.settings import CFG
from predicators.structs import State, Task

_ENV = PyBulletBalloonsEnv
# The push that opens a clip: the fingers start beside the clip and move
# along +x through its slider.
_PUSH_BACK = 0.08
_PUSH_Z = 0.55
_PUSH_YAW = np.pi / 2
_PUSH_TRAVEL_Z = 0.6
_PUSH_DISTANCE = 0.12
# Steps between two clips that open in pushes with no wait between them.
_PUSH_STEPS = 27
# The waits between two pushes that the policy considers. The longest one
# lets the box settle.
_WAITS = tuple(range(0, 61, 6)) + (110, )
# The real time between two clips differs from the plan by a few steps.
_TIMING_ERRORS = (-4, 0, 4)
# The ascent model: the box and the balloons move as one mass on a line.
# The strings swing and take some of the energy and some of the pull. The
# two numbers below come from runs in the simulator.
_ASCENT_DRAG = 3.5
_PULL_FRACTION = 0.975
_SUBSTEPS = 5
_ENGINE_HZ = 240
_STEPS_AFTER_LAST = 80
# A plan must bring the box to rest this far inside the band.
_BAND_MARGIN = 0.004
_SETTLE_STEPS = 60
_ATTEMPTS = 3


class _Plan(NamedTuple):
    clips: Tuple[int, ...]
    waits: Tuple[int, ...]
    clearance: float


class BalloonsGroundTruthPolicy(GroundTruthPolicy):
    """Open the clips that hold the box in the band."""

    @classmethod
    def get_env_names(cls) -> Set[str]:
        return {"pybullet_balloons"}

    def program(self, task: Task) -> SkillProgram:
        state = task.init
        clips = objects_of(state, "clip")
        plan = self._plan(state)
        for i, pause in zip(plan.clips, plan.waits + (0, )):
            for _ in range(_ATTEMPTS):
                result = yield push(
                    state.get(clips[i], "x") - _PUSH_BACK,
                    state.get(clips[i], "y"), _PUSH_Z, _PUSH_YAW,
                    _PUSH_TRAVEL_Z, _PUSH_DISTANCE)
                state = result.state
                if state.get(clips[i], "is_on") > 0.5:
                    break
            if pause:
                result = yield wait(pause)
                state = result.state
        for _ in range(_ATTEMPTS):
            yield wait(_SETTLE_STEPS)

    def _plan(self, state: State) -> _Plan:
        """The order and the waits with the most space below the ceiling."""
        box, = objects_of(state, "box")
        band, = objects_of(state, "band")
        pulls, sizes = self._pulls(state)
        mass = _ENV.true_box_mass(int(state.get(box, "color")))
        lo, hi = state.get(band, "lo"), state.get(band, "hi")
        best: Optional[_Plan] = None
        for margin in (_BAND_MARGIN, 0.0, -_BAND_MARGIN):
            for n in range(1, len(pulls) + 1):
                for order in permutations(range(len(pulls)), n):
                    pull = sum(pulls[i] for i in order)
                    weight = GRAVITY * (
                        mass + _ENV.balloon_mass * sum(sizes[i]
                                                       for i in order))
                    if pull <= weight:
                        continue
                    rest = _ENV.table_height + CFG.balloons_fade_height * (
                        1 - weight / pull)
                    if not lo + margin <= rest <= hi - margin:
                        continue
                    waits, clearance = self._best_waits(
                        float(state.get(box, "z")), mass,
                        [pulls[i] for i in order], [sizes[i] for i in order])
                    if best is None or clearance > best.clearance:
                        best = _Plan(order, waits, clearance)
            # A box that rests close to an edge of the band is better than
            # one that goes up into the ceiling.
            if best is not None and best.clearance > 0:
                return best
        if best is None:
            raise PolicyStuck("no set of balloons holds the box in the band")
        return best

    @staticmethod
    def _pulls(state: State) -> Tuple[List[float], List[int]]:
        """Per clip: the pull at table height of the balloons that it frees,
        and how many they are."""
        n = len(objects_of(state, "clip"))
        pulls, sizes = [0.0] * n, [0] * n
        for balloon in objects_of(state, "balloon"):
            clip = _ENV.clip_index(state, balloon)
            pulls[clip] += _PULL_FRACTION * _ENV.lift_at_ground(
                int(state.get(balloon, "color")))
            sizes[clip] += 1
        return pulls, sizes

    @staticmethod
    def _best_waits(floor: float, mass: float, pulls: Sequence[float],
                    sizes: Sequence[int]) -> Tuple[Tuple[int, ...], float]:
        """The waits between the pushes of one order that keep the box the
        farthest from the ceiling, and that distance.

        All timings advance together, one array entry per timing.
        """
        gaps = len(pulls) - 1
        waits = np.array(list(product(_WAITS, repeat=gaps)),
                         dtype=int).reshape(len(_WAITS)**gaps, gaps)
        errors = np.array(_TIMING_ERRORS)[:, None, None]
        opened = np.cumsum(waits[None] + _PUSH_STEPS + errors, axis=2)
        # Step at which each clip opens: (error, timing, clip).
        opened = np.concatenate(
            [np.zeros(opened.shape[:2] + (1, ), dtype=int), opened], axis=2)
        z = np.full(opened.shape[:2], floor)
        speed = np.zeros_like(z)
        clearance = np.full_like(z, np.inf)
        dt = CFG.pybullet_sim_steps_per_action / (_ENGINE_HZ * _SUBSTEPS)
        ceilings = np.array([_ENV.burst_height(k) for k in range(1, gaps + 2)])
        for step in range(int(opened.max()) + _STEPS_AFTER_LAST):
            is_open = opened <= step
            n_open = is_open.sum(axis=2)
            pull = is_open @ np.array(pulls)
            total = mass + _ENV.balloon_mass * (is_open @ np.array(sizes))
            # The pull holds its value during one step.
            force = pull * np.maximum(
                0.0, 1 - (z - _ENV.table_height) / CFG.balloons_fade_height)
            for _ in range(_SUBSTEPS):
                speed += (force / total - GRAVITY) * dt
                speed *= 1 - _ASCENT_DRAG * dt
                z += speed * dt
                speed = np.where(z < floor, np.maximum(speed, 0.0), speed)
                z = np.maximum(z, floor)
            clearance = np.minimum(clearance, ceilings[n_open - 1] - z)
        worst = clearance.min(axis=0)
        top = int(np.argmax(worst))
        return tuple(int(w) for w in waits[top]), float(worst[top])
