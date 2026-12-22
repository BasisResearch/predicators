"""The ground-truth policy of the balance2 domain (Balance).

Glue the span blocks into one beam on the table, in the order of the goal,
then set the beam on the leg with its centre of mass over the leg.

What the policy knows and an agent has to learn: glue wets an end face when
the bottle tip stays near the face for a few steps, a wet joint cures after
``cure_threshold`` steps in contact, and a dark block is
``CFG.balance2_density_ratio`` times as dense as a light one.
"""
from typing import Generator, List, Sequence, Set

import numpy as np

from predicators.envs.pybullet_balance2 import PyBulletBalance2Env
from predicators.ground_truth_models.gt_policy import GroundTruthPolicy, \
    SkillCall, SkillProgram, SkillResult, hand_above, held, move_to, \
    objects_of, pick, place, release, wait
from predicators.structs import Object, State, Task

_ENV = PyBulletBalance2Env
# Travel heights of the hand: over the scene, and over the beam on the leg.
_TRAVEL_Z = 0.62
_LEG_TRAVEL_Z = 0.72
# The hand closes this far above the centre of a block.
_GRASP_DZ = 0.018
# Free space left at a butt joint; the cure window reaches 12 mm.
_JOINT_GAP = 0.002
# The hand opens this far above the resting height.
_DROP = 0.003
# The way down to the leg: the height over it of the first move, the most
# moves, and by how much to go higher when the way down is blocked.
_LOWER_HEIGHT = 0.03
_LOWER_MOVES = 8
_TILT_STEP = 0.002
_LOWER_WAIT = 4
_TOUCHING = 0.01
# The centre of mass may be this far off the middle of the leg.
_BALANCED = 0.0015
_LARGEST_FIX = 0.01
_LOW_LIFT = 0.01
_BOTTLE_GRASP_DZ = 0.012
_FINGER_HALF_WIDTH = 0.008
# The assembly row is in front of every staging slot.
_FRONT_ROW_Y = 1.2
_SETTLE_STEPS = 60
_ATTEMPTS = 3


class Balance2GroundTruthPolicy(GroundTruthPolicy):
    """Glue the row on the table, then balance it on the leg."""

    @classmethod
    def get_env_names(cls) -> Set[str]:
        return {"pybullet_balance2"}

    def program(self, task: Task) -> SkillProgram:
        state = task.init
        leg, = objects_of(state, "leg")
        row = self._row_order(task)
        if not self._is_one_beam(state, row):
            state = yield from self._glue_row(state, row)
        for _ in range(_ATTEMPTS):
            # Grasp the beam at its centre of mass, so that it hangs level.
            com = self._centre_of_mass(state, row)
            blk = self._nearest(state, row, com[0])
            reach = max(0.0, state.get(blk, "half_x") - _FINGER_HALF_WIDTH)
            grasp_x = float(
                np.clip(com[0],
                        state.get(blk, "x") - reach,
                        state.get(blk, "x") + reach))
            result = yield pick(grasp_x, state.get(blk, "y"),
                                state.get(blk, "z") + _GRASP_DZ,
                                state.get(blk, "yaw"), _TRAVEL_Z)
            state = result.state
            if held(state) is None:
                continue
            state = yield from self._lower(state, blk, leg, row)
            if held(state) is None:
                continue
            result = yield self._let_go(state, blk, leg)
            state = result.state
            if result.ok:
                break
        yield wait(_SETTLE_STEPS)

    @staticmethod
    def _let_go(state: State, blk: Object, leg: Object) -> SkillCall:
        """Open the hand, or go down first when the beam is still high."""
        rest = state.get(leg, "z") + state.get(leg, "half_z") + state.get(
            blk, "half_z")
        if state.get(blk, "z") - rest < _TOUCHING:
            return release(_LEG_TRAVEL_Z)
        return place(state.get(blk, "x"), state.get(blk, "y"),
                     rest + hand_above(state, blk) + _DROP,
                     state.get(blk, "yaw"), _LEG_TRAVEL_Z)

    @staticmethod
    def _nearest(state: State, row: Sequence[Object], x: float) -> Object:
        return min(row, key=lambda b: abs(state.get(b, "x") - x))

    def _lower(
            self, state: State, blk: Object, leg: Object,
            row: Sequence[Object]) -> Generator[SkillCall, SkillResult, State]:
        """Set the held beam on the leg, and leave it in the hand.

        Place would press down and open at once, and a beam that hangs a
        little tilted then jumps off the leg. Here the beam levels on
        the leg first. The arm stops some millimetres off, so each move
        corrects the error that the one before left. Only the first move
        goes up to the travel height, because the swing tilts the beam.
        """
        yaw = state.get(blk, "yaw")
        rest = state.get(leg, "z") + state.get(leg, "half_z") + state.get(
            blk, "half_z")
        error = np.zeros(2)
        travel_z = _LEG_TRAVEL_Z
        height = _LOWER_HEIGHT
        for _ in range(_LOWER_MOVES):
            x, y = self._balanced_at(state, blk, leg, row) + error
            result = yield move_to(x, y, rest + height, yaw, travel_z)
            if held(result.state) is None:
                return result.state
            if not result.ok:
                # A tilted beam meets the leg sooner than a level one.
                height += _TILT_STEP
                travel_z = _LEG_TRAVEL_Z
                continue
            result = yield wait(_LOWER_WAIT)
            state = result.state
            miss = self._balanced_at(state, blk, leg, row) - [
                state.get(blk, "x"), state.get(blk, "y")
            ]
            if height < _TOUCHING and np.hypot(*miss) < _BALANCED:
                break
            height = min(height, 0.0)
            error += np.clip(miss, -_LARGEST_FIX, _LARGEST_FIX)
            robot, = objects_of(state, "robot")
            travel_z = state.get(robot, "z") + _LOW_LIFT
        return state

    def _glue_row(
            self, state: State,
            row: Sequence[Object]) -> Generator[SkillCall, SkillResult, State]:
        """Wet the right end of every block but the last, then butt the blocks
        together from left to right."""
        bottle, = objects_of(state, "bottle")
        start = (state.get(bottle, "x"), state.get(bottle, "y"))
        tall = _ENV.bottle_half_extents[2]
        dry = [b for b in row[:-1] if not self._is_wet(state, b)]
        if dry:
            result = yield pick(*start,
                                state.get(bottle, "z") + _BOTTLE_GRASP_DZ,
                                state.get(bottle, "rot"), _TRAVEL_Z)
            state = result.state
            for blk in dry:
                for _ in range(_ATTEMPTS):
                    result = yield move_to(
                        state.get(blk, "x") + state.get(blk, "half_x"),
                        state.get(blk, "y"),
                        state.get(blk, "z") + state.get(blk, "half_z") +
                        _ENV.dab_margin + tall, 0.0, _TRAVEL_Z)
                    result = yield wait(_ENV.wet_streak_steps + 1)
                    state = result.state
                    if self._is_wet(state, blk):
                        break
            result = yield place(
                *start, _ENV.table_height + tall + _BOTTLE_GRASP_DZ + _DROP,
                0.0, _TRAVEL_Z)
            state = result.state
        for left, blk in zip(row, row[1:]):
            for _ in range(_ATTEMPTS):
                gap = self._gap(state, left, blk)
                if -_ENV.lateral_proj_tol_lo < gap < _ENV.lateral_proj_tol_hi:
                    break
                result = yield pick(state.get(blk, "x"), state.get(blk, "y"),
                                    state.get(blk, "z") + _GRASP_DZ,
                                    state.get(blk, "yaw"), _TRAVEL_Z)
                state = result.state
                if held(state) is None:
                    continue
                result = yield place(
                    state.get(left, "x") + state.get(left, "half_x") +
                    state.get(blk, "half_x") + _JOINT_GAP,
                    state.get(left, "y"), _ENV.table_height +
                    state.get(blk, "half_z") + hand_above(state, blk) + _DROP,
                    0.0, _TRAVEL_Z)
                state = result.state
        result = yield wait(_ENV.cure_threshold + 1)
        return result.state

    @staticmethod
    def _row_order(task: Task) -> List[Object]:
        """The blocks from left to right.

        The chain of the goal gives the order, or the current x where
        any order wins. The block that starts in the front row, where
        the beam is assembled, comes first.
        """
        state = task.init
        blocks = objects_of(state, "block")
        after = {
            atom.objects[0]: atom.objects[1]
            for atom in task.goal if atom.predicate.name == "EndToEnd"
        }
        if not after:
            return sorted(
                blocks,
                key=lambda b:
                (state.get(b, "y") > _FRONT_ROW_Y, state.get(b, "x")))
        row = [b for b in after if b not in after.values()]
        while row[-1] in after:
            row.append(after[row[-1]])
        front = min(blocks, key=lambda b: state.get(b, "y"))
        return row[::-1] if row[-1] == front else row

    @staticmethod
    def _is_wet(state: State, blk: Object) -> bool:
        return state.get(blk, "glue_end_b") > 0.5

    @staticmethod
    def _gap(state: State, left: Object, right: Object) -> float:
        """The free space between two blocks of the row; infinite when they are
        not in line."""
        if abs(state.get(left, "y") - state.get(right, "y")) > \
                _ENV.lateral_perp_tol / 2:
            return np.inf
        return float(
            state.get(right, "x") - state.get(left, "x") -
            state.get(left, "half_x") - state.get(right, "half_x"))

    def _is_one_beam(self, state: State, row: Sequence[Object]) -> bool:
        """Whether every joint is made: in line, closed, and the glue gone."""
        return all(
            abs(self._gap(state, a, b)) < _ENV.lateral_proj_tol_hi
            and not self._is_wet(state, a) for a, b in zip(row, row[1:]))

    def _balanced_at(self, state: State, blk: Object, leg: Object,
                     row: Sequence[Object]) -> np.ndarray:
        """Where the held block goes when the centre of mass of the beam is
        over the leg."""
        grasp = np.array([state.get(blk, "x"), state.get(blk, "y")])
        middle = np.array([state.get(leg, "x"), state.get(leg, "y")])
        return middle + grasp - self._centre_of_mass(state, row)

    @staticmethod
    def _centre_of_mass(state: State, row: Sequence[Object]) -> np.ndarray:
        """The centre of mass of the beam in the table plane."""
        mass = np.array([
            state.get(b, "half_x") *
            _ENV.material_density_scale(int(state.get(b, "material")))
            for b in row
        ])
        xy = np.array([[state.get(b, "x"), state.get(b, "y")] for b in row])
        return mass @ xy / mass.sum()
