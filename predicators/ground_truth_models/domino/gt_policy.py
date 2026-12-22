"""The ground-truth policy of the domino domain.

Stand a few blue dominoes on a curve from the green domino to the purple
one, then push the green one.

The curve leaves the green domino along its push direction and reaches the
purple one along that domino's own thin axis: a straight line when the two
are in line, a quarter of an ellipse when the chain has to turn. Every blue
domino faces along the curve, so each one falls onto the next.

What the policy knows and an agent has to learn: how far apart the dominoes
can stand at the true friction and still pass the fall on, on a line and in
a turn.
"""
from typing import Generator, List, NamedTuple, Set, Tuple

import numpy as np

from predicators.envs.pybullet_domino.components.domino_component import \
    DominoComponent
from predicators.ground_truth_models.gt_policy import GroundTruthPolicy, \
    PolicyStuck, SkillCall, SkillProgram, SkillResult, hand_above, held, \
    objects_of, pick, place, push, wait
from predicators.structs import Object, State, Task

# The longest space between two dominoes on a line.
_LINE_GAP = 0.1
# Where the two blue dominoes of a turn stand: how far along the push line and
# how far to the side, as parts of the way to the purple domino. They cut the
# corner, because the outside of the turn is often out of reach. The other
# layouts are for when the arm cannot reach the first one.
_TURN_LAYOUTS: Tuple[Tuple[Tuple[float, float], ...], ...] = (
    ((0.36, 0.2), (0.66, 0.55)),
    ((0.33, 0.2), (0.66, 0.5)),
    ((0.36, 0.235), (0.64, 0.5)),
)
# A purple domino closer than this to the push line needs no turn.
_STRAIGHT_OFFSET = 0.035
_GRASP_DZ = 0.045
_FINGERS = 0.03
_DROP = 0.003
_TRAVEL_Z = 0.72
# The push starts this far behind the green domino, at this height.
_PUSH_BACK = 0.05
_PUSH_Z = 0.55
_PUSH_DISTANCE = 0.07
_SETTLE_STEPS = 20
_CASCADE_STEPS = 80
_ATTEMPTS = 3


class _Pose(NamedTuple):
    x: float
    y: float
    yaw: float


class DominoGroundTruthPolicy(GroundTruthPolicy):
    """Build the chain, then push its first domino."""

    @classmethod
    def get_env_names(cls) -> Set[str]:
        return {"pybullet_domino"}

    def program(self, task: Task) -> SkillProgram:
        state = task.init
        # pylint: disable=protected-access
        dominoes = objects_of(state, "domino")
        green, = [
            d for d in dominoes
            if DominoComponent._StartBlock_holds(state, [d])
        ]
        purple, = [
            d for d in dominoes
            if DominoComponent._TargetDomino_holds(state, [d])
        ]
        blues = [
            d for d in dominoes
            if DominoComponent._MovableBlock_holds(state, [d])
        ]
        # pylint: enable=protected-access
        for picks in self._layouts(state, green, purple, len(blues)):
            # From the purple domino back, so that the hand never reaches
            # over a standing one.
            for place_nr, pose in enumerate(picks[::-1]):
                if held(state) is None:
                    blue = self._nearest(state, blues, pose)
                    state = yield from self._grasp(state, blue)
                    blues.remove(blue)
                # A pose that the arm cannot reach fails before any motion.
                # The hand may hold a domino either way round.
                for turn in (0.0, -np.pi if pose.yaw > 0 else np.pi):
                    result = yield place(
                        pose.x, pose.y,
                        task.init.get(blue, "z") + hand_above(state, blue) +
                        _DROP, pose.yaw + turn, _TRAVEL_Z)
                    state = result.state
                    if held(state) is None:
                        break
                else:
                    if place_nr > 0:
                        raise PolicyStuck("no place for a blue domino")
                    break  # nothing stands yet: try the next layout
            else:
                break
        yield wait(_SETTLE_STEPS)
        yaw = self._push_yaw(state, green, purple)
        for _ in range(_ATTEMPTS):
            result = yield push(
                state.get(green, "x") - _PUSH_BACK * np.sin(yaw),
                state.get(green, "y") - _PUSH_BACK * np.cos(yaw), _PUSH_Z, yaw,
                _TRAVEL_Z, _PUSH_DISTANCE)
            state = result.state
            yield wait(_CASCADE_STEPS)

    # ------------------------------------------------------------------
    # Where the blue dominoes stand
    # ------------------------------------------------------------------
    @staticmethod
    def _grasp(state: State,
               blue: Object) -> Generator[SkillCall, SkillResult, State]:
        for _ in range(_ATTEMPTS):
            result = yield pick(
                state.get(blue, "x"), state.get(blue, "y"),
                state.get(blue, "z") + _GRASP_DZ,
                DominoGroundTruthPolicy._half_turn(state.get(blue, "yaw")),
                _TRAVEL_Z, _FINGERS)
            state = result.state
            if held(state) is not None:
                return state
        raise PolicyStuck("no grasp of a blue domino")

    def _layouts(self, state: State, green: Object, purple: Object,
                 n_blue: int) -> List[List[_Pose]]:
        """Places for the blue dominoes, from the green one on: the best layout
        first, then those for when the arm cannot reach it."""
        start = np.array([state.get(green, "x"), state.get(green, "y")])
        end = np.array([state.get(purple, "x"), state.get(purple, "y")])
        yaw = self._push_yaw(state, green, purple)
        ahead = np.array([np.sin(yaw), np.cos(yaw)])
        entry = ((end - start) @ ahead) * ahead
        side = end - start - entry
        if np.linalg.norm(side) > _STRAIGHT_OFFSET:
            chains = [[start + a * entry + b * side for a, b in layout]
                      for layout in _TURN_LAYOUTS if len(layout) <= n_blue]
        else:
            fewest = int(np.ceil(np.linalg.norm(end - start) / _LINE_GAP)) - 1
            chains = [[
                start + (end - start) * (i + 1) / (count + 1)
                for i in range(count)
            ] for count in range(min(fewest, n_blue), n_blue + 1)]
        return [self._face(start, chain, end) for chain in chains]

    def _face(self, start: np.ndarray, chain: List[np.ndarray],
              end: np.ndarray) -> List[_Pose]:
        """Turn each domino along the line from the one before to the one after
        it."""
        points = [start, *chain, end]
        poses = []
        for before, point, after in zip(points, points[1:], points[2:]):
            along = after - before
            poses.append(
                _Pose(float(point[0]), float(point[1]),
                      self._half_turn(-np.arctan2(along[0], along[1]))))
        return poses

    @staticmethod
    def _nearest(state: State, blues: List[Object], pose: _Pose) -> Object:
        return min(blues,
                   key=lambda b: np.hypot(
                       state.get(b, "x") - pose.x,
                       state.get(b, "y") - pose.y))

    @staticmethod
    def _half_turn(yaw: float) -> float:
        """A domino looks the same after half a turn: the yaw within a quarter
        turn of zero."""
        return float((yaw + np.pi / 2) % np.pi - np.pi / 2)

    @staticmethod
    def _push_yaw(state: State, green: Object, purple: Object) -> float:
        """The heading along the thin axis of the green domino that points to
        the side of the purple one, for ``Push``: along (sin, cos)."""
        yaw = -state.get(green, "yaw")
        gap = (state.get(purple, "x") - state.get(green, "x"),
               state.get(purple, "y") - state.get(green, "y"))
        if gap[0] * np.sin(yaw) + gap[1] * np.cos(yaw) < 0:
            yaw += np.pi
        return float((yaw + np.pi) % (2 * np.pi) - np.pi)
