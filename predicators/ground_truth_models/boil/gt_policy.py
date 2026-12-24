"""The ground-truth policy of the boil domain (Boil).

One jug at a time: fill it at the faucet, boil it on the burner, and set it
aside if another jug still needs the burner. The burner is turned on once
and turned off when the last jug has boiled.

What the policy knows and an agent has to learn: where the spout pours, how
fast a jug fills, from which level it counts as full, at which level it
overflows, and that only a full jug heats. It spills no water at all, so it
also wins with ``boil_spill_grace_steps`` at 0.
"""
from typing import Generator, Set, Tuple

import numpy as np

from predicators.envs.pybullet_boil import PyBulletBoilEnv
from predicators.ground_truth_models.gt_policy import GroundTruthPolicy, \
    PolicyStuck, SkillCall, SkillProgram, SkillResult, held, move_to, \
    objects_of, pick, place, push, release, wait
from predicators.settings import CFG
from predicators.structs import Object, State, Task

_ENV = PyBulletBoilEnv
# A sub-program that returns the state it ends in.
_Part = Generator[SkillCall, SkillResult, State]

# Travel heights of the hand: over a jug on the shelf (tried in this order),
# and over the table.
# The arm reaches the far end of the shelf only at the lower ones.
_SHELF_TRAVEL_ZS = (0.78, 0.74, 0.70, 0.72)
_TABLE_TRAVEL_Z = 0.66
# The hand closes on the handle this far above the jug's bottom. The handle
# is the same on jugs of every height.
_GRIP_Z = 0.088
_GRIP_FINGERS = 0.03
# A jug passes the first point on its way to the spout and the second on its
# way back, at this height of its centre and of the hand. The second is
# farther from the shelf, so that the arm does not touch a jug there.
_BESIDE_SPOUT = (0.90, 1.40)
_FROM_SPOUT = (0.90, 1.30)
_LOW_JUG_Z = 0.50
_LOW_TRAVEL_Z = 0.53
# The hand opens this far above the height at which it closed.
_DROP = 0.004
# A switch push starts this far from the switch, on the side it leaves, and
# goes on past the far end of its travel.
_SWITCH_BEHIND = 0.05
_SWITCH_STROKE = 0.14
_SWITCH_Z = 0.13
_SWITCH_TRAVEL_Z = 0.62
# The faucet's switch is pushed from just above it and only as far as it
# takes to flip, because the shortest jug overflows about 40 steps after the
# water starts.
_FAUCET_TRAVEL_Z = 0.54
_FAUCET_STROKE = 0.10
# Steps that the water still runs once the push that closes the faucet has
# started, with the hand already waiting at the start of that push.
_FAUCET_OFF_LAG = 3
# Share of the room between "counts as full" and "overflows" to aim for.
_FILL_AIM = 0.5
# Where a boiled jug is set aside: in front of the shelf, clear of the
# burner, of both switches and of the way to the spout.
_ASIDE = ((0.46, 1.33), (0.84, 1.20))
# At most this many short waits for a jug to boil.
_BOIL_WAITS = 20
# A jug this near to its target is in place.
_PLACED_TOL = 0.02
_ATTEMPTS = 4


class BoilGroundTruthPolicy(GroundTruthPolicy):
    """Fill and boil the jugs one after another."""

    @classmethod
    def get_env_names(cls) -> Set[str]:
        return {"pybullet_boil"}

    def program(self, task: Task) -> SkillProgram:
        state = task.init
        burner = objects_of(state, "burner")[0]
        faucet, = objects_of(state, "faucet")
        # The jug nearest to the spout goes first, so that no other jug
        # stands in the way of one that leaves the shelf.
        jugs = sorted(objects_of(state, "jug"),
                      key=lambda j: -state.get(j, "x"))
        burner_xy = (state.get(burner, "x"), state.get(burner, "y"))
        aside = list(_ASIDE)
        for i, jug in enumerate(jugs):
            if not self._is_full(state, jug):
                spout = self._spout_xy(state, faucet)
                state = yield from self._carry(state, jug, spout, True)
                state = yield from self._fill(state, jug, faucet)
            if not self._has_boiled(state, jug):
                state = yield from self._carry(state, jug, burner_xy)
                state = yield from self._switch(state, burner, True)
                for _ in range(_BOIL_WAITS):
                    if self._has_boiled(state, jug):
                        break
                    result = yield wait(5)
                    state = result.state
            if i < len(jugs) - 1:
                state = yield from self._carry(state, jug, aside.pop(0))
        for burner in objects_of(state, "burner"):
            state = yield from self._switch(state, burner, False)
        yield wait(5)

    # -- Parts -----------------------------------------------------------

    def _carry(self,
               state: State,
               jug: Object,
               target: Tuple[float, float],
               under_spout: bool = False) -> _Part:
        """Take ``jug`` by its handle and set it down at ``target``.

        The spout hangs over its target, so a jug goes in and out of
        there level and low, by way of a point beside it.
        """
        for shelf_travel in _SHELF_TRAVEL_ZS:
            base = state.get(jug, "z") - _ENV.jug_height / 2
            on_shelf = base > _ENV.table_height + CFG.boil_shelf_height / 2
            leaves_spout = state.get(jug, "x") > _BESIDE_SPOUT[0] + 0.05
            travel = shelf_travel if on_shelf else _TABLE_TRAVEL_Z
            rot = state.get(jug, "rot")
            if held(state) is None:
                result = yield pick(
                    state.get(jug, "x") + _ENV.jug_handle_offset * np.cos(rot),
                    state.get(jug, "y") + _ENV.jug_handle_offset * np.sin(rot),
                    base + _GRIP_Z, rot, travel, _GRIP_FINGERS)
                state = result.state
            if held(state) is None:
                continue
            if under_spout or leaves_spout:
                result = yield move_to(
                    *(_BESIDE_SPOUT if under_spout else _FROM_SPOUT),
                    _LOW_JUG_Z, rot, _LOW_TRAVEL_Z if leaves_spout else travel)
                state = result.state
                travel = _LOW_TRAVEL_Z if under_spout else _TABLE_TRAVEL_Z
            result = yield place(*target, _ENV.table_height + _GRIP_Z + _DROP,
                                 rot, travel)
            state = result.state
            if held(state) is not None:
                # The jug touched down before the hand got to its height.
                result = yield release(travel)
                state = result.state
            if np.hypot(
                    state.get(jug, "x") - target[0],
                    state.get(jug, "y") - target[1]) < _PLACED_TOL:
                break
        else:
            raise PolicyStuck(f"{jug.name} did not get to {target}")
        if under_spout:
            # Back the hand out before it rises.
            hand_y = target[1] - _ENV.jug_handle_offset - 0.12
            result = yield move_to(target[0], hand_y, _LOW_TRAVEL_Z,
                                   -np.pi / 2, _LOW_TRAVEL_Z)
            state = result.state
        return state

    def _fill(self, state: State, jug: Object, faucet: Object) -> _Part:
        """Run the faucet until ``jug`` is full, and close it in time.

        The way of the arm to the switch takes a varying number of
        steps. So the hand goes there first, while the water runs. The
        push from there always takes the same time.
        """
        state = yield from self._switch(state, faucet, True)
        x, y, z, yaw, travel, _ = self._switch_push(state, faucet,
                                                    False).params
        del z
        result = yield move_to(x, y, travel, yaw, travel)
        state = result.state
        full = _ENV.jug_filled_volume(state, jug)
        room = _ENV.jug_water_capacity(state, jug) - full
        speed = CFG.boil_water_fill_speed * _ENV.water_height_to_level_ratio
        missing = full + _FILL_AIM * room - state.get(jug, "water_volume")
        steps = int(round(missing / speed)) - _FAUCET_OFF_LAG
        if steps > 0:
            result = yield wait(steps)
            state = result.state
        return (yield from self._switch(state, faucet, False))

    def _switch(self, state: State, device: Object, turn_on: bool) -> _Part:
        """Slide the switch of a burner or of the faucet; +x is on."""
        for _ in range(_ATTEMPTS):
            if (state.get(device, "is_on") > 0.5) == turn_on:
                break
            result = yield self._switch_push(state, device, turn_on)
            state = result.state
        else:
            raise PolicyStuck(f"the switch of {device.name} did not move")
        return state

    @staticmethod
    def _switch_push(state: State, device: Object, turn_on: bool) -> SkillCall:
        switch = _ENV.get_switch(state, device)
        sign = 1.0 if turn_on else -1.0
        travel, stroke = _SWITCH_TRAVEL_Z, _SWITCH_STROKE
        if device.type.name == "faucet":
            travel, stroke = _FAUCET_TRAVEL_Z, _FAUCET_STROKE
        return push(
            state.get(switch, "x") - sign * _SWITCH_BEHIND,
            state.get(switch, "y"), _ENV.table_height + _SWITCH_Z,
            sign * np.pi / 2, travel, stroke)

    # -- Readings ---------------------------------------------------------

    @staticmethod
    def _spout_xy(state: State, faucet: Object) -> Tuple[float, float]:
        """The point on the table under the spout."""
        rot = state.get(faucet, "rot")
        dx, dy = _ENV.faucet_outlet_local_dx, _ENV.faucet_outlet_local_dy
        return (state.get(faucet, "x") + np.cos(rot) * dx - np.sin(rot) * dy,
                state.get(faucet, "y") + np.sin(rot) * dx + np.cos(rot) * dy)

    @staticmethod
    def _is_full(state: State, jug: Object) -> bool:
        return state.get(jug, "water_volume") > _ENV.jug_filled_volume(
            state, jug)

    @staticmethod
    def _has_boiled(state: State, jug: Object) -> bool:
        return state.get(jug, "bubbling_level") >= _ENV.BUBBLING_BOIL_THRESHOLD
