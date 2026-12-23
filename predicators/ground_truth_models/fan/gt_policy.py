"""The ground-truth policy of the fan domain.

Blow the ball to the target in two straight legs: first along x, then
along y. On each leg one fan sets the ball rolling and the opposite fan
stops it.

What the policy knows and an agent has to learn: how fast a fan speeds up
the ball, how fast the ball slows down by itself on the decks and on the
target pad, and how much speed a ramp adds. With these it rolls a leg
forward and picks how long each fan blows. It measures the ball between
the pushes and picks again, so small errors do not add up.

The last deck of a test course has almost no spare length. There the
policy first stops the ball just before the ramp, sees how far the model
was off, and then sends the ball over the ramp as slowly as it can.
"""
from typing import Generator, List, NamedTuple, Optional, Set, Tuple

import numpy as np

from predicators.envs.pybullet_fan import PyBulletFanEnv
from predicators.ground_truth_models.gt_policy import GroundTruthPolicy, \
    PolicyStuck, SkillCall, SkillProgram, SkillResult, move_to, objects_of, \
    push, wait
from predicators.settings import CFG
from predicators.structs import Object, State, Task

# How the ball moves, in m/s^2 and 1/s. A fan pushes with a constant force
# and the ball rolls without slipping, so the acceleration is 5/7 of the
# force over the mass, and the same holds for the slope of a ramp. The two
# drags of the decks and the pad come from runs in the simulator.
_ROLLING = 5 / 7
_GRAVITY = 9.81
_DECK_DRAG = 0.0086
_PAD_DRAG = 0.2
_AIR_DRAG = 0.074
# A smaller space between two decks is no slot.
_MIN_SLOT = 0.002
_STEPS_PER_SECOND = 240 / 20

# The pushes on a switch, from in front of it and from behind it, and where
# the hand waits for each of them. The heights come from runs in the
# simulator: with these the arm goes from switch to switch the short way.
_FRONT_Z = 0.54
_BEHIND_Z = 0.54
_ON_PUSH = dict(y=1.05, z=0.52, yaw=0.0, travel_z=_FRONT_Z, distance=0.07)
_OFF_PUSH = dict(y=1.175, z=0.5, yaw=np.pi, travel_z=_BEHIND_Z, distance=0.07)
_IN_FRONT = dict(y=1.05, z=_FRONT_Z, yaw=0.0, travel_z=_FRONT_Z)
_BEHIND = dict(y=1.175, z=_BEHIND_Z, yaw=np.pi, travel_z=_BEHIND_Z)
# How long the arm takes, in steps: from the start of a push until the switch
# turns, from there to the end of the push, and to the place behind a switch.
_STEPS_TO_ON = 8
_STEPS_AFTER_ON = 6
_STEPS_TO_BEHIND = 17
_STEPS_TO_OFF = 8
_STEPS_AFTER_OFF = 6
_STEPS_TO_NEXT = 6

# The most steps that each motion of a rehearsal takes without a detour.
_DIRECT_STEPS = np.array([30, 9, 18, 20, 18, 9, 18])
_REHEARSALS = 6
_SHORT_PUSH = 0.005

# What the planner tries, in steps: the wait between the pushes that turn on
# the drive and the brake, the wait before the drive goes off, and the wait
# before the brake goes off.
_DRIVE_WAITS = np.arange(0, 51)
_COAST_WAITS = np.arange(0, 81, 3)
_BRAKE_WAITS = np.arange(0, 101, 6)
# The plan has to work when the wind or the arm is a little off.
_WIND_ERRORS = (0.99, 1.01)
_TIMING_ERRORS = (-1, 1)
_HORIZON_STEPS = 420
_LOOK_STEPS = 2
# What a fall costs against a miss in metres, and what each metre costs
# inside the margin of the far edge. A ball that stops short can be rolled
# again.
_FALL_COST = 3.0
_EDGE_COST = 5.0
_EDGE_MARGIN = 0.02
_ON_TARGET = 0.03
_REST_STEPS = 10
_REST_DISTANCE = 0.0005
_MAX_LOOKS = 80
_ATTEMPTS = 15
_SETTLE_STEPS = 30
# On a tight leg: how far past the start of the ramp the first attempt aims,
# and how much farther each later one does. A ball that is too slow rolls back
# and can try again, and one that is too fast is lost. So the first attempt
# stops short, and shows how good the model is.
_FIRST_AIM = -0.002
_AIM_STEP = 0.001
_LONGEST_COAST = 60
_USUAL_COAST = 6


class _Leg(NamedTuple):
    """One straight leg, with positions measured along its direction."""
    axis: int
    sign: float
    goal: float
    edges: np.ndarray  # slope boundaries, ascending
    slopes: np.ndarray  # acceleration in each interval between the edges
    pad: bool  # whether the leg ends on the target pad
    end: float  # the far edge of the decks
    slots: List[Tuple[float, float]]  # middle and width of each open slot


class FanGroundTruthPolicy(GroundTruthPolicy):
    """Drive and brake the ball along x, then along y."""

    @classmethod
    def get_env_names(cls) -> Set[str]:
        return {"pybullet_fan"}

    def program(self, task: Task) -> SkillProgram:
        state = task.init
        target, = objects_of(state, "target")
        for axis, name in enumerate("xy"):
            correction = 0.0
            for attempt in range(_ATTEMPTS):
                ball, = objects_of(state, "ball")
                if abs(state.get(ball, name) -
                       state.get(target, name)) < _ON_TARGET:
                    break
                aim = _FIRST_AIM + _AIM_STEP * attempt
                state, correction = yield from self._roll(
                    state, axis, aim - correction)
        yield wait(_SETTLE_STEPS)

    def _roll(
            self, state: State, axis: int, aim: float
    ) -> Generator[SkillCall, SkillResult, Tuple[State, float]]:
        """Roll the ball along one axis until it rests at the target.

        When the last deck is just long enough, the ball has to come
        over the ramp with almost no speed. The policy then aims for a
        stop ``aim`` metres past the start of the ramp, as if the deck
        went on flat. A ball that does not get there goes back to where
        it started. The result has the distance by which it went farther
        than the model says, so that the next attempt can correct for
        it.
        """
        leg = self._leg(state, axis)
        drive = state.get(self._switch(state, axis, leg.sign), "x")
        brake = state.get(self._switch(state, axis, -leg.sign), "x")
        yield from self._rehearse(drive, brake)
        # Before each later push the hand waits over the switch, so that the
        # push itself is short and always takes the same time.
        start = self._along(state, leg)
        expected = 0.0
        yield push(drive, **_ON_PUSH)
        result = yield move_to(brake, **_IN_FRONT)
        place = self._along(result.state, leg)
        speed = self._speed_from_rest(leg, start, place)
        ramp = self._tight_ramp(leg, place)
        if ramp is None:
            drive_wait = self._plan_drive(leg, place, speed)
        else:
            brake_on = _DRIVE_WAITS + _STEPS_TO_ON
            stops = self._flat_stops(
                leg, place, speed, brake_on, brake_on + _STEPS_AFTER_ON +
                _STEPS_TO_BEHIND + _LOOK_STEPS + _USUAL_COAST + _STEPS_TO_OFF)
            drive_wait = int(np.argmin(np.abs(stops - ramp - aim)))
        if drive_wait > 0:
            yield wait(drive_wait)
        # With both fans on the ball coasts. The brake then works from the
        # step where the drive goes off.
        yield push(brake, **_ON_PUSH)
        result = yield move_to(drive, **_BEHIND)
        place, speed = yield from self._look(result.state, leg)
        if ramp is None:
            coast_wait = self._plan_coast(leg, place, speed)
        else:
            drive_off = np.arange(_LONGEST_COAST) + _STEPS_TO_OFF
            stops = self._flat_stops(leg, place, speed,
                                     np.zeros_like(drive_off), drive_off)
            coast_wait = int(np.argmin(np.abs(stops - ramp - aim)))
            expected = float(stops[coast_wait])
        if coast_wait > 0:
            yield wait(coast_wait)
        yield push(drive, **_OFF_PUSH)
        result = yield move_to(brake, **_BEHIND)
        error = 0.0
        for _ in range(_MAX_LOOKS):
            # Turn the brake off when that is better now than one look later.
            place, speed = yield from self._look(result.state, leg)
            goal = leg.goal
            if speed <= 0 and np.any((place < leg.edges) & (leg.edges < goal)):
                goal = start
                if ramp is not None and not error:
                    # The ball rolls back already. Its speed tells how far
                    # it got.
                    error = place + speed**2 / (
                        2 * (self._wind() - _DECK_DRAG)) - expected
            misses = [
                abs(
                    self._stop(leg, place, speed, _STEPS_TO_OFF + later) -
                    goal) for later in (0, _LOOK_STEPS)
            ]
            if misses[0] <= misses[1]:
                break
            result = yield wait(1)
        result = yield push(brake, **_OFF_PUSH)
        state = result.state
        for _ in range(_MAX_LOOKS):
            before = self._along(state, leg)
            result = yield wait(_REST_STEPS)
            state = result.state
            if abs(self._along(state, leg) - before) < _REST_DISTANCE:
                break
        return state, error

    @staticmethod
    def _rehearse(drive: float,
                  brake: float) -> Generator[SkillCall, SkillResult, None]:
        """Go through the motions of a leg without touching a switch, until the
        arm makes none of them the long way round.

        The arm can reach a pose with different joint angles, and a
        change from one set to another takes long and turns up at random
        times. After it the arm stays with the new angles, so the
        motions with the ball rolling are short.
        """
        for _ in range(_REHEARSALS):
            motions = [
                push(drive, **{
                    **_ON_PUSH, "distance": _SHORT_PUSH
                }),
                move_to(brake, **_IN_FRONT),
                push(brake, **{
                    **_ON_PUSH, "distance": _SHORT_PUSH
                }),
                move_to(drive, **_BEHIND),
                push(drive, **{
                    **_OFF_PUSH, "distance": _SHORT_PUSH
                }),
                move_to(brake, **_BEHIND),
                push(brake, **{
                    **_OFF_PUSH, "distance": _SHORT_PUSH
                }),
            ]
            steps = []
            for motion in motions:
                result = yield motion
                steps.append(result.steps if result.ok else np.inf)
            if np.all(np.array(steps[1:]) <= _DIRECT_STEPS[1:]):
                break

    # ------------------------------------------------------------------
    # What the policy sees
    # ------------------------------------------------------------------
    @staticmethod
    def _along(state: State, leg: _Leg) -> float:
        ball, = objects_of(state, "ball")
        return leg.sign * float(state.get(ball, "xy"[leg.axis]))

    def _look(
            self, state: State, leg: _Leg
    ) -> Generator[SkillCall, SkillResult, Tuple[float, float]]:
        """The place and the speed of the ball along the leg."""
        before = self._along(state, leg)
        result = yield wait(_LOOK_STEPS)
        place = self._along(result.state, leg)
        return place, (place - before) * _STEPS_PER_SECOND / _LOOK_STEPS

    @staticmethod
    def _switch(state: State, axis: int, sign: float) -> Object:
        """The switch of the fans that blow along an axis."""
        for fan in objects_of(state, "fan"):
            rot = state.get(fan, "rot")
            if sign * (np.cos(rot), np.sin(rot))[axis] > 0.9:
                for switch in objects_of(state, "switch"):
                    if state.get(switch, "controls_fan") == state.get(
                            fan, "facing_side"):
                        return switch
        raise PolicyStuck("no fan blows that way")

    @staticmethod
    def _leg(state: State, axis: int) -> _Leg:
        ball, = objects_of(state, "ball")
        target, = objects_of(state, "target")
        name, other = "xy"[axis], "yx"[axis]
        goal = state.get(target, name)
        sign = 1.0 if goal > state.get(ball, name) else -1.0
        across = state.get(ball, other)
        spans: List[Tuple[float, float, float]] = []
        for ramp in objects_of(state, "ramp"):
            length = state.get(ramp, f"{name}_len")
            rot = state.get(ramp, "rot")
            downhill = sign * float((np.cos(rot), np.sin(rot))[axis])
            if abs(downhill) < 0.5 or abs(across - state.get(ramp, other)) > \
                    state.get(ramp, f"{other}_len") / 2:
                continue
            middle = sign * state.get(ramp, name)
            spans.append(
                (middle - length / 2, middle + length / 2, downhill *
                 _ROLLING * _GRAVITY * state.get(ramp, "rise") / length))
        edges: List[float] = []
        slopes = [0.0]
        for low, high, slope in sorted(spans):
            edges += [low, high]
            slopes += [slope, 0.0]
        # The decks end where no deck covers the line of the ball.
        decks = sorted(
            (sign * state.get(deck, name) - state.get(deck, f"{name}_len") / 2,
             sign * state.get(deck, name) + state.get(deck, f"{name}_len") / 2)
            for kind in ("platform", "ramp")
            for deck in objects_of(state, kind)
            if abs(across -
                   state.get(deck, other)) < state.get(deck, f"{other}_len") /
            2)
        end = decks[0][1]
        slots: List[Tuple[float, float]] = []
        for low, high in decks[1:]:
            if low - end > _MIN_SLOT:
                slots.append(((low + end) / 2, low - end))
            end = max(end, high)
        return _Leg(
            axis, sign, sign * goal, np.array(edges), np.array(slopes),
            abs(across - state.get(target, other)) <
            PyBulletFanEnv.pos_gap / 2, end, slots)

    # ------------------------------------------------------------------
    # The model of a leg
    # ------------------------------------------------------------------
    @staticmethod
    def _wind() -> float:
        force = PyBulletFanEnv.exposed_wind_force_magnitude
        if CFG.fan_inertial_transfer:
            force *= 0.2
        return _ROLLING * force / PyBulletFanEnv.ball_mass

    def _speed_from_rest(self, leg: _Leg, start: float, place: float) -> float:
        """The speed of a ball that one fan blew from rest to a place.

        This takes no time, and a look takes two steps. The ball gains
        speed in those, and the short last leg has no room for more.
        """
        speed = 0.0
        for _ in range(5):
            slope = leg.slopes[np.searchsorted(leg.edges, start)]
            gain = self._wind(
            ) + slope - _DECK_DRAG - _AIR_DRAG * speed * 2 / 3
            speed = float(np.sqrt(2 * gain * max(place - start, 0.0)))
        return speed

    def _simulate(self, leg: _Leg, place: np.ndarray, speed: np.ndarray,
                  drive: Tuple[np.ndarray,
                               np.ndarray], brake: Tuple[np.ndarray,
                                                         np.ndarray],
                  wind: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Where the ball stops, and the farthest it gets.

        ``drive`` and ``brake`` are the first and the last step of each
        fan; all arrays have one entry per plan.
        """
        place, speed = place.copy(), speed.copy()
        farthest = place.copy()
        dt = 0.5 / _STEPS_PER_SECOND
        half_pad = PyBulletFanEnv.pos_gap / 2
        for half_step in range(2 * _HORIZON_STEPS):
            step = half_step // 2
            push_now = wind * (((drive[0] <= step) &
                                (step < drive[1])).astype(float) -
                               ((brake[0] <= step) & (step < brake[1])))
            push_now = push_now + leg.slopes[np.searchsorted(leg.edges, place)]
            drag = np.full_like(place, _DECK_DRAG)
            if leg.pad and not CFG.fan_target_pad_rolls_as_deck:
                drag[np.abs(place - leg.goal) < half_pad] = _PAD_DRAG
            moved = speed + (push_now - _AIR_DRAG * speed) * dt
            # The drag stops the ball but never turns it round.
            speed = np.sign(moved) * np.maximum(np.abs(moved) - drag * dt, 0.0)
            before, place = place, place + speed * dt
            for middle, width in leg.slots:
                # The ball dips into the slot. It loses the part of its speed
                # that points into a lip, once at each lip.
                crossed = (before < middle) != (place < middle)
                turn = 2 * np.arcsin(width / 2 / PyBulletFanEnv.ball_radius)
                speed = np.where(crossed, speed * np.cos(turn)**2, speed)
            farthest = np.maximum(farthest, place)
        return place, farthest

    def _stop(self, leg: _Leg, place: float, speed: float,
              brake_steps: int) -> float:
        """Where the ball stops when the brake blows for some more steps."""
        none = np.zeros(1)
        return float(
            self._simulate(leg, np.array([place]), np.array([speed]),
                           (none, none), (none, none + brake_steps),
                           np.array([self._wind()]))[0][0])

    def _miss(self, leg: _Leg, place: float, speed: float, wind: float,
              brake_on: np.ndarray, drive_off: np.ndarray) -> np.ndarray:
        """How far from the goal the ball stops at best, for each time at which
        the brake goes on and each time at which the drive goes off.

        The policy watches the ball while it brakes, so the end of the
        brake is free here.
        """
        shape = (*np.broadcast_shapes(brake_on.shape, drive_off.shape),
                 len(_BRAKE_WAITS))
        start = np.broadcast_to(brake_on[..., None], shape).ravel()
        change = np.broadcast_to(drive_off[..., None], shape).ravel()
        end = change + _STEPS_AFTER_OFF + _STEPS_TO_NEXT + _LOOK_STEPS + \
            _STEPS_TO_OFF + np.broadcast_to(_BRAKE_WAITS, shape).ravel()
        stops, farthest = self._simulate(leg, np.full(len(end), place),
                                         np.full(len(end), speed),
                                         (np.zeros(len(end)), change),
                                         (start, end), np.full(len(end), wind))
        cost = np.abs(stops - leg.goal) + \
            _FALL_COST * (farthest > leg.end) + _EDGE_COST * np.maximum(
                farthest - leg.end + _EDGE_MARGIN, 0.0)
        return cost.reshape(shape).min(axis=-1)

    def _plan_drive(self, leg: _Leg, place: float, speed: float) -> int:
        """How long to wait before the brake goes on, while the drive is on."""
        cost = np.zeros(len(_DRIVE_WAITS))
        for wind_error in _WIND_ERRORS:
            for timing_error in _TIMING_ERRORS:
                brake_on = (_DRIVE_WAITS + _STEPS_TO_ON + timing_error)[:,
                                                                        None]
                drive_off = brake_on + _STEPS_AFTER_ON + _STEPS_TO_BEHIND + \
                    _LOOK_STEPS + _COAST_WAITS[None] + _STEPS_TO_OFF
                cost += self._miss(leg, place, speed,
                                   wind_error * self._wind(), brake_on,
                                   drive_off).min(axis=1)
        return int(_DRIVE_WAITS[int(np.argmin(cost))])

    def _tight_ramp(self, leg: _Leg, place: float) -> Optional[float]:
        """Where the next ramp down starts, if a ball that enters it at rest
        and brakes all the way still gets to the target; else None."""
        ahead = [
            low for low, slope in zip(leg.edges, leg.slopes[1:])
            if low > place and slope > 0
        ]
        if len(ahead) != 1:
            return None
        none = np.zeros(1)
        farthest = self._simulate(leg, np.array([ahead[0] + 1e-4]), none,
                                  (none, none), (none, none + _HORIZON_STEPS),
                                  np.array([self._wind()]))[1]
        return ahead[0] if farthest[0] > leg.goal else None

    def _flat_stops(self, leg: _Leg, place: float, speed: float,
                    brake_on: np.ndarray, drive_off: np.ndarray) -> np.ndarray:
        """Where a ball stops on a flat deck when the drive blows until
        ``drive_off`` and the brake from ``brake_on`` until it stops."""
        flat = leg._replace(slopes=np.zeros_like(leg.slopes))
        zeros = np.zeros(len(drive_off))
        return self._simulate(flat, zeros + place, zeros + speed,
                              (zeros, drive_off),
                              (brake_on, zeros + 2 * _HORIZON_STEPS),
                              zeros + self._wind())[1]

    def _plan_coast(self, leg: _Leg, place: float, speed: float) -> int:
        """How long to wait before the drive goes off, for a ball that rolls
        while both fans are on."""
        cost = np.zeros(len(_COAST_WAITS))
        for wind_error in _WIND_ERRORS:
            for timing_error in _TIMING_ERRORS:
                cost += self._miss(leg, place, speed,
                                   wind_error * self._wind(),
                                   np.zeros(len(_COAST_WAITS)),
                                   _COAST_WAITS + _STEPS_TO_OFF + timing_error)
        return int(_COAST_WAITS[int(np.argmin(cost))])
