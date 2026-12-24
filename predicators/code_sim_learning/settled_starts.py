"""Recorded starts settled onto their supports, within the observation noise.

An observed pose carries noise, so a resting body can start a replay a
few millimetres inside its support or above it; the engine resolves that
with a push the recording never had. Settling the start first removes
the push. It may only undo what the noise explains
(:func:`limited_settle`).
"""
from __future__ import annotations

import functools
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from predicators.code_sim_learning.rollout_env import RolloutTrajectory, \
    dispose_env
from predicators.observation_noise import ObservationNoise
from predicators.structs import Object, State

# A settled body may differ from its reading by this many noise widths.
_SETTLE_LIMIT = 2.0
# The recorded steps that tell a resting body from a moving one.
_REST_STEPS = 17
# The mean positions of the two halves of those steps differ by at most this
# many standard errors for a resting body.
_REST_ERRORS = 3.0
# The noise width assumed for that test at least, in metres.
_REST_FLOOR = 1e-4


def _turned(delta: float) -> float:
    return float((delta + np.pi) % (2 * np.pi) - np.pi)


def _with_data(state: State, data: Dict[Object, np.ndarray]) -> State:
    out = state.copy()
    for obj, values in data.items():
        out.data[obj] = np.array(values, dtype=float)
    return out


def limited_settle(states: Sequence[State], settled: Dict[str, np.ndarray],
                   noise: ObservationNoise) -> State:
    """``states[0]`` with the poses of its resting bodies as ``settled``.

    A body that moves in the first recorded steps keeps its reading.
    When a resting body settled further than its noise explains, the
    model's scene cannot hold it where it was seen: every body then
    keeps its reading, because the others may have settled against it.
    """
    first = states[0]
    shown = states[:_REST_STEPS]
    data: Dict[Object, np.ndarray] = {}
    for obj in first:
        names = obj.type.feature_names
        if obj.name not in settled or not all(f in names for f in "xyz"):
            continue
        path = np.array([[float(state.get(obj, f)) for f in "xyz"]
                         for state in shown if obj in state.data])
        half = len(path) // 2
        if half >= 2:
            moved = np.linalg.norm(path[half:].mean(0) - path[:half].mean(0))
            if moved > _REST_ERRORS * max(noise.position,
                                          _REST_FLOOR) * np.sqrt(6.0 / half):
                continue
        read = np.asarray(first[obj], dtype=float)
        new = read.copy()
        shift, turn = 0.0, 0.0
        for i, feature in enumerate(names):
            if not noise.is_pose(obj.type, feature):
                continue
            delta = float(settled[obj.name][i]) - float(read[i])
            if feature in "xyz":
                shift = float(np.hypot(shift, delta))
            else:
                delta = _turned(delta)
                turn = max(turn, abs(delta))
            new[i] = read[i] + delta
        if (shift > _SETTLE_LIMIT * noise.position + 1e-9
                or turn > _SETTLE_LIMIT * noise.orientation + 1e-9):
            return first
        data[obj] = new
    return _with_data(first, data)


def settled_starts(factory: Any, trajectories: List[RolloutTrajectory],
                   noise: ObservationNoise) -> List[RolloutTrajectory]:
    """The recordings, each with its start settled once in a world of its own
    (:func:`limited_settle`)."""
    # pylint: disable-next=import-outside-toplevel
    from predicators.agent_sdk.parallel_rollouts import prefetch_parallel

    def settle(start: State) -> Dict[str, np.ndarray]:
        env = factory()
        try:
            done = env.settle_state(start)
            return {
                obj.name: np.asarray(done[obj], dtype=float)
                for obj in done
            }
        finally:
            dispose_env(env)

    jobs = [functools.partial(settle, states[0]) for states, _ in trajectories]
    ready: List[Optional[Dict[str, np.ndarray]]] = prefetch_parallel(
        jobs, "settled starts", quiet=True)
    out = []
    for (states, actions), job, poses in zip(trajectories, jobs, ready):
        start = limited_settle(states,
                               job() if poses is None else poses, noise)
        out.append(([start, *states[1:]], actions))
    return out
