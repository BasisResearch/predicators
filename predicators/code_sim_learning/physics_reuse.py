"""Reuse of recorded physics between replays of one segment
(``code_sim_learning_reuse_physics``).

Nearly all of a replay's time is spent inside the physics engine, while many
of a model's parameters only change what its own code computes: how fast a jug
fills changes no motion. The engine is deterministic, so a replay that makes
the same engine calls as an earlier one gets the same answers.

A replay can therefore record every engine call it makes and the answer. A
later replay of the same segment runs the model's code as usual but takes the
engine's answers from the recording, for as long as its calls are the recorded
ones, to the bit. At its first other call, the recorded calls up to there are
made on its own untouched world, which brings that world to the same state, and
the replay goes on with the engine. Its result is the one it would have had
without the recording.

Recordings are files. A forked child writes and reads them itself, so that the
fit's one parent process, which starts every child, never handles their
megabytes. Which replays record and which follow is the fit's choice
(:class:`~predicators.code_sim_learning.replay_reuse.ReplayStore`).
"""
from __future__ import annotations

import contextlib
import marshal
import pickle
import time
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, \
    Tuple, Union

import numpy as np
import pybullet as p

# Engine functions that neither read nor change a world: called directly.
_PURE = frozenset({
    "calculateVelocityQuaternion", "computeProjectionMatrix",
    "computeProjectionMatrixFOV", "computeViewMatrix",
    "computeViewMatrixFromYawPitchRoll", "getAPIVersion",
    "getAxisAngleFromQuaternion", "getAxisDifferenceQuaternion",
    "getDifferenceQuaternion", "getEulerFromQuaternion",
    "getMatrixFromQuaternion", "getQuaternionFromAxisAngle",
    "getQuaternionFromEuler", "getQuaternionSlerp", "invertTransform",
    "isNumpyEnabled", "multiplyTransforms", "rotateVector"
})
# Functions that make or end a world, which a recording cannot stand for.
_WORLDS = frozenset({"connect", "disconnect", "error"})


class _Raised(NamedTuple):
    """The engine refused a call with this message."""
    message: str


# (function name, call as bytes, answer)
_Call = Tuple[str, bytes, Any]


def _plain(value: Any) -> Any:
    """``value`` in built-in types, which marshal writes to the bit."""
    if value is None or type(value) in (float, int, bool, str, bytes):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return float(value)
    if isinstance(value, int):
        return int(value)
    raise TypeError(f"cannot record an engine argument of {type(value)}")


class _Recorder:
    """One replay's engine calls and their answers."""

    def __init__(self, client: int) -> None:
        self.client = client
        self.calls: List[_Call] = []
        self.complete = True

    def call(self, name: str, engine: Callable, args: Tuple,
             kwargs: Dict[str, Any]) -> Any:
        """The engine's answer to one call, recorded."""
        if not self.complete or \
                kwargs.get("physicsClientId", self.client) != self.client:
            # Another world (a planner's), whose state is not recorded.
            return engine(*args, **kwargs)
        try:
            made = _as_bytes(args, kwargs)
        except (TypeError, ValueError):
            self.complete = False
            self.calls = []
            return engine(*args, **kwargs)
        answer = _ask(engine, args, kwargs)
        self.calls.append((name, made, answer))
        return _answered(answer)


class _Follower:
    """One replay's engine calls, answered from ``recording`` while they
    match."""

    def __init__(self, client: int, recording: List[_Call]) -> None:
        self.client = client
        self.recording = recording
        self.at = 0
        self.following = True

    def call(self, name: str, engine: Callable, args: Tuple,
             kwargs: Dict[str, Any]) -> Any:
        """The answer to one call."""
        if not self.following or \
                kwargs.get("physicsClientId", self.client) != self.client:
            return engine(*args, **kwargs)
        if self.at < len(self.recording):
            recorded = self.recording[self.at]
            try:
                same = recorded[0] == name and \
                    recorded[1] == _as_bytes(args, kwargs)
            except (TypeError, ValueError):
                same = False
            if same:
                self.at += 1
                return _answered(recorded[2])
        self._leave()
        return engine(*args, **kwargs)

    def _leave(self) -> None:
        """Bring the world to where the recording has been followed to."""
        self.following = False
        for name, made, _answer in self.recording[:self.at]:
            args, kwargs = marshal.loads(made)
            _ask(_ENGINE[name], args, kwargs)


def _as_bytes(args: Tuple, kwargs: Dict[str, Any]) -> bytes:
    """A call's arguments, equal only for arguments equal to the bit."""
    return marshal.dumps(
        (_plain(args), {k: _plain(v)
                        for k, v in kwargs.items()}), 2)


def _ask(engine: Callable, args: Any, kwargs: Dict[str, Any]) -> Any:
    try:
        return engine(*args, **kwargs)
    except p.error as e:
        return _Raised(str(e))


def _answered(answer: Any) -> Any:
    if isinstance(answer, _Raised):
        raise p.error(answer.message)
    return answer


_ENGINE: Dict[str, Callable] = {
    name: getattr(p, name)
    for name in dir(p) if callable(getattr(p, name))
    and not name.startswith("_") and name not in _PURE and name not in _WORLDS
}


class PhysicsPlan(NamedTuple):
    """How a replay uses recordings: it follows one, makes one, or neither."""
    follow: Optional[str] = None
    save: Optional[str] = None


class PhysicsUse(NamedTuple):
    """What a replay did with its plan."""
    # Every engine answer came from the recording.
    followed: bool = False
    # Its recording is whole and on disk.
    saved: bool = False
    # The CPU time of its physics and of handling its recording.
    seconds: float = 0.0


# The plan of the replay in progress, and what it did.
_PLAN = PhysicsPlan()
_USE = PhysicsUse()


def planned_replay(job: Callable[[], Any],
                   plan: PhysicsPlan) -> Tuple[Any, PhysicsUse]:
    """``job()``, a replay in a fresh world, with its physics recorded to or
    taken from the file ``plan`` names."""
    global _PLAN, _USE  # pylint: disable=global-statement
    _PLAN, _USE = plan, PhysicsUse()
    try:
        out = job()
        return out, _USE
    finally:
        _PLAN, _USE = PhysicsPlan(), PhysicsUse()


@contextlib.contextmanager
def replay_physics(client: int) -> Iterator[None]:
    """Record or follow the engine calls made inside on the fresh world
    ``client``, as the replay in progress plans; else nothing."""
    global _USE  # pylint: disable=global-statement
    plan = _PLAN
    begin = time.process_time()
    session: Union[_Recorder, _Follower]
    if plan.follow is not None:
        with open(plan.follow, "rb") as f:
            session = _Follower(client, pickle.load(f))
    elif plan.save is not None:
        session = _Recorder(client)
    else:
        yield
        _USE = PhysicsUse(seconds=time.process_time() - begin)
        return

    def stand_in(name: str, engine: Callable) -> Callable:
        return lambda *args, **kwargs: session.call(name, engine, args, kwargs)

    for name, engine in _ENGINE.items():
        setattr(p, name, stand_in(name, engine))
    try:
        yield
    finally:
        for name, engine in _ENGINE.items():
            setattr(p, name, engine)
    followed = isinstance(session, _Follower) and session.following
    saved = isinstance(session, _Recorder) and session.complete
    if saved:
        assert isinstance(session, _Recorder) and plan.save is not None
        with open(plan.save, "wb") as out:
            pickle.dump(session.calls, out, protocol=4)
    _USE = PhysicsUse(followed, saved, time.process_time() - begin)
