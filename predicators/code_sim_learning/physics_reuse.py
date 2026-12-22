"""Reuse of recorded physics between replays of one segment
(``code_sim_learning_reuse_physics``).

Nearly all of a replay's time is spent inside the physics engine, while many
of a model's parameters only change what its own code computes: how fast a jug
fills changes no motion. The engine is deterministic, so a replay that makes
the same engine calls as an earlier one gets the same answers.

A replay therefore records every engine call it makes and the answer. A later
replay of the same segment runs the model's code as usual but takes the
engine's answers from the recording, for as long as its calls are the recorded
ones, to the bit. At its first other call, the recorded calls up to there are
made on its own untouched world, which brings that world to the same state, and
the replay goes on with the engine. Its result is the one it would have had
without the recording.
"""
from __future__ import annotations

import contextlib
import logging
import marshal
import pickle
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, \
    Tuple

import numpy as np
import pybullet as p

logger = logging.getLogger(__name__)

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


class _Session:
    """One replay's engine calls, answered from ``recording`` while they
    match."""

    def __init__(self, client: int, recording: List[_Call]) -> None:
        self.client = client
        self.recording = recording
        self.calls: List[_Call] = []
        self.following = bool(recording)
        self.recordable = True

    def call(self, name: str, engine: Callable, args: Tuple,
             kwargs: Dict[str, Any]) -> Any:
        """The answer to one call."""
        if kwargs.get("physicsClientId", self.client) != self.client:
            # Another world (a planner's), whose state is not recorded.
            return engine(*args, **kwargs)
        try:
            made = marshal.dumps(
                (_plain(args), {k: _plain(v)
                                for k, v in kwargs.items()}), 2)
        except (TypeError, ValueError):
            self.leave()
            self.recordable = False
            return engine(*args, **kwargs)
        if self.following:
            at = len(self.calls)
            if at < len(self.recording):
                recorded = self.recording[at]
                if recorded[0] == name and recorded[1] == made:
                    self.calls.append(recorded)
                    return _answered(recorded[2])
            self.leave()
        answer = _ask(engine, args, kwargs)
        if self.recordable:
            self.calls.append((name, made, answer))
        return _answered(answer)

    def leave(self) -> None:
        """Bring the world to where the recording has been followed to."""
        if not self.following:
            return
        self.following = False
        for name, made, _answer in self.calls:
            args, kwargs = marshal.loads(made)
            _ask(_ENGINE[name], args, kwargs)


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


class PhysicsRecord(NamedTuple):
    """What a replay did with the engine."""
    # Its calls, pickled; None when every one came from the recording.
    calls: Optional[bytes]


# What the replay in progress may follow, and what it did.
_FOLLOW: Optional[bytes] = None
_ACTIVE = False
_RECORD: Optional[PhysicsRecord] = None


def recorded_replay(job: Callable[[], Any],
                    follow: Optional[bytes]) -> Tuple[Any, PhysicsRecord]:
    """``job()``, a replay in a fresh world, with its physics recorded and
    taken from the recording ``follow`` where it can be."""
    global _ACTIVE, _FOLLOW, _RECORD  # pylint: disable=global-statement
    _ACTIVE, _FOLLOW, _RECORD = True, follow, None
    try:
        out = job()
        return out, _RECORD or PhysicsRecord(None)
    finally:
        _ACTIVE, _FOLLOW, _RECORD = False, None, None


@contextlib.contextmanager
def replay_physics(client: int) -> Iterator[None]:
    """Record the engine calls made inside on the fresh world ``client``;
    nothing outside :func:`recorded_replay`."""
    global _RECORD  # pylint: disable=global-statement
    if not _ACTIVE:
        yield
        return
    session = _Session(client, pickle.loads(_FOLLOW) if _FOLLOW else [])

    def stand_in(name: str, engine: Callable) -> Callable:
        return lambda *args, **kwargs: session.call(name, engine, args, kwargs)

    for name, engine in _ENGINE.items():
        setattr(p, name, stand_in(name, engine))
    try:
        yield
    finally:
        for name, engine in _ENGINE.items():
            setattr(p, name, engine)
    if not session.following and session.recordable:
        _RECORD = PhysicsRecord(pickle.dumps(session.calls, protocol=4))
