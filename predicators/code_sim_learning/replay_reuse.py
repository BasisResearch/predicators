"""Reuse of a fit's replays between parameter points that cannot differ on them
(``code_sim_learning_reuse_replays``).

A replay is deterministic: a fresh world, one start, one action list. So its
result depends on a parameter only if the replay read it. A recording is
replayed in segments, and most mechanisms are at work in few of them: no
segment before the faucet runs reads the fill rate. Moving such a parameter
alone, as a grid sweep and a finite-difference Jacobian do, gives the same
replay again.

Each replay therefore records the parameters it read, and its residual terms
stand for every later point that agrees on those. The terms are the ones the
replay would give, to the bit. Reads are recorded where a scene model keeps
its declared parameters; any other parameter counts as read, and a model that
changes how its parameters are stored is replayed every time.
"""
from __future__ import annotations

import contextlib
import functools
import logging
import os
import pickle
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, FrozenSet, Iterator, List, NamedTuple, \
    Optional, Set, Tuple

import numpy as np

from predicators.code_sim_learning.config import SysIdConfig
from predicators.code_sim_learning.physics_reuse import PhysicsPlan, \
    PhysicsUse, planned_replay
from predicators.code_sim_learning.replay_handling import active_handling

logger = logging.getLogger(__name__)


class TracedParams(dict):
    """Parameter values that record the names read from them.

    A call that reads the values as a whole counts as a read of each.
    """

    def __init__(self, values: Dict[str, float], reads: Set[str]) -> None:
        super().__init__(values)
        self.reads = reads
        self.recording = True

    def _all(self) -> None:
        if self.recording:
            self.reads.update(super().keys())

    def __getitem__(self, name: str) -> float:
        if self.recording:
            self.reads.add(name)
        return super().__getitem__(name)

    def get(self, name: str, default: Any = None) -> Any:
        if self.recording:
            self.reads.add(name)
        return super().get(name, default)

    def copy(self) -> "TracedParams":
        """A copy whose reads count as reads of this one."""
        with self.unrecorded():
            out = TracedParams(dict(self.items()), self.reads)
        out.recording = self.recording
        return out

    @contextlib.contextmanager
    def unrecorded(self) -> Iterator[None]:
        """Reads inside do not count."""
        before = self.recording
        self.recording = False
        try:
            yield
        finally:
            self.recording = before

    # Every other way to get at a value. Overriding ``__iter__`` also keeps
    # ``dict(params)`` and ``{**params}`` off CPython's direct copy.
    def __iter__(self) -> Iterator[str]:
        self._all()
        return super().__iter__()

    def __reversed__(self) -> Iterator[str]:
        self._all()
        return super().__reversed__()

    def keys(self) -> Any:
        self._all()
        return super().keys()

    def values(self) -> Any:
        self._all()
        return super().values()

    def items(self) -> Any:
        self._all()
        return super().items()

    def pop(self, *args: Any) -> Any:
        self._all()
        return super().pop(*args)

    def popitem(self) -> Any:
        self._all()
        return super().popitem()

    def setdefault(self, *args: Any) -> Any:
        self._all()
        return super().setdefault(*args)

    def __eq__(self, other: object) -> bool:
        self._all()
        return super().__eq__(other)

    def __ne__(self, other: object) -> bool:
        self._all()
        return super().__ne__(other)

    def __or__(self, other: Any) -> Any:
        return dict(self.items()) | other

    def __ror__(self, other: Any) -> Any:
        return other | dict(self.items())

    def __repr__(self) -> str:
        self._all()
        return super().__repr__()

    def __reduce_ex__(self, protocol: Any) -> Any:
        # Copied with ``copy`` or pickled: a plain dict of the values.
        return dict, (dict(self.items()), )


# The names the replay in progress reads, while one is recorded.
_READS: Optional[Set[str]] = None
# The parameters its world records reads of; None when it records none.
_DECLARED: Optional[FrozenSet[str]] = None


def trace_world(env: Any) -> None:
    """Record the parameter reads of ``env``, the fresh world of the replay in
    progress; nothing when no replay is recorded."""
    global _DECLARED  # pylint: disable=global-statement
    begin = getattr(env, "trace_param_reads", None)
    if _READS is not None and begin is not None:
        _DECLARED = begin(_READS)


class TracedTerms(NamedTuple):
    """One replay's residual terms, the parameters it read, and those whose
    reads its world records (None: none are)."""
    terms: List[float]
    reads: FrozenSet[str]
    declared: Optional[FrozenSet[str]]
    # What it did with a physics recording.
    physics: PhysicsUse = PhysicsUse()


def traced_terms(
    score: Any, states: Any, actions: Any,
    plan: PhysicsPlan = PhysicsPlan()) -> TracedTerms:
    """``score(states, actions)`` with the parameters its replay read, and its
    physics recorded or followed as ``plan`` says."""
    global _READS, _DECLARED  # pylint: disable=global-statement
    _READS, _DECLARED = set(), None
    try:
        terms, use = planned_replay(functools.partial(score, states, actions),
                                    plan)
        return TracedTerms(terms, frozenset(_READS), _DECLARED, use)
    finally:
        _READS, _DECLARED = None, None


# The value of a parameter a point leaves at the model's own.
_UNSET = object()

_Key = Tuple[Any, ...]

# How many physics recordings of a segment a fit keeps, the latest ones.
_RECORDINGS_PER_SEGMENT = 12

_Point = Dict[str, float]


@dataclass
class SegmentPhysics:
    """The physics recordings of one segment, and which replays use them.

    A recording pays off where later points differ from it only in parameters
    that change no engine call. Which those are differs between segments, so
    it is learned from the replays that follow. A parameter that changes the
    calls is a motion parameter here; points that agree on all of those share
    a recording.

    Whether that saves time differs too: many small engine calls cost more to
    record than to make. So replays are timed, and a segment stops using
    recordings once they have cost it more than they saved by about one plain
    replay per parameter, which is what learning the motion parameters takes.
    These choices only decide what a replay costs, never its result.
    """
    folder: str
    # Per parameter: replays that moved it alone and followed to the end, and
    # those that had to go on with the engine.
    _tally: Dict[str, List[int]] = field(default_factory=dict)
    # The recordings, by the point each was made at, oldest first.
    _files: "OrderedDict[Tuple[Tuple[str, float], ...], str]" = field(
        default_factory=OrderedDict)
    # The motion values of the replays so far, for the motion parameters
    # they were noted under.
    _visited: Set[Tuple[Any, ...]] = field(default_factory=set)
    _visited_under: Tuple[str, ...] = ()
    # The motion values being recorded in the wave in progress.
    _pending: Set[Tuple[Any, ...]] = field(default_factory=set)
    _made: int = 0
    # The count and total time of the replays that used no recording, and
    # what the others have lost against those since they last broke even.
    _plain: int = 0
    _plain_seconds: float = 0.0
    _loss: float = 0.0
    # Recordings do not pay here, or a replay made a call that cannot be
    # recorded.
    _stopped: bool = False

    def _motion(self, point: _Point) -> Tuple[str, ...]:
        """The parameters that change the calls.

        Following in vain costs about a third of what following saves,
        so one that is followed now and then is not among them.
        """
        tally = self._tally
        return tuple(
            name for name in sorted(point)
            if name in tally and tally[name][1] >= 2 + 3 * tally[name][0])

    def plan(self, point: _Point, alone: bool) -> PhysicsPlan:
        """How the replay at ``point`` uses recordings; ``alone`` when it is
        the only point scored now, as the centre of a search step is."""
        motion = self._motion(point)
        if self._stopped or len(motion) == len(point):
            return PhysicsPlan()
        values = tuple(point[name] for name in motion)
        items = set(point.items())
        near = [
            at for at in self._files
            if all((name, value) in at for name, value in zip(motion, values))
        ]
        if near:
            best = min(reversed(near), key=lambda at: len(items ^ set(at)))
            return PhysicsPlan(follow=self._files[best])
        if self._visited_under != motion:
            self._visited, self._visited_under = set(), motion
        # Most points of a sweep move one parameter and are not returned to:
        # their motion is recorded when it is asked for again.
        again = values in self._visited
        self._visited.add(values)
        if values in self._pending or \
                not (again or alone or not self._made):
            return PhysicsPlan()
        self._pending.add(values)
        self._made += 1
        return PhysicsPlan(
            save=os.path.join(self.folder, f"{id(self)}_{self._made}.calls"))

    def note(self, point: _Point, plan: PhysicsPlan, use: PhysicsUse) -> None:
        """Learn from a replay that ran as ``plan`` said."""
        if plan == PhysicsPlan():
            self._plain += 1
            self._plain_seconds += use.seconds
        elif self._plain:
            plain = self._plain_seconds / self._plain
            self._loss = max(0.0, self._loss + use.seconds - plain)
            if self._loss > len(point) * plain:
                self._stopped = True
        if plan.follow is not None:
            at = next((a for a, f in self._files.items() if f == plan.follow),
                      None)
            if at is None:
                return
            moved = {name for name, _ in set(point.items()) ^ set(at)}
            if use.followed or len(moved) == 1:
                for name in moved:
                    self._tally.setdefault(
                        name, [0, 0])[0 if use.followed else 1] += 1
        elif plan.save is not None:
            if use.saved:
                self._files[tuple(sorted(point.items()))] = plan.save
            else:
                self._stopped = True

    def begin_wave(self) -> None:
        """Drop the oldest recordings, while no replay uses them."""
        self._pending.clear()
        while len(self._files) > _RECORDINGS_PER_SEGMENT:
            _, path = self._files.popitem(last=False)
            os.remove(path)


@dataclass
class ReplayStore:
    """The replays of one fit, by what they depend on."""
    # (scoring key, trajectory) -> the read sets seen, each with the terms
    # at the values read.
    _seen: Dict[_Key, Dict[Tuple[str, ...],
                           Dict[Tuple[Any, ...],
                                np.ndarray]]] = field(default_factory=dict)
    # The objects the keys name by id, kept so that no id is used again.
    _held: Dict[int, Any] = field(default_factory=dict)
    # Where physics recordings go; None when replays record none.
    recordings: Optional[str] = None
    _physics: Dict[_Key, SegmentPhysics] = field(default_factory=dict)
    replayed: int = 0
    reused: int = 0
    followed: int = 0
    recorded: int = 0

    def scoring_key(self, base_env: Any, residual_features: Any, scaling: Any,
                    config: SysIdConfig, physical: Dict[str, float]) -> _Key:
        """What the terms depend on beside the point and the trajectory; how
        replays start and what they follow is part of it
        (:mod:`~predicators.code_sim_learning.replay_handling`)."""
        self._held[id(base_env)] = base_env
        return (id(base_env), pickle.dumps(
            (residual_features, scaling)), repr(replace(config,
                                                        deadline=None)),
                active_handling(), tuple(sorted(physical)))

    def find(self, key: _Key, states: Any, actions: Any,
             physical: Dict[str, float]) -> Optional[np.ndarray]:
        """The terms of an earlier replay of this trajectory that read no value
        ``physical`` changes, or None."""
        seen = self._seen.get((key, id(states), id(actions)), {})
        for names, by_values in seen.items():
            terms = by_values.get(
                tuple(physical.get(name, _UNSET) for name in names))
            if terms is not None:
                self.reused += 1
                return terms
        return None

    def plan(self, states: Any, actions: Any, physical: Dict[str, float],
             alone: bool) -> PhysicsPlan:
        """How a replay uses physics recordings (:class:`SegmentPhysics`)."""
        if self.recordings is None:
            return PhysicsPlan()
        self._held[id(states)] = states
        self._held[id(actions)] = actions
        segment = self._physics.setdefault(
            (active_handling(), id(states), id(actions)),
            SegmentPhysics(self.recordings))
        return segment.plan(physical, alone)

    def begin_wave(self) -> None:
        """Get ready to plan the next replays, while none runs."""
        for segment in self._physics.values():
            segment.begin_wave()

    def add(self, key: _Key, states: Any, actions: Any, physical: Dict[str,
                                                                       float],
            traced: TracedTerms, plan: PhysicsPlan) -> None:
        """Keep a replay's terms."""
        self.replayed += 1
        self.followed += traced.physics.followed
        self.recorded += traced.physics.saved
        self._held[id(states)] = states
        self._held[id(actions)] = actions
        if self.recordings is not None:
            self._physics[(active_handling(), id(states),
                           id(actions))].note(physical, plan, traced.physics)
        # A parameter whose reads are not recorded counts as read.
        unseen = set(physical) - (traced.declared or frozenset())
        read = tuple(sorted(traced.reads | unseen))
        self._seen.setdefault((key, id(states), id(actions)), {}).setdefault(
            read, {})[tuple(physical.get(name, _UNSET)
                            for name in read)] = np.asarray(traced.terms,
                                                            dtype=float)


_STORE: Optional[ReplayStore] = None


def active_store() -> Optional[ReplayStore]:
    """The store of the fit in progress, or None."""
    return _STORE


@contextlib.contextmanager
def reuse_replays(enabled: bool,
                  record_physics: bool = False) -> Iterator[None]:
    """Reuse replays between the parameter points scored inside, and with
    ``record_physics`` also the physics of a replay whose parameters changed
    (:mod:`~predicators.code_sim_learning.physics_reuse`)."""
    global _STORE  # pylint: disable=global-statement
    if not enabled or _STORE is not None:
        yield
        return
    with tempfile.TemporaryDirectory(prefix="replay_physics_") as folder:
        _STORE = ReplayStore(recordings=folder if record_physics else None)
        try:
            yield
        finally:
            store, _STORE = _STORE, None
            logger.info(
                "Rollout sysID replay reuse: %d replays run, %d taken from "
                "one that read none of the changed parameters. %d of those "
                "run took all their physics from one of %d recordings.",
                store.replayed, store.reused, store.followed, store.recorded)
