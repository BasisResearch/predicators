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
import pickle
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, FrozenSet, Iterator, List, NamedTuple, \
    Optional, Set, Tuple

import numpy as np

from predicators.code_sim_learning.config import SysIdConfig
from predicators.code_sim_learning.physics_reuse import PhysicsRecord, \
    recorded_replay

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
    # What it did with the engine, where physics is recorded.
    physics: Optional[PhysicsRecord] = None


def traced_terms(score: Any,
                 states: Any,
                 actions: Any,
                 record_physics: bool = False,
                 follow: Optional[bytes] = None) -> TracedTerms:
    """``score(states, actions)`` with the parameters its replay read, and its
    physics recorded and taken from ``follow`` with ``record_physics``."""
    global _READS, _DECLARED  # pylint: disable=global-statement
    _READS, _DECLARED = set(), None
    try:
        physics: Optional[PhysicsRecord] = None
        if record_physics:
            terms, physics = recorded_replay(
                functools.partial(score, states, actions), follow)
        else:
            terms = score(states, actions)
        return TracedTerms(terms, frozenset(_READS), _DECLARED, physics)
    finally:
        _READS, _DECLARED = None, None


# The value of a parameter a point leaves at the model's own.
_UNSET = object()

_Key = Tuple[Any, ...]

# How many physics recordings of a segment a fit keeps, the latest ones.
_RECORDINGS_PER_SEGMENT = 12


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
    # Whether replays record their physics, and per trajectory the latest
    # recordings by the point they were made at.
    record_physics: bool = False
    _physics: Dict[_Key, "OrderedDict[Tuple[Tuple[str, float], ...], bytes]"] \
        = field(default_factory=dict)
    replayed: int = 0
    reused: int = 0
    followed: int = 0

    def scoring_key(self, base_env: Any, residual_features: Any, scaling: Any,
                    config: SysIdConfig, physical: Dict[str, float]) -> _Key:
        """What the terms depend on beside the point and the trajectory."""
        self._held[id(base_env)] = base_env
        return (id(base_env), pickle.dumps((residual_features, scaling)),
                repr(replace(config, deadline=None)), tuple(sorted(physical)))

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

    def recording(self, states: Any, actions: Any,
                  physical: Dict[str, float]) -> Optional[bytes]:
        """The physics to follow at ``physical``: the recording made at the
        point that differs from it in the fewest parameters, the latest of
        those."""
        kept = self._physics.get((id(states), id(actions)))
        if not kept:
            return None
        point = set(physical.items())
        return kept[min(reversed(kept), key=lambda at: len(point ^ set(at)))]

    def add(self, key: _Key, states: Any, actions: Any,
            physical: Dict[str, float], traced: TracedTerms) -> None:
        """Keep a replay's terms."""
        self.replayed += 1
        self._held[id(states)] = states
        self._held[id(actions)] = actions
        if traced.physics is not None:
            if traced.physics.calls is None:
                self.followed += 1
            else:
                kept = self._physics.setdefault((id(states), id(actions)),
                                                OrderedDict())
                kept[tuple(sorted(physical.items()))] = traced.physics.calls
                if len(kept) > _RECORDINGS_PER_SEGMENT:
                    kept.popitem(last=False)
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
    _STORE = ReplayStore(record_physics=record_physics)
    try:
        yield
    finally:
        store, _STORE = _STORE, None
        logger.info(
            "Rollout sysID replay reuse: %d replays run, %d taken from one "
            "that read none of the changed parameters. %d of those run took "
            "all their physics from a recording.", store.replayed,
            store.reused, store.followed)
