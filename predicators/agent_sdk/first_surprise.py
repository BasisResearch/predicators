"""The first surprise of a real plan (``continual_stop_at_surprise``).

A surprise is a yes-or-no fact on which every draw of a plan's rehearsal
agreed after a line, and which the real level contradicts after that
line. The real side is read from the observations alone. A predicate
that reads the model's memory is left out: its real value would be the
model's own inference, not an observation.
"""
from __future__ import annotations

import copy
from typing import Callable, ContextManager, Dict, List, NamedTuple, \
    Optional, Sequence, Set

from predicators import utils
from predicators.structs import GroundAtom, Predicate, State

Scope = Callable[[Dict[str, float]], ContextManager[None]]


class Surprise(NamedTuple):
    """What the real level contradicts: the atoms every draw left true and the
    observations show false, and the reverse."""
    missing: List[GroundAtom]
    unexpected: List[GroundAtom]

    def __bool__(self) -> bool:
        return bool(self.missing or self.unexpected)

    def describe(self) -> str:
        """Each contradicted atom, in words."""
        return "; ".join(
            [f"{atom} is false (true in every draw)"
             for atom in self.missing] + [
                 f"{atom} is true (false in every draw)"
                 for atom in self.unexpected
             ])


def observable_predicates(predicates: Set[Predicate]) -> Set[Predicate]:
    """The predicates that read the state alone, not the model's memory."""
    return {pred for pred in predicates if not pred.reads_latent}


def _atoms(state: State, predicates: Set[Predicate], scope: Optional[Scope],
           params: Optional[Dict[str, float]]) -> Set[GroundAtom]:
    """The atoms of ``predicates`` in ``state`` without its memory, read under
    one draw's parameters."""
    bare = copy.copy(state)
    bare.latent = None
    if scope is None or params is None:
        return utils.abstract(bare, predicates)
    with scope(params):
        return utils.abstract(bare, predicates)


def find_surprise(predicted: Sequence[Optional[State]],
                  params: Sequence[Optional[Dict[str, float]]],
                  observed: Sequence[State],
                  predicates: Set[Predicate],
                  scope: Optional[Scope] = None) -> Optional[Surprise]:
    """What the observations contradict of what every draw agreed on.

    ``predicted`` is each draw's state after the line, ``params`` the
    draws' parameters, and ``observed`` one draw per rehearsal draw of
    the state the observations show. A fact counts only when all of
    ``observed`` contradict it, so neither noise nor an uncertain
    threshold makes a surprise. None when a draw did not run the line
    cleanly: the draws then did not agree on what follows it.
    """
    if len(predicted) < 2 or not observed:
        return None
    states = [state for state in predicted if state is not None]
    if len(states) < len(predicted):
        return None
    facts = observable_predicates(predicates)
    own = [params[k] if k < len(params) else None for k in range(len(states))]
    model = [_atoms(s, facts, scope, p) for s, p in zip(states, own)]
    real = [
        _atoms(state, facts, scope, own[k % len(own)])
        for k, state in enumerate(observed)
    ]
    agreed: Set[GroundAtom] = set.intersection(*model)
    possible = {atom for atoms in model for atom in atoms}
    seen: Set[GroundAtom] = set.intersection(*real)
    maybe = {atom for atoms in real for atom in atoms}
    return Surprise(sorted(agreed - maybe, key=str),
                    sorted(seen - possible, key=str))
