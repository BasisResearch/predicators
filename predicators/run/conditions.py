"""The conditions a plan line puts on its own skill.

A plan line names what should hold when its skill starts and on every
step while it runs, beside the outcome it expects. The real skill loop
checks them and stops the skill when one fails; a rehearsal scores them
on each draw.
"""
from dataclasses import dataclass
from typing import FrozenSet, Iterable, List, Set

from predicators.structs import GroundAtom

# A condition's kinds, in the order a line runs through them.
START, DURING, END = "start", "during", "end"

# A during-condition stops the skill once it has failed on this many steps
# in a row: the atoms are read on the agent's view of the scene, and one
# frame's noise can flip an atom near its threshold.
DURING_PATIENCE = 2


def condition_text(atom: GroundAtom, absent: bool) -> str:
    """How a condition on ``atom`` reads in a plan line and a report."""
    return f"NOT {atom}" if absent else str(atom)


@dataclass(frozen=True)
class Conditions:
    """What a plan line says holds when its skill starts (``start``, and
    ``start_absent`` for atoms that do not hold) and on every step while it
    runs (``during``, ``during_absent``)."""
    start: FrozenSet[GroundAtom] = frozenset()
    start_absent: FrozenSet[GroundAtom] = frozenset()
    during: FrozenSet[GroundAtom] = frozenset()
    during_absent: FrozenSet[GroundAtom] = frozenset()

    def __bool__(self) -> bool:
        return bool(self.start or self.start_absent or self.during
                    or self.during_absent)

    def broken_start(self, atoms: Set[GroundAtom]) -> List[str]:
        """The start conditions that do not hold on ``atoms``, as text."""
        return _broken(self.start, self.start_absent, atoms)

    def broken_during(self, atoms: Set[GroundAtom]) -> List[str]:
        """The during-conditions that do not hold on ``atoms``, as text."""
        return _broken(self.during, self.during_absent, atoms)

    def texts(self, kind: str) -> List[str]:
        """Every condition of ``kind`` (``START`` or ``DURING``), as text."""
        required, absent = ((self.start,
                             self.start_absent) if kind == START else
                            (self.during, self.during_absent))
        return (sorted(condition_text(a, False) for a in required) +
                sorted(condition_text(a, True) for a in absent))

    def without(self, kind: str, dropped: Iterable[str]) -> "Conditions":
        """These conditions less the ones of ``kind`` whose text is in
        ``dropped``."""
        gone = set(dropped)

        def kept(atoms: FrozenSet[GroundAtom],
                 absent: bool) -> FrozenSet[GroundAtom]:
            return frozenset(a for a in atoms
                             if condition_text(a, absent) not in gone)

        if kind == START:
            return Conditions(kept(self.start, False),
                              kept(self.start_absent, True), self.during,
                              self.during_absent)
        return Conditions(self.start, self.start_absent,
                          kept(self.during, False),
                          kept(self.during_absent, True))


def _broken(required: FrozenSet[GroundAtom], absent: FrozenSet[GroundAtom],
            atoms: Set[GroundAtom]) -> List[str]:
    return (sorted(condition_text(a, False) for a in required - atoms) +
            sorted(condition_text(a, True) for a in absent & atoms))
