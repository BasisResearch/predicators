"""A plan written as a Python generator function, for rehearsals.

A plan of fixed lines cannot say what its author will do once a step has
landed: the rest depends on where a body stopped. A plan function says
it. It yields plan lines, in the grammar of a plan's text, and after
each yield it reads the state those lines left through a
:class:`PlanView`, so its ifs and loops choose what comes next::

    def plan(s):
        yield "Push(robot:robot)[0.58, 1.02]"
        yield "Wait(robot:robot)[200]"
        if s.holds("BallShort(ball:ball)"):
            yield "Push(robot:robot)[0.65, 1.02]"
        while not s.holds("BallAtTarget(ball:ball, target:target)"):
            yield "Wait(robot:robot)[20]"

A rehearsal runs the function once per draw, so each draw follows its
own path. A real request stays a list of fixed lines: the function
stands for the choices the agent makes itself between its requests.
"""
import inspect
from typing import Any, Callable, List, Sequence, Set, Tuple

from predicators.agent_sdk.sketch_parsing import parse_atoms
from predicators.agent_sdk.sketch_types import SketchStep
from predicators.structs import Predicate, State, _Option


class PlanFunctionError(ValueError):
    """A plan function did something a plan may not: the message says what."""


class PlanView:
    """What a plan function may read of the state its lines have reached.

    One view serves a whole run of the function and follows the state, so the
    object the function was called with stays current.
    """

    def __init__(self, state: State, predicates: Set[Predicate]) -> None:
        self._state = state
        self._predicates = predicates

    def move_to(self, state: State) -> None:
        """Follow the run to the state its last lines left."""
        self._state = state

    def holds(self, atoms: str) -> bool:
        """Whether every atom of ``atoms`` holds now, as in a plan line's
        conditions: ``"On(a:block, b:block), NOT Held(a:block)"``."""
        required, absent = parse_atoms(atoms,
                                       self._predicates,
                                       list(self._state),
                                       strict=True)
        if not required and not absent:
            raise PlanFunctionError(
                f"holds({atoms!r}) names no atom: write it as in a plan "
                "line's conditions, `Pred(obj:type)` or `NOT Pred(obj:type)`.")
        return (all(atom.holds(self._state) for atom in required)
                and not any(atom.holds(self._state) for atom in absent))

    def value(self, obj: str, feature: str) -> float:
        """The feature ``feature`` of the object named ``obj``, to compute a
        skill's parameter from it.

        A choice between lines reads a predicate through :meth:`holds`.
        """
        name = obj.split(":")[0]
        for found in self._state:
            if found.name == name:
                if feature not in found.type.feature_names:
                    raise PlanFunctionError(
                        f"value({obj!r}, {feature!r}): {name} has the "
                        f"features {list(found.type.feature_names)}.")
                return float(self._state.get(found, feature))
        raise PlanFunctionError(
            f"value({obj!r}, {feature!r}): no object is named {name}.")


class PlanRun:
    """One run of a plan function: the source of a rollout's lines.

    ``parse`` turns yielded text into sketch steps against the state it will
    run from, and ``ground`` makes each step's option. ``lines`` and ``steps``
    hold what the function has yielded so far, parallel to the lines the
    rollout runs.
    """

    def __init__(self, function: Callable[[PlanView], Any],
                 parse: Callable[[str, State], Sequence[SketchStep]],
                 ground: Callable[[SketchStep], _Option],
                 predicates: Set[Predicate], max_lines: int) -> None:
        self._function = function
        self._parse = parse
        self._ground = ground
        self._predicates = predicates
        self._max_lines = max_lines
        self._generator: Any = None
        self._view: Any = None
        self._done = False
        self.lines: List[str] = []
        self.steps: List[SketchStep] = []

    def more(self, state: State) -> List[Tuple[_Option, SketchStep]]:
        """The lines the function yields next, from ``state``; none once it has
        returned."""
        if self._done:
            return []
        try:
            if self._generator is None:
                self._view = PlanView(state, self._predicates)
                generator = self._function(self._view)
                if not inspect.isgenerator(generator):
                    raise PlanFunctionError(
                        "a plan function yields its lines: write `yield "
                        "\"Skill(obj:type)[params]\"` for each, and read "
                        "its argument between them.")
                self._generator = generator
            else:
                self._view.move_to(state)
            text = next(self._generator)
        except StopIteration:
            self._done = True
            return []
        except PlanFunctionError:
            raise
        except Exception as e:  # pylint: disable=broad-except
            raise PlanFunctionError(
                f"the plan function raised after {len(self.lines)} "
                f"line(s): {type(e).__name__}: {e}") from e
        if not isinstance(text, str) or not text.strip():
            raise PlanFunctionError(
                f"the plan function yielded {text!r} after "
                f"{len(self.lines)} line(s): yield plan text, one skill "
                "per line.")
        raw = [line.strip() for line in text.splitlines() if line.strip()]
        steps = list(self._parse(text, state))
        if len(steps) != len(raw):
            raise PlanFunctionError(
                f"the plan function yielded {len(raw)} line(s) of which "
                f"{len(steps)} are skill lines: {text!r}")
        if len(self.lines) + len(raw) > self._max_lines:
            raise PlanFunctionError(
                f"the plan function yielded more than {self._max_lines} "
                "lines in one rollout: bound its loops.")
        self.lines.extend(raw)
        self.steps.extend(steps)
        return [(self._ground(step), step) for step in steps]

    def close(self) -> None:
        """End the function's run."""
        self._done = True
        if self._generator is not None:
            self._generator.close()


def _same_text(line: str) -> str:
    return "".join(line.split())


def shared_lines(paths: Sequence[Sequence[str]]) -> int:
    """How many leading lines every one of ``paths`` begins with."""
    if not paths:
        return 0
    count = 0
    for lines in zip(*paths):
        if len({_same_text(line) for line in lines}) != 1:
            break
        count += 1
    return count


def path_lines(paths: Sequence[Sequence[str]],
               wins: Sequence[bool]) -> List[str]:
    """The report's lines on the paths the draws of a plan function took: the
    lines all draws share, then each different rest with its draws and how many
    of them won."""
    shared = shared_lines(paths)
    groups: List[Tuple[Tuple[str, ...], List[int]]] = []
    for draw, lines in enumerate(paths):
        rest = tuple(lines[shared:])
        key = tuple(_same_text(line) for line in rest)
        for known, draws in groups:
            if tuple(_same_text(line) for line in known) == key:
                draws.append(draw)
                break
        else:
            groups.append((rest, [draw]))
    out = [
        f"  The plan function took {len(groups)} path(s) over the "
        f"{len(paths)} draws. All draws share its first {shared} line(s): a "
        "real request of those lines, or of the first of them, is the part "
        "this rehearsal covers."
    ]
    for rest, draws in groups:
        won = sum(1 for draw in draws if wins[draw])
        names = ", ".join(str(draw) for draw in draws)
        out.append(f"    draws {names} ({won} of {len(draws)} won), after "
                   f"the shared lines: {len(rest)} line(s)")
        out.extend(f"      {line}" for line in rest)
    return out
