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
stands for the choices the agent makes itself between its requests. So
it may choose only as the agent can. The view shows what the agent would
observe in the draw (``run.branch_view``), not the draw's own state, and
:func:`check_choices` refuses a function whose choices rest on anything
else.
"""
import contextlib
import inspect
import types
from typing import Any, Callable, ContextManager, Dict, List, Optional, \
    Sequence, Set, Tuple

from predicators.agent_sdk.sketch_parsing import parse_atoms
from predicators.agent_sdk.sketch_types import SketchStep
from predicators.structs import Predicate, State, _Option


class PlanFunctionError(ValueError):
    """A plan function did something a plan may not: the message says what."""


class PlanView:
    """What a plan function may read once its lines have run: the frame the
    agent would decide on then.

    One view serves a whole run of the function and follows it, so the
    object the function was called with stays current. ``scope`` gives a
    scope in which predicates read the parameter values the agent has.
    """

    def __init__(
        self,
        state: State,
        predicates: Set[Predicate],
        scope: Callable[[], ContextManager[None]] = contextlib.nullcontext
    ) -> None:
        self._state = state
        self._predicates = predicates
        self._scope = scope

    def move_to(self, state: State) -> None:
        """Follow the run to the frame after its last lines."""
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
        try:
            with self._scope():
                return (all(atom.holds(self._state) for atom in required) and
                        not any(atom.holds(self._state) for atom in absent))
        except Exception as e:
            raise PlanFunctionError(
                f"holds({atoms!r}) could not be read on what you would "
                f"observe there ({type(e).__name__}: {e}). A choice can use "
                "only what an observation shows: the features of the "
                "objects and your model's memory.") from e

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
    run from, and ``ground`` makes each step's option. ``observe`` gives the
    frame the agent would decide on once the lines so far have run. ``lines``
    and ``steps`` hold what the function has yielded so far, parallel to the
    lines the rollout runs; ``frames`` and ``yields`` hold each frame it was
    given and the text it answered with, None once it returned.
    """

    def __init__(self, function: Callable[[PlanView], Any],
                 parse: Callable[[str, State], Sequence[SketchStep]],
                 ground: Callable[[SketchStep], _Option],
                 predicates: Set[Predicate],
                 max_lines: int,
                 observe: Optional[Callable[[], State]] = None,
                 scope: Callable[[], ContextManager[None]] = \
                     contextlib.nullcontext) -> None:
        self._function = function
        self._observe = observe
        self._scope = scope
        self._parse = parse
        self._ground = ground
        self._predicates = predicates
        self._max_lines = max_lines
        self._generator: Any = None
        self._view: Any = None
        self._done = False
        self.lines: List[str] = []
        self.steps: List[SketchStep] = []
        self.frames: List[State] = []
        self.yields: List[Optional[str]] = []

    def more(self, state: State) -> List[Tuple[_Option, SketchStep]]:
        """The lines the function yields next, from ``state``; none once it has
        returned."""
        if self._done:
            return []
        frame = state if self._observe is None else self._observe()
        self.frames.append(frame)
        try:
            if self._generator is None:
                self._view = PlanView(frame, self._predicates, self._scope)
                self._generator = _started(self._function, self._view)
            else:
                self._view.move_to(frame)
            text = next(self._generator)
        except StopIteration:
            self._done = True
            self.yields.append(None)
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
        self.yields.append(text)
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


def _started(function: Callable[[PlanView], Any], view: PlanView) -> Any:
    """The generator ``function`` makes on ``view``."""
    generator = function(view)
    if not inspect.isgenerator(generator):
        raise PlanFunctionError(
            "a plan function yields its lines: write `yield "
            "\"Skill(obj:type)[params]\"` for each, and read "
            "its argument between them.")
    return generator


def _named_values(function: types.FunctionType) -> Dict[str, Any]:
    """The objects outside ``function`` that its code can name, by name; the
    code of functions it defines or calls included."""
    found: Dict[str, Any] = {}
    functions, seen = [function], set()
    while functions:
        current = functions.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        values: Dict[str, Any] = {}
        for name, cell in zip(current.__code__.co_freevars, current.__closure__
                              or ()):
            with contextlib.suppress(ValueError):  # an empty cell
                values[name] = cell.cell_contents
        codes = [current.__code__]
        while codes:
            code = codes.pop()
            codes.extend(c for c in code.co_consts
                         if isinstance(c, types.CodeType))
            values.update({
                name: current.__globals__[name]
                for name in code.co_names if name in current.__globals__
            })
        found.update(values)
        functions.extend(v for v in values.values()
                         if isinstance(v, types.FunctionType)
                         and v.__globals__ is function.__globals__)
    return found


def check_names(function: Any, forbidden: type) -> None:
    """Refuse a plan function whose code names a ``forbidden`` object, the
    simulator probe: a choice made from it rests on a rehearsal, not on what
    the agent would observe."""
    if not isinstance(function, types.FunctionType):
        return
    for name, value in _named_values(function).items():
        if isinstance(value, forbidden) or value is forbidden:
            raise PlanFunctionError(
                f"the plan function uses `{name}`, the simulator. A real "
                "step cannot ask it which draw it is in, so choose from the "
                "function's argument alone; compute what else you need "
                "before, and use the result.")


def check_choices(function: Callable[[PlanView], Any],
                  runs: Sequence[Tuple[Sequence[State],
                                       Sequence[Optional[str]]]],
                  predicates: Set[Predicate]) -> None:
    """Refuse a plan function whose choices do not follow from what it
    observes.

    ``runs`` has, per draw, the frames the function was given and the text it
    answered each with. The function runs again on the same frames, the last
    draw first, and must give the same answers. A random choice, a count of
    the draws or anything a draw left behind for the next changes them.
    """
    for frames, answers in reversed(list(runs)):
        view = PlanView(frames[0], predicates)
        generator = _started(function, view)
        for frame, answer in zip(frames, answers):
            view.move_to(frame)
            try:
                again = next(generator, None)
            except PlanFunctionError:
                raise
            except Exception as e:  # pylint: disable=broad-except
                again = f"{type(e).__name__}: {e}"
            if again != answer:
                raise PlanFunctionError(
                    "the plan function chose other lines when it ran again "
                    f"on the same observations: {answer!r}, then {again!r}. "
                    "A choice may depend only on the function's argument: "
                    "use no random number, and nothing that one draw leaves "
                    "for the next.")
        generator.close()


def _same_text(line: str) -> str:
    return "".join(line.split())


def shared_lines(
    paths: Sequence[Sequence[str]], ended: Sequence[bool] = ()) -> int:
    """How many leading lines every one of ``paths`` begins with.

    A path is ``ended`` when its draw's episode ended, won or lost, on
    its last line: no line could follow there, so the path parts from no
    longer one that begins with it.
    """
    over = list(ended) or [False] * len(paths)
    count = 0
    while True:
        if any(
                len(path) <= count and not done
                for path, done in zip(paths, over)):
            return count
        lines = {
            _same_text(path[count])
            for path in paths if len(path) > count
        }
        if len(lines) != 1:
            return count
        count += 1


def path_lines(paths: Sequence[Sequence[str]],
               wins: Sequence[bool],
               ended: Sequence[bool] = ()) -> List[str]:
    """The report's lines on the paths the draws of a plan function took: the
    lines all draws share, then each different rest with its draws and how many
    of them won."""
    shared = shared_lines(paths, ended)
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
