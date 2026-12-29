"""One real try of the best rehearsed plan before a run is given up
(``continual_last_try``).

A test level refuses a plan that too few draws of its rehearsal win, so
an agent whose model is too pessimistic can end a run that it could have
won. Under the flag, giving up on a test level first plays, once, the
plan that won the most draws of a rehearsal from where the level stands.

Under ``continual_last_try_by_agent`` the agent plays that try itself,
step by step, so that it can correct what a plan played blind cannot.

This module keeps those plans and chooses among them; the ``give_up``
tool plays the chosen one (``tools/continual_tools.py``). The agent is
not told beforehand, so that it does not give up to get past a refusal.
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Dict, FrozenSet, List, \
    Optional, Sequence, Set, Tuple

from predicators.agent_sdk.plan_function import PlanView, check_choices
from predicators.run.conditions import DURING, END, START, Conditions, \
    condition_text
from predicators.run.interaction import UNMET_WAIT
from predicators.settings import CFG
from predicators.structs import GroundAtom, Predicate, State

# How many plans are kept: more than one, for when the best can no longer
# run as it was rehearsed.
PLANS_KEPT = 5

# Where a run stands: its level, its charged steps and its resets.
Position = Tuple[int, int, int]
# A condition of a plan: (line, kind, text).
ConditionKey = Tuple[int, str, str]


@dataclass(frozen=True)
class KeptPlan:
    """A whole plan rehearsed on the joint draws from the live observation, and
    what playing it for real as it was rehearsed needs."""
    # Where the run stood, and the digest of the model file.
    position: Position
    model: Optional[str]
    # Plan text; for a plan function, the lines all draws shared, and the
    # function with the frames and answers of each draw.
    text: str
    function: Optional[Callable[[PlanView], Any]]
    choices: Sequence[Tuple[Sequence[State], Sequence[Optional[str]]]]
    # The predicates its conditions and choices were read with.
    predicates: Set[Predicate]
    wins: int
    lost: int
    draws: int
    # The conditions that failed in a draw that won all the same: they do
    # not tell a failing try from a winning one.
    unreliable: FrozenSet[ConditionKey] = field(default_factory=frozenset)

    def runs_as_rehearsed(self) -> bool:
        """Whether the plan still says what it said in its rehearsal.

        Text does. A function can read names that the agent has changed
        since, so it must give its answers again on the same frames.
        """
        return self.function is None or self.answers_as(self.choices)

    def answers_as(
        self, choices: Sequence[Tuple[Sequence[State],
                                      Sequence[Optional[str]]]]
    ) -> bool:
        """Whether the plan function gives the answers of ``choices`` on their
        frames; False for plan text."""
        if self.function is None:
            return False
        try:
            check_choices(self.function, choices, self.predicates)
        except Exception as e:  # pylint: disable=broad-except
            logging.info("Last try: a plan function changed: %s", e)
            return False
        return True

    def summary(self) -> Dict[str, Any]:
        """The plan and its rehearsal, for the scorecard."""
        return {
            "plan": self.text,
            "plan_function": self.function is not None,
            "model": self.model,
            "wins": self.wins,
            "lost": self.lost,
            "draws": self.draws,
        }


def unreliable_conditions(draws: Sequence[Dict[str, Any]]) \
        -> FrozenSet[ConditionKey]:
    """The conditions that failed in a draw that won the plan."""
    return frozenset(key for draw in draws if draw["success"]
                     for key, held in (draw.get("conditions") or {}).items()
                     if not held)


def keep(plans: List[KeptPlan], plan: KeptPlan) -> None:
    """Add ``plan`` to ``plans``, best first.

    Plans from an earlier position go: the level has moved on. A plan no
    draw won is not kept.
    """
    plans[:] = [old for old in plans if old.position == plan.position]
    if plan.wins > 0:
        # The newest first among equals: the sort is stable.
        plans.insert(0, plan)
    plans.sort(key=lambda p: (-p.wins, p.lost))
    del plans[PLANS_KEPT:]


def best(plans: Sequence[KeptPlan], position: Position) -> Optional[KeptPlan]:
    """The plan to play from ``position``: the most draws won, then the fewest
    lost, then the newest; None without one that still runs as rehearsed."""
    return next((plan for plan in plans
                 if plan.position == position and plan.runs_as_rehearsed()),
                None)


def reliable_conditions(plan: KeptPlan, line: int,
                        conditions: Conditions) -> Conditions:
    """The start and during conditions of plan line ``line`` less the
    unreliable ones."""
    for kind in (START, DURING):
        conditions = conditions.without(kind, [
            text for at, k, text in plan.unreliable if (at, k) == (line, kind)
        ])
    return conditions


def reliable_outcome(plan: KeptPlan, line: int, atoms: Collection[GroundAtom],
                     absent: bool) -> Set[GroundAtom]:
    """The expected outcome of plan line ``line`` less its unreliable atoms;
    ``absent`` for the atoms expected not to hold.

    Under ``continual_complete_outcomes`` the whole outcome, so the real
    plan stops wherever one of its atoms does not come.
    """
    if CFG.continual_complete_outcomes:
        return set(atoms)
    return {
        atom
        for atom in atoms
        if (line, END, condition_text(atom, absent)) not in plan.unreliable
    }


def decision_frame(frame: State, belief: Optional[State]) -> State:
    """The frame a plan function reads in the real level, as a rehearsal shows
    it one: the belief's, with the model's memory."""
    if belief is None:
        return frame
    seen = belief.copy()
    seen.latent = frame.latent
    return seen


def play_report(plan: KeptPlan, end: str, stop: str) -> str:
    """What the agent is told once a plan that passed its rehearsal has been
    played for real on a training level (``play_passed_plan``)."""
    head = (f"The plan that passed its rehearsal ({plan.wins} of {plan.draws} "
            "draws won) was played for real from this level's start. ")
    if end == "won":
        return head + "It won."
    if end == "lost":
        return head + "It ended in GAME_OVER."
    return head + f"It did not win ({stop})."


def hand_back(plan: Optional[KeptPlan]) -> str:
    """What the agent is told when its give-up hands the level back for one try
    of its own (``continual_last_try_by_agent``); ``plan`` is its best
    rehearsed plan from here, if it has one."""
    text = (
        "The give-up is not taken yet: this level is not lost, and ending "
        "the run now loses it for certain. So you have one last try at it, "
        "and you play it yourself.\n"
        "Play it in short requests: send the first lines of a plan, look at "
        "what they did, correct the rest from there, and go on.\n"
        "In this try a request still needs a rehearsal from the current "
        "observation and its conditions. " +
        ("A rehearsal that loses no longer stops a plan: a request runs "
         "however many of its draws lose or miss the goal, since not to act "
         "loses the level for certain. Still pick the plan your rehearsals "
         "favour most. " if CFG.continual_last_try_any_plan else
         "It passes when no draw of that rehearsal loses the level, or when "
         "more of its draws win than lose. ") +
        "The other checks no longer hold a request back.\n")
    if plan is not None:
        what = ("a plan function that starts with these lines"
                if plan.function is not None else "this plan")
        text += (f"Your rehearsal with the most wins from here ({plan.wins} "
                 f"of {plan.draws} draws won, {plan.lost} lost) was of "
                 f"{what}:\n{plan.text}\n")
    return text + "Giving up again ends the run."


def held_objects(frame: State) -> Optional[List[str]]:
    """The objects that ``frame``, an observation, shows in the hand, by their
    ``is_held`` reading; None when no object has one."""
    readable = [o for o in frame if "is_held" in o.type.feature_names]
    if not readable:
        return None
    return sorted(str(o) for o in readable if frame.get(o, "is_held") > 0.5)


def play_details(plan: KeptPlan, played: Sequence[str], source: Sequence[str],
                 stop: str, held: Optional[Sequence[str]]) -> str:
    """What a play that did not end the level did: the results of the lines it
    ``played``, why it stopped, the lines that did not run, and what the hand
    holds (``held``; None when no reading says so).

    ``source`` is the lines the plan gave in the play. A plan function
    may have chosen others than those of its rehearsal.
    """
    text = "What it did:\n" + ("\n".join(played) or "No line ran.")
    reason = {
        "finished": "it had no more lines",
        "failed": "this skill failed",
        "unstarted": "its start condition did not hold",
        "stopped": "its during-condition failed",
        "divergence": "its expected outcome did not hold",
        UNMET_WAIT: "the condition of this Wait did not come",
    }.get(stop, stop)
    after = f" after line {len(played)}" if played else ""
    text += f"\nThe plan stopped{after}: {reason}."
    ran = len(played)
    known = list(source) if len(source) > ran else [
        line.strip() for line in plan.text.splitlines() if line.strip()
    ]
    rest = known[ran:]
    if stop != "finished" and rest:
        text += "\nLines that did not run:\n" + "\n".join(rest)
    if held is not None:
        text += ("\nYour observation now shows in the hand: " +
                 (", ".join(held) or "nothing") + ".")
    return text


def report(plan: KeptPlan, end: str, details: str = "") -> str:
    """What the agent is told once the plan has run; ``details`` is
    :func:`play_details`, for a play that leaves the level open."""
    head = (f"Before the run ends, your plan with the most rehearsal wins "
            f"from here ({plan.wins} of {plan.draws} draws won, {plan.lost} "
            "lost) was played once in the real level.")
    if end == "won":
        return head + " It won the level. Write your notes and stop."
    if end == "lost":
        return head + (" The level is lost, and the run ends. Write your "
                       "notes and stop.")
    return head + (" It did not win, and the level is not lost, so the "
                   "give-up does not count: the run goes on from here, and "
                   "what the plan did is recorded. Giving up again ends the "
                   "run." + (f"\n{details}" if details else ""))
