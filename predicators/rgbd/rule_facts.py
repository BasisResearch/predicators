"""The facts a win rule reads that no pose gives, for the camera channel.

An arm that tracks objects (``predicators/rgbd/perception.py``) chooses its
own features, so the harness cannot know which of them says that a jug is
full. Where a domain's goal or losing rule reads more than poses, this
module names the fact, says in plain words what it means, and writes it
into the true features when a rehearsal is judged
(``predicators/rgbd/true_scene.py``). The agent estimates each fact from
the images and has its model produce it.

A fact is a yes or no that the goal text already names, or a plain
quantity in SI units. It never carries a threshold or a scale of the
true state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Mapping, Tuple

from predicators.settings import CFG
from predicators.structs import Object, State, Type


@dataclass(frozen=True)
class RuleFact:
    """One fact about an object of a type."""
    meaning: str
    # The true feature it stands for; a type without it has no such fact.
    feature: str
    # The true feature's value for the arm's value.
    to_true: Callable[[State, Object, float], float]


def _same(state: State, obj: Object, value: float) -> float:
    del state, obj
    return value


def _yes_no(state: State, obj: Object, value: float) -> float:
    del state, obj
    return float(value > 0.5)


def _full_volume(state: State, obj: Object, value: float) -> float:
    # pylint: disable-next=import-outside-toplevel
    from predicators.envs.pybullet_boil import PyBulletBoilEnv
    if value <= 0.5:
        return 0.0
    return PyBulletBoilEnv.jug_filled_volume(state, obj)


# env name -> type name -> the arm's feature name -> the fact.
_FACTS: Dict[str, Dict[str, Dict[str, RuleFact]]] = {
    "pybullet_balloons": {
        "balloon": {
            "popped":
            RuleFact("1 once the balloon has burst, else 0", "popped", _yes_no)
        },
        "box": {
            "speed":
            RuleFact("how fast the box moves, in metres per second", "speed",
                     _same)
        },
    },
    "pybullet_boil": {
        "burner": {
            "is_on": RuleFact("1 while the burner is on, else 0", "is_on",
                              _yes_no)
        },
        "faucet": {
            "spilled":
            RuleFact("1 once any water has spilled, else 0", "spilled_level",
                     _yes_no)
        },
        "jug": {
            "filled":
            RuleFact("1 while the jug counts as full of water, else 0",
                     "water_volume", _full_volume),
            "boiled":
            RuleFact("1 once the water in the jug has boiled, else 0",
                     "bubbling_level", _yes_no),
            "broken":
            RuleFact("1 once the jug has broken, else 0", "broken", _yes_no),
        },
    },
    "pybullet_fan": {
        "fan": {
            "is_on": RuleFact("1 while the fan is on, else 0", "is_on",
                              _yes_no)
        },
    },
}


def _of_type(typ_name: str) -> Dict[str, RuleFact]:
    return _FACTS.get(CFG.env, {}).get(typ_name, {})


def facts_of(types: Iterable[Type]) -> Dict[str, Dict[str, RuleFact]]:
    """The facts of an env's true ``types``, by type name and fact name."""
    found = {}
    for typ in sorted(types, key=lambda t: t.name):
        facts = {
            name: fact
            for name, fact in _of_type(typ.name).items()
            if fact.feature in typ.feature_names
        }
        if facts:
            found[typ.name] = facts
    return found


def describe(facts: Mapping[str, Mapping[str, RuleFact]]) -> str:
    """The facts as the agent's prompt lists them."""
    return "\n".join(f"- `{typ}`: `{name}` is {fact.meaning}."
                     for typ, named in facts.items()
                     for name, fact in named.items())


def write_true(state: State, obj: Object, own: State, source: Object) -> None:
    """Set the true features of ``obj`` in ``state`` that the arm's facts about
    ``source`` in ``own`` give."""
    for name, fact in _of_type(obj.type.name).items():
        if fact.feature in obj.type.feature_names and \
                name in source.type.feature_names:
            value = fact.to_true(state, obj, float(own.get(source, name)))
            state.set(obj, fact.feature, value)


def missing(facts: Mapping[str, Mapping[str, RuleFact]],
            declared: Mapping[str, Iterable[str]]) -> Tuple[str, ...]:
    """The facts that ``declared`` features leave out, as ``type.name``."""
    return tuple(f"{typ}.{name}" for typ, named in facts.items()
                 for name in named if name not in set(declared.get(typ, ())))
