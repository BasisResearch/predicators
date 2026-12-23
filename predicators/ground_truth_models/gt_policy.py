"""Ground-truth policies: one program per domain that solves any of its tasks.

A ground-truth policy knows the true dynamics of its domain and plays with
the domain-general skills alone (``skill_factories/general.py``: MoveTo,
Pick, Place, Push, Release and Wait). It is one Python program for the
whole domain, in the style of generalized task and motion planning: it
stores no plan and knows no seed. It computes every skill parameter from
the state it is given, and it looks at the new state after each skill.

A policy is written as a generator. It yields a ``SkillCall`` and receives
a ``SkillResult``, so a program reads top to bottom::

    result = yield pick(x, y, z, yaw, travel_z)
    if not result.ok:
        ...

``run_gt_policy`` drives such a program with any executor of skills.
``scripts/gt_policies/evaluate.py`` runs them on the tasks of a domain with
the settings of the experiments.

These programs hold the answers of their domains. They live in
``ground_truth_models``, which the sandbox of a learning agent hides. Never
copy one into a prompt, a reference folder or a run folder.
"""
import abc
import logging
from dataclasses import dataclass
from typing import Callable, Dict, Generator, Optional, Set, Tuple

import numpy as np

from predicators.structs import Object, ParameterizedOption, State, Task, \
    _Option


@dataclass(frozen=True)
class SkillCall:
    """One general skill with its parameters."""
    name: str
    params: Tuple[float, ...]

    def ground(self, skills: Dict[str, ParameterizedOption],
               state: State) -> _Option:
        """The executable option, with parameters clipped to its bounds."""
        skill = skills[self.name]
        robot, = [o for o in state if o.type.name == "robot"]
        space = skill.params_space
        params = np.clip(np.array(self.params, dtype=np.float32), space.low,
                         space.high)
        return skill.ground([robot], params)


@dataclass(frozen=True)
class SkillResult:
    """What a skill did: the state after it, whether it completed, and how many
    steps it took."""
    state: State
    ok: bool
    reason: str = ""
    steps: int = 0


class PolicyStuck(Exception):
    """A program cannot go on: its attempts at a needed step ran out."""


SkillProgram = Generator[SkillCall, SkillResult, None]


def move_to(x: float, y: float, z: float, yaw: float,
            travel_z: float) -> SkillCall:
    """Bring the held object's centre (or the empty hand) to a pose."""
    return SkillCall("MoveTo", (x, y, z, yaw, travel_z))


def pick(x: float,
         y: float,
         z: float,
         yaw: float,
         travel_z: float,
         descend_fingers: float = 0.04) -> SkillCall:
    """Close the hand at a pose and lift."""
    return SkillCall("Pick", (x, y, z, yaw, travel_z, descend_fingers))


def place(x: float, y: float, z: float, yaw: float,
          travel_z: float) -> SkillCall:
    """Release the held object with its centre at (x, y), the hand at z."""
    return SkillCall("Place", (x, y, z, yaw, travel_z))


def push(x: float, y: float, z: float, yaw: float, travel_z: float,
         distance: float) -> SkillCall:
    """Push from (x, y, z) along (sin(yaw), cos(yaw))."""
    return SkillCall("Push", (x, y, z, yaw, travel_z, distance))


def release(travel_z: float) -> SkillCall:
    """Open the hand where it is and rise."""
    return SkillCall("Release", (travel_z, ))


def wait(steps: int) -> SkillCall:
    """Hold still for a number of steps."""
    return SkillCall("Wait", (float(steps), ))


def held(state: State) -> Optional[Object]:
    """The object in the hand, or None."""
    for obj in state:
        if "is_held" in obj.type.feature_names and \
                state.get(obj, "is_held") > 0.5:
            return obj
    return None


def hand_above(state: State, obj: Object) -> float:
    """How far the hand is above the centre of the object it holds.

    ``Place`` takes the height of the hand, and a grasp ends a few
    millimetres off.
    """
    robot, = objects_of(state, "robot")
    return state.get(robot, "z") - state.get(obj, "z")


def objects_of(state: State, type_name: str) -> list:
    """The objects of a type, in name order."""
    return sorted((o for o in state if o.type.name == type_name),
                  key=lambda o: o.name)


class GroundTruthPolicy(abc.ABC):
    """A program that solves any task of one domain."""

    @classmethod
    @abc.abstractmethod
    def get_env_names(cls) -> Set[str]:
        """The env names this policy is for."""
        raise NotImplementedError("Override me!")

    @abc.abstractmethod
    def program(self, task: Task) -> SkillProgram:
        """Play ``task`` from ``task.init``, which may be any state that the
        policy itself can leave behind."""
        raise NotImplementedError("Override me!")


# Runs one skill in the world. The last value says that the episode is over.
SkillExecutor = Callable[[_Option], Tuple[SkillResult, bool]]


def run_gt_policy(policy: GroundTruthPolicy, task: Task,
                  skills: Dict[str, ParameterizedOption],
                  execute: SkillExecutor) -> int:
    """Play ``task`` until the program returns or gives up, or the episode is
    over.

    Returns the number of skills run.
    """
    program = policy.program(task)
    state = task.init
    count = 0
    try:
        call = next(program)
        while True:
            option = call.ground(skills, state)
            result, over = execute(option)
            count += 1
            if not result.ok:
                logging.info("[gt policy] %s failed: %s", option.simple_str(),
                             result.reason)
            if over:
                program.close()
                return count
            state = result.state
            call = program.send(result)
    except StopIteration:
        return count
    except PolicyStuck as e:
        logging.info("[gt policy] stuck: %s", e)
        return count
