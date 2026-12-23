"""Tests for the ground-truth policies and the program that runs them."""
from typing import List, Tuple

import numpy as np
import pytest
from gym.spaces import Box

from predicators.ground_truth_models import get_gt_policy
from predicators.ground_truth_models.gt_policy import GroundTruthPolicy, \
    PolicyStuck, SkillProgram, SkillResult, held, move_to, run_gt_policy, \
    wait
from predicators.structs import Action, Object, ParameterizedOption, State, \
    Task, Type, _Option

_ROBOT = Type("robot", ["x"])
_BLOCK = Type("block", ["is_held"])


def _state(is_held: float = 0.0) -> State:
    return State({
        Object("robot", _ROBOT): np.array([0.0]),
        Object("block", _BLOCK): np.array([is_held]),
    })


def _skill(name: str, dim: int) -> ParameterizedOption:
    return ParameterizedOption(
        name, [_ROBOT],
        Box(-1.0, 1.0, (dim, )),
        policy=lambda *_: Action(np.zeros(1, dtype=np.float32)),
        initiable=lambda *_: True,
        terminal=lambda *_: True)


_SKILLS = {"MoveTo": _skill("MoveTo", 5), "Wait": _skill("Wait", 1)}


class _TwoSkills(GroundTruthPolicy):
    """Moves, and waits only when the move worked."""

    @classmethod
    def get_env_names(cls) -> set:
        return {"no_such_env"}

    def program(self, task: Task) -> SkillProgram:
        result = yield move_to(0.5, 0.0, 0.0, 0.0, 7.0)
        if not result.ok:
            raise PolicyStuck("the move failed")
        yield wait(1)


@pytest.mark.parametrize("ok,over,expected", [
    (True, False, ["MoveTo", "Wait"]),
    (False, False, ["MoveTo"]),
    (True, True, ["MoveTo"]),
])
def test_run_gt_policy(ok: bool, over: bool, expected: List[str]) -> None:
    """A program gets the result of each skill, and stops when it is stuck or
    the episode is over."""
    ran: List[_Option] = []

    def execute(option: _Option) -> Tuple[SkillResult, bool]:
        ran.append(option)
        return SkillResult(_state(), ok), over

    count = run_gt_policy(_TwoSkills(), Task(_state(), set()), _SKILLS,
                          execute)
    assert [o.name for o in ran] == expected
    assert count == len(expected)
    # Parameters are clipped to the bounds of the skill.
    assert np.allclose(ran[0].params, [0.5, 0.0, 0.0, 0.0, 1.0])


def test_held() -> None:
    """The object in the hand is found by its flag."""
    assert held(_state()) is None
    block = held(_state(is_held=1.0))
    assert block is not None and block.name == "block"


@pytest.mark.parametrize("env_name", [
    "pybullet_domino", "pybullet_balance2", "pybullet_fan",
    "pybullet_balloons", "pybullet_boil"
])
def test_every_domain_has_a_policy(env_name: str) -> None:
    """Each of the five domains has its own policy."""
    assert env_name in get_gt_policy(env_name).get_env_names()


def test_no_policy() -> None:
    """A domain without a policy says so."""
    with pytest.raises(NotImplementedError):
        get_gt_policy("cover")
