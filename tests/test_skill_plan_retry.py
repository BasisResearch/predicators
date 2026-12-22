"""Tests for a skill's extra motion-planning seeds
(``skill_motion_plan_extra_seeds``)."""
from typing import Any, List

import numpy as np
import pytest

from predicators import utils
from predicators.envs import create_new_env
from predicators.ground_truth_models import get_gt_options
from predicators.ground_truth_models.skill_factories import base
from predicators.settings import CFG

# pylint: disable=protected-access


@pytest.fixture(name="move")
def _move() -> Any:
    """A free-space MoveTo in a scene, grounded and ready to run."""
    utils.reset_config({
        "env": "pybullet_balance2",
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "skill_library": "general",
        "skill_phase_use_motion_planning": True,
        "pybullet_ik_validate": False,
    })
    env: Any = create_new_env("pybullet_balance2", do_cache=False)
    init = env.get_test_tasks()[0].init
    skill = {o.name: o for o in get_gt_options(env.get_name())}["MoveTo"]

    def start() -> Any:
        """The skill's first action from the level's start."""
        option = skill.ground([env._robot],
                              np.array([0.75, 1.25, 0.7, 0.0, 0.7],
                                       dtype=np.float32))
        env._set_state(init)
        state = env._get_state()
        assert option.initiable(state)
        return option.policy(state)

    yield start
    env.dispose()


@pytest.mark.parametrize("extra, works_at, plans", [(0, 1, 1), (1, 1, 2),
                                                    (3, 2, 3), (2, 9, 3)])
def test_a_path_not_found_is_planned_again_with_other_seeds(
        move: Any, monkeypatch: Any, extra: int, works_at: int,
        plans: int) -> None:
    """With nothing in contact at the start or the goal, a planner that found
    no path runs again at up to ``extra`` other seeds; the skill fails when
    none of them finds one."""
    seeds: List[int] = []
    real = base.run_motion_planning

    def unlucky(**kwargs: Any) -> Any:
        """Finds no path before attempt ``works_at``."""
        seeds.append(kwargs["seed"])
        return None if len(seeds) <= works_at else real(**kwargs)

    monkeypatch.setattr(base, "run_motion_planning", unlucky)
    # The unvalidated goal is solved again, which plans once more.
    monkeypatch.setattr(base.PhaseSkill, "_solve_goal_ik_candidates",
                        _one_goal(base.PhaseSkill._solve_goal_ik_candidates))
    utils.update_config({"skill_motion_plan_extra_seeds": extra})
    if works_at <= extra:
        assert move() is not None
    else:
        with pytest.raises(utils.OptionExecutionFailure,
                           match="no collision-free path"):
            move()
    assert len(seeds) == plans
    assert seeds[0] == CFG.seed
    # Each attempt has a seed of its own, far from a repeat rollout's.
    assert len(set(seeds)) == plans
    assert all(seed - CFG.seed > 1000 for seed in seeds[1:])


def _one_goal(solve: Any) -> Any:
    """``solve`` with its first answer kept, so that a second solve of the goal
    offers no other goal to plan to."""
    kept: List[Any] = []

    def solved(*args: Any, **kwargs: Any) -> Any:
        if not kept:
            kept.append(solve(*args, **kwargs))
        return kept[0]

    return solved


def test_a_pose_in_contact_is_not_planned_again(move: Any,
                                                monkeypatch: Any) -> None:
    """No seed clears a goal that is itself in contact."""
    calls: List[int] = []
    monkeypatch.setattr(base, "run_motion_planning",
                        lambda *a, seed, **k: calls.append(seed))
    monkeypatch.setattr(base.PhaseSkill, "_log_collision_diagnostics",
                        lambda *a, **k: ["GOAL: robot within -0.01 m of a"])
    utils.update_config({"skill_motion_plan_extra_seeds": 5})
    with pytest.raises(utils.OptionExecutionFailure, match="in collision"):
        move()
    assert set(calls) == {CFG.seed}
