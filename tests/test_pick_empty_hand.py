"""A Pick whose fingers close on nothing fails, in every domain, for the real
skill and for a rehearsal's rollout alike."""
from typing import Any, Dict, Iterator, Tuple

import numpy as np
import pytest

from predicators import utils
from predicators.envs import create_new_env
from predicators.ground_truth_models import get_gt_options
from predicators.option_model import _OracleOptionModel
from predicators.run.episode import public_skill_failure

# pylint: disable=protected-access

_FLAGS: Dict[str, Any] = {
    "seed": 0,
    "num_train_tasks": 1,
    "num_test_tasks": 1,
    "skill_library": "general",
    "skill_phase_use_motion_planning": True,
    "pybullet_ik_validate": False,
}
_DOMAINS: Dict[str, Dict[str, Any]] = {
    "pybullet_balance2": {},
    "pybullet_balloons": {},
    "pybullet_boil": {
        "boil_num_jugs_train": [1],
        "boil_num_jugs_test": [1],
    },
    "pybullet_bridge": {},
    "pybullet_domino": {},
    "pybullet_fan": {},
}


@pytest.fixture(name="scene", params=sorted(_DOMAINS))
def _scene(request: Any) -> Iterator[Tuple[Any, Any]]:
    """A domain's env and a Pick well above everything on its table."""
    name = request.param
    utils.reset_config({**_FLAGS, **_DOMAINS[name], "env": name})
    env: Any = create_new_env(name, do_cache=False, use_gui=False)
    pick = {o.name: o for o in get_gt_options(name)}["Pick"]
    # The middle of the arm's reach.
    x, y = 0.75, 1.3
    params = np.array([x, y, 0.68, 0.0, 0.72, env.open_fingers],
                      dtype=np.float32)
    yield env, pick.ground([env._robot], params)
    env.dispose()


def test_a_real_pick_that_closes_on_nothing_fails(
        scene: Tuple[Any, Any]) -> None:
    """The skill runs to the end of its lift and then says that the hand is
    empty, in words the agent may read."""
    env, pick = scene
    state = env.reset("train", 0)
    assert pick.initiable(state)
    with pytest.raises(utils.OptionExecutionFailure) as failure:
        for _ in range(150):
            assert not pick.terminal(state), "an empty Pick reported success"
            state = env.step(pick.policy(state))
    assert "closed on nothing" in str(failure.value)
    assert public_skill_failure(
        failure.value) == "The fingers closed, but the hand holds no object."
    # It failed at the end of the lift, not on the way to the grasp.
    robot = env._robot
    assert state.get(robot, "z") > 0.69
    assert utils.held_object(state) is None


def test_a_rehearsed_pick_that_closes_on_nothing_fails(
        scene: Tuple[Any, Any]) -> None:
    """An option model's rollout of the same Pick fails with the same
    reason."""
    env, pick = scene
    state = env.reset("train", 0)
    model = _OracleOptionModel(get_gt_options(env.get_name()), env.simulate)
    _, steps = model.get_next_state_and_num_actions(state, pick)
    assert steps == 0
    assert "closed on nothing" in str(model.last_execution_failure)
