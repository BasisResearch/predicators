"""The push parameters the Domino cascade probe replays."""
from typing import Tuple

import pytest

from predicators import utils
from predicators.envs.pybullet_domino.cascade_probe import \
    _CANONICAL_PUSH_PARAMS, replay_push_params
from predicators.ground_truth_models import get_gt_options

_GENERAL_PUSH = (0.84, 1.207, 0.485, -1.5708, 0.62, 0.10)


@pytest.mark.parametrize("recorded, expected, own",
                         [((0.05, 0.04), (0.05, 0.04), True),
                          (None, _CANONICAL_PUSH_PARAMS, False),
                          ((), _CANONICAL_PUSH_PARAMS, False),
                          (_GENERAL_PUSH, _CANONICAL_PUSH_PARAMS, False)])
def test_replay_push_params(recorded: Tuple[float, ...],
                            expected: Tuple[float, ...], own: bool) -> None:
    """A push of the general library's form falls back to the canonical one.

    The probe replays the composite Push, which takes two parameters. A
    recorded general Push has six, and grounding it raised an error that
    ended the run.
    """
    utils.reset_config({"env": "pybullet_domino", "use_gui": False})
    push = next(
        opt
        for opt in get_gt_options("pybullet_domino", skill_library="composite")
        if opt.name == "Push")
    assert push.params_space.shape == (2, )
    assert replay_push_params(push, recorded) == (expected, own)
