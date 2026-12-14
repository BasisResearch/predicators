"""Ground-truth options (skills) for the balance2 environment.

The skills are the bridge skills (PickBlock, PickBottle, Place, MoveTo
and Wait), built for the balance2 scene. See the bridge options module
for what each skill does and for its parameters.
"""
from typing import ClassVar, Set
from typing import Type as TypingType

from predicators.envs.pybullet_balance2 import PyBulletBalance2Env
from predicators.envs.pybullet_bridge import PyBulletBridgeEnv
from predicators.ground_truth_models.bridge.options import \
    PyBulletBridgeGroundTruthOptionFactory


class PyBulletBalance2GroundTruthOptionFactory(
        PyBulletBridgeGroundTruthOptionFactory):
    """Ground-truth options for the balance2 environment."""

    env_cls: ClassVar[TypingType[PyBulletBridgeEnv]] = PyBulletBalance2Env
    # A beam balanced on the leg top is knocked off by a gripper that
    # slips sideways while it lifts away, so the lift is upright.
    place_retreat_from_release_point: ClassVar[bool] = True

    @classmethod
    def get_env_names(cls) -> Set[str]:
        return {"pybullet_balance2"}
