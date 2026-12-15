"""Ground-truth NSRTs for the balance2 environment.

The environment has no symbolic planner model. A seat is right or wrong
by a few millimetres of the beam's balance point, and no NSRT can state
that. The set is empty, so the run pipeline can build its demonstrator
with ``max_initial_demos: 0``; the demonstrator then has no plan to
offer.
"""

from typing import Dict, Set

from predicators.ground_truth_models import GroundTruthNSRTFactory
from predicators.structs import NSRT, ParameterizedOption, Predicate, Type


class PyBulletBalance2GroundTruthNSRTFactory(GroundTruthNSRTFactory):
    """Ground-truth NSRTs for the balance2 environment."""

    @classmethod
    def get_env_names(cls) -> Set[str]:
        return {"pybullet_balance2"}

    @staticmethod
    def get_nsrts(env_name: str, types: Dict[str, Type],
                  predicates: Dict[str, Predicate],
                  options: Dict[str, ParameterizedOption]) -> Set[NSRT]:
        del env_name, types, predicates, options
        return set()
