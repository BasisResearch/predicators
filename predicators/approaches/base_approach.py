"""Base class for an approach."""

import abc
import contextlib
from collections import defaultdict
from typing import Any, Callable, ContextManager, Dict, List, Optional, \
    Sequence, Set

import numpy as np
from gym.spaces import Box

from predicators.settings import CFG
from predicators.structs import Action, Dataset, InteractionRequest, \
    InteractionResult, Metrics, ParameterizedOption, Predicate, State, Task, \
    Type
from predicators.utils import ExceptionWithInfo


class BaseApproach(abc.ABC):
    """Base approach."""

    def __init__(self, initial_predicates: Set[Predicate],
                 initial_options: Set[ParameterizedOption], types: Set[Type],
                 action_space: Box, train_tasks: List[Task]) -> None:
        """All approaches are initialized with only the necessary information
        about the environment."""
        self._initial_predicates = initial_predicates
        self._initial_options = initial_options
        self._types = types
        self._action_space = action_space
        self._train_tasks = train_tasks
        self._metrics: Metrics = defaultdict(float)
        self._set_seed(CFG.seed)

    @classmethod
    @abc.abstractmethod
    def get_name(cls) -> str:
        """Get the unique name of this approach, used as the argument to
        `--approach`."""
        raise NotImplementedError("Override me!")

    @property
    @abc.abstractmethod
    def is_learning_based(self) -> bool:
        """Does the approach learn from the training tasks?"""
        raise NotImplementedError("Override me!")

    @abc.abstractmethod
    def _solve(self, task: Task, timeout: int) -> Callable[[State], Action]:
        """Return a policy for the given task, within the given number of
        seconds.

        A policy maps states to low-level actions.
        """
        raise NotImplementedError("Override me!")

    def get_execution_monitoring_info(self) -> List[Any]:
        """Provide any info the execution monitoring system might need to
        perform its job.

        For instance, a planning based approach might provide a symbolic
        plan that the monitor can check is being followed precisely
        during execution.
        """
        return []

    def make_latent_tracker(  # pylint: disable=useless-return
            self,
            params: Optional[Dict[str, float]] = None) -> Optional[Any]:
        """An execution-time latent tracker for the coming episode, or None.

        CogMan calls this at every episode reset. An approach whose
        learned simulator threads a latent block (see
        ``code_sim_learning.latent_tracker``) returns a fresh
        ``LatentTracker`` so the states handed to its policy, the
        termination function, and the execution monitor carry the
        belief's latent; everything else returns None and executes on
        bare observations as before. ``params`` binds the tracker to one
        draw of the parameter belief instead of the deployed values.
        """
        del params
        return None

    def parameter_belief(self) -> Optional[Any]:
        """The parameter factor of the joint belief, or None when it is off or
        the approach has no learned parameters."""
        return None

    def object_tracks(self) -> Optional[Any]:
        """The approach's own tracking of the objects in the camera frames (see
        ``predicators/rgbd/perception.py``), or None when it has none."""
        return None

    def fixed_object_poses(self, level: int) -> Dict[str, Dict[str, float]]:
        """The pose features of each object that the scene the agent was given
        for ``level`` has fixed in place, by object name; empty without such a
        scene."""
        del level
        return {}

    def joint_draw_scope(self, params: Dict[str,
                                            float]) -> ContextManager[None]:
        """A scope in which learned predicates and rules read ``params`` over
        the deployed values (one joint draw's parameters)."""
        del params
        return contextlib.nullcontext()

    def rule_parameter_values(self) -> Dict[str, float]:
        """The values that learned predicates and rules read outside any
        ``joint_draw_scope``."""
        return {}

    def holds_won_training_levels(self) -> bool:
        """Whether a training level this approach has won stays open until one
        whole plan wins in rehearsal
        (``continual_training_whole_plan_check``)."""
        return False

    def model_state_revision(self) -> Optional[Any]:
        """Identity of a model whose memory continual execution must track.

        Change the identity when its dynamics or parameters change, so
        the observed episode prefix is reinterpreted by a fresh tracker.
        None keeps execution and observations unchanged.
        """
        return None

    def reset_for_new_episode(self) -> None:
        """Called by CogMan at the start of each episode, before the initial
        solve() for that episode.

        Override to reset per-episode execution state (e.g. replan
        budgets), and in particular to distinguish the episode-start
        solve() from mid-episode re-solves triggered by an execution
        monitor — CogMan calls solve() identically in both cases.
        """

    def solve(self, task: Task, timeout: int) -> Callable[[State], Action]:
        """Light wrapper around the abstract self._solve().

        Checks that actions are in the action space.
        """
        pi = self._solve(task, timeout)

        def _policy(state: State) -> Action:
            assert isinstance(state, State)
            act = pi(state)
            assert self._action_space.contains(act.arr)
            return act

        return _policy

    def _set_seed(self, seed: int) -> None:
        """Reset seed and rng."""
        self._seed = seed
        self._rng = np.random.default_rng(self._seed)
        self._action_space.seed(seed)

    def learn_from_offline_dataset(self, dataset: Dataset) -> None:
        """For learning-based approaches, learn whatever is needed from the
        given dataset.

        Also, save the results of learning so they can be loaded in the
        future via load() with online_learning_cycle = None.
        """

    def load(self, online_learning_cycle: Optional[int]) -> None:
        """Load anything from CFG.get_approach_load_path_str().

        Only called if self.is_learning_based. If online_learning_cycle
        is None, then load the results of learn_from_offline_dataset().

        Otherwise, load the results of the ith call (zero-indexed) to
        learn_from_interaction_results().
        """

    def get_interaction_requests(self) -> List[InteractionRequest]:
        """Based on any learning that has previously occurred, create a list of
        InteractionRequest objects to give back to the environment.

        The results of these requests will define the data that is
        received the next learning cycle, when
        learn_from_interaction_results() is called.
        """
        _ = self  # unused, but maybe useful for subclasses
        return []

    def restore_interaction_requests(self, train_task_idxs: List[int]) -> None:
        """Re-establish the per-request bookkeeping that
        get_interaction_requests() would have left behind, for a resumed run
        that reuses a cycle's persisted interaction episodes instead of re-
        exploring (see main._load_inflight_interactions).

        ``train_task_idxs[i]`` is the train task of the i-th result the
        following learn_from_interaction_results() call receives. The
        default is a no-op for approaches that keep no such state.
        """
        _ = self, train_task_idxs

    def learn_from_interaction_results(
            self, results: Sequence[InteractionResult]) -> None:
        """Given a list of results of the requests returned by
        get_interaction_requests(), learn whatever.

        Also, save the results of learning so they can be loaded in the
        future via load() with non-None values of online_learning_cycle.
        """

    @property
    def metrics(self) -> Metrics:
        """Return a dictionary of metrics, which can hold arbitrary evaluation
        information about the performance of this approach."""
        return self._metrics.copy()

    def reset_metrics(self) -> None:
        """Reset the metrics dictionary."""
        self._metrics = defaultdict(float)

    def begin_test_phase(self) -> None:
        """Called before the test task loop begins.

        Override to set up test-phase state (e.g. isolating the agent
        session so test context doesn't leak into learning).
        """

    def end_test_phase(self) -> None:
        """Called after the test task loop ends.

        Override to tear down test-phase state.
        """


class BaseApproachWrapper(BaseApproach):
    """Base class for an approach that wraps another approach."""

    def __init__(self, base_approach: BaseApproach,
                 initial_predicates: Set[Predicate],
                 initial_options: Set[ParameterizedOption], types: Set[Type],
                 action_space: Box, train_tasks: List[Task]) -> None:
        super().__init__(initial_predicates, initial_options, types,
                         action_space, train_tasks)
        self._base_approach = base_approach

    def learn_from_offline_dataset(self, dataset: Dataset) -> None:
        return self._base_approach.learn_from_offline_dataset(dataset)

    def load(self, online_learning_cycle: Optional[int]) -> None:
        return self._base_approach.load(online_learning_cycle)

    def get_interaction_requests(self) -> List[InteractionRequest]:
        return self._base_approach.get_interaction_requests()

    def restore_interaction_requests(self, train_task_idxs: List[int]) -> None:
        return self._base_approach.restore_interaction_requests(
            train_task_idxs)

    def learn_from_interaction_results(
            self, results: Sequence[InteractionResult]) -> None:
        return self._base_approach.learn_from_interaction_results(results)

    def reset_for_new_episode(self) -> None:
        return self._base_approach.reset_for_new_episode()


class ApproachTimeout(ExceptionWithInfo):
    """Exception raised when approach.solve() times out."""


class ApproachFailure(ExceptionWithInfo):
    """Exception raised when approach.solve() fails to compute a policy."""
