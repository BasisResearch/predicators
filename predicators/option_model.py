"""Definitions of option models.

An option model makes predictions about the result of executing an
option in the environment.
"""

from __future__ import annotations

import abc
import logging
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pybullet

from predicators import utils
from predicators.envs import create_new_env
from predicators.ground_truth_models import arm_skill_library, get_gt_options
from predicators.settings import CFG
from predicators.structs import Action, DefaultState, LowLevelTrajectory, \
    ParameterizedOption, State, _Option


def _check_wait_termination(option: _Option, state: State, last_state: State,
                            abstract_fn: Callable[[State], Set]) -> bool:
    """Check if a Wait option should terminate based on target atoms or atom
    change.

    Returns True if it should terminate.
    """
    result = utils.check_wait_target_atoms(option, state, abstract_fn)
    if result is True:
        logging.info("Wait terminating: target atoms satisfied")
        return True
    if result is None and not option.memory.get("wait_num_steps", 0):
        cur_atoms = abstract_fn(state)
        prev_atoms = abstract_fn(last_state)
        if cur_atoms != prev_atoms:
            logging.info(f"Wait terminating due to atom change: "
                         f"Add: {sorted(cur_atoms - prev_atoms)} "
                         f"Del: {sorted(prev_atoms - cur_atoms)}")
            return True
    return False


def create_option_model(
        name: str,
        use_gui: Optional[bool] = None,
        skip_residual_dynamics: bool = False) -> _OptionModelBase:
    """Create an option model given its name.

    Args:
        name: The name of the option model.
        use_gui: If provided, overrides CFG.option_model_use_gui for the
            environment created by this option model.
        skip_residual_dynamics: If True, the wrapped env runs with its
            delayed ``_domain_specific_step`` dynamics disabled (the
            "base" simulator). Forwarded to the env only when True, so
            non-PyBullet analog envs whose ``__init__`` does not accept
            the kwarg are unaffected by the default.
    """
    gui = CFG.option_model_use_gui if use_gui is None else use_gui
    env_kwargs: Dict[str, Any] = {}
    if skip_residual_dynamics:
        env_kwargs["skip_residual_dynamics"] = True
    if name == "oracle":
        env = create_new_env(CFG.env,
                             do_cache=False,
                             use_gui=gui,
                             **env_kwargs)
        options = get_gt_options(env.get_name(),
                                 skill_library=arm_skill_library())
        model = _OracleOptionModel(options, env.simulate)
        model.sim_env = env
        return model
    if name.startswith("oracle"):
        env_name = name[name.index("_") + 1:]
        env = create_new_env(env_name,
                             do_cache=False,
                             use_gui=gui,
                             **env_kwargs)
        options = get_gt_options(env.get_name(),
                                 skill_library=arm_skill_library())
        model = _OracleOptionModel(options, env.simulate)
        model.sim_env = env
        return model
    raise NotImplementedError(f"Unknown option model: {name}")


class _OptionModelBase(abc.ABC):
    """Struct defining an option model, which predicts the next state of the
    world after an option is executed from a given start state."""

    # The env instance backing this model's simulator, when it wraps
    # one (set by ``create_option_model``). Task-evaluator verdict
    # paths pass it as the transient ``sim_env`` so physics-needing
    # certificates (the domino counterfactual push probe) run against
    # the same belief physics the rollout used.
    sim_env: Optional[Any] = None

    @abc.abstractmethod
    def get_next_state_and_num_actions(self, state: State,
                                       option: _Option) -> Tuple[State, int]:
        """The key method that an option model must implement.

        Given a current state and an option, returns a tuple of (the
        next state, the number of actions needed to reach it).
        """
        raise NotImplementedError("Override me!")


# The arm moved between two states when a joint changed by more than this
# (radians, or metres for a finger).
_JOINT_MOTION_TOL = 1e-4


def _joints_moved(before: State, after: State) -> bool:
    """Whether the robot's joints differ between two states that carry them.

    The stuck check compares the observed features to three decimals. An
    arm that carries a load, or closes on a contact, can move its hand
    by less than a millimetre a step for several steps and still make
    progress: its joints then change by a few milliradians. States
    without joint data count as not moved, so the check stays as it was
    for them.
    """
    if not CFG.option_model_stuck_check_joints:
        return False
    pairs = []
    for state in (before, after):
        sim_state = getattr(state, "simulator_state", None)
        joints = (sim_state.get("joint_positions") if isinstance(
            sim_state, dict) else None)
        if joints is None:
            return False
        pairs.append(np.asarray(joints, dtype=float))
    if pairs[0].shape != pairs[1].shape:
        return False
    return bool(np.max(np.abs(pairs[0] - pairs[1])) > _JOINT_MOTION_TOL)


class _OracleOptionModel(_OptionModelBase):
    """An oracle option model that uses the ground truth simulator.

    Runs options through this simulator to figure out the next state.
    """

    def __init__(self, options: Set[ParameterizedOption],
                 simulator: Callable[[State, Action], State]) -> None:
        super().__init__()
        self._name_to_parameterized_option = {o.name: o for o in options}
        self._simulator = simulator
        self._abstract_function: Optional[Callable] = None
        # Diagnostic: stores the reason when the last call returned 0 actions.
        self.last_execution_failure: str | None = None
        # Stores the full trajectory from the last successful execution.
        self.last_trajectory: LowLevelTrajectory | None = None
        # The states an execution that failed partway reached before it
        # failed, or None.
        self.last_partial_trajectory: LowLevelTrajectory | None = None
        # Whether the last execution, a Wait with a condition, ended on it;
        # None for any other, or where nothing asks
        # (``continual_unmet_wait_stops``).
        self.last_wait_met: Optional[bool] = None
        # Under ``continual_wait_reads_observation``: the atoms a Wait's
        # condition is read on, from the states the skill has passed through
        # and the actions between them. None reads the model's own state.
        self.wait_atoms: Optional[Callable[[List[State], List[Action]],
                                           Set]] = None

    def get_next_state_and_num_actions(self, state: State,
                                       option: _Option) -> Tuple[State, int]:
        self.last_execution_failure = None
        self.last_trajectory = None
        self.last_partial_trajectory = None
        self.last_wait_met = None

        # We do not want to actually execute the option; we want to know what
        # *would* happen if we were to execute the option. So, we will make a
        # copy of the option and run that instead. This is important if the
        # option has memory. It is also important when using the option model
        # for one environment with options from another environment. E.g.,
        # using a non-PyBullet environment in the option model while using a
        # PyBullet environment otherwise. In the case where we are
        # learning options, the learned options will not appear in the ground
        # truth options set. However, we still want to use the environment
        # options during data collection when we are learning options. In this
        # case, we make a copy of the option itself, rather than reconstructing
        # it from the ground truth options.
        param_opt = option.parent
        if param_opt.name not in self._name_to_parameterized_option:
            assert "Learned" in param_opt.name
            option_copy = param_opt.ground(option.objects,
                                           option.params.copy())
        else:
            env_param_opt = self._name_to_parameterized_option[param_opt.name]
            assert env_param_opt.types == param_opt.types
            assert np.allclose(env_param_opt.params_space.low,
                               param_opt.params_space.low)
            assert np.allclose(env_param_opt.params_space.high,
                               param_opt.params_space.high)
            option_copy = env_param_opt.ground(option.objects, option.params)
        # Propagate Wait target atoms through re-grounding
        for key in ("wait_target_atoms", "wait_target_neg_atoms"):
            if key in option.memory:
                option_copy.memory[key] = option.memory[key]
        del option  # unused after this
        # A skill plans from the state it is given; the simulator behind
        # this model may hold rigid attachments at that state which only
        # its own states record.
        carry = getattr(self.sim_env, "with_restored_attachments", None)
        if carry is not None and CFG.option_model_carry_attachments:
            state = carry(state)
        assert option_copy.initiable(state)

        # Detect if the option gets stuck in a state and terminate immediately
        # if it does. This is a helpful optimization for planning with
        # fine-grained options over long horizons.
        # Note: mypy complains if this is None instead of DefaultState.
        last_state = DefaultState

        wait_steps = 0
        # A skill may hold a path waypoint for this many steps before it
        # goes on to the next one. Nothing moves in the last of them, and
        # the skill is not stuck: the real skill goes on.
        max_still_steps = max(CFG.pybullet_birrt_replay_max_hold_steps,
                              CFG.pybullet_direct_path_max_hold_steps)
        still_steps = 0
        # Whether this is a Wait whose verdict on its own condition counts.
        ends_plan = (option_copy.name == "Wait"
                     and self._abstract_function is not None
                     and CFG.wait_option_terminate_on_atom_change
                     and (CFG.continual_unmet_wait_stops
                          or CFG.continual_wait_reads_observation)
                     and bool(
                         option_copy.memory.get("wait_target_atoms")
                         or option_copy.memory.get("wait_target_neg_atoms")))

        def _wait_atoms(s: State) -> Set:
            if ends_plan and self.wait_atoms is not None and \
                    CFG.continual_wait_reads_observation:
                return self.wait_atoms(reached, applied)
            assert self._abstract_function is not None
            return self._abstract_function(s)

        def _terminal(s: State) -> bool:
            nonlocal last_state, wait_steps, still_steps
            if option_copy.terminal(s):
                if ends_plan and last_state is not DefaultState:
                    # The real Wait reads its condition on its last step too.
                    assert self._abstract_function is not None
                    utils.check_wait_target_atoms(option_copy, s, _wait_atoms)
                logging.debug("Option reached terminal state.")
                return True
            still = (last_state is not DefaultState and last_state.allclose(s)
                     and not _joints_moved(last_state, s))
            still_steps = still_steps + 1 if still else 0
            if (CFG.option_model_terminate_on_repeat
                    and not option_copy.memory.get("wait_num_steps", 0)
                    and still_steps > max_still_steps):
                logging.debug("Option got stuck.")
                raise utils.OptionExecutionFailure(
                    f"Option '{option_copy.name}' got stuck: the "
                    f"policy's last {still_steps} actions did not change "
                    f"the state. "
                    f"This usually means the first motion phase "
                    f"produced a no-op (e.g. IK returned current "
                    f"joints, or finger command matched current "
                    f"finger state).")
            if (CFG.wait_option_terminate_on_atom_change
                    and option_copy.name == "Wait"
                    and last_state is not DefaultState
                    and self._abstract_function is not None):
                wait_steps += 1
                if _check_wait_termination(option_copy, s, last_state,
                                           _wait_atoms):
                    logging.debug("Wait option terminating early.")
                    return True
                # Same backstop the real executor applies (utils.py's
                # wait_option_max_steps branches), so a Wait whose
                # target atoms never come true ends at the same step
                # count on both substrates instead of running to this
                # model's option-rollout cap only in the belief.
                if wait_steps >= CFG.wait_option_max_steps:
                    logging.debug(
                        "Wait terminating: wait_option_max_steps "
                        "backstop (%d steps).", wait_steps)
                    return True
            last_state = s
            return False

        # The states the option reaches, kept so that an execution that
        # fails partway still shows what it did before failing.
        reached: List[State] = [state]
        applied: List[Action] = []

        def _simulate(s: State, action: Action) -> State:
            nxt = self._simulator(s, action)
            reached.append(nxt)
            applied.append(action)
            return nxt

        try:
            traj = utils.run_policy_with_simulator(
                option_copy.policy,
                _simulate,
                state,
                _terminal,
                max_num_steps=CFG.max_num_steps_option_rollout)
        except (utils.OptionExecutionFailure, pybullet.error) as e:
            # Treat PyBullet physics engine errors the same as planned
            # execution failures (e.g. GUI/Metal crash on macOS).
            self.last_execution_failure = str(e)
            if applied:
                self.last_partial_trajectory = LowLevelTrajectory(
                    reached, applied)
            # Return the LAST simulated state, not the pre-option state:
            # a skill that raises mid-execution (e.g. post-release
            # placement verification, after the fingers already opened)
            # leaves the real env at that partial state, and closed-loop
            # consumers continue from it. Callers that treat 0 actions as
            # a hard failure never read the state, so this only changes
            # the honest-continuation case.
            partial = last_state if last_state is not DefaultState else state
            return partial, 0
        # Note that in the case of using a PyBullet environment, the
        # second return value (num_actions) will be an underestimate
        # since we are not actually rolling out the option in the full
        # simulator, but that's okay; it leads to optimistic planning.
        self.last_trajectory = traj
        if ends_plan:
            self.last_wait_met = bool(
                option_copy.memory.get("wait_target_met"))
        return traj.states[-1], len(traj.actions)
