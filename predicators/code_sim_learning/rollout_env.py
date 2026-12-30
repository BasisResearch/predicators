"""Env-facing rollout plumbing for physical system identification.

Fresh-env construction/disposal, velocity zeroing, sticky-override
pinning, env-registry anchors, and the free-running rollout itself.
See the :mod:`predicators.code_sim_learning.physical_sysid` module
docstring for why identification free-runs the base sim instead of
teacher-forcing per step.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, \
    Sequence, Tuple

import pybullet as p

from predicators.code_sim_learning.fit_space import ParamSpec
from predicators.code_sim_learning.physics_reuse import replay_physics
from predicators.code_sim_learning.replay_reuse import TracedParams, \
    trace_world
from predicators.code_sim_learning.scene_loader import scene_for
from predicators.structs import Action, State

# (states, actions) with len(states) == len(actions) + 1 and states[0] at rest.
RolloutTrajectory = Tuple[List[State], List[Action]]

# Monotonic count of free-running rollouts executed by this process.
# Each SSE evaluation runs one rollout per trajectory, so this is the
# honest unit of sysID compute; the fit orchestrators snapshot it
# around their stages to log where the budget actually went.
_NUM_ROLLOUTS = 0

# Worlds a process built for the forked children of one parallel wave and
# never steps itself: id(factory) -> (the building process's pid, the
# worlds, one per level of the wave's recordings). A forked child replays
# on its private copy of its recording's world instead of building one
# (fork_template).
_FORK_TEMPLATES: Dict[int, Tuple[int, List[Any]]] = {}

# The model_state entries that the steps of this process's rollouts wrote
# and their updates cannot rebuild (PyBulletEnv.memory_written_by_step),
# with those of forked children's rollouts merged in (see fork_template).
_MEMORY_WRITTEN: Dict[str, str] = {}


def memory_written_in_rollouts() -> Dict[str, str]:
    """The entries recorded since :func:`clear_memory_written`."""
    return dict(_MEMORY_WRITTEN)


def clear_memory_written() -> None:
    """Start a new record (a fit clears it before its rollouts)."""
    _MEMORY_WRITTEN.clear()


def _holds_scene_of(world: Any, state: State) -> bool:
    """Whether ``world`` is the world a replay from ``state`` runs in: the one
    built for the state's level.

    A world without levels of its own is.
    """
    holds = getattr(world, "holds_scene_of", None)
    return holds is None or bool(holds(state))


def _build_world(factory: Any, init_state: State) -> Any:
    """A fresh world from ``factory``, for the level ``init_state`` belongs
    to."""
    with scene_for(init_state):
        return factory()


@contextlib.contextmanager
def fork_template(
    factory: Any, init_states: Sequence[State] = ()) -> Iterator[None]:
    """Build the worlds from ``factory`` that the forked children of a wave
    replay in: one for each level among ``init_states``, the states the wave's
    recordings start in (one for the level being played without them).

    Building a world dominates a short rollout (0.39 s of a 22-step
    segment's 0.51 s on the from-assets Domino scene), and a fresh world
    per rollout is what keeps rollouts deterministic. A forked child's
    copy of a world this process built and never stepped is such a fresh
    world, so :func:`rollout_states` in a forked child replays on the
    copy built for its recording's level (once per child) instead of
    building its own; a child whose level has no template builds one.
    This process never touches the templates, so a rollout it runs
    itself still builds a fresh world. Nothing is built when waves do
    not fork, when ``factory`` is an env instance, or inside a template
    of the same factory.
    """
    # Deferred: agent_sdk imports this package.
    # pylint: disable-next=import-outside-toplevel
    from predicators.agent_sdk.parallel_rollouts import parallel_workers, \
        register_child_record

    # The forked children's rollouts add to their own copies of the record.
    register_child_record("memory_written", memory_written_in_rollouts,
                          _MEMORY_WRITTEN.update)
    if not callable(factory) or id(factory) in _FORK_TEMPLATES or \
            parallel_workers() <= 1:
        yield
        return
    worlds: List[Any] = []
    _FORK_TEMPLATES[id(factory)] = (os.getpid(), worlds)
    try:
        for state in init_states:
            if not any(_holds_scene_of(world, state) for world in worlds):
                worlds.append(_build_world(factory, state))
        if not worlds:
            worlds.append(factory())
        yield
    finally:
        _FORK_TEMPLATES.pop(id(factory), None)
        for world in worlds:
            dispose_env(world)


def _forked_template_copy(factory: Any, init_state: State) -> Optional[Any]:
    """This forked child's copy of the template world of ``factory`` built for
    the level of ``init_state``, at most once; None in the process that built
    the templates, and when none is for that level."""
    entry = _FORK_TEMPLATES.get(id(factory))
    if entry is None or entry[0] == os.getpid():
        return None
    del _FORK_TEMPLATES[id(factory)]
    return next(
        (world for world in entry[1] if _holds_scene_of(world, init_state)),
        None)


def num_rollouts_run() -> int:
    """Total :func:`rollout_states` invocations so far (cost telemetry)."""
    return _NUM_ROLLOUTS


def add_rollouts_run(n: int) -> None:
    """Credit ``n`` rollouts executed OUTSIDE this process to the counter.

    The parallel objective path runs its rollouts in forked children
    whose counter copies die with them; the parent credits each
    successful child here so the per-stage budget logs stay honest.
    """
    global _NUM_ROLLOUTS  # pylint: disable=global-statement
    _NUM_ROLLOUTS += n


def _zero_all_velocities(base_env: Any) -> None:
    """Zero every velocity in the env's client: base velocities of all bodies
    AND joint velocities of articulated bodies (the robot arm).

    ``_set_state`` rewrites poses but leaves velocities untouched, and
    its per-component diff skips joints whose positions already match
    the requested state, so without this a rollout inherits residual
    momentum from the previous rollout and no longer starts at rest. The
    joint pass matters as much as the base pass: measured up to ~1.8
    rad/s residual arm-joint velocity between rollouts, which chaotic
    contact amplifies into a 20-40% same-theta SSE jitter
    (run_20260705_203314). Fixed-base bodies ignore the base reset and
    fixed joints ignore the joint reset, so blanket-zeroing is safe.
    """
    pcid = base_env._physics_client_id  # pylint: disable=protected-access
    for i in range(p.getNumBodies(physicsClientId=pcid)):
        bid = p.getBodyUniqueId(i, physicsClientId=pcid)
        p.resetBaseVelocity(bid, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                            physicsClientId=pcid)
        for j in range(p.getNumJoints(bid, physicsClientId=pcid)):
            pos = p.getJointState(bid, j, physicsClientId=pcid)[0]
            p.resetJointState(bid,
                              j,
                              pos,
                              targetVelocity=0.0,
                              physicsClientId=pcid)


def physical_param_anchors(
        registry: Mapping[str, Mapping[str, Any]],
        physical_specs: Sequence[ParamSpec]) -> Dict[str, float]:
    """Registry baseline values for the declared physical params.

    ``registry`` is the ``get_physical_param_info()`` of a model no fit
    has been applied to. Its defaults are the believed baseline WITHOUT
    any fit (the value the sysID revert path restores to), which makes
    them the right anchor for everything that must not drift with the
    agent's per-call declarations: the Gaussian prior center, the
    held-at values of grid sweeps, and the fallback applied for
    parameters the data does not constrain. Anchoring these at the
    agent's declared inits instead lets a re-declared init (a) change
    the explainability candidate grid call-to-call, flipping trimming
    verdicts on identical data, and (b) smuggle an unsupported
    hypothesis into the planner when the fit does not contract (e.g. a
    declared restitution of 0.15 surviving as "kept init" against a
    baseline of 0.02). Params the registry does not list are absent from
    the result (callers fall back to the declared init).

    A model a fit was applied to is no source: the override sticks, and
    a registry may report the applied value as the default (a declared
    parameter's does), so every fit would start from the previous fit's
    answer (seed 0 of the Domino round fixes_r3 moved restitution from
    0.05 to 0.47 across refits of the same data).
    """
    return {
        s.name: float(registry[s.name]["default"])
        for s in physical_specs if s.name in registry
    }


def _pin_all_physical_params(base_env: Any,
                             physical_params: Dict[str, float]) -> None:
    """Apply ``physical_params`` with every OTHER registry param pinned to its
    env default.

    The env-side override is sticky per param, so on any env that
    outlives one evaluation (a caller-owned instance rather than a per-
    rollout factory build) a fit declaring a SUBSET of the params (e.g.
    only rolling_friction after an earlier fit touched lateral_friction)
    would silently inherit stale values from previous evaluations.
    Pinning also anchors undeclared params at the env's believed
    baseline on fresh builds, so every rollout evaluates the same
    nuisance physics regardless of env lifetime.
    """
    values = getattr(base_env, "_agent_param_values", None)
    # The declared parameters' current values are read here only to be
    # replaced below, so a replay that records its reads leaves them out.
    with (values.unrecorded()
          if isinstance(values, TracedParams) else contextlib.nullcontext()):
        info: Dict[str, Dict] = getattr(base_env, "get_physical_param_info",
                                        lambda: {})()
    full = {name: float(spec["default"]) for name, spec in info.items()}
    full.update(physical_params)
    base_env.apply_physical_param_overrides(full)


def dispose_env(env: Any) -> None:
    """Free a fresh rollout env, releasing EVERY client it owns.

    Delegates to ``env.dispose()`` so envs with secondary worlds (the
    domino env's counterfactual-probe client) release them too - a raw
    ``p.disconnect(_physics_client_id)`` leaked the probe world per
    fresh validation env (~150MB each, machine-freezing across
    parallel runs).
    """
    dispose = getattr(env, "dispose", None)
    if callable(dispose):
        dispose()
        return
    client_id = env._physics_client_id  # pylint: disable=protected-access
    p.disconnect(physicsClientId=client_id)


def rollout_states(
    base_env: Any,
    init_state: State,
    actions: List[Action],
    physical_params: Dict[str, float],
    post_step: Optional[Callable[[Any, State, int],
                                 None]] = None) -> List[State]:
    """Free-run the base sim from ``init_state`` under ``actions``.

    ``post_step(env, state, i)`` (optional) runs after each action with
    the live env, the post-step state, and the step index. The rollout
    objective uses it to run the residual rules in-the-loop: rules that
    emit physics commands queue them on ``env`` there, so the commands
    shape the remainder of THIS rollout (feature-update rules remain
    scoring-side only; see ``_iter_rollout_residual_terms``).

    ``base_env`` is either an env instance or a zero-arg FACTORY: a
    factory is invoked to build a fresh env for this single rollout and
    the fresh env's PyBullet client is disconnected before returning. A
    forked child of a :func:`fork_template` wave uses its copy of the
    template world instead, which is the same fresh world. Either world
    is built for the level ``init_state`` belongs to
    (:func:`~predicators.code_sim_learning.scene_loader.scene_for`), so
    a recording replays the same whichever levels came after it.
    Fresh per-rollout worlds are what make repeated evaluations of the
    same theta deterministic - state-level resets on a shared env leave
    history-dependent residuals (near-matching bodies skipped by the
    reconstruction diff, auxiliary robot joints no reset touches), and
    even a bit-identical ``p.restoreState`` world diverges after a
    heavy-contact rollout via solver-internal state. Measured on
    run_20260708_213258: same-theta SSE alternated 0.15/78 on a shared
    env, which corrupted the grid seed and floored the identifiability
    probe (noise floor 82.9 -> every param "NOT identified").

    Resets once to ``init_state`` (zeroing velocities so the rollout
    begins at rest, matching how a recorded cascade starts), applies the
    candidate physics in place (undeclared registry params pinned to env
    defaults, see :func:`_pin_all_physical_params`), then steps WITHOUT
    resetting so momentum accrues in-sim. Returns the post-step state
    after each action (length == ``len(actions)``).
    """
    global _NUM_ROLLOUTS  # pylint: disable=global-statement
    _NUM_ROLLOUTS += 1
    env = base_env
    if callable(base_env):
        env = _forked_template_copy(base_env, init_state) or \
            _build_world(base_env, init_state)
        trace_world(env)
    try:
        # pylint: disable-next=protected-access
        with replay_physics(env._physics_client_id):
            _pin_all_physical_params(env, physical_params)
            env._set_state(init_state)  # pylint: disable=protected-access
            _zero_all_velocities(env)
            # Re-apply after _set_state in case a reset path ever touches
            # dynamics.
            _pin_all_physical_params(env, physical_params)
            out: List[State] = []
            for i, action in enumerate(actions):
                state = env.step(action)
                if post_step is not None:
                    post_step(env, state, i)
                out.append(state)
        return out
    finally:
        _MEMORY_WRITTEN.update(
            getattr(env, "memory_written_by_step", None) or {})
        if env is not base_env:
            dispose_env(env)
