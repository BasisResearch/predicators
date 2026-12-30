"""Composed PyBullet domino environment.

This module provides the main environment class that composes multiple
components (dominoes, fans, balls, etc.) into a single environment.

The observable simulation core (workspace, tables, body composition,
state read/write, the physical-parameter registry) lives in
:mod:`predicators.envs.pybullet_domino.sim_core`, which may be surfaced
to learning agents as reference source. This module holds what an agent
must learn or must not see: the physical parameters each instance
really runs with (the eval world's friction and heavy-block masses vs.
a planning sim's belief), the per-step component dynamics, the
predicates, task generation, the task evaluator and the cascade
certificate's counterfactual probe.
"""

import dataclasses
import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pybullet as p

from predicators.envs.pybullet_domino.cascade_certificate import \
    NO_PROBE_REASON, StepOption, check_cascade_legitimacy, \
    count_movable_blocks_used
from predicators.envs.pybullet_domino.components.ball_component import \
    BallComponent
from predicators.envs.pybullet_domino.components.base_component import \
    DominoEnvComponent
from predicators.envs.pybullet_domino.components.domino_component import \
    DominoComponent
from predicators.envs.pybullet_domino.components.fan_component import \
    FanComponent
from predicators.envs.pybullet_domino.components.grid_component import \
    GridComponent
from predicators.envs.pybullet_domino.components.ramp_component import \
    RampComponent
from predicators.envs.pybullet_domino.components.stairs_component import \
    StairsComponent
from predicators.envs.pybullet_domino.sim_core import PyBulletDominoBaseEnv
from predicators.envs.pybullet_domino.task_generators import goal_text
# pylint: disable-next=line-too-long
from predicators.envs.pybullet_domino.task_generators.domino_task_generator import \
    DominoTaskGenerator
from predicators.settings import CFG
from predicators.structs import Action, EnvironmentTask, GroundAtom, Object, \
    Observation, ParameterizedOption, Predicate, State, TaskEvaluator


def clean_push_in_states(states: Sequence[State], first_action: int,
                         greens: Sequence[Object]) -> bool:
    """Whether the contacts that ``states`` carry show a clean push.

    The rule of ``PyBulletDominoComposedEnv.clean_push_contacts`` for a
    rollout in an agent's model, whose states each say what the robot
    touched in the action that led to them. A state without that record
    (one of the real episode, or a hand-made one) proves nothing.
    """
    dominoes = {obj.name for obj in states[0] if obj.type.name == "domino"}
    allowed = {green.name for green in greens}
    reached = states[first_action + 1:]
    for state in reached:
        carried = getattr(state, "simulator_state", None)
        if not isinstance(carried, dict) or "robot_touches" not in carried:
            return False
        for name, by_fingertip in carried["robot_touches"]:
            if name in dominoes and not (by_fingertip and name in allowed):
                return False
    return bool(reached)


class DominoEvaluator(TaskEvaluator):
    """Task evaluator for min-block / system-ID tasks.

    ``terminated`` is the inherited goal-atom check (the target
    toppled, however that happened). The success bonus is gated on
    cascade legitimacy, and each movable (blue) domino the cascade
    consumes - toppled, or shoved off its stand as a slide-relay -
    costs ``CFG.domino_block_cost`` reward, so an over-built
    (denser-than-needed) chain succeeds at lower reward while an
    under-built one fails to topple the target. The oracle K* (the
    searched minimum blues at the true friction) deliberately does NOT
    live here: this object ships on the agent-facing ``Task``, so it
    must hold no oracle quantity - K* travels env-side via
    ``EnvironmentTask.offline_task_metrics``.

    The evaluator itself stores no env handle (which is what makes
    shipping it on the ``Task`` leak-free); the certificate's
    counterfactual push probe needs physics, so callers that own an
    env pass it per call as ``sim_env`` (``BaseEnv`` passes the true
    env, the sandbox's verdict path passes the agent's belief env) and
    the probe binding never outlives the call. Without a ``sim_env``
    the certificate runs its pure state/action rules only, and a
    goal-reaching sequence that passes them fails closed:
    ``replay_unchecked`` tells that case from a broken rule.
    """

    def __init__(self,
                 goal: Set[GroundAtom],
                 num_movables: Optional[int] = None) -> None:
        """``num_movables`` is the number of movable (blue) dominoes staged in
        the task's scene, bounding the worst-case toppled-blue cost; it
        defaults to the min-block budget flag for the min-block / heavy task
        families, and the plain chain generator passes its actual count."""
        super().__init__(goal)
        if num_movables is None:
            num_movables = CFG.domino_min_block_num_blues
        assert CFG.domino_block_cost * num_movables < 1.0, \
            "A legitimate success must outscore any failure."
        # Per-trajectory memo for _certify: reward/solved/_certify are
        # called back-to-back on the same states list and the probe is
        # a physics rollout, so recomputing per call would triple the
        # sim cost. Identity-keyed (never content-keyed): only reused
        # while the SAME states/labels objects with the SAME length are
        # scored.
        # It also keeps the replay note and whether the replay rule went
        # unchecked for want of a ``sim_env``.
        self._certify_memo: Optional[Tuple[Tuple[int, ...], Tuple[bool, str],
                                           str, bool]] = None

    def reward(self,
               states: Sequence[State],
               step_options: Optional[Sequence[StepOption]],
               sim_env: Optional[Any] = None) -> float:
        ok, _ = self._certify(states, step_options, sim_env=sim_env)
        bonus = float(self.terminated(states[-1]) and ok)
        return bonus - CFG.domino_block_cost * \
            count_movable_blocks_used(states)

    def _certify(self,
                 states: Sequence[State],
                 step_options: Optional[Sequence[StepOption]],
                 sim_env: Optional[Any] = None) -> Tuple[bool, str]:
        """Min-block episodes must be genuine start-block cascades.

        The final-state checks cannot see HOW the target fell; this
        rejects episodes where the robot toppled anything other than the
        green start block (via its Push), so place-knock / push-a-blue /
        flail-knock exploits earn no bonus even when the goal atoms
        hold. Consumed by ``BaseEnv.check_episode_trajectory`` /
        ``BaseEnv.evaluate_episode``. ``sim_env`` (a domino env, when
        the caller owns one) supplies the counterfactual push probe.
        """
        key = (id(states), len(states), id(states[-1]), id(step_options),
               id(sim_env))
        if self._certify_memo is not None and self._certify_memo[0] == key:
            return self._certify_memo[1]
        probe = getattr(sim_env, "run_counterfactual_cascade_probe", None)
        if probe is None and sim_env is not None:
            # Scene-built simulators have no domain evaluator methods.
            # Keep certification in the harness, not in their reference
            # source, and replay on their own model rather than a GT twin.
            # pylint: disable-next=import-outside-toplevel
            from predicators.envs.pybullet_domino.cascade_probe import \
                run_model_cascade_probe

            def model_probe(
                    pre_push_state: State, greens: Sequence[Object],
                    goal: Set[GroundAtom],
                    push_params: Optional[Tuple[float,
                                                ...]]) -> Tuple[bool, str]:
                return run_model_cascade_probe(sim_env, pre_push_state, greens,
                                               goal, push_params)

            probe = model_probe

        replays: List[str] = []

        def probe_and_note(
                pre_push_state: State, greens: Sequence[Object],
                goal: Set[GroundAtom],
                push_params: Optional[Tuple[float, ...]]) -> Tuple[bool, str]:
            assert probe is not None
            ok, detail = probe(pre_push_state, greens, goal, push_params)
            # The probe's detail is "<what was replayed>: <outcome>"; the
            # replay half is the agent-facing verdict note.
            replays.append(detail.split(": ", 1)[0])
            return ok, detail

        def clean_push(first_action: int, greens: Sequence[Object]) -> bool:
            if not CFG.domino_contact_verdict or sim_env is None:
                return False
            if hasattr(sim_env, "clean_push_contacts") and \
                    sim_env.clean_push_contacts(states, first_action, greens):
                return True
            # An agent's model is not the world of the episode: the states
            # of its rollouts carry what the robot touched.
            return CFG.rehearsal_contact_verdict and \
                clean_push_in_states(states, first_action, greens)

        verdict = check_cascade_legitimacy(
            states,
            self.goal,
            step_options,
            probe=probe_and_note if probe is not None else None,
            clean_push=clean_push)
        unchecked = probe is None and verdict == (False, NO_PROBE_REASON)
        self._certify_memo = (key, verdict, replays[-1] if replays else "",
                              unchecked)
        return verdict

    def verdict_note(self,
                     states: Sequence[State],
                     step_options: Optional[Sequence[StepOption]],
                     sim_env: Optional[Any] = None) -> str:
        """The push the certificate replayed and the substrate it replayed on,
        when the verdict needed the counterfactual probe; "" otherwise."""
        self._certify(states, step_options, sim_env=sim_env)
        assert self._certify_memo is not None
        return self._certify_memo[2]

    def replay_unchecked(self,
                         states: Sequence[State],
                         step_options: Optional[Sequence[StepOption]],
                         sim_env: Optional[Any] = None) -> bool:
        """Whether the sequence reached the counterfactual push rule with no
        ``sim_env`` to replay on, so the rule was not checked."""
        self._certify(states, step_options, sim_env=sim_env)
        assert self._certify_memo is not None
        return self._certify_memo[3]

    def offline_metrics(
            self, states: Sequence[State],
            step_options: Optional[Sequence[StepOption]]) -> Dict[str, float]:
        del step_options  # unused
        return {"k_used": float(count_movable_blocks_used(states))}

    def objective_description(self) -> str:
        c = CFG.domino_block_cost
        return ("The episode reward is EXACTLY:\n"
                f"  reward = (1.0 if certified success else 0.0) - {c} x "
                "(number of movable (blue) dominoes consumed)\n"
                "A blue is consumed when it ends the episode toppled, or "
                "was shoved off its stand while not held - whether or not "
                "you placed it, and regardless of success. Examples: a "
                f"certified success consuming 2 blues scores {1 - 2 * c:g}; "
                "a failed or rejected episode that consumed 1 blue scores "
                f"{-c:g}; no success and nothing consumed scores 0. There "
                "are no other reward terms.\n"
                "Certified success = the target domino topples via a "
                "legitimate cascade seeded by pushing the green start block. "
                "Only the blue dominoes may be rearranged: the green start "
                "block, the targets, and any gray blocks must stay "
                "untouched at their staged poses, upright and never held, "
                "until the green is pushed, and nothing may topple before "
                "that push. Only the green block may ever be pushed, so the "
                "cascade must bridge the gap with blue dominoes. Legitimacy "
                "is verified by re-simulating the push from the pre-push "
                "scene with the same Push skill but only the fingertips "
                "able to touch anything (the arm's body is intangible): the "
                "layout you built must cascade to the goal under the legal "
                "fingertip push alone - topples that needed the arm's body "
                "earn nothing. The cascade must also reach the target in the "
                "episode itself: once the scene is at rest with the green "
                "or any other domino toppled and a target standing, no "
                "later topple counts. Extra consumed blues cost reward but "
                "never invalidate a success, so a robust over-built cascade "
                "always outscores a failed minimal one.")


class PyBulletDominoComposedEnv(PyBulletDominoBaseEnv):
    """A PyBullet domino environment composed of modular components.

    This environment supports:
    - Domino blocks that can topple through collisions
    - Fans that blow wind (optional)
    - Balls that can be moved by wind and collisions (optional)
    - Additional components can be added via the component system

    Components are initialized and composed at construction time. The
    scene, bodies and state handling are inherited from the sim core
    ``PyBulletDominoBaseEnv``.
    """

    _domino_component: Optional[DominoComponent]

    def __init__(self,
                 components: List[DominoEnvComponent],
                 use_gui: bool = False,
                 **kwargs: Any) -> None:
        """Initialize the composed domino environment.

        Args:
            components: List of components to include in the environment.
            use_gui: Whether to use PyBullet GUI.
        """
        # Find specific component types for convenience (the domino
        # component is found by the sim core).
        self._fan_component: Optional[FanComponent] = None
        self._ball_component: Optional[BallComponent] = None
        for comp in components:
            if isinstance(comp, FanComponent):
                self._fan_component = comp
            elif isinstance(comp, BallComponent):
                self._ball_component = comp

        # Wire up fan -> ball wind connection if both present
        # (done after PyBullet init in _store_pybullet_bodies)

        super().__init__(components, use_gui, **kwargs)

        # Create predicates for robot (HandEmpty, Holding)
        self._create_robot_predicates()

        # Dedicated world for the certificate's counterfactual push probe
        # (see run_counterfactual_cascade_probe); created on first use.
        self._cascade_probe_env: Optional[PyBulletDominoComposedEnv] = None
        # This episode's robot contacts, as (action index, robot link,
        # body), under CFG.domino_contact_verdict; the index counts the
        # actions since the last reset.
        self._robot_touches: Set[Tuple[int, int, int]] = set()
        self._episode_actions = 0
        # The real Push skill the probe replays; resolved lazily from
        # the ground-truth options on first probe.
        self._probe_push_option: Optional[ParameterizedOption] = None

    def reset(self,
              train_or_test: str,
              task_idx: int,
              render: bool = False) -> Observation:
        self._robot_touches = set()
        self._episode_actions = 0
        return super().reset(train_or_test, task_idx, render)

    def step(self, action: Action, render_obs: bool = False) -> Observation:
        observation = super().step(action, render_obs)
        self._episode_actions += 1
        return observation

    def _after_physics_substep(self) -> None:
        if not CFG.domino_contact_verdict or \
                self._skip_domain_specific_dynamics:
            return
        robot_id = self._pybullet_robot.robot_id
        for contact in p.getContactPoints(
                bodyA=robot_id, physicsClientId=self._physics_client_id):
            self._robot_touches.add(
                (self._episode_actions, contact[3], contact[2]))

    def clean_push_contacts(self, states: Sequence[State], first_action: int,
                            greens: Sequence[Object]) -> bool:
        """Whether ``states`` is this episode and, from action ``first_action``
        on, the robot touched no domino but the pushed ``greens``, and those
        with its fingertips only."""
        if len(states) - 1 != self._episode_actions:
            return False
        assert self._domino_component is not None
        dominoes = {d.id for d in self._domino_component.dominos}
        allowed = {g.name for g in greens}
        green_ids = {
            d.id
            for d in self._domino_component.dominos if d.name in allowed
        }
        robot = self._pybullet_robot
        fingertips = {robot.left_finger_id, robot.right_finger_id}
        for action, link, body in self._robot_touches:
            if action < first_action or body not in dominoes:
                continue
            if body not in green_ids or link not in fingertips:
                return False
        return True

    def _configure_instance_physics(self) -> None:
        """Apply this instance's role-specific physical params."""
        # Apply the configured domino friction to the live bodies. Two roles,
        # distinguished by how this instance was constructed:
        #   * eval/"real" env (skip_residual_dynamics=False, e.g. main.py) ->
        #     CFG.domino_true_friction;
        #   * planning base sim (skip_residual_dynamics=True — the approaches'
        #     base envs / option models, the same flag that already denies
        #     planners the ground-truth delayed dynamics) ->
        #     CFG.domino_planning_friction when set (else true friction).
        # Setting planning friction above true friction makes an uncalibrated
        # planner over-estimate topple reach (min-block / system-ID
        # experiments). Only applied when it differs from the built-in
        # default, so existing runs are physically untouched; re-applied
        # automatically after every reset_state.
        friction = CFG.domino_true_friction
        if self._skip_domain_specific_dynamics and \
                CFG.domino_planning_friction is not None:
            friction = CFG.domino_planning_friction
        if self._domino_component is not None and abs(
                friction - self._domino_component.domino_friction) > 1e-9:
            self.set_domino_physical_params(lateral_friction=friction)
        # Heavy-block tasks: planning sims BELIEVE the heavy gray blocks
        # are ordinary dominoes (normal mass), so their rollouts propagate
        # a chain straight through one. The eval env keeps the true heavy
        # mass, asserted at reset.
        if CFG.domino_heavy_block_tasks \
                and self._domino_component is not None \
                and self._skip_domain_specific_dynamics:
            self.set_domino_physical_params(block_mass=self.domino_mass)

    def _create_robot_predicates(self) -> None:
        """Create robot-specific predicates."""
        if self._domino_component is not None:
            domino_type = self._domino_component.domino_type
            self._HandEmpty = Predicate("HandEmpty", [self._robot_type],
                                        self._HandEmpty_holds)
            self._Holding: Optional[Predicate] = Predicate(
                "Holding", [self._robot_type, domino_type],
                self._Holding_holds)
        else:
            # Create dummy predicates if no domino component
            self._HandEmpty = Predicate("HandEmpty", [self._robot_type],
                                        lambda s, o: True)
            self._Holding = None

    @classmethod
    def get_name(cls) -> str:
        return "pybullet_domino_composed"

    # =========================================================================
    # PROPERTIES (Predicates)
    # =========================================================================

    @property
    def predicates(self) -> Set[Predicate]:
        """Return all predicates from all components plus robot predicates."""
        all_preds = {self._HandEmpty}
        if self._Holding is not None:
            all_preds.add(self._Holding)
        for comp in self._components:
            all_preds |= comp.get_predicates()
        if self._ball_component is not None:
            all_preds.add(self._ball_component.BallAtTarget)
        return all_preds

    @property
    def goal_predicates(self) -> Set[Predicate]:
        """Return goal predicates from all components."""
        goal_preds: Set[Predicate] = set()
        for comp in self._components:
            goal_preds |= comp.get_goal_predicates()
        if self._ball_component is not None:
            goal_preds.add(self._ball_component.BallAtTarget)
        return goal_preds

    # =========================================================================
    # PYBULLET INITIALIZATION
    # =========================================================================

    def _store_pybullet_bodies(self, pybullet_bodies: Dict[str, Any]) -> None:
        """Initialize and store PyBullet bodies for all components."""
        super()._store_pybullet_bodies(pybullet_bodies)

        # Wire up fan -> ball connection if both present
        if self._fan_component is not None and self._ball_component is not None:
            self._fan_component.set_wind_target(self._ball_component.ball_id)

    # =========================================================================
    # STATE MANAGEMENT
    # =========================================================================

    def _get_domain_specific_feature(self, obj: Object, feature: str) -> float:
        """Extract state feature for an object."""
        result = self._component_feature(obj, feature)
        if result is not None:
            return result

        # Grid helper objects (loc/angle/direction) are injected by the
        # ground-truth models during oracle / process planning and own no
        # live component here. GridComponent is the canonical home for the
        # grid logic, so reconstruct their features from their names. This
        # lets the _get_state round-trip in _set_state succeed even when the
        # env itself is built grid-free.
        result = GridComponent.reconstruct_feature_from_name(obj, feature)
        if result is not None:
            return result

        raise ValueError(f"Unknown feature {feature} for object {obj}")

    def _set_domain_specific_state(self, state: State) -> None:
        """Reset each component and update ball state reference."""
        super()._set_domain_specific_state(state)

        if self._ball_component is not None:
            self._ball_component.set_current_state(state)

    def _domain_specific_step(self) -> None:
        """Run component physics updates (e.g., fan wind simulation)."""
        for comp in self._components:
            comp.step()

        # Update ball component's state reference
        if self._ball_component is not None:
            state = self._get_state()
            self._ball_component.set_current_state(state)

    def dispose(self) -> None:
        """Disconnect every client this instance owns.

        The counterfactual-probe world is a second full PyBullet client
        created lazily by :meth:`_get_cascade_probe_env`; disconnecting
        only ``_physics_client_id`` (what generic callers used to do)
        leaked it - ~150MB per fresh validation env, enough to freeze a
        16GB machine across parallel runs. Probe world first: the main
        client may already be dead (crash recovery), and ``super()``
        raising must not strand the probe.
        """
        if self._cascade_probe_env is not None:
            probe = self._cascade_probe_env
            self._cascade_probe_env = None
            probe.dispose()
        super().dispose()

    def _get_cascade_probe_env(self) -> "PyBulletDominoComposedEnv":
        """The dedicated probe world for the counterfactual push probe.

        A fresh instance of this env's own class (created once, then
        reused) so probing never contaminates this world with residual
        velocities, solver state, or the finger body. Same-class
        construction gives the probe world the same body pool in the
        same order, which is what lets it ``_set_state`` this env's
        states (their objects carry this world's pybullet ids - the
        same id-coincidence contract the option model's belief env
        already relies on). The live physics overrides are re-mirrored
        on every call because sysID artifacts move between episodes.
        """
        if self._cascade_probe_env is None:
            # Concrete env classes take (use_gui, **kwargs) and build
            # their own component list; only this abstract composed base
            # takes `components`, and it is never instantiated directly.
            # pylint: disable-next=no-value-for-parameter
            self._cascade_probe_env = type(self)(  # type: ignore[call-arg]
                use_gui=False,
                skip_residual_dynamics=self._skip_domain_specific_dynamics)
        probe_env = self._cascade_probe_env
        # The constructor initializes declared parameters, but the live
        # model may have been fitted since then. Mirror those too, not
        # only the native component's material overrides below.
        probe_env.apply_physical_param_overrides(dict(
            self._agent_param_values))
        # pylint: disable-next=protected-access
        probe_component = probe_env._domino_component
        if self._domino_component is not None and probe_component is not None:
            override = self._domino_component.physical_param_override
            if override:
                probe_component.set_physical_params(**override)
        return probe_env

    def run_counterfactual_cascade_probe(
            self,
            pre_push_state: State,
            greens: Sequence[Object],
            goal: Set[GroundAtom],
            push_params: Optional[Tuple[float,
                                        ...]] = None) -> Tuple[bool, str]:
        """Counterfactual clean-push probe for the cascade certificate.

        From ``pre_push_state``, re-runs the REAL Push skill on each
        green (in the given order) in the dedicated probe world - this
        env's physics, the episode's own ``push_params`` when recorded,
        every robot link except the fingertips collision-masked - and
        reports whether the push cascades to the goal atoms. When this
        env carries a ``probe_process_model_factory`` (a sim-learning
        approach's belief env), the replay runs on the combined
        substrate (learned residual rules applied per step); a passing
        combined verdict is then double-checked base-only with the same
        attempt count, purely as a diagnostic of whether the rules were
        load-bearing. See
        ``cascade_probe`` for the fidelity contract and the rationale.
        """
        # pylint: disable-next=import-outside-toplevel
        from predicators.envs.pybullet_domino import cascade_probe
        if self._probe_push_option is None:
            # Lazy: the env layer imports no ground-truth models at
            # module scope; the probe needs the real Push skill (its
            # controller IS the fidelity contract), and get_gt_options
            # caches its skill simulator, so this costs one lookup.
            # pylint: disable-next=import-outside-toplevel
            from predicators.ground_truth_models import get_gt_options

            # The composite Push whatever library the agent is given
            # (CFG.skill_library): the probe's contract is this
            # controller, not the agent's interface.
            self._probe_push_option = next(opt for opt in get_gt_options(
                getattr(self, "_skill_env_name", self.get_name()),
                skill_library="composite") if opt.name == "Push")
        factory = self.probe_process_model_factory
        ok, detail = cascade_probe.run_counterfactual_push_probe(
            self._get_cascade_probe_env(),
            pre_push_state,
            greens,
            goal,
            push_params,
            push_option=self._probe_push_option,
            process_model_factory=factory)
        if factory is not None and ok:
            # Load-bearing-rules diagnostic: a combined-substrate pass
            # whose base-only replay fails means the learned rules
            # carried the verdict - fine when they model a process the
            # base sim lacks, a calibration smell when they compensate
            # for undeclared physical params. The base-only replay MUST
            # use the same attempt count as the combined probe: replay
            # attempts are nondeterministic (residual solver state in
            # the reused probe world), so an any-of-N pass compared
            # against a 1-of-1 pass flags knife-edge layouts as
            # "load-bearing" even when the rules are a physical no-op.
            # The note rides the harness-internal ``reason`` channel
            # only, and is evidence, not proof - a sufficiently
            # knife-edge layout can still fail all base-only attempts
            # by chance.
            base_ok, _ = cascade_probe.run_counterfactual_push_probe(
                self._get_cascade_probe_env(),
                pre_push_state,
                greens,
                goal,
                push_params,
                push_option=self._probe_push_option)
            if not base_ok:
                note = ("the learned residual rules appear load-bearing "
                        "for this verdict (no base-sim-only replay "
                        "attempt cascades)")
                logging.info("[cascade probe] %s", note)
                detail = f"{detail}; {note}"
        return ok, detail

    # =========================================================================
    # PREDICATE HOLD FUNCTIONS
    # =========================================================================

    def _HandEmpty_holds(self, state: State,
                         _objects: Sequence[Object]) -> bool:
        """Check if robot hand is empty."""
        if self._domino_component is None:
            return True
        dominos = state.get_objects(self._domino_component.domino_type)
        for domino in dominos:
            if state.get(domino, "is_held"):
                return False
        return True

    def _Holding_holds(self, state: State, objects: Sequence[Object]) -> bool:
        """Check if robot is holding a specific domino."""
        _, domino = objects
        return state.get(domino, "is_held") > 0.5

    # =========================================================================
    # COMPONENT CONSTRUCTION HELPERS
    # =========================================================================

    @classmethod
    def _make_domino_component(
            cls, workspace_bounds: Dict[str, float]) -> DominoComponent:
        """Build a domino component sized to the configured task ranges."""
        max_dominos = max(max(CFG.domino_train_num_dominos),
                          max(CFG.domino_test_num_dominos))
        max_targets = max(max(CFG.domino_train_num_targets),
                          max(CFG.domino_test_num_targets))
        max_pivots = max(max(CFG.domino_train_num_pivots),
                         max(CFG.domino_test_num_pivots))
        if CFG.domino_min_block_tasks or CFG.domino_heavy_block_tasks:
            # Need slots for the start + target + all staged blues, plus
            # one more for the heavy gray obstacle in heavy-block mode.
            extra = 3 if CFG.domino_heavy_block_tasks else 2
            max_dominos = max(max_dominos,
                              CFG.domino_min_block_num_blues + extra)
        return DominoComponent(num_dominos_max=max_dominos,
                               num_targets_max=max_targets,
                               num_pivots_max=max_pivots,
                               workspace_bounds=workspace_bounds)

    # =========================================================================
    # TASK GENERATION
    # =========================================================================

    def _generate_train_tasks(self) -> List[EnvironmentTask]:
        """Generate training tasks."""
        tasks = self._make_tasks(
            num_tasks=CFG.num_train_tasks,
            possible_num_dominos=CFG.domino_train_num_dominos,
            possible_num_targets=CFG.domino_train_num_targets,
            possible_num_pivots=CFG.domino_train_num_pivots,
            turn_ratio=CFG.domino_train_turn_ratio,
            rng=self._train_rng,
            cache_tag="train")
        return self._say_what_a_rejection_does(
            tasks, goal_text.REJECTED_IN_TRAINING_NL)

    def _generate_test_tasks(self) -> List[EnvironmentTask]:
        """Generate test tasks."""
        tasks = self._make_tasks(
            num_tasks=CFG.num_test_tasks,
            possible_num_dominos=CFG.domino_test_num_dominos,
            possible_num_targets=CFG.domino_test_num_targets,
            possible_num_pivots=CFG.domino_test_num_pivots,
            turn_ratio=CFG.domino_test_turn_ratio,
            rng=self._test_rng,
            cache_tag="test")
        return self._say_what_a_rejection_does(tasks,
                                               goal_text.REJECTED_IN_TEST_NL)

    @staticmethod
    def _say_what_a_rejection_does(tasks: List[EnvironmentTask],
                                   text: str) -> List[EnvironmentTask]:
        """``tasks`` with ``text`` at the end of the goal of each that has the
        cascade rules.

        Said here and not where a goal is written, because a cached task
        keeps its goal.
        """
        return [
            dataclasses.replace(task, goal_nl=(task.goal_nl or "") + text)
            if isinstance(task.evaluator, DominoEvaluator) else task
            for task in tasks
        ]

    def _make_tasks(self,
                    num_tasks: int,
                    possible_num_dominos: List[int],
                    possible_num_targets: List[int],
                    possible_num_pivots: List[int],
                    turn_ratio: float,
                    rng: np.random.Generator,
                    log_debug: bool = False,
                    cache_tag: str = "") -> List[EnvironmentTask]:
        """Generate tasks using task generator."""
        if self._domino_component is None:
            raise ValueError("Cannot generate tasks without domino component")

        # Create task generator
        robot_init_state = self.robot_init_state_dict()

        # Collect additional components for init dict (all except domino)
        additional_components = []
        for comp in self._components:
            if comp is not self._domino_component:
                additional_components.append(comp)

        generator = DominoTaskGenerator(
            domino_component=self._domino_component,
            robot=self._robot,
            robot_init_state=robot_init_state,
            additional_components=additional_components)

        # If ball component is present, place dominoes in upper half
        # to leave space for ball in lower half
        domino_in_upper_half = self._ball_component is not None

        def _generate_batch(n: int) -> List[EnvironmentTask]:
            return generator.generate_tasks(
                num_tasks=n,
                rng=rng,
                log_debug=log_debug,
                possible_num_dominos=possible_num_dominos,
                possible_num_targets=possible_num_targets,
                possible_num_pivots=possible_num_pivots,
                domino_in_upper_half=domino_in_upper_half,
                turn_ratio=turn_ratio)

        # Non-min-block mode: single generation pass, unchanged behaviour.
        if not (CFG.domino_min_block_tasks or CFG.domino_heavy_block_tasks):
            return self._add_pybullet_state_to_tasks(
                _generate_batch(num_tasks))

        # Min-block / system-ID mode (incl. the heavy-block task type):
        # the whole pipeline (quota loop, K* searches, differentiation
        # filters, disk cache) lives in
        # task_generators.min_block_generation. Imported lazily: that
        # module constructs DominoEvaluator from this one.
        # pylint: disable-next=import-outside-toplevel,line-too-long
        from predicators.envs.pybullet_domino.task_generators.min_block_generation import \
            make_min_block_tasks
        return make_min_block_tasks(self, generator, _generate_batch,
                                    num_tasks, rng, cache_tag, turn_ratio)


# =============================================================================
# BACKWARD-COMPATIBLE ENVIRONMENT CLASSES
# =============================================================================


class PyBulletDominoEnv(PyBulletDominoComposedEnv):
    """Backward-compatible domino environment class."""

    def __init__(self, use_gui: bool = False, **kwargs: Any) -> None:
        bounds = self._default_workspace_bounds()
        domino_comp = self._make_domino_component(bounds)
        super().__init__(components=[domino_comp], use_gui=use_gui, **kwargs)

    @classmethod
    def get_name(cls) -> str:
        return "pybullet_domino"


class PyBulletDominoFanEnv(PyBulletDominoComposedEnv):
    """Backward-compatible domino + fan + ball environment class."""

    def __init__(self, use_gui: bool = False, **kwargs: Any) -> None:
        bounds = self._default_workspace_bounds()
        domino_comp = self._make_domino_component(bounds)
        fan_comp = FanComponent(workspace_bounds=bounds,
                                table_height=self.table_height,
                                table_width=self.table_width)
        ball_comp = BallComponent(workspace_bounds=bounds,
                                  table_height=self.table_height)
        super().__init__(components=[domino_comp, fan_comp, ball_comp],
                         use_gui=use_gui,
                         **kwargs)

    @classmethod
    def get_name(cls) -> str:
        return "pybullet_domino_fan"


class PyBulletDominoFanRampEnv(PyBulletDominoComposedEnv):
    """Domino + fan + ball + ramp environment class."""

    def __init__(self, use_gui: bool = False, **kwargs: Any) -> None:
        bounds = self._default_workspace_bounds()
        domino_comp = self._make_domino_component(bounds)
        fan_comp = FanComponent(workspace_bounds=bounds,
                                table_height=self.table_height,
                                table_width=self.table_width)
        ball_comp = BallComponent(workspace_bounds=bounds,
                                  table_height=self.table_height)
        ramp_comp = RampComponent(workspace_bounds=bounds,
                                  table_height=self.table_height,
                                  max_ramps=5)
        super().__init__(
            components=[domino_comp, fan_comp, ball_comp, ramp_comp],
            use_gui=use_gui,
            **kwargs)

    @classmethod
    def get_name(cls) -> str:
        return "pybullet_domino_fan_ramp"


class PyBulletDominoFanRampStairsEnv(PyBulletDominoComposedEnv):
    """Domino + fan + ball + ramp + stairs environment class."""

    def __init__(self, use_gui: bool = False, **kwargs: Any) -> None:
        bounds = self._default_workspace_bounds()
        domino_comp = self._make_domino_component(bounds)
        fan_comp = FanComponent(workspace_bounds=bounds,
                                table_height=self.table_height,
                                table_width=self.table_width)
        ball_comp = BallComponent(workspace_bounds=bounds,
                                  table_height=self.table_height)
        ramp_comp = RampComponent(workspace_bounds=bounds,
                                  table_height=self.table_height,
                                  max_ramps=5)
        # Stairs component needs reference to domino type for positioning
        stairs_comp = StairsComponent(workspace_bounds=bounds,
                                      table_height=self.table_height,
                                      domino_type=domino_comp.domino_type,
                                      enabled=True)
        super().__init__(components=[
            domino_comp, fan_comp, ball_comp, ramp_comp, stairs_comp
        ],
                         use_gui=use_gui,
                         **kwargs)

        # Store reference to stairs component
        self._stairs_component = stairs_comp

    @classmethod
    def get_name(cls) -> str:
        return "pybullet_domino_fan_ramp_stairs"


if __name__ == "__main__":
    import sys
    import time

    from predicators import utils

    # Choose which environment to test
    # Options: "domino", "domino_fan", "domino_fan_ramp",
    # "domino_fan_ramp_stairs"
    # Change this to test different environments
    test_env = "domino_fan_ramp_stairs"
    test_env = "domino"
    if len(sys.argv) > 1:
        test_env = sys.argv[1]

    CFG.domino_min_block_tasks = False
    CFG.domino_true_friction = 0.1
    CFG.domino_min_block_span_lo = 0.13
    CFG.domino_min_block_span_hi = 0.30
    CFG.domino_min_block_num_blues = 4

    # Configure environment
    CFG.seed = 1
    CFG.num_train_tasks = 0
    CFG.num_test_tasks = 10

    # Domino configuration
    CFG.domino_initialize_at_finished_state = True
    CFG.domino_use_domino_blocks_as_target = True
    CFG.domino_has_glued_dominos = False
    CFG.domino_test_num_dominos = [3]
    CFG.domino_test_num_targets = [1, 2]
    CFG.domino_test_num_pivots = [0]

    # Fan/ball configuration
    CFG.domino_fan_ball_position_tolerance = 0.04
    CFG.fan_known_controls_relation = True
    CFG.fan_fans_blow_opposite_direction = False

    # Create environment based on selection
    demo_env: PyBulletDominoComposedEnv
    if test_env == "domino":
        print("Creating PyBulletDominoEnv...")
        CFG.env = "pybullet_domino"
        demo_env = PyBulletDominoEnv(use_gui=True)
    elif test_env == "domino_fan":
        print("Creating PyBulletDominoFanEnv...")
        CFG.env = "pybullet_domino_fan"
        demo_env = PyBulletDominoFanEnv(use_gui=True)
    elif test_env == "domino_fan_ramp":
        print("Creating PyBulletDominoFanRampEnv...")
        CFG.env = "pybullet_domino_fan_ramp"
        demo_env = PyBulletDominoFanRampEnv(use_gui=True)
    elif test_env == "domino_fan_ramp_stairs":
        print("Creating PyBulletDominoFanRampStairsEnv...")
        CFG.env = "pybullet_domino_fan_ramp_stairs"
        demo_env = PyBulletDominoFanRampStairsEnv(use_gui=True)
    else:
        raise ValueError(f"Unknown environment: {test_env}")

    # Generate test tasks
    print("Generating test tasks...")
    test_tasks = demo_env._generate_test_tasks()  # pylint: disable=protected-access

    print(f"\nGenerated {len(test_tasks)} tasks")
    print(f"Types: {[t.name for t in demo_env.types]}")
    print(f"Predicates: {[p.name for p in demo_env.predicates]}")

    # Test each task
    for i, task in enumerate(test_tasks):
        print(f"\n{'=' * 60}")
        print(f"Task {i + 1}")
        print(f"{'=' * 60}")

        # Reset to initial state
        demo_env._set_state(task.init)  # pylint: disable=protected-access

        print("\nGoal atoms:")
        for atom in task.goal:
            print(f"  {atom}")

        # Print the initial abstract atoms (what the agent sees).
        init_atoms = utils.abstract(task.init, demo_env.predicates)
        print("\nInitial atoms (abstract state seen by the agent):")
        for atom in sorted(init_atoms, key=str):
            print(f"  {atom}")

        # Print task pretty_str
        print("\n Initial state:")
        print(task.init.pretty_str())

        try:
            for step in range(50):
                # pylint: disable=protected-access
                cur_action = Action(
                    np.array(demo_env._pybullet_robot.initial_joint_positions))
                cur_state = demo_env.step(cur_action)

                if all(atom.holds(cur_state) for atom in task.goal):
                    print(f"Goal reached at step {step}!")
                    time.sleep(2)
                    break

                time.sleep(0.02)
        except KeyboardInterrupt:
            continue

    print("\nDone!")
