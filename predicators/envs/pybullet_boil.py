"""The boil environment: hidden dynamics, tasks, and predicates.

The observable simulation core (scene geometry, body construction,
state read/write, switch mechanics) lives in
:mod:`predicators.envs.pybullet_boil_base`, which may be surfaced to
learning agents as reference source. This module holds everything an
agent must LEARN or must not see:

* the residual dynamics (``_domain_specific_step``): water filling from
  the faucet, spilling, heating on the burners, the hidden heat and its
  bubbling projection, and the human's happiness - with every constant
  of those laws (rates, capacities, thresholds, the faucet outlet and
  its alignment tolerance);
* task generation (the train/test distribution);
* predicates and goal semantics (their thresholds are what predicate
  invention rediscovers).

Example command:

python predicators/envs/pybullet_boil.py
"""
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pybullet as p

from predicators import utils
from predicators.envs.pybullet_boil_base import PyBulletBoilBaseEnv
from predicators.pybullet_helpers.objects import create_pybullet_block, \
    update_object
from predicators.settings import CFG
from predicators.structs import Action, DerivedPredicate, EnvironmentTask, \
    GroundAtom, Object, Predicate, State, StepOption, TaskEvaluator, Type


class BoilJugEvaluator(TaskEvaluator):
    """A jug that breaks, or water that spills, ends the level as lost.

    A jug has a "broken" feature only with boil_jug_breaks_on_fall, and
    a spill ends the level only with boil_spill_loses_level.
    """

    @staticmethod
    def _broken(state: State) -> bool:
        return any(
            state.get(o, "broken") > 0.5 for o in state
            if o.type.name == "jug" and "broken" in o.type.feature_names)

    @staticmethod
    def _spilled(state: State) -> bool:
        return CFG.boil_spill_loses_level and any(
            state.get(o, "spilled_level") > 0
            for o in state if o.type.name == "faucet")

    def lost(self, state: State) -> bool:
        return self._broken(state) or self._spilled(state)

    def terminated(self, state: State) -> bool:
        return self.lost(state) or super().terminated(state)

    def _certify(self,
                 states: Sequence[State],
                 step_options: Optional[Sequence[StepOption]],
                 sim_env: Optional[Any] = None) -> Tuple[bool, str]:
        del step_options, sim_env
        if any(self._broken(s) for s in states):
            return False, "A jug fell and broke."
        if any(self._spilled(s) for s in states):
            return False, "Water spilled."
        return True, ""

    def objective_description(self) -> str:
        rules = []
        if CFG.boil_jug_breaks_on_fall:
            rules.append("The jugs are glass. A jug that falls more than "
                         f"{100 * CFG.boil_jug_break_drop:g} cm breaks, and "
                         "a broken jug loses the level.")
        if CFG.boil_spill_loses_level:
            rules.append("Any spilled water loses the level. Water also "
                         "spills from a jug that tips over.")
        return " ".join(rules)


class PyBulletBoilEnv(PyBulletBoilBaseEnv):
    """A PyBullet environment that simulates boiling water in jugs using
    multiple burners and filling water from a faucet.

    - Jugs can be placed under a faucet to be filled with water (blue color).
    - Jugs can be placed on burners to heat water toward a red color.
    - Each burner and the faucet has a corresponding switch that can be toggled.
    - Spillage occurs if there is no jug under the faucet while
      the faucet is on, if a full jug stays under it, or if a jug with
      water in it tips over.

    Subclass of the observable sim core (see
    :mod:`predicators.envs.pybullet_boil_base`); this class adds the
    hidden fill/spill/heating dynamics, task generation, and predicates.
    """

    # -------------------------------------------------------------------------
    # Faucet outlet
    # -------------------------------------------------------------------------
    faucet_x_len: ClassVar[float] = 0.15
    # Faucet water outlet, expressed as a 2-D offset in the faucet's local
    # frame and mapped to the world by the standard rotation matrix R(rot):
    #     outlet = (faucet_x, faucet_y) + R(rot) @ (local_dx, local_dy)
    # This is the general rotation-matrix parameterization the learned
    # simulators use (their `_faucet_anchor_dist`), rather than the previous
    # single-distance-along-(cos, -sin) special case. The spout points along
    # the faucet's local -x axis, so the along-spout offset is -faucet_x_len;
    # the outlet sits on the spout centerline, so the lateral (local-y) offset
    # is 0. With the faucet's fixed rot = pi/2 this reproduces the original
    # outlet (faucet_x, faucet_y - faucet_x_len).
    faucet_outlet_local_dx: ClassVar[float] = -faucet_x_len
    faucet_outlet_local_dy: ClassVar[float] = 0.0

    # -------------------------------------------------------------------------
    # Jug sampling boundaries
    # -------------------------------------------------------------------------
    # A jug that moves slower than this, in metres per second, is at rest
    # for the rule of CFG.boil_jug_breaks_on_fall.
    _jug_rest_speed: ClassVar[float] = 0.05
    # A jug that leans further than this from upright, in radians, has
    # tipped over, and the water in it spills unless the robot holds it.
    jug_tipped_angle: ClassVar[float] = np.pi / 4
    # Half the room one jug needs along the shelf.
    shelf_jug_clearance: ClassVar[float] = 0.06
    jug_sample_x_margin: ClassVar[float] = 0.05
    jug_sample_y_margin_bot: ClassVar[float] = 0.4  # margin from y_lb
    jug_sample_y_margin_top: ClassVar[float] = 0.05  # margin from y_ub
    jug_sample_x_min: ClassVar[float] = PyBulletBoilBaseEnv.x_mid
    jug_sample_x_max: ClassVar[
        float] = PyBulletBoilBaseEnv.x_mid + jug_sample_x_margin * 3
    jug_sample_y_min: ClassVar[
        float] = PyBulletBoilBaseEnv.y_lb + jug_sample_y_margin_bot
    jug_sample_y_max: ClassVar[
        float] = PyBulletBoilBaseEnv.y_ub - jug_sample_y_margin_top

    # -------------------------------------------------------------------------
    # Domain-specific config
    # -------------------------------------------------------------------------
    # Speeds / rates, in water_volume units (liquid height times the base
    # sim's water_height_to_level_ratio).
    # how fast water_volume increases per step — read from CFG at runtime
    @property
    def water_fill_speed(self) -> float:
        """Water fill speed."""
        return CFG.boil_water_fill_speed * self.water_height_to_level_ratio

    water_filled_height: ClassVar[
        float] = 0.08 * PyBulletBoilBaseEnv.water_height_to_level_ratio
    # When capacity is 1, it is harder to learn the right process for
    # WaterSpilled process because for water to spill on the table is happens
    # immediately (after a period t) while for overflow, it takes requires it
    # to first reach the max capacity, then overflow (also after a period t).
    # But when capacity is say 0.083, it wouldn't allow plans that waits after
    # TurnerFaucetOn, which is not the most efficient, but also reasonable.
    # Experiment with capacity at 0.83, if this doesn't allow it to learn
    # the right process, then fallback to 0.95; -> it doesn't
    # Another idea is to change the environment to be that water doesn't
    # over flow. (magic water like in grow)
    max_jug_water_capacity: ClassVar[
        float] = 0.13 * PyBulletBoilBaseEnv.water_height_to_level_ratio
    # float] = 0.093 * water_height_to_level_ratio # the value it get if it
    # wait then TurnOff
    max_water_spill_width: ClassVar[float] = 0.3

    @classmethod
    def _jug_inner_depth(cls, state: State, jug: Object) -> float:
        """From a jug's inner bottom to the top of its walls, in metres."""
        height = cls.jug_height
        if "height" in jug.type.feature_names:
            height = state.get(jug, "height")
        return height - cls.jug_floor_thickness

    @classmethod
    def jug_water_capacity(cls, state: State, jug: Object) -> float:
        """The water_volume at which ``jug`` is full and starts to overflow.

        With ``boil_jug_capacity_at_rim``, or with jugs of varied
        height, this is the jug's own inner depth, so the water never
        stands above the rim.
        """
        if CFG.boil_jug_capacity_at_rim or CFG.boil_vary_jug_height:
            return (cls._jug_inner_depth(state, jug) *
                    cls.water_height_to_level_ratio)
        return cls.max_jug_water_capacity

    @classmethod
    def jug_filled_volume(cls, state: State, jug: Object) -> float:
        """The water_volume from which ``jug`` counts as filled.

        With jugs of varied height it is the fraction of the jug's own
        capacity that ``water_filled_height`` is of a standard jug
        filled to its rim.
        """
        if not CFG.boil_vary_jug_height:
            return cls.water_filled_height
        standard = ((cls.jug_height - cls.jug_floor_thickness) *
                    cls.water_height_to_level_ratio)
        return (cls.water_filled_height / standard *
                cls.jug_water_capacity(state, jug))

    heating_speed: ClassVar[
        float] = 0.03  # how fast the jug's "heat_level" goes up per step
    happy_speed: ClassVar[float] = 0.05

    # Partial-observability projection: bubbling_level = clip(
    #   (heat_level - BUBBLING_THRESHOLD) * BUBBLING_RAMP, 0, 1).
    BUBBLING_THRESHOLD: ClassVar[float] = 0.85
    BUBBLING_RAMP: ClassVar[float] = 1.0 / (1.0 - BUBBLING_THRESHOLD)  # ≈6.67
    # Goal threshold on the observable bubbling_level, used by
    # WaterBoiled in partial-observability mode (where heat_level is
    # not observable). bubbling_level reaches 1.0 exactly when
    # heat_level reaches the fully-observable boil point (1.0), so 0.99
    # fires at essentially the same instant while staying robust to
    # float rounding in the ramp.
    BUBBLING_BOIL_THRESHOLD: ClassVar[float] = 0.99

    # Dist thresholds. The faucet tolerance is CFG.boil_faucet_align_threshold
    # (see faucet_align_threshold below).
    burner_align_threshold: ClassVar[float] = 0.05

    # We'll store a separate 'heat' feature for jugs in the environment
    # (0.0 => fully cold/blue, 1.0 => fully hot/red).
    # We'll produce a color in step() from that.
    # -------------------------------------------------------------------------
    # Types
    # -------------------------------------------------------------------------
    # `bubbling_level` (declared on the base sim's jug types) is a derived
    # observable: ramp from 0 to 1 as internal heat crosses
    # BUBBLING_THRESHOLD. In partially-observable mode the agent must
    # infer the hidden heating process from it. The true heat itself
    # lives in ``self._heat_levels`` (see ``__init__``), never on the
    # jug Object.
    #
    # The burner and faucet types below are the base sim's, plus the
    # simulator slots the hidden dynamics keep on those objects (sim
    # features are not part of Type equality).
    _burner_type = Type("burner", ["x", "y", "z", "is_on"],
                        sim_features=["id", "prev_on"])
    # _spilled_level starts CFG.boil_spill_grace_steps fill steps below zero.
    # This delays the spill, and WaterSpilled can still test for > 0.
    _faucet_type = Type("faucet",
                        ["x", "y", "z", "rot", "is_on", "spilled_level"],
                        sim_features=["id", "_spilled_level", "prev_on"])
    _human_type = Type("human", ["happiness_level"],
                       sim_features=["id", "happiness_level"])

    def __init__(self, use_gui: bool = False, **kwargs: Any) -> None:
        max_jugs = max(max(CFG.boil_num_jugs_train),
                       max(CFG.boil_num_jugs_test))
        # Each jug's true heat, per env instance, keyed by jug name. Kept
        # off the jug Objects on purpose: a State hands the same Object
        # instances to every env that is set to it (the model arm's
        # base-sim env, a validation env), so heat stored on the object
        # would let one env's _reset_state overwrite another env's
        # running heat (a state without the privileged block zeroed it).
        self._heat_levels: Dict[str, float] = {}
        # For CFG.boil_jug_breaks_on_fall: the height at which each jug
        # was last held or at rest, by jug name.
        self._jug_ref_z: Dict[str, float] = {}
        # Where the spill block is drawn: None = at the faucet outlet, else
        # the xy of the jug that boiled over or tipped over.
        self._spill_xy: Optional[Tuple[float, float]] = None

        # Create humans - one for each possible jug
        self._humans: List[Object] = []
        max_humans = max_jugs  # Same as max jugs
        for i in range(max_humans):
            human_obj = Object(f"human{i}", self._human_type)
            self._humans.append(human_obj)

        # Keep track of the spilled water block (None if no spill yet)
        self._spilled_water_id: Optional[int] = None

        super().__init__(use_gui, **kwargs)

        # Optionally, define some relevant predicates
        self._JugFilled = Predicate("JugFilled", [self._jug_type],
                                    self._JugFilled_holds)
        self._JugNotFilled = Predicate(
            "JugNotFilled", [self._jug_type],
            lambda s, o: not self._JugFilled_holds(s, o))
        self._JugAtCapacity = Predicate("JugAtCapacity", [self._jug_type],
                                        self._JugAtCapacity_holds)
        self._WaterBoiled = Predicate("WaterBoiled", [self._jug_type],
                                      self._WaterBoiled_holds)
        self._BurnerOn = Predicate("BurnerOn", [self._burner_type],
                                   self._BurnerOn_holds)
        self._FaucetOn = Predicate("FaucetOn", [self._faucet_type],
                                   self._FaucetOn_holds)
        self._BurnerOff = Predicate(
            "BurnerOff", [self._burner_type],
            lambda s, o: not self._BurnerOn_holds(s, o))
        self._FaucetOff = Predicate(
            "FaucetOff", [self._faucet_type],
            lambda s, o: not self._FaucetOn_holds(s, o))
        self._Holding = Predicate("Holding",
                                  [self._robot_type, self._jug_type],
                                  self._Holding_holds)
        self._JugAtBurner = Predicate("JugAtBurner",
                                      [self._jug_type, self._burner_type],
                                      self._JugOnBurner_holds)
        self._JugAtFaucet = Predicate("JugAtFaucet",
                                      [self._jug_type, self._faucet_type],
                                      self._JugAtFaucet_holds)
        self._JugNotAtBurnerOrFaucet = Predicate(
            "JugNotAtBurnerOrFaucet", [self._jug_type],
            self._JugNotAtBurnerOrFaucet_holds)
        self._NoJugAtFaucet = Predicate("NoJugAtFaucet", [self._faucet_type],
                                        self._NoJugAtFaucet_holds)
        self._NoJugAtBurner = Predicate("NoJugAtBurner", [self._burner_type],
                                        self._NoJugAtBurner_holds)
        self._HandEmpty = Predicate("HandEmpty", [self._robot_type],
                                    self._HandEmpty_holds)
        self._WaterSpilled = Predicate("WaterSpilled", [],
                                       self._WaterSpilled_holds)
        self._NoWaterSpilled = Predicate("NoWaterSpilled", [],
                                         self._NoWaterSpilled_holds)
        self._HumanHappy = Predicate(
            "HumanHappy",
            [self._human_type, self._jug_type, self._burner_type],
            self._HumanHappy_holds)
        self._TaskCompleted = Predicate("TaskCompleted", [],
                                        self._TaskCompleted_holds)
        self._NoJugAtFaucetOrJugAtFaucetAndReachedCapacity = DerivedPredicate(
            "NoJugAtFaucetOrAtFaucetAndReachedCapacity",
            [self._jug_type, self._faucet_type],
            self._NoJugAtFaucetOrJugAtFaucetAndReachedCapacity_holds,
            auxiliary_predicates={
                self._JugAtFaucet, self._JugAtCapacity, self._NoJugAtFaucet
            })
        self._NoJugAtFaucetOrJugAtFaucetAndFilled = DerivedPredicate(
            "NoJugAtFaucetOrAtFaucetAndFilled",
            [self._jug_type, self._faucet_type],
            self._NoJugAtFaucetOrJugAtFaucetAndFilled_holds,
            auxiliary_predicates={
                self._JugAtFaucet, self._JugFilled, self._NoJugAtFaucet
            })

    @classmethod
    def get_name(cls) -> str:
        return "pybullet_boil"

    @property
    def predicates(self) -> Set[Predicate]:
        """Return a set of domain-specific predicates that might be used for
        planning."""
        predicates = {
            self._JugFilled,
            # self._JugNotFilled,
            self._WaterBoiled,
            self._BurnerOn,
            self._FaucetOn,
            self._BurnerOff,
            self._FaucetOff,
            self._Holding,
            self._JugAtBurner,
            self._JugAtFaucet,
            self._JugNotAtBurnerOrFaucet,
            self._HandEmpty,
            # self._WaterSpilled,
            self._NoJugAtFaucet,
            self._NoJugAtBurner,
            self._NoWaterSpilled,
        }
        if CFG.boil_add_jug_reached_capacity_predicate:
            predicates.add(self._JugAtCapacity)
        if CFG.boil_goal == "human_happy":
            predicates.add(self._HumanHappy)
        elif CFG.boil_goal == "task_completed":
            predicates.add(self._TaskCompleted)
        if CFG.boil_use_derived_predicates:
            if CFG.boil_add_jug_reached_capacity_predicate:
                predicates.add(
                    self._NoJugAtFaucetOrJugAtFaucetAndReachedCapacity)
            else:
                predicates.add(self._NoJugAtFaucetOrJugAtFaucetAndFilled)
        return predicates

    @property
    def types(self) -> Set[Type]:
        """All custom types in this environment."""
        return super().types | {self._human_type}

    @property
    def goal_predicates(self) -> Set[Predicate]:
        """Which predicates might appear in goals."""
        if CFG.boil_goal == "human_happy":
            return {self._HumanHappy}
        if CFG.boil_goal == "task_completed":
            return {self._TaskCompleted}
        if CFG.boil_goal == "simple":
            return {
                self._WaterBoiled, self._JugFilled, self._NoWaterSpilled,
                self._BurnerOff
            }  # Example
        raise ValueError(f"Unknown goal type {CFG.boil_goal}.")

    # @property
    # def agent_goal_predicates(self) -> Set[Predicate]:
    #     return {self._BurnerOff, self._HumanHappy}

    # -------------------------------------------------------------------------
    # PyBullet Initialization
    # -------------------------------------------------------------------------
    def _store_pybullet_bodies(self, pybullet_bodies: Dict[str, Any]) -> None:
        """Store references to all PyBullet IDs in the environment objects,
        plus fresh ids for the (bodiless) humans."""
        super()._store_pybullet_bodies(pybullet_bodies)

        # Get a fresh id for humans
        max_id = float('-inf')
        for value in pybullet_bodies.values():
            if isinstance(value, list):
                for v in value:
                    if isinstance(v, int):
                        max_id = max(max_id, v)
            elif isinstance(value, int):
                max_id = max(max_id, value)

        # Assign IDs to humans
        for i, human_obj in enumerate(self._humans):
            human_obj.id = max_id + 1 + i

        # Draw debug boundary lines if enabled
        if CFG.pybullet_draw_debug:
            self._draw_sampling_boundary_debug_lines()

    # -------------------------------------------------------------------------
    # State Creation / Feature Extraction
    # -------------------------------------------------------------------------
    def _get_domain_specific_feature(self, obj: Object, feature: str) -> float:
        """The hidden-mechanism features (spill, heat, bubbling, happiness);
        everything else is read by the base sim."""
        # Faucet
        if obj.type == self._faucet_type:
            if feature == "spilled_level":
                # Return the environment's internal record, kept on
                # the env's own faucet Object (like the jug heat, this
                # is env state rather than something PyBullet holds).
                spill = self._faucet._spilled_level  # pylint: disable=protected-access
                return max(0.0, spill)

        # Jug
        elif obj.type == self._jug_type:
            if feature == "heat_level":
                return self._heat_of(obj)
            if feature == "bubbling_level":
                # Derived observable only meaningful in PO mode. In
                # fully-observable mode it stays at 0 so existing
                # approaches don't see a phantom observable; in PO
                # mode it ramps from 0 to 1 once internal heat
                # crosses BUBBLING_THRESHOLD.
                if not CFG.partially_observable:
                    return 0.0
                h = self._heat_of(obj)
                if np.isnan(h):  # NaN guard
                    return 0.0
                return float(
                    max(
                        0.0,
                        min(1.0, (h - self.BUBBLING_THRESHOLD) *
                            self.BUBBLING_RAMP)))

        elif obj.type == self._human_type:
            if feature == "happiness_level":
                return obj.happiness_level

        return super()._get_domain_specific_feature(obj, feature)

    def _get_state(self, _render_obs: bool = False) -> State:
        """PyBullet -> State, plus the privileged (hidden) heat block.

        In partially-observable mode `heat_level` is not an observable
        feature, so snapshot each jug's true internal heat into
        ``state.privileged`` — the env-only channel the agent never sees
        (it is excluded from ``feature_names``/``__hash__``/``allclose``
        and from every data-based inspect tool). This keeps the env's
        ground-truth state self-contained per State, so backtracking
        restores each search node's own heat, without exposing it in the
        observation. Fully-observable mode leaves ``privileged`` as None
        (heat is an ordinary observable feature there).
        """
        state = super()._get_state(_render_obs)
        if CFG.partially_observable:
            state.privileged = {
                jug.name: {
                    "heat_level": self._heat_of(jug)
                }
                for jug in state.get_objects(self._jug_type)
            }
        return state

    def _heat_of(self, jug: Object) -> float:
        """This env's true heat of ``jug`` (0 until a reset or a heating step
        records one)."""
        return self._heat_levels.get(jug.name, 0.0)

    def _set_domain_specific_state(self, state: State) -> None:
        """Called in _set_state to do any environment-specific resetting.

        The base sim resets the switches, liquid bodies and colors; this
        adds the hidden records (switch history, jug heat, spill, human
        happiness).

        This environment only supports resetting the state at the
        beginning, because the state dict doesn't include all features
        (e.g., faucet prev_is_on) to reset the simulator state exactly.
        """
        burners = state.get_objects(self._burner_type)
        for burner_obj in burners:
            burner_obj.prev_on = 0.0

        jugs = state.get_objects(self._jug_type)
        for jug in jugs:
            if "heat_level" in jug.type.feature_names:
                # Fully observable: heat_level is an observable feature,
                # so restore the env's true heat directly from it.
                self._heat_levels[jug.name] = float(
                    state.get(jug, "heat_level"))
            else:
                # Partially observable: heat_level is hidden from the
                # observation, so restore the env's true heat from the
                # State's privileged block (an env-only channel the agent
                # never sees). task.init carries each jug's initial heat
                # there, and states from _get_state snapshot the running
                # value, so backtracking restores each node's own heat.
                # Defaults to 0.0 when absent (e.g. a State built without
                # a privileged block).
                priv = state.privileged or {}
                self._heat_levels[jug.name] = float(
                    priv.get(jug.name, {}).get("heat_level", 0.0))

        if CFG.boil_jug_breaks_on_fall:
            self._jug_broken = {
                jug.name: float(state.get(jug, "broken") > 0.5)
                for jug in state.get_objects(self._jug_type)
            }
            self._jug_ref_z = {
                jug.name: state.get(jug, "z")
                for jug in state.get_objects(self._jug_type)
            }

        super()._set_domain_specific_state(state)

        self._update_liquid_colors(state)

        self._faucet.prev_on = 0.0

        # Spilled water reset: remove old block if any
        if self._spilled_water_id is not None:
            p.removeBody(self._spilled_water_id,
                         physicsClientId=self._physics_client_id)
            self._spilled_water_id = None
        self._spill_xy = None

        # The first CFG.boil_spill_grace_steps overflow steps spill nothing.
        # pylint: disable=protected-access
        self._faucet._spilled_level = (-self.water_fill_speed *
                                       CFG.boil_spill_grace_steps)
        spilled_level = max(0.0, self._faucet._spilled_level)
        # pylint: enable=protected-access
        if spilled_level > 0.0:
            self._spilled_water_id = self._create_spilled_water_block(
                spilled_level, state)

        # Human
        humans = state.get_objects(self._human_type)
        for human_obj in humans:
            human_obj.happiness_level = state.get(human_obj, "happiness_level")

    # -------------------------------------------------------------------------
    # Step Logic
    # -------------------------------------------------------------------------
    def _handle_jug_falls(self, state: State) -> None:
        """Break each jug that dropped too far while nothing held it.

        The drop is measured from the height at which the jug was last
        held or at rest.
        """
        for jug in state.get_objects(self._jug_type):
            z = state.get(jug, "z")
            speed_z = p.getBaseVelocity(
                jug.id, physicsClientId=self._physics_client_id)[0][2]
            held = state.get(jug, "is_held") > 0.5
            # Check the drop first: a short fall can start and end inside
            # one step, so the jug can be at rest again when it is seen.
            if not held and self._jug_ref_z.get(
                    jug.name, z) - z > CFG.boil_jug_break_drop:
                self._jug_broken[jug.name] = 1.0
            if held or abs(speed_z) < self._jug_rest_speed:
                self._jug_ref_z[jug.name] = z

    def _domain_specific_step(self) -> None:
        """Handle water filling/spillage, heating, and happiness."""
        if CFG.boil_jug_breaks_on_fall:
            self._handle_jug_falls(self._get_state())
        state = self._get_state()
        self._handle_tipped_jugs(state)
        self._handle_faucet_logic(state)
        self._handle_heating_logic(state)
        self._update_liquid_colors(state)
        self._update_liquid_positions(state)
        self._update_burner_colors(state)
        self._update_human_happiness(state)
        self._update_prev_on_states(state)

    def _jug_is_tipped(self, jug: Object) -> bool:
        """Whether the jug's body leans past ``jug_tipped_angle``.

        The tilt is read from the body: a jug's state has only its yaw.
        """
        _, orn = p.getBasePositionAndOrientation(
            jug.id, physicsClientId=self._physics_client_id)
        up_z = p.getMatrixFromQuaternion(orn)[8]
        return up_z < np.cos(self.jug_tipped_angle)

    def _handle_tipped_jugs(self, state: State) -> None:
        """Spill the water of each jug that has tipped over.

        A jug in the hand is left out: it can swing in the grasp on a
        fast carry, and it is upright again when it is put down.
        """
        for jug in state.get_objects(self._jug_type):
            if (state.get(jug, "water_volume") > 0
                    and state.get(jug, "is_held") <= 0.5
                    and self._jug_is_tipped(jug)):
                self._spill_from_jug(jug, state)

    def _handle_faucet_logic(self, state: State) -> None:
        """If faucet is on, fill any jug that is properly aligned; otherwise,
        grow the spill block on the table.

        Additionally, if a jug is already full (water_volume >= its
        capacity) but stays under the faucet, water spills.
        """
        faucet_on = self._is_switch_on(self._faucet_switch.id)
        faucet_prev_on = self._faucet.prev_on > 0.5

        # Only process if faucet is on AND it was on in the previous step
        # (transition from off to on)
        if not (faucet_on and faucet_prev_on):
            return

        # Find jugs under the faucet
        jugs = state.get_objects(self._jug_type)
        jugs_under = [
            jug for jug in jugs
            if self._JugAtFaucet_holds(state, [jug, self._faucet])
        ]

        # ----------------------------------------------------------------------
        # NO JUG UNDER FAUCET => SPILL
        # ----------------------------------------------------------------------
        if not jugs_under:
            old_spill = self._faucet._spilled_level  # pylint: disable=protected-access
            self._increment_spillage(old_spill, state)

        # THERE IS AT LEAST ONE JUG UNDER THE FAUCET
        else:
            for jug_obj in jugs_under:
                old_level = state.get(jug_obj, "water_volume")
                if old_level < self.jug_water_capacity(state, jug_obj):
                    # If jug is NOT yet full => fill
                    self._fill_jug_water(jug_obj, old_level, state)
                else:
                    # Jug is already full => overflow
                    old_spill = self._faucet._spilled_level  # pylint: disable=protected-access
                    self._increment_spillage(old_spill, state)

    def _increment_spillage(self, old_spill: float, state: State) -> None:
        """Increment the spilled water level and recreate the PyBullet
        block."""
        # The counter starts CFG.boil_spill_grace_steps fill steps below zero
        # and moves in whole fill steps, so that many overflow steps spill
        # nothing and the next one spills. Rounding keeps the float sum of
        # those steps on that grid, so they leave exactly zero and
        # WaterSpilled (spilled_level > 0) holds only from the next one.
        _new_spill = min(self.max_water_spill_width,
                         round(old_spill + self.water_fill_speed, 9))
        self._faucet._spilled_level = _new_spill  # pylint: disable=protected-access
        new_spill = max(0.0, _new_spill)
        state.set(self._faucet, "spilled_level", new_spill)

        # Remove any existing spill block
        if self._spilled_water_id is not None:
            p.removeBody(self._spilled_water_id,
                         physicsClientId=self._physics_client_id)

        # Recreate spill block with updated size
        self._spilled_water_id = self._create_spilled_water_block(
            new_spill, state)

    def _fill_jug_water(self, jug_obj: Object, old_level: float,
                        state: State) -> None:
        """Increment the jug’s water level (up to max) and recreate the liquid
        block."""
        new_level = old_level + self.water_fill_speed
        new_level = min(new_level, self.jug_water_capacity(state, jug_obj))

        state.set(jug_obj, "water_volume", new_level)

        # Remove old liquid block
        old_liquid_id = self._jug_to_liquid_id.get(jug_obj, None)
        if old_liquid_id is not None:
            p.removeBody(old_liquid_id,
                         physicsClientId=self._physics_client_id)

        # Create new liquid block at updated level
        self._jug_to_liquid_id[jug_obj] = self._create_liquid_for_jug(
            jug_obj, state)

    def _handle_heating_logic(self, state: State) -> None:
        """Raise the heat of each jug that a lit burner heats, and lower the
        heat of every other jug by ``CFG.boil_heat_decay``.

        The heat stops at the boil point (1.0), or, when
        ``CFG.boil_boil_over_heat`` is set, rises to that value, where
        the jug boils over and spills.
        """
        # Note: should also check jug is not held by the robot
        burners = state.get_objects(self._burner_type)
        jugs = state.get_objects(self._jug_type)
        boil_over = CFG.boil_boil_over_heat
        max_heat = 1.0 if boil_over is None else boil_over
        heated = set()
        for i, burner_obj in enumerate(burners):
            burner_on = self._is_switch_on(self._burner_switches[i].id)
            burner_prev_on = burner_obj.prev_on > 0.5

            # Only process if burner is on AND it wasn't on in the previous step
            # (transition from off to on)
            if not (burner_on and burner_prev_on):
                continue
            bx = state.get(burner_obj, "x")
            by = state.get(burner_obj, "y")
            for jug_obj in jugs:
                jug_x = state.get(jug_obj, "x")
                jug_y = state.get(jug_obj, "y")
                dist = np.hypot(bx - jug_x, by - jug_y)
                if dist < self.burner_align_threshold:
                    # Jug is on top of an active burner => increase heat.
                    # Read the env's own heat record (the internal source
                    # of truth) rather than the State array: in PO mode
                    # `heat_level` is not an observable feature, and in
                    # FO mode the array merely mirrors this record.
                    old_heat = self._heat_of(jug_obj)
                    if CFG.boil_require_jug_full_to_heatup:
                        required_vol = self.jug_filled_volume(state, jug_obj)
                    else:
                        required_vol = 0.0

                    if state.get(jug_obj, "water_volume") > required_vol and\
                        not self._Holding_holds(state, [self._robot, jug_obj]):
                        new_heat = min(max_heat, old_heat + self.heating_speed)
                        self._heat_levels[jug_obj.name] = new_heat
                        heated.add(jug_obj.name)
                        if boil_over is not None and new_heat >= boil_over:
                            self._spill_from_jug(jug_obj, state)
        if CFG.boil_heat_decay > 0.0:
            for jug_obj in jugs:
                if jug_obj.name not in heated:
                    self._heat_levels[jug_obj.name] = max(
                        0.0,
                        self._heat_of(jug_obj) - CFG.boil_heat_decay)

    def _spill_from_jug(self, jug_obj: Object, state: State) -> None:
        """Spill at once, at the jug: a jug that boils over or tips over has no
        grace steps."""
        if self._spill_xy is None:
            self._spill_xy = (state.get(jug_obj, "x"), state.get(jug_obj, "y"))
        old_spill = max(0.0, self._faucet._spilled_level)  # pylint: disable=protected-access
        self._increment_spillage(old_spill, state)

    def _update_liquid_colors(self, state: State) -> None:
        """Simple linear interpolation from blue (0.0) to red (1.0) based on
        jug.heat."""
        jugs = state.get_objects(self._jug_type)
        for jug_obj in jugs:
            jug_id = jug_obj.id
            water_id = self._jug_to_liquid_id[jug_obj]
            if jug_id is None or water_id is None:
                continue
            heat = self._heat_of(jug_obj)
            # Weighted interpolation from (0,0,1) => (1,0,0)
            # Heat can pass the boil point (1.0) when jugs can boil over.
            r = min(1.0, heat)
            g = 0.0
            b = 1.0 - r
            alpha = 0.9
            update_object(water_id,
                          color=(r, g, b, alpha),
                          physics_client_id=self._physics_client_id)

    def _update_liquid_positions(self, state: State) -> None:
        """Teleport each liquid body to follow its jug.

        The liquid bodies are visual-only (collision filter mask=0, see
        ``_create_liquid_for_jug``) so they don't get carried by the
        jug's grasp constraint. Re-teleport them each step from the
        jug's current pose so the visualization stays inside the jug
        when the jug is picked up, placed, or rotated.
        """
        for jug_obj in state.get_objects(self._jug_type):
            water_id = self._jug_to_liquid_id.get(jug_obj)
            if water_id is None or jug_obj.id is None:
                continue
            volume = state.get(jug_obj, "water_volume")
            if volume <= 0:
                continue
            cx, cy, cz, orn = self._liquid_pose_for_jug(
                (state.get(jug_obj, "x"), state.get(jug_obj, "y"),
                 state.get(jug_obj, "z"), state.get(jug_obj, "rot")),
                volume,
            )
            p.resetBasePositionAndOrientation(
                water_id, (cx, cy, cz),
                orn,
                physicsClientId=self._physics_client_id)

    def _update_human_happiness(self, state: State) -> None:
        """Update each human's happiness based on their corresponding jug."""
        humans = state.get_objects(self._human_type)
        jugs = state.get_objects(self._jug_type)
        burners = state.get_objects(self._burner_type)

        # Each human corresponds to a jug by index
        for i, human_obj in enumerate(humans):
            if i < len(jugs):
                jug = jugs[i]
                # Determine which burner this human cares about
                # If more humans than burners, some share the same burner
                burner_idx = i % len(burners) if burners else 0
                burner = burners[burner_idx] if burners else None

                # Check if this human's conditions are met
                jug_filled = self._JugFilled_holds(state, [jug])
                water_boiled = self._WaterBoiled_holds(state, [jug])
                no_water_spilled = self._NoWaterSpilled_holds(state, [])

                conditions = [jug_filled, water_boiled, no_water_spilled]
                if CFG.boil_goal_require_burner_off:
                    burner_off = True  # Default if no burner
                    if burner is not None:
                        burner_off = not self._BurnerOn_holds(state, [burner])
                    conditions.append(burner_off)

                if all(conditions):
                    old_happiness_level = state.get(human_obj,
                                                    "happiness_level")
                    new_happiness_level = min(
                        1.0, old_happiness_level + self.happy_speed)
                    human_obj.happiness_level = new_happiness_level

    def _update_prev_on_states(self, state: State) -> None:
        """Update the prev_on sim_features for burners and faucet to track
        their current on/off state for the next step."""
        # Update burner prev_on states
        burners = state.get_objects(self._burner_type)
        for i, burner_obj in enumerate(burners):
            burner_on = self._is_switch_on(self._burner_switches[i].id)
            burner_obj.prev_on = float(burner_on)

        # Update faucet prev_on state
        faucet_on = self._is_switch_on(self._faucet_switch.id)
        self._faucet.prev_on = float(faucet_on)

    def _faucet_outlet_xy(self, state: State,
                          faucet: Object) -> Tuple[float, float]:
        """World (x, y) of the faucet's water outlet.

        General form shared by the fill check and the spill block:
            outlet = (faucet_x, faucet_y) + R(rot) @ (local_dx, local_dy)
        with R(rot) the standard rotation matrix. Mirrors the learned
        simulators' `_faucet_anchor_dist`.
        """
        faucet_x = state.get(faucet, "x")
        faucet_y = state.get(faucet, "y")
        faucet_rot = state.get(faucet, "rot")
        cos_r, sin_r = np.cos(faucet_rot), np.sin(faucet_rot)
        dx, dy = self.faucet_outlet_local_dx, self.faucet_outlet_local_dy
        output_x = faucet_x + cos_r * dx - sin_r * dy
        output_y = faucet_y + sin_r * dx + cos_r * dy
        return output_x, output_y

    def _create_spilled_water_block(self, spilled_size: float,
                                    state: State) -> int:
        """Create a very short block on the table to represent spilled water.

        The side length is 'spilled_size'.
        """
        # Center the spill where the faucet output is, or at the jug that
        # boiled over or tipped over.
        if self._spill_xy is not None:
            output_x, output_y = self._spill_xy
        else:
            output_x, output_y = self._faucet_outlet_xy(state, self._faucet)

        half_len = spilled_size / 2.0
        # Keep it very thin in Z
        half_extents = (half_len, half_len, 0.001)

        block_id = create_pybullet_block(
            color=(0.0, 0.0, 1.0, 0.5),
            half_extents=half_extents,
            mass=0,
            friction=0.5,
            position=(output_x, output_y, self.table_height),
            physics_client_id=self._physics_client_id)
        return block_id

    # -------------------------------------------------------------------------
    # Debug drawing
    # -------------------------------------------------------------------------
    def _draw_sampling_boundary_debug_lines(self) -> None:
        """Draw debug lines showing the boundaries where objects can be sampled
        in _sample_xy."""
        # Use the class variables for sampling boundaries
        x_min = self.jug_sample_x_min
        x_max = self.jug_sample_x_max
        y_min = self.jug_sample_y_min
        y_max = self.jug_sample_y_max
        z_height = self.table_height + 0.01  # Slightly above table surface

        # Draw a rectangle on the table showing the sampling boundaries
        # Bottom edge (y_min)
        p.addUserDebugLine(
            lineFromXYZ=[x_min, y_min, z_height],
            lineToXYZ=[x_max, y_min, z_height],
            lineColorRGB=[1, 0, 0],  # Red color
            lineWidth=3,
            physicsClientId=self._physics_client_id)

        # Top edge (y_max)
        p.addUserDebugLine(
            lineFromXYZ=[x_min, y_max, z_height],
            lineToXYZ=[x_max, y_max, z_height],
            lineColorRGB=[1, 0, 0],  # Red color
            lineWidth=3,
            physicsClientId=self._physics_client_id)

        # Left edge (x_min)
        p.addUserDebugLine(
            lineFromXYZ=[x_min, y_min, z_height],
            lineToXYZ=[x_min, y_max, z_height],
            lineColorRGB=[1, 0, 0],  # Red color
            lineWidth=3,
            physicsClientId=self._physics_client_id)

        # Right edge (x_max)
        p.addUserDebugLine(
            lineFromXYZ=[x_max, y_min, z_height],
            lineToXYZ=[x_max, y_max, z_height],
            lineColorRGB=[1, 0, 0],  # Red color
            lineWidth=3,
            physicsClientId=self._physics_client_id)

    # -------------------------------------------------------------------------
    # Example Predicates
    # -------------------------------------------------------------------------
    @classmethod
    def _JugFilled_holds(cls, state: State, objects: Sequence[Object]) -> bool:
        (jug, ) = objects
        return state.get(jug, "water_volume") >= cls.jug_filled_volume(
            state, jug)

    @classmethod
    def _JugAtCapacity_holds(cls, state: State,
                             objects: Sequence[Object]) -> bool:
        """Jug is at capacity if it has water_volume >=
        max_jug_water_capacity."""
        (jug, ) = objects
        return state.get(jug, "water_volume") >= cls.jug_water_capacity(
            state, jug)

    def _WaterSpilled_holds(self, state: State,
                            _objects: Sequence[Object]) -> bool:
        """Example: say water is spilled if the faucet is on with no jug
        underneath, or if we want any other condition. Modify as needed."""
        # # If faucet is on and no jug is under it, there's spillage
        # faucet_on = self._FaucetOn_holds(state, [self._faucet])
        # no_jug_under = self._NoJugUnderFaucet_holds(state, [self._faucet])
        # if faucet_on and no_jug_under:
        #     return True

        # A hack to achieve spill is 1 step after the faucet is on.
        return state.get(self._faucet,
                         "spilled_level") > 0  # self.water_fill_speed * 20:
        #     return True
        # return False

    def _NoWaterSpilled_holds(self, state: State,
                              objects: Sequence[Object]) -> bool:
        return not self._WaterSpilled_holds(state, objects)

    @classmethod
    def _WaterBoiled_holds(cls, state: State,
                           objects: Sequence[Object]) -> bool:
        (jug, ) = objects
        if CFG.partially_observable:
            # heat_level is not observable in PO mode; read the derived
            # observable bubbling_level instead (it reaches 1.0 exactly
            # when heat_level hits the boil point).
            bubbling = state.get(jug, "bubbling_level")
            return bubbling >= cls.BUBBLING_BOIL_THRESHOLD
        return state.get(jug, "heat_level") >= 1.0

    @staticmethod
    def _BurnerOn_holds(state: State, objects: Sequence[Object]) -> bool:
        (burner, ) = objects
        return state.get(burner, "is_on") > 0.5

    @staticmethod
    def _FaucetOn_holds(state: State, objects: Sequence[Object]) -> bool:
        (faucet, ) = objects
        return state.get(faucet, "is_on") > 0.5

    @staticmethod
    def _Holding_holds(state: State, objects: Sequence[Object]) -> bool:
        (_robot, jug) = objects
        return state.get(jug, "is_held") > 0.5

    def _JugOnBurner_holds(self, state: State,
                           objects: Sequence[Object]) -> bool:
        (jug, burner) = objects
        if self._Holding_holds(state, [self._robot, jug]):
            return False
        jug_x = state.get(jug, "x")
        jug_y = state.get(jug, "y")
        burner_x = state.get(burner, "x")
        burner_y = state.get(burner, "y")
        dist = np.hypot(jug_x - burner_x, jug_y - burner_y)
        return dist < self.burner_align_threshold

    @property
    def faucet_align_threshold(self) -> float:
        """Max jug-centre-to-outlet distance for JugAtFaucet."""
        return float(CFG.boil_faucet_align_threshold)

    def _JugAtFaucet_holds(self, state: State,
                           objects: Sequence[Object]) -> bool:
        (jug, faucet) = objects
        if self._Holding_holds(state, [self._robot, jug]):
            return False
        jug_x = state.get(jug, "x")
        jug_y = state.get(jug, "y")
        output_x, output_y = self._faucet_outlet_xy(state, faucet)
        dist = np.hypot(jug_x - output_x, jug_y - output_y)
        return dist < self.faucet_align_threshold

    def _JugNotAtBurnerOrFaucet_holds(self, state: State,
                                      objects: Sequence[Object]) -> bool:
        """Jug on table but in area outside of burner or faucet."""
        (jug, ) = objects
        if self._Holding_holds(state, [self._robot, jug]):
            return False
        faucets = state.get_objects(self._faucet_type)
        burners = state.get_objects(self._burner_type)
        for faucet in faucets:
            if self._JugAtFaucet_holds(state, [jug, faucet]):
                return False
        for burner in burners:
            if self._JugOnBurner_holds(state, [jug, burner]):
                return False
        return True

    def _NoJugAtFaucet_holds(self, state: State,
                             objects: Sequence[Object]) -> bool:
        (faucet, ) = objects
        jugs = state.get_objects(self._jug_type)
        for jug in jugs:
            if self._JugAtFaucet_holds(state, [jug, faucet]):
                return False
        return True

    def _NoJugAtBurner_holds(self, state: State,
                             objects: Sequence[Object]) -> bool:
        (burner, ) = objects
        jugs = state.get_objects(self._jug_type)
        for jug in jugs:
            if self._JugOnBurner_holds(state, [jug, burner]):
                return False
        return True

    def _HandEmpty_holds(self, state: State,
                         objects: Sequence[Object]) -> bool:
        (robot, ) = objects
        jugs = state.get_objects(self._jug_type)
        for jug in jugs:
            if self._Holding_holds(state, [robot, jug]):
                return False
        return True

    def _HumanHappy_holds(self, state: State,
                          objects: Sequence[Object]) -> bool:
        """A predicate design mainly for experimenting with inventing predicate
        to describe the preimage of effects."""
        # Check if the specific human is happy about their jug and burner
        (human, _jug, _burner) = objects
        return state.get(human, "happiness_level") >= 1.0

    def _task_objective_holds(self, state: State) -> bool:
        """A simple task objective: all jugs are filled, no water spilled, all
        jugs are boiled, and all burners are off."""
        # Only check jugs and burners that are actually in the current state
        jugs_in_state = state.get_objects(self._jug_type)
        burners_in_state = state.get_objects(self._burner_type)

        all_filled = all(
            self._JugFilled_holds(state, [jug]) for jug in jugs_in_state)
        no_spill = self._NoWaterSpilled_holds(state, [])
        all_boiled = all(
            self._WaterBoiled_holds(state, [jug]) for jug in jugs_in_state)
        burner_off = all(not self._BurnerOn_holds(state, [burner])
                         for burner in burners_in_state)
        # logging.debug(f"all_filled: {all_filled}, no_spill: {no_spill}, "
        #               f"all_boiled: {all_boiled}, burner_off: {burner_off}")
        if CFG.boil_goal_simple_human_happy:
            return all_filled
        conditions = [all_filled, no_spill, all_boiled]
        if CFG.boil_goal_require_burner_off:
            conditions.append(burner_off)
        return all(conditions)

    def _robot_at_init_pose(self, state: State) -> bool:
        """Completion is declared when it's at a particular pose (e.g. the
        init)"""
        robot_x = state.get(self._robot, "x")
        robot_y = state.get(self._robot, "y")
        robot_z = state.get(self._robot, "z")
        robot_tilt = state.get(self._robot, "tilt")
        robot_wrist = state.get(self._robot, "wrist")
        return (np.isclose(robot_x, self.robot_init_x, atol=1e-1)
                and np.isclose(robot_y, self.robot_init_y, atol=1e-1)
                and np.isclose(robot_z, self.robot_init_z, atol=1e-1)
                and np.isclose(robot_tilt, self.robot_init_tilt, atol=1e-1)
                and np.isclose(robot_wrist, self.robot_init_wrist, atol=1e-1))

    def _TaskCompleted_holds(self, state: State,
                             objects: Sequence[Object]) -> bool:
        """A task is completed when the robot is at the initial pose and the
        simple task objective holds."""
        del objects
        return self._robot_at_init_pose(state) and \
            self._task_objective_holds(state)

    def _NoJugAtFaucetOrJugAtFaucetAndFilled_holds(
            self, atoms: Set[GroundAtom], objects: Sequence[Object]) -> bool:
        """A jug is not at the faucet, or if it is, it is filled."""
        (jug, faucet) = objects

        no_jug_at_faucet = False
        jug_at_faucet = False
        jug_filled = False

        for atom in atoms:
            if atom.predicate == self._NoJugAtFaucet:
                no_jug_at_faucet = True
            elif atom.predicate == self._JugAtFaucet and \
                atom.objects == [jug, faucet]:
                jug_at_faucet = True
            elif atom.predicate.name in ["JugFilled", "JugIsFull",
                                         "JugFull", "JugHasWater"] and\
                atom.objects == [jug]:
                jug_filled = True

        return no_jug_at_faucet or (jug_at_faucet and jug_filled)

    def _NoJugAtFaucetOrJugAtFaucetAndReachedCapacity_holds(
            self, atoms: Set[GroundAtom], objects: Sequence[Object]) -> bool:
        """A jug is not at the faucet, or if it is, it is filled."""
        (jug, faucet) = objects

        no_jug_at_faucet = False
        jug_at_faucet = False
        jug_filled = False

        for atom in atoms:
            if atom.predicate == self._NoJugAtFaucet:
                no_jug_at_faucet = True
            elif atom.predicate == self._JugAtFaucet and \
                atom.objects == [jug, faucet]:
                jug_at_faucet = True
            elif atom.predicate.name in ["JugReachedCapacity"] and\
                atom.objects == [jug]:
                jug_filled = True

        return no_jug_at_faucet or (jug_at_faucet and jug_filled)

    # -------------------------------------------------------------------------
    # Task Generation
    # -------------------------------------------------------------------------
    def _generate_train_tasks(self) -> List[EnvironmentTask]:
        return self._make_tasks(
            num_tasks=CFG.num_train_tasks,
            possible_num_jugs=CFG.boil_num_jugs_train,
            possible_num_burners=CFG.boil_num_burner_train,
            rng=self._train_rng,
            jug_height_range=CFG.boil_jug_height_range_train)

    def _generate_test_tasks(self) -> List[EnvironmentTask]:
        return self._make_tasks(
            num_tasks=CFG.num_test_tasks,
            possible_num_jugs=CFG.boil_num_jugs_test,
            possible_num_burners=CFG.boil_num_burner_test,
            rng=self._test_rng,
            jug_height_range=CFG.boil_jug_height_range_test)

    def _make_tasks(
        self,
        num_tasks: int,
        possible_num_jugs: List[int],
        possible_num_burners: List[int],
        rng: np.random.Generator,
        jug_height_range: Optional[Sequence[float]] = None
    ) -> List[EnvironmentTask]:
        """Randomly place jugs, burners, faucet, etc.

        for each task.
        """
        tasks = []
        for _ in range(num_tasks):
            # Sample the number of jugs and burners for this task
            num_jugs = rng.choice(possible_num_jugs)
            num_burners = rng.choice(possible_num_burners)
            num_burners = min(num_jugs, num_burners)  # Limit to num_jugs

            init_dict = {}

            # Robot
            robot_dict = {
                "x": self.robot_init_x,
                "y": self.robot_init_y,
                "z": self.robot_init_z,
                "fingers": self.open_fingers,
                "roll": self.robot_init_roll,
                "tilt": self.robot_init_tilt,
                "wrist": self.robot_init_wrist
            }
            init_dict[self._robot] = robot_dict

            # For random placements
            used_xy: Set[Tuple[float, float]] = set()
            burner_2_x = self.x_mid - self.small_gap * 6

            # Jugs (only place the number needed for this task)
            shelf_xs = (self._sample_shelf_xs(rng, num_jugs)
                        if CFG.boil_jugs_on_shelf else [])
            jug_z = self.jug_init_z + (CFG.boil_shelf_height
                                       if CFG.boil_jugs_on_shelf else 0.0)
            for i in range(num_jugs):
                j_obj = self._jugs[i]
                if CFG.boil_jugs_on_shelf:
                    x, y = shelf_xs[i], self.shelf_y
                elif i == 0:
                    x, y = self._sample_xy(rng, used_xy)
                elif i == 1:
                    x, y = burner_2_x, self.burner_y
                color_idx = rng.integers(len(self._obj_colors_main))
                r_col, g_col, b_col, _ = self._obj_colors_main[color_idx]
                init_dict[j_obj] = {
                    "x": x,
                    "y": y,
                    "z": jug_z,
                    "rot": -np.pi / 2,
                    "is_held": 0.0,
                    "water_volume": 0.0,
                    "heat_level": 0.0,
                    "bubbling_level": 0.0,
                    "r": r_col,
                    "g": g_col,
                    "b": b_col,
                }
                if CFG.boil_vary_jug_height:
                    low, high = (jug_height_range
                                 if jug_height_range is not None else
                                 (self.jug_height, self.jug_height))
                    # Whole millimetres: one model file per height.
                    init_dict[j_obj]["height"] = round(
                        float(rng.uniform(low, high)), 3)
                if CFG.boil_jug_breaks_on_fall:
                    init_dict[j_obj]["broken"] = 0.0
                used_xy.add((x, y))

            # Burners (only place the number needed for this task)
            for i in range(num_burners):
                b_obj = self._burners[i]
                burner_x = self.x_mid - self.small_gap -\
                            (i + 0.5) * self.small_gap * 3
                init_dict[b_obj] = {
                    "x": burner_x,
                    "y": self.burner_y,
                    "z": self.table_height,
                    "is_on": 0.0
                }
                # Switch for burner
                sw_obj = self._burner_switches[i]
                init_dict[sw_obj] = {
                    "x": burner_x,
                    "y": self.switch_y,
                    "z": self.table_height,
                    "rot": 0.0,
                    "is_on": 0.0
                }

            if self._shelf is not None:
                init_dict[self._shelf] = {
                    "x": self.shelf_x,
                    "y": self.shelf_y,
                    "z": self.shelf_board_z(),
                    "x_len": self.shelf_x_len,
                    "y_len": self.shelf_y_len,
                    "z_len": self.shelf_thickness,
                }

            # Faucet
            init_dict[self._faucet] = {
                "x": self.faucet_x,
                "y": self.faucet_y,
                "z": self.table_height + 0.15,
                "rot": np.pi / 2,
                "is_on": 0.0,
                "spilled_level": 0.0  # Initialize spillage to 0
            }
            # Faucet switch
            init_dict[self._faucet_switch] = {
                "x": self.faucet_x,
                "y": self.switch_y,
                "z": self.table_height,
                "rot": 0.0,
                "is_on": 0.0
            }
            # Humans - one for each jug used in this task. Only included
            # when the goal references human happiness, so other goal
            # modes don't expose the irrelevant `happiness_level` feature
            # to the agent.
            if CFG.boil_goal == "human_happy":
                for i in range(num_jugs):
                    human_obj = self._humans[i]
                    init_dict[human_obj] = {"happiness_level": 0.0}

            init_state = utils.create_state_from_dict(init_dict)
            if CFG.partially_observable:
                # heat_level is hidden from the observation; carry each
                # jug's initial heat in the privileged block so reset can
                # restore the env's true starting heat (the agent never
                # sees it). This is what lets tasks start with a non-zero
                # hidden heat without leaking it into the observation.
                init_state.privileged = {
                    j.name: {
                        "heat_level": feats["heat_level"]
                    }
                    for j, feats in init_dict.items()
                    if j.type == self._jug_type
                }

            # Example goal: Water boiled, no water spilled, etc.
            goal_atoms = set()
            goal_nl: str

            if CFG.boil_goal == "human_happy":
                # Add goal for each human used in this task
                for i in range(num_jugs):
                    human_obj = self._humans[i]
                    jug_obj = self._jugs[i]
                    # Determine which burner this human cares about
                    burner_idx = i % num_burners if num_burners > 0 else 0
                    burner_obj = self._burners[
                        burner_idx] if num_burners > 0 else self._burners[0]
                    goal_atoms.add(
                        GroundAtom(self._HumanHappy,
                                   [human_obj, jug_obj, burner_obj]))
                goal_nl = ("Make the human happy by serving them boiled "
                           "water — fill a jug at the faucet, heat it on "
                           "the burner until it boils, and turn the burner "
                           "off, all without spilling water.")
            elif CFG.boil_goal == "task_completed":
                goal_atoms.add(GroundAtom(self._TaskCompleted, []))
                goal_nl = ("Complete the boiling task — boil the water in "
                           "the jug.")
            elif CFG.boil_goal == "simple":
                goal_atoms.add(GroundAtom(self._NoWaterSpilled, []))
                # Only add goals for the jugs and burners used in this task
                for i in range(num_jugs):
                    j_obj = self._jugs[i]
                    goal_atoms.add(GroundAtom(self._WaterBoiled, [j_obj]))
                    goal_atoms.add(GroundAtom(self._JugFilled, [j_obj]))
                for i in range(num_burners):
                    b_obj = self._burners[i]
                    goal_atoms.add(GroundAtom(self._BurnerOff, [b_obj]))
                jug_word = "the jug" if num_jugs == 1 else "every jug"
                goal_nl = (f"Boil a full jug of water on the burner without "
                           f"spilling any water, turn the burner off "
                           f"once {jug_word} has finished boiling.")
            else:
                raise ValueError(f"Unknown goal type {CFG.boil_goal}.")

            evaluator = None
            if CFG.boil_jug_breaks_on_fall or CFG.boil_spill_loses_level:
                evaluator = BoilJugEvaluator(goal_atoms)
                goal_nl += " " + evaluator.objective_description()
            tasks.append(
                EnvironmentTask(init_state,
                                goal_atoms,
                                goal_nl=goal_nl,
                                evaluator=evaluator))

        return self._add_pybullet_state_to_tasks(tasks)

    def _sample_shelf_xs(self, rng: np.random.Generator,
                         num_jugs: int) -> List[float]:
        """Sample where each jug stands along the shelf.

        The shelf is cut into one equal span per jug, and each jug gets
        a random place in its own span, so no two jugs touch.
        """
        margin = self.shelf_post_width + self.shelf_jug_clearance
        lower = self.shelf_x - self.shelf_x_len / 2 + margin
        span = (self.shelf_x_len - 2 * margin) / num_jugs
        slack = max(0.0, span - 2 * self.shelf_jug_clearance)
        return [
            float(lower + span * (i + 0.5) + rng.uniform(-0.5, 0.5) * slack)
            for i in range(num_jugs)
        ]

    def _sample_xy(self, rng: np.random.Generator,
                   used_xy: Set[Tuple[float, float]]) -> Tuple[float, float]:
        """Sample a random (x,y) on the table that doesn't collide with
        existing objects."""
        for _ in range(1000):
            x = rng.uniform(self.jug_sample_x_min, self.jug_sample_x_max)
            y = rng.uniform(self.jug_sample_y_min, self.jug_sample_y_max)
            if all((np.hypot(x - ux, y - uy) > 0.10) for (ux, uy) in used_xy):
                used_xy.add((x, y))
                return x, y
        raise RuntimeError("Failed to sample a collision-free (x, y).")


if __name__ == "__main__":

    def _main() -> None:  # pylint: disable=too-many-locals
        """Run a simple simulation to test the environment."""
        # # pylint: disable=protected-access
        # from predicators.ground_truth_models import \
        #     get_gt_options  # pylint: disable=import-outside-toplevel
        CFG.seed = 0
        CFG.env = "pybullet_boil"
        CFG.pybullet_sim_steps_per_action = 1
        CFG.pybullet_draw_debug = True
        CFG.coffee_use_pixelated_jug = True
        CFG.boil_num_jugs_train = [1]
        CFG.boil_num_jugs_test = [2]
        CFG.boil_num_burner_train = [1]
        CFG.boil_num_burner_test = [2]
        env = PyBulletBoilEnv(use_gui=True)
        rng = np.random.default_rng(CFG.seed)
        tasks = env._make_tasks(1,
                                possible_num_jugs=[1],
                                possible_num_burners=[1],
                                rng=rng)

        # env_options = get_gt_options(env.get_name())
        # pick = utils.get_parameterized_option_by_name(env_options, "PickJug")
        # place_on_burner = utils.get_parameterized_option_by_name(
        #     env_options, "PlaceOnBurner")
        # place_under_faucet = utils.get_parameterized_option_by_name(
        #     env_options, "PlaceUnderFaucet")
        # switch_faucet_on = utils.get_parameterized_option_by_name(
        #     env_options, "SwitchFaucetOn")
        # switch_faucet_off = utils.get_parameterized_option_by_name(
        #     env_options, "SwitchFaucetOff")
        # switch_burner_on = utils.get_parameterized_option_by_name(
        #     env_options, "SwitchBurnerOn")
        # wait_opt = utils.get_parameterized_option_by_name(env_options, "Wait")
        # robot = env._robot
        # jug1 = env._jugs[0]
        # burner1 = env._burners[0]
        # faucet = env._faucet

        # # Keep references to suppress unused-variable warnings
        # _ = (pick, place_on_burner, place_under_faucet, switch_faucet_on,
        #      switch_faucet_off, switch_burner_on, wait_opt, robot, jug1,
        #      burner1, faucet)

        for task in tasks:
            env._set_state(task.init)
            for _ in range(20000):
                action = Action(
                    np.array(env._pybullet_robot.initial_joint_positions))
                env.step(action)
            print("Final state: "
                  f"{env._current_observation.pretty_str()}")

    _main()
