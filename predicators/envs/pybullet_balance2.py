"""A PyBullet environment where the robot glues span blocks into one beam and
balances the beam on a narrow fixed leg.

The scene is the bridge scene (:mod:`predicators.envs.pybullet_bridge`:
blocks, a glue bottle, the glue and cure laws) with one support in place
of two: a narrow leg that is fixed to the table. The span blocks come in
two materials, which the observation shows, and in different lengths.
The beam rests on the leg only when its centre of mass is over the leg
top, so where to seat the beam depends on what each block weighs.

Hidden in this module (the learning target):

* the density of each material. A block's mass is its density times its
  length, and the observation has no force or weight reading;
* the glue and cure laws of the bridge env, which this env inherits;
* the fall law: when a glued assembly tips off the leg while the robot
  holds no block, every joint of the assembly breaks.

Levels:

* training (resets allowed): two span blocks, one of each material. A
  beam that falls breaks apart and can be glued again.
* test (no resets): four span blocks, three of one material and one of
  the other, and which material is the single one is drawn at random. A
  fall ends the level as a loss.

Example command (no oracle planner is defined for this env; the skills
are the bridge skills)::

    python predicators/main.py --env pybullet_balance2 \
        --approach agent_continual_from_assets --seed 0

The observable simulation core lives in
:mod:`predicators.envs.pybullet_balance2_base`.
"""
import json
import logging
from typing import Any, Callable, ClassVar, Dict, FrozenSet, List, Optional, \
    Sequence, Set, Tuple

import numpy as np
import pybullet as p

from predicators import utils
from predicators.envs.base_env import BaseEnv
from predicators.envs.pybullet_balance2_base import ATTACH_SLOTS, GLUE_FACES, \
    PyBulletBalance2BaseEnv
from predicators.envs.pybullet_bridge import PyBulletBridgeEnv
from predicators.settings import CFG
from predicators.structs import Action, EnvironmentTask, GroundAtom, Object, \
    Observation, Predicate, State, StepOption, TaskEvaluator

# A block that the robot does not hold and that tips past this angle
# (radians from level) has fallen.
FALL_TILT = 0.2
# ... while its centre is this far above its rest height on the table.
FALL_MIN_CLEARANCE = 0.04


def block_tilt(state: State, blk: Object) -> float:
    """The angle between level and the long side face of the block that is
    nearest to level, in radians.

    A span block has a square cross-section, so it lies level on any of
    its four long faces: a block that is rolled a quarter turn or a half
    turn about its long axis is not tipped.
    """
    roll = state.get(blk, "roll")
    side_up = max(abs(np.cos(roll)), abs(np.sin(roll)))
    return float(
        np.arccos(
            np.clip(side_up * abs(np.cos(state.get(blk, "pitch"))), -1.0,
                    1.0)))


def fallen_blocks(state: State) -> List[Object]:
    """The span blocks that are falling from above the table in ``state``: a
    block counts when it is tipped past ``FALL_TILT`` with its centre more than
    ``FALL_MIN_CLEARANCE`` above where it would lie on the table.

    That is a beam that tips off the leg. A block that ends up askew on
    the table, for example with one end on its neighbour, does not
    count. While the robot holds a block, no block counts: the blocks of
    a carried beam move with the gripper.
    """
    blocks = [o for o in state if o.type.name == "block"]
    if any(state.get(b, "is_held") > 0.5 for b in blocks):
        return []
    legs = [o for o in state if o.type.name == "leg"]
    if not legs:
        return []
    table_z = min(state.get(o, "z") - state.get(o, "half_z") for o in legs)
    return [
        b for b in blocks
        if block_tilt(state, b) > FALL_TILT and state.get(b, "z") -
        state.get(b, "half_z") - table_z > FALL_MIN_CLEARANCE
    ]


def fall_rule_text() -> str:
    """The fall rule of a test level in words (see ``fallen_blocks``)."""
    return ("While the robot holds no block, a span block that is tilted "
            f"more than {FALL_TILT:g} rad from level with its centre more "
            f"than {FALL_MIN_CLEARANCE:g} m higher than when it lies on the "
            "table has fallen, and the level is lost.")


class Balance2Evaluator(TaskEvaluator):
    """The balance goal, and on a test level the fall rule: a span block that
    tips over ends the level as a loss."""

    def __init__(
        self,
        goal: Set[GroundAtom],
        lose_on_fall: bool,
        dwell_steps: int = 1,
        required_order: Optional[Sequence[str]] = None,
        row_order_fn: Optional[Callable[[State], Optional[List[str]]]] = None
    ) -> None:
        super().__init__(goal)
        self.lose_on_fall = lose_on_fall
        self.dwell_steps = max(1, int(dwell_steps))
        # The block names along the beam that the goal asks for; empty
        # when any order wins. The reverse list is the same beam.
        self.required_order: Tuple[str, ...] = tuple(required_order or ())
        # Reads the block names along a complete row from a state, or
        # None while the blocks do not form one row.
        self._row_order_fn = row_order_fn

    def wrong_order(self, state: State) -> Optional[List[str]]:
        """The order of the blocks in ``state`` when they form one complete row
        that is not the row the goal asks for, else None."""
        if not self.required_order or self._row_order_fn is None:
            return None
        row = self._row_order_fn(state)
        if row is None or tuple(row) in (self.required_order,
                                         self.required_order[::-1]):
            return None
        return row

    def _wrong_order_text(self, row: Sequence[str]) -> str:
        return ("The span blocks are in a row in the order " + ", ".join(row) +
                ". The goal needs the order " +
                ", ".join(self.required_order) +
                " (or its reverse), so this row does not count.")

    def lost(self, state: State) -> bool:
        """Whether ``state`` shows a fall that ends the level."""
        return self.lose_on_fall and bool(fallen_blocks(state))

    def terminated(self, state: State) -> bool:
        return self.lost(state) or super().terminated(state)

    def terminated_trajectory(self, states: Sequence[State]) -> bool:
        """A fall that loses the level ends the episode at once. A balance ends
        it once the goal has held for ``dwell_steps`` steps in a row.

        The goal atoms hold from the release step on, also for a beam
        that is about to tip. With the dwell, a beam that tips is seen
        to fall while the episode still runs, so the fall rule of the
        level applies to it.
        """
        if not states:
            return False
        if self.lost(states[-1]):
            return True
        if len(states) < self.dwell_steps:
            return False
        return all(
            TaskEvaluator.terminated(self, state)
            for state in reversed(states[-self.dwell_steps:]))

    def _certify(self,
                 states: Sequence[State],
                 step_options: Optional[Sequence[StepOption]],
                 sim_env: Optional[Any] = None) -> Tuple[bool, str]:
        del step_options, sim_env
        if any(self.lost(s) for s in states):
            return False, "A span block fell."
        row = self.wrong_order(states[-1]) if states else None
        if row is not None:
            return False, self._wrong_order_text(row)
        return True, ""

    def verdict_note(self,
                     states: Sequence[State],
                     step_options: Optional[Sequence[StepOption]],
                     sim_env: Optional[Any] = None) -> str:
        """Says so when the blocks form a complete row in an order other than
        the goal's: such a beam can never win, however well it balances."""
        del step_options, sim_env
        row = self.wrong_order(states[-1]) if states else None
        return self._wrong_order_text(row) if row is not None else ""

    def objective_description(self) -> str:
        text = ("Win by leaving every span block joined into one beam that "
                "rests level on top of the leg and touches nothing else, "
                "with the robot clear of the blocks. The beam must stay "
                f"there, left alone, for {self.dwell_steps} steps in a row.")
        if self.required_order:
            text += (" Along the beam the blocks must be in this order: " +
                     ", ".join(self.required_order) +
                     ". The reverse order is the same beam.")
        if self.lose_on_fall:
            text += " " + fall_rule_text()
        return text


class PyBulletBalance2Env(PyBulletBalance2BaseEnv, PyBulletBridgeEnv):
    """Glue span blocks of two materials into a beam and balance it on a narrow
    fixed leg."""

    # -------------------------------------------------------------------------
    # Task layout
    # -------------------------------------------------------------------------
    # The leg stands mid-table; its x is drawn per task.
    leg_x_jitter: ClassVar[float] = 0.03
    # The beam is assembled along the front row, growing in +x from
    # span0. The other objects start in four slots that keep clear of
    # the leg, of the assembly row, and of one another.
    assembly_row_y: ClassVar[float] = 1.13
    stage_slots: ClassVar[Tuple[Tuple[float, float],
                                ...]] = ((0.50, 1.26), (1.00, 1.26),
                                         (0.58, 1.38), (0.92, 1.38))
    row_x_margin: ClassVar[float] = 0.01

    # -------------------------------------------------------------------------
    # Goal thresholds
    # -------------------------------------------------------------------------
    # A beam block rests level on the leg top: tilt and height windows.
    balance_level_tol: ClassVar[float] = 0.05
    balance_z_tol: ClassVar[float] = 0.01
    # The leg centre must lie under the beam, within this slack.
    balance_under_tol: ClassVar[float] = 0.005

    def __init__(self, use_gui: bool = False, **kwargs: Any) -> None:
        super().__init__(use_gui, **kwargs)
        self._Balanced = Predicate("Balanced", [self._leg_type],
                                   self._Balanced_holds)
        # Two blocks that butt end to end, on either side of each other.
        self._EndToEnd = Predicate("EndToEnd",
                                   [self._block_type, self._block_type],
                                   self._EndToEnd_holds)

    @classmethod
    def get_name(cls) -> str:
        return "pybullet_balance2"

    @property
    def predicates(self) -> Set[Predicate]:
        return {
            self._HandEmpty, self._Holding, self._HoldingBottle,
            self._GlueEndB, self._NextToEnd, self._Attached, self._Balanced,
            self._EndToEnd
        }

    @property
    def goal_predicates(self) -> Set[Predicate]:
        return {self._Balanced, self._EndToEnd}

    # -------------------------------------------------------------------------
    # Hidden material law
    # -------------------------------------------------------------------------
    @staticmethod
    def material_density_scale(material: int) -> float:
        """The density of a material over the density of material 0."""
        return float(CFG.balance2_density_ratio) if material == 1 else 1.0

    def _block_mass_for(self, material: int, half_x: float) -> float:
        base = super()._block_mass_for(material, half_x)
        if self._skip_domain_specific_dynamics:
            return base
        return base * self.material_density_scale(material)

    # -------------------------------------------------------------------------
    # Geometry with each block's own length
    # -------------------------------------------------------------------------
    @classmethod
    def _world_half_extents(cls, state: State,
                            blk: Object) -> Tuple[float, float, float]:
        half_x, half_y, half_z = cls._body_half_extents(state, blk)
        if cls._stands(state, blk):
            return (half_z, half_y, half_x)
        return (half_x, half_y, half_z)

    @classmethod
    def _face_dab_point(cls, state: State, blk: Object,
                        face: str) -> Tuple[float, float, float]:
        """Where the bottle tip must hover to wet this face (the bridge rule,
        with the block's own half extents)."""
        axis, sign = cls._FACE_AXES[face]
        rmat = cls._block_rotation(state, blk)
        half = cls._body_half_extents(state, blk)
        pos = np.array(
            [state.get(blk, "x"),
             state.get(blk, "y"),
             state.get(blk, "z")])
        normal = sign * rmat[:, axis]
        center = pos + normal * half[axis]
        if normal[2] > np.cos(np.pi / 4):
            dab = center + np.array([0.0, 0.0, cls.dab_margin])
        else:
            span_axes = [i for i in range(3) if i != axis]
            v_half = max(abs(rmat[2, i]) * half[i] for i in span_axes)
            dab = np.array(
                [center[0], center[1], pos[2] + v_half + cls.dab_margin])
        return (float(dab[0]), float(dab[1]), float(dab[2]))

    def _end_adjacent(self, state: State, blk: Object, face: str,
                      other: Object) -> bool:
        """``other`` butts against ``blk``'s end face, neither held (the bridge
        rule, with each block's own half extents)."""
        if self._Holding_holds(state, [self._robot, blk]) or \
                self._Holding_holds(state, [self._robot, other]):
            return False
        dx_dir, dy_dir, _ = self._face_world_dir(state, blk, face)
        dx = state.get(other, "x") - state.get(blk, "x")
        dy = state.get(other, "y") - state.get(blk, "y")
        dz = state.get(other, "z") - state.get(blk, "z")
        proj = dx * dx_dir + dy * dy_dir
        perp = abs(-dx * dy_dir + dy * dx_dir)
        ext = self._body_half_extents(state, blk)[self._FACE_AXES[face][0]] + \
            self._world_half_extents(state, other)[0]
        if not ext - self.lateral_proj_tol_lo <= proj <= \
                ext + self.lateral_proj_tol_hi:
            return False
        return perp < self.lateral_perp_tol and \
            abs(dz) < self.lateral_z_tol

    # -------------------------------------------------------------------------
    # Body rebuilds
    # -------------------------------------------------------------------------
    def _release_bodies_for_rebuild(self) -> None:
        for tack_key in list(self._tack_constraints):
            self._drop_tack(tack_key)
        for weld_key in list(self._weld_constraints):
            self._remove_weld(weld_key)
        super()._release_bodies_for_rebuild()

    # -------------------------------------------------------------------------
    # Resting welds
    # -------------------------------------------------------------------------
    def _lies_on_table(self, component: Set[int]) -> bool:
        """Whether every block of a glued assembly touches the table."""
        client = self._physics_client_id
        return all(
            any(
                p.getContactPoints(body, table, physicsClientId=client)
                for table in self._table_ids) for body in component)

    def _relax_resting_welds(self) -> None:
        """Re-anchor the welds of an assembly only while it lies on the table.

        The bridge routine rebuilds every weld of a resting assembly at
        each step, so that welded blocks which each rest in a contact of
        their own do not skate. A beam on the leg is a different case:
        the leg carries one block and the rest of the beam hangs from
        its welds. Those welds are under load, and a weld that is
        rebuilt under load at every step (child re-posed, velocities set
        to zero) lets the hanging blocks creep. A beam so treated left
        its balance, or turned about its long axis after a release that
        left it a little rolled. So here a weld stays as it was made,
        fully rigid, unless every block of its assembly touches the
        table.
        """
        if not self._weld_constraints:
            return
        client = self._physics_client_id
        for component in self._weld_components():
            if self._held_obj_id is not None and \
                    self._held_obj_id in component:
                continue
            if not self._lies_on_table(component):
                continue
            resting = True
            for body in component:
                lin, ang = p.getBaseVelocity(body, physicsClientId=client)
                if np.linalg.norm(lin) > self.weld_relax_max_lin_vel or \
                        np.linalg.norm(ang) > self.weld_relax_max_ang_vel or \
                        p.getContactPoints(self._pybullet_robot.robot_id,
                                           body,
                                           physicsClientId=client):
                    resting = False
                    break
            if not resting:
                continue
            for key in list(self._weld_constraints):
                if not key <= component:
                    continue
                body_a, body_b, ideal_dz = self._weld_meta[key]
                self._remove_weld(key)
                self._create_weld(body_a, body_b, ideal_dz=ideal_dz)

    # -------------------------------------------------------------------------
    # Fall law
    # -------------------------------------------------------------------------
    def _domain_specific_step(self) -> None:
        super()._domain_specific_step()
        self._break_fallen_assemblies()

    def _weld_components(self) -> List[Set[int]]:
        """The glued assemblies, as sets of body ids."""
        adjacency: Dict[int, Set[int]] = {}
        for key in self._weld_constraints:
            body_a, body_b = tuple(key)
            adjacency.setdefault(body_a, set()).add(body_b)
            adjacency.setdefault(body_b, set()).add(body_a)
        components: List[Set[int]] = []
        seen: Set[int] = set()
        for root in adjacency:
            if root in seen:
                continue
            component = {root}
            frontier = [root]
            while frontier:
                for nxt in adjacency[frontier.pop()]:
                    if nxt not in component:
                        component.add(nxt)
                        frontier.append(nxt)
            seen |= component
            components.append(component)
        return components

    def _break_fallen_assemblies(self) -> None:
        """Break every joint of a glued assembly that has a falling block (see
        ``fallen_blocks``; none counts while the robot holds a block).

        The broken faces are dry and free again, so the blocks can be
        glued once more.
        """
        if not self._weld_constraints:
            return
        state = self._get_state()
        fallen = set(fallen_blocks(state))
        if not fallen:
            return
        by_id = {blk.id: blk for blk in state.get_objects(self._block_type)}
        for component in self._weld_components():
            members = [by_id[body] for body in component if body in by_id]
            if not any(blk in fallen for blk in members):
                continue
            for key in list(self._weld_constraints):
                if key <= component:
                    self._remove_weld(key)
            for tack_key in list(self._tack_constraints):
                if tack_key & component:
                    self._drop_tack(tack_key)
            indices = {self._block_index[blk.name] for blk in members}
            for blk in members:
                for slot in ATTACH_SLOTS:
                    partner = int(
                        round(self._attr(blk, f"attached_{slot}", -1.0)))
                    if partner not in indices:
                        continue
                    self._set_attr(blk, f"attached_{slot}", -1.0)
                    if slot in GLUE_FACES:
                        self._set_attr(blk, f"glue_{slot}", 0.0)
                        self._set_attr(blk, f"cure_{slot}", 0.0)

    # -------------------------------------------------------------------------
    # Goal
    # -------------------------------------------------------------------------
    def _Balanced_holds(self, state: State, objects: Sequence[Object]) -> bool:
        """Every span block of the state is in one row, butted end to end, and
        the row rests level on the leg top with the leg under it."""
        (leg, ) = objects
        blocks = state.get_objects(self._block_type)
        if not blocks:
            return False
        leg_top = state.get(leg, "z") + state.get(leg, "half_z")
        for blk in blocks:
            if state.get(blk, "is_held") > 0.5:
                return False
            if block_tilt(state, blk) > self.balance_level_tol:
                return False
            rest_z = leg_top + state.get(blk, "half_z")
            if abs(state.get(blk, "z") - rest_z) > self.balance_z_tol:
                return False
        row = self._row(state)
        if row is None:
            return False
        # The leg centre is under one of the blocks.
        leg_xy = np.array([state.get(leg, "x"), state.get(leg, "y")])
        for blk in row:
            # A level block's long axis is horizontal. The axis across
            # it is taken in the table plane, so that it does not depend
            # on which long face the block lies on.
            axis = self._block_rotation(state, blk)[:2, 0]
            axis = axis / np.linalg.norm(axis)
            offset = leg_xy - np.array(
                [state.get(blk, "x"), state.get(blk, "y")])
            along = float(offset @ axis)
            across = float(offset @ np.array([-axis[1], axis[0]]))
            if abs(along) <= state.get(blk, "half_x") + \
                    self.balance_under_tol and \
                    abs(across) <= state.get(blk, "half_y") + \
                    self.balance_under_tol:
                return True
        return False

    def _EndToEnd_holds(self, state: State, objects: Sequence[Object]) -> bool:
        """The two blocks butt at an end face of each, in either direction."""
        first, second = objects
        if first == second:
            return False
        return any(
            self._end_adjacent(state, a, face, b)
            for a, b in ((first, second), (second, first))
            for face in ("end_a", "end_b"))

    def _row(self, state: State) -> Optional[List[Object]]:
        """The span blocks of the state in their order along one row, when
        every neighbouring pair butts end to end, else None.

        The blocks are ordered along the first block's long axis.
        """
        blocks = state.get_objects(self._block_type)
        if not blocks:
            return None
        axis = self._block_rotation(state, blocks[0])[:2, 0]
        row = sorted(
            blocks,
            key=lambda b:
            (state.get(b, "x") * axis[0] + state.get(b, "y") * axis[1]))
        for left, right in zip(row, row[1:]):
            if not self._EndToEnd_holds(state, [left, right]):
                return None
        return row

    def _row_names(self, state: State) -> Optional[List[str]]:
        row = self._row(state)
        return None if row is None else [blk.name for blk in row]

    def _evaluator(self) -> Optional[Balance2Evaluator]:
        evaluator = self._current_task.evaluator
        return evaluator if isinstance(evaluator, Balance2Evaluator) else None

    def episode_terminated(self, observations: Sequence[Observation]) -> bool:
        """A fall on a test level ends the episode at once.

        A balance that has held for the dwell ends it once every robot
        link is clear of every block, so the settle check judges the
        beam alone.
        """
        if not BaseEnv.episode_terminated(self, observations):
            return False
        evaluator = self._evaluator()
        last = observations[-1] if observations else None
        if evaluator is not None and isinstance(last, State) and \
                evaluator.lost(last):
            return True
        clearance = CFG.balance2_goal_robot_clearance
        if clearance <= 0:
            return True
        return not any(
            p.getClosestPoints(self._pybullet_robot.robot_id,
                               block.id,
                               clearance,
                               physicsClientId=self._physics_client_id)
            for block in self._task_blocks() if block.id is not None)

    def check_episode_trajectory(
            self, observations: Sequence[Observation],
            actions: Sequence[Action]) -> Tuple[bool, str]:
        """Certify a balance by letting the scene settle with no actuation.

        The goal atoms hold from the release step on, also for a beam
        that is about to tip. Free physics decides: the beam must still
        satisfy the goal after ``CFG.balance2_goal_settle_substeps``
        physics steps. As in the bridge certificate, the only dynamics
        kept beside rigid-body physics is the weld re-anchoring.
        """
        ok, reason = BaseEnv.check_episode_trajectory(self, observations,
                                                      actions)
        if not ok:
            return ok, reason
        before = self._certificate_snapshot()
        settle_substeps = CFG.balance2_goal_settle_substeps
        for substep in range(settle_substeps):
            p.stepSimulation(physicsClientId=self._physics_client_id)
            if (substep + 1) % CFG.pybullet_sim_steps_per_action == 0:
                self._relax_resting_welds()
        settled = self._get_state()
        goal = self._current_task.goal_description
        assert isinstance(goal, set)
        missing = [a for a in goal if not a.holds(settled)]
        after = self._certificate_snapshot()
        logging.info(
            "[balance2 certificate] %s",
            json.dumps({
                "before": before,
                "after": after,
                "substeps": settle_substeps,
                "accepted": not missing,
            }))
        if missing:
            return False, ("the balance did not survive settling "
                           f"(missing: {sorted(map(str, missing))})")
        return True, ""

    # -------------------------------------------------------------------------
    # Task Generation
    # -------------------------------------------------------------------------
    def _generate_train_tasks(self) -> List[EnvironmentTask]:
        return self._make_balance_tasks(num_tasks=CFG.num_train_tasks,
                                        rng=self._train_rng,
                                        n_spans=CFG.balance2_train_span_blocks,
                                        test=False)

    def _generate_test_tasks(self) -> List[EnvironmentTask]:
        return self._make_balance_tasks(num_tasks=CFG.num_test_tasks,
                                        rng=self._test_rng,
                                        n_spans=CFG.balance2_test_span_blocks,
                                        test=True)

    @staticmethod
    def _draw_materials(rng: np.random.Generator, n_spans: int,
                        test: bool) -> List[int]:
        """The material of each span block.

        Test: all blocks but one are of one material, and which material
        the single block has is an even draw. Training: one block of
        each material, and any further block is an even draw.
        """
        if test:
            single = int(rng.integers(2))
            materials = [1 - single] * n_spans
            materials[int(rng.integers(n_spans))] = single
            return materials
        materials = [0, 1] + [int(rng.integers(2)) for _ in range(n_spans - 2)]
        return [materials[int(i)] for i in rng.permutation(n_spans)]

    @staticmethod
    def _draw_order(rng: np.random.Generator, spans: Sequence[Object],
                    materials: Sequence[int]) -> List[Object]:
        """A row order with the single-material block at one end.

        That block is the first or the last of the list by an even draw,
        and the other blocks are in a random order. The reverse list
        names the same beam.
        """
        counts = [list(materials).count(m) for m in (0, 1)]
        single = [b for b, m in zip(spans, materials) if counts[m] == 1]
        ends = single[:1] or [spans[int(rng.integers(len(spans)))]]
        rest = [b for b in spans if b != ends[0]]
        order = ends + [rest[int(i)] for i in rng.permutation(len(rest))]
        return order[::-1] if rng.integers(2) else order

    def _make_balance_tasks(self, num_tasks: int, rng: np.random.Generator,
                            n_spans: int, test: bool) -> List[EnvironmentTask]:
        length_lo, length_hi = CFG.balance2_span_length_range
        leg_half = self._leg_half_extents()
        _, half_y, half_z = self.block_half_extents
        tasks = []
        for _ in range(num_tasks):
            spans = self._spans[:n_spans]
            half_xs = [
                float(rng.uniform(length_lo, length_hi)) / 2 for _ in spans
            ]
            materials = self._draw_materials(rng, n_spans, test)

            init_dict: Dict[Object, Dict[str, float]] = {}
            init_dict[self._robot] = {
                "x": self.robot_init_x,
                "y": self.robot_init_y,
                "z": self.robot_init_z,
                "fingers": self.open_fingers,
                "roll": self.robot_init_roll,
                "tilt": self.robot_init_tilt,
                "wrist": self.robot_init_wrist,
            }
            init_dict[self._fixed_leg] = {
                "x":
                float(
                    rng.uniform(self.x_mid - self.leg_x_jitter,
                                self.x_mid + self.leg_x_jitter)),
                "y":
                self.leg_y,
                "z":
                self.table_height + leg_half[2],
                "half_x":
                leg_half[0],
                "half_y":
                leg_half[1],
                "half_z":
                leg_half[2],
            }

            # span0 starts where the beam is assembled, so that the whole
            # row fits in the workspace when the others are butted to its
            # right. The rest take the staging slots in a random order.
            row_len = 2 * sum(half_xs) + (n_spans - 1) * self.lateral_place_gap
            start = self.x_mid - row_len / 2 + float(rng.uniform(-0.01, 0.01))
            start = float(
                np.clip(start, self.workspace_x_lo + self.row_x_margin,
                        self.workspace_x_hi - self.row_x_margin - row_len))
            # With a fixed order, the block that starts on the row is the
            # first block of that order, so the row can still grow to
            # the right. The draws of the order come after every other
            # draw of the task's layout up to here, and nothing is drawn
            # for them when the order is free.
            order: Optional[List[Object]] = None
            first = spans[0]
            if test and CFG.balance2_test_fixed_order:
                order = self._draw_order(rng, spans, materials)
                first = order[0]
            stage_xy: Dict[Object, Tuple[float, float]] = {
                first:
                (start + half_xs[spans.index(first)], self.assembly_row_y)
            }
            staged: List[Object] = [b for b in spans if b != first
                                    ] + [self._bottle]
            slot_order = rng.permutation(len(self.stage_slots))
            for obj, slot_index in zip(staged, slot_order):
                slot_x, slot_y = self.stage_slots[int(slot_index)]
                stage_xy[obj] = (
                    slot_x +
                    float(rng.uniform(-self.stage_jitter, self.stage_jitter)),
                    slot_y +
                    float(rng.uniform(-self.stage_jitter, self.stage_jitter)))

            for blk, half_x, material in zip(spans, half_xs, materials):
                r_col, g_col, b_col = self.material_colors[material]
                feats: Dict[str, float] = {
                    "x": stage_xy[blk][0],
                    "y": stage_xy[blk][1],
                    "z": self.table_height + half_z,
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                    "half_x": half_x,
                    "half_y": half_y,
                    "half_z": half_z,
                    "material": float(material),
                    "is_held": 0.0,
                    "r": r_col,
                    "g": g_col,
                    "b": b_col,
                }
                for face in GLUE_FACES:
                    feats[f"glue_{face}"] = 0.0
                    if f"cure_{face}" in self._block_type.feature_names:
                        feats[f"cure_{face}"] = 0.0
                for slot in ATTACH_SLOTS:
                    if f"attached_{slot}" in self._block_type.feature_names:
                        feats[f"attached_{slot}"] = -1.0
                init_dict[blk] = feats

            init_dict[self._bottle] = {
                "x": stage_xy[self._bottle][0],
                "y": stage_xy[self._bottle][1],
                "z": self.table_height + self.bottle_half_extents[2],
                "rot": 0.0,
                "is_held": 0.0,
            }

            init_state = utils.create_state_from_dict(init_dict)
            if CFG.partially_observable:
                init_state.privileged = {
                    blk.name: {
                        **{f"cure_{face}": 0.0
                           for face in GLUE_FACES},
                        **{f"attached_{slot}": -1.0
                           for slot in ATTACH_SLOTS},
                    }
                    for blk in spans
                }

            goal_atoms = {GroundAtom(self._Balanced, [self._fixed_leg])}
            if order is not None:
                goal_atoms |= {
                    GroundAtom(self._EndToEnd, [left, right])
                    for left, right in zip(order, order[1:])
                }
            # Outcome only: the text does not say how to join the blocks
            # or where the beam balances.
            goal_nl = (
                f"Join the {n_spans} span blocks end-to-end into one rigid "
                "beam and rest the beam on top of the leg, level and "
                "touching nothing else, so that it stays balanced there "
                f"for {CFG.balance2_goal_dwell_steps} steps in a row when "
                "left alone. The leg is fixed to the table.")
            if order is not None:
                goal_nl += (" Along the beam the blocks must be in this "
                            "order: " + ", ".join(b.name for b in order) +
                            ". The reverse order is the same beam. Glue "
                            "does not come apart, so a beam joined in "
                            "another order cannot win.")
            if CFG.balance2_goal_robot_clearance > 0:
                goal_nl += (" Finish with the robot at least "
                            f"{CFG.balance2_goal_robot_clearance:g} m away "
                            "from every block.")
            if test:
                goal_nl += " " + fall_rule_text()
            tasks.append(
                EnvironmentTask(init_state,
                                goal_atoms,
                                goal_nl=goal_nl,
                                evaluator=Balance2Evaluator(
                                    goal_atoms,
                                    lose_on_fall=test,
                                    dwell_steps=CFG.balance2_goal_dwell_steps,
                                    required_order=([b.name
                                                     for b in order] if order
                                                    is not None else None),
                                    row_order_fn=self._row_names)))

        return self._add_pybullet_state_to_tasks(tasks)

    def weld_keys(self) -> Set[FrozenSet[int]]:
        """The body-id pairs that are glued now (for tests and probes)."""
        return set(self._weld_constraints)
