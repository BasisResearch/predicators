"""Observable simulation core of the balance2 environment.

This module is the balance2 env's BASE SIM. It builds on the bridge
scene (:mod:`predicators.envs.pybullet_bridge_base`: the table, the
robot, the glue bottle, box-shaped blocks that carry glue flags) and
changes three things:

* every span block has its own length (the ``half_x`` feature) and a
  ``material`` feature (0 or 1), so a block's body is built for the
  state it is in;
* one narrow leg stands fixed on the table (the ``leg`` object), and no
  block stands as a leg;
* there are no site pads.

Like the bridge base, this file holds no residual dynamics, no task
generation and no goal semantics. It gives every block the same density:
the mass of a block is its length times one constant. What a material
does to a block is not part of this file.

When ``CFG.agent_sim_provide_base_sim_source`` is on, this file is
copied into the learning agent's sandbox as reference material, so it
must not hold anything of the learning target.
"""
from typing import Any, ClassVar, Dict, List, Set, Tuple

import pybullet as p

from predicators.envs.pybullet_bridge_base import ATTACH_SLOTS, GLUE_FACES, \
    PyBulletBridgeBaseEnv
from predicators.pybullet_helpers.objects import create_object, \
    create_pybullet_block, update_object
from predicators.pybullet_helpers.robots import SingleArmPyBulletRobot
from predicators.settings import CFG
from predicators.structs import Object, State, Type

__all__ = ["ATTACH_SLOTS", "GLUE_FACES", "PyBulletBalance2BaseEnv"]


class PyBulletBalance2BaseEnv(PyBulletBridgeBaseEnv):
    """Sim core of the balance2 scene: span blocks of two materials and of
    different lengths, a glue bottle, and one fixed leg on a table.

    Abstract on purpose (no name, predicates, tasks or domain-specific
    step), so env discovery skips it; the concrete env is
    ``PyBulletBalance2Env``.
    """

    @classmethod
    def get_base_sim_source_files(cls) -> List[str]:
        return [
            "predicators/envs/pybullet_balance2_base.py",
            "predicators/envs/pybullet_bridge_base.py",
            "predicators/envs/pybullet_env.py",
        ]

    # -------------------------------------------------------------------------
    # Geometry
    # -------------------------------------------------------------------------
    # No block stands as a leg: the one leg is a fixed body of its own.
    n_legs: ClassVar[int] = 0
    # The fixed leg is a box. Its width (along x, the direction the beam
    # lies in) comes from CFG.balance2_leg_width; depth and height match
    # a bridge block stood on end.
    leg_depth: ClassVar[float] = 0.05
    leg_height: ClassVar[float] = 0.10
    leg_y: ClassVar[float] = 1.30
    leg_color: ClassVar[Tuple[float, float, float,
                              float]] = (0.42, 0.47, 0.53, 1.0)
    # Camera: closer than the bridge view, aimed at the leg top.
    _camera_distance: ClassVar[float] = 0.95
    _camera_pitch: ClassVar[float] = -30
    _camera_target: ClassVar[Tuple[float, float, float]] = (0.75, 1.27, 0.50)

    # Contact damping of a span block. Spinning friction as on a bridge
    # block. No rolling friction: it resists a tilt about a contact edge,
    # and a beam on the leg must be free to tip.
    span_spinning_friction: ClassVar[float] = 0.1
    span_rolling_friction: ClassVar[float] = 0.0
    # The length a pooled block body has before a state sizes it.
    default_half_x: ClassVar[float] = 0.05
    # One color per material, so the material is visible.
    material_colors: ClassVar[Tuple[Tuple[float, float, float], ...]] = (
        (0.87, 0.72, 0.53),  # light wood
        (0.40, 0.26, 0.13),  # dark wood
    )

    # -------------------------------------------------------------------------
    # Types
    # -------------------------------------------------------------------------
    # The bridge block, plus ``material``: which of the two materials
    # the block is made of (0 or 1). half_x is the block's own half
    # length; half_y and half_z are the same for every block.
    _block_features_common = \
        PyBulletBridgeBaseEnv._block_features_common + ["material"]
    _block_type = Type("block",
                       _block_features_common +
                       ["cure_top", "cure_end_a", "cure_end_b"] +
                       PyBulletBridgeBaseEnv._block_features_attached +
                       PyBulletBridgeBaseEnv._block_features_tail,
                       sim_features=PyBulletBridgeBaseEnv._block_sim_features,
                       angular_features=["roll", "pitch", "yaw"])
    _block_type_po = Type(
        "block",
        _block_features_common + PyBulletBridgeBaseEnv._block_features_tail,
        sim_features=PyBulletBridgeBaseEnv._block_sim_features,
        angular_features=["roll", "pitch", "yaw"])
    # The fixed leg: its pose and its half extents.
    _leg_type = Type("leg", ["x", "y", "z", "half_x", "half_y", "half_z"],
                     sim_features=["id"])

    @classmethod
    def _span_pool_size(cls) -> int:
        counts = (CFG.balance2_train_span_blocks,
                  CFG.balance2_test_span_blocks)
        if any(not isinstance(n, int) or n < 2 or n > 4 for n in counts):
            raise ValueError(
                "Balance2 supports two to four span blocks per task")
        return max(counts)

    @classmethod
    def _leg_half_extents(cls) -> Tuple[float, float, float]:
        """Half extents of the fixed leg (x, y, z)."""
        return (CFG.balance2_leg_width / 2, cls.leg_depth / 2,
                cls.leg_height / 2)

    @staticmethod
    def _body_half_extents(state: State,
                           blk: Object) -> Tuple[float, float, float]:
        """A block's body-frame half extents, read from the state."""
        return (state.get(blk, "half_x"), state.get(blk, "half_y"),
                state.get(blk, "half_z"))

    def __init__(self, use_gui: bool = False, **kwargs: Any) -> None:
        self._fixed_leg = Object("leg", self._leg_type)
        # Block name -> (half_x, material) its live body was built for.
        self._block_builds: Dict[str, Tuple[float, int]] = {}
        super().__init__(use_gui, **kwargs)

    @property
    def types(self) -> Set[Type]:
        return {
            self._robot_type, self._block_type, self._bottle_type,
            self._leg_type
        }

    # -------------------------------------------------------------------------
    # PyBullet Initialization
    # -------------------------------------------------------------------------
    @classmethod
    def _create_block_body(cls, physics_client_id: int, half_x: float,
                           mass: float, material: int) -> int:
        """One span block body of the given half length and mass."""
        _, half_y, half_z = cls.block_half_extents
        block_id = create_pybullet_block(color=cls.material_colors[material] +
                                         (1.0, ),
                                         half_extents=(half_x, half_y, half_z),
                                         mass=mass,
                                         friction=1.0,
                                         physics_client_id=physics_client_id)
        # The same contact damping as a bridge block.
        p.changeDynamics(block_id,
                         -1,
                         spinningFriction=cls.span_spinning_friction,
                         rollingFriction=cls.span_rolling_friction,
                         physicsClientId=physics_client_id)
        return block_id

    @classmethod
    def _create_patch_bodies(cls, physics_client_id: int, half_x: float,
                             index: int) -> List[int]:
        """The wet-glue patch visuals of one block, parked out of view."""
        oov_x, oov_y = cls._out_of_view_xy
        _, half_y, half_z = cls.block_half_extents
        patch_ids = []
        for face in GLUE_FACES:
            if face == "top":
                patch_half = (half_x - 0.001, half_y - 0.001, 0.0015)
            else:
                patch_half = (0.0015, half_y - 0.001, half_z - 0.001)
            vis_id = p.createVisualShape(p.GEOM_BOX,
                                         halfExtents=patch_half,
                                         rgbaColor=cls.glue_wet_color,
                                         physicsClientId=physics_client_id)
            patch_ids.append(
                p.createMultiBody(baseMass=0,
                                  baseCollisionShapeIndex=-1,
                                  baseVisualShapeIndex=vis_id,
                                  basePosition=(oov_x, oov_y,
                                                -1.0 - 0.1 * index),
                                  physicsClientId=physics_client_id))
        return patch_ids

    @classmethod
    def initialize_pybullet(
            cls, using_gui: bool
    ) -> Tuple[int, SingleArmPyBulletRobot, Dict[str, Any]]:
        # The bridge base builds standing legs and site pads this scene
        # does not have, so build from the generic engine setup.
        physics_client_id, pybullet_robot, bodies = super(
            PyBulletBridgeBaseEnv, cls).initialize_pybullet(using_gui)

        # The span blocks have no rolling friction (see
        # span_rolling_friction), so nothing but sliding friction resists
        # a block that turns between the finger pads. Without rolling
        # friction at the pads, a block rolled as the fingers closed on
        # it, and the grasp held it askew. The pads carry it here, so
        # the contact of a beam with the leg stays free of it.
        for finger_id in (pybullet_robot.left_finger_id,
                          pybullet_robot.right_finger_id):
            p.changeDynamics(
                pybullet_robot.robot_id,
                finger_id,
                rollingFriction=CFG.balance2_finger_rolling_friction,
                physicsClientId=physics_client_id)

        bodies["table_id"] = create_object(asset_path="urdf/table.urdf",
                                           position=cls.table_pos,
                                           orientation=cls.table_orn,
                                           scale=1.0,
                                           use_fixed_base=True,
                                           physics_client_id=physics_client_id)

        # The span pool at a default size; a state re-sizes each block
        # it holds (see _fit_block_bodies). Parked out of view.
        oov_x, oov_y = cls._out_of_view_xy
        pool = cls._span_pool_size()
        block_ids = []
        for i in range(pool):
            block_id = cls._create_block_body(physics_client_id,
                                              cls.default_half_x,
                                              cls.block_mass, 0)
            update_object(block_id,
                          position=(oov_x + 0.3 * i, oov_y, 0.0),
                          physics_client_id=physics_client_id)
            block_ids.append(block_id)
        bodies["block_ids"] = block_ids
        bodies["glue_patch_ids"] = [
            cls._create_patch_bodies(physics_client_id, cls.default_half_x, i)
            for i in range(pool)
        ]

        bodies["bottle_id"] = create_pybullet_block(
            color=cls.bottle_color,
            half_extents=cls.bottle_half_extents,
            mass=0.05,
            friction=1.0,
            physics_client_id=physics_client_id)

        # The fixed leg: mass 0, so nothing moves it.
        leg_half = cls._leg_half_extents()
        bodies["leg_id"] = create_pybullet_block(
            color=cls.leg_color,
            half_extents=leg_half,
            mass=0,
            friction=1.0,
            position=(cls.x_mid, cls.leg_y, cls.table_height + leg_half[2]),
            physics_client_id=physics_client_id)

        return physics_client_id, pybullet_robot, bodies

    def _store_pybullet_bodies(self, pybullet_bodies: Dict[str, Any]) -> None:
        self._table_ids = [pybullet_bodies["table_id"]]
        self._robot.id = self._pybullet_robot.robot_id
        for i, blk in enumerate(self._blocks):
            blk.id = pybullet_bodies["block_ids"][i]
            self._block_builds[blk.name] = (self.default_half_x, 0)
        self._bottle.id = pybullet_bodies["bottle_id"]
        self._fixed_leg.id = pybullet_bodies["leg_id"]
        self._glue_patch_ids = {
            blk.name:
            dict(zip(GLUE_FACES, pybullet_bodies["glue_patch_ids"][i]))
            for i, blk in enumerate(self._blocks)
        }

    # -------------------------------------------------------------------------
    # Block bodies follow the state
    # -------------------------------------------------------------------------
    def _block_mass_for(self, material: int, half_x: float) -> float:
        """The mass of a block of this material and half length.

        In this file every material has the density of a bridge block.
        """
        del material  # the same density for every material here
        return self.block_mass * half_x / self.block_half_extents[0]

    @staticmethod
    def _build_key(state: State, blk: Object) -> Tuple[float, int]:
        return (round(float(state.get(blk, "half_x")),
                      5), int(round(state.get(blk, "material"))))

    def _release_bodies_for_rebuild(self) -> None:
        """Drop every constraint that names a block body, before bodies are
        replaced."""
        if self._held_constraint_id is not None:
            p.removeConstraint(self._held_constraint_id,
                               physicsClientId=self._physics_client_id)
        self._held_constraint_id = None
        self._held_obj_to_base_link = None
        self._held_obj_id = None
        self._clear_commanded_attachments()

    def _fit_block_bodies(self, state: State) -> None:
        """Replace the body of every block whose length or material in
        ``state`` differs from the one its body was built for.

        A collision shape cannot be re-sized, so the body is removed and
        built again; the block Object keeps its name and takes the new
        body id.
        """
        stale = [
            blk for blk in self._blocks if blk in state.data
            and self._block_builds[blk.name] != self._build_key(state, blk)
        ]
        if not stale:
            return
        self._release_bodies_for_rebuild()
        client = self._physics_client_id
        oov_x, oov_y = self._out_of_view_xy
        for blk in stale:
            half_x, material = self._build_key(state, blk)
            index = self._block_index[blk.name]
            assert blk.id is not None
            p.removeBody(blk.id, physicsClientId=client)
            for patch_id in self._glue_patch_ids[blk.name].values():
                p.removeBody(patch_id, physicsClientId=client)
            blk.id = self._create_block_body(
                client, half_x, self._block_mass_for(material, half_x),
                material)
            update_object(blk.id,
                          position=(oov_x + 0.3 * index, oov_y, 0.0),
                          physics_client_id=client)
            self._glue_patch_ids[blk.name] = dict(
                zip(GLUE_FACES,
                    self._create_patch_bodies(client, half_x, index)))
            self._block_builds[blk.name] = (half_x, material)
        # The new bodies are not where the state has them: write every
        # pose again.
        self._current_observation = None

    def _set_state(self, state: State) -> None:
        self._fit_block_bodies(self._keyed_by_own_objects(state))
        super()._set_state(state)

    # -------------------------------------------------------------------------
    # State Management
    # -------------------------------------------------------------------------
    def _get_domain_specific_feature(self, obj: Object, feature: str) -> float:
        if obj.type == self._leg_type:
            return self._leg_half_extents()[("half_x", "half_y",
                                             "half_z").index(feature)]
        if self._is_block(obj):
            if feature == "half_x":
                return self._block_builds[obj.name][0]
            if feature == "material":
                return float(self._block_builds[obj.name][1])
        return super()._get_domain_specific_feature(obj, feature)

    def _update_glue_patches(self, state: State) -> None:
        """Show a yellow patch on each wet face; park all other patches out of
        view.

        The bridge base's routine, with each block's own half extents.
        """
        oov_x, oov_y = self._out_of_view_xy
        in_state = set(state.get_objects(self._block_type))
        for i, blk in enumerate(self._blocks):
            for j, face in enumerate(GLUE_FACES):
                patch_id = self._glue_patch_ids[blk.name][face]
                color = self._glue_patch_color(state, blk, face) \
                    if blk in in_state else None
                if color is None:
                    update_object(patch_id,
                                  position=(oov_x + 0.3 * i, oov_y + 0.3 * j,
                                            -1.0),
                                  physics_client_id=self._physics_client_id)
                    continue
                axis, _ = self._FACE_AXES[face]
                normal = self._face_world_dir(state, blk, face)
                offset = self._body_half_extents(state, blk)[axis] + 0.0015
                pos = (state.get(blk, "x") + normal[0] * offset,
                       state.get(blk, "y") + normal[1] * offset,
                       state.get(blk, "z") + normal[2] * offset)
                update_object(patch_id,
                              position=pos,
                              orientation=p.getQuaternionFromEuler([
                                  state.get(blk, "roll"),
                                  state.get(blk, "pitch"),
                                  state.get(blk, "yaw")
                              ]),
                              color=color if CFG.bridge_glue_patch_fades_in \
                              else None,
                              physics_client_id=self._physics_client_id)
