"""The scene manifest handed to the arms that receive the scene assets.

A real-to-sim pipeline delivers a scene graph: which bodies the scene
holds, their shapes and meshes, their articulation, and which observed
object each one is. This module reads that off a deployment world set to
a level's initial state, and collects the asset files those bodies were
loaded from so the agent can load the same geometry. It records no
masses, frictions, restitutions or damping: those are what the agent has
to model or estimate.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, \
    Union

import pybullet as p

from predicators import utils
from predicators.envs.pybullet_env import BuiltMesh, PyBulletEnv
from predicators.pybullet_helpers import studio_visuals
from predicators.pybullet_helpers.objects import engine_joint_limits, \
    is_hard_stop_joint, loaded_asset
from predicators.settings import CFG
from predicators.structs import State

_GEOMETRY_NAMES = {
    p.GEOM_SPHERE: "sphere",
    p.GEOM_BOX: "box",
    p.GEOM_CYLINDER: "cylinder",
    p.GEOM_MESH: "mesh",
    p.GEOM_PLANE: "plane",
    p.GEOM_CAPSULE: "capsule",
}
_JOINT_NAMES = {
    p.JOINT_REVOLUTE: "revolute",
    p.JOINT_PRISMATIC: "prismatic",
    p.JOINT_SPHERICAL: "spherical",
    p.JOINT_PLANAR: "planar",
    p.JOINT_FIXED: "fixed",
}
# Bodies parked this far from the origin are spares the deployment keeps
# out of view for other task instances; they are not part of the scene.
_OUT_OF_VIEW_DISTANCE = 5.0
LEGEND = {
    "dimensions": ("box: full extents [x, y, z]; sphere: [radius]; "
                   "cylinder and capsule: [length, radius]; mesh: the "
                   "scale applied to the file; plane: [normal x, y, z]"),
    "frames": ("positions in metres, orientations as [x, y, z, w] "
               "quaternions; shape frames are local to their link"),
    "pose": ("bodies bound to an observed object take their pose from the "
             "observation; the others list their fixed base pose"),
    "omitted": ("masses, frictions, restitution and damping are not "
                "recorded; model or estimate them"),
    "visual_only": ("bodies with no collision shape: they are seen, never "
                    "touched, and list their visual shapes instead"),
    "not_listed": ("the ground plane, the backdrop walls and the robot, "
                   "which SceneBase's initialize_pybullet loads itself"),
    "joints": ("lower_limit and upper_limit are the limits the engine "
               "enforces; where the deployment set other limits than its "
               "URDF file's, the joint also lists the file's as "
               "urdf_limits, and loading the file keeps those, so set the "
               "enforced ones in your scene with p.changeDynamics(body, "
               "joint, jointLowerLimit=..., jointUpperLimit=...)"),
    "hard_stop": ("a joint marked hard_stop: true never leaves its limits: "
                  "an engine limit alone is soft, and an arm that keeps "
                  "pushing drives the joint past it, so the deployment puts "
                  "the joint back at its limit, at rest, after every physics "
                  "step. SceneBase does the same for that joint of every "
                  "body your scene loads from the same file with "
                  "p.loadURDF(cls.asset(...)), at the listed limits scaled "
                  "by your globalScaling over urdf_scale"),
    "generated": ("a mesh the deployment builds from vertices in memory "
                  "comes as an OBJ file under assets/generated/, in its "
                  "shape frame; concave: true means it is loaded as a "
                  "triangle mesh (p.GEOM_FORCE_CONCAVE_TRIMESH), else as "
                  "the convex hull of its vertices"),
    "position": ("a joint of a body no observation names lists the "
                 "position it rests at when the level begins"),
    "collision_margin": ("the contact margin the deployment builds a "
                         "shape's link with; the engine rounds a convex "
                         "shape's edges by it, so where two flat surfaces "
                         "meet edge to edge it can make a curb a slow body "
                         "cannot climb; give your scene the same margin "
                         "with p.changeDynamics(body, link, "
                         "collisionMargin=...)"),
}

# The entries of LEGEND that tell a reader how to build the scene on the
# base simulator, as a reader who has the files and no base simulator
# gets them: what the entry's field records, and nothing about a scene
# of the reader's own.
_FILES_ONLY_WORDING = {
    "omitted": ("masses, frictions, restitution and damping are not "
                "recorded"),
    "not_listed":
    "the ground plane, the backdrop walls and the robot",
    "joints": ("lower_limit and upper_limit are the limits the deployment "
               "enforces; where the deployment set other limits than its "
               "URDF file's, the joint also lists the file's as "
               "urdf_limits"),
    "hard_stop": ("a joint marked hard_stop: true never leaves its limits: "
                  "the deployment puts the joint back at its limit, at "
                  "rest, whenever a push drives it past"),
    "collision_margin": ("the contact margin the deployment builds a "
                         "shape's link with; a convex shape's edges are "
                         "rounded by it, so where two flat surfaces meet "
                         "edge to edge it can make a curb a slow body "
                         "cannot climb"),
}


def reworded_legend(legend: Mapping[str, str],
                    wording: Mapping[str, str]) -> Dict[str, str]:
    """``legend`` with the entries of ``wording`` in its text.

    An entry of ``wording`` that ``legend`` no longer has is an error:
    the wording then needs the legend's current entries.
    """
    gone = sorted(set(wording) - set(legend))
    if gone:
        raise ValueError(f"the scene manifest's legend has no entry {gone}; "
                         "update the arm's wording to its current entries")
    return {key: wording.get(key, text) for key, text in legend.items()}


def files_only_legend(legend: Mapping[str, str]) -> Dict[str, str]:
    """The manifest's legend for a reader who has the scene files and no base
    simulator to build the scene on."""
    return reworded_legend(legend, _FILES_ONLY_WORDING)


@dataclass(frozen=True)
class GeneratedAsset:
    """An asset file the manifest writes from data (a mesh the deployment built
    in memory, as OBJ text); ``origin`` says what it was made from."""
    text: str
    origin: str


def _obj_text(mesh: BuiltMesh) -> str:
    """``mesh`` as a Wavefront OBJ file in its shape frame."""
    lines = ["# A mesh the deployment builds in memory, in its shape frame."]
    lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in mesh.vertices]
    corners = iter(mesh.indices)
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in zip(*[corners] * 3)]
    return "\n".join(lines) + "\n"


def _decode(value: Any) -> str:
    return value.decode("utf-8", "replace") if isinstance(
        value, bytes) else str(value)


def _asset_root() -> str:
    return utils.get_env_asset_path("", assert_exists=False).rstrip("/")


def _relative_asset(path: str) -> Optional[str]:
    """``assets/...`` for a file under the env assets directory."""
    absolute = os.path.abspath(path)
    root = os.path.abspath(_asset_root())
    if not absolute.startswith(root + os.sep) or not os.path.isfile(absolute):
        return None
    return "assets/" + os.path.relpath(absolute, root).replace(os.sep, "/")


def referenced_files(urdf_path: str) -> List[str]:
    """Every file a URDF names in a ``filename`` attribute, resolved.

    ``package://<pkg>/...`` resolves under the assets' ``urdf/``
    directory (the robot descriptions live there); other names are
    relative to the URDF's own directory.
    """
    text = open(urdf_path, encoding="utf-8", errors="replace").read()
    base = os.path.dirname(urdf_path)
    urdf_root = os.path.join(_asset_root(), "urdf")
    found: List[str] = []
    for name in re.findall(r'filename="([^"]+)"', text):
        if name.startswith("package://"):
            path = os.path.join(urdf_root, name[len("package://"):])
        else:
            path = os.path.normpath(os.path.join(base, name))
        if os.path.isfile(path) and path not in found:
            found.append(path)
    return found


@dataclass
class _BuiltShapes:
    """The meshes an env built in memory (``PyBulletEnv._built_meshes``), the
    label of the body being listed, and the generated files so far."""
    meshes: Dict[Tuple[int, int], BuiltMesh]
    files: Dict[str, GeneratedAsset]
    label: str = ""


def _shape_entries(body_id: int, link: int, client: int, files: Set[str],
                   built: _BuiltShapes) -> List[Dict[str, Any]]:
    entries = []
    shapes = p.getCollisionShapeData(body_id, link, physicsClientId=client)
    margin = float(
        p.getDynamicsInfo(body_id, link, physicsClientId=client)[11])
    for index, shape in enumerate(shapes):
        geometry = _GEOMETRY_NAMES.get(shape[2], str(shape[2]))
        entry: Dict[str, Any] = {
            "geometry": geometry,
            "dimensions": [float(v) for v in shape[3]],
            "local_position": [float(v) for v in shape[5]],
            "local_orientation": [float(v) for v in shape[6]],
            "collision_margin": margin,
        }
        filename = _decode(shape[4])
        mesh = built.meshes.get((body_id, link))
        if (shape[2] == p.GEOM_MESH and mesh is not None and len(shapes) == 1
                and filename in ("", "unknown_file")):
            # PyBullet reads back neither the vertices nor the triangles of
            # a mesh built in memory; the env that built it kept them.
            text = _obj_text(mesh)
            # Levels build the same body in other shapes. With the scene
            # loader every level's scene is kept, so a file is named by
            # its content and one level's mesh never replaces another's.
            tag = ("_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
                   if CFG.scene_manifest_loader else "")
            path = (f"assets/generated/{built.label}_link{link + 1}"
                    f"_shape{index}{tag}.obj")
            built.files[path] = GeneratedAsset(
                text, f"the mesh the deployment builds in memory "
                f"for {built.label}")
            entry["file"] = path
            entry["concave"] = mesh.concave
        elif filename:
            files.add(filename)
            entry["file"] = _relative_asset(filename) or os.path.basename(
                filename)
        entries.append(entry)
    return entries


def _visual_entries(visuals: List[Any],
                    files: Set[str]) -> List[Dict[str, Any]]:
    """A link's visual shapes, in the collision shapes' format plus colour."""
    entries = []
    for visual in visuals:
        entry: Dict[str, Any] = {
            "geometry": _GEOMETRY_NAMES.get(visual[2], str(visual[2])),
            "dimensions": [float(v) for v in visual[3]],
            "local_position": [float(v) for v in visual[5]],
            "local_orientation": [float(v) for v in visual[6]],
            "rgba": [float(v) for v in visual[7]],
        }
        filename = _decode(visual[4])
        if filename:
            files.add(filename)
            entry["file"] = _relative_asset(filename) or os.path.basename(
                filename)
        entries.append(entry)
    return entries


def _link_entry(body_id: int, link: int, name: str,
                visuals: Dict[int, List[Any]], client: int, files: Set[str],
                built: _BuiltShapes) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "index": link,
        "name": name,
        "shapes": _shape_entries(body_id, link, client, files, built),
    }
    colours = [[float(v) for v in visual[7]]
               for visual in visuals.get(link, [])]
    if colours:
        entry["visual_rgba"] = colours[0] if len(colours) == 1 else colours
    if not entry["shapes"] and visuals.get(link):
        entry["visual_shapes"] = _visual_entries(visuals[link], files)
    return entry


def _body_entry(body_id: int, client: int, object_name: Optional[str],
                files: Set[str], built: _BuiltShapes) -> Dict[str, Any]:
    base_link, body_name = p.getBodyInfo(body_id, physicsClientId=client)
    built.label = object_name or _decode(body_name) or f"body{body_id}"
    position, orientation = p.getBasePositionAndOrientation(
        body_id, physicsClientId=client)
    n_joints = p.getNumJoints(body_id, physicsClientId=client)
    visuals: Dict[int, List[Any]] = {}
    for visual in p.getVisualShapeData(body_id, physicsClientId=client):
        visuals.setdefault(visual[1], []).append(visual)
    links: List[Dict[str, Any]] = [
        _link_entry(body_id, -1, _decode(base_link), visuals, client, files,
                    built)
    ]
    asset = loaded_asset(client, body_id)
    joints: List[Dict[str, Any]] = []
    for joint in range(n_joints):
        info = p.getJointInfo(body_id, joint, physicsClientId=client)
        links.append(
            _link_entry(body_id, joint, _decode(info[12]), visuals, client,
                        files, built))
        file_limits = (float(info[8]), float(info[9]))
        # getJointInfo keeps reporting the limits the body was loaded with;
        # a deployment that set others in the engine recorded them.
        limits = engine_joint_limits(client, body_id, joint) or file_limits
        joint_entry: Dict[str, Any] = {
            "name": _decode(info[1]),
            "type": _JOINT_NAMES.get(info[2], str(info[2])),
            "child_link": _decode(info[12]),
            "parent_link_index": int(info[16]),
            "axis": [float(v) for v in info[13]],
            "lower_limit": limits[0],
            "upper_limit": limits[1],
            "parent_frame_position": [float(v) for v in info[14]],
            "parent_frame_orientation": [float(v) for v in info[15]],
        }
        if limits != file_limits and asset is not None:
            joint_entry["urdf_limits"] = list(file_limits)
        if is_hard_stop_joint(client, body_id, joint):
            joint_entry["hard_stop"] = True
        if object_name is None and info[2] != p.JOINT_FIXED:
            joint_entry["position"] = float(
                p.getJointState(body_id, joint, physicsClientId=client)[0])
        joints.append(joint_entry)
    entry: Dict[str, Any] = {
        "object": object_name,
        "body_name": _decode(body_name),
        "static": p.getDynamicsInfo(body_id, -1,
                                    physicsClientId=client)[0] == 0.0,
        "links": links,
        "joints": joints,
    }
    if asset is not None:
        asset_path, scale = asset
        source = utils.get_env_asset_path(asset_path)
        files.add(source)
        entry["urdf"] = _relative_asset(source)
        entry["urdf_scale"] = scale
    if object_name is None:
        entry["base_pose"] = {
            "position": [float(v) for v in position],
            "orientation": [float(v) for v in orientation],
        }
    return entry


def _offstage(position: Sequence[float], backdrop: List[Tuple[float, float,
                                                              float]]) -> bool:
    """Whether an unobserved body is a spare parked out of view or one of the
    backdrop walls the scene base builds itself."""
    if sum(v * v for v in position)**0.5 > _OUT_OF_VIEW_DISTANCE:
        return True
    return any(
        max(abs(a - b) for a, b in zip(position, center)) < 1e-6
        for center in backdrop)


def build_scene_manifest(
    env: PyBulletEnv, state: State
) -> Tuple[Dict[str, Any], Dict[str, Union[str, GeneratedAsset]]]:
    """Inspect ``env`` at ``state`` and return ``(manifest, assets)``.

    ``env`` is a deployment world (the real env class); ``state`` is the
    level's initial state, whose objects name the bodies. ``assets``
    maps ``assets/...`` paths under the sandbox's ``reference/`` to the
    files to copy there: the URDF and mesh files of every listed body
    and of the robot, and as :class:`GeneratedAsset` the meshes the env
    built in memory.
    """
    # pylint: disable=protected-access
    env._set_state(state)
    client = env._physics_client_id
    robot_id = env._pybullet_robot.robot_id
    names_by_body = {
        obj.id: obj.name
        for obj in env._objects if getattr(obj, "id", None) is not None
    }
    files: Set[str] = set()
    built = _BuiltShapes(dict(env._built_meshes), {})
    bodies: List[Dict[str, Any]] = []
    # The scene base builds the backdrop walls as the deployment does.
    backdrop = [center for center, _ in studio_visuals.wall_specs(type(env))]
    # In the order the deployment created them, which the scene loader
    # repeats. The engine solves contacts and motors body by body in that
    # order and stops short of the exact solution, so an arm next to an
    # object settles up to a centimetre elsewhere in a world built in
    # another order: enough to refuse a grasp that works (boil,
    # 2026-12-22). The engine lists its bodies in no fixed order; the ids
    # count up as they are created.
    for body_id in sorted(
            p.getBodyUniqueId(index, physicsClientId=client)
            for index in range(p.getNumBodies(physicsClientId=client))):
        if body_id == robot_id:
            continue
        object_name = names_by_body.get(body_id)
        position, _ = p.getBasePositionAndOrientation(body_id,
                                                      physicsClientId=client)
        if object_name is None and _offstage(position, backdrop):
            continue
        entry = _body_entry(body_id, client, object_name, files, built)
        # The ground plane is the scene base's own, like the backdrop. A
        # body without a collision shape is still seen: a ceiling that
        # marks a burst height, a target band, a pedestal post. A camera
        # would report it, so it is listed with its visual shapes.
        if object_name is None and entry["body_name"] == "plane":
            continue
        if not any(link["shapes"] for link in entry["links"]):
            if object_name is None and not any(
                    link.get("visual_shapes") for link in entry["links"]):
                continue
            entry["visual_only"] = True
        bodies.append(entry)
    robot_cls = type(env._pybullet_robot)
    robot_urdf = robot_cls.urdf_path()
    files.add(robot_urdf)
    manifest = {
        "legend": LEGEND,
        "robot": {
            "name":
            CFG.pybullet_robot,
            "urdf":
            _relative_asset(robot_urdf),
            "base_position": [
                float(v) for v in p.getBasePositionAndOrientation(
                    robot_id, physicsClientId=client)[0]
            ],
            "base_orientation": [
                float(v) for v in p.getBasePositionAndOrientation(
                    robot_id, physicsClientId=client)[1]
            ],
        },
        "objects": {
            obj.name: obj.type.name
            for obj in sorted(env._objects, key=lambda o: o.name)
        },
        "bodies": bodies,
    }
    assets: Dict[str, Union[str, GeneratedAsset]] = dict(built.files)
    pending = sorted(files)
    while pending:
        source = pending.pop()
        relative = _relative_asset(source)
        if relative is None or relative in assets:
            continue
        assets[relative] = os.path.abspath(source)
        if source.lower().endswith(".urdf"):
            pending.extend(referenced_files(source))
    return manifest, assets


def manifest_asset_files(manifest: Dict[str, Any]) -> Dict[str, str]:
    """``assets/...`` path -> source file for every URDF and mesh file a
    manifest names (the files a URDF names too), the generated meshes
    aside: what a stored manifest needs beside it to be loaded again."""
    root = _asset_root()
    names: Set[str] = set()
    if manifest["robot"].get("urdf"):
        names.add(manifest["robot"]["urdf"])
    for body in manifest["bodies"]:
        if body.get("urdf"):
            names.add(body["urdf"])
        for link in body["links"]:
            for shape in link["shapes"] + link.get("visual_shapes", []):
                if shape.get("file"):
                    names.add(shape["file"])
    assets: Dict[str, str] = {}
    pending = sorted(
        os.path.join(root, name[len("assets/"):]) for name in names
        if name.startswith("assets/")
        and not name.startswith("assets/generated/"))
    while pending:
        source = pending.pop()
        relative = _relative_asset(source)
        if relative is None or relative in assets:
            continue
        assets[relative] = os.path.abspath(source)
        if source.lower().endswith(".urdf"):
            pending.extend(referenced_files(source))
    return assets


def scene_manifest_text(manifest: Dict[str, Any]) -> str:
    """The manifest as the indented JSON the agent reads."""
    return json.dumps(manifest, indent=1, sort_keys=False) + "\n"


__all__ = [
    "GeneratedAsset", "build_scene_manifest", "manifest_asset_files",
    "referenced_files", "scene_manifest_text"
]
