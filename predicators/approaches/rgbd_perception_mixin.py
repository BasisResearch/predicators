"""A modelling arm's own perception under ``continual_rgbd_perception``.

The arm's states come from the agent's ``./perception.py``
(``predicators/rgbd/perception.py``). This mixin takes each new version
of the file into use: it checks it on the frame that opened the episode,
then has every recorded frame read again, so the recordings, the tasks,
the scene's types and the fit all follow the file.
"""
from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from predicators.agent_sdk.tools.sandbox_guard import model_file_import_refusal
from predicators.observation_noise import EXACT_TYPES, fixed_objects
from predicators.rgbd import rule_facts
from predicators.rgbd.channel import tracked_types
from predicators.rgbd.perception import PERCEPTION_FILE, Perception, \
    PerceptionError, PoseTracks
from predicators.rgbd.scene_check import check_scene
from predicators.rgbd.true_scene import skills_on_tracked_states
from predicators.settings import CFG
from predicators.structs import ParameterizedOption, Predicate, Type

if TYPE_CHECKING:  # pragma: no cover
    from predicators.approaches.agent_continual_approach import \
        AgentContinualApproach as _Base
else:
    _Base = object

# How many entries a line of the status names.
_NAMED = 6


def _history_status(tracks: PoseTracks) -> str:
    """Which objects were out of sight, and which values come from the actions
    and not from the images."""
    status = ""
    if tracks.unseen:
        listed = ", ".join(f"{name} on {count} frames"
                           for name, count in sorted(tracks.unseen.items()))
        status += (f" Out of sight (`is_seen` 0): {listed}; the fit leaves "
                   "their values there out.")
    if tracks.from_actions:
        most = sorted(tracks.from_actions.items(),
                      key=lambda item: (-item[1][0], item[0]))
        listed = "; ".join(f"{name} on {count} frames, first at {first}"
                           for name, (count, first) in most[:_NAMED])
        if len(most) > _NAMED:
            listed += f"; and {len(most) - _NAMED} more"
        status += (" WARNING: without the actions, `track` gives other values "
                   f"for objects in view: {listed}. These values come from "
                   "what the robot was told, not from the images; check them "
                   "against the frames.")
    if tracks.blind_failures:
        status += (" WARNING: without the actions, `track` failed on "
                   f"{tracks.blind_failures} frames, so its values there "
                   "could not be checked.")
    return status


class RGBDPerceptionMixin(_Base):
    """Tracks objects with the agent's own code."""

    # The object types of the level's state, before any tracking.
    _named_types: Set[Type]
    _object_tracks: Optional[PoseTracks] = None
    # The file version looked at last, in use or not.
    _perception_seen: str = ""
    _perception_problem: str = ""
    # The simulator that the code just run used, if it used one.
    _probed_model: Any = None
    # The level and the files of the scene checked last, and per level what
    # the last check found.
    _checked_scene: Tuple[Any, ...] = ()
    _scene_findings: Dict[int, Tuple[Any, ...]]

    def __init__(self, initial_predicates: Set[Predicate],
                 initial_options: Set[ParameterizedOption], types: Set[Type],
                 *args: Any, **kwargs: Any) -> None:
        self._named_types = set(types)
        self._scene_findings = {}
        if CFG.continual_rgbd_perception:
            types = tracked_types(types, {})
        super().__init__(initial_predicates, initial_options, types, *args,
                         **kwargs)

    def _on_tracked_types_changed(self) -> None:
        """The features of the tracked states are others now."""
        raise NotImplementedError

    def object_tracks(self) -> Optional[PoseTracks]:
        return self._object_tracks

    def _agent_types(self) -> Set[Type]:
        if CFG.continual_rgbd_perception:
            return self._types
        return super()._agent_types()

    def _skills_for_model(
            self,
            options: Set[ParameterizedOption]) -> Set[ParameterizedOption]:
        if not CFG.continual_rgbd_perception:
            return super()._skills_for_model(options)
        return skills_on_tracked_states(options,
                                        lambda: self._continual_level or 0)

    # -- Taking a file into use ---------------------------------------------

    def _begin_level(self, session: Any) -> None:
        super()._begin_level(session)
        self._adopt_perception(session)

    def _adopt_perception(self, session: Any) -> bool:
        """Take the current ``./perception.py`` into use when it is new and
        works on the episode's first frame; whether it did."""
        if not CFG.continual_rgbd_perception:
            return False
        path = os.path.join(self._resolve_synthesis_paths().base,
                            PERCEPTION_FILE)
        if not os.path.isfile(path):
            return False
        with open(path, encoding="utf-8") as f:
            code = f.read()
        digest = hashlib.sha256(code.encode()).hexdigest()
        if digest == self._perception_seen:
            return False
        self._perception_seen = digest
        try:
            refusal = model_file_import_refusal(code)
            if refusal is not None:
                raise PerceptionError(f"sandbox guard: {refusal}")
            names = {
                typ.name
                for typ in self._named_types if typ.name not in EXACT_TYPES
            } | set(fixed_objects())
            perception = Perception(code, names, path,
                                    rule_facts.facts_of(self._named_types))
            perception.poses(session.opening_frame(), None)
        except PerceptionError as e:
            self._perception_problem = str(e)
            logging.info("[rgbd] %s not taken into use: %s", PERCEPTION_FILE,
                         e)
            return False
        self._perception_problem = ""
        self._object_tracks = PoseTracks(perception)
        types = tracked_types(self._named_types, perception.features)
        if types != self._types:
            self._types = types
            self._on_tracked_types_changed()
        self._read_recordings_again(session)
        logging.info("[rgbd] %s %s in use", PERCEPTION_FILE, digest[:8])
        return True

    def _read_recordings_again(self, session: Any) -> None:
        """Rebuild what the arm holds from the camera frames."""
        session.forget_views()
        # The model and its fit were made for the states of the old file.
        self._residual_env_key = None
        self._probe_model_cache().clear()
        self._probe_fit_state().pop("digest", None)
        self._tool_context.live_rehearsals.clear()
        self._workbench.fingerprint = ()
        self._online_trajectories.clear()
        tasks = self._train_tasks
        super()._begin_level(session)
        # The agent's namespace holds this list.
        tasks[:] = self._train_tasks
        self._train_tasks = tasks
        self._refresh_arm_data(session)
        self._export_sandbox_data()

    def _scene_check(self, session: Any) -> List[Dict[str, Any]]:
        """Compare a new version of the agent's scene with the frame that
        opened the episode (``continual_rgbd_scene_check``).

        Returns what to add to the tool's result: nothing for a scene
        that was checked before, or one whose differences are the same
        as before.
        """
        model, tracks = self._probed_model, self._object_tracks
        scope = self._tool_context.probe_validation_env_scope
        path = os.path.join(self._tool_context.sandbox_dir or "",
                            "simulator.py")
        if not CFG.continual_rgbd_scene_check or model is None or \
                tracks is None or scope is None or not os.path.isfile(path):
            return []
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        level = session.level_index
        version = (level, digest, tracks.perception.digest)
        if version == self._checked_scene:
            return []
        self._checked_scene = version
        frame = session.opening_frame()
        opening = session.episode_prefix()[0][0]
        try:
            with scope():
                world = model.sim_env
                world._set_state(opening.copy())  # pylint: disable=protected-access
                check = check_scene(frame.views, frame.mask_ids, world)
        except Exception as e:  # pylint: disable=broad-except
            # The agent's own scene code runs here; `sim` reports its errors.
            logging.warning("[rgbd] scene check failed: %s", e)
            return []
        logging.info("[rgbd] level %d, scene %s: %s", level + 1, digest[:8],
                     check.text())
        findings = check.signature()
        if self._scene_findings.get(level) == findings:
            return []
        self._scene_findings[level] = findings
        told: List[Dict[str, Any]] = [{"type": "text", "text": check.text()}]
        return told + ([check.block()] if check.differences else [])

    # -- What the agent is told ----------------------------------------------

    def _rule_facts_text(self) -> str:
        """The facts beside poses that the win rule reads; "" for none."""
        if not CFG.continual_rgbd_perception:
            return ""
        return rule_facts.describe(rule_facts.facts_of(self._named_types))

    def _perception_status(self) -> str:
        """Which version of the file is in use, and what went wrong."""
        tracks = self._object_tracks
        if tracks is None:
            status = (f"`./{PERCEPTION_FILE}` is not in use yet, so the "
                      "states hold mask ids only and `sim` has nothing to "
                      "start from.")
        else:
            status = (f"`./{PERCEPTION_FILE}` "
                      f"{tracks.perception.digest[:8]} is in use.")
            if tracks.failures:
                status += (f" It failed on {tracks.failures} frames, last at "
                           f"{tracks.last_failure}; the features of the "
                           "frame before stand there.")
            status += _history_status(tracks)
        if self._perception_problem:
            status += (" The file as it is now was refused: "
                       f"{self._perception_problem}.")
        return status

    def _model_status(self, session: Any) -> str:
        status = super()._model_status(session)
        if not CFG.continual_rgbd_perception:
            return status
        return f"{status}\nPerception: {self._perception_status()}"

    def _round_extra_tools(self, session: Any) -> List[Any]:
        tools = super()._round_extra_tools(session)
        if not CFG.continual_rgbd_perception:
            return tools
        ctx = self._tool_context
        model_provider = ctx.probe_option_model_provider
        gate = ctx.skill_gate
        assert model_provider is not None

        def probe_model() -> Any:
            self._adopt_perception(session)
            if self._object_tracks is None:
                raise RuntimeError("run_python probe: " +
                                   self._perception_status())
            self._probed_model = model_provider()
            return self._probed_model

        def skill_gate() -> Optional[str]:
            self._adopt_perception(session)
            return None if gate is None else gate()

        ctx.probe_option_model_provider = probe_model
        ctx.skill_gate = skill_gate
        return [self._reads_perception(tool, session) for tool in tools]

    def _reads_perception(self, tool: Any, session: Any) -> Any:
        """``tool``, run on the current perception file and followed by a line
        when the file's status changed."""

        async def handler(args: Dict[str, Any]) -> Dict[str, Any]:
            before = self._perception_status()
            self._adopt_perception(session)
            self._probed_model = None
            result = await tool.handler(args)
            checked = self._scene_check(session)
            # The code just run may have written the file.
            self._adopt_perception(session)
            after = self._perception_status()
            if after != before:
                result = dict(result)
                result["content"] = list(result.get(
                    "content", [])) + [{
                        "type": "text",
                        "text": f"[perception] {after}"
                    }]
            if checked:
                result = dict(result)
                result["content"] = list(result.get("content", [])) + checked
            return result

        return replace(tool, handler=handler)
