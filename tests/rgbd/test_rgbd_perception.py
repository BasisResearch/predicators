"""Tests for a modelling arm's own perception on the camera channel."""
# pylint: disable=protected-access
import asyncio
import os
from types import SimpleNamespace
from typing import Any, Dict, List, cast

import numpy as np
import pytest

from predicators import utils
from predicators.approaches import create_approach
from predicators.envs import create_new_env
from predicators.ground_truth_models import get_gt_options
from predicators.observation_noise import ObservationNoise
from predicators.rgbd import rgbd_tools, true_scene
from predicators.rgbd.channel import RGBDChannel, check_supported, \
    tracked_state, tracked_type
from predicators.rgbd.perception import Frame, Perception, PerceptionError, \
    PoseTracks
from predicators.run.continual import ContinualRun
from predicators.run.level_players import create_level_player
from predicators.structs import Dataset, Object, State, Type
from tests.approaches.test_agent_continual_approach import _bare_arm_flags
from tests.approaches.test_agent_continual_direct_approach import _call, \
    _config, _result
from tests.rgbd.test_rgbd_observation import _SMALL, _box_surface

_PERCEPTION = {
    **_SMALL,
    "continual_rgbd_perception": True,
    "continual_rgbd_frame_stride": 1,
    "scene_manifest_loader": False,
}
_POSE = {"x": 0.1, "y": 0.2, "z": 0.3, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
_FRAME = Frame([], {"a": 2}, {"x": 0.0}, {"a": "widget"})

# Fits a box to each object and follows it; the object's own z axis is its
# longest one.
TRACKER = '''
FEATURES = {"domino": ["height"]}

def track(views, mask_ids, robot, previous):
    out = {}
    for name, mask_id in mask_ids.items():
        points = rgbd_tools.object_points(views, mask_id)
        if previous is None:
            box = rgbd_tools.fit_box(points)
            upright = rgbd_tools.BoxFit(
                np.zeros(3), np.eye(3), np.sort(box.size)[[1, 0, 2]], 0.0, 0)
            box = rgbd_tools.align_box(box, upright)
        else:
            box = rgbd_tools.track_box(points, rgbd_tools.box_at(
                previous[name], (0.07, 0.015, 0.15)))
        out[name] = {**rgbd_tools.box_pose(box), "height": 0.15}
    return out
'''
# The bodies that tracker sees, on a table under them.
SCENE = '''
import pybullet as p

class Scene(SceneBase):
    AGENT_PARAM_SPECS = [ParamSpec("domino_mass", 0.1, lo=0.03, hi=0.3)]
    RESIDUAL_FEATURES = {"domino": ["x", "y", "z"]}

    @classmethod
    def initialize_pybullet(cls, using_gui):
        client, robot, bodies = super().initialize_pybullet(using_gui)

        def box(mass, half, position):
            shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half,
                                           physicsClientId=client)
            return p.createMultiBody(mass, shape, -1, position,
                                     physicsClientId=client)

        box(0.0, [0.5, 0.75, 0.02], [0.75, 1.35, 0.38])
        for k, name in enumerate(NAMES):
            bodies[name] = box(0.1, [0.035, 0.0075, 0.075],
                               [0.1 * k, 3.0, 2.0])
        return client, robot, bodies

    def _domain_specific_step(self):
        pass

RESIDUAL_ENV = Scene
'''

FALLEN = '''
LEARNED_PREDICATES = [
    Predicate("Fallen", [domino_type], lambda s, o: s.get(o[0], "z") < 0.44)
]
'''


def _python(approach: Any, code: str) -> str:
    """All that ``run_python`` returns for ``code``."""
    tool = next(t for t in approach._tool_context.extra_mcp_tools
                if t.name == "run_python")
    result = asyncio.run(tool.handler({"code": code}))
    return "\n".join(part["text"] for part in result["content"])


def test_perception_file_is_checked() -> None:
    """A file the harness cannot use is refused with the reason."""
    good = ("def track(views, mask_ids, robot, previous):\n"
            f"    return {{'a': {_POSE}}}")
    perception = Perception(good, ["widget"])
    assert perception.poses(_FRAME, None)["a"] == {**_POSE, "is_held": 0.0}
    for code, reason in (("x = (", "SyntaxError"), ("x = 1", "no function"),
                         (good + "\nFEATURES = {'gadget': ['a']}", "gadget"),
                         (good + "\nFEATURES = {'widget': ['yaw']}", "yaw"),
                         (good + "\nFEATURES = {'widget': 'level'}", "list")):
        with pytest.raises(PerceptionError, match=reason):
            Perception(code, ["widget"])
    for body, reason in (("{}", "no pose for a"), ("{'b': {}}", "'b'"),
                         ("None", "no dictionary"),
                         ("{'a': {'x': 1}}", "lacks"), ("1 / 0", "Zero")):
        code = "def track(views, mask_ids, robot, previous):\n    return "
        with pytest.raises(PerceptionError, match=reason):
            Perception(code + body, ["widget"]).poses(_FRAME, None)


def test_own_features_reach_the_state() -> None:
    """The agent's own features are required and typed."""
    code = ("FEATURES = {'widget': ['level']}\n"
            "def track(views, mask_ids, robot, previous):\n"
            f"    return {{'a': {{**{_POSE}, 'level': 0.7}}}}")
    perception = Perception(code, ["widget"])
    assert perception.poses(_FRAME, None)["a"]["level"] == 0.7
    typ = tracked_type(Type("widget", ["mask_id"]),
                       perception.features["widget"])
    assert "level" in typ.feature_names and "yaw" in typ.angular_features
    lacking = Perception(code.replace("'level': 0.7", ""), ["widget"])
    with pytest.raises(PerceptionError, match="level"):
        lacking.poses(_FRAME, None)


def test_a_failed_frame_keeps_the_features_before_it() -> None:
    """A failure on one frame is counted and does not stop the episode."""
    code = ("def track(views, mask_ids, robot, previous):\n"
            "    if robot['x'] == 1: raise ValueError('hidden')\n"
            f"    return {{'a': {{**{_POSE}, 'x': robot['x']}}}}")
    tracks = PoseTracks(Perception(code, ["widget"]))
    xs = [
        tracks.poses(0, 0, step,
                     lambda k: _FRAME._replace(robot={"x": k}))["a"]["x"]
        for step in range(3)
    ]
    assert xs == [0.0, 0.0, 2.0]
    assert tracks.failures == 1 and "step 1" in tracks.last_failure


def test_track_box_follows_a_fast_fall() -> None:
    """The box keeps its size and the names of its axes through a fall that
    turns it by half a radian a frame."""
    size = np.array([0.07, 0.015, 0.15])
    center = np.array([0.7, 1.3, 0.5])
    box = rgbd_tools.BoxFit(center, np.eye(3), size, 0.0, 0)
    for tilt in (0.0, 0.5, 1.0, 1.5, 1.5):
        rotation = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)],
                             [0, np.sin(tilt), np.cos(tilt)]])
        found = rgbd_tools.track_box(_box_surface(rotation, center, size), box)
        assert found is not None
        box = found
        assert np.allclose(box.center, center, atol=2e-3)
        assert np.allclose(box.rotation, rotation, atol=0.05)
    again = rgbd_tools.box_at(rgbd_tools.box_pose(box), size)
    assert np.allclose(again.rotation, box.rotation)


def test_supported_settings(tmp_path: Any) -> None:
    """EMPIRIC needs its own perception, a frame of every step and no scene
    files; the Direct agent has no model to track poses for."""
    arm = "agent_continual_from_assets"
    _config(tmp_path, **_PERCEPTION)
    check_supported(arm, [])
    assert ObservationNoise.from_cfg().enabled
    with pytest.raises(ValueError, match="continual_rgbd_perception"):
        check_supported("agent_continual_direct", [])
    for flag, value in (("continual_rgbd_frame_stride",
                         5), ("scene_manifest_loader", True),
                        ("continual_rgbd_perception", False)):
        utils.update_config({flag: value})
        with pytest.raises(ValueError):
            check_supported(arm, [])
        utils.update_config({flag: _PERCEPTION[flag]})


def _domino(tmp_path: Any) -> Any:
    flags = _bare_arm_flags("agent_continual_from_assets")
    flags.update({
        "env": "pybullet_domino",
        "approach": "agent_continual_from_assets",
        "skill_library": "general",
        "domino_use_domino_blocks_as_target": True,
        "agent_sim_learn_kept_predicates_names": [],
        "agent_sim_learn_declared_params_only": False,
        "continual_uncertainty_decisions": True,
        "code_sim_learning_prior_spans_bounds": True,
        "continual_raw_control_disallowed": "off",
        "continual_render": False,
        "continual_make_video": False,
        "continual_provide_scene_package": False,
        **_PERCEPTION,
        "continual_rgbd_width": 640,
        "continual_rgbd_height": 480,
    })
    _config(tmp_path, **flags)
    return create_new_env("pybullet_domino", do_cache=False, use_gui=False)


def test_translation_between_tracked_and_true_states(tmp_path: Any) -> None:
    """A goal and the win rule read a tracked state as the true one, whatever
    frame the agent chose on each object."""
    env = _domino(tmp_path)
    task = env.get_train_tasks()[0].task
    true_state = env.reset("train", 0)
    view = RGBDChannel(env).view(true_state)
    dominoes = [o for o in true_state if o.type.name == "domino"]
    # The agent's frames: off the true ones by a shift and a quarter turn.
    poses = {
        o.name: {
            **{f: float(true_state.get(o, f))
               for f in ("x", "y", "z")}, "roll": 0.0,
            "pitch": 0.0,
            "yaw": float(true_state.get(o, "yaw")) + np.pi / 2,
            "is_held": 0.0
        }
        for o in dominoes
    }
    tracked = tracked_state(view, poses, {})
    true_scene.clear_true_scenes()
    true_scene.set_true_scene(0, true_state, tracked)
    scene = true_scene._SCENES[0]
    back = scene.to_true(tracked)
    for obj in dominoes:
        assert np.allclose(back[obj], true_state[obj], atol=1e-4)
    # Topple every domino in the true state and see it through the agent's.
    fallen = true_state.copy()
    for obj in dominoes:
        fallen.set(obj, "roll", np.pi / 2)
    seen = scene.to_tracked(fallen)
    own = true_scene.tracked_task(task, tracked, 0)
    assert task.goal_holds(fallen) and not task.goal_holds(true_state)
    assert own.goal_holds(seen) and not own.goal_holds(tracked)
    assert own.evaluator is not None and own.evaluator.terminated(seen)
    # Nothing the agent holds carries a true value.
    assert {str(a) for a in own.goal} == {str(a) for a in task.goal}
    for obj in own.init:
        assert obj.type.name == "robot" or "r" not in obj.type.feature_names


def test_empiric_agent_models_from_frames(tmp_path: Any) -> None:
    """A scripted agent writes its perception and its scene; its states then
    hold tracked poses, and a rehearsal runs in its scene."""
    env = _domino(tmp_path)
    approach: Any = create_approach("agent_continual_from_assets",
                                    env.predicates,
                                    get_gt_options(env.get_name()), env.types,
                                    env.action_space,
                                    [t.task for t in env.get_train_tasks()])
    messages: List[str] = []

    def fake_query(message: str, **_kwargs: Any) -> List[Dict[str, Any]]:
        messages.append(message)
        sandbox = approach._tool_context.sandbox_dir
        reference = os.path.join(sandbox, "reference")
        assert os.path.isfile(os.path.join(reference, "rgbd_tools.py"))
        assert not os.path.exists(os.path.join(reference, "scene"))
        assert not os.path.exists(os.path.join(reference, "assets"))
        path = os.path.join(sandbox, "perception.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write("x = 1")
        assert "no function `track`" in _python(approach, "print(1)")
        with open(path, "w", encoding="utf-8") as f:
            f.write(TRACKER)
        assert "is in use" in _python(approach, "print(1)")
        init = approach._train_tasks[0].init
        names = [o.name for o in init if o.type.name == "domino"]
        for obj in init:
            if obj.type.name == "domino":
                assert init.get(obj, "height") == 0.15
        with open(os.path.join(sandbox, "simulator.py"), "w",
                  encoding="utf-8") as f:
            f.write(SCENE.replace("NAMES", repr(names)))
        out = _python(
            approach, "sim.reset(current=True)\n"
            "print(sim.run('Wait(robot:robot)[3]'))")
        assert "Goal reached: False" in out, out
        _call(approach, "skills_execute_plan", plan="Wait(robot:robot)[3]")
        states = approach._online_trajectories[0].states
        assert len(states) == 4
        assert all("yaw" in o.type.feature_names for o in states[-1]
                   if o.type.name == "domino")
        # An unmet outcome says that the agent's own tracks judged it.
        with open(os.path.join(sandbox, "predicates.py"),
                  "w",
                  encoding="utf-8") as f:
            f.write(FALLEN)
        assert "Fallen" in _python(approach, "print(sim.predicates())")
        out = _call(approach,
                    "skills_execute_plan",
                    plan="Wait(robot:robot)[2] -> "
                    f"{{Fallen({names[0]}:domino)}}")
        assert "DIVERGENCE" in out and "judged on your own tracks" in out, out
        _call(approach, "give_up", note="enough")
        return _result()

    approach._query_agent_sync = fake_query
    approach.prepare_for_continual(Dataset([]))
    run = ContinualRun(env, approach, create_level_player(env, approach))
    assert run.run().end_reason == "agent_ended"
    assert "domino: [mask_id]" in messages[0] or "mask_id" in messages[0]
    prompt = approach._play_system_prompt()
    assert "./perception.py" in prompt and "manifest" not in prompt
    assert "You choose which features to use" in prompt
    assert "they can be wrong" in prompt
    assert "switch states and the robot's own state are exact" not in prompt


def test_noise_text_with_and_without_cameras() -> None:
    """Only an agent that tracks from images reads that its switch states are
    its own reading."""
    utils.reset_config({"continual_obs_noise_position": 0.01})
    text = ObservationNoise.from_cfg().describe()
    assert "switch states and the robot's own state are exact" in text
    assert "perception.py" not in text
    utils.reset_config({
        "continual_rgbd_observation": True,
        "continual_rgbd_perception": True
    })
    text = ObservationNoise.from_cfg().describe()
    assert "sigma 0.002 m" in text and "sigma 0.02 rad" in text
    assert "they can be wrong" in text
    assert "The robot's own state is exact" in text
    # The Direct agent tracks nothing, so no error is assumed for it.
    utils.reset_config({"continual_rgbd_observation": True})
    assert not ObservationNoise.from_cfg().enabled


def test_memory_redraws_start_from_the_tracks() -> None:
    """With cameras, the re-draws behind the memory note perturb what the
    agent's perception tracks, never the simulator's true states."""
    thing = Type("thing", ["x"])
    obj = Object("thing0", thing)
    true = [State({obj: np.array([float(k)])}) for k in range(3)]
    tracked = [State({obj: np.array([10.0 + k])}) for k in range(3)]
    fed: List[float] = []

    class _Tracker:
        failed = False
        latent = {"count": 1}

        def attach(self, state: State, action: Any) -> None:
            """Keep what the tracker was fed."""
            del action
            fed.append(state.get(obj, "x"))

    run = SimpleNamespace(
        _approach=SimpleNamespace(model_state_revision=lambda: 1,
                                  make_latent_tracker=_Tracker),
        _noise=SimpleNamespace(perturb=lambda state, rng, first: state.copy()),
        _level_episodes=[{
            "episode": 0,
            "states": true,
            "actions": [None, None]
        }],
        _require_level=lambda:
        (SimpleNamespace(observation=lambda: true[-1], num_steps=2),
         SimpleNamespace(index=0)),
        _observed=lambda state, level, episode, step: tracked[step],
        _execution_frame=lambda frame: State(frame.data, latent={"count": 1}),
        _episode_index=lambda: 0,
        _redraw_tracker_key=None,
        _rgbd=object())
    utils.reset_config({"seed": 0})
    ContinualRun.memory_noise_note(cast(Any, run), 1)
    assert fed == [10.0, 11.0, 12.0]
    fed.clear()
    run._rgbd, run._redraw_tracker_key = None, None
    ContinualRun.memory_noise_note(cast(Any, run), 1)
    assert fed == [0.0, 1.0, 2.0]
