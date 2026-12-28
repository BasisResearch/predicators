"""Tests for the facts a win rule reads that no pose gives."""
from typing import Any, Dict

import pytest

from predicators.envs import create_new_env
from predicators.rgbd import rule_facts, true_scene
from predicators.rgbd.channel import RGBDChannel, tracked_state
from predicators.rgbd.perception import Perception, PerceptionError
from predicators.structs import State
from tests.approaches.test_agent_continual_direct_approach import _config
from tests.rgbd.test_rgbd_perception import _PERCEPTION

_TRACK = "def track(views, mask_ids, robot, previous):\n    return {}\n"
_FLAGS: Dict[str, Dict[str, Any]] = {
    "pybullet_balloons": {},
    "pybullet_boil": {
        "partially_observable": True,
        "boil_goal": "simple",
        "boil_num_jugs_train": [1],
        "boil_num_burner_train": [1],
        "boil_vary_jug_height": True,
        "boil_jug_breaks_on_fall": True,
        "boil_spill_loses_level": True,
    },
    "pybullet_fan": {
        "fan_exposed_transfer": True,
    },
}


def _env(name: str, tmp_path: Any) -> Any:
    _config(tmp_path, env=name, **_PERCEPTION, **_FLAGS[name])
    return create_new_env(name, do_cache=False, use_gui=False)


def _tracked(env: Any, state: State, values: Dict[str, float]) -> State:
    """``state`` as an arm that tracks it well holds it: its own facts are
    ``values`` by name, 0 when unnamed."""
    facts = rule_facts.facts_of(env.types)
    poses = {}
    for obj in state:
        if obj.type.name == "robot":
            continue
        names = obj.type.feature_names
        pose = {
            f: float(state.get(obj, f)) if f in names else 0.0
            for f in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        if "rot" in names:
            pose["yaw"] = float(state.get(obj, "rot"))
        own = facts.get(obj.type.name, {})
        poses[obj.name] = {
            **pose, "is_held": 0.0,
            **{name: values.get(name, 0.0)
               for name in own}
        }
    own_names = {typ: tuple(named) for typ, named in facts.items()}
    return tracked_state(RGBDChannel(env).view(state), poses, own_names)


@pytest.mark.parametrize("name,good,bad", [
    ("pybullet_boil", {
        "filled": 1.0,
        "boiled": 1.0
    }, [{
        "filled": 1.0
    }, {
        "boiled": 1.0
    }, {
        "filled": 1.0,
        "boiled": 1.0,
        "is_on": 1.0
    }, {
        "filled": 1.0,
        "boiled": 1.0,
        "spilled": 1.0
    }]),
])
def test_goal_follows_the_facts(name: str, good: Dict[str, float], bad: Any,
                                tmp_path: Any) -> None:
    """A goal on a model state holds exactly when the model's facts say so."""
    env = _env(name, tmp_path)
    task = env.get_train_tasks()[0].task
    state = env.reset("train", 0)
    start = _tracked(env, state, {})
    true_scene.clear_true_scenes()
    true_scene.set_true_scene(0, state, start)
    own = true_scene.tracked_task(task, start, 0)
    assert not own.goal_holds(start)
    assert own.goal_holds(_tracked(env, state, good))
    for values in bad:
        assert not own.goal_holds(_tracked(env, state, values)), values


@pytest.mark.parametrize("name,losing", [
    ("pybullet_boil", "broken"),
    ("pybullet_boil", "spilled"),
    ("pybullet_balloons", "popped"),
])
def test_losing_rule_follows_the_facts(name: str, losing: str,
                                       tmp_path: Any) -> None:
    """A fact that loses the level ends a rehearsal."""
    env = _env(name, tmp_path)
    task = env.get_train_tasks()[0].task
    state = env.reset("train", 0)
    start = _tracked(env, state, {})
    true_scene.clear_true_scenes()
    true_scene.set_true_scene(0, state, start)
    own = true_scene.tracked_task(task, start, 0)
    assert own.evaluator is not None
    assert not own.evaluator.terminated_trajectory([start])
    lost = _tracked(env, state, {losing: 1.0})
    assert own.evaluator.terminated_trajectory([start, lost])


def test_fan_goal_needs_the_fans_off(tmp_path: Any) -> None:
    """The fan's own fact reaches the goal's FanOff atoms."""
    env = _env("pybullet_fan", tmp_path)
    task = env.get_train_tasks()[0].task
    state = env.reset("train", 0)
    start = _tracked(env, state, {})
    true_scene.clear_true_scenes()
    true_scene.set_true_scene(0, state, start)
    on = _tracked(env, state, {"is_on": 1.0})
    atoms = [
        a for a in true_scene.tracked_task(task, start, 0).goal
        if a.predicate.name == "FanOff"
    ]
    assert atoms
    assert all(a.holds(start) and not a.holds(on) for a in atoms)


def test_perception_must_name_the_facts(tmp_path: Any) -> None:
    """A file that leaves a fact out is refused with its name; a domain whose
    goal reads poses alone asks for none."""
    env = _env("pybullet_balloons", tmp_path)
    facts = rule_facts.facts_of(env.types)
    text = rule_facts.describe(facts)
    assert "`popped`" in text and "`speed`" in text
    names = [t.name for t in env.types]
    with pytest.raises(PerceptionError, match="balloon.popped, box.speed"):
        Perception(_TRACK, names, facts=facts)
    Perception("FEATURES = {'balloon': ['popped'], 'box': ['speed']}\n" +
               _TRACK,
               names,
               facts=facts)
    _config(tmp_path, env="pybullet_domino", **_PERCEPTION)
    assert not rule_facts.facts_of(env.types)
