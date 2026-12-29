"""EMPIRIC from assets: the agent builds the simulator from the scene base, the
manifest and the asset files."""
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Set, Tuple

import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.approaches import create_approach
from predicators.code_sim_learning.fit_space import ParamSpec
from predicators.code_sim_learning.parameter_belief import ParameterBelief
from predicators.code_sim_learning.scene_base import SceneBase, \
    scene_base_class
from predicators.code_sim_learning.scene_manifest import build_scene_manifest
from predicators.code_sim_learning.utils import stamp_physical_spec_scales
from predicators.envs import create_new_env
from predicators.envs.pybullet_env import PyBulletEnv
from predicators.ground_truth_models import get_gt_options
from predicators.observation_belief import POSE_FEATURES
from predicators.pybullet_helpers import studio_visuals
from predicators.run.continual import ContinualRun
from predicators.run.level_players import create_level_player
from predicators.structs import Dataset, Object, State, Type
from tests.approaches.test_agent_continual_approach import _bare_arm_flags, \
    _call, _config, _result, _shared_benchmark_flags

# pylint: disable=protected-access

# EMPIRIC from assets has no domain twin: the agent's model starts from the
# generic PyBulletEnv, a domain-agnostic SceneBase, the scene manifest and
# the asset files. These flags make the benchmark's EMPIRIC run a
# from-assets run.
FROM_ASSETS_FLAGS = {
    "agent_sim_learn_declared_params_only": False,
    "continual_uncertainty_decisions": True,
    "code_sim_learning_prior_spans_bounds": True,
}
# The agent's simulator for the Boil training scene, written the way the
# prompt describes: a SceneBase subclass whose initialize_pybullet loads
# every body of the manifest under its observed name.
SCENE_SOURCE = '''
import json
import os
import pybullet as p

MANIFEST = json.load(open(os.path.join(os.path.dirname(SceneBase.asset(
    "urdf/table.urdf")), "..", "..", "scene", "scene_manifest.json")))


def _load(cls, client, body):
    if body.get("urdf"):
        return p.loadURDF(cls.asset(body["urdf"][len("assets/"):]),
                          useFixedBase=body["static"],
                          globalScaling=body["urdf_scale"],
                          physicsClientId=client)
    shape = body["links"][0]["shapes"][0]
    half = [d / 2 for d in shape["dimensions"]]
    collision = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=half,
        collisionFramePosition=shape["local_position"],
        physicsClientId=client)
    visual = p.createVisualShape(
        p.GEOM_BOX, halfExtents=half,
        visualFramePosition=shape["local_position"],
        rgbaColor=body["links"][0].get("visual_rgba", [0.5, 0.5, 0.5, 1]),
        physicsClientId=client)
    return p.createMultiBody(0.0 if body["static"] else 0.5, collision,
                             visual, physicsClientId=client)


class BoilScene(SceneBase):
    AGENT_PARAM_SPECS = [ParamSpec("heat_rate", 0.01, lo=0.0, hi=0.1),
                         ParamSpec("jug_spinning_friction", 0.005, lo=0.0,
                                   hi=0.05)]
    RESIDUAL_FEATURES = {"jug": ["water_volume"]}
    MODEL_STATE_INIT = {"ticks": 0}

    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        model_state["ticks"] += 1

    @classmethod
    def initialize_pybullet(cls, using_gui):
        client, robot, bodies = super().initialize_pybullet(using_gui)
        for body in MANIFEST["bodies"]:
            body_id = _load(cls, client, body)
            if body["object"] is None:
                pose = body["base_pose"]
                p.resetBasePositionAndOrientation(
                    body_id, pose["position"], pose["orientation"],
                    physicsClientId=client)
            else:
                bodies[body["object"]] = body_id
        for name in MANIFEST["objects"]:
            bodies.setdefault(name, None)
        return client, robot, bodies

    def _domain_specific_step(self):
        for obj in self._objects:
            if obj.type.name == "jug":
                key = (obj.name, "water_volume")
                self._feature_store[key] += self.agent_param("heat_rate")


RESIDUAL_ENV = BoilScene
'''


@pytest.fixture(autouse=True)
def _dispose_test_physics_clients(monkeypatch: Any) -> Iterator[None]:
    """Release every world a case opened."""
    # pylint: disable=import-outside-toplevel
    from predicators.ground_truth_models.skill_factories.base import \
        clear_shared_simulator_cache
    owned: Set[int] = set()
    original = p.connect

    def connect(*args: Any, **kwargs: Any) -> int:
        client = original(*args, **kwargs)
        if client >= 0:
            owned.add(client)
        return client

    monkeypatch.setattr(p, "connect", connect)
    try:
        yield
    finally:
        clear_shared_simulator_cache()
        for client in owned:
            if p.isConnected(client):
                p.disconnect(client)


def _benchmark_flags(env_name: str) -> Dict[str, Any]:
    """The benchmark's flags on ``env_name`` for a model arm that must have a
    model on a test level."""
    flags = _shared_benchmark_flags(env_name)
    # The scripted sessions step raw actions further than the robot moves
    # in one step and end with give_up on a training level, so the two
    # shared rules that refuse those are off unless a test turns them on.
    flags.update(continual_require_model_on_test=True,
                 continual_raw_step_limit=False,
                 continual_refuse_training_give_up=False)
    return flags


def _arm_flags(settings_of: str = "pybullet_boil") -> Dict[str, Any]:
    """EMPIRIC from assets on Boil, with the benchmark's flags of the
    ``settings_of`` domain.

    The arm's table is at its defaults here but for the settings these
    tests are about; a test turns on the others itself.
    """
    flags = _bare_arm_flags("agent_continual_from_assets")
    flags.update(_benchmark_flags(settings_of))
    flags.update(FROM_ASSETS_FLAGS,
                 approach="agent_continual_from_assets",
                 env="pybullet_boil",
                 continual_raw_control_disallowed="off",
                 continual_render=False,
                 continual_make_video=False)
    return flags


def _make(tmp_path: Any) -> Any:
    name = "agent_continual_from_assets"
    _config(tmp_path, **_arm_flags("pybullet_bridge"))
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    approach = create_approach(name, env.predicates,
                               get_gt_options(env.get_name()), env.types,
                               env.action_space,
                               [t.task for t in env.get_train_tasks()])
    assert approach.get_name() == name
    return env, approach


def test_scene_base_binds_the_deployment(tmp_path: Any) -> None:
    """The bound base carries the robot and the types, and nothing else."""
    _config(tmp_path, **_arm_flags())
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    env_cls: Any = type(env)
    base = scene_base_class("pybullet_boil", env.types, str(tmp_path))
    assert issubclass(base, SceneBase)
    assert base.robot_base_pos == env_cls.robot_base_pos
    assert {t.name for t in base._scene_types} == {t.name for t in env.types}
    assert base.get_robot_ee_home_orn() == tuple(
        env_cls.get_robot_ee_home_orn())
    with pytest.raises(FileNotFoundError):
        base.asset("urdf/missing.urdf")
    # No scene: the base has no bodies of its own beyond plane and robot.
    world = base(use_gui=False, skip_residual_dynamics=False)
    assert p.getNumBodies(physicsClientId=world._physics_client_id) <= 6
    with pytest.raises(ValueError, match="loads no body"):
        world._set_state(env.get_train_tasks()[0].task.init)


@pytest.mark.slow
def test_agent_builds_the_scene_and_rehearses_in_it(tmp_path: Any,
                                                    monkeypatch: Any,
                                                    caplog: Any) -> None:
    """References, prompt, probe refusal before a model, then a real skill
    rehearsed inside the agent-built scene, and the gate accepting it."""
    env, approach = _make(tmp_path)
    assert isinstance(approach._base_env, SceneBase)
    # No domain parameter menu: only the generic materials of the bodies
    # the bare base holds, the ground plane's.
    assert set(approach._base_env.get_physical_param_info()) == {
        "support_lateral_friction", "support_spinning_friction",
        "support_rolling_friction", "support_restitution"
    }
    assert approach._probe_surface().fit
    assert approach._probe_surface().uncertainty
    prompt = approach._get_agent_system_prompt()
    assert "SceneBase" in prompt and "scene_manifest.json" in prompt
    assert "BaseSimulator" not in prompt
    assert "sim.fit()" in prompt
    assert "EMPIRIC from assets" in prompt
    assert "harness fits nothing" not in prompt
    assert "visible physics from the first round" not in prompt
    # Mechanisms as forces the engine integrates, and predicted obstacles
    # kept until evidence removes them: the arm that writes its mechanisms.
    assert "force, torque or constraint it applies" in prompt
    assert "remove it from the model only on evidence" in prompt
    assert "before you complete a training level" in prompt
    assert "stays clear of a failure a test level cannot undo" in prompt
    assert "onset lies beyond them" in prompt
    assert "how the task seems to have been designed" in prompt
    # Two forms of a mechanism the recordings cannot tell apart stay in the
    # model through a blending parameter.
    assert "declare a parameter that blends the forms" in prompt
    # Each parameter belongs to the part that owns it, so a test level
    # that puts a part on another body composes what training measured;
    # the first test step exercises that new combination.
    assert "Give each parameter to the part that owns it" in prompt
    assert "declare each body's mass with the range" in prompt
    assert "make your first step on a new level" in prompt
    assert "exercise what this level combines that no training level" in prompt
    # A measurement step on a level without resets keeps a winning plan.
    assert "A step can lose a level without any failure event" in prompt
    # A failed skill call that moves its target away is checked before it
    # is repeated.
    assert "A skill call that fails can still move what it touched" in prompt
    # The test-level gate also waits for a fit in EMPIRIC from assets.
    assert "Test levels require a fitted model" in prompt
    assert "Test levels require a loaded model" not in prompt
    assert "visible base physics" not in prompt
    assert "physical parameter menu" not in prompt.lower()
    seen: List[str] = []

    def query(message: str, *_args: Any, **_kwargs: Any) -> Any:
        seen.append(message)
        ctx = approach._tool_context
        sandbox = Path(ctx.sandbox_dir)
        assert "sim` has no world until" in message
        assert "visible base physics" not in message
        # The no-model status says what this arm can do.
        assert "call `sim.fit()`" in message
        assert "the harness fits nothing" not in message
        # The references are built before the system prompt, which counts
        # the manifest it lists; nothing is staged in the log directory,
        # and the level's recording keeps the manifest the agent read.
        log_dir = Path(approach._get_log_dir())
        system = (log_dir / "full_system_prompt_solve.md").read_text()
        bodies = re.search(r"scene_manifest\.json \((\d+) bodies\)", system)
        assert bodies is not None and int(bodies.group(1)) > 0, system
        assert not (log_dir / "reference_sources").exists()
        assert (log_dir.parent / "L01" / "scene_manifest.json").read_text() \
            == (sandbox / "reference/scene/scene_manifest.json").read_text()
        # References: engine sources, the manifest and the assets, and no
        # domain source.
        refs = sorted(
            str(q.relative_to(sandbox / "reference"))
            for q in (sandbox / "reference").rglob("*") if q.is_file())
        assert "base_sim/pybullet_env.py" in refs
        assert "base_sim/scene_base.py" in refs
        assert "scene/scene_manifest.json" in refs
        assert "assets/urdf/jug-pixel.urdf" in refs
        assert not any("pybullet_boil" in r for r in refs)
        manifest = json.loads(
            (sandbox / "reference/scene/scene_manifest.json").read_text())
        assert manifest["objects"]["jug0"] == "jug"
        jug = next(b for b in manifest["bodies"] if b["object"] == "jug0")
        assert jug["urdf"] == "assets/urdf/jug-pixel.urdf"
        assert (sandbox / "reference" / jug["urdf"]).is_file()
        text = json.dumps({k: v for k, v in manifest.items() if k != "legend"})
        for word in ("mass", "friction", "damping", "restitution"):
            assert word not in text.lower(), word
        # Before a model, sim has no world: a reset stages the observation,
        # a rollout has nothing to run in.
        _call(approach, "run_python", code="sim.reset(current=True)")
        refused = _call(approach,
                        "run_python",
                        code="sim.run('Wait(robot:robot)[]')")
        assert "has no world yet" in refused
        refused = _call(approach, "run_python", code="sim.render('a')")
        assert refused.startswith("ERROR") or "Error" in refused
        tools = {t.name: t for t in ctx.extra_mcp_tools}
        assert "sim.fit" in tools["run_python"].description
        assert "SUPPLIED" not in tools["run_python"].description
        # A rule-only file must not silently receive a domain substrate.
        (sandbox / "simulator.py").write_text(
            "RESIDUAL_RULES = []\nPARAM_SPECS = []\n"
            "RESIDUAL_FEATURES = {}\n",
            encoding="utf-8")
        rejected = approach._load_simulator_from_module_file(
            str(sandbox / "simulator.py"))
        assert rejected == (None, None, None, None)
        # The agent writes its scene and rehearses a real skill in it.
        (sandbox / "simulator.py").write_text(SCENE_SOURCE, encoding="utf-8")
        loaded = _call(approach,
                       "run_python",
                       code="sim.reset(current=True)\n"
                       "print(sorted(sim.state()))")
        assert not loaded.startswith("ERROR"), loaded
        assert "jug0:jug" in loaded
        run = _call(approach,
                    "run_python",
                    code="print(sim.run('Wait(robot:robot)[]'))")
        assert not run.startswith("ERROR"), run
        assert "Wait" in run
        restored = _call(
            approach,
            "run_python",
            code="r = sim.reset(current=True).check_restore()\n"
            "assert r['snapshot']['memory_preserved'], r\n"
            "assert r['attachments_preserved'], r\nprint('restored')")
        assert "restored" in restored and not restored.startswith(
            "ERROR"), restored
        # The declared spinning friction's box: EMPIRIC from assets widens
        # it to the plausible range, says so in the model status, and its
        # prior and physics sweep use the wider box.
        spin = next(s for s in approach._physical_param_specs
                    if s.name == "jug_spinning_friction")
        status = approach._fit_status_text()
        assert (spin.lo, spin.hi) == pytest.approx((0.0, 1.0))
        assert "jug_spinning_friction [0, 0.05] -> [0, 1]" in status, status
        belief = approach.parameter_belief()
        column = belief.names.index("jug_spinning_friction")
        assert belief.draws[:, column].max() > 0.05
        assert max(point["jug_spinning_friction"]
                   for point in approach._stress_points()) > 0.05
        # EMPIRIC's joint belief rehearses on its joint draws, each on a
        # fresh world at its own planner seed; this replaces trials.
        # Each draw varies the declared spinning friction and samples
        # the materials the scene leaves undeclared.
        code = ("r = sim.reset(current=True).run('Wait(robot:robot)[2]')\n"
                "seeds = {d['planner_seed'] for d in r.draws}\n"
                "assert len(r.draws) > 1 and len(seeds) == len(r.draws)\n"
                "for name in ('jug_spinning_friction', "
                "'jug_rolling_friction'):\n"
                "    values = {d['params'][name] for d in r.draws}\n"
                "    assert len(values) > 1, (name, values)\n"
                "print('independent')")
        independent = _call(approach, "run_python", code=code)
        assert "independent" in independent and not independent.startswith(
            "ERROR"), independent
        # The world behind sim is the agent's class, not the twin.
        assert type(approach._base_env).__name__ == "BoilScene"
        assert approach._tool_context.env is approach._base_env
        # EMPIRIC from assets acts on a test level only once the current
        # file is fitted; the fit below opens the gate.
        readiness = approach._model_readiness(str(sandbox / "simulator.py"),
                                              [])
        assert readiness is not None and "sim.fit()" in readiness
        # Parameter changes, independent fit worlds and reset isolation use
        # the scene class, not a supplied domain simulator.
        worlds = [approach._get_rollout_fit_env()() for _ in range(2)]
        for world in worlds:
            assert type(world).__name__ == "BoilScene"
            world._set_state(env.get_train_tasks()[0].task.init)
        worlds[0].apply_physical_param_overrides({"heat_rate": 0.07})
        assert worlds[0].agent_param("heat_rate") == pytest.approx(0.07)
        assert worlds[1].agent_param("heat_rate") == pytest.approx(0.01)

        # A draw's value for an undeclared material reaches its world only.
        def roll(world: Any) -> float:
            return p.getDynamicsInfo(
                world.body("jug0"),
                -1,
                physicsClientId=world._physics_client_id)[6]

        own = roll(worlds[1])
        worlds[0].apply_physical_param_overrides(
            {"jug_rolling_friction": own + 0.01})
        assert roll(worlds[0]) == pytest.approx(own + 0.01)
        assert roll(worlds[1]) == pytest.approx(own)
        sampled = {s.name for s in approach._sampled_material_specs()}
        assert "jug_rolling_friction" in sampled
        assert "jug_spinning_friction" not in sampled
        assert sampled and sampled <= approach._physical_param_names()
        # A rehearsal's report marks the draws' undeclared materials.
        assert approach._tool_context.undeclared_param_names_provider() == \
            sampled
        assert "step applied" in _call(approach,
                                       "env_step",
                                       action=[0.0] *
                                       env.action_space.shape[0])
        # Under belief_material_lines the fit traces a line for each
        # undeclared material, so the belief joins no prior for them.
        assert not approach.belief_free_specs()
        utils.update_config({"belief_material_lines": True})
        assert {s.name for s in approach.belief_free_specs()} == sampled
        fitted = _call(approach, "run_python", code="print(sim.fit())")
        assert not fitted.startswith("ERROR"), fitted
        assert approach._probe_fit_state().get(
            "fit_result") is not None, fitted
        # The rehearsal's belief is the fit's own, lines and all.
        stored = approach._probe_fit_state()["belief"]
        assert sampled <= set(stored["names"])
        belief = approach.parameter_belief()
        assert belief is not None and belief.names == stored["names"]
        assert np.array_equal(belief.draws,
                              ParameterBelief.from_dict(stored).draws)
        assert approach._model_readiness(str(sandbox / "simulator.py"),
                                         []) is None
        # With this model a training level asks for a rehearsal too,
        # while the run has steps left to learn with; a test level has
        # its own gate.
        level_now = SimpleNamespace(level=SimpleNamespace(split="train"),
                                    held=False,
                                    ledger=SimpleNamespace(run_steps=10,
                                                           step_cap=100))
        waits = approach._make_training_rehearsal_gate(
            SimpleNamespace(observe=lambda: level_now),
            str(sandbox / "simulator.py"), [])
        assert waits()
        level_now.ledger.run_steps = 50
        assert not waits()
        level_now.ledger.run_steps = 10
        level_now.level.split = "test"
        assert not waits()
        level_now.level.split = "train"
        # An edit needs a new fit.
        with open(sandbox / "simulator.py", "a", encoding="utf-8") as f:
            f.write("\n# edited\n")
        assert "sim.fit()" in approach._model_readiness(
            str(sandbox / "simulator.py"), [])
        # Until then the model cannot rehearse, so nothing waits for it.
        assert not waits()
        # Loading the edit builds a planning world that has set no
        # state yet; the sampled materials still cover the scene.
        loaded = _call(approach,
                       "run_python",
                       code="sim.reset(current=True)\nprint('loaded')")
        assert "loaded" in loaded, loaded
        assert {s.name for s in approach._sampled_material_specs()} == sampled
        # Under belief_keep_undeclared_materials every draw keeps the
        # scene's own value of each undeclared material: none is
        # sampled, none gets a line, and a new fit's belief covers the
        # declared parameters only.
        utils.update_config({"belief_keep_undeclared_materials": True})
        assert not approach._sampled_material_specs()
        assert not approach.belief_free_specs()
        assert not approach._tool_context.undeclared_param_names_provider()
        assert not sampled & approach._physical_param_names()
        refit = _call(approach, "run_python", code="print(sim.fit())")
        assert not refit.startswith("ERROR"), refit
        kept = approach.parameter_belief()
        assert kept is not None and kept.names
        assert not sampled & set(kept.names)
        utils.update_config({"belief_keep_undeclared_materials": False})
        assert sampled <= approach._physical_param_names()
        assert "Give-up recorded" in _call(approach, "give_up", note="done")
        return _result()

    monkeypatch.setattr(approach, "_query_agent_sync", query)
    approach.prepare_for_continual(Dataset([]))
    card = ContinualRun(env, approach, create_level_player(env,
                                                           approach)).run()
    assert card.end_note == "done"
    assert len(seen) == 1
    # No forked rollout failed. The refusals before a model come before any
    # child forks, and every later child runs in the agent's scene.
    assert "failed in child" not in caplog.text
    assert approach._last_round_modelled


def test_scene_base_offers_engine_materials(tmp_path: Any) -> None:
    """The base offers the engine materials of every observed type with bodies
    and of the static support.

    A declared one is set on every body of its group at each reset and
    on change. An undeclared one keeps the scene's own value until an
    override sets it, as a rehearsal draw does, and is offered as a
    sampled parameter over a plausible range.
    """
    _config(tmp_path, **_arm_flags())
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    init = env.get_train_tasks()[0].task.init
    names = [o.name for o in init if o.type.name != "robot"]
    jugs = [o.name for o in init if o.type.name == "jug"]
    base: Any = scene_base_class("pybullet_boil", env.types, str(tmp_path))

    class Scene(base):  # type: ignore[misc,valid-type]
        """Jugs as boxes on a table; every other object has no body."""
        AGENT_PARAM_SPECS = [
            ParamSpec("jug_spinning_friction", 0.3, lo=0.0, hi=0.8)
        ]

        @classmethod
        def initialize_pybullet(cls, using_gui: bool) -> Any:
            client, robot, bodies = super().initialize_pybullet(using_gui)
            box = p.createCollisionShape(p.GEOM_BOX,
                                         halfExtents=[0.03] * 3,
                                         physicsClientId=client)
            for name in names:
                bodies[name] = (p.createMultiBody(
                    0.2, box, physicsClientId=client)
                                if name in jugs else None)
            # A damping of the scene's own, past the plausible range.
            for name in jugs:
                p.changeDynamics(bodies[name],
                                 -1,
                                 linearDamping=0.5,
                                 physicsClientId=client)
            table = p.createCollisionShape(p.GEOM_BOX,
                                           halfExtents=[0.4, 0.4, 0.2],
                                           physicsClientId=client)
            table_id = p.createMultiBody(0.0,
                                         table,
                                         basePosition=[0.75, 1.35, 0.2],
                                         physicsClientId=client)
            # The scene gives the table a friction of its own.
            p.changeDynamics(table_id,
                             -1,
                             lateralFriction=0.7,
                             physicsClientId=client)
            return client, robot, bodies

    world = Scene(use_gui=False, skip_residual_dynamics=False)
    client = world._physics_client_id
    world._set_state(init)
    jug = world.body(jugs[0])

    def dynamics(body: int) -> Any:
        return p.getDynamicsInfo(body, -1, physicsClientId=client)

    info = world.get_physical_param_info()
    assert {
        "jug_mass", "jug_lateral_friction", "jug_spinning_friction",
        "jug_angular_damping", "support_lateral_friction"
    } <= set(info)
    assert "support_mass" not in info
    assert info["jug_mass"]["default"] == pytest.approx(0.2)
    # The declaration's own box wins over the menu's.
    assert info["jug_spinning_friction"]["hi"] == pytest.approx(0.8)
    assert dynamics(jug)[7] == pytest.approx(0.3)
    world.apply_physical_param_overrides({"jug_spinning_friction": 0.6})
    assert dynamics(jug)[7] == pytest.approx(0.6)
    # The undeclared materials are sampled over plausible ranges around
    # the scene's own values; the declared one is not.
    sampled = {spec.name: spec for spec in world.sampled_material_specs()}
    assert "jug_spinning_friction" not in sampled
    # A world that has set no state yet binds the observed objects it is
    # given and offers the same menu; without them it has bound no jug.
    fresh = Scene(use_gui=False, skip_residual_dynamics=False)
    assert not any(
        name.startswith("jug_")
        for name in {s.name
                     for s in fresh.sampled_material_specs()})
    assert {(s.name, s.init_value, s.lo, s.hi)
            for s in fresh.sampled_material_specs(list(init))
            } == {(s.name, s.init_value, s.lo, s.hi)
                  for s in sampled.values()}
    assert {"jug_mass", "jug_rolling_friction", "support_lateral_friction"
            } <= set(sampled)
    assert "support_mass" not in sampled
    # PyBullet reports no damping, so the scene's own is the one its code
    # set while it was built; the engine's call is left as it was.
    assert world._body_baseline[(jug, "linear_damping")] == pytest.approx(0.5)
    assert world._body_baseline[(jug,
                                 "angular_damping")] == pytest.approx(0.04)
    assert p.changeDynamics.__name__ == "changeDynamics"
    # A fit holds the same materials at the scene's own values, each range
    # widened to hold its value, where the sampled ones start inside it.
    owned = {spec.name: spec for spec in world.own_material_specs()}
    assert set(owned) == set(sampled)
    assert sampled["jug_linear_damping"].init_value == pytest.approx(0.2)
    assert owned["jug_linear_damping"].init_value == pytest.approx(0.5)
    assert (owned["jug_linear_damping"].lo,
            owned["jug_linear_damping"].hi) == pytest.approx((0.0, 0.5))
    assert owned["jug_rolling_friction"] == sampled["jug_rolling_friction"]
    assert (sampled["jug_mass"].lo, sampled["jug_mass"].hi) == \
        pytest.approx((0.2 / 3, 0.6))
    assert sampled["jug_rolling_friction"].init_value == pytest.approx(0.0)
    assert sampled["jug_lateral_friction"].init_value == pytest.approx(
        info["jug_lateral_friction"]["default"])
    # A value set on an undeclared material, as a draw sets one, holds
    # after each reset; a fit pinning it to its default sets the scene's
    # own value.
    world.apply_physical_param_overrides({"jug_rolling_friction": 0.01})
    assert dynamics(jug)[6] == pytest.approx(0.01)
    world._set_state(init)
    assert dynamics(jug)[6] == pytest.approx(0.01)
    world.apply_physical_param_overrides(
        {"jug_rolling_friction": info["jug_rolling_friction"]["default"]})
    assert dynamics(jug)[6] == pytest.approx(0.0)
    # A group the scene made different (the ground and the table) takes a
    # set value on every body, and each body's own value back at the
    # default.
    support = world._materials()[0]["support"]
    own = [dynamics(body)[1] for body in support]
    assert len(set(own)) > 1, own
    world.apply_physical_param_overrides({"support_lateral_friction": 1.4})
    assert [dynamics(body)[1] for body in support] == \
        pytest.approx([1.4] * len(support))
    world.apply_physical_param_overrides({
        "support_lateral_friction":
        info["support_lateral_friction"]["default"]
    })
    assert [dynamics(body)[1] for body in support] == pytest.approx(own)
    # A reset re-applies the declared value.
    p.changeDynamics(jug, -1, spinningFriction=0.0, physicsClientId=client)
    world._set_state(init)
    assert dynamics(jug)[7] == pytest.approx(0.6)


@pytest.mark.parametrize("values_first", [True, False])
def test_support_material_leaves_observed_static_bodies(
        tmp_path: Any, values_first: bool) -> None:
    """A declared support material is set on the static bodies no observed
    object names, and never on a static body an observed object names.

    A rehearsal and a fit set a draw's values on a world that has set no
    state yet, so no object is bound to its body then. The observed body
    must keep the scene's own value in that order too, and that value
    must stay the one a later default restores.
    """
    _config(tmp_path, **_arm_flags())
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    init = env.get_train_tasks()[0].task.init
    names = [o.name for o in init if o.type.name != "robot"]
    burner = next(o for o in init if o.type.name == "burner")
    base: Any = scene_base_class("pybullet_boil", env.types, str(tmp_path))

    class Scene(base):  # type: ignore[misc,valid-type]
        """A burner as a static box with a friction of the scene's own."""
        AGENT_PARAM_SPECS = [
            ParamSpec("support_lateral_friction", 0.9, lo=0.1, hi=1.5)
        ]

        @classmethod
        def initialize_pybullet(cls, using_gui: bool) -> Any:
            client, robot, bodies = super().initialize_pybullet(using_gui)
            box = p.createCollisionShape(p.GEOM_BOX,
                                         halfExtents=[0.03] * 3,
                                         physicsClientId=client)
            for name in names:
                bodies[name] = None
            bodies[burner.name] = p.createMultiBody(0.0,
                                                    box,
                                                    physicsClientId=client)
            p.changeDynamics(bodies[burner.name],
                             -1,
                             lateralFriction=0.3,
                             physicsClientId=client)
            return client, robot, bodies

    world = Scene(use_gui=False, skip_residual_dynamics=False)
    client = world._physics_client_id
    body = world._scene_bodies[burner.name]

    def friction(body_id: int) -> float:
        return p.getDynamicsInfo(body_id, -1, physicsClientId=client)[1]

    draw = {"support_lateral_friction": 1.2}
    if values_first:
        world.apply_physical_param_overrides(draw)
        assert friction(body) == pytest.approx(0.3)
        world._set_state(init)
    else:
        world._set_state(init)
        world.apply_physical_param_overrides(draw)
    support = world._materials()[0]["support"]
    assert support and body not in support
    assert [friction(b)
            for b in support] == pytest.approx([1.2] * len(support))
    assert friction(body) == pytest.approx(0.3)
    assert world._body_baseline[(body, "lateral_friction")] == \
        pytest.approx(0.3)
    # The burner's own material is a parameter of its own.
    world.apply_physical_param_overrides({"burner_lateral_friction": 0.6})
    assert friction(body) == pytest.approx(0.6)
    assert [friction(b)
            for b in support] == pytest.approx([1.2] * len(support))


def test_scene_reads_roll_pitch_yaw_as_one_rotation() -> None:
    """A body's (roll, pitch, yaw) read back on the other Euler branch near
    pitch -pi/2 is the same pose to a scene, where an axis-by-axis check sees a
    turn of pi."""
    leg = Object("leg0", Type("leg", ["roll", "pitch", "yaw"]))
    requested = State({leg: np.array([0.1, -1.5849, 0.2])})
    # (r, p, y) and (r + pi, pi - p, y + pi) are one rotation.
    other = np.array([0.1 - np.pi, np.pi + 1.5849 - 2 * np.pi, 0.2 - np.pi])
    assert PyBulletEnv._euler_orientation_angle(requested[leg].tolist(),
                                                other.tolist()) < 1e-6
    reconstructed = State({leg: other})
    assert PyBulletEnv._reconstruction_diff(requested, reconstructed)
    assert not SceneBase._reconstruction_diff(requested, reconstructed)


def test_a_static_body_does_not_set_its_groups_mass(tmp_path: Any) -> None:
    """A group that moves can hold a static body of mass 0; the group's sampled
    mass ranges around a moving body's mass instead of crashing on a log scale
    at 0."""
    _config(tmp_path, **_arm_flags())
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    # The test level has two jugs; the first training level has one.
    init = env.get_test_tasks()[0].task.init
    names = [o.name for o in init if o.type.name != "robot"]
    jugs = sorted(o.name for o in init if o.type.name == "jug")
    assert len(jugs) == 2
    base: Any = scene_base_class("pybullet_boil", env.types, str(tmp_path))

    class Scene(base):  # type: ignore[misc,valid-type]
        """The first jug is fixed in place; the other moves."""

        @classmethod
        def initialize_pybullet(cls, using_gui: bool) -> Any:
            client, robot, bodies = super().initialize_pybullet(using_gui)
            box = p.createCollisionShape(p.GEOM_BOX,
                                         halfExtents=[0.03] * 3,
                                         physicsClientId=client)
            for name in names:
                mass = 0.0 if name == jugs[0] else 0.2
                bodies[name] = (p.createMultiBody(
                    mass, box, physicsClientId=client)
                                if name in jugs else None)
            return client, robot, bodies

    world = Scene(use_gui=False, skip_residual_dynamics=False)
    world._set_state(init)
    sampled = {spec.name: spec for spec in world.sampled_material_specs()}
    assert sampled["jug_mass"].init_value == pytest.approx(0.2)
    assert (sampled["jug_mass"].lo, sampled["jug_mass"].hi) == \
        pytest.approx((0.2 / 3, 0.6))


def test_declared_material_ranges_cover_the_plausible_range(
        tmp_path: Any) -> None:
    """Bound with the plausible floor (EMPIRIC from assets), the base names
    each declared material's plausible range, a mass's relative to the declared
    value, and stamping widens a narrower declared box to it; a wider box and a
    parameter that is no material stay. The range comes from the declaration
    alone: a world that has bound no body yet, as the approach's is when it
    loads a model, reports the same.

    Bound without it (real-to-sim), every declared box stands.
    """
    _config(tmp_path, **_arm_flags())
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    init = env.get_train_tasks()[0].task.init
    names = [o.name for o in init if o.type.name != "robot"]
    jugs = [o.name for o in init if o.type.name == "jug"]
    declared = [
        ParamSpec("jug_spinning_friction", 0.005, lo=0.0, hi=0.05),
        ParamSpec("jug_lateral_friction", 0.5, lo=0.01, hi=3.0, scale="log"),
        ParamSpec("jug_mass", 0.3, lo=0.25, hi=0.35, scale="log"),
        ParamSpec("heat_rate", 0.01, lo=0.0, hi=0.1),
    ]

    def registry(plausible_floor: bool) -> Tuple[Dict[str, Dict], Dict]:
        base: Any = scene_base_class("pybullet_boil",
                                     env.types,
                                     str(tmp_path),
                                     plausible_floor=plausible_floor)

        class Scene(base):  # type: ignore[misc,valid-type]
            """Jugs as boxes; every other object has no body."""
            AGENT_PARAM_SPECS = declared

            @classmethod
            def initialize_pybullet(cls, using_gui: bool) -> Any:
                client, robot, bodies = super().initialize_pybullet(using_gui)
                box = p.createCollisionShape(p.GEOM_BOX,
                                             halfExtents=[0.03] * 3,
                                             physicsClientId=client)
                for name in names:
                    bodies[name] = (p.createMultiBody(
                        0.2, box, physicsClientId=client)
                                    if name in jugs else None)
                return client, robot, bodies

        world = Scene(use_gui=False, skip_residual_dynamics=False)
        unbound = stamp_physical_spec_scales(declared, world)
        world._set_state(init)
        stamped = stamp_physical_spec_scales(declared, world)
        assert [(s.lo, s.hi) for s in unbound] == \
            [(s.lo, s.hi) for s in stamped]
        return world.get_physical_param_info(), {
            spec.name: (spec.lo, spec.hi)
            for spec in stamped
        }

    info, boxes = registry(plausible_floor=True)
    assert info["jug_spinning_friction"]["plausible"] == pytest.approx(
        (0.0, 1.0))
    assert info["jug_mass"]["plausible"] == pytest.approx((0.1, 0.9))
    for undeclared in ("jug_rolling_friction", "support_rolling_friction"):
        assert "plausible" not in info[undeclared]
    assert "plausible" not in info["heat_rate"]
    assert boxes["jug_spinning_friction"] == pytest.approx((0.0, 1.0))
    assert boxes["jug_lateral_friction"] == pytest.approx((0.01, 3.0))
    assert boxes["jug_mass"] == pytest.approx((0.1, 0.9))
    assert boxes["heat_rate"] == pytest.approx((0.0, 0.1))
    info, boxes = registry(plausible_floor=False)
    assert not any("plausible" in entry for entry in info.values())
    assert boxes["jug_spinning_friction"] == pytest.approx((0.0, 0.05))
    assert boxes["jug_mass"] == pytest.approx((0.25, 0.35))


def test_from_assets_needs_the_range_prior(tmp_path: Any) -> None:
    """EMPIRIC from assets refuses to start without the prior its guessed
    starting values need."""
    flags = _arm_flags("pybullet_bridge")
    flags.update(code_sim_learning_prior_spans_bounds=False)
    _config(tmp_path, **flags)
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    with pytest.raises(ValueError, match="prior_spans_bounds"):
        create_approach("agent_continual_from_assets", env.predicates,
                        get_gt_options(env.get_name()), env.types,
                        env.action_space,
                        [t.task for t in env.get_train_tasks()])


def test_manifest_lists_visual_only_bodies(tmp_path: Any) -> None:
    """The manifest lists the bodies a camera sees without touching.

    The Balloons ceiling that marks the burst height has no collision
    shape and is listed with its visual shapes. The backdrop walls are
    not listed: the scene base builds them itself, as it does the ground
    plane.
    """
    _config(tmp_path,
            env="pybullet_balloons",
            approach="agent_continual_from_assets",
            continual_render=False)
    # The level comes from the deployment; the manifest describes it on a
    # world of its visible physics, as the scene package does.
    init = create_new_env("pybullet_balloons", do_cache=False,
                          use_gui=False).get_train_tasks()[0].task.init
    env = create_new_env("pybullet_balloons",
                         do_cache=False,
                         use_gui=False,
                         skip_residual_dynamics=True)
    assert isinstance(env, PyBulletEnv)
    manifest, _ = build_scene_manifest(env, init)
    assert "visual_only" in manifest["legend"]
    visual = [b for b in manifest["bodies"] if b.get("visual_only")]
    assert visual
    for body in visual:
        assert any(link.get("visual_shapes") for link in body["links"])
    heights = [
        b["base_pose"]["position"][2] for b in visual if b["object"] is None
    ]
    ceiling_z = type(env).ceiling_z  # type: ignore[attr-defined]
    assert any(abs(z - ceiling_z) < 1e-6 for z in heights), heights
    walls = [center for center, _ in studio_visuals.wall_specs(type(env))]
    assert walls
    for body in visual:
        if body["object"] is None:
            position = body["base_pose"]["position"]
            assert all(
                max(abs(a - b) for a, b in zip(position, center)) > 1e-6
                for center in walls)


def test_a_rehearsal_s_draws_keep_the_scene_s_fixed_objects(
        tmp_path: Any, monkeypatch: Any) -> None:
    """At the first frame of a level, every joint draw has each object with a
    static base at the exact pose the level's scene file gives, and still
    spreads the ball, whose first observation is noisy here; the observation
    text says which poses are exact."""
    flags = _bare_arm_flags("agent_continual_from_assets")
    flags.update(_benchmark_flags("pybullet_fan"))
    flags.update(FROM_ASSETS_FLAGS,
                 approach="agent_continual_from_assets",
                 env="pybullet_fan",
                 scene_manifest_loader=True,
                 continual_exact_first_observation=False,
                 belief_joint_draws=16,
                 continual_render=False,
                 continual_make_video=False)
    _config(tmp_path, **flags)
    env = create_new_env("pybullet_fan", do_cache=False, use_gui=False)
    approach: Any = create_approach("agent_continual_from_assets",
                                    env.predicates,
                                    get_gt_options(env.get_name()), env.types,
                                    env.action_space,
                                    [t.task for t in env.get_train_tasks()])
    ran: List[int] = []

    def query(message: str, **kwargs: Any) -> List[Dict[str, Any]]:
        del message, kwargs
        ctx = approach._tool_context
        scene = json.loads(
            (Path(ctx.sandbox_dir) /
             "reference/scene/levels/level_01.json").read_text("utf-8"))
        fixed = {
            name: {f: v
                   for f, v in features.items() if f in POSE_FEATURES}
            for name, features in scene["signature"].items()
        }
        assert fixed and "ball" not in fixed
        shown = _call(approach, "env_observe")
        assert "(fixed in the scene, exact)" in shown, shown
        assert ctx.joint_draws_provider is not None
        states = [s for _, s in ctx.joint_draws_provider(16)]
        for state in states + [ctx.current_belief.frame]:
            for obj in state:
                for feat, value in fixed.get(obj.name, {}).items():
                    assert state.get(obj, feat) == pytest.approx(
                        value, abs=1e-9), (obj.name, feat)
        ball, = [o for o in states[0] if o.name == "ball"]
        assert np.std([s.get(ball, "x") for s in states]) > 0.001
        # The raw reading is off the scene's pose; only the belief is exact.
        raw = ctx.current_observation
        assert any(
            abs(raw.get(o, f) - v) > 1e-4 for o in raw
            for f, v in fixed.get(o.name, {}).items())
        ran.append(1)
        assert "Give-up recorded" in _call(approach, "give_up", note="done")
        return _result()

    monkeypatch.setattr(approach, "_query_agent_sync", query)
    approach.prepare_for_continual(Dataset([]))
    ContinualRun(env, approach, create_level_player(env, approach)).run()
    assert ran
