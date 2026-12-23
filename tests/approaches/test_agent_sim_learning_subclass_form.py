"""Approach-level wiring of the SUBCLASS model form.

The subclass form is an alternative to the rule form: ``simulator.py``
exports ``RESIDUAL_ENV``, a subclass of the env's base-sim class that
overrides ``_domain_specific_step`` and declares its learnable constants
in ``AGENT_PARAM_SPECS``. These tests prove the approach loads such a
file, installs the subclass as the planning base env, and surfaces its
``AGENT_PARAM_SPECS`` for the rollout system-ID - without touching the
rule-form path. The subclass physics itself is checked in
``tests/code_sim_learning/test_balloons_subclass_form.py``.
"""
# pylint: disable=protected-access
from __future__ import annotations

import os

import pytest

from predicators import utils
from predicators.agent_sdk.tools.context import ToolContext
from predicators.approaches.agent_sim_learning_approach import \
    AgentSimLearningApproach
from predicators.approaches.agent_sim_predicate_invention_approach import \
    AgentSimPredicateInventionApproach
from predicators.code_sim_learning.utils import read_residual_env, \
    stamp_physical_spec_scales
from predicators.envs import create_new_env
from predicators.ground_truth_models.balloons.gt_simulator_env import \
    BalloonsResidualEnv
from predicators.structs import Dataset, State

# A candidate simulator.py that re-exports the balloons subclass as its
# RESIDUAL_ENV - the minimal well-formed subclass-form artifact. The
# loader supplies the class (_SuppliedSubclassApproach): a model file may
# not import it, since the sandbox hides the module that holds it.
_REEXPORT_SIMULATOR_PY = "RESIDUAL_ENV = BalloonsResidualEnv\n"

# A candidate that DEFINES a fresh concrete subclass inline, so every
# exec makes a distinct BaseEnv subclass sharing one sentinel get_name -
# the duplicate-registration case.
_INLINE_SUBCLASS_SIMULATOR_PY = ("class _AgentModel(BalloonsResidualEnv):\n"
                                 "    pass\n"
                                 "\n"
                                 "RESIDUAL_ENV = _AgentModel\n")


class _SuppliedSubclassApproach(AgentSimLearningApproach):
    """An arm whose loader also supplies the balloons subclass by name."""

    def _simulator_load_namespace(self):
        namespace = super()._simulator_load_namespace()
        namespace["BalloonsResidualEnv"] = BalloonsResidualEnv
        return namespace


def _load_simulator(path, approach_cls=AgentSimLearningApproach):
    """Load through an instance so the arm's namespace hook is exercised."""
    approach = approach_cls.__new__(approach_cls)
    return approach._load_simulator_from_module_file(path)


def test_loader_refuses_a_model_that_imports_a_withheld_module(tmp_path):
    """A model file loads in the harness process, past the sandbox's import
    guard, so the loader screens its text: the two modules the agent is shown
    import, and no other module of the package."""
    utils.reset_config({"env": "pybullet_balloons", "seed": 0})
    path = tmp_path / "simulator.py"
    body = ("class Model(BaseSimulator):\n"
            "    AGENT_PARAM_SPECS = []\n"
            "    RESIDUAL_FEATURES = {}\n"
            "RESIDUAL_ENV = Model\n")
    path.write_text(
        "from predicators.code_sim_learning.commands import ApplyForce\n"
        "from predicators.code_sim_learning.fit_space import ParamSpec\n"
        "from predicators.structs import State\n" + body)
    approach = AgentSimLearningApproach.__new__(AgentSimLearningApproach)
    _, _, _, ns = approach._load_simulator_from_module_file(str(path))
    assert ns is not None and read_residual_env(ns) is not None
    assert "failed to load" in approach._simulator_load_failure()
    for line, named in [
        ("from predicators.code_sim_learning.physical_sysid import "
         "fit_params_rollout\n",
         "predicators.code_sim_learning.physical_sysid"),
        ("from predicators.code_sim_learning import parameter_belief\n",
         "predicators.code_sim_learning.parameter_belief"),
        ("import predicators.pybullet_helpers.motion_planning as mp\n",
         "predicators.pybullet_helpers.motion_planning"),
    ]:
        path.write_text(line + body)
        assert approach._load_simulator_from_module_file(
            str(path)) == (None, None, None, None), line
        failure = approach._simulator_load_failure()
        assert f"{named} is not available in the sandbox" in failure
    # The hidden modules keep their own message.
    path.write_text("from predicators.envs.pybullet_balloons import "
                    "PyBulletBalloonsEnv\n" + body)
    assert approach._load_simulator_from_module_file(str(path)) == (None, None,
                                                                    None, None)
    assert "the sandbox hides" in approach._simulator_load_failure()


def test_balloons_artifact_cannot_call_hidden_base_helpers(tmp_path):
    """A loaded artifact receives visible physics without task answers."""
    utils.reset_config({"env": "pybullet_balloons", "seed": 0})
    path = tmp_path / "simulator.py"
    path.write_text("class Model(BaseSimulator):\n"
                    "    AGENT_PARAM_SPECS = []\n"
                    "    RESIDUAL_FEATURES = {}\n"
                    "RESIDUAL_ENV = Model\n")
    _, _, _, ns = _load_simulator(str(path))
    cls = read_residual_env(ns)
    assert cls is not None
    for name in ("true_box_mass", "lift_at_ground", "lift_at",
                 "solution_subset", "candidate_outcomes", "level_state"):
        assert not hasattr(cls, name), name
    model = cls(use_gui=False)
    try:
        assert not model.get_train_tasks()
        assert not model.get_test_tasks()
        assert not model.predicates
        assert model.get_physical_param_info()["air_drag"]["default"] == .04
    finally:
        model.dispose()


def test_artifact_loads_as_a_module_from_its_own_folder(
        tmp_path, monkeypatch, caplog):
    """The artifact sees its ``__file__`` and reads paths relative to its
    folder, as in the agent's run_python, whatever folder the harness runs in;
    the harness's folder is the same afterwards, and a load that raises names
    the file in its traceback."""
    utils.reset_config({"env": "pybullet_balloons", "seed": 0})
    sandbox = tmp_path / "sandbox"
    (sandbox / "reference").mkdir(parents=True)
    (sandbox / "reference" / "scene.json").write_text('{"bodies": 3}')
    path = sandbox / "simulator.py"
    path.write_text("import json, os\n"
                    "HERE = os.path.dirname(__file__)\n"
                    "with open('reference/scene.json') as f:\n"
                    "    SCENE = json.load(f)\n"
                    "class Model(BaseSimulator):\n"
                    "    AGENT_PARAM_SPECS = []\n"
                    "    RESIDUAL_FEATURES = {}\n"
                    "RESIDUAL_ENV = Model\n")
    harness = tmp_path / "harness"
    harness.mkdir()
    monkeypatch.chdir(harness)
    _, _, _, ns = _load_simulator(str(path))
    assert ns is not None and read_residual_env(ns) is not None
    assert ns["HERE"] == str(sandbox)
    assert ns["SCENE"] == {"bodies": 3}
    assert os.path.samefile(os.getcwd(), harness)
    path.write_text("x = 1\nraise RuntimeError('broken model')\n")
    assert _load_simulator(str(path)) == (None, None, None, None)
    assert os.path.samefile(os.getcwd(), harness)
    assert f'File "{path}", line 2' in caplog.text


@pytest.fixture(name="reset_balloons")
def _reset_balloons():
    utils.reset_config({
        "env": "pybullet_balloons",
        "seed": 0,
        "num_train_tasks": 1,
        "num_test_tasks": 1,
        "skill_phase_use_motion_planning": False,
        "option_model_use_gui": False,
    })


def _bare_approach(monkeypatch):
    """A bare approach with a real stock balloons base env.

    Only the fields the base-env swap touches are populated; the probe
    substrate factory is stubbed so the swap does not need full session
    state.
    """
    monkeypatch.setattr(AgentSimLearningApproach,
                        "_make_probe_process_model_factory", lambda self: None)
    approach = AgentSimLearningApproach.__new__(AgentSimLearningApproach)
    approach._offline_dataset = Dataset([])
    approach._online_trajectories = []
    approach._base_env = create_new_env("pybullet_balloons",
                                        do_cache=False,
                                        use_gui=False,
                                        skip_residual_dynamics=True)
    approach._residual_env_cls = None
    approach._residual_env_key = None
    approach._identified_physical_params = {}
    approach._option_model = None
    approach._residual_rules = None
    approach._fitted_params = {}
    return approach


def test_loader_reads_subclass_form(tmp_path):
    """A subclass-form simulator.py loads with empty rules/specs, features from
    the class, and a readable RESIDUAL_ENV export."""
    path = tmp_path / "simulator.py"
    path.write_text(_REEXPORT_SIMULATOR_PY)
    rules, specs, features, ns = (_load_simulator(str(path),
                                                  _SuppliedSubclassApproach))
    # No RESIDUAL_RULES/PARAM_SPECS, yet the file is loadable (not None).
    assert rules == []
    assert specs == []
    # Features fall back to the class's declaration.
    assert features == BalloonsResidualEnv.RESIDUAL_FEATURES
    assert read_residual_env(ns) is BalloonsResidualEnv


def test_subclass_predicates_read_live_agent_parameters(
        reset_balloons, tmp_path, monkeypatch):
    """The actual predicate loader shares declared and published class
    params."""
    del reset_balloons
    approach = _bare_approach(monkeypatch)
    approach._install_residual_env_cls(BalloonsResidualEnv, "class")
    approach._types = set()
    approach._kept_initial_predicates = set()
    approach._train_tasks = []
    approach._get_all_options = set
    approach._tool_context = ToolContext()
    path = tmp_path / "predicates.py"
    path.write_text("LEARNED_PREDICATES = [Predicate('High', [], "
                    "lambda s, o: params['fade_height'] > .5)]\n")
    predicates = AgentSimPredicateInventionApproach.\
        _load_predicates_from_module_file(approach, str(path))
    pred = next(iter(predicates))
    assert pred.holds(State({}), [])
    approach._apply_identified_physical_params({"fade_height": .2})
    assert not pred.holds(State({}), [])
    approach._publish_probe_fit({}, "fitted", str(path))
    assert not pred.holds(State({}), [])


@pytest.mark.parametrize("env_name", [
    "pybullet_balloons", "pybullet_boil", "pybullet_bridge", "pybullet_domino",
    "pybullet_fan"
])
def test_supplied_base_is_concrete_and_exposes_agent_params(
        tmp_path, env_name):
    """The same artifact contract works in all five comparison domains."""
    utils.reset_config({
        "env": env_name,
        "seed": 0,
        "skill_phase_use_motion_planning": False
    })
    path = tmp_path / "simulator.py"
    path.write_text(
        "class Model(BaseSimulator):\n"
        "    AGENT_PARAM_SPECS = [ParamSpec('rate', .25, lo=.1, hi=1)]\n"
        "    RESIDUAL_FEATURES = {}\n"
        "RESIDUAL_ENV = Model\n")
    rules, specs, features, ns = \
        _load_simulator(str(path))
    assert rules == [] and specs == [] and features == {}
    cls = read_residual_env(ns)
    assert cls is not None
    env = cls(use_gui=False)
    try:
        assert env.get_name() != env_name
        assert env.get_physical_param_info()["rate"]["default"] == .25
        env.apply_physical_param_overrides({"rate": .5})
        assert env.agent_param("rate") == .5
        # Built-in parameters and invented constants share one declaration.
        info = env.get_physical_param_info()
        env.apply_physical_param_overrides(
            {n: v["default"]
             for n, v in info.items()})
    finally:
        env.dispose()


def test_install_swaps_planning_base_env(reset_balloons, monkeypatch):
    """Installing a RESIDUAL_ENV makes the planning base env an instance of the
    subclass with its hidden step live; clearing restores the stock sim."""
    del reset_balloons
    approach = _bare_approach(monkeypatch)
    stock = approach._base_env
    assert not isinstance(stock, BalloonsResidualEnv)

    approach._install_residual_env_cls(BalloonsResidualEnv, "key-1")
    assert approach._residual_env_cls is BalloonsResidualEnv
    assert isinstance(approach._base_env, BalloonsResidualEnv)
    # skip_residual_dynamics=False, so _domain_specific_step fires.
    assert approach._base_env._skip_domain_specific_dynamics is False
    # _make_planning_base_env now builds the subclass too.
    assert isinstance(approach._make_planning_base_env(), BalloonsResidualEnv)

    # Same content key: the base env is reused, not rebuilt.
    installed = approach._base_env
    approach._install_residual_env_cls(BalloonsResidualEnv, "key-1")
    assert approach._base_env is installed

    # Clearing restores the stock base sim.
    approach._apply_identified_physical_params({"fade_height": .6})
    approach._install_residual_env_cls(None)
    assert approach._residual_env_cls is None
    assert not isinstance(approach._base_env, BalloonsResidualEnv)
    assert "fade_height" not in approach._identified_physical_params


def test_supplied_base_applies_declared_physics_before_fit(tmp_path):
    """Declaring a built-in constant changes actual physics before any fit."""
    utils.reset_config({"env": "pybullet_balloons", "seed": 0})
    path = tmp_path / "simulator.py"
    path.write_text(
        "class Model(BaseSimulator):\n"
        "    AGENT_PARAM_SPECS = [ParamSpec('air_drag', .17, lo=.01, hi=1)]\n"
        "    RESIDUAL_FEATURES = {}\n"
        "RESIDUAL_ENV = Model\n")
    _, _, _, ns = _load_simulator(str(path))
    model = read_residual_env(ns)(use_gui=False)
    try:
        assert model._skip_domain_specific_dynamics
        assert model._drag() == .17
        model.apply_physical_param_overrides({"air_drag": .32})
        assert model.agent_param("air_drag") == model._drag() == .32
    finally:
        model.dispose()


def test_subclass_physical_specs_are_agent_param_specs(reset_balloons,
                                                       monkeypatch):
    """After installing the subclass, its AGENT_PARAM_SPECS become the physical
    params to identify (stamped against the subclass instance)."""
    del reset_balloons
    approach = _bare_approach(monkeypatch)
    approach._install_residual_env_cls(BalloonsResidualEnv, "key-1")
    approach._physical_param_specs = stamp_physical_spec_scales(
        list(BalloonsResidualEnv.AGENT_PARAM_SPECS), approach._base_env)
    names = {s.name for s in approach._physical_param_specs}
    declared = {s.name for s in BalloonsResidualEnv.AGENT_PARAM_SPECS}
    assert names == declared
    assert "air_drag" in names and "fade_height" in names
    # The registry surfaces every one of them for the fit.
    info = approach._base_env.get_physical_param_info()
    assert declared.issubset(set(info))


def test_loading_subclass_file_twice_does_not_raise(reset_balloons, tmp_path):
    """Re-exec of an inline RESIDUAL_ENV file (a fresh BaseEnv subclass each
    time, sharing one sentinel get_name) is tolerated, and the real env still
    resolves by name."""
    del reset_balloons
    path = tmp_path / "simulator.py"
    path.write_text(_INLINE_SUBCLASS_SIMULATOR_PY)

    _, _, _, ns1 = (_load_simulator(str(path), _SuppliedSubclassApproach))
    _, _, _, ns2 = (_load_simulator(str(path), _SuppliedSubclassApproach))
    cls1 = read_residual_env(ns1)
    cls2 = read_residual_env(ns2)
    # Two distinct concrete subclasses, both a valid RESIDUAL_ENV, both
    # carrying the fixed sentinel name.
    assert cls1 is not None and cls2 is not None and cls1 is not cls2
    assert cls1.get_name() == cls2.get_name() == \
        "pybullet_balloons_residual_model"
    # The duplicate residual-model classes never shadow the real env.
    env = create_new_env("pybullet_balloons",
                         do_cache=False,
                         use_gui=False,
                         skip_residual_dynamics=True)
    assert env.get_name() == "pybullet_balloons"
