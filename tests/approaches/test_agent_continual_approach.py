"""Tests for AgentContinualApproach: the play loop over a scripted agent that
drives the real play tools, on pybullet_boil (the sim-learning family needs a
PyBullet env to construct)."""
import asyncio
import json
import os
import pickle
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk import belief_probe, prediction_range
from predicators.agent_sdk.arms import ARM_SETTINGS, JOINT_BELIEF
from predicators.agent_sdk.belief_probe import BeliefProbe
from predicators.agent_sdk.sandbox_setup import trajectories_path
from predicators.agent_sdk.tools.context import StartRehearsal
from predicators.approaches import create_approach
from predicators.approaches.agent_continual_approach import \
    AgentContinualApproach
from predicators.code_sim_learning.fit_space import FitResult, ParamSpec
from predicators.code_sim_learning.latent_tracker import \
    make_subclass_latent_tracker
from predicators.envs import create_new_env
from predicators.ground_truth_models import get_gt_options
from predicators.run.continual import HELD_NOTE, ContinualRun
from predicators.run.level_players import create_level_player
from predicators.settings import GlobalSettings
from predicators.structs import Dataset, Predicate, State, TaskEvaluator
from scripts.cluster_utils import generate_run_configs
from tests.code_sim_learning.test_subclass_model_state import _MemoryModel


def _config(tmp_path: Any, **overrides: Any) -> None:
    utils.reset_config({
        # The scripted agents act with cheap raw steps.
        "continual_raw_control_disallowed":
        "off",
        "env":
        "pybullet_boil",
        "approach":
        "agent_continual",
        "seed":
        0,
        "num_train_tasks":
        1,
        "num_test_tasks":
        1,
        "boil_goal":
        "simple",
        "boil_num_jugs_train": [1],
        "boil_num_jugs_test": [1],
        "boil_num_burner_train": [1],
        "boil_num_burner_test": [1],
        "option_model_use_gui":
        False,
        "horizon":
        200,
        "experiment_protocol":
        "continual",
        "continual_steps_per_level":
        500,
        "continual_render":
        False,
        "continual_max_idle_rounds":
        3,
        "continual_runs_dir":
        os.path.join(str(tmp_path), "runs"),
        "approach_dir":
        os.path.join(str(tmp_path), "saved"),
        "agent_sdk_use_local_sandbox":
        True,
        "agent_sim_learn_kept_predicates_names": ["Holding"],
        "experiment_id":
        "agenttest",
        **overrides,
    })


def _make_approach() -> Any:
    env = create_new_env("pybullet_boil", do_cache=False, use_gui=False)
    options = get_gt_options(env.get_name())
    approach = create_approach("agent_continual", env.predicates, options,
                               env.types, env.action_space,
                               [t.task for t in env.get_train_tasks()])
    assert isinstance(approach, AgentContinualApproach)
    return env, approach


def _shared_benchmark_flags(env_name: str) -> Dict[str, Any]:
    """The benchmark's shared flags and ``env_name``'s own, over the joint
    belief every arm starts from, without the machine-specific output paths
    (tests keep their own)."""
    cfg = next(c for c in generate_run_configs(
        "empiric/benchmark.yaml", False, approaches=["oracle_dynamics_opus"])
               if c.env == env_name)
    flags = dict(JOINT_BELIEF)
    flags.update({
        k: v
        for k, v in cfg.flags.items() if k not in ("log", "continual_runs_dir")
    })
    return flags


def _launch_flags(cfg: Any) -> Dict[str, Any]:
    """The settings a launch of the run config ``cfg`` runs with: its arm's
    table under its flags, without the machine-specific output paths (tests
    keep their own)."""
    flags = dict(ARM_SETTINGS.get(cfg.approach, {}))
    flags.update({
        k: v
        for k, v in cfg.flags.items() if k not in ("log", "continual_runs_dir")
    })
    return flags


def _bare_arm_flags(approach: str) -> Dict[str, Any]:
    """Every setting of ``approach``'s arm table at its default, so a test can
    turn on the settings it is about, one by one."""
    return {
        key: getattr(GlobalSettings, key)
        for key in ARM_SETTINGS[approach]
    }


def _call(approach: Any, name: str, **args: Any) -> str:
    tools = approach._tool_context.extra_mcp_tools  # pylint: disable=protected-access
    tool = next(t for t in tools if t.name == name)
    result = asyncio.run(tool.handler(dict(args)))
    text = result["content"][0]["text"]
    return ("ERROR: " + text) if result.get("is_error") else text


def _result(turns: int = 3, cost: float = 0.25) -> List[Dict[str, Any]]:
    return [{
        "type": "assistant",
        "content": [{
            "type": "text",
            "text": "done"
        }]
    }, {
        "type": "result",
        "subtype": "success",
        "num_turns": turns,
        "total_cost_usd": cost,
        "is_error": False,
        "result": "done",
        "session_id": "sess-1",
    }]


def test_fit_status_text_is_a_point_estimate_line() -> None:
    """The prompt's fit status names each fitted parameter's estimate and the
    sample count, not the result's repr."""
    result = FitResult(names=["lateral_friction", "chain_fwd_min"],
                       samples=np.array([[0.48989795, 0.04], [0.51, 0.04]]),
                       log_probs=np.array([0.0, -0.1]),
                       jacobian=np.zeros((3, 2)))
    render = AgentContinualApproach._fit_status_text  # pylint: disable=protected-access
    fitted: Any = SimpleNamespace(_last_fit_result=result,
                                  _probe_fit_state=lambda: {})
    text = render(fitted)
    assert text.startswith("fitted 2 parameter(s) from 2 posterior")
    assert "lateral_friction=" in text and "chain_fwd_min=0.04" in text
    assert "jacobian" not in text and "array(" not in text
    empty: Any = SimpleNamespace(_last_fit_result=None,
                                 _probe_fit_state=lambda: {})
    assert render(empty) == "no fit result"

    # A subclass model before any fit, as after a restart that cut off the
    # round its model was written in: its AGENT_PARAM_SPECS are unfitted.
    def subclass(specs: List[ParamSpec]) -> Any:
        return SimpleNamespace(_last_fit_result=None,
                               _param_specs=[],
                               _physical_param_specs=specs,
                               _residual_env_cls=object,
                               _probe_fit_state=lambda: {})

    rate = ParamSpec("rate", 0.1, lo=0.0, hi=1.0)
    assert render(subclass([rate])).startswith("UNFITTED")
    assert render(subclass([])) == "no learnable parameters"


def test_predicates_install_refreshes_the_session(tmp_path: Any) -> None:
    """A draft installed by ``sim.predicates()`` reaches the run's abstraction
    at once (the observation's atoms, Wait targets, divergence checks), not at
    the next level start or model publish."""
    _config(tmp_path)
    _, approach = _make_approach()
    session: Any = SimpleNamespace(abstract_predicates=set())
    approach._play_session = session  # pylint: disable=protected-access
    hi = Predicate("Hi", [], lambda s, o: True)
    approach._learned_predicates = {hi}  # pylint: disable=protected-access
    approach._on_predicates_installed()  # pylint: disable=protected-access
    assert hi in session.abstract_predicates
    # Between levels there is no session to refresh.
    approach._play_session = None  # pylint: disable=protected-access
    approach._on_predicates_installed()  # pylint: disable=protected-access
    assert hi in session.abstract_predicates


@pytest.mark.slow
def test_current_probe_refreshes_memory_after_parameter_change(
        tmp_path: Any, monkeypatch: Any) -> None:
    """A post-fit current-state rollout uses the revised episode memory."""
    _config(tmp_path)
    env, approach = _make_approach()
    params = {"rate": .25}
    monkeypatch.setattr(approach, "model_state_revision",
                        lambda: tuple(params.items()))
    monkeypatch.setattr(
        approach, "make_latent_tracker",
        lambda: make_subclass_latent_tracker(_MemoryModel, lambda: params))

    def fake_query(*_args: Any, **_kwargs: Any) -> List[Dict[str, Any]]:
        zero = [0.0] * env.action_space.shape[0]
        assert "step applied" in _call(approach, "env_step", action=zero)
        ctx = approach._tool_context  # pylint: disable=protected-access
        assert ctx.current_observation.latent["charge"] == .25
        # Publishing a fit changes parameters without another real action
        # or env_observe call. Reset must reconstruct the current estimate.
        params["rate"] = .5
        probe = BeliefProbe(ctx).reset(current=True)
        state = probe._require_state()  # pylint: disable=protected-access
        assert state.latent is not None and state.latent["charge"] == .5
        assert ctx.current_observation.latent["charge"] == .5
        assert "Give-up recorded" in _call(approach, "give_up", note="done")
        return _result()

    monkeypatch.setattr(approach, "_query_agent_sync", fake_query)
    approach.prepare_for_continual(Dataset([]))
    card = ContinualRun(env, approach, create_level_player(env,
                                                           approach)).run()
    assert card.levels[0].steps == 1


@pytest.mark.slow
def test_current_probe_loads_edited_subclass_before_replaying(
        tmp_path: Any, monkeypatch: Any) -> None:
    """Editing a model mid-episode reconstructs memory at carried values."""
    _config(tmp_path)
    env, approach = _make_approach()
    source = '''
class Counter(BaseSimulator):
    AGENT_PARAM_SPECS = [ParamSpec("rate", .25, lo=0.0, hi=1.0)]
    MODEL_STATE_INIT = {"charge": 0.0}
    RESIDUAL_FEATURES = {}

    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        model_state["charge"] += params["rate"] * 1.0

RESIDUAL_ENV = Counter
'''

    def fake_query(*_args: Any, **_kwargs: Any) -> List[Dict[str, Any]]:
        # pylint: disable=protected-access
        ctx = approach._tool_context
        assert "step applied" in _call(approach,
                                       "env_step",
                                       action=[0.0] *
                                       env.action_space.shape[0])
        assert ctx.current_observation.latent is None
        path = os.path.join(ctx.sandbox_dir, "simulator.py")
        with open(path, "w", encoding="utf-8") as file:
            file.write(source)
        probe = BeliefProbe(ctx).reset(current=True)
        assert probe._require_state().latent == {"charge": .25}
        approach._apply_identified_physical_params({"rate": .5})
        probe.reset(current=True)
        assert probe._require_state().latent == {"charge": .5}
        with open(path, "w", encoding="utf-8") as file:
            file.write(source.replace('* 1.0', '* 2.0'))
        probe.reset(current=True)
        assert probe._require_state().latent == {"charge": 1.0}
        assert "Give-up recorded" in _call(approach, "give_up", note="done")
        return _result()

    monkeypatch.setattr(approach, "_query_agent_sync", fake_query)
    approach.prepare_for_continual(Dataset([]))
    card = ContinualRun(env, approach, create_level_player(env,
                                                           approach)).run()
    assert card.levels[0].steps == 1
    assert approach._tool_context.current_observation_provider is None  # pylint: disable=protected-access


@pytest.mark.slow
@pytest.mark.parametrize("fit_then_edit", [False, True])
def test_round_end_deploys_without_fitting(tmp_path: Any, monkeypatch: Any,
                                           caplog: Any,
                                           fit_then_edit: bool) -> None:
    """A real play round can deploy an unfitted model without optimizing it."""
    # pylint: disable=protected-access
    _config(tmp_path)
    env, approach = _make_approach()
    source = '''
class Counter(BaseSimulator):
    AGENT_PARAM_SPECS = [ParamSpec("rate", .25, lo=0.0, hi=1.0)]
    MODEL_STATE_INIT = {"charge": 0.0}
    RESIDUAL_FEATURES = {}

    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        model_state["charge"] += params["rate"]

RESIDUAL_ENV = Counter
'''

    def fake_query(*_args: Any, **_kwargs: Any) -> List[Dict[str, Any]]:
        assert "step applied" in _call(approach,
                                       "env_step",
                                       action=[0.0] *
                                       env.action_space.shape[0])
        path = os.path.join(approach._tool_context.sandbox_dir, "simulator.py")
        with open(path, "w", encoding="utf-8") as file:
            file.write(source)
        output = _call(approach,
                       "run_python",
                       code="sim.reset(current=True); print('loaded')")
        assert "loaded" in output and not output.startswith("ERROR")
        if fit_then_edit:
            output = _call(approach, "run_python", code="print(sim.fit())")
            assert not output.startswith("ERROR")
            assert approach._probe_fit_state().get("fit_result") is not None
            with open(path, "a", encoding="utf-8") as file:
                file.write("\n# An edit after the explicit fit.\n")
        assert "Give-up recorded" in _call(approach, "give_up", note="done")
        return _result()

    monkeypatch.setattr(approach, "_query_agent_sync", fake_query)
    approach.prepare_for_continual(Dataset([]))
    card = ContinualRun(env, approach, create_level_player(env,
                                                           approach)).run()
    assert card.levels[0].steps == 1
    assert approach._last_round_modelled
    assert "FIT FALLBACK" not in caplog.text
    assert approach._last_fit_result is None
    assert approach._identified_physical_params == {"rate": .25}
    assert "UNFITTED" in approach._fit_status_text()
    assert card.levels[0].sandbox.get("fits", 0) == int(fit_then_edit)


@pytest.mark.slow
def test_fit_that_overruns_its_budget_says_so(tmp_path: Any,
                                              monkeypatch: Any) -> None:
    """A fit stopped by its time limit tells the agent what happened and what
    makes fits long, where the watchdog's bare exception used to print an empty
    "fit failed:"."""
    # pylint: disable=import-outside-toplevel,protected-access
    from predicators.agent_sdk.belief_probe import ProbeBudgetExceeded
    from predicators.code_sim_learning import orchestrator

    seen: Dict[str, Any] = {}

    def overrun(*_args: Any, **kwargs: Any) -> Any:
        seen["deadline"] = kwargs["config"].deadline
        raise ProbeBudgetExceeded

    # The fit tool binds run_rollout_sysid when the approach builds it.
    monkeypatch.setattr(orchestrator, "run_rollout_sysid", overrun)
    _config(tmp_path, agent_sdk_fit_call_timeout=1200.0)
    env, approach = _make_approach()
    source = '''
class Counter(BaseSimulator):
    AGENT_PARAM_SPECS = [ParamSpec("rate", .25, lo=0.0, hi=1.0)]
    MODEL_STATE_INIT = {"charge": 0.0}
    RESIDUAL_FEATURES = {}

    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        model_state["charge"] += params["rate"]

RESIDUAL_ENV = Counter
'''

    def fake_query(*_args: Any, **_kwargs: Any) -> List[Dict[str, Any]]:
        assert "step applied" in _call(approach,
                                       "env_step",
                                       action=[0.0] *
                                       env.action_space.shape[0])
        path = os.path.join(approach._tool_context.sandbox_dir, "simulator.py")
        with open(path, "w", encoding="utf-8") as file:
            file.write(source)
        seen["output"] = _call(approach, "run_python", code="print(sim.fit())")
        assert "Give-up recorded" in _call(approach, "give_up", note="done")
        return _result()

    monkeypatch.setattr(approach, "_query_agent_sync", fake_query)
    approach.prepare_for_continual(Dataset([]))
    ContinualRun(env, approach, create_level_player(env, approach)).run()
    assert "ran past its 1200 s limit" in seen["output"]
    assert "nothing was fitted or applied" in seen["output"]
    assert seen["deadline"] is not None


@pytest.mark.slow
def test_a_fit_cut_by_its_time_limit_is_reported_as_not_settled(
        tmp_path: Any, monkeypatch: Any) -> None:
    """Under code_sim_learning_fit_best_at_limit the report of a fit whose time
    ran out in its search says so at its top, and so does each rehearsal on
    it."""
    # pylint: disable=import-outside-toplevel,protected-access
    from predicators.code_sim_learning import fit_time, rollout_objective

    checks: List[int] = []

    def check() -> None:
        if fit_time._WATCHED is not None:
            checks.append(1)
            if len(checks) > 2:
                raise fit_time.FitTimeUp

    monkeypatch.setattr(rollout_objective, "check_time", check)
    _config(tmp_path, code_sim_learning_fit_best_at_limit=True)
    env, approach = _make_approach()
    source = '''
class Counter(BaseSimulator):
    AGENT_PARAM_SPECS = [ParamSpec("rate", .25, lo=0.0, hi=1.0)]
    MODEL_STATE_INIT = {"charge": 0.0}
    RESIDUAL_FEATURES = {"robot": ["x", "y", "z"]}

    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        model_state["charge"] += params["rate"]

RESIDUAL_ENV = Counter
'''
    seen: Dict[str, Any] = {}

    def fake_query(*_args: Any, **_kwargs: Any) -> List[Dict[str, Any]]:
        assert "step applied" in _call(approach,
                                       "env_step",
                                       action=[0.0] *
                                       env.action_space.shape[0])
        path = os.path.join(approach._tool_context.sandbox_dir, "simulator.py")
        with open(path, "w", encoding="utf-8") as file:
            file.write(source)
        seen["output"] = _call(approach, "run_python", code="print(sim.fit())")
        seen["note"] = approach._bound_note()
        assert "Give-up recorded" in _call(approach, "give_up", note="done")
        return _result()

    monkeypatch.setattr(approach, "_query_agent_sync", fake_query)
    approach.prepare_for_continual(Dataset([]))
    ContinualRun(env, approach, create_level_player(env, approach)).run()
    assert "SYSTEM-ID FIT" in seen["output"]
    assert seen["output"].count("NOT SETTLED") == 1
    assert "not settled" in seen["note"]


@pytest.mark.slow
@pytest.mark.parametrize("from_last_fit", [False, True])
def test_a_model_fitted_on_the_same_data_is_not_fitted_again(
        tmp_path: Any, monkeypatch: Any, from_last_fit: bool) -> None:
    """sim.fit() answers from its last fit of the same code on the same
    recordings, whatever version tag the file has: after an edited comment and
    after an earlier version put back.

    New code or a new recording is fitted. This also holds when a fit
    starts from the last fit's values too, which change with every fit.
    """
    # pylint: disable=import-outside-toplevel,protected-access
    from predicators.code_sim_learning import orchestrator

    fits: List[Any] = []
    compute = orchestrator._compute_fit

    def counted(*args: Any, **kwargs: Any) -> Any:
        fits.append(args[-1])
        return compute(*args, **kwargs)

    monkeypatch.setattr(orchestrator, "_compute_fit", counted)
    _config(tmp_path)
    utils.update_config(
        {"code_sim_learning_start_from_last_fit": from_last_fit})
    env, approach = _make_approach()
    source = '''
class Counter(BaseSimulator):
    AGENT_PARAM_SPECS = [ParamSpec("rate", .25, lo=0.0, hi=1.0)]
    MODEL_STATE_INIT = {"charge": 0.0}
    RESIDUAL_FEATURES = {"robot": ["x", "y", "z"]}

    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        model_state["charge"] += params["rate"]

RESIDUAL_ENV = Counter
'''
    counts: List[int] = []
    results: List[Dict[str, float]] = []

    def fake_query(*_args: Any, **_kwargs: Any) -> List[Dict[str, Any]]:
        path = os.path.join(approach._tool_context.sandbox_dir, "simulator.py")

        def step() -> None:
            assert "step applied" in _call(approach,
                                           "env_step",
                                           action=[0.0] *
                                           env.action_space.shape[0])

        def fit(text: str) -> None:
            with open(path, "w", encoding="utf-8") as file:
                file.write(text)
            output = _call(approach, "run_python", code="print(sim.fit())")
            assert "SYSTEM-ID FIT" in output, output
            result = approach._probe_fit_state().get("fit_result")
            assert result is not None
            results.append(dict(result.point_estimate))
            counts.append(len(fits))

        step()
        fit(source)
        fit(source + "\n# Only a comment.\n")
        fit(source.replace("params[\"rate\"]", "2 * params[\"rate\"]"))
        fit(source)
        step()
        fit(source)
        assert "Give-up recorded" in _call(approach, "give_up", note="done")
        return _result()

    monkeypatch.setattr(approach, "_query_agent_sync", fake_query)
    approach.prepare_for_continual(Dataset([]))
    ContinualRun(env, approach, create_level_player(env, approach)).run()
    assert counts == [1, 1, 2, 2, 3]
    # The first code, put back after another was fitted, has its own result.
    assert results[0] == results[1] == results[3]


@pytest.mark.slow
@pytest.mark.parametrize("keep", [False, True])
def test_values_cut_from_a_range_stay_in_the_rehearsal(tmp_path: Any,
                                                       monkeypatch: Any,
                                                       keep: bool) -> None:
    """A range moved with no evidence, then a fit and a rehearsal.

    Without belief_keep_cut_ranges the values taken out are gone from
    every draw and nothing says so. With it the fit reports them and the
    rehearsal adds draws there, outside P-hat.
    """
    # pylint: disable=protected-access
    _config(tmp_path,
            belief_joint_draws=4,
            continual_uncertainty_decisions=True,
            belief_keep_cut_ranges=keep)
    env, approach = _make_approach()
    source = '''
class Counter(BaseSimulator):
    AGENT_PARAM_SPECS = [ParamSpec("rate", .25, lo=0.0, hi=0.5)]
    MODEL_STATE_INIT = {"charge": 0.0}
    RESIDUAL_FEATURES = {"robot": ["x", "y", "z"]}

    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        model_state["charge"] += params["rate"]

RESIDUAL_ENV = Counter
'''
    moved = source.replace(".25, lo=0.0, hi=0.5", ".9, lo=0.8, hi=1.0")
    seen: Dict[str, Any] = {}

    def fake_query(*_args: Any, **_kwargs: Any) -> List[Dict[str, Any]]:
        path = os.path.join(approach._tool_context.sandbox_dir, "simulator.py")
        assert "step applied" in _call(approach,
                                       "env_step",
                                       action=[0.0] *
                                       env.action_space.shape[0])
        for key, text in (("first", source), ("moved", moved)):
            with open(path, "w", encoding="utf-8") as file:
                file.write(text)
            seen[key] = _call(approach, "run_python", code="print(sim.fit())")
        seen["run"] = _call(
            approach,
            "run_python",
            code="r = sim.reset(current=True).run('Wait(robot:robot)[2]')\n"
            "rate = lambda ds: sorted(round(d['params']['rate'], 3) "
            "for d in ds)\n"
            "print('DRAWS', len(r.draws), min(rate(r.draws)) >= 0.8)\n"
            "print('ADDED', rate(r.added))\nprint(r)")
        seen["kept"] = approach._tool_context.live_rehearsals[-1]
        assert "Give-up recorded" in _call(approach, "give_up", note="done")
        return _result()

    monkeypatch.setattr(approach, "_query_agent_sync", fake_query)
    approach.prepare_for_continual(Dataset([]))
    ContinualRun(env, approach, create_level_player(env, approach)).run()
    assert "STILL ALLOWED" not in seen["first"]
    assert "DRAWS 4 True" in seen["run"], seen["run"]
    assert ("STILL ALLOWED" in seen["moved"]) is keep
    assert ("2 added draws ran at values" in seen["run"]) is keep
    if keep:
        assert "was [0, 1]" in seen["moved"]
        assert "ADDED [0.25, 0.65]" in seen["run"], seen["run"]
    else:
        assert "ADDED []" in seen["run"], seen["run"]
    assert len(seen["kept"].wins) == 4
    assert len(seen["kept"].added_changes) == (2 if keep else 0)


@pytest.mark.slow
def test_play_loop_with_a_scripted_agent(tmp_path: Any) -> None:
    """Two rounds of one conversation: act in the first, which also carries the
    model workbench, and stop; give up in the second.

    A round gets ``run_python`` with the ``sim`` probe over the agent's
    model files; when the agent writes no simulator, no model is
    deployed and the query says so. The data follows the recording
    inside the round: after every env call the episode in progress is in
    ``run_python``'s ``trajectories``, in the workbench's base-sim
    predictions and in the sandbox's data file. The second round
    continues the conversation the first opened (by the id the session
    manager recorded) with a short message instead of a fresh context.
    The loop records each round, syncs the data, checkpoints, and ends
    the run as the agent asked.
    """
    _config(tmp_path)
    env, approach = _make_approach()
    queries: List[Dict[str, Any]] = []

    def fake_query(message: str, **kwargs: Any) -> List[Dict[str, Any]]:
        queries.append({"message": message, "kind": kwargs.get("kind")})
        n = len(queries)
        zero = [0.0] * env.action_space.shape[0]
        ctx = approach._tool_context  # pylint: disable=protected-access
        mgr = approach._agent_session  # pylint: disable=protected-access
        names = [t.name for t in ctx.extra_mcp_tools]
        # The model workbench is live: run_python plus the sim probe; no
        # tool ends a round or resets the context.
        assert "run_python" in names and "handoff" not in names
        assert ctx.probe_option_model_provider is not None
        assert ctx.probe_fit_provider is not None
        if n == 1:
            assert "first conversation round of the run" in message
            assert "No model yet" in message
            assert "[context] size not reported yet" in message
            assert mgr.resume_session_id is None
            obs = _call(approach, "env_observe")
            assert "[episode] NOT_FINISHED" in obs and "[render]" not in obs
            assert "[context]" in obs
            assert "PickJug" in _call(approach, "skills_list")
            probe = ("print(len(trajectories), "
                     "[len(t.actions) for t in trajectories])")
            assert _call(approach, "run_python", code=probe).startswith("0 []")
            for i in range(3):
                out = _call(approach, "env_step", action=zero)
                assert "step applied" in out
                # The episode in progress, as it stands, everywhere the
                # agent can look.
                assert _call(approach, "run_python",
                             code=probe).startswith(f"1 [{i + 1}]")
                bench = approach._workbench  # pylint: disable=protected-access
                assert len(bench.obs_triples) == i + 1
                assert len(bench.base_pred_triples) == i + 1
                assert bench.env is not None
                with open(trajectories_path(ctx.sandbox_dir), "rb") as f:
                    on_disk = pickle.load(f)
                assert [len(t["actions"]) for t in on_disk] == [i + 1]
            assert ctx.current_observation is not None
            # Helpers the agent keeps in ./probe_ext.py are loaded into
            # run_python at the next round's start (they are not there
            # yet in this one).
            assert "probe_ext.py" not in message
            with open(os.path.join(ctx.sandbox_dir, "probe_ext.py"),
                      "w",
                      encoding="utf-8") as f:
                f.write("def n_recorded():\n"
                        "    return len(trajectories)\n"
                        "def helper_ok():\n"
                        "    return 'ext-ok'\n")
            # What the session manager records when the CLI opens the
            # conversation; the next round continues it.
            info = os.path.join(approach._get_log_dir(), "session_info.json")  # pylint: disable=protected-access
            with open(info, "w", encoding="utf-8") as f:
                json.dump({"session_id": "conv-1"}, f)
        else:
            assert "you stopped" in message and "not settled" in message
            assert "## Skills" not in message
            assert mgr.resume_session_id == "conv-1"
            assert "`./probe_ext.py` loaded into `run_python` " \
                "(helper_ok, n_recorded)" in message
            assert _call(
                approach,
                "run_python",
                code="print(helper_ok(), n_recorded())").startswith("ext-ok 1")
            assert "Give-up recorded" in _call(approach,
                                               "give_up",
                                               note="enough")
        return _result()

    approach._query_agent_sync = fake_query  # type: ignore[method-assign]  # pylint: disable=protected-access
    approach.prepare_for_continual(Dataset([]))
    run = ContinualRun(env, approach, create_level_player(env, approach))
    card = run.run()

    assert card.end_reason == "agent_ended" and card.end_note == "enough"
    assert [q["kind"] for q in queries] == ["play", "play"]
    # Full and continuation prompts retain one authoritative budget block.
    for query in queries:
        message = query["message"]
        assert message.count("[ledger]") == 1
        assert message.count("[context]") == 1
        assert "[level]" in message and "[episode]" in message
    assert "[goal]" not in queries[0]["message"]
    assert "Goal atoms:" in queries[0]["message"]
    # The workbench is torn down between rounds and at the end; its data
    # (predicted once per transition) stays for the run.
    ctx = approach._tool_context  # pylint: disable=protected-access
    assert ctx.probe_option_model_provider is None
    bench = approach._workbench  # pylint: disable=protected-access
    assert bench.env is None and len(bench.base_pred_triples) == 3
    lv = card.levels[0]
    assert lv.steps == 3 and lv.resets == 0 and not lv.won
    assert lv.sandbox["rounds"] == 2
    # The agent wrote no simulator, so nothing was fit or deployed.
    assert "fits" not in lv.sandbox
    assert approach._current_simulator_version is None  # pylint: disable=protected-access
    trajs = approach._online_trajectories  # pylint: disable=protected-access
    assert len(trajs) == 1 and len(trajs[0].actions) == 3
    assert trajs[0].train_task_idx == 0
    # The agent directory is the run directory's agent/.
    log_dir = approach._get_log_dir()  # pylint: disable=protected-access
    assert log_dir.startswith(os.path.join(str(tmp_path), "runs"))
    assert log_dir.endswith("agent")
    attempts = open(os.path.join(log_dir, "sandbox", "attempts.md"),
                    encoding="utf-8").read()
    assert "### Round 1" in attempts and "the agent stopped" in attempts
    assert "### Round 2" in attempts and "context size not reported" in attempts
    saved = [
        f for f in os.listdir(os.path.join(str(tmp_path), "saved"))
        if f.endswith(".AgentContinual")
    ]
    assert saved, "the approach checkpointed"
    # A broken or escaping extension is reported, never fatal, and
    # leaves the namespace as it was.
    sandbox = ctx.sandbox_dir
    ns: Dict[str, Any] = {"trajectories": []}
    with open(os.path.join(sandbox, "probe_ext.py"), "w",
              encoding="utf-8") as f:
        f.write("def fine():\n    return 1\nraise ValueError('boom')\n")
    approach._load_probe_extension(ns, sandbox)  # pylint: disable=protected-access
    status = approach._probe_ext_status  # pylint: disable=protected-access
    assert "failed to load (ValueError: boom)" in status
    with open(os.path.join(sandbox, "probe_ext.py"), "w",
              encoding="utf-8") as f:
        f.write("open('/etc/passwd').read()\n")
    approach._load_probe_extension(ns, sandbox)  # pylint: disable=protected-access
    status = approach._probe_ext_status  # pylint: disable=protected-access
    assert "NOT loaded: the sandbox guard blocked it" in status
    os.remove(os.path.join(sandbox, "probe_ext.py"))
    approach._load_probe_extension(ns, sandbox)  # pylint: disable=protected-access
    assert approach._probe_ext_status == ""  # pylint: disable=protected-access


def test_play_loop_stops_at_a_lost_test_level(tmp_path: Any) -> None:
    """On a test level (no resets) a GAME_OVER loses the level: the loop ends
    the level's rounds and the run ends as ``level_lost``."""
    _config(tmp_path,
            continual_levels="test_only",
            continual_episode_horizon=2)
    env, approach = _make_approach()
    queries: List[str] = []

    def fake_query(message: str, **kwargs: Any) -> List[Dict[str, Any]]:
        del kwargs
        queries.append(message)
        zero = [0.0] * env.action_space.shape[0]
        assert "(test task 0, no resets)" in message
        assert "step applied" in _call(approach, "env_step", action=zero)
        out = _call(approach, "env_step", action=zero)
        assert "GAME_OVER" in out and "lost" in out
        refused = _call(approach, "env_reset", note="again")
        assert refused.startswith("ERROR") and "lost" in refused
        return _result()

    approach._query_agent_sync = fake_query  # type: ignore[method-assign]  # pylint: disable=protected-access
    approach.prepare_for_continual(Dataset([]))
    card = ContinualRun(env, approach, create_level_player(env,
                                                           approach)).run()
    assert len(queries) == 1
    assert card.end_reason == "level_lost"
    lv = card.levels[0]
    assert lv.split == "test" and lv.lost and not lv.won
    assert lv.steps == 2 and lv.resets == 0 and lv.game_overs == ["horizon"]


@pytest.mark.slow
def test_resume_reads_the_session_id_and_idle_guard(tmp_path: Any) -> None:
    """A checkpointed in-flight round resumes the conversation as a preemption
    resume, later rounds continue the same conversation, and rounds that never
    act trip the idle guard."""
    _config(tmp_path)
    env, approach = _make_approach()
    log_dir = approach._get_log_dir()  # pylint: disable=protected-access
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "session_info.json"),
              "w",
              encoding="utf-8") as f:
        json.dump({"session_id": "old-session"}, f)
    approach._round_in_flight = True  # pylint: disable=protected-access
    resumed: List[Any] = []

    def fake_query(message: str, **kwargs: Any) -> List[Dict[str, Any]]:
        del kwargs
        mgr = approach._agent_session  # pylint: disable=protected-access
        resumed.append((mgr.resume_session_id, "preemption" in message))
        return _result()

    approach._query_agent_sync = fake_query  # type: ignore[method-assign]  # pylint: disable=protected-access
    approach.prepare_for_continual(Dataset([]))
    card = ContinualRun(env, approach, create_level_player(env,
                                                           approach)).run()
    assert card.end_reason == "agent_ended" and "stalled" in card.end_note
    # The first round resumed the interrupted turn; the later ones
    # continued the same conversation as ordinary rounds.
    assert resumed[0] == ("old-session", True)
    assert all(r == ("old-session", False) for r in resumed[1:])
    assert len(resumed) == 3


class _Killed(BaseException):
    """Stands in for the kill a Slurm preemption delivers mid-round."""


@pytest.mark.slow
def test_resume_rebuilds_the_workbench_from_the_recording(
        tmp_path: Any) -> None:
    """A resumed run reads the level's finished episodes back from the
    recording; the workbench predicts them with the base sim exactly as it does
    the live ones, because the recorded states keep the robot's joint data (the
    2026-09-05 busyboard resume crashed here on plain states)."""
    _config(tmp_path, continual_episode_horizon=2)
    env, approach = _make_approach()

    def killed_query(message: str, **kwargs: Any) -> List[Dict[str, Any]]:
        del message, kwargs
        zero = [0.0] * env.action_space.shape[0]
        _call(approach, "env_step", action=zero)
        assert "GAME_OVER" in _call(approach, "env_step", action=zero)
        _call(approach, "env_reset", note="again")
        _call(approach, "env_step", action=zero)
        raise _Killed()

    approach._query_agent_sync = killed_query  # type: ignore[method-assign]  # pylint: disable=protected-access
    approach.prepare_for_continual(Dataset([]))
    with pytest.raises(_Killed):
        ContinualRun(env, approach, create_level_player(env, approach)).run()

    _config(tmp_path, continual_episode_horizon=2, auto_resume=True)
    env2, approach2 = _make_approach()
    seen: Dict[str, Any] = {}

    def resumed_query(message: str, **kwargs: Any) -> List[Dict[str, Any]]:
        del message, kwargs
        bench = approach2._workbench  # pylint: disable=protected-access
        seen["counts"] = (len(bench.trajectories), len(bench.obs_triples),
                          len(bench.base_pred_triples))
        seen["kinds"] = sorted(
            {type(s).__name__
             for s, _, _ in bench.obs_triples})
        seen["out"] = _call(approach2,
                            "run_python",
                            code="print(len(trajectories), "
                            "[len(t.actions) for t in trajectories])")
        _call(approach2, "give_up", note="done")
        return _result()

    approach2._query_agent_sync = resumed_query  # type: ignore[method-assign]  # pylint: disable=protected-access
    approach2.prepare_for_continual(Dataset([]))
    card = ContinualRun(env2, approach2, create_level_player(env2,
                                                             approach2)).run()
    lv = card.levels[0]
    assert lv.resumes == 1 and lv.preemptions == 1 and lv.harness_resets == 0
    assert card.end_reason == "agent_ended"
    # The finished episode (2 steps, from the pickle) and the one in
    # progress (1 step, replayed live), all predicted.
    assert seen["counts"] == (2, 3, 3)
    assert seen["kinds"] == ["PyBulletState"]
    assert seen["out"].startswith("2 [2, 1]")


def _counter_model(gain: str) -> str:
    """A subclass model; versions of it differ only by ``gain``."""
    return f'''
class Counter(BaseSimulator):
    AGENT_PARAM_SPECS = [ParamSpec("rate", .25, lo=0.0, hi=1.0)]
    MODEL_STATE_INIT = {{"charge": 0.0}}
    RESIDUAL_FEATURES = {{}}

    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        model_state["charge"] += params["rate"] * {gain}

RESIDUAL_ENV = Counter
'''


@pytest.mark.slow
def test_resume_keeps_the_sandbox_a_killed_round_edited(tmp_path: Any) -> None:
    """A run killed mid-round, after the agent edited its model and its
    journal, resumes the round on the files as the agent left them.

    The checkpoint is taken when a round starts, so it holds the files
    from before the round's edits; the relaunch adopts the run's
    directory and keeps the sandbox the resumed conversation remembers
    editing. The snapshots the killed round took keep their contents:
    the resumed round, which has the same round number, numbers its
    snapshots after them.
    """
    # pylint: disable=protected-access
    _config(tmp_path)
    env, approach = _make_approach()
    sandbox = os.path.join(approach._get_log_dir(), "sandbox")
    first_note = "- gain 1.0 is a first guess\n"
    second_note = "- gain 2.0 matches the burner\n"

    def write(name: str, text: str) -> None:
        with open(os.path.join(sandbox, name), "w", encoding="utf-8") as f:
            f.write(text)

    def killed_query(message: str, **kwargs: Any) -> List[Dict[str, Any]]:
        del message, kwargs
        if approach._rounds_played == 0:
            # What the session manager records when the CLI opens the
            # run's conversation.
            info = os.path.join(approach._get_log_dir(), "session_info.json")
            with open(info, "w", encoding="utf-8") as f:
                json.dump({"session_id": "conv-1"}, f)
            write("simulator.py", _counter_model("1.0"))
            _call(approach, "run_python", code="print(sim.validate())")
            write("journal.md", first_note)
            return _result()
        write("simulator.py", _counter_model("2.0"))
        _call(approach, "run_python", code="print(sim.validate())")
        write("journal.md", first_note + second_note)
        raise _Killed()

    approach._query_agent_sync = killed_query  # type: ignore[method-assign]
    approach.prepare_for_continual(Dataset([]))
    with pytest.raises(_Killed):
        ContinualRun(env, approach, create_level_player(env, approach)).run()

    _config(tmp_path, auto_resume=True)
    env2, approach2 = _make_approach()
    approach2.load(0)
    seen: Dict[str, Any] = {}

    def resumed_query(message: str, **kwargs: Any) -> List[Dict[str, Any]]:
        del kwargs
        seen["message"] = message
        with open(os.path.join(sandbox, "simulator.py"),
                  encoding="utf-8") as f:
            seen["model"] = f.read()
        write("simulator.py", _counter_model("3.0"))
        _call(approach2, "run_python", code="print(sim.validate())")
        _call(approach2, "give_up", note="done")
        return _result()

    approach2._query_agent_sync = resumed_query  # type: ignore[method-assign]
    approach2.prepare_for_continual(Dataset([]))
    card = ContinualRun(env2, approach2, create_level_player(env2,
                                                             approach2)).run()
    assert card.end_reason == "agent_ended"
    assert "resumes after compute preemption" in seen["message"]
    assert seen["model"] == _counter_model("2.0")
    # The query names the version of the model the agent left and shows
    # the journal with its last note.
    assert "`simulator.py` cycle_001_vers_001" in seen["message"]
    assert second_note.strip() in seen["message"]
    with open(os.path.join(sandbox, "journal.md"), encoding="utf-8") as f:
        assert f.read() == first_note + second_note
    versions = os.path.join(sandbox, "simulator_versions")
    held = {}
    for name in os.listdir(versions):
        with open(os.path.join(versions, name), encoding="utf-8") as f:
            held[name] = f.read()
    assert held == {
        "cycle_000_vers_001_simulator.py": _counter_model("1.0"),
        "cycle_001_vers_001_simulator.py": _counter_model("2.0"),
        "cycle_001_vers_002_simulator.py": _counter_model("3.0"),
    }


@pytest.mark.slow
def test_model_gate_on_a_test_level(tmp_path: Any) -> None:
    """Under ``continual_require_model_on_test`` the skill tools refuse on a
    test level, charging nothing, until the sandbox's simulator.py exists and
    declares RESIDUAL_FEATURES; then they run, fitted or not.

    env_step is not gated.
    """
    # pylint: disable=protected-access
    _config(tmp_path,
            continual_levels="test_only",
            continual_require_model_on_test=True)
    env, approach = _make_approach()
    assert "Test levels require a loaded model" in \
        approach._play_system_prompt()
    counter = '''
class Counter(BaseSimulator):
    AGENT_PARAM_SPECS = [ParamSpec("rate", .25, lo=0.0, hi=1.0)]
    MODEL_STATE_INIT = {"charge": 0.0}
%s
    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        model_state["charge"] += params["rate"]

RESIDUAL_ENV = Counter
'''

    def fake_query(message: str, **kwargs: Any) -> List[Dict[str, Any]]:
        del kwargs
        assert "(test task 0, no resets)" in message
        assert "call `sim.fit()` before you act on a test level" in message
        zero = [0.0] * env.action_space.shape[0]
        assert "step applied" in _call(approach, "env_step", action=zero)
        refused = _call(approach, "skills_invoke", skill="x")
        assert refused.startswith("ERROR")
        assert "Write `./simulator.py`" in refused
        assert "Nothing was charged" in refused
        path = os.path.join(approach._tool_context.sandbox_dir, "simulator.py")
        with open(path, "w", encoding="utf-8") as file:
            file.write(counter % "")
        refused = _call(approach, "skills_execute_plan", plan="x")
        assert refused.startswith("ERROR")
        assert "declares no RESIDUAL_FEATURES" in refused
        with open(path, "w", encoding="utf-8") as file:
            file.write(counter % "    RESIDUAL_FEATURES = {}")
        out = _call(approach, "skills_invoke", skill="x")
        assert "Could not parse" in out and "Nothing was charged" not in out
        with open(path, "w", encoding="utf-8") as file:
            file.write("import nonexistent_module_xyz\n" + counter % "")
        refused = _call(approach, "skills_invoke", skill="x")
        assert refused.startswith("ERROR") and "does not load" in refused
        with open(path, "w", encoding="utf-8") as file:
            file.write(counter % "    RESIDUAL_FEATURES = {}")
        assert "Could not parse" in _call(approach, "skills_invoke", skill="x")
        assert "Give-up recorded" in _call(approach, "give_up", note="done")
        return _result()

    approach._query_agent_sync = fake_query  # type: ignore[method-assign]
    approach.prepare_for_continual(Dataset([]))
    card = ContinualRun(env, approach, create_level_player(env,
                                                           approach)).run()
    assert card.levels[0].steps == 1 and card.levels[0].split == "test"
    assert approach._tool_context.skill_gate is None


_HOLD = {
    "continual_training_whole_plan_check": True,
    "belief_joint_draws": 16,
    "continual_uncertainty_decisions": True,
    # The run plays in the env the test sets up to be won.
    "test_fresh_env_per_episode": False,
}


class _HeldRun:
    """A run whose training level is won at the second step of any episode,
    over an agent scripted round by round.

    ``problem`` stands in for what keeps the model from acting.
    """

    def __init__(self, tmp_path: Any, rounds: List[Any],
                 **overrides: Any) -> None:
        _config(tmp_path, **{**_HOLD, **overrides})
        self.env, self.approach = _make_approach()
        self.messages: List[str] = []
        self.problem: Any = None
        self._rounds = list(rounds)
        wins = self.env.episode_terminated
        self.env.episode_terminated = lambda states: (len(states) == 3 or wins(
            states))
        self.env.check_episode_trajectory = lambda states, actions: (True, "")
        # pylint: disable=protected-access
        self.approach._model_readiness = lambda *args: self.problem
        self.approach._query_agent_sync = self._query
        self.approach.prepare_for_continual(Dataset([]))
        self.run = ContinualRun(self.env, self.approach,
                                create_level_player(self.env, self.approach))

    def _query(self, message: str, **kwargs: Any) -> List[Dict[str, Any]]:
        del kwargs
        self.messages.append(message)
        if not self._rounds:
            self.call("give_up", note="script over")
        else:
            self._rounds.pop(0)(self)
        return _result()

    def call(self, name: str, **args: Any) -> str:
        """Call one of the agent's tools."""
        return _call(self.approach, name, **args)

    def step(self) -> str:
        """One zero action."""
        return self.call("env_step",
                         action=[0.0] * self.env.action_space.shape[0])

    def win(self) -> str:
        """The two steps that win an episode."""
        self.step()
        return self.step()

    def rehearse(self, wins: int, lost: int = 0) -> None:
        """File a rehearsal from the level's start on the current model."""
        ctx = self.approach._tool_context  # pylint: disable=protected-access
        ctx.start_rehearsals.append(
            StartRehearsal(ctx.knowledge_provider(), "plan",
                           [k < wins for k in range(16)], lost))


def test_a_won_training_level_waits_for_a_whole_plan(tmp_path: Any) -> None:
    """Under continual_training_whole_plan_check a level won in pieces stays
    open: the agent is told what is missing and cannot quit, may reset and
    experiment, and moves on only once a whole plan wins from the start in 90%
    of the draws, losing none, on a model that can act.

    The first win keeps its step count.
    """

    def wins_in_pieces(run: _HeldRun) -> None:
        out = run.win()
        assert "[check] You have won this level" in out
        assert "No whole plan has been rehearsed from the start yet" in out
        assert "env_reset" in run.step()
        out = run.call("give_up", note="enough")
        assert out.startswith("ERROR: Refused: you have won")
        assert "No whole plan has been rehearsed" in out

    def experiments(run: _HeldRun) -> None:
        assert "No whole plan has been rehearsed" in run.messages[-1]
        out = run.call("env_reset", note="collect more")
        assert "NOT_FINISHED" in out and "[check] You have won" in out
        assert "[check] You have won" in run.win()
        run.rehearse(14)
        run.rehearse(9)

    def loses_a_draw(run: _HeldRun) -> None:
        assert "The best of 2 rehearsed from the start on the current model " \
            "won in 14 of 16 draws and lost 0" in run.messages[-1]
        run.rehearse(15, lost=1)

    def model_breaks(run: _HeldRun) -> None:
        assert "won in 14 of 16 draws" in run.messages[-1]
        run.rehearse(16)
        run.problem = "`./simulator.py` does not load; fix it first."

    def model_is_repaired(run: _HeldRun) -> None:
        assert "does not load; fix it first" in run.messages[-1]
        assert "does not load" in run.call("give_up", note="broken")
        run.problem = None
        assert "One passed: write your notes and stop" in run.call(
            "env_observe")

    def next_level(run: _HeldRun) -> None:
        assert "[level] 2/2" in run.messages[-1]
        assert "[check]" not in run.messages[-1]
        run.call("give_up", note="done")

    run = _HeldRun(tmp_path, [
        wins_in_pieces, experiments, loses_a_draw, model_breaks,
        model_is_repaired, next_level
    ],
                   continual_max_idle_rounds=5)
    card = run.run.run()
    assert len(run.messages) == 6
    level = card.levels[0]
    assert level.won and not level.held
    assert level.won_at_step == level.steps_before_first_win == 2
    assert level.resets_before_first_win == 0
    # The reset and the two steps after it.
    assert (level.steps, level.held_steps, level.held_resets) == (5, 3, 1)
    assert 0 < level.held_wall_clock < level.wall_clock
    assert card.end_note == "done"


_CONDITIONS = """
LEARNED_PREDICATES = []
GOAL = [Predicate("Started", [robot_type], lambda s, o: True)]
LOSING = []
"""


class _SecondStepWins(TaskEvaluator):
    """The win of a :class:`_HeldRun`, for the draws of a rehearsal."""

    def terminated_trajectory(self, states: Sequence[State]) -> bool:
        return len(states) == 3


class _AnyStepWins(TaskEvaluator):
    """A model that is wrong about the level: any plan wins in it."""

    def terminated_trajectory(self, states: Sequence[State]) -> bool:
        return len(states) >= 2


_PLAYED: Dict[str, Any] = {
    "continual_training_play_passed_plan": True,
    "belief_joint_draws": 4,
    "continual_max_idle_rounds": 8,
}


def _rehearse_for_real(run: _HeldRun, plan: str, before: str = "") -> str:
    """The report of ``plan``, a Python expression, rehearsed from the start of
    the level in progress.

    A Wait moves nothing here, so an episode that has run looks like its
    start: a reset tells them apart.
    """
    episode = run.run.card.levels[run.run.level_index].current_episode
    if episode is None or episode.steps:
        run.call("env_reset", note="rehearse")
    return run.call("run_python",
                    code=f"{before}\nprint(sim.reset().run({plan}))")


def _refit(run: _HeldRun) -> None:
    """Stand in for a fit that read every recording so far."""
    # pylint: disable=protected-access
    fit = {
        "digest": run.approach._current_simulator_digest(),
        "recorded_steps": run.run.card.total_steps
    }
    run.approach._probe_fit_state = lambda: fit


@pytest.mark.slow
def test_a_passed_plan_must_win_for_real(tmp_path: Any,
                                         monkeypatch: Any) -> None:
    """Under continual_training_play_passed_plan each of two won training
    levels stays open until a plan that passed its rehearsal wins for real from
    the start.

    A plan that passes and does not win sends the agent back to its
    model.
    """
    plans = ["'Wait(robot:robot)[1]'", "'Wait(robot:robot)[2]'"]
    monkeypatch.setattr(belief_probe, "task_evaluator",
                        lambda task: _AnyStepWins(set(task.goal)))

    def passes_and_loses(run: _HeldRun) -> None:
        run.win()
        assert "Rehearse a whole plan" in run.call("play_passed_plan")
        out = _rehearse_for_real(run, plans[0])
        assert "stays open until the plan wins for real" in out, out
        assert "`play_passed_plan` resets the level" in out

    def plays(run: _HeldRun) -> None:
        # The rehearsal alone opens nothing.
        assert "[level] 1/3" in run.messages[-1]
        assert "was not played" not in run.messages[-1]
        assert "Now play it for real" in run.messages[-1]
        out = run.call("play_passed_plan", note="try it")
        assert "(4 of 4 draws won) was played for real" in out, out
        assert "It did not win" in out and "the model is wrong" in out
        # Nothing passes on this model any more.
        out = _rehearse_for_real(run, plans[1])
        assert "did not win when it was played for real" in out
        assert run.call("play_passed_plan").startswith("ERROR: Refused")

    def learns(run: _HeldRun) -> None:
        assert "[level] 1/3" in run.messages[-1]
        _refit(run)
        out = _rehearse_for_real(run, plans[1])
        assert "stays open until the plan wins for real" in out, out
        out = run.call("play_passed_plan")
        assert "It won." in out and "the next level opens" in out, out
        assert "already won for real" in run.call("play_passed_plan")

    def plays_before_any_win(run: _HeldRun) -> None:
        assert "[level] 2/3" in run.messages[-1]
        out = _rehearse_for_real(run, plans[1])
        assert "opens only after such a plan wins for real" in out, out
        assert "It won." in run.call("play_passed_plan")

    def tests(run: _HeldRun) -> None:
        assert "[level] 3/3" in run.messages[-1]
        assert "this is a test level" in run.call("play_passed_plan")
        run.call("give_up", note="done")

    run = _HeldRun(
        tmp_path,
        [passes_and_loses, plays, learns, plays_before_any_win, tests],
        num_train_tasks=2,
        **_PLAYED)
    card = run.run.run()
    assert card.end_note == "done"
    first, second = card.levels[:2]
    assert [p["end"] for p in first.plan_plays] == ["neither", "won"]
    assert [p["steps"] for p in first.plan_plays] == [1, 2]
    assert first.plan_plays[1]["plan"] == "Wait(robot:robot)[2]"
    assert not first.opened_unproven and not first.held
    # The win, a reset and one step, a reset and two steps.
    assert (first.steps, first.held_steps, first.held_resets) == (7, 5, 2)
    # Played from an untouched start, it needs no reset.
    assert [p["end"] for p in second.plan_plays] == ["won"]
    assert (second.steps, second.resets) == (2, 0)
    assert not card.levels[2].plan_plays


@pytest.mark.slow
def test_a_plan_that_already_won_is_not_played_again(tmp_path: Any,
                                                     monkeypatch: Any) -> None:
    """A plan whose lines won an episode from its first step, in one request or
    in several, opens the level once it passes, also after a restart; a plan
    function counts after its own play, and other lines do not."""
    monkeypatch.setattr(belief_probe, "task_evaluator",
                        lambda task: _AnyStepWins(set(task.goal)))
    joined = "'Wait(robot:robot)[1]\\nWait(robot:robot)[1]'"

    def wins_in_pieces(run: _HeldRun) -> None:
        for _ in range(2):
            run.call("skills_invoke", skill="Wait(robot:robot)[1]")
        assert run.run.card.levels[0].held
        # Another plan, though it would end the same.
        out = _rehearse_for_real(run, "'Wait(robot:robot)[2]'")
        assert "stays open until the plan wins for real" in out, out
        raise _Killed()

    first = _HeldRun(tmp_path / "text", [wins_in_pieces], **_PLAYED)
    with pytest.raises(_Killed):
        first.run.run()

    def rehearses(run: _HeldRun) -> None:
        assert "[level] 1/2" in run.messages[-1]
        out = _rehearse_for_real(run, joined)
        assert "stop, and the next level opens" in out, out

    second = _HeldRun(tmp_path / "text", [rehearses],
                      auto_resume=True,
                      **_PLAYED)
    card = second.run.run()
    assert "[level] 2/2" in second.messages[-1]
    assert card.levels[0].steps == 3 and not card.levels[0].plan_plays

    function = ("def plan(view):\n"
                "    yield 'Wait(robot:robot)[1]'\n"
                "    yield 'Wait(robot:robot)[1]'\n")

    def plays_a_function(run: _HeldRun) -> None:
        run.win()
        assert "wins for real" in _rehearse_for_real(run, "plan", function)
        assert "It won." in run.call("play_passed_plan")
        # The model changes, and the same function passes on the new one.
        _refit(run)
        assert "stays open" in run.call("give_up", note="x")
        out = _rehearse_for_real(run, "plan")
        assert "stop, and the next level opens" in out, out

    third = _HeldRun(tmp_path / "function", [plays_a_function],
                     continual_plan_function=True,
                     **_PLAYED)
    card = third.run.run()
    assert "[level] 2/2" in third.messages[-1]
    assert [p["end"] for p in card.levels[0].plan_plays] == ["won"]


def test_an_unplayed_plan_does_not_outlast_the_hold(tmp_path: Any) -> None:
    """The hold still ends after its share of the steps, and the scorecard says
    that the passing plan was not played."""

    def passes(run: _HeldRun) -> None:
        run.win()
        run.rehearse(16)

    run = _HeldRun(tmp_path, [passes],
                   continual_training_play_passed_plan=True,
                   continual_training_hold_step_share=1e-6)
    card = run.run.run()
    assert "[level] 2/2" in run.messages[-1]
    assert "was not played for real" in card.levels[0].opened_unproven


@pytest.mark.slow
def test_a_give_up_first_plays_the_best_rehearsed_plan(
        tmp_path: Any, monkeypatch: Any) -> None:
    """Under continual_last_try a plan rehearsed through ``sim.run`` in one
    round is played by a give-up in a later one, and its win is the level's.

    The run gets one try, so a give-up on the next level ends it.

    Every episode is won at its second step.
    """
    monkeypatch.setattr(belief_probe, "task_evaluator",
                        lambda task: _SecondStepWins(set(task.goal)))

    def rehearses(run: _HeldRun) -> None:
        out = run.call(
            "run_python",
            code="sim.reset(current=True).run('Wait(robot:robot)[1]')\n"
            "sim.reset(current=True).run('Wait(robot:robot)[2]')\n"
            "print('rehearsed')")
        assert "rehearsed" in out, out

    def looks(run: _HeldRun) -> None:
        # The rehearsals of the last round are gone, the kept plans are not.
        # pylint: disable=protected-access
        ctx = run.approach._tool_context
        assert not ctx.live_rehearsals and len(ctx.last_try_plans) == 1
        assert run.run.card.levels[1].steps == 0

    def gives_up(run: _HeldRun) -> None:
        out = run.call("give_up", note="stuck")
        assert "4 of 4 draws won, 0 lost" in out, out
        assert "It won the level" in out

    def has_no_second_try(run: _HeldRun) -> None:
        rehearses(run)
        assert "Give-up recorded" in run.call("give_up", note="stuck again")

    run = _HeldRun(
        tmp_path,
        [_HeldRun.win, rehearses, looks, gives_up, has_no_second_try],
        num_test_tasks=2,
        continual_training_whole_plan_check=False,
        belief_joint_draws=4,
        continual_last_try=True,
        continual_max_idle_rounds=5)
    card = run.run.run()
    # The run has one try, on whichever test level it is used.
    assert card.end_note == "stuck again"
    assert card.levels[2].last_try is None and card.levels[2].steps == 0
    level = card.levels[1]
    assert level.won and level.steps == 2 and level.last_try is not None
    assert level.last_try["plan"] == "Wait(robot:robot)[2]"
    assert level.last_try["end"] == "won"
    assert card.levels[0].last_try is None


def _write_conditions(run: _HeldRun, code: str) -> None:
    # pylint: disable-next=protected-access
    base = run.approach._resolve_synthesis_paths().base
    with open(os.path.join(base, "predicates.py"), "w", encoding="utf-8") as f:
        f.write(code)


def test_a_won_training_level_waits_for_the_agents_conditions(
        tmp_path: Any) -> None:
    """Under continual_goal_conditions_check the last training level also waits
    until the recordings, or the agent's reason, settle every condition; a
    passing plan alone does not open the test level."""

    def wins_without_conditions(run: _HeldRun) -> None:
        out = run.win()
        assert "[check] You have won this level" in out
        assert "`GOAL` and `LOSING`" in out
        run.rehearse(16)

    def writes_them(run: _HeldRun) -> None:
        assert "`GOAL` and `LOSING`" in run.messages[-1]
        _write_conditions(run, _CONDITIONS)
        out = run.call("env_observe")
        assert "Not seen in your recordings: `Started` false" in out
        assert "Not seen" in run.call("give_up", note="enough")

    def gives_a_reason(run: _HeldRun) -> None:
        assert "`Started` false" in run.messages[-1]
        _write_conditions(run, _CONDITIONS + 'REASONS = {"Started": "always"}')
        assert "One passed: write your notes and stop" in run.call(
            "env_observe")

    def next_level(run: _HeldRun) -> None:
        assert "[level] 2/2" in run.messages[-1]
        assert "[untested]" not in run.messages[-1]
        run.call("give_up", note="done")

    run = _HeldRun(
        tmp_path,
        [wins_without_conditions, writes_them, gives_a_reason, next_level],
        continual_goal_conditions_check=True,
        continual_max_idle_rounds=5)
    card = run.run.run()
    assert len(run.messages) == 4 and card.end_note == "done"
    level = card.levels[0]
    assert level.won and not level.held and level.held_steps == 0
    assert not level.opened_untested and not level.opened_unproven


def test_untested_conditions_open_the_level_when_the_hold_ends(
        tmp_path: Any) -> None:
    """The hold's own limit also ends the wait for the conditions, and the test
    level says which were left."""

    def wins(run: _HeldRun) -> None:
        _write_conditions(run, _CONDITIONS)
        run.win()
        run.rehearse(16)
        out = run.call("env_observe")
        assert "a whole plan passed, but conditions of yours are still " \
            "untested: Started false" in out
        assert "no whole plan has passed" not in out

    def next_level(run: _HeldRun) -> None:
        assert "[level] 2/2" in run.messages[-1]
        assert "[untested]" in run.messages[-1]
        assert "conditions of yours untested: Started false" in \
            run.messages[-1]
        assert "[unproven]" not in run.messages[-1]
        run.call("give_up", note="done")

    run = _HeldRun(tmp_path, [wins, next_level],
                   continual_goal_conditions_check=True,
                   continual_training_hold_step_share=1e-6,
                   continual_max_idle_rounds=5)
    card = run.run.run()
    assert card.levels[0].opened_untested == "Started false"
    assert card.end_note == "done"


@pytest.mark.parametrize("limit", ["steps", "idle", "time"])
def test_a_held_level_ends_the_run_with_the_budget(tmp_path: Any,
                                                   limit: str) -> None:
    """Nothing but a passing plan opens the next level: a run that uses up its
    steps, its idle rounds or its time while the level is held ends there, with
    the win as it was recorded."""

    def works_on(run: _HeldRun) -> None:
        if limit == "steps":
            for _ in range(4):
                run.call("env_reset", note="more")
        elif limit == "time":
            # Model work without a step.
            run.run.card.wall_clock_cap = 0.0

    overrides: Dict[str, Any] = {"continual_max_idle_rounds": 2}
    if limit == "steps":
        overrides["continual_steps_per_level"] = 3
    run = _HeldRun(tmp_path, [lambda run: run.win()] + [works_on] * 4,
                   **overrides)
    card = run.run.run()
    assert card.end_reason == {
        "steps": "step_cap",
        "idle": "agent_ended",
        "time": "wall_clock_cap",
    }[limit]
    assert card.end_note.startswith(HELD_NOTE)
    assert card.levels_completed == 1 and not card.levels[1].attempted
    level = card.levels[0]
    assert level.won and level.held and level.won_at_step == 2


def test_a_hold_ends_after_its_share_of_the_steps(tmp_path: Any) -> None:
    """Under continual_training_hold_step_share a level whose plans never pass
    opens the next one once the run has used that share of its steps, so a test
    level always gets the rest: real requests are refused from then on, the
    agent hears that no plan passed, on both levels, and the scorecard keeps
    how far it was."""

    def wins(run: _HeldRun) -> None:
        out = run.win()
        assert "The next level opens once one whole plan" in out
        run.rehearse(13)

    def spends(run: _HeldRun) -> None:
        # Steps 3 to 5 of the 10: half of the run's steps.
        out = run.call("env_reset", note="more")
        assert "The next level opens once one whole plan" in out
        out = run.win()
        assert "no more real steps are possible here" in out
        assert "won in 13 of 16 draws and lost 0" in out
        refused: Dict[str, Dict[str, Any]] = {
            "env_reset": {
                "note": "more"
            },
            "env_step": {
                "action": [0.0]
            },
            "skills_invoke": {
                "skill": "x"
            },
            "skills_execute_plan": {
                "plan": "x"
            },
            "give_up": {
                "note": "x"
            },
        }
        for name, args in refused.items():
            out = run.call(name, **args)
            assert out.startswith("ERROR: Refused: [check]"), (name, out)
            assert "Nothing was charged" in out
        assert run.run.card.total_steps == 5

    def tests(run: _HeldRun) -> None:
        assert "[level] 2/2" in run.messages[-1]
        assert "[unproven]" in run.messages[-1]
        assert "won in 13 of 16 draws and lost 0" in run.messages[-1]
        assert "5 remaining" in run.messages[-1]
        run.call("give_up", note="done")

    run = _HeldRun(tmp_path, [wins, spends, tests],
                   continual_steps_per_level=5,
                   continual_training_hold_step_share=0.5)
    card = run.run.run()
    assert len(run.messages) == 3 and card.end_note == "done"
    level = card.levels[0]
    assert level.won and not level.held and level.won_at_step == 2
    assert "13 of 16" in level.opened_unproven
    assert card.levels[1].attempted and not card.levels[1].opened_unproven


def test_a_stall_in_the_hold_opens_the_next_level(tmp_path: Any) -> None:
    """With a hold that can end, an agent that stops working on a held level
    moves on; a plan that passes leaves no note, also late in the run."""

    def idles(run: _HeldRun) -> None:
        assert "[level] 1/2" in run.messages[-1]

    run = _HeldRun(tmp_path / "idle", [lambda run: run.win(), idles, idles],
                   continual_max_idle_rounds=2,
                   continual_training_hold_step_share=0.5)
    card = run.run.run()
    assert "[level] 2/2" in run.messages[-1] and len(run.messages) == 4
    assert "No whole plan was rehearsed" in card.levels[0].opened_unproven
    assert "[unproven]" in run.messages[-1]

    def passes_late(run: _HeldRun) -> None:
        run.win()
        assert "no more real steps" in run.call("env_observe")
        run.rehearse(16)
        assert "One passed: write your notes" in run.call("env_observe")

    run = _HeldRun(tmp_path / "late", [passes_late],
                   continual_steps_per_level=2,
                   continual_training_hold_step_share=0.5)
    card = run.run.run()
    assert "[level] 2/2" in run.messages[-1]
    assert "[unproven]" not in run.messages[-1]
    assert card.levels[0].opened_unproven == ""


@pytest.mark.parametrize("reset", [False, True])
def test_a_hold_survives_a_restart(tmp_path: Any, reset: bool) -> None:
    """A run stopped while its won level is held resumes on that level, held,
    at the win or in an episode after it."""

    def stopped(run: _HeldRun) -> None:
        run.win()
        if reset:
            run.call("env_reset", note="more")
            run.step()
        raise _Killed()

    first = _HeldRun(tmp_path, [stopped])
    with pytest.raises(_Killed):
        first.run.run()

    def resumes(run: _HeldRun) -> None:
        assert "[level] 1/2" in run.messages[-1]
        assert "[check] You have won this level" in run.messages[-1]
        run.rehearse(16)

    second = _HeldRun(tmp_path, [resumes], auto_resume=True)
    assert second.run.card.levels[0].held
    card = second.run.run()
    assert "[level] 2/2" in second.messages[-1]
    level = card.levels[0]
    assert level.won and not level.held and level.won_at_step == 2
    assert level.resumes == 1 and level.harness_resets == 0
    assert (level.held_steps, level.held_resets) == ((2, 1) if reset else
                                                     (0, 0))


def test_a_win_opens_the_next_level_without_the_check(tmp_path: Any) -> None:
    """With the flag off, or in an arm without joint draws, a win ends the
    level as it always did."""
    unchecked: List[Dict[str, Any]] = [{
        "continual_training_whole_plan_check":
        False
    }, {
        "belief_joint_draws": 0
    }]
    for k, off in enumerate(unchecked):
        run = _HeldRun(tmp_path / str(k), [lambda run: run.win()], **off)
        card = run.run.run()
        assert len(run.messages) == 2
        assert "[level] 2/2" in run.messages[-1]
        assert "[check]" not in run.messages[-1]
        level = card.levels[0]
        assert level.won and not level.held and level.steps == 2


def _range_checks(missed: int = 0) -> List[prediction_range.Check]:
    """Five different motions of a goal object, the newest ``missed`` of them
    outside their draws."""
    checks = []
    for k in range(5):
        end = 0.1 * 2**k
        bad = k >= 5 - missed
        checks.append(
            prediction_range.Check(
                "line 1 (Roll)", "ball.x", 0.0, end + (0.02 if bad else 0.0),
                end, end, 16,
                prediction_range.OUTSIDE if bad else prediction_range.INSIDE,
                True))
    return checks


def test_a_won_training_level_waits_for_predicted_motions(
        tmp_path: Any) -> None:
    """Under continual_prediction_training_bar the last training level also
    waits until the newest different motions were predicted; a passing plan
    alone does not open the test level, and the fifth good motion does."""

    def wins(run: _HeldRun) -> None:
        out = run.win()
        assert "[check] You have won this level" in out
        assert "has not yet predicted enough" in out
        assert "0 of the 5 needed different motions" in out
        run.rehearse(16)
        ctx = run.approach._tool_context  # pylint: disable=protected-access
        ctx.range_checks.extend(_range_checks(missed=2))
        out = run.call("give_up", note="enough")
        assert "2 of your last 5 checked motions were not predicted" in out

    def predicts(run: _HeldRun) -> None:
        assert "were not predicted" in run.messages[-1]
        ctx = run.approach._tool_context  # pylint: disable=protected-access
        ctx.range_checks.extend(_range_checks())
        assert "One passed: write your notes and stop" in run.call(
            "env_observe")

    def next_level(run: _HeldRun) -> None:
        assert "[level] 2/2" in run.messages[-1]
        assert "[untested]" not in run.messages[-1]
        run.call("give_up", note="done")

    run = _HeldRun(tmp_path, [wins, predicts, next_level],
                   continual_prediction_range_check=True,
                   continual_prediction_training_bar=True,
                   continual_max_idle_rounds=5)
    card = run.run.run()
    assert len(run.messages) == 3 and card.end_note == "done"
    level = card.levels[0]
    assert level.won and not level.held
    assert not level.opened_untested and not level.opened_unproven


def test_unpredicted_motions_open_the_level_when_the_hold_ends(
        tmp_path: Any) -> None:
    """The hold's own limit also ends the wait for predicted motions, and the
    test level says what was left."""

    def wins(run: _HeldRun) -> None:
        run.win()
        run.rehearse(16)
        out = run.call("env_observe")
        assert "a whole plan passed, but this is still open: 0 of the 5 " \
            "needed different motions were checked" in out

    def next_level(run: _HeldRun) -> None:
        assert "[level] 2/2" in run.messages[-1]
        assert "[untested]" in run.messages[-1]
        assert "0 of the 5 needed different motions" in run.messages[-1]
        run.call("give_up", note="done")

    run = _HeldRun(tmp_path, [wins, next_level],
                   continual_prediction_range_check=True,
                   continual_prediction_training_bar=True,
                   continual_training_hold_step_share=1e-6,
                   continual_max_idle_rounds=5)
    card = run.run.run()
    assert "0 of the 5 needed" in card.levels[0].opened_untested
    assert card.end_note == "done"
