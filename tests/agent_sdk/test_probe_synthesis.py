"""Tests for the synthesis-phase behavior of the ``sim`` probe.

Covers the ``ctx.probe_option_model_provider`` hook: model resolution
(candidate provider vs. the solve-phase ``ctx.option_model`` fallback),
the current-level default of ``reset``, ``task`` and the goal queries,
the provider's load/cache glue, the values an unfitted candidate starts
at, the fit's scope, and the phase-appropriate tool description.
"""
# pylint: disable=protected-access
from __future__ import annotations

from typing import Dict, List, cast

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe, \
    build_probe_namespace
from predicators.agent_sdk.tools import ToolContext, _ParamsView, \
    create_mcp_tools
from predicators.agent_sdk.tools.synthesis import fit_scope
from predicators.approaches.agent_sim_learning_approach import \
    AgentSimLearningApproach
from predicators.approaches.synthesis_validation import edited_declarations
from predicators.code_sim_learning.fit_space import FitResult, ParamSpec
from predicators.option_model import _OptionModelBase
from predicators.structs import Dataset, Object, State, Task, Type


def _tiny_task() -> Task:
    obj_type = Type("thing", ["x"])
    obj = Object("thing0", obj_type)
    return Task(State({obj: np.array([0.0], dtype=np.float32)}), set())


def _fake_model() -> _OptionModelBase:
    """An opaque sentinel standing in for an option model."""
    return cast(_OptionModelBase, object())


def test_probe_model_resolution_prefers_provider() -> None:
    """With no provider the probe runs ctx.option_model (solve phase); with a
    provider installed it runs the provider's model and never touches
    ctx.option_model (synthesis phase)."""
    stale = _fake_model()
    candidate = _fake_model()
    ctx = ToolContext()
    ctx.option_model = stale
    sim = BeliefProbe(ctx)
    assert sim._option_model() is stale

    ctx.probe_option_model_provider = lambda: candidate
    assert sim._option_model() is candidate

    # Provider errors (e.g. no loadable simulator.py yet) surface to the
    # caller instead of falling back to the stale model.
    def _no_candidate() -> _OptionModelBase:
        raise RuntimeError("no candidate simulator yet")

    ctx.probe_option_model_provider = _no_candidate
    with pytest.raises(RuntimeError, match="no candidate simulator"):
        sim._option_model()


def test_probe_reset_defaults_to_the_current_level() -> None:
    """Continual play binds ctx.current_task to the level in progress, so a
    plain reset() stages it with or without a candidate model; task_idx indexes
    the levels reached so far.

    A guard that required task_idx with a candidate model sent agents on
    a test level to task_idx=0, the first training level, in the Sept
    21, 2026 from-assets pilot.
    """
    first, current = _tiny_task(), _tiny_task()
    ctx = ToolContext()
    ctx.train_tasks = [first, current]
    ctx.current_task = current
    for provider in (None, _fake_model):
        ctx.probe_option_model_provider = provider
        sim = BeliefProbe(ctx)
        sim.reset()
        assert sim._base_task is current
        sim.reset(task_idx=0)
        assert sim._base_task is first
        with pytest.raises(ValueError, match="levels reached so far"):
            sim.reset(task_idx=2)


def test_candidate_probe_model_provider_glue(tmp_path) -> None:
    """The provider gates on a loadable simulator.py, caches by content hash,
    rebuilds on change, and NEVER fits: the candidate runs at carried-over.

    / declared values (status UNFITTED) until a canonical ``sim.fit``
    publishes through ``_publish_probe_fit``, after which the next probe
    runs at the fitted values (status fitted).

    Exercises the real ``_make_candidate_probe_model_provider`` and the
    real file loader; only the option-model build layer below
    ``build_candidate_option_model`` is stubbed.
    """
    # The status text reads CFG: an earlier test's flags must not leak in.
    utils.reset_config({})
    approach = object.__new__(AgentSimLearningApproach)
    approach._fitted_params = {}
    approach._latent_init = None
    approach._offline_dataset = Dataset([])
    approach._online_trajectories = []
    approach._tool_context = ToolContext()
    setattr(approach, "_build_combined_simulator", lambda learned: learned)
    setattr(approach, "_build_option_model", lambda sim: ("model", sim))

    simulator_file = str(tmp_path / "simulator.py")
    provider = approach._make_candidate_probe_model_provider(simulator_file,
                                                             trajectories=[])

    # No file yet: hard error, never a fallback model.
    with pytest.raises(RuntimeError, match="no candidate simulator yet"):
        provider()

    # Broken file: hard error too.
    with open(simulator_file, "w", encoding="utf-8") as f:
        f.write("RESIDUAL_RULES = None\n")
    with pytest.raises(RuntimeError, match="failed to load"):
        provider()

    valid = ("def _rule(state, updates, params):\n"
             "    return updates\n"
             "RESIDUAL_RULES = [_rule]\n"
             "PARAM_SPECS = [ParamSpec('k', 1.0, lo=0.0, hi=2.0)]\n"
             "RESIDUAL_FEATURES = {'thing': ['x']}\n")
    with open(simulator_file, "w", encoding="utf-8") as f:
        f.write(valid)
    model = provider()
    # No implicit fit: declared init value, and the status says so.
    assert approach._fitted_params == {"k": 1.0}
    status = approach._tool_context.probe_param_status
    assert status is not None and status.startswith("UNFITTED")

    # Unchanged content: cached, no rebuild.
    assert provider() is model

    # A canonical sim.fit publishes: the next probe runs at the fitted
    # value without fitting again, and the status flips.
    approach._publish_probe_fit({"k": 1.7}, "cycle_000_vers_002",
                                simulator_file)
    model2 = provider()
    assert model2 is not model
    assert approach._fitted_params == {"k": 1.7}
    assert approach._tool_context.probe_param_status == \
        "fitted (cycle_000_vers_002)"

    # A rejected fit remains unvalidated through rebuild and cache reuse.
    approach._publish_probe_fit({"k": 1.0},
                                "rejected",
                                simulator_file,
                                pinned=True,
                                coverage=(0, 3))
    provider()
    assert approach._tool_context.probe_param_status.startswith("UNVALIDATED")
    assert "0/3" in approach._tool_context.probe_param_status
    provider()
    assert approach._tool_context.probe_param_status.startswith("UNVALIDATED")
    approach._publish_probe_fit({"k": 1.7},
                                "partial",
                                simulator_file,
                                coverage=(2, 3))
    provider()
    assert approach._tool_context.probe_param_status.startswith("PARTIAL FIT")
    assert "2/3" in approach._tool_context.probe_param_status

    # Changed content that keeps the declarations: rebuilt UNFITTED,
    # carrying the last fit's value for a param that still exists inside
    # its box.
    with open(simulator_file, "w", encoding="utf-8") as f:
        f.write(valid + "# an edit elsewhere\n")
    assert provider() is not model2
    assert approach._fitted_params == {"k": 1.7}
    status = approach._tool_context.probe_param_status
    assert status is not None and status.startswith("UNFITTED")

    # An edited declared value takes effect over the carried one.
    with open(simulator_file, "w", encoding="utf-8") as f:
        f.write(valid.replace("1.0, lo", "1.5, lo"))
    provider()
    assert approach._fitted_params == {"k": 1.5}

    # A param renamed away falls back to its declared init value.
    with open(simulator_file, "w", encoding="utf-8") as f:
        f.write(valid.replace("'k'", "'k2'").replace("1.0, lo", "0.3, lo"))
    provider()
    assert approach._fitted_params == {"k2": 0.3}

    # The file a fit was published for runs at that fit again after an
    # edit of its declaration is reverted.
    with open(simulator_file, "w", encoding="utf-8") as f:
        f.write(valid)
    provider()
    approach._publish_probe_fit({"k": 1.2},
                                "cycle_000_vers_009",
                                simulator_file,
                                fit_result=FitResult(["k"], np.array([[1.2]]),
                                                     np.array([0.0])))
    with open(simulator_file, "w", encoding="utf-8") as f:
        f.write(valid.replace("1.0, lo", "0.4, lo"))
    provider()
    assert approach._fitted_params == {"k": 0.4}
    with open(simulator_file, "w", encoding="utf-8") as f:
        f.write(valid)
    provider()
    assert approach._fitted_params == {"k": pytest.approx(1.2)}


def test_probe_descriptions_follow_phase() -> None:
    """The probe surface follows the session: the exploration run_python
    carries the belief-simulator wording, the synthesis run_python the
    candidate-simulator wording, and neither names the removed submit tools."""
    utils.reset_config({})

    def _desc(ctx: ToolContext) -> str:
        (tool, ) = (t for t in create_mcp_tools(ctx, ["run_python"])
                    if getattr(t, "name", "") == "run_python")
        description = getattr(tool, "description", "")
        assert description
        return description

    solve_desc = _desc(ToolContext())
    assert "belief simulator" in solve_desc
    assert "skills_execute_plan" in solve_desc
    assert "submit_plan" not in solve_desc
    # The solve namespace also carries the recorded real trajectories.
    assert "trajectories" in solve_desc
    assert "describe_trajectory" in solve_desc

    def _run_python_desc() -> str:
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.tools import create_synthesis_tools
        toolkit = create_synthesis_tools(exec_ns={},
                                         base_pred_triples=[],
                                         inferred_residual_features={},
                                         simulator_file="/dev/null",
                                         versions_dir="/dev/null")
        (run_python, ) = (t for t in toolkit.tools
                          if getattr(t, "name", "") == "run_python")
        description = getattr(run_python, "description", "")
        assert description
        return description

    synth_desc = _run_python_desc()
    assert "CANDIDATE simulator" in synth_desc
    assert "the current level by default" in synth_desc
    assert "task_idx is required" not in synth_desc
    assert "sim.fit" in synth_desc
    assert "sim.residuals" in synth_desc
    # The fit/refine/forward-run protocol replaced the old validation
    # tool, and the probe is unconditional in synthesis sessions.
    assert "evaluate_plan_refinement" not in synth_desc
    assert "submit_plan" not in synth_desc


def test_probe_namespace_contract() -> None:
    """The solve exec namespace carries the probe, numpy, and the recorded.

    real trajectories (read-only evidence) - and deliberately nothing
    evaluator-shaped or authoring-shaped (those are synthesis-role; see
    build_probe_namespace).
    """
    utils.reset_config({})
    ctx = ToolContext()
    ns = build_probe_namespace(ctx)
    assert {"sim", "BeliefProbe", "np", "trajectories", "describe_trajectory"
            } <= set(ns)
    assert "evaluate_trajectory" not in ns
    assert "Predicate" not in ns
    assert "ParamSpec" not in ns

    # No data collected yet: the digest helper says so instead of
    # crashing cryptically.
    with pytest.raises(ValueError, match="No trajectories"):
        ns["describe_trajectory"](0)


def test_probe_task_digest() -> None:
    """sim.task() describes the current level under its index in every session,
    and only advertises the is_goal_state query with a candidate model, whose
    exec namespace binds it."""
    utils.reset_config({})
    first, current = _tiny_task(), _tiny_task()
    ctx = ToolContext()
    ctx.train_tasks = [first, current]
    ctx.current_task = current
    sim = BeliefProbe(ctx)

    solve_digest = sim.task()
    assert solve_digest.startswith("Task 1 (current level):")
    assert "thing0:thing" in solve_digest
    assert "is_goal_state" not in solve_digest
    assert sim.task(0).startswith("Task 0:")
    with pytest.raises(ValueError, match="Invalid task_idx"):
        sim.task(3)

    ctx.probe_option_model_provider = _fake_model
    synth_digest = sim.task()
    assert synth_digest.startswith("Task 1 (current level):")
    assert "is_goal_state(state, 1)" in synth_digest
    assert "is_goal_state(state, 0)" in sim.task(0)


def test_probe_fit_gating_and_delegation() -> None:
    """sim.fit delegates to ctx.probe_fit_provider in synthesis sessions and
    raises in solve sessions (the deployed belief model is fixed there)."""
    utils.reset_config({})
    ctx = ToolContext()
    sim = BeliefProbe(ctx)
    with pytest.raises(RuntimeError, match="unavailable in this session"):
        sim.fit()

    calls: dict = {}

    def _provider(path=None, traj_idxs=None, fixed=None) -> str:
        calls.update(path=path, traj_idxs=traj_idxs, fixed=fixed)
        return "[cycle_000_vers_000] fit report"

    ctx.probe_fit_provider = _provider
    out = sim.fit(traj_idxs=[0], fixed={"k": 1.0})
    assert out == "[cycle_000_vers_000] fit report"
    assert calls == {"path": None, "traj_idxs": [0], "fixed": {"k": 1.0}}


def test_probe_residuals_gating_and_delegation() -> None:
    """sim.residuals delegates to ctx.probe_residuals_provider in synthesis
    sessions and raises in solve sessions (no candidate simulator to score)."""
    utils.reset_config({})
    ctx = ToolContext()
    sim = BeliefProbe(ctx)
    with pytest.raises(RuntimeError, match="unavailable in this session"):
        sim.residuals()

    calls: dict = {}

    def _provider(**kwargs) -> str:
        calls.update(kwargs)
        return "[cycle_000_vers_000] residual report"

    ctx.probe_residuals_provider = _provider
    out = sim.residuals(max_transitions=5, fit_params=True)
    assert out == "[cycle_000_vers_000] residual report"
    assert calls == {
        "max_transitions": 5,
        "abs_tol": 1e-4,
        "rel_tol": 1e-3,
        "num_worst_examples": 3,
        "fit_params": True,
        "path": None,
        "rollout": False,
        "sweep_num_points": 6,
        "sweep_params": None,
        "phys_params": None,
    }
    calls.clear()
    sim.residuals(rollout=True, sweep_params=["lateral_friction"])
    assert calls["rollout"] is True
    assert calls["sweep_params"] == ["lateral_friction"]
    calls.clear()
    sim.residuals(rollout=True, phys_params={"lateral_friction": 0.3})
    assert calls["phys_params"] == {"lateral_friction": 0.3}


def test_probe_run_reports_subgoal_divergence() -> None:
    """ProbeResult renders per-step SUBGOAL NOT REACHED lines, so a single
    continuous sim.run of a refined plan is the forward-validation pass."""
    # pylint: disable-next=import-outside-toplevel
    from predicators.agent_sdk.belief_probe import ProbeResult
    step = {
        "option": "Place(robot)[0.1]",
        "num_actions": 7,
        "failure": None,
        "added": [],
        "deleted": [],
        "subgoals_missing": ["WidgetAtFixture(widget0, fixture0)"],
        "image": None,
    }
    task = _tiny_task()
    result = ProbeResult([step], False, [], task.init, [], states=[task.init])
    rendered = repr(result)
    assert "SUBGOAL NOT REACHED: {WidgetAtFixture(widget0, fixture0)}" \
        in rendered
    # The rollout's states ride on the result for evaluate_trajectory.
    assert result.states == [task.init]


def test_params_view_missing_key_names_available_parameters() -> None:
    """A dangling params[...] reference (spec deleted or never declared) names
    the missing key and the available parameters instead of advising a
    sim.fit() that cannot fix it (run_20260829 cycle 1: an agent deleted
    ParamSpec("butt_gap_tol") while a predicate still read it and burned turns
    on the old "call sim.fit()" advice)."""
    view = _ParamsView({"k": 1.0, "gap": 0.2})
    assert view["k"] == 1.0
    with pytest.raises(KeyError) as excinfo:
        view["butt_gap_tol"]  # pylint: disable=pointless-statement
    msg = str(excinfo.value)
    assert "butt_gap_tol" in msg
    assert "gap, k" in msg
    assert "ParamSpec" in msg
    assert "before any parameter fit" not in msg


def test_goal_queries_default_to_the_current_level() -> None:
    """is_goal_state and evaluate_trajectory score the level in progress unless
    given an index: a default of 0 scored test-level plans against the first
    training level's goal."""
    first, current = _tiny_task(), _tiny_task()
    approach = object.__new__(AgentSimLearningApproach)
    approach._train_tasks = [first, current]
    approach._tool_context = ToolContext()
    approach._tool_context.current_task = current
    assert approach._level_task(None) is current
    assert approach._level_task(0) is first
    with pytest.raises(ValueError, match="levels reached so far"):
        approach._level_task(2)
    # With no level bound, the first task, as before.
    approach._tool_context.current_task = None
    assert approach._level_task(None) is first


class _DeclaredFriction:
    """A loaded subclass model's declarations (only the specs are read)."""
    AGENT_PARAM_SPECS = [
        ParamSpec("friction", 0.7, lo=0.2, hi=3.0),
        ParamSpec("mass", 0.1, lo=0.01, hi=1.0),
    ]


class _EditedFriction:
    AGENT_PARAM_SPECS = [
        ParamSpec("friction", 3.0, lo=0.2, hi=3.0),
        ParamSpec("mass", 0.1, lo=0.01, hi=1.0),
    ]


def test_edited_declarations_take_effect_over_carried_values() -> None:
    """A newly loaded model keeps a carried value while its declared init_value
    is unchanged, starts an edited one at the new value, and the file the last
    fit was published for runs at that fit's values.

    Carrying regardless ran a Domino friction sweep by edits at the old
    value, with identical rollouts (from-assets pilot, Sept 21, 2026).
    """
    assert edited_declarations(
        _DeclaredFriction.AGENT_PARAM_SPECS,
        _EditedFriction.AGENT_PARAM_SPECS) == ["friction"]
    approach = object.__new__(AgentSimLearningApproach)
    approach._identified_physical_params = {"friction": 1.1, "mass": 0.2}
    approach._choose_starting_values(_DeclaredFriction, _EditedFriction,
                                     "edited")
    assert approach._identified_physical_params == {"mass": 0.2}
    # An unchanged declaration keeps carrying.
    approach._choose_starting_values(_EditedFriction, _EditedFriction,
                                     "edited again")
    assert approach._identified_physical_params == {"mass": 0.2}
    # Reverting to the file the last fit was published for restores it.
    approach._probe_fit_state().update(digest="fitted",
                                       applied_physical={
                                           "friction": 1.1,
                                           "mass": 0.2
                                       })
    approach._choose_starting_values(_EditedFriction, _DeclaredFriction,
                                     "fitted")
    assert approach._identified_physical_params == {
        "friction": 1.1,
        "mass": 0.2
    }


def test_fit_scope_falls_back_from_an_empty_declaration() -> None:
    """An empty RESIDUAL_FEATURES gives the fit nothing to score (every segment
    read as unexplainable, RMS inf), so the fit scores the inferred features of
    the scene's objects and says so; a declared scope is used as written."""
    inferred: Dict[str, List[str]] = {
        "domino": ["x", "yaw"],
        "robot": ["fingers", "x"],
        "table": []
    }
    assert fit_scope({"domino": ["z"]}, inferred) == ({
        "domino": ["z"]
    }, "declared")
    for empty in ({}, {"domino": []}):
        scope, note = fit_scope(empty, inferred)
        # The commanded robot only dilutes a fit of the scene's physics.
        assert scope == {"domino": ["x", "yaw"]}
        assert note == "inferred (RESIDUAL_FEATURES is empty): domino: x, yaw"
    scope, note = fit_scope(None, {})
    assert scope == {}
    assert note == ("inferred (RESIDUAL_FEATURES not declared): no recorded "
                    "feature changed")
