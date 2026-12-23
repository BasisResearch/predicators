"""Tests for ``BeliefProbe.run(physics_sweep=True)``.

The sweep re-runs a plan once per identified-physical-parameter grid
point, each on a fresh env at the base planner seed, so the agent can
find interior failure holes BEFORE executing the plan
(run_20260724_140531: a plan passed both +-1-sigma endpoints and failed
deterministically at the true value between them).
"""
import contextlib
# pylint: disable=protected-access
import dataclasses
import time

import numpy as np
import pytest
from gym.spaces import Box

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe, ProbeBudgetExceeded
from predicators.agent_sdk.tools import ToolContext
from predicators.observation_belief import smooth_frames
from predicators.observation_noise import ObservationNoise
from predicators.structs import Action, GroundAtom, LowLevelTrajectory, \
    Object, ParameterizedOption, Predicate, State, Task, Type

_block_type = Type("block", ["x"])
_block = Object("block0", _block_type)
_ReachedHi = Predicate("ReachedHi", [_block_type],
                       lambda s, o: s.get(o[0], "x") >= 0.9)


def _noop_policy(_s, _m, _o, _p):
    return Action(np.zeros(1, dtype=np.float32))


_Move = ParameterizedOption(
    "Move",
    types=[_block_type],
    params_space=Box(low=np.array([0.0], dtype=np.float32),
                     high=np.array([1.0], dtype=np.float32)),
    policy=_noop_policy,
    initiable=lambda _s, _m, _o, _p: True,
    terminal=lambda _s, _m, _o, _p: False,
)


class _PhysicsHoleModel:
    """Fake option model with a failure hole in its physics parameter.

    Move applies its parameter unless ``friction`` sits inside the
    (0.49, 0.51) hole - emulating the speckled success band of
    run_20260724_140531, where a design passed both +-1-sigma endpoints
    and failed at the true value between them.
    """

    last_execution_failure = None

    def __init__(self):
        self.num_calls = 0
        self.friction = 0.4746
        self.last_trajectory = None

    def get_next_state_and_num_actions(self, state, option):
        """Roll the option forward one step, counting the call."""
        self.num_calls += 1
        nxt = state.copy()
        if len(option.params) and not 0.49 < self.friction < 0.51:
            nxt.set(_block, "x", float(option.params[0]))
        self.last_trajectory = LowLevelTrajectory(
            [state, nxt], [Action(np.zeros(1, dtype=np.float32))])
        return nxt, 1


def _make_ctx(points):
    init = State({_block: np.array([0.0], dtype=np.float32)})
    goal = {GroundAtom(_ReachedHi, [_block])}
    task = Task(init, goal)
    model = _PhysicsHoleModel()
    ctx = ToolContext(
        types={_block_type},
        predicates={_ReachedHi},
        processes=set(),
        options={_Move},
        train_tasks=[task],
        example_state=init,
        option_model=model,
        current_task=task,
    )
    scope_overrides = []

    @contextlib.contextmanager
    def _scope(physical_overrides=None):
        scope_overrides.append(physical_overrides)
        prev = model.friction
        if physical_overrides:
            model.friction = physical_overrides["friction"]
        try:
            yield
        finally:
            model.friction = prev

    ctx.validation_env_scope = _scope
    ctx.physics_margin_provider = lambda: list(points)
    return ctx, model, scope_overrides


def test_physics_sweep_reports_interior_hole():
    """One rollout per point (fitted first), failures called out."""
    utils.reset_config({})
    points = [{"friction": mu} for mu in (0.43, 0.48, 0.5, 0.52)]
    ctx, _, scope_overrides = _make_ctx(points)
    sim = BeliefProbe(ctx)
    sim.reset()
    res = sim.run("Move(block0:block)[0.95]", render=False, physics_sweep=True)
    # Fitted reference point + one per provider point, in order.
    assert scope_overrides == [None] + points
    assert [p["params"] for p in res.points] == [None] + points
    assert res.successes == 4
    assert [p["goal_reached"] for p in res.points] == \
        [True, True, True, False, True]
    text = res.text
    assert "Physics sweep: 4/5 points reached the goal" in text
    assert "friction=0.5: goal NOT reached" in text
    # A failing point triggers the non-monotonicity guidance.
    assert "fails INSIDE the identified-parameter uncertainty range" in text
    # The sweep is a measurement, not navigation: state is unchanged.
    assert sim._require_state().get(_block, "x") == 0.0
    assert ctx.attempt_rollout_count == 5


@pytest.mark.parametrize("mode", [{}, {"trials": 2}, {"physics_sweep": True}])
def test_rollout_budget_uses_live_protocol_allowance(mode):
    """All rollout modes warn against remaining real steps, not CFG.horizon."""
    utils.reset_config({"horizon": 0})
    ctx, _, _ = _make_ctx([{"friction": .48}])
    remaining = [10]
    ctx.execution_step_budget_provider = lambda: remaining[0]
    sim = BeliefProbe(ctx).reset()
    result = sim.run("Move(block0:block)[0.95]", render=False, **mode)
    assert "step budget" not in result.text
    remaining[0] = 0
    sim.reset()
    result = sim.run("Move(block0:block)[0.95]", render=False, **mode)
    assert "execution step budget (0" in result.text


@pytest.mark.parametrize("flag,value", [("trials", 2), ("physics_sweep", True),
                                        ("belief_draws", 2)])
def test_rollout_modes_refuse_a_missing_model_before_forking(
        flag, value, monkeypatch):
    """Each mode that forks rollout children resolves the probe's model first.

    A model that cannot load, such as an arm's before its simulator.py
    exists, refuses once, with no child forked and no world built.
    """
    utils.reset_config({
        "continual_obs_noise_position": 0.01,
        "continual_obs_noise_declared": True,
    })
    ctx, _, scope_overrides = _make_ctx([{"friction": .48}])
    loads = []

    def no_world():
        loads.append("model")
        raise RuntimeError("`sim` has no world yet")

    forked = []

    def prefetch(jobs, label):
        forked.append(label)
        return [None] * len(jobs)

    ctx.probe_option_model_provider = no_world
    ctx.probe_validation_env_scope = ctx.validation_env_scope
    monkeypatch.setattr("predicators.agent_sdk.belief_probe.prefetch_parallel",
                        prefetch)
    sim = BeliefProbe(ctx).reset()
    with pytest.raises(RuntimeError, match="has no world yet"):
        sim.run("Move(block0:block)[0.95]", render=False, **{flag: value})
    assert loads == ["model"]
    assert not forked and not scope_overrides
    utils.reset_config({})


def test_physics_sweep_straddle_arms_the_probe_trigger():
    """Under the interval belief a mixed sweep is reported as the interval
    straddling the plan's success boundary, with the passing and failing
    ranges, and arms adaptive info-seeking; off, the sweep reads as before."""
    points = [{"friction": mu} for mu in (0.43, 0.48, 0.5, 0.52)]
    utils.reset_config({"code_sim_learning_interval_belief": True})
    ctx, _, _ = _make_ctx(points)
    sim = BeliefProbe(ctx)
    sim.reset()
    res = sim.run("Move(block0:block)[0.95]", render=False, physics_sweep=True)
    assert "straddles this plan's success boundary" in res.text
    assert ("3/4 interval points passed; friction: passes on [0.43, 0.48], "
            "fails at 0.5, passes at 0.52") in res.text
    assert ctx.param_sensitive_refusal_pending
    utils.reset_config({"code_sim_learning_interval_belief": False})
    ctx_off, _, _ = _make_ctx(points)
    sim_off = BeliefProbe(ctx_off)
    sim_off.reset()
    res_off = sim_off.run("Move(block0:block)[0.95]",
                          render=False,
                          physics_sweep=True)
    assert "straddles" not in res_off.text
    assert not ctx_off.param_sensitive_refusal_pending


def test_physics_sweep_all_pass_has_no_hole_guidance():
    """A clean sweep reports plainly, without the failure guidance."""
    utils.reset_config({})
    points = [{"friction": mu} for mu in (0.43, 0.52)]
    ctx, _, _ = _make_ctx(points)
    sim = BeliefProbe(ctx)
    sim.reset()
    res = sim.run("Move(block0:block)[0.95]", render=False, physics_sweep=True)
    assert res.successes == 3
    assert "fails INSIDE" not in res.text


def test_physics_sweep_mode_exclusivity():
    """physics_sweep varies the physics; trials/solved/contacts measure the.

    plan at the fitted values - combining them is refused loudly.
    """
    utils.reset_config({})
    ctx, _, _ = _make_ctx([{"friction": 0.43}])
    sim = BeliefProbe(ctx)
    sim.reset()
    for kwargs in ({"trials": 3}, {"solved": True}, {"contacts": True}):
        with pytest.raises(ValueError, match="its own mode"):
            sim.run("Move(block0:block)[0.95]",
                    render=False,
                    physics_sweep=True,
                    **kwargs)


def test_physics_sweep_requires_scope_and_points():
    """No fresh-env scope or no identified params -> honest refusal."""
    utils.reset_config({})
    ctx, _, _ = _make_ctx([{"friction": 0.43}])
    ctx.validation_env_scope = None
    sim = BeliefProbe(ctx)
    sim.reset()
    with pytest.raises(ValueError, match="fresh-env scope"):
        sim.run("Move(block0:block)[0.95]", render=False, physics_sweep=True)
    ctx2, _, _ = _make_ctx([])
    sim2 = BeliefProbe(ctx2)
    sim2.reset()
    with pytest.raises(ValueError, match="no identified physical"):
        sim2.run("Move(block0:block)[0.95]", render=False, physics_sweep=True)


def test_physics_sweep_returns_partial_on_mid_loop_budget_expiry():
    """A budget stop mid-sweep returns the completed points."""
    utils.reset_config({})
    points = [{"friction": mu} for mu in (0.43, 0.52)]
    ctx, model, _ = _make_ctx(points)
    ctx.python_call_deadline = time.monotonic() + 60.0
    orig = model.get_next_state_and_num_actions

    def _expire_after_rollout(state, option):
        result = orig(state, option)
        ctx.python_call_deadline = time.monotonic() - 1.0
        return result

    model.get_next_state_and_num_actions = _expire_after_rollout
    sim = BeliefProbe(ctx)
    sim.reset()
    res = sim.run("Move(block0:block)[0.95]", render=False, physics_sweep=True)
    assert len(res.points) == 1
    assert any("time budget expired after 1/3 sweep points" in n
               for n in res.notes)
    # Nothing completed -> nothing to salvage.
    ctx3, _, _ = _make_ctx(points)
    sim3 = BeliefProbe(ctx3)
    sim3.reset()
    ctx3.python_call_deadline = time.monotonic() - 1.0
    with pytest.raises(ProbeBudgetExceeded):
        sim3.run("Move(block0:block)[0.95]", render=False, physics_sweep=True)


# ---------------------------------------------------------------------------
# fresh=True single runs + start-state reconstruction diagnostics
# ---------------------------------------------------------------------------


def test_fresh_single_run_uses_scope_and_preserves_state():
    """fresh=True enters the fresh-env scope and never advances state."""
    utils.reset_config({})
    ctx, _, scope_overrides = _make_ctx([])
    sim = BeliefProbe(ctx)
    sim.reset()
    res = sim.run("Move(block0:block)[0.95]", fresh=True)
    assert res.goal_reached
    # The rollout's state sequence rides on the result, start state
    # first, ending at the rollout's final state.
    assert len(res.states) >= 2
    assert res.states[-1].allclose(res.final_state)
    assert res.states[0].get(_block, "x") == 0.0
    # The scope was entered exactly once, with no physics overrides.
    assert scope_overrides == [None]
    # The shared session state was NOT advanced.
    assert sim._require_state().get(_block, "x") == 0.0
    text = res.text
    assert "shared session state was NOT advanced" in text
    # Renders are skipped with a notice (render defaulted to True).
    assert "renders skipped" in text


def test_fresh_mode_exclusivity_and_scope_requirement():
    """fresh composes with nothing that is already fresh, needs a scope."""
    utils.reset_config({})
    ctx, _, _ = _make_ctx([{"friction": 0.43}])
    sim = BeliefProbe(ctx)
    sim.reset()
    with pytest.raises(ValueError, match="single runs only"):
        sim.run("Move(block0:block)[0.95]", trials=2, fresh=True)
    with pytest.raises(ValueError, match="single runs only"):
        sim.run("Move(block0:block)[0.95]", physics_sweep=True, fresh=True)
    with pytest.raises(ValueError, match="cannot record contacts"):
        sim.run("Move(block0:block)[0.95]", contacts=True, fresh=True)
    ctx.validation_env_scope = None
    with pytest.raises(ValueError, match="fresh-env scope"):
        sim.run("Move(block0:block)[0.95]", fresh=True)


def test_trials_report_inexact_start_reconstruction():
    """Trials surface the fresh env's start-state reconstruction error."""
    utils.reset_config({})
    ctx, model, _ = _make_ctx([])
    # pylint: disable-next=attribute-defined-outside-init
    model.sim_env = type(
        "E", (), {"_last_unreconstructible_features": [(_block, "x")]})()
    sim = BeliefProbe(ctx)
    sim.reset()
    res = sim.run("Move(block0:block)[0.95]", trials=2, render=False)
    assert all(t["inexact_start_features"] == ["block0.x"] for t in res.trials)
    assert "2/2 trials started from an inexactly reconstructed state" \
        in res.text
    assert "block0.x" in res.text


def test_belief_draws_roll_the_plan_from_plausible_starts():
    """belief_draws=K rolls the plan from K draws of where the objects may be;
    without a declared channel, or mixed with another mode, it refuses."""
    utils.reset_config({
        "continual_obs_noise_position": 0.01,
        "continual_obs_noise_declared": True,
    })
    ctx, _, scope_overrides = _make_ctx([])
    sim = BeliefProbe(ctx)
    sim.reset()
    res = sim.run("Move(block0:block)[0.95]", render=False, belief_draws=4)
    assert res.successes == 4 and len(res.draws) == 4
    assert not res.from_belief
    assert all(d["max_shift"] > 0.0 for d in res.draws)
    assert "Belief draws: 4/4 start states reached the goal" in res.text
    assert "the current state with the declared sigma" in res.text
    assert scope_overrides == [None] * 4
    assert sim._require_state().get(_block, "x") == 0.0
    # With the observation's belief in hand the draws come from it.
    state = sim._require_state()
    ctx.current_observation = state
    ctx.current_belief = smooth_frames([state] * 4,
                                       ObservationNoise(position=0.01), 8, 3.0)
    res2 = sim.run("Move(block0:block)[0.95]", render=False, belief_draws=3)
    assert res2.from_belief and res2.successes == 3
    assert all(d["max_shift"] < 0.03 for d in res2.draws)
    # An object the scene has fixed is moved by no draw, from the
    # observation or from a state the probe left it for.
    ctx.current_belief = dataclasses.replace(ctx.current_belief,
                                             spread={},
                                             frames_used={},
                                             fixed={"block0"})
    sim.reset(mods={"block0": {"x": 0.1}})
    res3 = sim.run("Move(block0:block)[0.95]", render=False, belief_draws=3)
    assert not res3.from_belief
    assert all(d["max_shift"] == 0.0 for d in res3.draws)
    # Under an exact first observation, no draw moves a level's own start;
    # a state staged from it is one the probe made, so its draws spread.
    ctx.current_belief = None
    utils.update_config({"continual_exact_first_observation": True})
    sim.reset()
    res4 = sim.run("Move(block0:block)[0.95]", render=False, belief_draws=3)
    assert all(d["max_shift"] == 0.0 for d in res4.draws)
    assert "x 0.0000 (not moved since the first observation, exact)" in \
        sim.belief().text
    sim.reset(mods={"block0": {"x": 0.1}})
    res5 = sim.run("Move(block0:block)[0.95]", render=False, belief_draws=3)
    assert all(d["max_shift"] > 0.0 for d in res5.draws)
    utils.update_config({"continual_exact_first_observation": False})
    with pytest.raises(ValueError, match="its own mode"):
        sim.run("Move(block0:block)[0.95]",
                render=False,
                belief_draws=2,
                trials=2)
    utils.reset_config({"continual_obs_noise_position": 0.0})
    with pytest.raises(ValueError, match="declared observation-noise"):
        sim.run("Move(block0:block)[0.95]", render=False, belief_draws=2)
    utils.reset_config({})


def test_probe_belief_lists_the_unsure_atoms():
    """sim.belief() scores the session's atoms on draws around the current
    state (the declared sigma when the probe left the observation)."""
    utils.reset_config({
        "continual_obs_noise_position": 0.01,
        "continual_obs_noise_declared": True,
        "continual_belief_draws": 200,
    })
    ctx, _, _ = _make_ctx([])
    sim = BeliefProbe(ctx)
    sim.reset()
    far = sim.belief()
    assert not far.from_observation and far.num_draws == 200
    assert not far.fractions
    assert "atoms holding on every draw: (none)" in far.text
    assert any(
        line.startswith("block0: x 0.0000+-0.0100") for line in far.objects)
    sim.run("Move(block0:block)[0.9]", render=False)
    edge = sim.belief(draws=400)
    frac = edge.fractions["ReachedHi(block0:block)"]
    assert 0.3 < frac < 0.7
    assert "unsure atoms (fraction of draws): ReachedHi(block0:block)" \
        in edge.text
    # On the observation itself the shown belief is used.
    state = sim._require_state()
    ctx.current_observation = state
    ctx.current_belief = smooth_frames([state] * 16,
                                       ObservationNoise(position=0.01), 16,
                                       3.0)
    shown = sim.belief(draws=100)
    assert shown.from_observation
    assert any("(16 frames)" in line for line in shown.objects)
    utils.reset_config({"continual_obs_noise_position": 0.0})
    with pytest.raises(ValueError, match="declared observation-noise"):
        sim.belief()
    utils.reset_config({})
