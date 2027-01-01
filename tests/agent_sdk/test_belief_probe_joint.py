"""Tests for the probe under the joint belief (``belief_joint_draws`` > 0).

``sim.run(plan)`` rehearses the plan on K joint draws of the belief and
reports the success estimate, ``sim.refine`` scores its proposals on the
common draws, and ``sim.suggest_probes`` ranks experiments by the
information their subgoal readings carry about the parameters (paper
Sections 3.3 and 3.4, Appendix B.4).
"""
# pylint: disable=protected-access
import contextlib
import re
from types import SimpleNamespace
from typing import Any, List

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe, ProbeJointResult, \
    ProbeResult, _beyond_recordings, _faster_than_recorded, _goal_lines, \
    _line_states, _outcome_leads, _separating_ranges
from predicators.agent_sdk.plan_execution import StepOutcome
from predicators.agent_sdk.speed_support import SPEED_WINDOW
from predicators.agent_sdk.tools.verdicts import task_evaluator
from predicators.structs import Action, GroundAtom, LowLevelTrajectory, \
    Object, State, Task, TaskEvaluator, Type
from tests.agent_sdk.test_belief_probe_physics_sweep import _block, \
    _make_ctx, _Move, _ReachedHi

_PLAN = "Move(block0:block)[0.95]"
# Two of the four draws fall inside the model's friction hole, where the
# move does nothing and the goal is never reached.
_FRICTIONS = (0.3, 0.5, 0.6, 0.495)


def _joint_ctx(frictions=_FRICTIONS):
    utils.reset_config({
        "belief_joint_draws": len(frictions),
        "continual_uncertainty_decisions": True,
    })
    ctx, model, scope_overrides = _make_ctx([])
    calls = []

    def provider(num, fresh=False):
        calls.append((num, fresh))
        start = ctx.current_observation
        assert start is not None
        return [({"friction": f}, start.copy()) for f in frictions][:num]

    ctx.joint_draws_provider = provider
    ctx.physical_param_names_provider = lambda: {"friction"}
    return ctx, model, scope_overrides, calls


def _on_observation(sim, ctx):
    sim.reset()
    ctx.current_observation = sim._require_state()


def test_rehearsal_reports_p_hat_draws_and_the_mean_rollout():
    """run(plan) rolls the plan on every joint draw, then once from the belief
    mean, which alone advances the state."""
    ctx, _, scope_overrides, calls = _joint_ctx()
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    res = sim.run(_PLAN, render=False)
    assert isinstance(res, ProbeJointResult)
    assert calls == [(4, False)]
    assert [d["params"]["friction"] for d in res.draws] == list(_FRICTIONS)
    assert [d["success"] for d in res.draws] == [True, False, True, False]
    assert res.p_hat == pytest.approx(0.5)
    assert res.stderr == pytest.approx(np.sqrt(0.25 / 4))
    assert res.from_observation
    # The rehearsal gate's record: this plan, from this observation.
    assert len(ctx.live_rehearsals) == 1
    rehearsal = ctx.live_rehearsals[0]
    assert rehearsal.observation is ctx.current_observation
    assert rehearsal.plan_text == _PLAN
    assert rehearsal.p_hat == pytest.approx(0.5)
    # Each draw's state after the plan's one line, which the predictive
    # check scores the real outcome against; no fitted program yet.
    xs = [states[0].get(_block, "x") for states in rehearsal.line_states]
    assert xs[0] == pytest.approx(0.95) and xs[2] == pytest.approx(0.95)
    assert xs[1] != pytest.approx(0.95) and xs[3] != pytest.approx(0.95)
    assert rehearsal.basis is None
    # And the rollout at the belief's mean, line by line.
    assert len(rehearsal.mean_states) == 1
    assert rehearsal.mean_states[0] is not None
    assert rehearsal.mean_states[0].get(_block, "x") == pytest.approx(0.95)
    # Each draw ran in the fresh scope at its own physical parameters.
    assert scope_overrides[:4] == [{"friction": f} for f in _FRICTIONS]
    # The task has no evaluator, so its goal atoms judge each draw, as a
    # real episode of it is judged.
    assert [d["solved"] for d in res.draws] == [True, False, True, False]
    assert [d["planner_seed"] for d in res.draws] == \
        [utils.CFG.seed + k for k in range(4)]
    assert isinstance(res.mean, ProbeResult)
    assert sim._require_state().get(_block, "x") == pytest.approx(0.95)
    # The mean rollout's fields read through; string methods stay on the
    # rehearsal's report.
    assert res.final_state is res.mean.final_state
    assert res.goal_reached is res.mean.goal_reached
    assert res.splitlines()[0].startswith("Rehearsal on 4 joint draws")
    with pytest.raises(AttributeError, match="no attribute 'nonsense'"):
        _ = res.nonsense
    text = res.text
    assert "P-hat = 0.50 +- 0.25 (2/4 succeeded; each draw pairs" in text
    assert "draw 1 [friction=0.5]: goal atoms did not hold, NOT solved" \
        in text
    assert "could not be scored" not in text
    assert "no single parameter separates" in text
    assert "Step-by-step rollout from the belief mean" in text
    utils.reset_config({})


def test_run_points_runs_each_point_from_the_same_start_and_seed():
    """run_points runs the plan once per given point of physical parameter
    values, each in the fresh scope at those values alone, from the probe's
    state and at one planner seed; it draws nothing from the belief, records no
    rehearsal and leaves the probe's state where it was."""
    ctx, _, scope_overrides, calls = _joint_ctx()
    # The model does not declare the material: its name is physical here
    # because the point gives it.
    ctx.physical_param_names_provider = set
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    points = [{}, {"friction": 0.5}, {"friction": 0.3}]
    runs = sim.run_points(_PLAN, points)
    assert not calls
    # The base point overrides nothing: its scope is the model's own.
    assert scope_overrides == [None, {"friction": 0.5}, {"friction": 0.3}]
    assert [d["params"] for d in runs] == points
    assert [d["success"] for d in runs] == [True, False, True]
    assert {d["planner_seed"] for d in runs} == {utils.CFG.seed}
    assert not ctx.live_rehearsals
    assert sim._require_state().get(_block, "x") == pytest.approx(0.0)
    utils.reset_config({})


def test_line_states_skip_lines_a_draw_did_not_run():
    """A line a draw ran cleanly leaves its state; one whose controller failed
    there, or that was not initiable, leaves none: the draw did not rehearse
    it."""
    option = _Move.ground([_block], np.array([0.95], dtype=np.float32))
    start = State({_block: np.array([0.2])})
    moved = State({_block: np.array([0.95])})
    states = _line_states([
        StepOutcome(option, start, moved, 12, True, None, None),
        StepOutcome(option, moved, moved, 0, True, "0 actions", None),
        StepOutcome(option, moved, None, 0, False, "not initiable", None),
    ])
    assert len(states) == 3
    assert states[0] is not None
    assert states[0].get(_block, "x") == pytest.approx(0.95)
    assert states[1] is None and states[2] is None


def test_rehearsal_modes_and_replaced_flags():
    """draws=0 is one rollout and draws=K the rehearsal, while any other count
    is refused; trials, solved and belief_draws are replaced by the rehearsal;
    without the joint belief draws= is refused."""
    ctx, _, _, calls = _joint_ctx()
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    single = sim.run(_PLAN, render=False, draws=0)
    assert isinstance(single, ProbeResult) and not calls
    assert not ctx.live_rehearsals  # the point estimate is not a rehearsal
    for count in (2, 12):
        with pytest.raises(ValueError, match="fixed at this decision point"):
            sim.run(_PLAN, render=False, draws=count)
    assert not calls
    _on_observation(sim, ctx)
    rehearsal = sim.run(_PLAN, render=False, draws=len(_FRICTIONS))
    assert isinstance(rehearsal, ProbeJointResult)
    assert calls == [(len(_FRICTIONS), False)]
    replaced = [{"trials": 2}, {"solved": True, "trials": 2}]
    replaced.append({"belief_draws": 3})
    for flags in replaced:
        with pytest.raises(ValueError, match="replaced by the rehearsal"):
            sim.run(_PLAN, render=False, **flags)
    utils.reset_config({"belief_joint_draws": 0})
    with pytest.raises(ValueError, match="needs the joint belief"):
        sim.run(_PLAN, render=False, draws=0)
    utils.reset_config({})


def test_rehearsal_resolves_the_model_before_drawing_or_forking(monkeypatch):
    """The rehearsal resolves the probe's model before it takes the draws and
    before it forks children.

    The draws come from the model's belief, and each child builds its
    world from the model. A model that cannot load, such as an arm's
    before its simulator.py exists, refuses once, with no draw taken and
    no child forked.
    """
    ctx, model, scope_overrides, _ = _joint_ctx()
    order = []
    take_draws = ctx.joint_draws_provider

    def draws(num, fresh=False):
        order.append("draws")
        return take_draws(num, fresh=fresh)

    def candidate():
        order.append("model")
        return model

    def prefetch(jobs, label):
        del label
        order.append("prefetch")
        return [None] * len(jobs)

    ctx.joint_draws_provider = draws
    ctx.probe_option_model_provider = candidate
    ctx.probe_validation_env_scope = ctx.validation_env_scope
    monkeypatch.setattr("predicators.agent_sdk.belief_probe.prefetch_parallel",
                        prefetch)
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    sim.run(_PLAN, render=False)
    assert order[:3] == ["model", "draws", "prefetch"]

    def no_world():
        order.append("model")
        raise RuntimeError("`sim` has no world yet")

    ctx.probe_option_model_provider = no_world
    order.clear()
    scope_overrides.clear()
    with pytest.raises(RuntimeError, match="has no world yet"):
        sim.run(_PLAN, render=False)
    assert order == ["model"]
    assert not scope_overrides


def test_a_single_run_from_the_observation_starts_at_the_belief_mean():
    """Under the joint belief, run(plan, draws=0) from the last observation
    starts at the belief's mean frame, where the rehearsal's rollout starts; a
    run that raises leaves the probe on the observation, and a run from a
    staged state starts there."""
    ctx, _, _, _ = _joint_ctx()
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    observed = ctx.current_observation
    assert observed is not None
    mean = observed.copy()
    mean.set(_block, "x", 0.1)
    ctx.current_belief = SimpleNamespace(frame=mean)
    with pytest.raises(ValueError):
        sim.run("Nonsense(block0:block)[0.5]", render=False, draws=0)
    assert sim._require_state().allclose(observed)
    single = sim.run(_PLAN, render=False, draws=0)
    assert isinstance(single, ProbeResult)
    assert single.states[0].get(_block, "x") == pytest.approx(0.1)
    assert sim._require_state().allclose(single.final_state)
    again = sim.run(_PLAN, render=False, draws=0)
    assert isinstance(again, ProbeResult)
    assert again.states[0].allclose(single.final_state)
    utils.reset_config({"belief_joint_draws": 0})


def test_rehearsal_names_draws_that_did_not_start_from_their_state():
    """A draw whose world reads a feature back differently from the state it
    was set to ran from another state; the rehearsal says so and names the
    feature, leaving aside the robot's joints, which inverse kinematics
    restores only approximately."""
    ctx, model, _, _ = _joint_ctx()
    robot = Object("robot", Type("robot", ["x"]))
    model.sim_env = SimpleNamespace(
        _last_unreconstructible_features=[(_block, "x"), (robot, "x")])
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    res = sim.run(_PLAN, render=False)
    assert [d["unreconstructed"] for d in res.draws] == [["block0.x"]] * 4
    assert "4 of 4 draws did not start from the state they were given" in \
        res.text
    assert "block0.x" in res.text and "robot.x" not in res.text
    del model.sim_env
    _on_observation(sim, ctx)
    assert "did not start from the state" not in sim.run(_PLAN,
                                                         render=False).text
    utils.reset_config({})


def test_speed_note_names_bodies_faster_than_recorded():
    """A rollout that moves a scored body faster than the recordings show under
    its switch pattern is named with that top speed, however the positions
    compare; a pattern no recording has says so, a speed within the noise
    margin is not named, and without the provider there is no note."""
    ctx, _, _, _ = _joint_ctx()
    switch_type = Type("switch", ["is_on"])
    switch = Object("switch0", switch_type)
    ctx.scored_features_provider = lambda: {"block": ["x"]}
    switches = {("switch", "is_on")}
    ctx.recorded_speeds_provider = lambda: (switches, {
        ("block", frozenset()): 0.01,
    })

    def rollout(speed: float, on: float = 0.0) -> List[State]:
        return [
            State({
                _block: np.array([speed * i], dtype=np.float32),
                switch: np.array([on], dtype=np.float32)
            }) for i in range(SPEED_WINDOW + 1)
        ]

    utils.reset_config({
        "continual_obs_noise_position": 0.005,
        "continual_obs_noise_declared": True,
    })
    note = _faster_than_recorded(ctx, rollout(0.03))
    assert note is not None
    assert "block0 at 0.03 per step with no switch on" in note
    assert "the top recorded speed is 0.01" in note
    assert "first run a plan that stays safe" in note
    # Two sigmas of a speed over ten steps: 0.0014 per step.
    assert _faster_than_recorded(ctx, rollout(0.011)) is None
    unseen = _faster_than_recorded(ctx, rollout(0.03, 1.0))
    assert unseen is not None
    assert "with switch0.is_on on (no recording has this)" in unseen
    ctx.recorded_speeds_provider = None
    assert _faster_than_recorded(ctx, rollout(0.03)) is None
    utils.reset_config({})


def test_support_note_names_features_past_the_recordings():
    """Under continual_rehearsal_support_note, the rollout's scored features
    that leave the recorded range, and their own start, by more than two sigmas
    of their declared observation noise are named with that range, the robot's
    aside; an exact feature counts 1% of its recorded span as its sigma, and
    within the margin, or without the flag, there is no note."""
    ctx, _, _, _ = _joint_ctx()
    robot_type = Type("robot", ["x"])
    robot = Object("robot", robot_type)
    ctx.recorded_ranges_provider = lambda: {
        ("block", "x"): (0.0, 0.5),
        ("robot", "x"): (0.0, 0.1)
    }

    def rollout(*xs: float) -> List[State]:
        return [
            State({
                _block: np.array([x], dtype=np.float32),
                robot: np.array([0.9], dtype=np.float32)
            }) for x in xs
        ]

    utils.reset_config({
        "continual_rehearsal_support_note": True,
        "continual_obs_noise_position": 0.01,
    })
    note = _beyond_recordings(ctx, rollout(0.3, 0.9, 0.7))
    assert note is not None
    assert "block0.x to 0.9 (recorded block x: 0 to 0.5)" in note
    assert "robot" not in note
    # Within two sigmas of the recorded edge.
    assert _beyond_recordings(ctx, rollout(0.3, 0.515)) is None
    # A start past the recordings counts as recorded; moving on from it
    # does not.
    assert _beyond_recordings(ctx, rollout(0.8, 0.8)) is None
    moved = _beyond_recordings(ctx, rollout(0.8, 0.9))
    assert moved is not None and "block0.x to 0.9" in moved
    # Read exactly, the margin is 2% of the recorded span.
    utils.update_config({"continual_obs_noise_position": 0.0})
    exact = _beyond_recordings(ctx, rollout(0.3, 0.515))
    assert exact is not None and "block0.x to 0.515" in exact
    utils.reset_config({})
    assert _beyond_recordings(ctx, rollout(0.3, 0.9)) is None


def test_hypothetical_state_varies_only_the_parameters():
    """Off the current observation, the draws keep the probe's own state."""
    ctx, _, _, _ = _joint_ctx()
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    sim.reset(mods={"block0": {"x": 0.2}})
    res = sim.run(_PLAN, render=False)
    assert not res.from_observation
    assert "varies the parameters" in res.text
    assert not ctx.live_rehearsals  # a staged state is not the observation
    utils.reset_config({})


class _SettleEnv:
    """Records the states a rollout asks its engine to settle."""

    def __init__(self):
        self.calls = []

    def settle_state(self, state):
        """Return ``state`` unchanged, recording it."""
        self.calls.append(state)
        return state


def test_state_draws_settle_under_a_noisy_channel():
    """Under observation noise each draw starts after its engine settles it;
    exact observations and hypothetical states are not settled."""
    for noise, expected in ((0.01, 4), (0.0, 0)):
        ctx, model, _, _ = _joint_ctx()
        utils.reset_config({
            "belief_joint_draws": 4,
            "continual_uncertainty_decisions": True,
            "continual_obs_noise_position": noise,
        })
        model.sim_env = _SettleEnv()
        sim = BeliefProbe(ctx)
        _on_observation(sim, ctx)
        sim.run(_PLAN, render=False)
        assert len(model.sim_env.calls) == expected
        if expected:
            assert all(
                s.allclose(ctx.current_observation)
                for s in model.sim_env.calls)
            model.sim_env.calls.clear()
            sim.reset(mods={"block0": {"x": 0.2}})
            sim.run(_PLAN, render=False)
            assert not model.sim_env.calls
    utils.reset_config({})


def test_separating_ranges_name_the_failing_side():
    """A parameter whose failing draws all sit on one side is reported."""
    draws = [{
        "params": {
            "mu": mu,
            "m": m
        },
        "success": ok
    } for mu, m, ok in ((0.2, 1.0, False), (0.25, 3.0, False),
                        (0.4, 2.0, True), (0.5, 1.5, True))]
    lines = _separating_ranges(draws)
    assert lines == [
        "mu: every failing draw has mu <= 0.25; passing draws span "
        "[0.4, 0.5]"
    ]
    assert not _separating_ranges([dict(d, success=True) for d in draws])


def test_outcome_leads_name_what_the_failing_draws_lean_on():
    """When no parameter separates the failing draws outright, the report names
    the ones they lean on, marks the undeclared ones, and says how often
    shuffled outcomes lean as far."""
    # Eight failing then eight passing draws. mu sits lower on the failing
    # draws, mat higher, each with an overlap, and noise follows neither.
    mu = [0.1, 0.15, 0.2, 0.22, 0.25, 0.3, 0.33, 0.45
          ] + [0.35, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]
    mat = [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.5
           ] + [0.2, 0.3, 0.35, 0.4, 0.45, 0.55, 0.65, 0.3]
    noise = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6
             ] + [0.15, 0.85, 0.25, 0.75, 0.35, 0.65, 0.45, 0.55]
    draws = [{
        "params": {
            "mu": mu[k],
            "mat": mat[k],
            "noise": noise[k]
        },
        "success": k >= 8
    } for k in range(16)]
    assert not _separating_ranges(draws)
    lines = _outcome_leads(draws, {"mat"})
    assert lines[0].startswith("The failing draws lean on these parameters")
    assert lines[1] == ("  mu: AUC 0.03, failing draws lower (median 0.235 "
                        "against 0.575)")
    assert lines[2] == ("  mat*: AUC 0.95, failing draws higher (median "
                        "0.775 against 0.375)")
    assert "not declared in simulator.py" in lines[3]
    shuffled = re.match(
        r"  Shuffling which draws failed leans some parameter this far in "
        r"(\d+)% of 400 shuffles", lines[4])
    assert shuffled is not None and int(shuffled.group(1)) <= 5
    assert len(lines) == 5
    # Under belief_material_lines the footnote says the draws follow the
    # recordings.
    utils.reset_config({"belief_material_lines": True})
    assert "only as far as the recordings allow" in _outcome_leads(
        draws, {"mat"})[3]
    utils.reset_config({})
    # Declared parameters get no mark and no footnote.
    assert not any("*" in line for line in _outcome_leads(draws, set()))
    # Too few failing draws, or no parameter leaning far enough, give none.
    assert not _outcome_leads(draws[6:], {"mat"})
    only_noise = [{
        "params": {
            "noise": d["params"]["noise"]
        },
        "success": d["success"]
    } for d in draws]
    assert not _outcome_leads(only_noise, set())
    # The report prints them in place of the no-separator line.
    report = repr(
        ProbeJointResult([
            dict(d,
                 solved=d["success"],
                 goal_reached=d["success"],
                 failure=None,
                 num_actions=5) for d in draws
        ],
                         0.5,
                         0.12,
                         True,
                         leads=lines))
    assert lines[1] in report
    assert "no single parameter separates" not in report


def test_the_condition_table_names_the_requests_it_is_about():
    """The report on a plan's conditions speaks of every real request, and of a
    test level's requests under continual_strict_conditions_test_only."""
    draws = [{
        "params": {},
        "success": False,
        "solved": False,
        "goal_reached": False,
        "failure": None,
        "num_actions": 5,
        "conditions": {
            (0, "end", "On(a:b)"): index < 2
        }
    } for index in range(4)]
    result = ProbeJointResult(draws, 0.0, 0.0, True)
    texts = []
    for test_only in (False, True):
        utils.reset_config({
            "continual_plan_conditions_strict": True,
            "continual_strict_conditions_test_only": test_only,
        })
        texts.append(repr(result))
    assert "(a real request may carry a condition" in texts[0]
    assert "2 of 4 draws - TOO FEW: a request with it is refused" in texts[0]
    assert "(a test-level request may carry a condition" in texts[1]
    assert "TOO FEW: a test-level request with it is refused" in texts[1]
    utils.reset_config({})


class _PrefixEvaluator(TaskEvaluator):
    """Solved only when the episode began with a Move and reached the goal:

    a whole-trajectory rule the recorded prefix must satisfy.
    """

    def _certify(self, states, step_options, sim_env=None):
        del sim_env
        first = step_options[0] if step_options else None
        if first is None or first[0] != "Move":
            return False, "the episode did not start with a Move"
        return True, ""


def test_draws_are_scored_on_the_recorded_prefix_and_their_rollout():
    """P-hat applies the task evaluator to the episode so far followed by each
    draw's rollout, so a rule on the prefix decides the verdict."""
    ctx, _, _, _ = _joint_ctx()
    ctx.probe_engine_available = True
    evaluator = _PrefixEvaluator({GroundAtom(_ReachedHi, [_block])})
    assert ctx.current_task is not None
    ctx.current_task = Task(ctx.current_task.init,
                            ctx.current_task.goal,
                            evaluator=evaluator)
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    start = sim._require_state()
    ctx.episode_prefix_provider = lambda: ([start.copy(
    ), start.copy()], [("Move", ("block0", ), (0.0, ))])
    res = sim.run(_PLAN, render=False)
    assert [d["solved"] for d in res.draws] == [True, False, True, False]
    assert res.p_hat == pytest.approx(0.5)
    # Without the Move in the prefix no draw is solved, even where the
    # rollout reaches the goal. The mean rollout advanced the probe, so
    # start again from the observation.
    sim.reset()
    ctx.episode_prefix_provider = lambda: ([start.copy(),
                                            start.copy()], [None])
    res = sim.run(_PLAN, render=False)
    assert [d["solved"] for d in res.draws] == [False] * 4
    assert [d["goal_reached"] for d in res.draws] == \
        [True, False, True, False]
    assert res.p_hat == 0.0
    # The headline says the goal atoms held on two of the failing draws.
    assert res.splitlines()[0].startswith(
        "Rehearsal on 4 joint draws of the belief: P-hat = 0.00 +- 0.00 "
        "(0/4 succeeded; the goal atoms held on 2 of the failing draws, "
        "which the task's evaluator did not count as solved;")
    # The evaluator ends the episode unsolved on those two, as a real
    # episode ends in GAME_OVER; under continual_rehearsal_game_over the
    # report counts them and marks each.
    assert [d["lost"] for d in res.draws] == [True, False, True, False]
    assert "GAME_OVER" not in repr(res)
    utils.update_config({"continual_rehearsal_game_over": True})
    assert "; 2 of the 4 failing draws the task's evaluator scored end the " \
        "episode in GAME_OVER" in res.splitlines()[0]
    assert sum("NOT solved, GAME_OVER" in line
               for line in res.splitlines()) == 2
    # A step that ends no draw's episode says so, and so does one that
    # stopped at no failed skill; the draws that did are counted.
    assert "; no draw stopped at a failed skill;" in res.splitlines()[0]
    safe = ProbeJointResult([
        dict(d, lost=False, goal_reached=False, failure=None)
        for d in res.draws
    ], 0.0, 0.0, True)
    assert "; none of the 4 failing draws the task's evaluator scored " \
        "ends the episode in GAME_OVER" in safe.splitlines()[0]
    stuck = ProbeJointResult([
        dict(d, failure="step 0 (Move): not initiable" if k < 3 else None)
        for k, d in enumerate(res.draws)
    ], 0.0, 0.0, True)
    assert "(0/4 succeeded; 3 draw(s) stopped at a failed skill;" in \
        stuck.splitlines()[0]
    utils.reset_config({})
    assert "failed skill" not in stuck.splitlines()[0]


class _OverrunEvaluator(TaskEvaluator):
    """Ends the episode unsolved once the block stops between 0.55 and the
    goal: a fall the level cannot undo."""

    def terminated_trajectory(self, states):
        return any(0.55 <= s.get(_block, "x") < 0.9
                   for s in states) or super().terminated_trajectory(states)

    def _certify(self, states, step_options, sim_env=None):
        del step_options, sim_env
        if any(0.55 <= s.get(_block, "x") < 0.9 for s in states):
            return False, "the block fell short of the goal"
        return True, ""


def test_a_draw_is_judged_where_its_episode_first_ends():
    """The rollout stops at the first state up to which the evaluator calls the
    episode terminated, won or lost, and the plan line that reached it is where
    it ended; a rollout never terminated ends nowhere, and one terminated from
    its start charges no line."""
    # pylint: disable-next=import-outside-toplevel
    from predicators.agent_sdk.tools.verdicts import _EvalStateCollector

    def states_at(*xs):
        return [State({_block: np.array([x], dtype=float)}) for x in xs]

    states = states_at(0.1, 0.2, 0.3, 0.4, 0.6, 0.7)
    collector = _EvalStateCollector(None, states[0])
    collector.states = list(states)
    # Line 0 ends after the third state, line 1 after the fifth, line 2
    # after the sixth.
    collector.line_ends = [(0, 3), (1, 5), (2, 6)]
    # A goal these states never reach: an empty goal holds from the start,
    # which would end every trajectory at its first state.
    evaluator = _OverrunEvaluator({GroundAtom(_ReachedHi, [_block])})
    assert collector.first_terminal(evaluator, []) == 5
    assert collector.line_of(5) == 1
    assert collector.first_terminal(evaluator, states[:1]) == 5
    # Lost in the start state itself: no line reached it.
    assert collector.line_of(1) is None
    collector.states = list(states[:4])
    collector.line_ends = [(0, 3), (1, 4)]
    assert collector.first_terminal(evaluator, []) is None
    # Won in line 1, then overrun in line 2: the episode ends at the win.
    collector.states = states_at(0.1, 0.4, 0.95, 0.6)
    collector.line_ends = [(0, 2), (1, 3), (2, 4)]
    assert collector.first_terminal(evaluator, []) == 3
    assert collector.line_of(3) == 1


def _overrun_probe(frictions):
    """A probe on the current observation whose task ends unsolved once the
    block stops short of the goal, scored by the engine's evaluator."""
    ctx, _, _, _ = _joint_ctx(frictions)
    ctx.probe_engine_available = True
    assert ctx.current_task is not None
    ctx.current_task = Task(ctx.current_task.init,
                            ctx.current_task.goal,
                            evaluator=_OverrunEvaluator(
                                {GroundAtom(_ReachedHi, [_block])}))
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    return sim, ctx


def test_a_rehearsal_says_when_its_point_estimate_loses_where_no_draw_does():
    """Under continual_rehearsal_mean_verdict the rollout from the belief mean,
    at the point estimate, is scored as a draw is, and the report says when it
    ends the episode in GAME_OVER, or solves it, and no scored draw does.

    Every draw's friction here sits in the model's hole, where Move does
    nothing, while the point estimate's friction (0.4746) moves the
    block: a point estimate the draws leave out.
    """
    in_hole = (0.495, 0.5, 0.505, 0.499)
    sim, ctx = _overrun_probe(in_hole)
    utils.update_config({"continual_rehearsal_mean_verdict": True})
    # Stopping at 0.6 ends the episode unsolved, at the point estimate only.
    res = sim.run("Move(block0:block)[0.6]", render=False)
    assert [d["lost"] for d in res.draws] == [False] * 4
    assert res.mean_verdict == {"solved": False, "lost": True}
    assert ("NOTE: The rollout from the belief mean, at the fit's point "
            "estimate (the values the planning model runs at), ends the "
            "episode in GAME_OVER, but none of the 4 draws the task's "
            "evaluator scored does") in repr(res)
    # The live rehearsal keeps the report's notes, for the notes gate.
    assert ctx.live_rehearsals[-1].notes == res.notes
    assert any(
        n.startswith("The rollout from the belief mean, at the fit's")
        for n in ctx.live_rehearsals[-1].notes)
    # Reaching 0.95 solves it at the point estimate only.
    _on_observation(sim, ctx)
    res = sim.run(_PLAN, render=False)
    assert [d["solved"] for d in res.draws] == [False] * 4
    assert res.mean_verdict == {"solved": True, "lost": False}
    assert "solves the task, but none of the 4 draws" in repr(res)
    # A draw that loses as the point estimate does: no note.
    sim, ctx = _overrun_probe((0.3, ) + in_hole[1:])
    utils.update_config({"continual_rehearsal_mean_verdict": True})
    res = sim.run("Move(block0:block)[0.6]", render=False)
    assert [d["lost"] for d in res.draws] == [True, False, False, False]
    assert res.mean_verdict == {"solved": False, "lost": True}
    assert "The rollout from the belief mean" not in repr(res)
    # Without the flag the mean rollout is not scored.
    sim, ctx = _overrun_probe(in_hole)
    res = sim.run("Move(block0:block)[0.6]", render=False)
    assert res.mean_verdict is None
    assert "The rollout from the belief mean" not in repr(res)


def test_a_draw_whose_skill_fails_partway_is_scored_on_what_it_did(
        monkeypatch):
    """A draw whose skill failed after it moved the world is scored on the
    states it reached, as the real episode keeps them, so the evaluator's
    GAME_OVER there is counted."""
    ctx, model, _, _ = _joint_ctx()
    ctx.probe_engine_available = True
    assert ctx.current_task is not None
    ctx.current_task = Task(ctx.current_task.init,
                            ctx.current_task.goal,
                            evaluator=_OverrunEvaluator(ctx.current_task.goal))
    plain = model.get_next_state_and_num_actions

    def stalls_in_the_hole(state, option):
        # Inside the friction hole the move stalls at 0.6 and fails.
        model.last_partial_trajectory = None
        if not 0.49 < model.friction < 0.51:
            return plain(state, option)
        partial = state.copy()
        partial.set(_block, "x", 0.6)
        model.last_trajectory = None
        model.last_partial_trajectory = LowLevelTrajectory(
            [state, partial], [Action(np.zeros(1, dtype=np.float32))])
        model.last_execution_failure = "stalled"
        return partial, 0

    monkeypatch.setattr(model, "get_next_state_and_num_actions",
                        stalls_in_the_hole)
    utils.update_config({"continual_rehearsal_game_over": True})
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    res = sim.run(_PLAN, render=False)
    # Draws 1 and 3 sit in the hole.
    assert [d["failure"] is not None
            for d in res.draws] == [False, True, False, True]
    assert [d["solved"] for d in res.draws] == [True, False, True, False]
    assert [d["lost"] for d in res.draws] == [False, True, False, True]
    # Both lost during the plan's only line, and the rehearsal the gate
    # reads keeps that.
    assert [d["lost_line"] for d in res.draws] == [None, 0, None, 0]
    assert ctx.live_rehearsals[-1].lost_lines == [None, 0, None, 0]
    assert "could not be scored" not in res.text
    assert sum(": FAILED, GAME_OVER - " in line
               for line in res.splitlines()) == 2
    assert "; 2 of the 2 failing draws the task's evaluator scored end " \
        "the episode in GAME_OVER" in res.splitlines()[0]
    utils.reset_config({})


def test_added_draws_are_reported_beside_p_hat():
    """Draws at values cut from a declared range (added_draws_provider) run
    from a common draw's start and seed.

    They change no estimate; the report and the rehearsal the gate reads
    keep where they were lost.
    """
    ctx, _, scope_overrides, calls = _joint_ctx((0.3, 0.6, 0.7, 0.8))
    ctx.probe_engine_available = True
    assert ctx.current_task is not None
    ctx.current_task = Task(ctx.current_task.init,
                            ctx.current_task.goal,
                            evaluator=_PrefixEvaluator(ctx.current_task.goal))
    plain = ctx.joint_draws_provider

    def provider(num, fresh=False, changes=()):
        draws = plain(num, fresh=fresh)
        return draws + [({
            **draws[j][0],
            **change
        }, draws[j][1].copy()) for j, change in enumerate(changes)]

    asked = []

    def added(num):
        asked.append(num)
        return [{"friction": 0.5}, {"friction": 0.2}]

    ctx.joint_draws_provider = provider
    ctx.added_draws_provider = added
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    start = sim._require_state()
    ctx.episode_prefix_provider = lambda: ([start.copy(),
                                            start.copy()], [None])
    res = sim.run(_PLAN, render=False)
    assert asked == [2] and calls == [(4, False)]
    assert [d["params"]["friction"] for d in res.draws] == [0.3, 0.6, 0.7, 0.8]
    assert [d["change"] for d in res.added] == added(0)
    assert [d["planner_seed"] for d in res.added] == \
        [d["planner_seed"] for d in res.draws[:2]]
    assert scope_overrides[4:6] == added(0)
    assert res.p_hat == sum(d["success"] for d in res.draws) / 4
    assert res.splitlines()[0].startswith("Rehearsal on 4 joint draws")
    assert "2 added draws ran at values that simulator.py's declared " \
        "ranges no longer hold" in res.text
    # The move reaches the goal of an episode that began without one, which
    # this evaluator ends unsolved; at 0.5 the block does not move.
    assert [d["lost"] for d in res.added] == [False, True]
    assert "1 of them end the episode in GAME_OVER (friction at 0.2)" in \
        res.text
    kept = ctx.live_rehearsals[-1]
    assert len(kept.wins) == len(kept.lost_lines) == 4
    assert kept.added_changes == added(0)
    assert kept.added_lost_lines == [d["lost_line"] for d in res.added]
    utils.reset_config({})


def test_the_collector_says_where_the_scene_was_still_moving():
    """A body other than the robot that moved more than a millimetre a step
    over the last few states had not come to rest; one that stayed put had."""
    # pylint: disable-next=import-outside-toplevel
    from predicators.agent_sdk.tools.verdicts import _EvalStateCollector
    track = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22]
    states = [State({_block: np.array([x], dtype=float)}) for x in track]
    collector = _EvalStateCollector(None, states[0])
    collector.states = list(states)
    assert not collector.moving_at(6)
    assert collector.moving_at(12)
    assert not collector.moving_at(1)


def test_a_draw_that_wins_before_a_later_loss_counts_as_won():
    """A real episode stops at its first terminal step, so a draw that reaches
    the goal and is overrun by a later line counts as solved, and no line of it
    is lost; every scored draw is marked scored."""
    ctx, _, _, _ = _joint_ctx()
    ctx.probe_engine_available = True
    assert ctx.current_task is not None
    ctx.current_task = Task(ctx.current_task.init,
                            ctx.current_task.goal,
                            evaluator=_OverrunEvaluator(ctx.current_task.goal))
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    res = sim.run("Move(block0:block)[0.95]\nMove(block0:block)[0.6]",
                  render=False)
    # Draws 0 and 2 reach the goal in line 0 and are overrun in line 1;
    # draws 1 and 3 sit in the friction hole and never move.
    assert [d["solved"] for d in res.draws] == [True, False, True, False]
    assert [d["lost"] for d in res.draws] == [False, False, False, False]
    assert [d["lost_line"] for d in res.draws] == [None] * 4
    assert ctx.live_rehearsals[-1].scored == [True] * 4
    # Both lines ran in every draw; a draw whose block jumped in a line was
    # still moving at its end.
    assert ctx.live_rehearsals[-1].lines_run == [[0, 1]] * 4
    assert ctx.live_rehearsals[-1].moving_lines[0] == [0, 1]
    utils.reset_config({})


def test_refine_scores_proposals_on_the_joint_draws():
    """refine keeps the best proposal on the common draws and reports its
    estimate on fresh draws."""
    ctx, _, _, calls = _joint_ctx()
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    res = sim.refine(f"{_PLAN} -> {{ReachedHi(block0:block)}}",
                     timeout=2.0,
                     require_goal=True)
    assert res.success
    assert "Scored " in res.note and "fresh draws" in res.note
    assert calls and calls[-1] == (4, True)
    assert all(num == 4 for num, _ in calls)
    utils.reset_config({})


def test_suggest_probes_ranks_by_information_over_the_joint_draws():
    """Each feasible alternative is rolled out on the joint draws and scored by
    the information its subgoal reading carries; a missing plan gets a usable
    error."""
    ctx, _, _, calls = _joint_ctx()
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    res = sim.suggest_probes(f"{_PLAN} -> {{ReachedHi(block0:block)}}",
                             max_draws=3)
    assert res.measure == "information"
    [step] = res.suggestions
    # Half the draws read the subgoal true and half false, with exact
    # readings: one bit about the parameters.
    assert step.nominal_score == pytest.approx(1.0)
    assert all(score == pytest.approx(1.0) for _, score, _ in step.candidates)
    assert "information" in res.text
    assert calls and all(fresh is False for _, fresh in calls)
    with pytest.raises(ValueError, match="needs the plan"):
        sim.suggest_probes()
    utils.reset_config({})


def test_a_task_without_an_evaluator_is_judged_by_its_goal_atoms():
    """A task's own evaluator judges it; one without an evaluator is judged by
    its goal atoms, as its real episodes are; one with no goal atoms has
    nothing to judge."""
    high = State({_block: np.array([0.95], dtype=np.float32)})
    low = State({_block: np.array([0.5], dtype=np.float32)})
    goal = {GroundAtom(_ReachedHi, [_block])}
    own = TaskEvaluator(goal)
    assert task_evaluator(Task(high, goal, evaluator=own)) is own
    plain = task_evaluator(Task(high, goal))
    assert isinstance(plain, TaskEvaluator) and plain.goal == goal
    assert plain.terminated(high) and not plain.terminated(low)
    assert plain.solved([low, high], None)
    assert not plain.solved([high, low], None)
    assert task_evaluator(Task(high, set())) is None
    assert task_evaluator(None) is None


def test_a_rehearsal_names_the_memory_the_models_step_wrote():
    """The draws' note names the model_state entries the model's step wrote,
    the rollout from the belief mean does not repeat it, and a plain run says
    it too."""
    ctx, model, _, _ = _joint_ctx()
    # pylint: disable-next=attribute-defined-outside-init
    model.sim_env = type("E", (),
                         {"memory_written_by_step": {
                             "links": "[['a', 'b']]"
                         }})()
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    res = sim.run(_PLAN, render=False)
    assert [d["memory_written"] for d in res.draws] == \
        [{"links": "[['a', 'b']]"}] * 4
    note = ("simulator.py's _domain_specific_step changed these model_state "
            "entries: links (now [['a', 'b']])")
    text = res.text
    assert f"In 4 of 4 draws, {note}" in text
    assert text.count(note) == 1
    assert "rebuilds model_state with update_model_state alone" in text
    single = sim.run(_PLAN, render=False, draws=0)
    assert f"While this model ran, {note}" in single.text
    utils.reset_config({})


def test_a_single_run_repeats_whatever_ran_before_it():
    """Under the joint belief the same run(plan, draws=0) from the same state
    ends the same way each time: the rollout has an env of its own, so what an
    earlier one left in the session's env does not reach it.

    It still advances the current state, and ``contacts`` reads the env
    the rollout steps.
    """
    ctx, model, _, _ = _joint_ctx()
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    start = sim._require_state().copy()
    simulate = model.get_next_state_and_num_actions

    # A world that a rollout wears out: the second one in it does nothing.
    class _World:
        """One env, with the leftovers of the rollouts it has run."""

        def __init__(self) -> None:
            self.runs: List[Any] = []
            self.recorded = 0

        def start_contact_recording(self) -> None:
            """Begin a recording."""
            self.recorded = 1

        def stop_contact_recording(self):
            """No contacts."""
            return []

        contact_steps_recorded = 1

    warm = _World()
    model.sim_env = warm

    def worn(state, option):
        world, new = model.sim_env, simulate(state, option)
        if world.runs:
            return state.copy(), new[1]
        world.runs.append(option)
        return new

    model.get_next_state_and_num_actions = worn
    fresh_worlds = []

    @contextlib.contextmanager
    def scope(physical_overrides=None):
        del physical_overrides
        fresh_worlds.append(_World())
        model.sim_env = fresh_worlds[-1]
        try:
            yield
        finally:
            model.sim_env = warm

    ctx.validation_env_scope = scope
    ends = []
    for _ in range(3):
        sim._state = start.copy()
        single = sim.run(_PLAN, render=False, draws=0, contacts=True)
        assert isinstance(single, ProbeResult)
        ends.append(single.final_state.get(_block, "x"))
        assert sim._require_state().allclose(single.final_state)
    assert ends == [pytest.approx(0.95)] * 3
    assert not warm.runs and not warm.recorded
    assert [w.recorded for w in fresh_worlds] == [1] * 3
    utils.reset_config({"belief_joint_draws": 0})


def test_a_fresh_single_run_starts_at_the_belief_mean():
    """Under the joint belief run(plan, fresh=True) from the last observation
    starts where run(plan, draws=0) does, at the belief's mean frame."""
    ctx, _, _, _ = _joint_ctx()
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    observed = ctx.current_observation
    mean = observed.copy()
    mean.set(_block, "x", 0.1)
    ctx.current_belief = SimpleNamespace(frame=mean)
    fresh = sim.run(_PLAN, render=False, fresh=True)
    assert isinstance(fresh, ProbeResult)
    assert fresh.states[0].get(_block, "x") == pytest.approx(0.1)
    assert sim._require_state().allclose(observed)
    utils.reset_config({"belief_joint_draws": 0})


def test_the_report_names_the_goal_atoms_that_fail_and_where_the_draws_end():
    """Under ``continual_rehearsal_goal_lines`` the report says, right under
    its headline, which goal atoms do not hold when the draws end and where the
    draws leave the objects of those atoms; without the flag, and when every
    draw reaches the goal, it says nothing of them."""
    ctx, _, _, _ = _joint_ctx()
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    assert "Goal atoms" not in sim.run(_PLAN, render=False).text
    ctx, _, _, _ = _joint_ctx()
    utils.update_config({"continual_rehearsal_goal_lines": True})
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    res = sim.run(_PLAN, render=False)
    lines = res.text.splitlines()
    assert lines[0].startswith("Rehearsal on 4 joint draws")
    atom = str(next(iter(ctx.current_task.goal)))
    assert lines[1] == ("  Goal atoms that do not hold when the draws end: "
                        f"{atom} in 2 of 4.")
    # The two draws in the friction hole leave the block where it began.
    assert lines[2] == ("    block0 ends at: x 0 where the goal fails and "
                        "0.95 where it holds")
    assert [d["goal_end"]["atoms"][atom] for d in res.draws] == \
        [True, False, True, False]
    ctx, _, _, _ = _joint_ctx(frictions=(0.3, 0.6))
    utils.update_config({"continual_rehearsal_goal_lines": True})
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)
    assert "Goal atoms" not in sim.run(_PLAN, render=False).text
    utils.reset_config({})


def test_the_goal_lines_stay_short_and_give_what_the_plan_changes():
    """At most six atoms, four objects and four features of each are named.

    A feature is named when the plan changes it by more than the draws'
    starts differ. One that tells the draws the goal fails in apart from
    the others comes first, then the largest change.
    """

    def end(level: float, full: bool, x: float) -> Any:
        atoms = {f"Full(jug{i}:jug)": full for i in range(8)}
        atoms["Dry(table:table)"] = True
        return {
            "atoms": atoms,
            "objects": {
                **{f"Full(jug{i}:jug)": [f"jug{i}"]
                   for i in range(8)}, "Dry(table:table)": ["table"]
            },
            "features": {
                f"jug{i}": {
                    # The draws' starts differ by more than the plan moves.
                    "x": (x, x + 0.001),
                    "temp": (0.0, 0.25),
                    "level": (0.0, level),
                    **{f"f{k}": (1.0, 1.5 + k)
                       for k in range(4)}
                }
                for i in range(8)
            },
        }

    draws = [{
        "goal_end": end(0.74, False, 0.5)
    }, {
        "goal_end": end(0.76, False, 0.51)
    }, {
        "goal_end": end(0.79, True, 0.52)
    }]
    lines = _goal_lines(draws)
    assert lines[0] == ("  Goal atoms that do not hold when the draws end: " +
                        "; ".join(f"Full(jug{i}:jug) in 2 of 3"
                                  for i in range(6)) + "; 2 more.")
    assert lines[1] == (
        "    jug0 ends at: level 0.74 to 0.76 where the goal fails and 0.79 "
        "where it holds; f3 4.5; f2 3.5; f1 2.5; and 2 more features")
    assert len(lines) == 6
    assert lines[5] == "    (4 more objects of those atoms are not shown)"
    assert not _goal_lines([{"goal_end": None}])
    assert not _goal_lines([{"goal_end": end(0.79, True, 0.5)}])
    still = end(0.0, False, 0.5)
    still["features"]["jug0"] = {"x": (0.5, 0.5)}
    assert _goal_lines([{"goal_end": still}])[1] == \
        "    jug0: the plan does not change its features"
