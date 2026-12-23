"""Tests for a rehearsal of a plan function (``continual_plan_function``).

A plan function yields plan lines and reads predicates between them, so
each joint draw of a rehearsal follows its own lines. The rehearsal is
recorded under the lines all draws share: a real request stays plan
text, and the agent makes the choices itself between its requests.
"""
# pylint: disable=protected-access
import contextlib
import functools

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe, ProbeJointResult, \
    ProbeResult
from predicators.agent_sdk.plan_function import PlanFunctionError, \
    path_lines, shared_lines
from predicators.run.branch_view import BranchObserver
from predicators.structs import Action, GroundAtom, LowLevelTrajectory, \
    Predicate, Task
from tests.agent_sdk.test_belief_probe_physics_sweep import _block, \
    _block_type, _make_ctx, _PhysicsHoleModel

_STEP = "Move(block0:block)[0.5]"
_AT_GOAL = "ReachedHi(block0:block)"
# How far one Move carries the block in each draw, as a share of what it
# asks for: the draws need 2, 4, 6 and 2 moves to pass 0.9.
_GAINS = (1.0, 0.5, 0.35, 1.0)


class _GainModel(_PhysicsHoleModel):
    """Move adds its parameter times ``friction`` to the block's x."""

    def get_next_state_and_num_actions(self, state, option):
        self.num_calls += 1
        nxt = state.copy()
        nxt.set(
            _block, "x",
            float(state.get(_block, "x")) +
            float(option.params[0]) * self.friction)
        self.last_trajectory = LowLevelTrajectory(
            [state, nxt], [Action(np.zeros(1, dtype=np.float32))])
        return nxt, 1


def _probe(gains=_GAINS, **flags):
    utils.reset_config({
        "belief_joint_draws": len(gains),
        "continual_uncertainty_decisions": True,
        "continual_plan_function": True,
        **flags
    })
    ctx, model, _ = _make_ctx([])
    model.__class__ = _GainModel

    def provider(num, fresh=False):
        del fresh
        start = ctx.current_observation
        assert start is not None
        return [({"friction": g}, start.copy()) for g in gains][:num]

    ctx.joint_draws_provider = provider
    ctx.physical_param_names_provider = lambda: {"friction"}
    sim = BeliefProbe(ctx)
    sim.reset()
    ctx.current_observation = sim._require_state()
    return sim, ctx


def _until_goal(tries):

    def plan(s):
        yield _STEP
        count = 1
        while not s.holds(_AT_GOAL) and count < tries:
            yield _STEP
            count += 1

    return plan


def test_each_draw_of_a_plan_function_follows_its_own_lines():
    """The function runs once per draw; P-hat counts the draws that win on
    their own path, and the rehearsal is recorded under the shared lines: a
    draw whose episode ended parts from no longer path that begins as it."""
    sim, ctx = _probe()
    res = sim.run(_until_goal(6), render=False)
    assert isinstance(res, ProbeJointResult)
    assert [len(d["lines"]) for d in res.draws] == [2, 4, 6, 2]
    assert [d["success"] for d in res.draws] == [True] * 4
    assert res.p_hat == pytest.approx(1.0)
    text = res.text
    assert "The plan function took 1 path(s) over the 4 draws" in text
    assert "share its first 6 line(s)" in text
    assert "draws 0, 1, 2, 3 (4 of 4 won), after the shared lines: " \
        "0 line(s)" in text
    # What a request is matched against: every draw moves until it wins, as
    # the real level ends at its first win, so the longest path covers all.
    assert len(ctx.live_rehearsals) == 1
    rehearsal = ctx.live_rehearsals[0]
    assert rehearsal.plan_text == "\n".join([_STEP] * 6)
    assert not rehearsal.open_ended
    assert rehearsal.wins == [True] * 4
    assert [len(states) for states in rehearsal.line_states] == [2, 4, 6, 2]
    # The rollout from the belief mean runs the lines the function yields
    # at the model's own values (a gain of 0.4746: four moves).
    assert isinstance(res.mean, ProbeResult)
    assert len(res.mean.steps) == 4
    assert len(rehearsal.mean_states) == 4
    utils.reset_config({})


def test_a_fixed_plan_of_the_same_lines_wins_in_fewer_draws():
    """The plan the function stands in for: four fixed moves overshoot nothing
    here, yet a bounded function shows which draws a short plan loses."""
    sim, ctx = _probe()
    res = sim.run(_until_goal(4), render=False)
    assert [d["success"] for d in res.draws] == [True, True, False, True]
    assert res.p_hat == pytest.approx(0.75)
    assert ctx.live_rehearsals[0].wins == [True, True, False, True]
    fixed = sim.reset().run("\n".join([_STEP] * 2), render=False)
    assert fixed.p_hat == pytest.approx(0.5)
    assert not ctx.live_rehearsals[-1].open_ended
    utils.reset_config({})


def test_a_plan_function_reads_values_and_runs_once_with_draws_0():
    """``value`` reads a feature to compute a parameter, and ``draws=0`` runs
    the lines the function yields at the model's values."""
    sim, _ = _probe()

    def plan(s):
        yield _STEP
        left = 0.95 - s.value("block0:block", "x")
        yield f"Move(block0:block)[{min(left, 1.0):.4f}]"

    res = sim.run(plan, render=False, draws=0)
    assert isinstance(res, ProbeResult)
    assert len(res.steps) == 2
    utils.reset_config({})


def test_a_plan_function_is_refused_where_it_breaks_the_rules():
    """A function that is no generator, yields no plan line, names an unknown
    atom or feature, raises, or runs away is refused with the reason."""
    sim, ctx = _probe(continual_plan_function_max_lines=5)

    def endless(_s):
        while True:
            yield _STEP

    def raises(_s):
        yield _STEP
        raise RuntimeError("boom")

    def bad_atom(s):
        yield _STEP
        if s.holds("Nowhere(block0:block)"):
            yield _STEP

    def bad_value(s):
        yield _STEP
        s.value("block0:block", "height")

    def no_atom(s):
        s.holds("nothing")
        yield _STEP

    def not_a_line(_s):
        yield 3

    for function, message in ((lambda _s: _STEP, "yields its lines"),
                              (endless, "more than 5 lines"),
                              (raises, "raised after 1 line"),
                              (bad_atom, "Nowhere"), (bad_value,
                                                      "has the features"),
                              (no_atom, "names no atom"), (not_a_line,
                                                           "yielded 3")):
        with pytest.raises(ValueError, match=message):
            sim.reset().run(function, render=False)
    assert not ctx.live_rehearsals
    with pytest.raises(ValueError, match="the other modes take plan text"):
        sim.run(_until_goal(2), render=False, physics_sweep=True)
    utils.reset_config({})


def test_a_plan_function_needs_its_flag():
    """Without ``continual_plan_function`` a rehearsal takes plan text."""
    sim, _ = _probe(continual_plan_function=False)
    with pytest.raises(ValueError, match="takes plan text"):
        sim.run(_until_goal(2), render=False)
    utils.reset_config({})


def test_draws_that_share_no_first_line_cover_no_request():
    """A function whose first line differs between draws leaves no rehearsal a
    request could match, and the report says so."""
    sim, ctx = _probe()
    starts = (0.0, 0.1, 0.2, 0.3)

    def provider(num, fresh=False):
        del fresh
        draws = []
        for gain, x in zip(_GAINS, starts):
            start = ctx.current_observation.copy()
            start.set(_block, "x", x)
            draws.append(({"friction": gain}, start))
        return draws[:num]

    ctx.joint_draws_provider = provider

    def plan(s):
        yield f"Move(block0:block)[{0.9 - s.value('block0:block', 'x'):.1f}]"

    res = sim.run(plan, render=False)
    assert not ctx.live_rehearsals
    assert "share no first line" in res.text
    utils.reset_config({})


# The goal of the tests on endings: the block between two marks. Move only
# adds to x, so a block past the band is lost for good.
_InBand = Predicate("InBand", [_block_type],
                    lambda s, o: 0.9 <= s.get(o[0], "x") <= 1.1)
_PastHalf = Predicate("PastHalf", [_block_type],
                      lambda s, o: s.get(o[0], "x") > 0.5)
_FIRST = "Move(block0:block)[0.4]"


def _band_probe(gains, observe=None):
    """A probe whose goal is the band; ``observe`` maps a draw's number, a
    state and its step to what the agent would see of it."""
    sim, ctx = _probe(gains)
    ctx.predicates = ctx.predicates | {_InBand, _PastHalf}
    ctx.current_task = Task(ctx.current_task.init,
                            {GroundAtom(_InBand, [_block])})
    if observe is not None:

        def observer(start, from_observation, draw):
            del from_observation
            view = BranchObserver([], functools.partial(observe, draw),
                                  lambda frames: frames[-1], None,
                                  contextlib.nullcontext, 1)
            view.step(start, None)
            return view

        ctx.branch_observer_provider = observer
    sim.reset()
    ctx.current_observation = sim._require_state()
    return sim, ctx


def _two_endings(s):
    """A first part the rest can still be chosen after, then one of two
    endings: 0.5 more where the block is short of half, else 0.25."""
    yield _FIRST
    if s.holds("PastHalf(block0:block)"):
        yield "Move(block0:block)[0.25]"
    else:
        yield "Move(block0:block)[0.6]"


def test_two_endings_cover_the_draws_that_one_ending_does_not():
    """Each draw follows the ending its own look chooses.

    A fixed ending wins in the draws it suits alone.
    """
    gains = (1.0, 1.0, 1.0, 1.5, 1.5, 1.6)
    sim, ctx = _band_probe(gains)
    fixed = [
        sim.reset().run(f"{_FIRST}\nMove(block0:block)[{more}]", render=False)
        for more in ("0.6", "0.25")
    ]
    assert [r.p_hat for r in fixed] == [0.5, 0.5]
    res = sim.reset().run(_two_endings, render=False)
    assert res.p_hat == pytest.approx(1.0)
    rehearsal = ctx.live_rehearsals[-1]
    # A request can cover the first part alone, and all six wins count.
    assert rehearsal.plan_text == _FIRST
    assert rehearsal.open_ended and rehearsal.wins == [True] * 6
    utils.reset_config({})


def test_a_wrong_step_that_cannot_be_undone_has_no_winning_branch():
    """Where the first part itself takes most draws past the goal, as a wrong
    release in Balloons does, no ending wins them back.

    A function that tries one ending after the other does not either: a
    draw goes on from where the first ending left it.
    """
    gains = (1.0, 3.0, 3.0, 3.0)
    sim, ctx = _band_probe(gains)
    res = sim.run(_two_endings, render=False)
    assert [d["success"] for d in res.draws] == [True, False, False, False]
    assert ctx.live_rehearsals[-1].wins == [True, False, False, False]
    # Two draws need 0.6 more and two need 0.25: the first ending has taken
    # two past the band when the second one runs.
    sim, _ = _band_probe((1.0, 1.0, 1.6, 1.6))

    def both(s):
        yield _FIRST
        yield "Move(block0:block)[0.6]"
        if not s.holds("InBand(block0:block)"):
            yield "Move(block0:block)[0.25]"

    res = sim.run(both, render=False)
    assert [d["success"] for d in res.draws] == [True, True, False, False]
    utils.reset_config({})


def test_a_choice_near_its_threshold_goes_wrong_in_some_draws():
    """The function reads what the agent would observe, noise included.

    A block just short of half reads past it in two draws; they take the
    wrong ending and count as not won.
    """
    offsets = (0.0, 0.0, 0.15, 0.15)

    def noisy(draw, state, step):
        del step
        frame = state.copy()
        frame.set(_block, "x", state.get(_block, "x") + offsets[draw])
        return frame

    sim, _ = _band_probe((1.0, 1.0, 1.0, 1.0))
    assert sim.run(_two_endings, render=False).p_hat == pytest.approx(1.0)
    sim, _ = _band_probe((1.0, 1.0, 1.0, 1.0), noisy)
    res = sim.run(_two_endings, render=False)
    assert [d["success"] for d in res.draws] == [True, True, False, False]
    assert res.draws[2]["lines"][1] == "Move(block0:block)[0.25]"
    utils.reset_config({})


def test_a_choice_on_what_no_observation_shows_is_refused():
    """A function may not ask the simulator, count the draws, draw a random
    number or read a value the observation lacks."""
    sim, ctx = _band_probe((1.0, 1.5, 1.0, 1.5))
    count = []
    rng = np.random.default_rng(0)

    def _asks():
        return sim

    def asks_sim(s):
        yield _FIRST
        if _asks().joint_draws and s.holds("PastHalf(block0:block)"):
            yield _FIRST

    def counts(_s):
        count.append(1)
        yield _FIRST
        yield f"Move(block0:block)[0.{len(count) % 9 + 1}]"

    def rolls(_s):
        yield _FIRST
        yield f"Move(block0:block)[{rng.uniform():.4f}]"

    for function, message in ((asks_sim, "uses `sim`, the simulator"),
                              (counts, "chose other lines"),
                              (rolls, "chose other lines")):
        with pytest.raises(PlanFunctionError, match=message):
            sim.reset().run(function, render=False)
    ctx.predicates = ctx.predicates | {
        Predicate("Strong", [_block_type],
                  lambda s, _o: s.simulator_state["friction"] > 1)
    }

    def reads_hidden(s):
        yield _FIRST
        if s.holds("Strong(block0:block)"):
            yield _FIRST

    with pytest.raises(PlanFunctionError, match="what an observation shows"):
        sim.reset().run(reads_hidden, render=False)
    assert not ctx.live_rehearsals
    utils.reset_config({})


def test_shared_lines_and_path_lines():
    """Paths are compared without their spacing; the report groups the draws by
    what follows the shared lines."""
    paths = [["A(x)[1]", "B(x)[]"], ["A(x)[ 1 ]", "C(x)[]"],
             ["A(x)[1]", "B(x)[]"]]
    assert shared_lines(paths) == 1
    assert shared_lines([]) == 0
    assert shared_lines([["A(x)[1]"], []]) == 0
    # A path that ended with its episode bounds nothing; one that stopped
    # for another reason, or that parts from the others before, does.
    two = ["A(x)[1]", "B(x)[]"]
    assert shared_lines([two, two[:1]]) == 1
    assert shared_lines([two, two[:1]], [False, True]) == 2
    assert shared_lines([two, two[:1]], [True, True]) == 2
    assert shared_lines([two, ["C(x)[]"]], [False, True]) == 0
    lines = path_lines(paths, [True, False, True])
    assert "took 2 path(s) over the 3 draws" in lines[0]
    assert "draws 0, 2 (2 of 2 won)" in lines[1]
    assert lines[2].strip() == "B(x)[]"
    assert "draws 1 (0 of 1 won)" in lines[3]
    assert issubclass(PlanFunctionError, ValueError)
