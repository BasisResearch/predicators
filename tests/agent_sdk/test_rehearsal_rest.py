"""With ``continual_rehearsal_rest`` a rehearsed draw wins only at rest.

The real level ends at the first step that meets the task's win rule. A
learned model can meet that rule with a body that still creeps, so a
rehearsal also asks that nothing but the robot moves.
"""
# pylint: disable=protected-access
from types import SimpleNamespace
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe, ProbeJointResult, \
    ProbeResult
from predicators.agent_sdk.sketch_types import SketchStep
from predicators.agent_sdk.tools.verdicts import _EvalStateCollector, \
    score_conditions
from predicators.envs.pybullet_fan import FanTransferEvaluator
from predicators.structs import Action, GroundAtom, LowLevelTrajectory, \
    Object, Predicate, State, Task, TaskEvaluator, Type
from tests.agent_sdk.test_belief_probe_joint import _block, _joint_ctx, \
    _on_observation

_BALL = Object("ball", Type("ball", ["x", "y", "z"]))
_POT = Object("pot", Type("pot", ["x", "y", "z", "roll", "heat"]))
_ROBOT = Object("robot", Type("robot", ["x"]))
_NEAR = Predicate("Near", [_BALL.type],
                  lambda s, o: abs(s.get(o[0], "x")) < 0.04)


def _scene(x: float,
           z: float = 0.44,
           roll: float = 0.0,
           heat: float = 0.0) -> State:
    return State({
        _BALL: np.array([x, 0.0, z]),
        _POT: np.array([1.0, 0.0, 0.44, roll, heat]),
        _ROBOT: np.array([0.0]),
    })


def _fan() -> TaskEvaluator:
    return FanTransferEvaluator({GroundAtom(_NEAR, [_BALL])})


def _collector(
    states: Sequence[State],
    then: Optional[Callable[[State], State]] = None,
    lines: Sequence[int] = ()
) -> _EvalStateCollector:
    """A rollout of ``states`` whose world goes on with ``then``."""
    model = SimpleNamespace()
    if then is not None:
        model.hold_still = lambda state, action: then(state)
    collector = _EvalStateCollector(model, states[0])
    collector.states = list(states)
    collector.labels = [None] * (len(states) - 1)
    collector.actions = [Action(np.zeros(1, dtype=np.float32))
                         ] * (len(states) - 1)
    collector.line_ends = list(enumerate([*lines, len(states)]))
    return collector


def _judged(collector: _EvalStateCollector,
            max_steps: int = 120) -> Tuple[str, Optional[int], int]:
    """The verdict, where the rollout won at rest, and how many steps it was
    held for."""
    evaluator = _fan()
    ran = len(collector.states)
    collector.hold_until_rest(evaluator, [], max_steps)
    verdict, _ = collector.judge(evaluator, [], [], rest=True)
    kind = ("won" if verdict["solved"] else
            "lost" if verdict["terminated"] else "open")
    return kind, collector.won_at, len(collector.states) - ran


def _creep(step: float, start: float = -0.02, count: int = 30) -> List[State]:
    return [_scene(0.5)] * 5 + [_scene(start + step * k) for k in range(count)]


def _moves(step: float) -> Callable[[State], State]:
    return lambda s: _scene(s.get(_BALL, "x") + step, s.get(_BALL, "z"))


def test_a_ball_that_creeps_through_the_target_does_not_win() -> None:
    """At 0.29 mm a step the ball meets the win rule of the real level; held
    for longer it leaves the target."""
    utils.reset_config({"env": "pybullet_balloons"})
    states = _creep(2.9e-4, start=0.02)
    evaluator = _fan()
    plain, _ = _collector(states).judge(evaluator, [], [])
    assert plain["solved"]
    assert _judged(_collector(states, _moves(2.9e-4))) == ("open", None, 120)


def test_a_ball_that_comes_to_rest_wins_there() -> None:
    """In the plan, or while the robot holds still after it."""
    utils.reset_config({"env": "pybullet_balloons"})
    still = [_scene(0.0)] * 40
    # 21 states of dwell; the first of them is the last move.
    assert _judged(_collector([_scene(0.5)] * 5 + still)) == ("won", 26, 0)
    slowing = _collector(_creep(2.9e-4), _moves(0.0))
    assert _judged(slowing) == ("won", 35 + 6, 6)
    # The hold belongs to the plan's last line.
    assert slowing.line_of(41) == 0


def test_a_win_at_rest_is_not_undone_by_later_lines() -> None:
    """The real level ended before them."""
    utils.reset_config({"env": "pybullet_balloons"})
    states = ([_scene(0.5)] * 5 + [_scene(0.0)] * 40 + [_scene(0.1)] * 30 +
              [_scene(0.1, 0.1)] * 5)
    assert _judged(_collector(states, _moves(0.0))) == ("won", 26, 0)


def test_what_never_rests_is_judged_by_the_win_rule() -> None:
    """A body that sways inside the target for ever keeps its win."""
    utils.reset_config({"env": "pybullet_balloons"})
    states = [_scene(0.5)] * 5 + [_scene(0.001 * (k % 2)) for k in range(30)]
    sways = _collector(states, lambda s: _scene(0.001 - s.get(_BALL, "x")))
    assert _judged(sways) == ("won", None, 120)


def test_only_poses_count_as_motion() -> None:
    """A pot that heats is at rest, one that turns is not."""
    utils.reset_config({"env": "pybullet_balloons"})
    heats = [_scene(0.5)] * 5 + [_scene(0.0, heat=0.01 * k) for k in range(30)]
    assert _judged(_collector(heats))[0:2] == ("won", 26)
    turns = [_scene(0.5)] * 5 + [
        _scene(0.0, roll=0.001 * k) for k in range(30)
    ]
    assert _judged(_collector(turns, _moves(0.0)))[1] == 35 + 7


def test_a_loss_before_rest_is_a_loss() -> None:
    """In the plan, though the scene comes back from it, and in the hold."""
    utils.reset_config({"env": "pybullet_balloons"})
    states = _creep(2.9e-4) + [_scene(0.0, 0.1)] + [_scene(0.0)] * 40
    assert _judged(_collector(states)) == ("lost", None, 0)
    falls = _collector(_creep(2.9e-4), lambda s: _scene(0.0, 0.1))
    evaluator = _fan()
    falls.hold_until_rest(evaluator, [], 120)
    verdict, end = falls.judge(evaluator, [], [], rest=True)
    assert verdict["terminated"] and not verdict["solved"]
    assert end == 36 and falls.line_of(end) == 0


def test_a_plan_that_misses_the_win_rule_is_not_held() -> None:
    """Holding still is for a scene that meets the rule and still moves."""
    utils.reset_config({"env": "pybullet_balloons"})
    assert _judged(_collector([_scene(0.5)] * 40,
                              _moves(0.0))) == ("open", None, 0)


def test_conditions_past_a_win_at_rest_hold() -> None:
    """The episode is over: the outcome of the line it cut short and all of a
    later line have no state left to break them."""
    utils.reset_config({"env": "pybullet_balloons"})
    states = ([_scene(0.5)] * 5 + [_scene(0.0)] * 40 + [_scene(0.1)] * 30)
    near = {GroundAtom(_NEAR, [_BALL])}
    steps = [
        SketchStep(
            SimpleNamespace(name="Skill"),  # type: ignore[arg-type]
            [],
            subgoal_atoms=near,
            during_atoms=near) for _ in range(3)
    ]
    collector = _collector(states, lines=(3, 60))
    before = score_conditions(steps, collector, None)
    assert not any(before.values())
    assert _judged(collector)[0] == "won"
    after = score_conditions(steps, collector, None)
    # Line 1 starts with the ball still away from the target.
    assert {key[:2]: ok
            for key, ok in after.items()} == {
                (0, "during"): False,
                (0, "end"): False,
                (1, "during"): False,
                (1, "end"): True,
                (2, "during"): True,
                (2, "end"): True,
            }


class _CreepModel:
    """A block that a skill puts near the goal and that then creeps on: past
    the goal's far edge in the first draw, to a stop in the others."""

    def __init__(self) -> None:
        self.last_trajectory: Any = None
        self.sim_env: Any = None
        self.held: List[int] = []
        self._left = 0

    def get_next_state_and_num_actions(self, state: State,
                                       option: Any) -> Tuple[State, int]:
        """The skill: straight to its parameter, then on by a step."""
        x = float(option.params[0])
        states = [state]
        for at in (x, x + 0.001, x + 0.002):
            nxt = state.copy()
            nxt.set(_block, "x", at)
            states.append(nxt)
        self._left = 5
        self.last_trajectory = LowLevelTrajectory(
            states, [Action(np.zeros(1, dtype=np.float32))] * 3)
        return states[-1], 3

    def hold_still(self, state: State, action: Action) -> State:
        """One more step of the creep, for five steps."""
        del action
        nxt = state.copy()
        if self._left:
            self._left -= 1
            nxt.set(_block, "x", state.get(_block, "x") + 0.001)
        return nxt


@pytest.mark.parametrize("rest", [False, True])
def test_the_setting_reaches_the_draws(monkeypatch: Any, rest: bool) -> None:
    """Off, a draw is not held; on, it is held until it rests, wins there, and
    its last line no longer counts as moving."""
    ctx, model, _, _ = _joint_ctx(  # type: ignore[no-untyped-call]
        (0.3, 0.7))
    utils.update_config({"continual_rehearsal_rest": rest})
    ctx.probe_engine_available = True
    ctx.current_task = Task(ctx.current_task.init,
                            ctx.current_task.goal,
                            evaluator=TaskEvaluator(ctx.current_task.goal))
    creep = _CreepModel()
    steps: List[int] = []

    def moves(state: State, option: Any) -> Tuple[State, int]:
        out = creep.get_next_state_and_num_actions(state, option)
        model.last_trajectory = creep.last_trajectory
        return out

    def holds(state: State, action: Action) -> State:
        steps.append(1)
        return creep.hold_still(state, action)

    monkeypatch.setattr(model, "get_next_state_and_num_actions", moves)
    monkeypatch.setattr(model, "hold_still", holds, raising=False)
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)  # type: ignore[no-untyped-call]
    res = sim.run("Move(block0:block)[0.95]", render=False)
    assert isinstance(res, ProbeJointResult)
    assert [d["solved"] for d in res.draws] == [True, True]
    # Five steps of creep, then six at rest, in each of two draws.
    assert len(steps) == (22 if rest else 0)
    assert [d["moving_lines"] for d in res.draws] == \
        ([[], []] if rest else [[0], [0]])
    # The mean rollout is not held, so with the setting it stays open.
    assert isinstance(res.mean, ProbeResult)
    assert sim._score_rollout(res.mean, True) == (None if rest else {
        "solved": True,
        "lost": False
    })
    utils.reset_config({})
