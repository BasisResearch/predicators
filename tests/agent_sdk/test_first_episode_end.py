"""A rehearsed play ends where the real level ends: at its first win or loss.

The real level judges the episode after every step and stops at the
first end. A plan goes on after that in a rehearsal's text, but nothing
it does there can change the outcome. Each case here plays one recorded
state sequence through the real level's own runner and through the
rehearsal's scoring, for the evaluator of each domain, and asks for one
verdict at one step.
"""
# pylint: disable=protected-access
import contextlib
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pytest
from gym.spaces import Box

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe, ProbeJointResult, \
    ProbeResult
from predicators.agent_sdk.plan_execution import execute_plan_forward
from predicators.agent_sdk.sketch_types import SketchStep
from predicators.agent_sdk.tools.verdicts import _EvalStateCollector, \
    score_conditions
from predicators.envs.base_env import BaseEnv
from predicators.envs.pybullet_balance2 import Balance2Evaluator
from predicators.envs.pybullet_balloons import BalloonsEvaluator
from predicators.envs.pybullet_boil import BoilJugEvaluator
from predicators.envs.pybullet_fan import FanTransferEvaluator
from predicators.run.episode import EpisodeRunner, EpisodeState
from predicators.structs import Action, EnvironmentTask, GroundAtom, \
    LowLevelTrajectory, Object, Predicate, State, Task, TaskEvaluator, Type
from tests.agent_sdk.test_belief_probe_joint import _block, _joint_ctx, \
    _on_observation, _ReachedHi
from tests.envs.test_domino_winning_push import _GO, _WAIT, _begin, \
    _domino_env, _play

# (verdict, the number of states the episode has where it ends)
_Verdict = Tuple[str, Optional[int]]


class _RecordedLevel(BaseEnv):
    """A real level whose steps show a recorded state sequence: how it ends the
    episode is ``BaseEnv``'s own code."""

    def __init__(self, evaluator: TaskEvaluator,
                 states: Sequence[State]) -> None:
        # Nothing of a simulated env is needed, so its set-up is skipped.
        # pylint: disable=super-init-not-called
        self._states = list(states)
        self._at = 0
        self._current_task = EnvironmentTask(states[0],
                                             evaluator.goal,
                                             evaluator=evaluator)

    @classmethod
    def get_name(cls) -> str:
        return "recorded_level"

    def simulate(self, state: State, action: Action) -> State:
        raise NotImplementedError

    def _generate_train_tasks(self) -> List[EnvironmentTask]:
        return []

    def _generate_test_tasks(self) -> List[EnvironmentTask]:
        return [self._current_task]

    @property
    def predicates(self) -> Set[Predicate]:
        return {atom.predicate for atom in self._current_task.goal}

    @property
    def goal_predicates(self) -> Set[Predicate]:
        return self.predicates

    @property
    def types(self) -> Set[Type]:
        return {obj.type for obj in self._states[0]}

    @property
    def action_space(self) -> Box:
        return Box(0.0, 1.0, (1, ))

    def render_state_plt(self, *_: Any, **__: Any) -> Any:
        raise NotImplementedError

    def reset(self, train_or_test: str, task_idx: int, **_: Any) -> State:
        del train_or_test, task_idx
        self._at = 0
        return self._states[0]

    def step(self, action: Action, **_: Any) -> State:
        del action
        self._at += 1
        return self._states[self._at]

    def get_observation(self, **_: Any) -> State:
        return self._states[self._at]

    def goal_reached(self) -> bool:
        return self._current_task.task.goal_holds(self._states[self._at])


def _real(evaluator: TaskEvaluator, states: Sequence[State]) -> _Verdict:
    """The verdict of the real level's runner on ``states``."""
    level = EpisodeRunner(_RecordedLevel(evaluator, states), None, None, set())
    level.reset("test", 0)
    for _ in states[1:]:
        if level.episode_state is not EpisodeState.NOT_FINISHED:
            break
        level.step(Action(np.zeros(1, dtype=np.float32)))
    names = {EpisodeState.WIN: "won", EpisodeState.GAME_OVER: "lost"}
    if level.episode_state not in names:
        return "open", None
    return names[level.episode_state], level.num_steps + 1


def _rehearsed(evaluator: TaskEvaluator,
               states: Sequence[State],
               line_length: int,
               prefix: int = 0) -> _Verdict:
    """The rehearsal's verdict on ``states``, run as lines of ``line_length``
    steps after an episode of ``prefix`` steps."""
    model = SimpleNamespace(last_trajectory=None)
    collector = _EvalStateCollector(model, states[prefix], evaluator,
                                    states[:prefix], [None] * prefix)
    line = SimpleNamespace(name="Skill", objects=[], params=[])
    at = prefix
    while at < len(states) - 1 and collector.end_state() is None:
        part = list(states[at:at + line_length + 1])
        model.last_trajectory = LowLevelTrajectory(
            part, [Action(np.zeros(1, dtype=np.float32))] * (len(part) - 1))
        collector.on_step(len(collector.line_ends),
                          SimpleNamespace(option=line, post_state=part[-1]))
        at += len(part) - 1
    verdict = collector.verdict()
    if collector.end is None:
        assert not verdict["terminated"]
        return "open", None
    assert verdict["terminated"]
    assert collector.end_state() is states[prefix + collector.end - 1]
    return "won" if verdict["solved"] else "lost", prefix + collector.end


# -- The recorded sequences of four domains ---------------------------------

_BALL = Object("ball", Type("ball", ["x", "y", "z"]))
_BOX = Object("box", Type("box", ["z", "speed"]))
_BALLOON = Object("balloon0", Type("balloon", ["popped"]))
_JUG = Object("jug0", Type("jug", ["broken", "boiled"]))
_SPAN = Object(
    "span0",
    Type("block", ["z", "half_z", "roll", "pitch", "is_held", "balanced"]))
_LEG = Object("leg", Type("leg", ["z", "half_z"]))


def _atoms(obj: Object, feature: str, low: float, high: float) -> set:
    inside = Predicate("Inside", [obj.type],
                       lambda s, o: low < s.get(o[0], feature) < high)
    return {GroundAtom(inside, [obj])}


def _ball(x: float, z: float = 0.44) -> State:
    return State({_BALL: np.array([x, 0.0, z])})


def _hang(z: float, popped: float = 0.0) -> State:
    return State({
        _BOX: np.array([z, 0.0]),
        _BALLOON: np.array([popped]),
    })


def _jug(boiled: float, broken: float = 0.0) -> State:
    return State({_JUG: np.array([broken, boiled])})


def _beam(balanced: float, falls: bool = False) -> State:
    return State({
        _SPAN:
        np.array([0.525, 0.025, 1.2 if falls else 0.0, 0.0, 0.0, balanced]),
        _LEG:
        np.array([0.45, 0.05]),
    })


def _evaluator(domain: str) -> TaskEvaluator:
    if domain == "fan":
        return FanTransferEvaluator(_atoms(_BALL, "x", -0.04, 0.04))
    if domain == "balloons":
        return BalloonsEvaluator(_atoms(_BOX, "z", 0.7, 0.8))
    if domain == "boil":
        return BoilJugEvaluator(_atoms(_JUG, "boiled", 0.5, 1.5))
    return Balance2Evaluator(_atoms(_SPAN, "balanced", 0.5, 1.5),
                             lose_on_fall=True,
                             dwell_steps=24)


# name: (domain, states, the verdict and where it falls)
_CASES: Dict[str, Tuple[str, List[State], _Verdict]] = {
    "fan: the ball settles, then drifts off":
    ("fan", [_ball(0.5)] * 60 + [_ball(0.0)] * 40 + [_ball(0.1)] * 90, ("won",
                                                                        81)),
    "fan: the ball settles, drifts, then falls":
    ("fan", [_ball(0.5)] * 60 + [_ball(0.0)] * 40 + [_ball(0.1)] * 90 +
     [_ball(0.1, 0.1)] * 30, ("won", 81)),
    "fan: the ball settles only at the end":
    ("fan", [_ball(0.5)] * 60 + [_ball(0.0)] * 21, ("won", 81)),
    "fan: the ball stops one step short of the dwell":
    ("fan", [_ball(0.5)] * 60 + [_ball(0.0)] * 20 + [_ball(0.1)] * 90, ("open",
                                                                        None)),
    "fan: the ball falls before it settles":
    ("fan", [_ball(0.5)] * 60 + [_ball(0.5, 0.1)] * 5 + [_ball(0.0)] * 40,
     ("lost", 61)),
    "balloons: the box hangs, then rises out":
    ("balloons", [_hang(0.4)] * 60 + [_hang(0.75)] * 40 + [_hang(0.9)] * 90,
     ("won", 86)),
    "balloons: the box hangs, rises, then a balloon bursts":
    ("balloons", [_hang(0.4)] * 60 + [_hang(0.75)] * 40 + [_hang(0.9)] * 90 +
     [_hang(1.0, 1.0)] * 30, ("won", 86)),
    "balloons: a balloon bursts first":
    ("balloons", [_hang(0.4)] * 60 + [_hang(0.75, 1.0)] * 60, ("lost", 61)),
    "boil: the goal holds, then is undone":
    ("boil", [_jug(0.0)] * 60 + [_jug(1.0)] * 40 + [_jug(0.0)] * 90, ("won",
                                                                      61)),
    "boil: the goal holds, is undone, then the jug breaks":
    ("boil", [_jug(0.0)] * 60 + [_jug(1.0)] * 40 + [_jug(0.0)] * 90 +
     [_jug(0.0, 1.0)] * 30, ("won", 61)),
    "boil: the goal holds for one step":
    ("boil", [_jug(0.0)] * 60 + [_jug(1.0)] + [_jug(0.0)] * 90, ("won", 61)),
    "balance: the beam balances, then tips onto the table":
    ("balance", [_beam(0.0)] * 60 + [_beam(1.0)] * 40 + [_beam(0.0)] * 90,
     ("won", 84)),
    "balance: the beam balances, then a block falls":
    ("balance", [_beam(0.0)] * 60 + [_beam(1.0)] * 40 + [_beam(0.0)] * 90 +
     [_beam(0.0, True)] * 30, ("won", 84)),
    # The one case that was too lenient: the fall passes, and the last
    # state looks unhurt.
    "balance: a block falls for a moment, and nothing wins":
    ("balance",
     [_beam(0.0)] * 60 + [_beam(0.0, True)] * 10 + [_beam(0.0)] * 90, ("lost",
                                                                       61)),
    "balance: a block falls for a moment, then the beam balances":
    ("balance", [_beam(0.0)] * 60 + [_beam(0.0, True)] * 10 +
     [_beam(0.0)] * 90 + [_beam(1.0)] * 40, ("lost", 61)),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_a_rehearsal_gets_the_real_verdict_on_the_same_states(
        name: str) -> None:
    """The verdict and its step are those of the real level, for lines that end
    anywhere and for a rehearsal that starts mid-episode."""
    utils.reset_config({"env": "pybullet_balloons"})
    domain, states, expected = _CASES[name]
    evaluator = _evaluator(domain)
    assert _real(evaluator, states) == expected
    for line_length in (1, 7, 50, len(states)):
        for prefix in (0, 40, 59):
            assert _rehearsed(evaluator, states, line_length,
                              prefix) == expected, (line_length, prefix)


def test_random_sequences_get_the_real_verdict() -> None:
    """Rehearsal and real level agree on sequences that enter and leave the
    goal, and the lost states, at random."""
    utils.reset_config({"env": "pybullet_balloons"})
    rng = np.random.default_rng(0)
    pools: Dict[str, List[State]] = {
        "fan": [_ball(0.5),
                _ball(0.0),
                _ball(0.02),
                _ball(0.1, 0.1)],
        "balloons": [_hang(0.4),
                     _hang(0.75),
                     _hang(0.76),
                     _hang(1.0, 1.0)],
        "boil": [_jug(0.0), _jug(0.0),
                 _jug(1.0), _jug(0.0, 1.0)],
        "balance": [_beam(0.0),
                    _beam(1.0),
                    _beam(1.0),
                    _beam(0.0, True)],
    }
    seen = set()
    for domain, pool in pools.items():
        evaluator = _evaluator(domain)
        for _ in range(40):
            states = [pool[0]]
            while len(states) < 150:
                pick = rng.choice(4, p=[0.35, 0.3, 0.3, 0.05])
                states += [pool[pick]] * int(rng.integers(1, 45))
            real = _real(evaluator, states)
            seen.add((domain, real[0]))
            assert _rehearsed(evaluator, states, int(rng.integers(1,
                                                                  60))) == real
    assert {(d, v) for d in pools for v in ("won", "lost")} <= seen


def test_a_played_domino_level_gets_the_real_verdict() -> None:
    """A Domino chain pushed in the simulator: the plan runs on after the
    purple falls, and the win stands, also when the purple is later put back
    up."""
    env = _domino_env()
    try:
        states = _begin(env, gap=False)
        actions: List[Action] = []
        _play(env, states, actions, [_GO, _WAIT])
        won = len(states)
        # The skill's own next steps, which the real level never takes.
        for _ in range(20):
            states.append(env.step(actions[-1]))
            actions.append(actions[-1])
        goal = env.get_test_tasks()[0].task.goal
        assert not all(atom.holds(states[won - 2]) for atom in goal)

        def rehearsed(played: Sequence[State]) -> _Verdict:
            model = SimpleNamespace(last_trajectory=LowLevelTrajectory(
                list(played), actions[:1] * (len(played) - 1)))
            evaluator = env.get_test_tasks()[0].task.evaluator
            collector = _EvalStateCollector(model, played[0], evaluator)
            option = actions[0].get_option()
            collector.on_step(
                0, SimpleNamespace(option=option, post_state=played[-1]))
            verdict = collector.verdict(env)
            return ("won" if verdict["solved"] else
                    "lost" if verdict["terminated"] else "open", collector.end)

        assert rehearsed(states) == ("won", won)
        assert rehearsed(states[:won]) == ("won", won)
        assert rehearsed(states[:won - 1]) == ("open", None)
        assert rehearsed(states + states[:1] * 30) == ("won", won)

        # The real level, played by its own runner with the same actions.
        level = EpisodeRunner(env, None, None, env.predicates)
        level.reset("test", 0)
        for action in actions:
            if level.episode_state is not EpisodeState.NOT_FINISHED:
                break
            level.step(action)
        assert level.episode_state is EpisodeState.WIN, level.reason
        assert level.num_steps + 1 == won
    finally:
        env.dispose()


# -- What a rehearsal does after the first end -------------------------------


class _DwellModel:
    """Each skill moves the block to its parameter over three steps, by way of
    ``x`` 0.95 on its second step when the parameter is 0.2."""

    def __init__(self) -> None:
        self.friction = 0.0
        self.num_calls = 0
        self.last_trajectory: Any = None
        self.last_execution_failure = None

    def get_next_state_and_num_actions(self, state: State,
                                       option: Any) -> Tuple[State, int]:
        """The block's path over the skill's three steps."""
        self.num_calls += 1
        target = float(option.params[0])
        path = [target] * 3
        if abs(target - 0.2) < 1e-6:
            path[1] = 0.95
        states = [state]
        for x in path:
            states.append(state.copy())
            states[-1].set(_block, "x", x)
        self.last_trajectory = LowLevelTrajectory(
            states, [Action(np.zeros(1, dtype=np.float32))] * 3)
        return states[-1], 3


class _HoleLoses(TaskEvaluator):
    """A block between 0.55 and 0.9 loses, at that step alone."""

    def terminated(self, state: State) -> bool:
        return self._lost(state) or super().terminated(state)

    @staticmethod
    def _lost(state: State) -> bool:
        return 0.55 <= state.get(_block, "x") < 0.9

    def _certify(self,
                 states: Any,
                 step_options: Any,
                 sim_env: Any = None) -> Tuple[bool, str]:
        del step_options, sim_env
        return not any(map(self._lost, states)), ""


def _probe(monkeypatch: Any) -> Tuple[BeliefProbe, Any, Any]:
    ctx, model, _, _ = _joint_ctx(  # type: ignore[no-untyped-call]
        (0.3, 0.7))
    ctx.probe_engine_available = True
    ctx.current_task = Task(ctx.current_task.init,
                            ctx.current_task.goal,
                            evaluator=_HoleLoses(ctx.current_task.goal))
    dwell = _DwellModel()
    for name in ("get_next_state_and_num_actions", "last_trajectory"):
        monkeypatch.setattr(model, name, getattr(dwell, name), raising=False)
    plain = dwell.get_next_state_and_num_actions

    def moves(state: State, option: Any) -> Tuple[State, int]:
        out = plain(state, option)
        model.last_trajectory = dwell.last_trajectory
        return out

    monkeypatch.setattr(model, "get_next_state_and_num_actions", moves)
    sim = BeliefProbe(ctx)
    _on_observation(sim, ctx)  # type: ignore[no-untyped-call]
    return sim, ctx, dwell


_MOVE = "Move(block0:block)"
_HI = "{ReachedHi(block0:block)}"


def test_a_draw_stops_at_a_win_inside_a_skill(monkeypatch: Any) -> None:
    """The goal holds for one step in the middle of line 2 of 3: the draw wins
    there, its later line never runs, and no condition is charged for that."""
    sim, ctx, dwell = _probe(monkeypatch)
    utils.update_config({"continual_plan_conditions_strict": True})
    plan = (f"{_MOVE}[0.3]\n{_MOVE}[0.2] -> {_HI}\n"
            f"{_MOVE}[0.6] during {_HI} -> {_HI}")
    res = sim.run(plan, render=False)
    assert isinstance(res, ProbeJointResult)
    assert [d["solved"] for d in res.draws] == [True, True]
    assert [d["lost_line"] for d in res.draws] == [None, None]
    assert [d["ended_line"] for d in res.draws] == [1, 1]
    # Three steps of line 1, two of line 2.
    assert [d["num_actions"] for d in res.draws] == [5, 5]
    assert all(d["goal_reached"] for d in res.draws)
    # Two lines in each draw, then the whole plan from the belief mean.
    assert dwell.num_calls == 2 * 2 + 3
    assert res.conditions == {
        (1, "end", _HI[1:-1]): (2, 2),
        (2, "during", _HI[1:-1]): (2, 2),
        (2, "end", _HI[1:-1]): (2, 2),
    }
    assert "solved (5 actions)" in res.text
    [kept] = ctx.live_rehearsals
    assert kept.plan_text == plan
    assert kept.wins == [True, True]
    assert kept.moving_lines == [[0], [0]]
    # The state after the line that won is the skill's own end, which the
    # prediction check compares with a real step that did not win.
    assert [s.get(_block, "x") for s in kept.line_states[0]] == \
        pytest.approx([0.3, 0.2])
    # The mean rollout is judged alike.
    assert isinstance(res.mean, ProbeResult)
    assert sim._score_rollout(res.mean, True) == {
        "solved": True,
        "lost": False
    }
    utils.reset_config({})


def test_a_draw_stops_at_a_loss_that_passes(monkeypatch: Any) -> None:
    """A loss on line 1 counts though line 2 leaves the lost states and reaches
    the goal; a condition of a line that never ran is not kept."""
    sim, ctx, _ = _probe(monkeypatch)
    res = sim.run(f"{_MOVE}[0.6]\n{_MOVE}[0.95] -> {_HI}", render=False)
    assert [d["solved"] for d in res.draws] == [False, False]
    assert [d["lost"] for d in res.draws] == [True, True]
    assert [d["lost_line"] for d in res.draws] == [0, 0]
    assert [d["goal_reached"] for d in res.draws] == [False, False]
    assert res.conditions == {}
    assert ctx.live_rehearsals[0].lost_lines == [0, 0]
    utils.reset_config({})


def test_trials_are_judged_at_the_first_end(monkeypatch: Any) -> None:
    """``sim.run(trials=N, solved=True)`` stops and scores a trial as a draw is
    scored."""
    sim, ctx, dwell = _probe(monkeypatch)
    # The trials belong to a session without the joint belief.
    ctx.joint_draws_provider = None
    won = sim.run(f"{_MOVE}[0.2]\n{_MOVE}[0.6]", trials=3, solved=True)
    assert [t["solved"] for t in won.trials] == [True] * 3
    assert [t["goal_reached"] for t in won.trials] == [True] * 3
    assert [t["num_actions"] for t in won.trials] == [2] * 3
    assert dwell.num_calls == 3
    lost = sim.reset().run(f"{_MOVE}[0.6]\n{_MOVE}[0.95]",
                           trials=2,
                           solved=True)
    assert [t["solved"] for t in lost.trials] == [False] * 2
    assert [t["goal_reached"] for t in lost.trials] == [False] * 2
    utils.reset_config({})


def test_an_evaluator_that_raises_leaves_the_draw_unscored(
        monkeypatch: Any) -> None:
    """The rollout runs to its end and counts by its goal atoms."""
    sim, ctx, _ = _probe(monkeypatch)

    def broken(states: Any) -> bool:
        raise RuntimeError(f"no verdict on {len(states)} states")

    monkeypatch.setattr(ctx.current_task.evaluator, "terminated_trajectory",
                        broken)
    res = sim.run(f"{_MOVE}[0.3]\n{_MOVE}[0.95]", render=False)
    assert [d["solved"] for d in res.draws] == [None, None]
    assert [d["success"] for d in res.draws] == [True, True]
    assert [d["num_actions"] for d in res.draws] == [6, 6]
    utils.reset_config({})


def test_execution_stops_where_the_episode_ends() -> None:
    """``end_state`` ends the plan at the state it names, and a failure of the
    same skill after that state is not one of the plan."""
    ctx, _, _, _ = _joint_ctx()  # type: ignore[no-untyped-call]
    dwell: Any = _DwellModel()
    move = next(o for o in ctx.options if o.name == "Move")
    plan = [
        move.ground([_block], np.array([x], dtype=np.float32))
        for x in (0.3, 0.2, 0.6)
    ]
    collector = _EvalStateCollector(dwell, ctx.current_task.init,
                                    TaskEvaluator(ctx.current_task.goal))

    def fails_at_the_end(state: State, option: Any) -> Tuple[State, int]:
        post, _ = _DwellModel.get_next_state_and_num_actions(
            dwell, state, option)
        return post, 0 if abs(option.params[0] - 0.2) < 1e-6 else 3

    with contextlib.ExitStack() as stack:
        stack.callback(utils.reset_config, {})
        dwell.get_next_state_and_num_actions = fails_at_the_end
        result = execute_plan_forward(ctx.current_task,
                                      plan,
                                      dwell,
                                      predicates=set(),
                                      on_step=collector.on_step,
                                      stop_on_failure=True,
                                      end_state=collector.end_state)
    assert len(result.steps) == 2
    assert result.first_failure_idx is None
    assert result.goal_reached
    assert result.final_state.get(_block, "x") == pytest.approx(0.95)
    assert collector.cut_short
    step = SketchStep(move, [_block],
                      subgoal_atoms={GroundAtom(_ReachedHi, [_block])})
    key = (1, "end", _HI[1:-1])
    # The skill's outcome was never seen: a win leaves nothing to break it,
    # a loss is read where the episode stopped.
    assert score_conditions([step] * 3, collector, None, won=True) == {
        (0, "end", _HI[1:-1]): False,
        key: True,
        (2, "end", _HI[1:-1]): True,
    }
    assert score_conditions([step] * 3, collector, None) == {
        (0, "end", _HI[1:-1]): False,
        key: True,
    }
