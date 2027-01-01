"""Tests for which push a Domino win is judged by.

A first push may miss, and the agent may build another layout and push
again. The certificate judges the layout that stood when the winning
push began. The first half runs made-up episodes through the
certificate; the second half plays episodes in the simulator with the
general skills and has the env's own evaluator judge them.
"""
# pylint: disable=protected-access,no-member
import contextlib
import dataclasses
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe
from predicators.agent_sdk.tools import ToolContext
from predicators.code_sim_learning.base_simulator import base_simulator_class
from predicators.envs import create_new_env
from predicators.envs.pybullet_domino import cascade_probe
from predicators.envs.pybullet_domino.cascade_certificate import \
    check_cascade_legitimacy
from predicators.envs.pybullet_domino.env import DominoEvaluator
from predicators.ground_truth_models import get_gt_options
from predicators.option_model import _OracleOptionModel
from predicators.run.recording import sanitize_state
from predicators.structs import Action, Object, State
from tests.envs.test_cascade_certificate import _FALLEN_ROLL, _build_states, \
    _make_objects, _real_goal

_NUM_ACTIONS = 60
# A push that misses, then the push that starts the cascade.
_MISS, _WIN = (5, 9), (40, 45)
_FALLS = {"green": 42, "blue1": 46, "target": 50}


class _Replay:
    """A stand-in for the replay that keeps the layouts it was given."""

    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.layouts: List[State] = []
        self.params: List[Optional[Tuple[float, ...]]] = []

    def __call__(self, state: State, greens: Sequence[Object], goal: Any,
                 params: Optional[Tuple[float, ...]]) -> Tuple[bool, str]:
        del greens, goal
        self.layouts.append(state)
        self.params.append(params)
        return self.ok, "replay: outcome"


def _judge(objs: Dict[str, Object],
           pushes: Sequence[Tuple[int, int]] = (_MISS, _WIN),
           clean: bool = False,
           ok: bool = True,
           falls: Optional[Dict[str, int]] = None,
           foreign: Optional[Tuple[int, int]] = None,
           **kwargs: Any) -> Tuple[bool, str, _Replay, List[State]]:
    """The verdict on a made-up episode, with the k-th push's parameters
    ``(k,)``."""
    states = _build_states(objs, _NUM_ACTIONS,
                           _FALLS if falls is None else falls, **kwargs)
    labels: List[Any] = [("Wait", ("robot", ), ())] * _NUM_ACTIONS
    for k, (lo, hi) in enumerate(pushes):
        labels[lo:hi + 1] = [("Push", ("robot", ),
                              (float(k), ))] * (hi + 1 - lo)
    if foreign is not None:
        lo, hi = foreign
        labels[lo:hi + 1] = [("Push", ("robot", "blue1"), ())] * (hi + 1 - lo)
    replay = _Replay(ok)
    passed, reason = check_cascade_legitimacy(states,
                                              _real_goal(objs),
                                              labels,
                                              probe=replay,
                                              clean_push=lambda *_: clean)
    return passed, reason, replay, states


def _objs() -> Dict[str, Object]:
    return _make_objects(["green", "blue1", "blue2", "target"])


def _span(bad: float, lo: int, hi: int, fall: Optional[int]) -> List[float]:
    """A roll of ``bad`` from ``lo`` up to ``hi``, and a fall at ``fall``."""
    return [
        _FALLEN_ROLL
        if fall is not None and t >= fall else bad if lo <= t < hi else 0.0
        for t in range(_NUM_ACTIONS + 1)
    ]


def test_the_layout_before_the_winning_push_is_replayed() -> None:
    """After a push that missed, the replay gets the layout and the parameters
    of the push that began the cascade, and its outcome decides."""
    ok, reason, replay, states = _judge(_objs())
    assert ok, reason
    assert replay.layouts == [states[_WIN[0]]]
    assert replay.params == [(1.0, )]
    ok, reason, _, _ = _judge(_objs(), ok=False)
    assert not ok
    assert "does not reproduce the cascade" in reason


def test_one_push_is_judged_as_before() -> None:
    """With a single push nothing depends on which push won."""
    ok, reason, replay, states = _judge(_objs(), pushes=(_WIN, ))
    assert ok, reason
    assert replay.layouts == [states[_WIN[0]]]
    # Its clean contacts settle the verdict whatever moved before it.
    moving = [(0.7 + 0.001 * min(t, 40), 1.196) for t in range(61)]
    ok, _, replay, _ = _judge(_objs(),
                              pushes=(_WIN, ),
                              clean=True,
                              position_profiles={"blue2": moving})
    assert ok and not replay.layouts


@pytest.mark.parametrize("name,role", [("green", "green start block"),
                                       ("target", "target domino")])
def test_a_block_held_after_the_push_began_is_rejected(name: str,
                                                       role: str) -> None:
    """A push whose hand lifts the green, and then drops it on the chain, does
    not win, whatever the contacts or a replay say.

    The blue dominoes stay the robot's to hold.
    """
    held = {name: (41, 43)}
    falls = {"green": 46, "blue1": 48, "target": 50}
    ok, reason, replay, _ = _judge(_objs(),
                                   pushes=(_WIN, ),
                                   clean=True,
                                   falls=falls,
                                   held_spans=held)
    assert not ok and not replay.layouts
    assert role in reason
    assert "held at step 41, after the push began" in reason
    ok, reason, _, _ = _judge(_objs(),
                              pushes=(_WIN, ),
                              clean=True,
                              falls=falls,
                              held_spans={"blue2": (41, 43)})
    assert ok, reason


def test_a_push_during_the_cascade_is_not_the_winning_push() -> None:
    """A push that begins while dominoes fall is not judged by the half-fallen
    scene: the push that began the cascade is, also where the two pushes follow
    each other directly."""
    for later in ((44, 48), (47, 49), (46, 55)):
        first = (40, later[0] - 1) if later[0] == 46 else (40, 43)
        ok, reason, replay, states = _judge(_objs(), pushes=(first, later))
        assert ok, reason
        assert replay.layouts == [states[40]]
        assert replay.params == [(0.0, )]
    # Two pushes in direct succession, the first of which missed.
    ok, reason, replay, states = _judge(_objs(), pushes=((30, 39), (40, 45)))
    assert ok, reason
    assert replay.layouts == [states[40]]


def test_a_later_contact_does_not_change_the_push() -> None:
    """A push that began before the green fell stays the winning push when
    another one begins during the cascade."""
    falls = {"green": 42, "target": 52}
    # The green rocks on, so the scene does not rest before the target falls.
    rocking = [0.0] * 42 + [
        _FALLEN_ROLL + (0.05 if t % 2 else 0.0) for t in range(42, 61)
    ]
    ok, _, replay, states = _judge(_objs(),
                                   pushes=(_MISS, (15, 41), (44, 50)),
                                   falls=falls,
                                   ok=False,
                                   roll_profiles={"green": rocking})
    assert not ok
    assert replay.layouts == [states[15]]


@pytest.mark.parametrize("falls", [
    {
        "green": 20,
        "blue1": 53,
        "target": 56
    },
    {
        "green": 20,
        "blue1": 23,
        "target": 56
    },
    {
        "blue1": 23,
        "target": 56
    },
])
@pytest.mark.parametrize("pushes", [((15, 30), (50, 57)),
                                    ((15, 30), (31, 40), (50, 57)),
                                    ((15, 30), )])
@pytest.mark.parametrize("noisy", [False, True])
def test_a_target_felled_after_the_cascade_stopped_does_not_count(
        falls: Dict[str, int], pushes: Sequence[Tuple[int, int]],
        noisy: bool) -> None:
    """A push that topples dominoes, or the green alone, but not the target has
    failed: neither clean contacts nor a replay that would work make a later
    push, or the arm, win.

    A rehearsal joins noisy frames of the real episode to the exact
    states of its own rollout, and judges the same.
    """
    objs = _objs()
    kwargs: Dict[str, Any] = {}
    if noisy:
        rng = np.random.default_rng(0)
        kwargs["position_profiles"] = {
            name: [(0.7 + dx, y + dy) for dx, dy in np.where(
                np.arange(_NUM_ACTIONS + 1)[:, None] < 40,
                rng.normal(0.0, 0.005, (_NUM_ACTIONS + 1, 2)), 0.0)]
            for name, y in (("green", 1.0), ("blue1", 1.098), ("blue2", 1.196),
                            ("target", 1.294))
        }
    ok, reason, replay, _ = _judge(objs,
                                   pushes=pushes,
                                   falls=falls,
                                   clean=True,
                                   **kwargs)
    assert not ok
    assert "cascade had stopped" in reason or \
        "scene must stay standing" in reason, reason
    assert not replay.layouts


@pytest.mark.parametrize("breach, message", [
    ({
        "held_spans": {
            "green": (15, 18)
        }
    }, "was picked up"),
    ({
        "held_spans": {
            "target": (15, 18)
        }
    }, "was picked up"),
    ({
        "position_profiles": {
            "green": [(0.7, 1.0 + (0.08 if t >= 15 else 0.0))
                      for t in range(61)]
        }
    }, "from its staged pose"),
    ({
        "position_profiles": {
            "target": [(0.7, 1.294 - (0.08 if t >= 15 else 0.0))
                       for t in range(61)]
        }
    }, "from its staged pose"),
    ({
        "roll_profiles": {
            "target": _span(np.radians(-7), 15, 50, 50)
        }
    }, "scene must stay standing|was leaning"),
    ({
        "roll_profiles": {
            "green": _span(_FALLEN_ROLL, 15, 25, 42)
        }
    }, "started falling at step 15"),
    ({
        "roll_profiles": {
            "blue2": _span(_FALLEN_ROLL, 15, 25, None)
        }
    }, "blue2 started falling at step 15"),
    ({
        "foreign": (15, 18)
    }, "only the green start block may be"),
])
def test_a_breach_between_the_pushes_is_rejected(breach: Dict[str, Any],
                                                 message: str) -> None:
    """The staging rules hold up to the winning push, not up to the first, and
    neither a replay nor clean contacts can excuse a breach."""
    ok, reason, _, _ = _judge(_objs(), clean=True, **breach)
    assert not ok
    assert any(part in reason for part in message.split("|")), reason


@pytest.mark.parametrize("breach, message", [
    ({
        "held_spans": {
            "green": (1, 3)
        }
    }, "was picked up"),
    ({
        "roll_profiles": {
            "blue2": _span(_FALLEN_ROLL, 0, 4, None)
        }
    }, "before the green start block was first pushed"),
])
def test_a_breach_before_the_first_push_is_still_rejected(
        breach: Dict[str, Any], message: str) -> None:
    """A later push does not wipe out what happened before the first."""
    ok, reason, _, _ = _judge(_objs(), clean=True, **breach)
    assert not ok
    assert message in reason, reason


@pytest.mark.parametrize("feature", ["slide", "rock"])
def test_a_scene_still_moving_at_the_winning_push_is_replayed(
        feature: str) -> None:
    """Clean contacts do not settle a layout that something had set in motion:
    the replay starts it from rest.

    A layout at rest needs no replay.
    """
    ok, _, replay, _ = _judge(_objs(), clean=True, ok=False)
    assert ok and not replay.layouts
    kwargs: Dict[str, Any] = {}
    if feature == "slide":
        kwargs["position_profiles"] = {
            "blue2": [(0.7 + 0.002 * min(t, 40), 1.196) for t in range(61)]
        }
    else:
        # It turns back at the push: that single step it stands still.
        rock = [0.0] * 61
        rock[36:42] = [0.01, 0.03, 0.05, 0.06, 0.06, 0.04]
        kwargs["roll_profiles"] = {"blue2": rock}
    ok, reason, replay, states = _judge(_objs(),
                                        clean=True,
                                        ok=False,
                                        **kwargs)
    assert not ok
    assert replay.layouts == [states[_WIN[0]]]
    assert "does not reproduce the cascade" in reason


# -- Episodes in the simulator ----------------------------------------------

_YAW = np.pi / 2
# The staged chain runs along +x at y = 1.311: green 0.697, blues 0.795 and
# 0.893, purple 0.991. Without the second blue the first one falls short.
_AIR = ("Push", (0.655, 1.45, 0.545, _YAW, 0.75, 0.07))
_GO = ("Push", (0.655, 1.311, 0.545, _YAW, 0.75, 0.07))
_KNOCK = ("Push", (0.945, 1.311, 0.545, _YAW, 0.75, 0.07))
_WAIT = ("Wait", (30., ))
_ASIDE = (0.795, 1.5)
_BRING = [("Pick", (*_ASIDE, 0.52, _YAW, 0.75, 0.03)),
          ("Place", (0.893, 1.311, 0.528, _YAW, 0.75))]
_TAKE = [("Pick", (0.893, 1.311, 0.52, _YAW, 0.75, 0.03)),
         ("Place", (*_ASIDE, 0.528, _YAW, 0.75))]


def _domino_env(**flags: Any) -> Any:
    utils.reset_config({
        "env": "pybullet_domino",
        "seed": 0,
        "num_train_tasks": 0,
        "num_test_tasks": 1,
        "domino_test_turn_ratio": 0.0,
        "domino_initialize_at_finished_state": True,
        "domino_use_domino_blocks_as_target": True,
        "domino_use_continuous_place": True,
        "domino_has_glued_dominos": False,
        "domino_contact_verdict": True,
        "skill_library": "general",
        **flags
    })
    return create_new_env("pybullet_domino", do_cache=False, use_gui=False)


def _begin(env: Any, gap: bool) -> List[Any]:
    """An episode's first state, the second blue aside when ``gap``."""
    state = env.reset("test", 0)
    if gap:
        state = state.copy()
        blue = next(o for o in state if o.name == "domino_2")
        state.set(blue, "x", _ASIDE[0])
        state.set(blue, "y", _ASIDE[1])
        env._set_state(state)
        state = env._get_state()
        env._current_observation = state
    return [state]


def _play(env: Any, states: List[Any], actions: List[Action],
          lines: Sequence[Tuple[str, Tuple[float, ...]]]) -> None:
    """Run the skills ``lines`` in ``env``, stopping where the goal holds."""
    options = {
        o.name: o
        for o in get_gt_options("pybullet_domino", skill_library="general")
    }
    goal = env.get_test_tasks()[0].task.goal
    for name, params in lines:
        robot = next(o for o in states[-1] if o.type.name == "robot")
        option = options[name].ground([robot],
                                      np.array(params, dtype=np.float32))
        assert option.initiable(states[-1])
        while not option.terminal(states[-1]):
            action = option.policy(states[-1])
            states.append(env.step(action))
            actions.append(action)
            if all(atom.holds(states[-1]) for atom in goal):
                return


def _record_replays(monkeypatch: Any) -> List[Any]:
    """The layouts that replays start from, on whatever model."""
    layouts: List[Any] = []
    run = cascade_probe.run_counterfactual_push_probe

    def recording(probe_env: Any, state: State, *args: Any,
                  **kwargs: Any) -> Tuple[bool, str]:
        layouts.append(state.copy())
        return run(probe_env, state, *args, **kwargs)

    monkeypatch.setattr(cascade_probe, "run_counterfactual_push_probe",
                        recording)
    return layouts


# name: (the staged chain has a gap, what follows the push that missed,
# whether the win counts).
_EPISODES: Dict[str,
                Tuple[bool, List[Tuple[str, Tuple[float, ...]]], bool]] = {
                    "the rebuilt chain works":
                    (True, [*_BRING, _GO, _WAIT, _WAIT], True),
                    "the arm finishes a chain that does not":
                    (True, [_GO, _WAIT, _KNOCK, _WAIT], False),
                    "the arm finishes what was a chain once":
                    (False, [*_TAKE, _GO, _WAIT, _KNOCK, _WAIT], False),
                    "the arm finishes it with no pause":
                    (True, [_GO, _KNOCK, _WAIT], False),
                }


@pytest.mark.parametrize("name", list(_EPISODES))
@pytest.mark.parametrize("arm_touches", [False, True])
def test_the_simulator_judges_the_layout_of_the_winning_push(
        name: str, arm_touches: bool, monkeypatch: Any) -> None:
    """After a push that missed, a win counts when the layout that was then
    built cascades without the arm.

    ``arm_touches`` adds the palm brushing a blue domino as the cascade
    runs, so that contacts cannot settle the verdict. A cascade that
    stopped is lost whatever a replay would say. Every verdict is the
    same when it is asked for again, on a fresh evaluator.
    """
    gap, lines, wins = _EPISODES[name]
    env = _domino_env()
    layouts = _record_replays(monkeypatch)
    try:
        states = _begin(env, gap)
        actions: List[Action] = []
        _play(env, states, actions, [_AIR])
        miss = len(actions)
        for d in (o for o in states[0] if o.type.name == "domino"):
            assert states[-1].get(d,
                                  "x") == pytest.approx(states[0].get(d, "x"),
                                                        abs=1e-3)
        _play(env, states, actions, lines)
        task = env.get_test_tasks()[0].task
        assert task.goal_holds(states[-1])
        if arm_touches:
            blue = next(d for d in env._domino_component.dominos
                        if d.name == "domino_1")
            palm = env._pybullet_robot.end_effector_id
            env._robot_touches.add((len(actions) - 1, palm, blue.id))
        begin = max(
            i for i in range(1, len(actions))
            if actions[i].get_option().name == "Push"
            and tuple(actions[i].get_option().params) == tuple(
                np.array(_GO[1], dtype=np.float32))
            and actions[i - 1].get_option() is not actions[i].get_option())
        assert begin >= miss
        rewards = []
        for _ in range(3):
            env._current_task = dataclasses.replace(env._current_task,
                                                    evaluator=DominoEvaluator(
                                                        task.goal))
            verdict = env.evaluate_episode(states, actions)
            assert verdict.terminated
            assert verdict.rejected != wins, verdict.reason
            rewards.append(verdict.reward)
        assert len(set(rewards)) == 1
        assert len(layouts) == (3 if arm_touches and wins else 0)
        for layout in layouts:
            # All of the recorded state is replayed, the arm's joints too.
            assert layout.allclose(states[begin])
            assert layout.simulator_state is not None
            assert np.allclose(layout.joint_positions,
                               states[begin].joint_positions)
    finally:
        env.dispose()


# The same with the real pushes that a rehearsal starts after.
_Lines = List[Tuple[str, Tuple[float, ...]]]
_REHEARSED: Dict[str, Tuple[_Lines, bool, _Lines, bool]] = {
    **{name: ([_AIR], *episode)
       for name, episode in _EPISODES.items()},
    "a push after a cascade that stopped":
    ([_GO, _WAIT], True, [_KNOCK, _WAIT], False),
}


@pytest.mark.parametrize("name", list(_REHEARSED))
def test_a_rehearsal_after_a_real_push_gets_the_real_verdict(
        name: str, monkeypatch: Any) -> None:
    """A rehearsal from after a real push that missed, or that failed, judges
    the episode so far and its own rollout as the real level does.

    Each rehearsal draw plans its own arm paths, so a domino that the
    arm set down differs by some millimetres.
    """
    first, gap, lines, wins = _REHEARSED[name]
    # Every verdict replays, as a rehearsal's always does.
    env = _domino_env(domino_contact_verdict=False,
                      belief_joint_draws=2,
                      continual_uncertainty_decisions=True)
    model_class: Any = base_simulator_class("pybullet_domino")
    candidate = model_class(use_gui=False)
    layouts = _record_replays(monkeypatch)
    try:
        states = _begin(env, gap)
        actions: List[Action] = []
        _play(env, states, actions, first)
        prefix = [sanitize_state(s) for s in states]
        labels: List[Any] = [(a.get_option().name, ("robot", ),
                              tuple(float(p) for p in a.get_option().params))
                             for a in actions]
        _play(env, states, actions, lines)
        real = env.evaluate_episode(states, actions)
        assert real.terminated and real.rejected != wins, real.reason
        real_layout = layouts[-1] if wins else None
        layouts.clear()

        options = get_gt_options("pybullet_domino", skill_library="general")
        model = _OracleOptionModel(options, candidate.simulate)
        model.sim_env = candidate
        task = env.get_test_tasks()[0].task
        task = dataclasses.replace(task, init=prefix[0])
        ctx = ToolContext(types=env.types,
                          predicates=env.predicates,
                          processes=set(),
                          options=options,
                          train_tasks=[task],
                          example_state=task.init,
                          current_task=task,
                          option_model=model)

        @contextlib.contextmanager
        def _scope(physical_overrides: Any = None) -> Iterator[None]:
            del physical_overrides
            yield

        def _draws(
                num: int,
                fresh: bool = False) -> List[Tuple[Dict[str, float], State]]:
            del fresh
            return [({}, prefix[-1].copy()) for _ in range(num)]

        ctx.validation_env_scope = _scope
        ctx.joint_draws_provider = _draws
        ctx.physical_param_names_provider = set
        ctx.episode_prefix_provider = lambda: (list(prefix), list(labels))
        ctx.current_observation = prefix[-1].copy()
        probe = BeliefProbe(ctx).reset(current=True)
        plan = "\n".join(f"{n}(robot:robot)[{', '.join(map(str, ps))}]"
                         for n, ps in lines)
        result = probe.run(plan, render=False)
        assert [d["goal_reached"] for d in result.draws] == [True, True], \
            str(result)
        assert [d["solved"] for d in result.draws] == [wins] * 2, str(result)
        assert [d["lost"] for d in result.draws] == [not wins] * 2
        assert bool(layouts) == wins
        for layout in layouts:
            assert real_layout is not None
            for d in (o for o in layout if o.type.name == "domino"):
                for f in ("x", "y", "yaw", "roll"):
                    assert layout.get(d, f) == pytest.approx(real_layout.get(
                        d, f),
                                                             abs=0.02)
    finally:
        candidate.dispose()
        env.dispose()
