"""Tests of the stop at the first surprise (``continual_stop_at_surprise``)."""
import contextlib
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import pytest

from predicators import utils
from predicators.agent_sdk.first_surprise import find_surprise
from predicators.agent_sdk.tools.context import LiveRehearsal
from predicators.agent_sdk.tools.continual_tools import PlayState, \
    build_continual_tools
from predicators.run.continual import ContinualRun, ProtocolSession
from predicators.structs import Object, Predicate, State, Type
from tests.agent_sdk.test_continual_tools import _call, _Driver, \
    _oracle_plan_text, _setup, _wait_option

_BALL = Type("ball", ["x"])
_BALL0 = Object("ball0", _BALL)
_LIMIT = {"limit": 1.0}


def _past(state: State, objects: Any) -> bool:
    return state.get(objects[0], "x") > _LIMIT["limit"]


def _remembered(state: State, objects: Any, latent: Any = None) -> bool:
    del state, objects
    return bool(latent)


_PAST = Predicate("Past", [_BALL], _past)
_REMEMBERED = Predicate("Remembered", [_BALL], _remembered)
_PREDS = {_PAST, _REMEMBERED}


def _at(x: float, latent: Any = None) -> State:
    state = State({_BALL0: np.array([x], dtype=np.float32)})
    state.latent = latent
    return state


@contextlib.contextmanager
def _scope(params: Dict[str, float]) -> Iterator[None]:
    before = dict(_LIMIT)
    _LIMIT.update(params)
    try:
        yield
    finally:
        _LIMIT.update(before)


def test_only_a_fact_all_draws_agree_on_can_surprise() -> None:
    """Both ways round, and not when one draw differs or did not run."""
    none: List[Optional[Dict[str, float]]] = [None, None]
    past = find_surprise([_at(2.0), _at(3.0)], none, [_at(0.0)], _PREDS)
    assert past and [str(a) for a in past.missing] == ["Past(ball0:ball)"]
    assert "is false (true in every draw)" in past.describe()
    short = find_surprise([_at(0.0), _at(0.5)], none, [_at(2.0)], _PREDS)
    assert short and [str(a) for a in short.unexpected] == ["Past(ball0:ball)"]
    assert "is true (false in every draw)" in short.describe()
    assert not find_surprise([_at(2.0), _at(0.0)], none, [_at(0.0)], _PREDS)
    assert not find_surprise([_at(2.0), _at(3.0)], none, [_at(2.5)], _PREDS)
    assert find_surprise([_at(2.0), None], none, [_at(0.0)], _PREDS) is None
    assert find_surprise([_at(2.0)], none, [_at(0.0)], _PREDS) is None


def test_the_real_side_reads_observations_only() -> None:
    """A predicate that reads the model's memory never surprises, and an
    observation that noise could explain does not either."""
    none: List[Optional[Dict[str, float]]] = [None, None]
    assert not find_surprise(
        [_at(0.0, {"on": 1}), _at(0.0, {"on": 1})], none, [_at(0.0)], _PREDS)
    # One observation draw out of two still agrees with the rehearsal.
    assert not find_surprise([_at(2.0), _at(2.0)], none,
                             [_at(0.9), _at(1.1)], _PREDS)


def test_each_draw_is_read_under_its_own_parameters() -> None:
    """A threshold the draws place differently decides for each its own."""
    limits: List[Optional[Dict[str, float]]] = [{"limit": 1.0}, {"limit": 4.0}]
    predicted: List[Optional[State]] = [_at(2.0), _at(5.0)]
    assert find_surprise(predicted, limits, [_at(0.0)] * 2, _PREDS, _scope)
    # At 3.0 the ball is past the first draw's limit, so it can be true.
    assert not find_surprise(predicted, limits, [_at(3.0)] * 2, _PREDS, _scope)
    assert _LIMIT == {"limit": 1.0}


@pytest.mark.parametrize("case", [
    "off", "surprise", "one draw differs", "agrees", "not rehearsed",
    "agent keeps going", "last line", "single skill", "broken"
])
def test_a_real_plan_stops_at_its_first_surprise(tmp_path: Any,
                                                 monkeypatch: Any,
                                                 case: str) -> None:
    """The rest of the plan does not run, the result names the fact, and the
    lines left wait for a new rehearsal."""
    env, approach, ctx = _setup(tmp_path)
    utils.update_config({"continual_stop_at_surprise": case != "off"})
    ctx.options = set(ctx.options) | {_wait_option()}
    task = env.get_train_tasks()[0].task
    first = _oracle_plan_text(approach, task).splitlines()[0]
    lines = [first] if case in ("last line", "single skill") else \
        [first, "Wait()[2]", "Wait()[3]"]
    plan = "\n".join(lines)
    holding = next(pred for pred in ctx.predicates if pred.name == "Holding")
    if case == "broken":
        monkeypatch.setattr(
            ProtocolSession, "observed_draws", lambda self, num:
            (_ for _ in ()).throw(RuntimeError("no draws")))
    if case == "agrees":
        ctx.predicates = {holding}
    driver = _Driver()

    def body(session: ProtocolSession) -> None:
        if session.level_card().split != "train":
            return
        start = session.observe().frame
        # The draws leave the first block held; for real no block is.
        blocks = [o for o in start if o.type.name == "block"]
        block, end = blocks[0], start.copy()
        for other in blocks:
            end.set(other, "grasp", -1.0)
        if case != "agrees":
            end.set(block, "grasp", 0.5)
        states: List[List[Optional[State]]] = [[end.copy() for _ in lines]
                                               for _ in range(4)]
        if case == "one draw differs":
            states[0] = [None for _ in lines]
        rehearsed = plan if case != "not rehearsed" else "Wait()[1]"
        ctx.live_rehearsals.clear()
        ctx.live_rehearsals.append(LiveRehearsal(start, rehearsed, 1.0,
                                                 states))
        tools = build_continual_tools(ctx,
                                      session,
                                      PlayState(),
                                      save_render=lambda tag: None)
        if case == "single skill":
            out = _call(tools, "skills_invoke", skill=plan)
        else:
            out = _call(tools,
                        "skills_execute_plan",
                        plan=plan,
                        stop_on_divergence=case != "agent keeps going")
        assert not out.startswith("ERROR")
        assert not utils.abstract(session.observe().frame, {holding})
        stopped = case == "surprise"
        assert ("plan stopped after skill 1: a surprise" in out) == stopped
        assert ("Wait()[3]: succeeded" in out) == (not stopped
                                                   and len(lines) > 1)
        if stopped:
            assert f"Holding({block.name}:block) is false (true in" in out
        # At the end of a request there is nothing to stop: it says so.
        ends = case in ("last line", "single skill", "agent keeps going")
        assert ("Surprise: after this request" in out) == ends

    driver.body = body
    ContinualRun(env, approach, driver).run()
