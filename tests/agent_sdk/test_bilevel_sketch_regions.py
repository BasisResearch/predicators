"""Tests for ``~`` region annotations (``[center] ~ [widths]``) in sketch
parsing (``sketch_parsing``) and for sketch-line parsing and formatting.

A sketch line may carry a region annotation after its params. The
annotation has no effect: the params seed the search, sampling is
uniform, and a notice says that the annotation was ignored.
"""

import numpy as np
import pytest
from gym.spaces import Box

from predicators import utils
from predicators.agent_sdk.belief_probe import BeliefProbe
from predicators.agent_sdk.sketch_parsing import format_step_line, \
    parse_sketch_from_text, strip_region_annotations
from predicators.agent_sdk.tools import ToolContext
from predicators.structs import Action, GroundAtom, Object, \
    ParameterizedOption, Predicate, State, Task, Type

_block_type = Type("block", ["x"])
_block = Object("block0", _block_type)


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

# A zero-dim option (no continuous params) for region-arity tests.
_Wait0 = ParameterizedOption(
    "Wait0",
    types=[_block_type],
    params_space=Box(low=np.zeros(0, dtype=np.float32),
                     high=np.zeros(0, dtype=np.float32)),
    policy=_noop_policy,
    initiable=lambda _s, _m, _o, _p: True,
    terminal=lambda _s, _m, _o, _p: False,
)

_ReachedHi = Predicate("ReachedHi", [_block_type],
                       lambda s, o: s.get(o[0], "x") >= 0.9)


class _FakeOptionModel:
    """Deterministic model: Move sets block.x to its parameter value."""

    last_execution_failure = None

    def __init__(self):
        self.num_calls = 0
        self.last_trajectory = None

    def get_next_state_and_num_actions(self, state, option):
        """Roll the option forward one step, counting the call."""
        self.num_calls += 1
        nxt = state.copy()
        if len(option.params):
            nxt.set(_block, "x", float(option.params[0]))
        return nxt, 1


def _task_hi():
    init = State({_block: np.array([0.0], dtype=np.float32)})
    return Task(init, {GroundAtom(_ReachedHi, [_block])})


def _parse(text, strict=True, parse_continuous_params=True):
    return parse_sketch_from_text(
        text,
        _task_hi(),
        predicates={_ReachedHi},
        options={_Move, _Wait0},
        types={_block_type},
        parse_continuous_params=parse_continuous_params,
        strict=strict)


# --------------------------------------------------------------------------- #
# Parsing.
# --------------------------------------------------------------------------- #


def test_parse_region_ignored_when_params_disabled():
    """With param parsing off the annotation is inert (no width, no crash)."""
    sketch = _parse(
        "Move(block0:block)[0.7] ~ [0.1] -> {ReachedHi(block0:block)}",
        strict=False,
        parse_continuous_params=False)
    assert len(sketch) == 1
    assert sketch[0].initial_params is None
    assert GroundAtom(_ReachedHi, [_block]) in sketch[0].subgoal_atoms


def test_strip_region_annotations():
    """`~ [widths]` is removed so the params parser sees only `[params]`."""
    out = strip_region_annotations(
        "Move(block0:block)[0.7] ~ [0.1] -> {ReachedHi(block0:block)}")
    assert out == "Move(block0:block)[0.7] -> {ReachedHi(block0:block)}"
    # A line without an annotation is untouched.
    assert strip_region_annotations(
        "Move(block0:block)[0.7]") == "Move(block0:block)[0.7]"


def test_parse_region_is_ignored_with_a_notice():
    """A `~` annotation is accepted but ignored: the params still seed the
    search, and a notice explains the fallback (an error here cost every
    audited run turns of syntax guessing)."""
    notices = []
    sketch = parse_sketch_from_text("Move(block0:block)[0.7] ~ [0.1]",
                                    _task_hi(),
                                    predicates={_ReachedHi},
                                    options={_Move},
                                    types={_block_type},
                                    parse_continuous_params=True,
                                    strict=True,
                                    notices=notices)
    assert len(sketch) == 1
    assert np.allclose(sketch[0].initial_params, [0.7])
    assert len(notices) == 1
    assert "IGNORED" in notices[0]
    assert "uniform" in notices[0]
    # Without a notices list the annotation is still silently ignored.
    sketch = parse_sketch_from_text("Move(block0:block)[0.7] ~ [0.1]",
                                    _task_hi(),
                                    predicates={_ReachedHi},
                                    options={_Move},
                                    types={_block_type},
                                    parse_continuous_params=True,
                                    strict=True)
    assert np.allclose(sketch[0].initial_params, [0.7])


# --------------------------------------------------------------------------- #
# Tool surfaces.
# --------------------------------------------------------------------------- #


def _tool_ctx(sandbox_dir=None):
    utils.reset_config({
        "agent_bilevel_max_samples_per_step": 200,
    })
    task = _task_hi()
    return ToolContext(
        types={_block_type},
        predicates={_ReachedHi},
        processes=set(),
        options={_Move},
        train_tasks=[task],
        example_state=task.init,
        option_model=_FakeOptionModel(),
        current_task=task,
        sandbox_dir=sandbox_dir,
    )


def _probe_refine(plan, sandbox_dir=None):
    """``sim.refine`` on the fake model - the agent-facing refinement
    surface (same parser and search core as the explorer's refinement)."""
    ctx = _tool_ctx(sandbox_dir=sandbox_dir)
    return BeliefProbe(ctx).reset(task_idx=0).refine(plan, timeout=10)


def _first_param(result):
    return float(result.plan_lines[0].split("[")[1].split("]")[0])


def test_probe_refine_ignores_a_region():
    """The annotation is a no-op in ``sim.refine``.

    The params still seed the search but sampling stays uniform, and the
    report says so, so agents do not burn turns on an error.
    """
    res = _probe_refine("Move(block0:block)[0.85] ~ [0.1] -> "
                        "{ReachedHi(block0:block)}")
    assert "IGNORED" in res.note
    assert "uniform" in res.note


# --------------------------------------------------------------------------- #
# Subgoal-annotation validation and step formatting (2026-08-31 fixes).
# --------------------------------------------------------------------------- #


def test_parse_strict_unknown_subgoal_predicate_errors():
    """Strict mode rejects an annotation naming a predicate that does not
    exist, instead of silently monitoring a different sketch."""
    with pytest.raises(ValueError, match="Unknown predicate 'NotAReal'"):
        _parse("Move(block0:block)[0.7] -> {NotAReal(block0:block)}")


def test_parse_strict_unknown_subgoal_object_errors():
    """Strict mode rejects an annotation naming an unknown object."""
    with pytest.raises(ValueError, match="Unknown object"):
        _parse("Move(block0:block)[0.7] -> {ReachedHi(ghost:block)}")


def test_parse_nonstrict_unknown_subgoal_predicate_drops_atom():
    """Tolerant mode (re-parsing logged plans) still skips the bad atom."""
    sketch = _parse("Move(block0:block)[0.7] -> {NotAReal(block0:block)}",
                    strict=False)
    assert len(sketch) == 1
    assert sketch[0].subgoal_atoms is None


def test_parse_zero_param_option_without_brackets():
    """A zero-parameter option may omit its `[]`, matching how the harness's
    own logs render such steps."""
    sketch = _parse("Wait0(block0:block)")
    assert len(sketch) == 1
    assert sketch[0].option.name == "Wait0"


def test_format_step_line_renders_negative_subgoals():
    """NOT atoms render inside the same braces so logged plans match the sketch
    monitoring actually used."""
    atom = GroundAtom(_ReachedHi, [_block])
    line = format_step_line(0, "Wait0", [_block], subgoal_neg_atoms={atom})
    assert "-> {NOT ReachedHi(block0:block)}" in line


def test_wait_rollout_step_cap_tracks_the_binding_ceiling():
    """The stalled-Wait notice threshold is whichever cap fires first.

    Regression: the notice compared against max_num_steps_option_rollout
    (1000) while the option model's wait_option_max_steps backstop (120
    on the bridge) terminated the Wait first, so the notice could never
    fire in exactly the configured envs it was written for.
    """
    utils.reset_config({
        "wait_option_terminate_on_atom_change": True,
        "wait_option_max_steps": 120,
        "max_num_steps_option_rollout": 1000,
    })
    assert utils.wait_rollout_step_cap() == 120
    utils.reset_config({
        "wait_option_terminate_on_atom_change": False,
        "wait_option_max_steps": 120,
        "max_num_steps_option_rollout": 1000,
    })
    assert utils.wait_rollout_step_cap() == 1000
    utils.reset_config({
        "wait_option_terminate_on_atom_change": True,
        "wait_option_max_steps": float("inf"),
        "max_num_steps_option_rollout": 1000,
    })
    assert utils.wait_rollout_step_cap() == 1000
