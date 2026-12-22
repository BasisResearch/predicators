"""Tests for ``range_history``: the values cut from a declared range stay in
the rehearsal while the recordings allow them."""
import numpy as np
import pybullet as p
import pytest

from predicators import utils
from predicators.code_sim_learning.fit_space import ParamSpec
from predicators.code_sim_learning.orchestrator import run_rollout_sysid
from predicators.code_sim_learning.parameter_belief import BeliefConfig
from predicators.code_sim_learning.range_history import CutRange, \
    RangeHistory, added_draw_values, as_dicts, cut_values, from_dicts, \
    losses_note, report_lines
from predicators.structs import Action, Object, State, Type

_BALLOON = Type("balloon", ["z", "popped"])
_B = Object("balloon0", _BALLOON)
_FEATURES = {"balloon": ["z", "popped"]}


class _RisingBalloon:
    """A balloon that rises 1 cm per step and bursts at ``pop_z``."""

    def __init__(self):
        self._physics_client_id = p.connect(p.DIRECT)
        self._params = {"pop_z": 1.3}
        self._z, self._popped = 0.0, 0.0

    def get_physical_param_info(self):
        """No engine parameter."""
        return {}

    def apply_physical_param_overrides(self, params):
        """Set the burst height."""
        self._params.update(params)

    def _set_state(self, state):
        self._z = float(state.get(_B, "z"))
        self._popped = float(state.get(_B, "popped"))

    def step(self, action, render_obs=False):
        """Rise until the burst."""
        del action, render_obs
        if not self._popped:
            self._z += 0.01
            self._popped = float(self._z >= self._params["pop_z"])
        return _state(self._z, self._popped)


def _state(z, popped):
    return State({_B: np.array([z, popped], dtype=float)})


def _flight(top, pop_z=1.146):
    """A recording of the real balloon from 0.8 m up to ``top``."""
    env = _RisingBalloon()
    env.apply_physical_param_overrides({"pop_z": pop_z})
    states = [_state(0.8, 0.0)]
    env._set_state(states[0])  # pylint: disable=protected-access
    actions = []
    while states[-1].get(_B, "z") < top - 1e-6 and \
            not states[-1].get(_B, "popped"):
        actions.append(Action(np.zeros(1, dtype=np.float32)))
        states.append(env.step(actions[-1]))
    return states, actions


def _fit(flight, versions):
    """Fit the last version's range after the history of all of them."""
    utils.reset_config({})
    history = RangeHistory({})
    specs = [
        ParamSpec("pop_z", 0.5 * (a + b), lo=a, hi=b) for a, b in versions
    ]
    for spec in specs:
        history.note([spec])
    return run_rollout_sysid(_RisingBalloon(), [flight], [specs[-1]],
                             _FEATURES,
                             rms_cache={},
                             belief_config=BeliefConfig(num_draws=16),
                             cut_ranges=history.cut_from([specs[-1]]))


def test_a_range_moved_with_no_burst_recorded_keeps_the_burst_heights():
    """Balloons seed 1 of round es1 moved the burst height's range up with no
    burst recorded: from [0.95, 1.30] to [1.25, 1.45].

    The belief's own draws all leave the real burst height, 1.146, out.
    The heights the balloon passed unharmed are excluded; the ones
    above, 1.146 among them, stay and give the added draws.
    """
    outcome = _fit(_flight(top=1.05), [(0.95, 1.30), (1.25, 1.45)])
    assert outcome.belief is not None
    assert outcome.belief.draws.min() >= 1.25
    [cut] = outcome.cut_ranges
    assert (cut.declared, cut.widest) == ((1.25, 1.45), (0.95, 1.45))
    assert max(cut.excluded) < 1.05 < min(cut.allowed)
    assert min(cut.allowed) < 1.146 < max(cut.allowed)
    changes = added_draw_values(outcome.cut_ranges, 8)
    assert len(changes) == 8
    assert {tuple(c) for c in changes} == {("pop_z", )}
    assert min(c["pop_z"] for c in changes) < 1.146
    assert "STILL ALLOWED" in "\n".join(report_lines(outcome.cut_ranges))


def test_a_range_narrowed_to_a_measurement_adds_nothing():
    """A recorded burst excludes the rest of the old range."""
    outcome = _fit(_flight(top=1.4), [(0.95, 1.30), (1.12, 1.17)])
    [cut] = outcome.cut_ranges
    assert not cut.allowed and cut.excluded
    assert not added_draw_values(outcome.cut_ranges, 8)
    assert "STILL ALLOWED" not in "\n".join(report_lines(outcome.cut_ranges))


def test_a_first_range_without_the_true_value_is_not_caught():
    """Known limit: with no earlier, wider range there is nothing to compare
    with, so a range set by hand in the first version passes."""
    outcome = _fit(_flight(top=1.05), [(1.25, 1.45)])
    assert not outcome.cut_ranges


def test_history_keeps_the_widest_range():
    """Versions only widen the reference; a wider range is no cut, and a
    discrete or unbounded parameter has no history."""
    store = {}
    history = RangeHistory(store)
    history.note([ParamSpec("a", 1.0, lo=0.5, hi=2.0)])
    history.note([ParamSpec("a", 1.0, lo=0.9, hi=3.0)])
    history.note([
        ParamSpec("n", 1, lo=0, hi=4, discrete=True),
        ParamSpec("free", 1.0, lo=None, hi=2.0)
    ])
    assert store == {"a": (0.5, 3.0)}
    assert not history.cut_from([ParamSpec("a", 1.0, lo=0.4, hi=3.5)])
    assert history.cut_from([ParamSpec("a", 1.0, lo=0.9, hi=3.0)]) == \
        {"a": (0.5, 3.0)}


def test_cut_values_follow_the_fit_scale():
    """Both sides of a range get values, spaced as the fit spaces them."""
    linear = cut_values(ParamSpec("a", 1.0, lo=1.0, hi=2.0), (0.0, 3.0))
    assert len(linear) == 16
    assert linear[0] == pytest.approx(1 / 16)
    assert linear[-1] == pytest.approx(3 - 1 / 16)
    log = cut_values(ParamSpec("a", 1.0, lo=1.0, hi=2.0, scale="log"),
                     (0.0, 2.0))
    ratios = np.diff(np.log(log))
    assert len(log) == 8 and np.allclose(ratios, ratios[0])
    assert 0.01 < log[0] < log[-1] < 1.0


def test_added_draws_take_turns_over_the_parameters():
    """The added draws share out over the parameters and keep the allowed
    values only; a saved fit gives the same ones back."""
    cut = [
        CutRange("a", (1.0, 2.0), (0.0, 2.0), (0.6, 0.7, 0.8, 0.9), (0.1, )),
        CutRange("b", (1.0, 2.0), (1.0, 3.0), (), (2.5, )),
        CutRange("c", (1.0, 2.0), (1.0, 3.0), (2.2, 2.8), ())
    ]
    changes = added_draw_values(from_dicts(as_dicts(cut)), 5)
    assert changes == [{
        "a": 0.6
    }, {
        "a": 0.8
    }, {
        "a": 0.9
    }, {
        "c": 2.2
    }, {
        "c": 2.8
    }]
    note = losses_note(changes, [True, False, None, False, True])
    assert "2 of them end the episode in GAME_OVER" in note
    assert "a at 0.6" in note and "c at 2.8" in note
