"""The note on values an earlier fit supported and the ranges leave out."""
from __future__ import annotations

import pickle
from typing import Any, Dict, List

import numpy as np

from predicators.code_sim_learning.fit_space import ParamSpec
from predicators.code_sim_learning.range_support import SupportHistory, \
    SupportReport, reminder, report_lines


def _even(low: float, high: float) -> List[float]:
    """16 draws spread evenly between two values."""
    return [float(v) for v in np.linspace(low, high, 16)]


def _fit(history: SupportHistory,
         version: str,
         lo: float,
         hi: float,
         name: str = "rate",
         draws: Any = None) -> SupportReport:
    """One fit that knows no more than its range, or finds ``draws``."""
    return history.take_in([ParamSpec(name, 0.5 * (lo + hi), lo=lo, hi=hi)],
                           {name: draws or _even(lo, hi)}, version)


def test_a_moved_range_names_the_supported_values_it_leaves_out() -> None:
    """The report says how many draws, where, and of which fit; a rehearsal
    repeats the values."""
    history = SupportHistory({})
    first = _fit(history, "v1", 0.0, 1.0)
    assert not report_lines(first) and reminder(first) is None
    moved = _fit(history, "v2", 0.5, 1.5)
    text = "\n".join(report_lines(moved))
    assert "rate: 8 of the 16 draws of v1's fit lie outside [0.5, 1.5], " \
        "at 0 to 0.4667" in text
    note = reminder(moved)
    assert note is not None and "rate at 0 to 0.4667" in note


def test_a_range_set_to_what_a_fit_found_gives_no_note() -> None:
    """One draw of 16 outside is a tail; two are not."""
    history = SupportHistory({})
    _fit(history, "v1", 0.0, 1.0, draws=_even(0.4, 0.49) + [])
    assert not _fit(history, "v2", 0.4, 0.485).left_out
    assert len(_fit(history, "v3", 0.4, 0.48).left_out[0].left_out) == 2


def test_small_cuts_add_up() -> None:
    """A fit on a cut range does not become the reference, so the third of
    three small cuts is compared with the first fit."""
    history = SupportHistory({})
    _fit(history, "v1", 0.0, 1.0)
    assert not _fit(history, "v2", 0.05, 1.0).left_out
    report = _fit(history, "v3", 0.1, 1.0)
    assert report.left_out[0].version == "v1"
    assert len(report.left_out[0].left_out) == 2


def test_new_evidence_makes_a_narrow_range_legitimate() -> None:
    """With the range put back, a fit that excludes the values becomes the
    reference, and narrowing to its result gives no note."""
    history = SupportHistory({})
    _fit(history, "v1", 0.0, 1.0)
    assert _fit(history, "v2", 0.7, 0.9).left_out
    assert not _fit(history, "v3", 0.0, 1.0, draws=_even(0.75, 0.85)).left_out
    assert not _fit(history, "v4", 0.7, 0.9).left_out


def test_a_renamed_parameter_is_named_once_with_its_values() -> None:
    """The name is the only link, so the note lists what is gone and what is
    new, and leaves the match to the agent."""
    history = SupportHistory({})
    _fit(history, "v1", 0.0, 1.0)
    renamed = _fit(history, "v2", 0.6, 0.9, name="speed")
    text = "\n".join(report_lines(renamed))
    assert "rate: [0.16, 0.84] (v1)" in text
    assert "New in this fit: speed" in text
    assert reminder(renamed) is None
    assert not report_lines(_fit(history, "v3", 0.6, 0.9, name="speed"))
    # The old name back: its values still stand.
    assert _fit(history, "v4", 0.6, 0.9).left_out


def test_history_survives_a_checkpoint_and_skips_what_has_no_range() -> None:
    """The store is plain data, and a discrete parameter, an open range or a
    parameter without draws is left alone."""
    store: Dict[str, Dict[str, Any]] = {}
    _fit(SupportHistory(store), "v1", 0.0, 1.0)
    back = SupportHistory(pickle.loads(pickle.dumps(store)))
    assert _fit(back, "v2", 0.7, 0.9).left_out
    other: Dict[str, Dict[str, Any]] = {}
    SupportHistory(other).take_in([
        ParamSpec("steps", 3, lo=1, hi=5, discrete=True),
        ParamSpec("open", 1.0),
        ParamSpec("unfitted", 1.0, lo=0.0, hi=2.0)
    ], {
        "steps": [3.0] * 16,
        "open": [1.0] * 16
    }, "v1")
    assert not other
