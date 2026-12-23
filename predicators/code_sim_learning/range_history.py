"""Parameter values a model's earlier versions allowed and its declared ranges
no longer do.

The belief draws a parameter from the range ``simulator.py`` declares, and the
agent can edit that range at any time. A range that is cut, or moved, takes
worlds out of the rehearsal whether or not a recording speaks against them.
:class:`RangeHistory` keeps the widest range each parameter has had, and
:func:`judge_cut_values` asks the recordings about the part that is gone.

A parameter's name is the only link between versions, so a renamed parameter
starts a new history. A range that was wrong in the first version, with no
wider one before it, leaves nothing to compare with.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, \
    Tuple

import numpy as np

from predicators.code_sim_learning.fit_space import ParamSpec, \
    scalar_from_fit_space, scalar_to_fit_space

Range = Tuple[float, float]
# How many values stand for each part cut from a range: the middles of this
# many equal cells, in fit space.
_VALUES_PER_PART = 8
# A cut value is excluded when it lowers the recordings' log likelihood by
# more than this at the belief's temperature: the end of the interval that
# holds 95% of a Gaussian parameter.
_EXCLUDED_DROP = 2.0
# Two ends closer than this share of the widest range are the same end.
_SAME_END = 1e-6


@dataclass(frozen=True)
class CutRange:
    """One parameter's declared range, the widest it has had, and the values
    between them, split by whether the recordings exclude them."""
    name: str
    declared: Range
    widest: Range
    allowed: Tuple[float, ...]
    excluded: Tuple[float, ...]


class RangeHistory:
    """The widest range each parameter has had over a model's versions.

    ``ranges`` is the plain dict it reads and writes, so its owner can
    save it with other state.
    """

    def __init__(self, ranges: Dict[str, Range]) -> None:
        self._ranges = ranges

    def note(self, specs: Sequence[ParamSpec]) -> None:
        """Take in the ranges one version declares."""
        for spec in specs:
            if spec.lo is None or spec.hi is None or spec.discrete:
                continue
            lo, hi = float(spec.lo), float(spec.hi)
            if spec.name in self._ranges:
                old = self._ranges[spec.name]
                lo, hi = min(lo, old[0]), max(hi, old[1])
            self._ranges[spec.name] = (lo, hi)

    def cut_from(self, specs: Sequence[ParamSpec]) -> Dict[str, Range]:
        """The widest range of each parameter whose declared range is smaller,
        by name."""
        cut = {}
        for spec in specs:
            widest = self._ranges.get(spec.name)
            if widest is None or not cut_parts(spec, widest):
                continue
            cut[spec.name] = widest
        return cut


def cut_parts(spec: ParamSpec, widest: Range) -> List[Range]:
    """The parts of ``widest`` below and above the declared range."""
    if spec.lo is None or spec.hi is None or spec.discrete:
        return []
    same = _SAME_END * (widest[1] - widest[0])
    parts = []
    if spec.lo - widest[0] > same:
        parts.append((widest[0], float(spec.lo)))
    if widest[1] - spec.hi > same:
        parts.append((float(spec.hi), widest[1]))
    return parts


def cut_values(spec: ParamSpec, widest: Range) -> List[float]:
    """The values that stand for the parts cut from ``widest``."""
    values: List[float] = []
    for low, high in cut_parts(spec, widest):
        if spec.scale == "log" and low <= 0.0:
            # A log scale cannot reach zero: start a hundredth of the way.
            low = 0.01 * high
        ends = [scalar_to_fit_space(spec, v) for v in (low, high)]
        edges = np.linspace(ends[0], ends[1], _VALUES_PER_PART + 1)
        values.extend(
            float(scalar_from_fit_space(spec, float(z)))
            for z in 0.5 * (edges[:-1] + edges[1:]))
    return values


# A list of parameter points -> each point's drop in the recordings' log
# likelihood below the best point's of the same basin.
DropsFn = Callable[[List[Dict[str, float]]], np.ndarray]


def judge_cut_values(
        specs: Sequence[ParamSpec], widest: Mapping[str, Range],
        basins: Sequence[Tuple[Dict[str, float], DropsFn]]) -> List[CutRange]:
    """Which cut values the recordings exclude.

    ``basins`` pairs each point the fit found with the function that
    scores points around it. A cut value is tried in each of them, with
    the other parameters where the fit left them, and is excluded only
    when it is in all. The others are not fitted again, so a value that
    needs them to move as well counts as excluded.
    """
    tried = [(spec, value) for spec in specs if spec.name in widest
             for value in cut_values(spec, widest[spec.name])]
    if not tried or not basins:
        return []
    drops = np.min([
        np.asarray(score([{
            **point, spec.name: value
        } for spec, value in tried]),
                   dtype=float) for point, score in basins
    ],
                   axis=0)
    ranges = []
    for spec in specs:
        if spec.name not in widest:
            continue
        mine = [(value, bool(drop <= _EXCLUDED_DROP))
                for (other, value), drop in zip(tried, drops)
                if other.name == spec.name]
        assert spec.lo is not None and spec.hi is not None
        ranges.append(
            CutRange(spec.name, (float(spec.lo), float(spec.hi)),
                     widest[spec.name], tuple(v for v, ok in mine if ok),
                     tuple(v for v, ok in mine if not ok)))
    return ranges


def added_draw_values(cut: Sequence[CutRange],
                      num: int) -> List[Dict[str, float]]:
    """``num`` single-parameter changes that spread over the cut values the
    recordings allow, the parameters taking turns; none without such a
    value."""
    pools = [(c.name, c.allowed) for c in cut if c.allowed]
    changes: List[Dict[str, float]] = []
    if not pools:
        return changes
    for i, (name, values) in enumerate(pools):
        share = len(range(i, num, len(pools)))
        # The middles of ``share`` equal parts of the values.
        picks = [int((j + 0.5) * len(values) / share) for j in range(share)]
        changes.extend({name: values[pick]} for pick in picks)
    return changes


def _listed(values: Sequence[float]) -> str:
    """The span of values that stand for a stretch of a range."""
    if len(values) == 1:
        return f"{values[0]:.4g}"
    return f"{min(values):.4g} to {max(values):.4g}"


def report_lines(cut: Sequence[CutRange]) -> List[str]:
    """What a fit's report says of the ranges that got smaller."""
    if not cut:
        return []
    lines = [
        "Declared ranges smaller than an earlier version's, and what the "
        "recordings say of the values taken out (each tried with the other "
        "parameters at the fit):"
    ]
    for c in cut:
        said = []
        if c.allowed:
            said.append(f"STILL ALLOWED {_listed(c.allowed)}")
        if c.excluded:
            said.append(f"excluded {_listed(c.excluded)}")
        lines.append(f"  {c.name}: declared [{c.declared[0]:.4g}, "
                     f"{c.declared[1]:.4g}], was [{c.widest[0]:.4g}, "
                     f"{c.widest[1]:.4g}]; {'; '.join(said)}")
    if any(c.allowed for c in cut):
        lines.append(
            "  A rehearsal adds draws at the values still allowed. They do "
            "not count in P-hat, and one that is lost counts as a lost draw. "
            "To rule such a value out, record what would look different "
            "under it.")
    return lines


def losses_note(changes: Sequence[Mapping[str, float]],
                lost: Sequence[Optional[bool]]) -> str:
    """What a rehearsal says of its added draws."""
    bad = [change for change, was in zip(changes, lost) if was]
    head = (f"{len(changes)} added draws ran at values that simulator.py's "
            "declared ranges no longer hold and the recordings still allow; "
            f"{len(bad)} of them end the episode in GAME_OVER")
    if not bad:
        return head + ". They do not count in P-hat."
    by_name: Dict[str, List[float]] = {}
    for change in bad:
        for name, value in change.items():
            by_name.setdefault(name, []).append(value)
    where = "; ".join(f"{name} at " + ", ".join(f"{v:.4g}"
                                                for v in sorted(values))
                      for name, values in sorted(by_name.items()))
    return (f"{head} ({where}). They do not count in P-hat, and a test level "
            "counts them as lost draws. A smaller range is no evidence: "
            "record what would look different under these values, or find a "
            "plan that they do not lose.")


def as_dicts(cut: Sequence[CutRange]) -> List[Dict[str, Any]]:
    """The ranges as plain data, for a saved fit."""
    return [dict(vars(c)) for c in cut]


def from_dicts(rows: Sequence[Mapping[str, Any]]) -> List[CutRange]:
    """:func:`as_dicts` read back."""
    return [CutRange(**row) for row in rows]
