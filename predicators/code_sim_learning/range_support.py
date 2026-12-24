"""What earlier fits supported and the present ranges leave out.

The belief draws a parameter from the range ``simulator.py`` declares, and
the agent can edit that range or rename the parameter at any time. The
values an earlier fit supported then leave the rehearsals without a
recording that speaks against them. :class:`SupportHistory` keeps each
parameter's draws from its last fit on a range that was not cut, and the
notes here tell the agent which of them no rehearsal tries now. They change
no draw and no gate.

A parameter's name is its only link between versions. A renamed parameter
cannot be matched reliably, so the fit's report names, once, the parameters
that are gone with the values they had, next to the new ones, and leaves
the comparison to the agent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from predicators.code_sim_learning.fit_space import ParamSpec

# A parameter is named when more than this share of its supported draws lie
# outside the present range. One draw of 16 is a tail that a range set to
# what a fit found leaves out too.
_TAIL_SHARE = 0.1
# Two ends closer than this share of the range are the same end.
_SAME_END = 1e-6


@dataclass(frozen=True)
class LeftOut:
    """Supported draws of one parameter outside its present range."""
    name: str
    left_out: Tuple[float, ...]
    num_draws: int
    declared: Tuple[float, float]
    version: str


@dataclass(frozen=True)
class Gone:
    """A parameter an earlier fit had and the present model does not."""
    name: str
    low: float
    high: float
    version: str


@dataclass(frozen=True)
class SupportReport:
    """What one fit leaves out of what the earlier ones supported."""
    left_out: Tuple[LeftOut, ...] = ()
    gone: Tuple[Gone, ...] = ()
    new: Tuple[str, ...] = ()


class SupportHistory:
    """The draws that stand for what the recordings supported, by parameter.

    ``store`` is the plain dict it reads and writes, so its owner can
    save it with other state.
    """

    def __init__(self, store: Dict[str, Dict[str, Any]]) -> None:
        self._store = store

    def take_in(self, specs: Sequence[ParamSpec],
                draws: Mapping[str, Sequence[float]],
                version: str) -> SupportReport:
        """Compare one fit with the earlier ones, then keep its draws.

        A fit replaces a parameter's draws only when its range holds all
        of them, so a fit on a cut range does not replace what a freer
        fit supported, and many small cuts add up. Putting the range
        back and fitting once makes that fit the reference.
        """
        had_history = bool(self._store)
        left_out, new = [], []
        declared = {spec.name for spec in specs}
        for spec in specs:
            if spec.discrete or spec.lo is None or spec.hi is None or \
                    spec.name not in draws:
                continue
            lo, hi = float(spec.lo), float(spec.hi)
            values = [float(v) for v in draws[spec.name]]
            old = self._store.get(spec.name)
            if old is None:
                new.append(spec.name)
            else:
                old.pop("told", None)
                same = _SAME_END * (hi - lo)
                out = [
                    v for v in old["draws"] if v < lo - same or v > hi + same
                ]
                if len(out) > _TAIL_SHARE * len(old["draws"]):
                    left_out.append(
                        LeftOut(spec.name, tuple(sorted(out)),
                                len(old["draws"]), (lo, hi), old["version"]))
                if out:
                    continue
            self._store[spec.name] = {"draws": values, "version": version}
        gone = []
        for name, old in self._store.items():
            if name in declared or old.get("told"):
                continue
            old["told"] = True
            low, high = np.percentile(old["draws"], [16.0, 84.0])
            gone.append(Gone(name, float(low), float(high), old["version"]))
        return SupportReport(tuple(left_out), tuple(gone),
                             tuple(new) if had_history else ())


def report_lines(report: SupportReport) -> List[str]:
    """The fit report's lines on what the present ranges leave out."""
    lines: List[str] = []
    if report.left_out:
        lines.append(
            "Values an earlier fit supported that the declared ranges now "
            "leave out. No draw of a rehearsal tries them:")
        for item in report.left_out:
            lines.append(
                f"  {item.name}: {len(item.left_out)} of the "
                f"{item.num_draws} draws of {item.version}'s fit lie outside "
                f"[{item.declared[0]:.4g}, {item.declared[1]:.4g}], at "
                f"{_span(item.left_out)}")
        lines.append(
            "  If a later recording excludes these values, put the range "
            "back so that it holds them and fit once: that fit shows it, "
            "and this note ends. If none does, a rehearsal that wins says "
            "nothing about them.")
    if report.gone:
        lines.append("Parameters of earlier fits that simulator.py no longer "
                     "declares, with the middle 68% of their draws:")
        for old in report.gone:
            lines.append(f"  {old.name}: [{old.low:.4g}, {old.high:.4g}] "
                         f"({old.version})")
        if report.new:
            lines.append(f"  New in this fit: {', '.join(report.new)}. If "
                         "one of them stands for a parameter above, check "
                         "that its range holds the values above.")
    return lines


def reminder(report: SupportReport) -> Optional[str]:
    """One line for a rehearsal on this fit; None without values left out."""
    if not report.left_out:
        return None
    parts = "; ".join(f"{item.name} at {_span(item.left_out)}"
                      for item in report.left_out)
    return ("No draw of this rehearsal tries these values, which an earlier "
            f"fit supported and the declared ranges leave out: {parts} (see "
            "the fit report).")


def _span(values: Sequence[float]) -> str:
    """The span of some values."""
    if len(values) == 1:
        return f"{values[0]:.4g}"
    return f"{min(values):.4g} to {max(values):.4g}"
