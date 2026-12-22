"""Whether a run may take a training win, beyond the win share of its rehearsal
(``continual_training_ready_gate``).

A win ends a training level, and a test level allows no experiment. The
win share of one rehearsal misses these, each a flag of its own:

- ``continual_training_ready_after_wait``: a push that wins in no draw can
  still win during the Wait that follows it.
- ``continual_training_ready_whole_plan``: the rehearsal starts from the
  current state, so late in an episode it scores the plan's last lines.
- ``continual_training_ready_experiment``: a plan can be tuned until it
  wins in most draws while the model has learned nothing.

The checks here never leave a run without a request that passes: a motion that
wins in no draw passes, a check that cannot run lets the request through,
and after ``continual_training_ready_rounds`` rounds of new recordings and
a new model they all stop.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, \
    Tuple

import numpy as np

from predicators.agent_sdk.tools.context import LiveRehearsal, ToolContext
from predicators.settings import CFG
from predicators.structs import State

# The parameters a sensitivity check varies, widest first: two rollouts
# each, so a check costs at most one rehearsal of 16 draws.
_MAX_VARIED = 8
# The rehearsed experiments a check compares, newest first, and the
# parameters it compares them on.
_MAX_EXPERIMENTS = 2
_MAX_NAMED = 3
# A parameter counts as wide while the central 80% of its draws covers at
# least this share of what a uniform draw over its range would.
_WIDE_SHARE = 0.5
# A parameter matters to a plan when moving it moves a scored feature by at
# least this many of the fit's error widths.
_MATTERS_WIDTHS = 3.0


class ParamRange(NamedTuple):
    """A parameter's declared range, and whether it is on a log scale."""
    low: float
    high: float
    log: bool = False

    def scaled(self, value: float) -> float:
        """``value`` in the coordinates the fit works in."""
        return float(np.log(value)) if self.log else float(value)


class WideParam(NamedTuple):
    """A parameter the recordings have hardly narrowed: the 10% and 90% points
    of its draws, and their distance as a share of a uniform draw's."""
    name: str
    low: float
    high: float
    share: float


class Effect(NamedTuple):
    """What moving a parameter from its low to its high point does to a plan's
    outcome."""
    param: WideParam
    size: float
    what: str


def wide_params(draws: Sequence[Optional[Dict[str, float]]],
                ranges: Dict[str, ParamRange]) -> List[WideParam]:
    """The parameters of ``draws`` that are still wide, widest first."""
    found = []
    for name, limits in ranges.items():
        values = [d[name] for d in draws if d and name in d]
        if len(values) < 2 or limits.high <= limits.low or (limits.log and
                                                            limits.low <= 0.0):
            continue
        low, high = np.quantile([limits.scaled(v) for v in values], [0.1, 0.9])
        full = 0.8 * (limits.scaled(limits.high) - limits.scaled(limits.low))
        share = float((high - low) / full)
        if share < _WIDE_SHARE:
            continue
        ends = (np.exp([low, high]) if limits.log else (low, high))
        found.append(WideParam(name, float(ends[0]), float(ends[1]), share))
    return sorted(found, key=lambda p: (-p.share, p.name))


def _values(state: State) -> bytes:
    """The feature values of ``state``, to tell two observations apart."""
    return b"".join(
        np.asarray(state[obj], dtype=float).tobytes() for obj in sorted(state))


def _same_values(one: State, other: State) -> bool:
    return one is other or _values(one) == _values(other)


def _outcome_change(low: Dict[str, Any], high: Dict[str, Any],
                    widths: Dict[Tuple[str, str], float]) -> Tuple[float, str]:
    """How far apart two rollouts end, in error widths, and where."""
    best, what = 0.0, ""
    if bool(low["success"]) != bool(high["success"]):
        best, what = float("inf"), "whether it wins"
    a, b = low.get("final"), high.get("final")
    if a is None or b is None or best:
        return best, what
    others = {obj.name: obj for obj in b}
    for obj in a:
        for feature in obj.type.feature_names:
            width = widths.get((obj.type.name, feature), 0.0)
            if width <= 0.0 or obj.name not in others:
                continue
            gap = abs(
                float(a.get(obj, feature)) -
                float(b.get(others[obj.name], feature)))
            if gap / width > best:
                best, what = gap / width, f"{obj.name}.{feature} by {gap:.3g}"
    return best, what


def effects(params: Sequence[WideParam],
            run: Callable[[List[Dict[str, float]]], List[Dict[str, Any]]],
            widths: Dict[Tuple[str, str], float]) -> List[Effect]:
    """The parameters of ``params`` that matter to a plan, largest effect
    first: ``run`` rolls the plan out once per point, and two points differ in
    one parameter alone."""
    points = [{p.name: value} for p in params for value in (p.low, p.high)]
    records = run(points) if points else []
    found = []
    for i, param in enumerate(params):
        pair = records[2 * i:2 * i + 2]
        if len(pair) < 2:
            break
        size, what = _outcome_change(pair[0], pair[1], widths)
        if size >= _MATTERS_WIDTHS:
            found.append(Effect(param, size, what))
    return sorted(found, key=lambda e: -e.size)


@dataclass
class _Since:
    """What the run knew at some point, and the steps it had used."""
    knowledge: Any
    run_steps: int


@dataclass
class TrainingReadiness:
    """The checks above, with what they remember of the level in progress."""
    ctx: ToolContext
    level: int = -1
    # The rounds of new recordings and a new model since the first refusal.
    rounds: int = 0
    refused_at: Optional[_Since] = None
    _after_wait: Dict[Tuple[int, str],
                      Optional[LiveRehearsal]] = field(default_factory=dict)
    _kept: List[LiveRehearsal] = field(default_factory=list)
    _effects: Dict[Any, List[Effect]] = field(default_factory=dict)

    def _knowledge(self) -> Any:
        provider = self.ctx.knowledge_provider
        return provider() if provider is not None else None

    def _learned(self, since: _Since, run_steps: int) -> bool:
        """Whether the run has recorded steps and changed its model or its fit
        since then."""
        return (run_steps > since.run_steps
                and self._knowledge() != since.knowledge)

    def released(self, level: int, run_steps: int) -> bool:
        """Whether the checks have asked for enough on this level."""
        if level != self.level:
            self.level, self.rounds = level, 0
            self.refused_at = None
            self._after_wait.clear()
            self._kept.clear()
            self._effects.clear()
        if self.refused_at is not None and \
                self._learned(self.refused_at, run_steps):
            self.rounds += 1
            self.refused_at = _Since(self._knowledge(), run_steps)
        return self.rounds >= int(CFG.continual_training_ready_rounds)

    def refuse(self, run_steps: int) -> None:
        """Count a refusal of one of these checks."""
        if self.refused_at is None:
            self.refused_at = _Since(self._knowledge(), run_steps)

    def best_from_start(self) -> Optional[float]:
        """The largest share of draws a plan won in from the level's start on
        the model as it is now, or None when none was rehearsed."""
        now = self._knowledge()
        return max((sum(done.wins) / len(done.wins)
                    for done in self.ctx.start_rehearsals
                    if done.wins and done.knowledge == now),
                   default=None)

    def untested(self, plan: LiveRehearsal) -> List[Effect]:
        """The parameters that the recordings have hardly narrowed and that
        matter to ``plan`` from the current state, largest effect first; none
        when the model cannot say."""
        ranges = self.ctx.param_ranges_provider
        if ranges is None:
            return []
        wide = wide_params(plan.draw_params, ranges())[:_MAX_VARIED]
        return self._effects_on(plan.plan_text, wide)

    def experiment(self, named: Sequence[Effect],
                   ready: LiveRehearsal) -> Optional[Tuple[str, List[Effect]]]:
        """Of the plans rehearsed from the current state that win in too few
        draws to win by chance, the one whose outcome tells most of the
        parameters ``named`` apart, with those; None when none does."""
        few = float(CFG.continual_training_experiment_share)
        texts: List[str] = []
        for past in reversed(self.ctx.live_rehearsals):
            if past.wins and past.plan_text not in texts and \
                    _same_values(past.observation, ready.observation) and \
                    sum(past.wins) <= few * len(past.wins) + 1e-9:
                texts.append(past.plan_text)
        params = [effect.param for effect in named[:_MAX_NAMED]]
        found = [(text, self._effects_on(text, params))
                 for text in texts[:_MAX_EXPERIMENTS]]
        found = [(text, told) for text, told in found if told]
        return max(found, key=lambda f: len(f[1]), default=None)

    def _effects_on(self, text: str,
                    params: Sequence[WideParam]) -> List[Effect]:
        """:func:`effects` of ``params`` on the plan ``text`` from the current
        state, once per model and state."""
        now = self.ctx.current_observation
        key = (self._knowledge(), _values(now) if now is not None else None,
               text, tuple(params))
        if key not in self._effects:
            self._effects[key] = self._measure(text, params)
        return self._effects[key]

    def _measure(self, text: str, params: Sequence[WideParam]) -> List[Effect]:
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.belief_probe import BeliefProbe
        widths = self.ctx.feature_width_provider
        try:
            probe = BeliefProbe(self.ctx).reset(current=True)
            return effects(
                params,
                lambda points: probe.run_points(text, points, final=True),
                (widths() if widths is not None else None) or {})
        except Exception as e:  # pylint: disable=broad-except
            logging.info("Training readiness: no sensitivity check: %r", e)
            return []

    def after_wait(self, match: LiveRehearsal,
                   text: str) -> Optional[LiveRehearsal]:
        """The rehearsal of ``text``, a request whose rehearsed plan ``match``
        wins in no draw, followed by a long Wait; None when the model cannot
        run it."""
        key = (id(match), text)
        if key not in self._after_wait:
            self._kept.append(match)  # so that its id stays its own
            self._after_wait[key] = self._rehearse(text)
        return self._after_wait[key]

    def _rehearse(self, text: str) -> Optional[LiveRehearsal]:
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.belief_probe import BeliefProbe
        known = list(self.ctx.live_rehearsals)
        try:
            BeliefProbe(self.ctx).reset(current=True).run(text, render=False)
            new = self.ctx.live_rehearsals[-1:]
            return (new[0] if new and all(new[0] is not old
                                          for old in known) else None)
        except Exception as e:  # pylint: disable=broad-except
            logging.info("Training readiness: no rehearsal with a Wait: %r", e)
            return None
        finally:
            # The harness's own: it covers no request of the agent's.
            self.ctx.live_rehearsals[:] = known
