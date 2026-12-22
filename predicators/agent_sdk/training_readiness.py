"""Whether a run may take a training win, beyond the win share of its rehearsal
(``continual_training_ready_gate``).

A win ends a training level, and a test level allows no experiment. The
win share of one rehearsal misses these, each a flag of its own:

- ``continual_training_ready_after_wait``: a push that wins in no draw can
  still win during the Wait that follows it.
- ``continual_training_ready_whole_plan``: the rehearsal starts from the
  current state, so late in an episode it scores the plan's last lines.

The checks here never leave a run without a request that passes: a motion that
wins in no draw passes, a check that cannot run lets the request through,
and after ``continual_training_ready_rounds`` rounds of new recordings and
a new model they all stop.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from predicators.agent_sdk.tools.context import LiveRehearsal, ToolContext
from predicators.settings import CFG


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
