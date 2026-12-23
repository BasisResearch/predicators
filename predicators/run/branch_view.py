"""What the agent would observe during a rehearsal.

A plan function chooses its next lines from what it reads after the last
ones. In a real episode that reading is an observation: noisy frames,
the belief over them, and the memory the model infers from them. A
rehearsal that let the function read its draw's own state instead would
count wins the agent cannot repeat, because the choice would rest on
what no observation shows. A :class:`BranchObserver` stands between the
two. It takes the states a draw passes through and gives back the frame
the agent would act on.
"""
import copy
from typing import Any, Callable, ContextManager, List, Optional, Sequence

from predicators.structs import Action, State


class BranchObserver:
    """The agent's view of one draw of a rehearsal.

    ``frames`` are the frames observed before the draw runs, oldest
    first. Continuing them is sound: the draw starts from a state drawn
    given those frames, so they and the frames observed in the draw
    belong to one episode. ``observe`` turns the state at the draw's
    ``n``-th step into the agent's frame, ``believe`` turns the latest
    frames into the frame it decides on, and ``tracker`` carries the
    memory the model infers from the frames. ``scope`` gives a scope in
    which rules and predicates read the values the agent has, not those
    of the draw.
    """

    def __init__(self, frames: Sequence[State], observe: Callable[[State, int],
                                                                  State],
                 believe: Callable[[List[State]],
                                   State], tracker: Optional[Any],
                 scope: Callable[[],
                                 ContextManager[None]], window: int) -> None:
        self._frames: List[State] = list(frames)[-window:]
        self._observe = observe
        self._believe = believe
        self._tracker = tracker
        self.scope = scope
        self._window = window
        self._steps = 0

    def step(self, state: State, action: Optional[Action]) -> None:
        """Observe ``state``, which the draw reached by ``action``; None for a
        state no action led to."""
        frame = self._observe(state, self._steps)
        self._steps += 1
        self._frames = (self._frames + [frame])[-self._window:]
        if self._tracker is not None:
            with self.scope():
                self._tracker.attach(frame, action)

    def frame(self) -> State:
        """The frame the agent would decide on now."""
        frame = self._believe(self._frames).copy()
        if self._tracker is not None and not self._tracker.failed:
            frame.latent = copy.deepcopy(self._tracker.latent)
        return frame
