"""Shared dataclasses for agent plan sketches.

Split out of ``bilevel_sketch`` (see that module's docstring for the
full layout) so the parsing side (``sketch_parsing``, which constructs
``SketchStep`` from sketch text), the refinement side
(``sketch_refinement``, which consumes them), and forward plan execution
(``plan_execution``) can all import the types without a cycle.
"""
import dataclasses
from typing import Optional, Sequence, Set

import numpy as np

from predicators.structs import GroundAtom, Object, ParameterizedOption


@dataclasses.dataclass
class SketchStep:
    """One step in an agent-produced plan sketch.

    ``subgoal_atoms`` / ``subgoal_neg_atoms`` are optional: ``None``
    means "no subgoal constraint at this step"; an empty set means "the
    annotation was present but contained no atoms of that polarity".
    """
    option: ParameterizedOption
    objects: Sequence[Object]
    subgoal_atoms: Optional[Set[GroundAtom]]
    subgoal_neg_atoms: Optional[Set[GroundAtom]] = None
    # Optional LLM-proposed continuous parameters for this step. ``None``
    # means "no proposal" (the search samples from the start); otherwise the
    # refinement tries these first (clipped to the option's box) on the first
    # arrival at this step, then falls back to the uniform draw.
    initial_params: Optional[np.ndarray] = None
    # Optional conditions on the step itself, beside the outcome its
    # subgoal names: atoms that hold (or, for the ``neg`` sets, do not
    # hold) when the step starts, and on every state while it runs. None
    # means the line carried no such annotation.
    start_atoms: Optional[Set[GroundAtom]] = None
    start_neg_atoms: Optional[Set[GroundAtom]] = None
    during_atoms: Optional[Set[GroundAtom]] = None
    during_neg_atoms: Optional[Set[GroundAtom]] = None
