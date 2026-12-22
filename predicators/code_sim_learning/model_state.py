"""Shared lifecycle for a simulator subclass's observation-driven memory."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, \
    Tuple, Type

import numpy as np

from predicators.code_sim_learning.utils import init_latent, observation_view
from predicators.structs import Action, State

if TYPE_CHECKING:
    from predicators.envs.pybullet_env import PyBulletEnv


def has_model_state(model_cls: Optional[type]) -> bool:
    """Whether the model declares state that must accompany its predictions."""
    return model_cls is not None and getattr(model_cls, "MODEL_STATE_INIT",
                                             None) is not None


def model_parameters(model_cls: Type[PyBulletEnv],
                     values: Mapping[str, float]) -> Dict[str, float]:
    """Declared defaults plus currently deployed values, with no fitting."""
    return {
        spec.name: float(values.get(spec.name, spec.init_value))
        for spec in model_cls.AGENT_PARAM_SPECS
    }


def initial_model_state(model_cls: Type[PyBulletEnv],
                        params: Mapping[str, float]) -> Dict[str, Any]:
    """Every initial state is independent, including nested containers."""
    return init_latent(model_cls.MODEL_STATE_INIT, _own_copy(params))


def _own_copy(params: Mapping[str, float]) -> Dict[str, float]:
    """A copy for the model's callback; one of recorded values
    (``replay_reuse.TracedParams``) keeps recording what is read."""
    return params.copy() if isinstance(params, dict) else dict(params)


@dataclass(frozen=True)
class RecordedHistory:
    """The recorded episode before a state: each action and the observation
    after it.

    A fit segment that starts mid-episode carries one in place of memory
    (:func:`memory_from_history`). The memory there is the model's own
    update run over this history under whichever parameters the replay
    uses, as the execution-time tracker computes it from the same
    observations, so a candidate parameter point gets the memory it
    implies without replaying the physics before the segment.
    """

    actions: Tuple[Action, ...]
    observations: Tuple[State, ...]

    def __deepcopy__(self, memo: Dict[int, Any]) -> RecordedHistory:
        # Recorded data never changes, so a copied state shares it.
        return self


# The latent key under which a segment start carries its history.
_HISTORY_KEY = "recorded_history"


def memory_from_history(actions: Sequence[Action],
                        observations: Sequence[State]) -> Dict[str, Any]:
    """A latent block that stands for the memory ``actions`` and the
    ``observations`` after them imply under the parameters that restore it
    (:func:`restored_model_state`)."""
    assert len(actions) == len(observations), (len(actions), len(observations))
    return {_HISTORY_KEY: RecordedHistory(tuple(actions), tuple(observations))}


def restored_model_state(model_cls: Type[PyBulletEnv], state: State,
                         params: Mapping[str, float]) -> Dict[str, Any]:
    """Restore a search node's memory or initialize a fresh episode.

    A state carrying a recorded history (:func:`memory_from_history`)
    gets the memory that history implies under ``params``.
    """
    if state.latent is not None:
        history = state.latent.get(_HISTORY_KEY)
        if isinstance(history, RecordedHistory):
            memory = initial_model_state(model_cls, params)
            for action, observation in zip(history.actions,
                                           history.observations):
                advance_model_state(model_cls, observation, memory, params,
                                    action)
            return memory
        return copy.deepcopy(state.latent)
    return initial_model_state(model_cls, params)


def advance_model_state(model_cls: Type[PyBulletEnv], observation: State,
                        model_state: Dict[str, Any],
                        params: Mapping[str, float], action: Action) -> None:
    """Run the same sanitized update in simulation and real execution.

    The callback receives copies of observations, actions and
    parameters. Only its model-state argument is an owned mutable
    output.
    """
    observed = observation_view(observation).copy()
    model_cls.update_model_state(observed, model_state, _own_copy(params),
                                 Action(action.arr.copy()))


def memory_entries(model_state: Mapping[str, Any]) -> Dict[str, str]:
    """Each entry of ``model_state`` that holds something, as text to compare.

    An entry left empty holds nothing a reset could lose (a step that
    only creates an empty container loses nothing), so it is left out.
    """
    return {
        str(key): repr(value)
        for key, value in model_state.items()
        if not (isinstance(value, (dict, list, set, tuple)) and not value)
    }


def discrete_memory(value: Any) -> Any:
    """The part of a memory value that another draw of the observation noise
    should leave as it is: names, flags, counts and the shape of containers.

    A number with a fractional part reads a noisy quantity and differs
    in every draw, so it is replaced by a placeholder. The result is
    hashable and compares by value.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else "~"
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, Mapping):
        return tuple(
            sorted((repr(discrete_memory(key)), discrete_memory(item))
                   for key, item in value.items()))
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(repr(discrete_memory(item)) for item in value))
    if isinstance(value, (list, tuple)):
        return tuple(discrete_memory(item) for item in value)
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else type(value).__name__


def memory_noise_note(reference: Mapping[str, Any],
                      redraws: Sequence[Mapping[str, Any]],
                      frames: int) -> Optional[str]:
    """Tell the agent which entries of its model's memory end different, in
    their discrete part, when the memory update runs over the same ``frames``
    frames under other draws of the observation noise (``redraws``) than the
    one that gave ``reference``; None when every entry agrees."""
    changed: Dict[str, Tuple[int, Any]] = {}
    for other in redraws:
        for key in sorted(set(reference) | set(other), key=str):
            now, then = reference.get(key), other.get(key)
            if discrete_memory(now) == discrete_memory(then):
                continue
            count, example = changed.get(str(key), (0, then))
            changed[str(key)] = (count + 1, example)
    if not changed:
        return None
    entries = "; ".join(f"{key} in {count} of {len(redraws)} (now "
                        f"{repr(reference.get(key))[:160]}; in a re-draw "
                        f"{repr(example)[:160]})"
                        for key, (count, example) in changed.items())
    return (
        f"Memory under noise: the harness ran update_model_state again over "
        f"this episode's {frames} frames under {len(redraws)} other draws of "
        f"the observation noise, and these model_state entries ended "
        f"different: {entries}. The rule that writes such an entry turns on "
        "the noise (a tie between two bodies, or a threshold a noisy value "
        "sits near), so this rehearsal may start from a memory the true "
        "scene does not have. Make the rule hold under the declared noise: "
        "decide on a margin several times the noise, or on a feature the "
        "noise does not reach.")


def memory_written_note(lead: str, written: Mapping[str, str]) -> str:
    """Tell the agent that its model's step writes memory a reset cannot
    rebuild (``PyBulletEnv.memory_written_by_step``), led by ``lead``."""
    # pylint: disable-next=import-outside-toplevel
    from predicators.settings import CFG
    entries = ", ".join(f"{key} (now {value[:80]})"
                        for key, value in sorted(written.items()))
    # The arm whose text names no harness fit replays its recordings too.
    segments = ("replays"
                if CFG.agent_sim_learn_fit_invisible else "fit segments")
    return (
        f"{lead}, simulator.py's _domain_specific_step changed these "
        f"model_state entries: {entries}. A reset from an observation "
        "rebuilds model_state with update_model_state alone, so every "
        "rollout that starts from an observation starts without what the "
        f"step wrote: rehearsals from the current state, {segments} that "
        "start mid-episode, and execution tracking. Infer these entries in "
        "update_model_state from the observations, and only read them in "
        "the step.")
