"""The observation and action views behind the raw-control tools."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
from gym.spaces import Box

from predicators.structs import Action, excluded_object_type_names

if TYPE_CHECKING:
    from predicators.run.continual import ProtocolObservation, ProtocolSession


def primitive_observation(
        session: ProtocolSession,
        observation: Optional[ProtocolObservation] = None) -> Dict[str, Any]:
    """A detached, JSON-compatible view of the current observed frame."""
    obs = observation if observation is not None else session.observe()
    hidden = excluded_object_type_names()
    objects = {
        obj.name: {
            "type": obj.type.name,
            "features": {
                name: float(obs.frame.get(obj, name))
                for name in obj.type.feature_names
            },
        }
        for obj in obs.frame if obj.type.name not in hidden
    }
    sim_state = obs.frame.simulator_state
    joints = (sim_state.get("joint_positions")
              if isinstance(sim_state, dict) else sim_state)
    return {
        "objects":
        objects,
        "joint_positions":
        (None if joints is None else [float(value) for value in joints]),
        "action_space":
        session.action_spec,
        "goal":
        obs.level.task.goal_nl or "",
        "episode_state":
        obs.state.value,
        "episode_steps":
        obs.ledger.episode_steps,
        "run_steps":
        obs.ledger.run_steps,
        "steps_remaining":
        obs.ledger.steps_remaining,
    }


def primitive_action(values: Any, space: Box) -> Action:
    """Validate before stepping, so malformed commands never cost steps."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape != space.shape:
        raise ValueError(f"action must have shape {space.shape}, "
                         f"got {arr.shape}")
    if not np.all(np.isfinite(arr)) or not space.contains(arr):
        raise ValueError(
            "action must be finite and within action-space bounds")
    return Action(arr)
