"""The readings that stood at zero in every recording.

A reading that rests at zero and never left it (a level that did not
rise, a flag that was not raised) gives a model no example of what
changes it, so whatever rule the model has for it comes from no
evidence. On a level without resets the first example can be the one
that loses the level.
"""
from __future__ import annotations

from typing import Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np

from predicators.observation_noise import EXACT_TYPES, ObservationNoise
from predicators.structs import State

# A noisy reading is judged on its mean over this many frames, which
# shows a lasting change well below one frame's noise.
_WINDOW = 16
# It left zero when such a mean is further from zero than this many of
# the mean's own sigmas: about one window in 16,000 by chance.
_MOVED_SIGMAS = 4.0
# How many readings the note names.
_NAMED = 4


def _left_zero(values: np.ndarray, sigma: float) -> bool:
    """Whether one object's reading was anything but zero in one recording,
    past what ``sigma`` of noise per frame explains."""
    if sigma <= 0.0:
        return bool(np.any(values != 0.0))
    starts = range(0, max(1, values.size - _WINDOW + 1), _WINDOW)
    windows = [values[i:i + _WINDOW] for i in starts]
    # The last frames, which fill no window of their own, close the check.
    windows.append(values[-_WINDOW:])
    return any(
        abs(float(w.mean())) > _MOVED_SIGMAS * sigma / np.sqrt(w.size)
        for w in windows)


def unmoved_readings(recordings: Sequence[Sequence[State]],
                     noise: ObservationNoise,
                     type_names: Collection[str]) -> List[Tuple[str, str]]:
    """The (type name, feature) pairs that read zero for every object in every
    frame of ``recordings``, for the types in ``type_names``.

    Poses are left out: a pose at zero is a place, not a reading. So is
    a reading that rests at another value: it describes its object (a
    size, which fan a switch drives) as often as it could change.
    """
    moved: Dict[Tuple[str, str], bool] = {}
    for states in recordings:
        if not states:
            continue
        for obj in states[0]:
            obj_type = obj.type
            if obj_type.name in EXACT_TYPES or \
                    obj_type.name not in type_names:
                continue
            frames = [state for state in states if obj in state]
            for feature in obj_type.feature_names:
                key = (obj_type.name, feature)
                if moved.get(key) or noise.is_pose(obj_type, feature):
                    continue
                values = np.array(
                    [float(state.get(obj, feature)) for state in frames])
                moved[key] = _left_zero(values,
                                        noise.feature_sigma(obj_type, feature))
    return sorted(key for key, left in moved.items() if not left)


def unmoved_note(readings: Sequence[Tuple[str, str]]) -> Optional[str]:
    """The line on ``readings`` a new level's message carries; None without
    any."""
    if not readings:
        return None
    named = ", ".join(f"{type_name}.{feature}"
                      for type_name, feature in readings[:_NAMED])
    more = (f" and {len(readings) - _NAMED} more"
            if len(readings) > _NAMED else "")
    return (f"Always 0 in every recording so far: {named}{more}. No recording "
            "tests what your model says changes these, or that nothing does.")
