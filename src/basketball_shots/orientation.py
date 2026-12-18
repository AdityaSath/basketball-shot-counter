"""Arm angle from the phone's gravity vector.

The phone is strapped to the upper arm, so the direction of gravity in the
phone's frame tells us where the upper arm points. Shooting raises the arm
well above its usual position; dribbling keeps it low.

The angle is measured relative to the recording's typical (median) gravity
direction, so it does not depend on exactly how the phone was strapped on.
No threshold here is fitted per player or per recording.
"""

import numpy as np

from .io import SensorStream

ARM_ANGLE_COLUMN = "arm_angle_deg"


def unit_gravity(stream: SensorStream, grid: np.ndarray) -> np.ndarray:
    """Interpolate gravity x/y/z onto the shared time grid and normalize to unit length."""
    vectors = np.column_stack([np.interp(grid, stream.time, stream.axes[:, axis])
                               for axis in range(3)])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Gravity vector has zero length; cannot compute arm angle")
    return vectors / norms


def rest_direction(unit_vectors: np.ndarray) -> np.ndarray:
    """Typical arm direction: component-wise median of unit gravity, renormalized.

    Most of a recording is spent between shots, so the median is the usual
    (lowered) arm position. A live version could use the median of the first
    few seconds instead.
    """
    rest = np.median(unit_vectors, axis=0)
    norm = np.linalg.norm(rest)
    if norm <= 0:
        raise ValueError("Cannot determine the resting arm direction")
    return rest / norm


def arm_angle_deg(stream: SensorStream, grid: np.ndarray) -> np.ndarray:
    """Degrees between the current and resting gravity direction (0 = usual position)."""
    unit = unit_gravity(stream, grid)
    cosine = np.clip(unit @ rest_direction(unit), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))
