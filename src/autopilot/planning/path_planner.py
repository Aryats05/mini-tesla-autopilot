"""Path planner converting lane perception into a steering tracking error."""

from __future__ import annotations

import numpy as np

from autopilot.types import LaneDetectionResult


class PathPlanner:
    """Computes normalized lateral tracking error for the steering controller."""

    def __init__(self, low_conf_gain: float = 0.5) -> None:
        self.low_conf_gain = low_conf_gain

    def compute_steer_error(self, lanes: LaneDetectionResult) -> float:
        """
        Return signed lateral error in [-1, 1] for the steering PID.

        Convention:
        - `lanes.lateral_offset_norm > 0` means the ego vehicle drifted right of center.
        - Steering PID drives measurement -> 0, so we return `-lateral_offset_norm`
          (negative steering = steer left back toward lane center).
        """
        if lanes.confidence <= 0.0:
            return 0.0

        gain = 1.0 if lanes.confidence >= 0.8 else self.low_conf_gain
        return float(np.clip(-lanes.lateral_offset_norm * gain, -1.0, 1.0))
