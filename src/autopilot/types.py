"""Core data types shared across perception, planning, control, and HUD."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class DrivingState(str, Enum):
    """High-level Autopilot longitudinal/lateral behavior states."""

    CRUISE = "CRUISE"
    FOLLOW = "FOLLOW"
    BRAKE_AEB = "AEB_BRAKE"
    LANE_LOST_CAUTION = "CAUTION"


@dataclass(frozen=True)
class LaneLine:
    """Detected lane boundary represented in image pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    slope: float
    intercept: float


@dataclass(frozen=True)
class LaneDetectionResult:
    """Result from the lane perception module."""

    left_lane: Optional[LaneLine]
    right_lane: Optional[LaneLine]
    lane_center_px: Optional[float]
    lateral_offset_norm: float  # [-1.0, 1.0], positive = car drifted right of center
    confidence: float  # [0.0, 1.0]


@dataclass(frozen=True)
class DetectedObject:
    """Detected road obstacle or traffic element."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    distance_m: Optional[float] = None
    in_ego_lane: bool = False


@dataclass(frozen=True)
class BehaviorDecision:
    """Output of the behavior & path planner."""

    state: DrivingState
    target_speed_mps: float
    target_steer_error: float  # normalized lateral error passed to steering PID
    lead_vehicle_distance_m: Optional[float] = None
    reason: str = ""


@dataclass(frozen=True)
class ControlCommand:
    """Low-level vehicle actuation commands."""

    steering: float  # [-1.0 (full left), +1.0 (full right)]
    throttle: float  # [0.0, 1.0]
    brake: float  # [0.0, 1.0]


@dataclass
class FrameTelemetry:
    """Aggregated per-frame telemetry produced by AutopilotPipeline."""

    frame_index: int
    timestamp_s: float
    ego_speed_mps: float
    lanes: LaneDetectionResult
    detections: list[DetectedObject] = field(default_factory=list)
    decision: Optional[BehaviorDecision] = None
    command: Optional[ControlCommand] = None
    annotated_frame: Optional[np.ndarray] = None
