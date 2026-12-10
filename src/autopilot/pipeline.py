"""End-to-end Mini Tesla Autopilot processing pipeline."""

from __future__ import annotations

import numpy as np

from autopilot.config import AutopilotConfig
from autopilot.control import VehicleController
from autopilot.perception import LaneDetector, ObjectDetector
from autopilot.planning import BehaviorPlanner
from autopilot.types import FrameTelemetry
from autopilot.visualization import HudRenderer


class AutopilotPipeline:
    """Coordinates perception, behavior planning, control, and HUD annotation."""

    def __init__(self, config: AutopilotConfig | None = None) -> None:
        self.config = config or AutopilotConfig()
        self.lane_detector = LaneDetector(self.config.lane_detection)
        self.object_detector = ObjectDetector(self.config.object_detection)
        self.behavior_planner = BehaviorPlanner(self.config.planning)
        self.controller = VehicleController(self.config.control)
        self.hud = HudRenderer(self.config.hud)

        self._frame_index = 0
        self._timestamp_s = 0.0

    def reset(self) -> None:
        """Reset stateful detectors, controllers, and counters."""
        self.lane_detector.reset()
        self.controller.reset()
        self._frame_index = 0
        self._timestamp_s = 0.0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        ego_speed_mps: float,
        dt: float | None = None,
        render_hud: bool = True,
    ) -> FrameTelemetry:
        """Process a single BGR camera frame and return full FrameTelemetry."""
        step_dt = dt if dt is not None else 1.0 / max(self.config.camera.fps, 1)

        lanes = self.lane_detector.detect(frame_bgr)
        detections = self.object_detector.detect(frame_bgr, lanes=lanes)
        decision = self.behavior_planner.plan(
            ego_speed_mps=ego_speed_mps,
            lanes=lanes,
            detections=detections,
        )
        command = self.controller.compute(
            decision=decision,
            current_speed_mps=ego_speed_mps,
            dt=step_dt,
        )

        self._timestamp_s += step_dt
        telemetry = FrameTelemetry(
            frame_index=self._frame_index,
            timestamp_s=round(self._timestamp_s, 4),
            ego_speed_mps=ego_speed_mps,
            lanes=lanes,
            detections=detections,
            decision=decision,
            command=command,
        )
        if render_hud:
            telemetry.annotated_frame = self.hud.render(frame_bgr, telemetry)

        self._frame_index += 1
        return telemetry
