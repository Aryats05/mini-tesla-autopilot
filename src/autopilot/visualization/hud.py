"""Visualization and Tesla-style HUD overlay."""

from __future__ import annotations

import cv2
import numpy as np

from autopilot.config import HudConfig
from autopilot.types import DrivingState, FrameTelemetry

STATE_COLORS = {
    DrivingState.CRUISE: (70, 220, 100),
    DrivingState.FOLLOW: (0, 195, 255),
    DrivingState.BRAKE_AEB: (40, 40, 245),
    DrivingState.LANE_LOST_CAUTION: (0, 165, 255),
}


class HudRenderer:
    """Draws lane corridors, obstacle bounding boxes, and telemetry onto camera frames."""

    def __init__(self, config: HudConfig | None = None) -> None:
        self.config = config or HudConfig()

    def render(self, frame_bgr: np.ndarray, telemetry: FrameTelemetry) -> np.ndarray:
        """Return a copy of `frame_bgr` annotated with Autopilot HUD graphics."""
        canvas = frame_bgr.copy()
        self._draw_lanes(canvas, telemetry)
        self._draw_detections(canvas, telemetry)
        self._draw_telemetry_panel(canvas, telemetry)
        return canvas

    def _draw_lanes(self, canvas: np.ndarray, telemetry: FrameTelemetry) -> None:
        lanes = telemetry.lanes
        left = lanes.left_lane
        right = lanes.right_lane

        if left is not None and right is not None:
            overlay = canvas.copy()
            poly = np.array(
                [[(left.x1, left.y1), (left.x2, left.y2), (right.x2, right.y2), (right.x1, right.y1)]],
                dtype=np.int32,
            )
            cv2.fillPoly(overlay, poly, (220, 130, 30))
            cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)

        if left is not None:
            cv2.line(canvas, (left.x1, left.y1), (left.x2, left.y2), (255, 190, 50), 4)
        if right is not None:
            cv2.line(canvas, (right.x1, right.y1), (right.x2, right.y2), (255, 190, 50), 4)

    def _draw_detections(self, canvas: np.ndarray, telemetry: FrameTelemetry) -> None:
        for obj in telemetry.detections:
            x1, y1, x2, y2 = obj.bbox
            color = (0, 70, 255) if obj.in_ego_lane else (0, 210, 180)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            dist_txt = f" {obj.distance_m:.1f}m" if obj.distance_m is not None else ""
            label = f"{obj.label}{dist_txt}"
            cv2.putText(
                canvas,
                label,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

    def _draw_telemetry_panel(self, canvas: np.ndarray, telemetry: FrameTelemetry) -> None:
        decision = telemetry.decision
        cmd = telemetry.command
        state = decision.state if decision else DrivingState.CRUISE
        badge_color = STATE_COLORS.get(state, (200, 200, 200))

        cv2.rectangle(canvas, (10, 10), (265, 118), (20, 24, 30), -1)
        cv2.rectangle(canvas, (10, 10), (265, 118), badge_color, 2)

        cv2.putText(
            canvas,
            f"AUTOPILOT: {state.value}",
            (20, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            badge_color,
            2,
            cv2.LINE_AA,
        )

        speed_kmh = telemetry.ego_speed_mps * 3.6
        target_kmh = (decision.target_speed_mps * 3.6) if decision else 0.0
        cv2.putText(
            canvas,
            f"Speed: {speed_kmh:4.1f} / {target_kmh:4.1f} km/h",
            (20, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        steer = cmd.steering if cmd else 0.0
        throttle = cmd.throttle if cmd else 0.0
        brake = cmd.brake if cmd else 0.0
        cv2.putText(
            canvas,
            f"Steer: {steer:+.2f}  Thr: {throttle:.2f}  Brk: {brake:.2f}",
            (20, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (210, 220, 230),
            1,
            cv2.LINE_AA,
        )

        offset = telemetry.lanes.lateral_offset_norm
        cv2.putText(
            canvas,
            f"Lane Offset: {offset:+.2f}  Conf: {telemetry.lanes.confidence:.2f}",
            (20, 104),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 200, 220),
            1,
            cv2.LINE_AA,
        )
