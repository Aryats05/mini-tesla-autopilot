"""Synthetic perspective highway generator for testing & offline demos."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np


class SyntheticRoadGenerator:
    """Generates deterministic 2.5D highway frames with lanes and optional lead car."""

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.width = width
        self.height = height

    def render_frame(
        self,
        frame_index: int,
        lateral_shift_px: float = 0.0,
        lead_car_distance_m: Optional[float] = None,
    ) -> np.ndarray:
        """
        Render a BGR road frame.

        - `lateral_shift_px > 0` shifts lanes LEFT in image, simulating ego car drifting RIGHT.
        - `lead_car_distance_m` draws a red lead vehicle at approximate pinhole scale.
        """
        w, h = self.width, self.height
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        horizon_y = int(h * 0.45)
        # Sky gradient
        frame[:horizon_y, :] = (210, 175, 130)
        # Grass / shoulder
        frame[horizon_y:, :] = (55, 95, 50)

        vanish_x = int(w * 0.5 - lateral_shift_px * 0.35)
        left_bottom_x = int(w * 0.22 - lateral_shift_px)
        right_bottom_x = int(w * 0.78 - lateral_shift_px)
        left_top_x = int(vanish_x - w * 0.06)
        right_top_x = int(vanish_x + w * 0.06)

        # Asphalt road trapezoid
        road_poly = np.array(
            [
                [
                    (left_bottom_x - 30, h),
                    (left_top_x - 10, horizon_y),
                    (right_top_x + 10, horizon_y),
                    (right_bottom_x + 30, h),
                ]
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, road_poly, (65, 65, 70))

        # Solid yellow left lane line & dashed white right lane line (realistic highway ego lane)
        cv2.line(frame, (left_bottom_x, h), (left_top_x, horizon_y), (0, 215, 255), 5)

        phase = (frame_index * 8) % 60
        for d in range(phase, h - horizon_y, 60):
            t1 = d / max(h - horizon_y, 1)
            t2 = min(1.0, (d + 36) / max(h - horizon_y, 1))
            y1 = int(horizon_y + t1 * (h - horizon_y))
            y2 = int(horizon_y + t2 * (h - horizon_y))
            rx1 = int(right_top_x + t1 * (right_bottom_x - right_top_x))
            rx2 = int(right_top_x + t2 * (right_bottom_x - right_top_x))
            cv2.line(frame, (rx1, y1), (rx2, y2), (245, 245, 245), 5)

        if lead_car_distance_m is not None and lead_car_distance_m > 0:
            self._draw_lead_vehicle(frame, vanish_x, horizon_y, lead_car_distance_m)

        return frame

    def _draw_lead_vehicle(
        self,
        frame: np.ndarray,
        vanish_x: int,
        horizon_y: int,
        distance_m: float,
    ) -> None:
        focal_px = 520.0
        car_w_px = int(max(24, min(self.width * 0.45, (1.85 * focal_px) / distance_m)))
        car_h_px = int(car_w_px * 0.68)

        # Map distance to vertical position between horizon and bottom
        t = max(0.08, min(0.88, 12.0 / max(distance_m, 4.0)))
        y2 = int(horizon_y + t * (self.height - horizon_y))
        y1 = max(horizon_y + 2, y2 - car_h_px)
        x1 = int(vanish_x - car_w_px // 2)
        x2 = int(vanish_x + car_w_px // 2)

        # High-contrast red vehicle body so both YOLO and heuristic detector see it
        cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 35, 220), -1)
        # Windshield
        ws_pad = max(3, car_w_px // 10)
        cv2.rectangle(
            frame,
            (x1 + ws_pad, y1 + ws_pad),
            (x2 - ws_pad, y1 + max(ws_pad + 2, car_h_px // 3)),
            (45, 45, 55),
            -1,
        )

    def sequence_parameters(self, frame_index: int) -> tuple[float, Optional[float]]:
        """Return gentle sinusoidal drift and approaching/receding lead car for demo mode."""
        lateral_shift = 28.0 * math.sin(frame_index * 0.06)
        cycle = frame_index % 180
        if cycle < 60:
            lead_dist = None
        elif cycle < 120:
            lead_dist = 28.0 - (cycle - 60) * 0.32  # closes from 28m -> ~9m
        else:
            lead_dist = 9.0 + (cycle - 120) * 0.32
        return lateral_shift, lead_dist
