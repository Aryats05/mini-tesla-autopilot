"""OpenCV lane-line detection using HLS filtering, Canny edges, and Hough lines."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from autopilot.config import LaneDetectionConfig
from autopilot.types import LaneDetectionResult, LaneLine


class LaneDetector:
    """Detects left and right ego-lane boundaries and computes lateral offset."""

    def __init__(self, config: LaneDetectionConfig | None = None) -> None:
        self.config = config or LaneDetectionConfig()
        self._prev_left: Optional[tuple[float, float]] = None
        self._prev_right: Optional[tuple[float, float]] = None

    def reset(self) -> None:
        """Clear temporal smoothing history."""
        self._prev_left = None
        self._prev_right = None

    def roi_vertices(self, height: int, width: int) -> np.ndarray:
        """Compute trapezoidal region-of-interest polygon vertices."""
        top_y = int(height * self.config.roi_top_ratio)
        bottom_y = int(height * self.config.roi_bottom_ratio)
        return np.array(
            [
                [
                    (int(width * 0.08), bottom_y),
                    (int(width * 0.40), top_y),
                    (int(width * 0.60), top_y),
                    (int(width * 0.92), bottom_y),
                ]
            ],
            dtype=np.int32,
        )

    def detect(self, frame_bgr: np.ndarray) -> LaneDetectionResult:
        """Run lane detection on a single BGR camera frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame must be a non-empty image array.")

        height, width = frame_bgr.shape[:2]
        edges = self._extract_lane_edges(frame_bgr)
        masked = self._apply_roi(edges, height, width)

        lines = cv2.HoughLinesP(
            masked,
            rho=1,
            theta=np.pi / 180,
            threshold=self.config.hough_threshold,
            minLineLength=self.config.hough_min_line_length,
            maxLineGap=self.config.hough_max_line_gap,
        )

        left_params, right_params = self._fit_lane_lines(lines, width)
        left_params = self._smooth_line(left_params, self._prev_left)
        right_params = self._smooth_line(right_params, self._prev_right)
        self._prev_left = left_params
        self._prev_right = right_params

        top_y = int(height * self.config.roi_top_ratio)
        bottom_y = int(height * self.config.roi_bottom_ratio)

        left_lane = self._params_to_lane_line(left_params, bottom_y, top_y)
        right_lane = self._params_to_lane_line(right_params, bottom_y, top_y)

        return self._compute_geometry(left_lane, right_lane, width, bottom_y)

    def _extract_lane_edges(self, frame_bgr: np.ndarray) -> np.ndarray:
        hls = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HLS)
        # White & yellow lane markings mask combined with grayscale edges
        white_mask = cv2.inRange(hls, np.array([0, 175, 0]), np.array([180, 255, 255]))
        yellow_mask = cv2.inRange(hls, np.array([15, 80, 80]), np.array([38, 255, 255]))
        lane_mask = cv2.bitwise_or(white_mask, yellow_mask)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.bitwise_or(gray, lane_mask)

        k = self.config.gaussian_kernel
        if k % 2 == 0:
            k += 1
        blurred = cv2.GaussianBlur(enhanced, (k, k), 0)
        return cv2.Canny(blurred, self.config.canny_low, self.config.canny_high)

    def _apply_roi(self, edge_img: np.ndarray, height: int, width: int) -> np.ndarray:
        mask = np.zeros_like(edge_img)
        vertices = self.roi_vertices(height, width)
        cv2.fillPoly(mask, vertices, 255)
        return cv2.bitwise_and(edge_img, mask)

    def _fit_lane_lines(
        self, lines: Optional[np.ndarray], width: int
    ) -> tuple[Optional[tuple[float, float]], Optional[tuple[float, float]]]:
        if lines is None:
            return None, None

        left_segments: list[tuple[float, float, float]] = []
        right_segments: list[tuple[float, float, float]] = []
        mid_x = width * 0.5

        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) < self.config.min_slope or abs(slope) > 3.5:
                continue

            intercept = y1 - slope * x1
            length = float(np.hypot(x2 - x1, y2 - y1))

            # In image coordinates (y downwards), left lane has negative slope, right has positive
            if slope < 0 and x1 < mid_x * 1.15 and x2 < mid_x * 1.15:
                left_segments.append((slope, intercept, length))
            elif slope > 0 and x1 > mid_x * 0.85 and x2 > mid_x * 0.85:
                right_segments.append((slope, intercept, length))

        return self._weighted_average(left_segments), self._weighted_average(right_segments)

    @staticmethod
    def _weighted_average(
        segments: list[tuple[float, float, float]],
    ) -> Optional[tuple[float, float]]:
        if not segments:
            return None
        total_weight = sum(w for _, _, w in segments)
        if total_weight <= 0:
            return None
        slope = sum(s * w for s, _, w in segments) / total_weight
        intercept = sum(b * w for _, b, w in segments) / total_weight
        return slope, intercept

    def _smooth_line(
        self,
        current: Optional[tuple[float, float]],
        previous: Optional[tuple[float, float]],
    ) -> Optional[tuple[float, float]]:
        if current is None:
            return previous
        if previous is None:
            return current
        alpha = self.config.smoothing_alpha
        slope = alpha * current[0] + (1.0 - alpha) * previous[0]
        intercept = alpha * current[1] + (1.0 - alpha) * previous[1]
        return slope, intercept

    @staticmethod
    def _params_to_lane_line(
        params: Optional[tuple[float, float]], y_bottom: int, y_top: int
    ) -> Optional[LaneLine]:
        if params is None:
            return None
        slope, intercept = params
        if abs(slope) < 1e-5:
            return None
        x1 = int(round((y_bottom - intercept) / slope))
        x2 = int(round((y_top - intercept) / slope))
        return LaneLine(
            x1=x1,
            y1=y_bottom,
            x2=x2,
            y2=y_top,
            slope=float(slope),
            intercept=float(intercept),
        )

    @staticmethod
    def _compute_geometry(
        left_lane: Optional[LaneLine],
        right_lane: Optional[LaneLine],
        width: int,
        y_eval: int,
    ) -> LaneDetectionResult:
        car_center_px = width * 0.5

        if left_lane is not None and right_lane is not None:
            lane_center_px = 0.5 * (left_lane.x1 + right_lane.x1)
            confidence = 1.0
        elif left_lane is not None:
            # Estimate center using nominal half-lane width (~28% of frame width)
            lane_center_px = left_lane.x1 + width * 0.28
            confidence = 0.55
        elif right_lane is not None:
            lane_center_px = right_lane.x1 - width * 0.28
            confidence = 0.55
        else:
            return LaneDetectionResult(
                left_lane=None,
                right_lane=None,
                lane_center_px=None,
                lateral_offset_norm=0.0,
                confidence=0.0,
            )

        half_width = max(width * 0.5, 1.0)
        # Positive offset means car is right of lane center -> steer left
        lateral_offset_norm = float(np.clip((car_center_px - lane_center_px) / half_width, -1.0, 1.0))

        return LaneDetectionResult(
            left_lane=left_lane,
            right_lane=right_lane,
            lane_center_px=float(lane_center_px),
            lateral_offset_norm=lateral_offset_norm,
            confidence=confidence,
        )
