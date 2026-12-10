"""Object & obstacle detection with Ultralytics YOLO and OpenCV heuristic fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from autopilot.config import ObjectDetectionConfig
from autopilot.types import DetectedObject, LaneDetectionResult


class ObjectDetector:
    """Detects vehicles/obstacles and estimates monocular distance + ego-lane overlap."""

    def __init__(self, config: ObjectDetectionConfig | None = None) -> None:
        self.config = config or ObjectDetectionConfig()
        self._model: Any = None
        self.active_backend = self._resolve_backend()

    def _resolve_backend(self) -> str:
        requested = self.config.backend.lower()
        model_exists = Path(self.config.model_path).exists()

        if requested == "heuristic":
            return "heuristic"

        if requested == "auto" and not model_exists:
            return "heuristic"

        if requested in ("auto", "yolo"):
            try:
                from ultralytics import YOLO  # type: ignore

                self._model = YOLO(self.config.model_path)
                return "yolo"
            except Exception:
                if requested == "yolo":
                    raise
        return "heuristic"

    def detect(
        self,
        frame_bgr: np.ndarray,
        lanes: Optional[LaneDetectionResult] = None,
    ) -> list[DetectedObject]:
        """Detect obstacles in a BGR frame and flag those in the ego lane."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame must be a non-empty image array.")

        if self.active_backend == "yolo" and self._model is not None:
            raw_detections = self._detect_yolo(frame_bgr)
        else:
            raw_detections = self._detect_heuristic(frame_bgr)

        height, width = frame_bgr.shape[:2]
        enriched: list[DetectedObject] = []
        for obj in raw_detections:
            dist_m = self.estimate_distance_m(obj.bbox)
            in_lane = self._is_in_ego_lane(obj.bbox, width, height, lanes)
            enriched.append(
                DetectedObject(
                    label=obj.label,
                    confidence=obj.confidence,
                    bbox=obj.bbox,
                    distance_m=dist_m,
                    in_ego_lane=in_lane,
                )
            )
        return enriched

    def _detect_yolo(self, frame_bgr: np.ndarray) -> list[DetectedObject]:
        results = self._model.predict(
            frame_bgr,
            conf=self.config.confidence_threshold,
            verbose=False,
        )
        detections: list[DetectedObject] = []
        allowed = set(self.config.target_classes)
        for res in results:
            names = res.names
            for box in res.boxes:
                cls_id = int(box.cls[0])
                label = str(names.get(cls_id, cls_id))
                if allowed and label not in allowed:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                detections.append(
                    DetectedObject(label=label, confidence=conf, bbox=(x1, y1, x2, y2))
                )
        return detections

    def _detect_heuristic(self, frame_bgr: np.ndarray) -> list[DetectedObject]:
        """Offline OpenCV obstacle detector using dark/colored vehicle silhouettes in road ROI."""
        height, width = frame_bgr.shape[:2]
        road_top = int(height * 0.42)
        road_bottom = int(height * 0.88)
        roi = frame_bgr[road_top:road_bottom, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Detect saturated objects (e.g., red/blue/orange vehicles) in the road region
        sat_mask = cv2.inRange(hsv, np.array([0, 90, 50]), np.array([180, 255, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[DetectedObject] = []
        min_area = max(int(width * height * 0.0025), 180)

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            aspect = w / max(h, 1)
            if area < min_area or aspect < 0.6 or aspect > 3.5:
                continue
            y1 = road_top + y
            y2 = y1 + h
            x1 = x
            x2 = x + w
            conf = float(min(0.95, 0.55 + area / (width * height * 0.15)))
            detections.append(
                DetectedObject(
                    label="car",
                    confidence=round(conf, 2),
                    bbox=(x1, y1, x2, y2),
                )
            )
        return detections

    def estimate_distance_m(self, bbox: tuple[int, int, int, int]) -> float:
        """Estimate distance to object using pinhole camera width approximation."""
        x1, _, x2, _ = bbox
        box_width = max(float(x2 - x1), 1.0)
        distance = (self.config.known_vehicle_width_m * self.config.focal_length_px) / box_width
        return round(float(np.clip(distance, 1.0, 150.0)), 2)

    @staticmethod
    def _is_in_ego_lane(
        bbox: tuple[int, int, int, int],
        width: int,
        height: int,
        lanes: Optional[LaneDetectionResult],
    ) -> bool:
        x1, _, x2, y2 = bbox
        cx = 0.5 * (x1 + x2)

        # Ignore objects above horizon
        if y2 < height * 0.42:
            return False

        if lanes is not None and lanes.left_lane is not None and lanes.right_lane is not None:
            left_x = (y2 - lanes.left_lane.intercept) / lanes.left_lane.slope
            right_x = (y2 - lanes.right_lane.intercept) / lanes.right_lane.slope
            margin = (right_x - left_x) * 0.08
            return (left_x - margin) <= cx <= (right_x + margin)

        # Fallback central corridor
        return (width * 0.32) <= cx <= (width * 0.68)
