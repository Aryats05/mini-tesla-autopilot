"""Behavior state machine for Cruise, Follow (ACC), and AEB emergency braking."""

from __future__ import annotations

from typing import Optional

from autopilot.config import PlanningConfig
from autopilot.planning.path_planner import PathPlanner
from autopilot.types import (
    BehaviorDecision,
    DetectedObject,
    DrivingState,
    LaneDetectionResult,
)


class BehaviorPlanner:
    """Selects target speed and driving state from lanes and road obstacles."""

    def __init__(
        self,
        config: PlanningConfig | None = None,
        path_planner: PathPlanner | None = None,
    ) -> None:
        self.config = config or PlanningConfig()
        self.path_planner = path_planner or PathPlanner()

    def plan(
        self,
        ego_speed_mps: float,
        lanes: LaneDetectionResult,
        detections: list[DetectedObject],
    ) -> BehaviorDecision:
        """Compute BehaviorDecision given ego speed, lane geometry, and obstacles."""
        steer_error = self.path_planner.compute_steer_error(lanes)
        lead_distance = self._nearest_ego_obstacle_distance(detections)

        safe_follow_dist = max(
            self.config.min_follow_distance_m,
            ego_speed_mps * self.config.safe_time_gap_s,
        )

        # 1. Autonomous Emergency Braking (AEB)
        if lead_distance is not None and lead_distance <= self.config.aeb_distance_m:
            return BehaviorDecision(
                state=DrivingState.BRAKE_AEB,
                target_speed_mps=0.0,
                target_steer_error=steer_error,
                lead_vehicle_distance_m=lead_distance,
                reason=f"AEB triggered: obstacle at {lead_distance:.1f}m",
            )

        # 2. Adaptive Cruise Control (Follow lead obstacle)
        if lead_distance is not None and lead_distance <= safe_follow_dist * 1.5:
            ratio = (lead_distance - self.config.aeb_distance_m) / max(
                safe_follow_dist * 1.5 - self.config.aeb_distance_m, 1e-3
            )
            ratio = max(0.0, min(1.0, ratio))
            target_speed = self.config.target_cruise_speed_mps * ratio
            return BehaviorDecision(
                state=DrivingState.FOLLOW,
                target_speed_mps=round(target_speed, 2),
                target_steer_error=steer_error,
                lead_vehicle_distance_m=lead_distance,
                reason=f"Following lead vehicle at {lead_distance:.1f}m",
            )

        # 3. Lane lost caution fallback
        if lanes.confidence < 0.2:
            return BehaviorDecision(
                state=DrivingState.LANE_LOST_CAUTION,
                target_speed_mps=round(self.config.target_cruise_speed_mps * 0.6, 2),
                target_steer_error=0.0,
                lead_vehicle_distance_m=lead_distance,
                reason="Low lane confidence; reducing speed",
            )

        # 4. Nominal lane-keeping cruise
        return BehaviorDecision(
            state=DrivingState.CRUISE,
            target_speed_mps=self.config.target_cruise_speed_mps,
            target_steer_error=steer_error,
            lead_vehicle_distance_m=lead_distance,
            reason="Clear lane cruise",
        )

    @staticmethod
    def _nearest_ego_obstacle_distance(detections: list[DetectedObject]) -> Optional[float]:
        ego_distances = [
            d.distance_m
            for d in detections
            if d.in_ego_lane and d.distance_m is not None
        ]
        if not ego_distances:
            return None
        return min(ego_distances)
