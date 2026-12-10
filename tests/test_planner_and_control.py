import unittest

from autopilot.config import PlanningConfig
from autopilot.control.vehicle_controller import VehicleController
from autopilot.planning.behavior_planner import BehaviorPlanner
from autopilot.types import DetectedObject, DrivingState, LaneDetectionResult


class TestPlannerAndControl(unittest.TestCase):
    def setUp(self) -> None:
        self.planner = BehaviorPlanner(
            PlanningConfig(
                target_cruise_speed_mps=20.0,
                aeb_distance_m=6.0,
                min_follow_distance_m=8.0,
                safe_time_gap_s=1.5,
            )
        )
        self.controller = VehicleController()

    def test_cruise_and_steer_direction(self) -> None:
        lanes = LaneDetectionResult(
            left_lane=None,
            right_lane=None,
            lane_center_px=300.0,
            lateral_offset_norm=0.2,  # drifted right
            confidence=1.0,
        )
        decision = self.planner.plan(ego_speed_mps=15.0, lanes=lanes, detections=[])
        self.assertEqual(decision.state, DrivingState.CRUISE)
        self.assertEqual(decision.target_speed_mps, 20.0)
        self.assertLess(decision.target_steer_error, 0.0)

        cmd = self.controller.compute(decision, current_speed_mps=15.0, dt=0.1)
        self.assertLess(cmd.steering, 0.0)  # steer left back to center
        self.assertGreater(cmd.throttle, 0.0)
        self.assertEqual(cmd.brake, 0.0)

    def test_aeb_triggers_full_brake(self) -> None:
        lanes = LaneDetectionResult(
            left_lane=None,
            right_lane=None,
            lane_center_px=320.0,
            lateral_offset_norm=0.0,
            confidence=1.0,
        )
        close_car = DetectedObject(
            label="car",
            confidence=0.95,
            bbox=(250, 200, 390, 300),
            distance_m=4.5,
            in_ego_lane=True,
        )
        decision = self.planner.plan(ego_speed_mps=15.0, lanes=lanes, detections=[close_car])
        self.assertEqual(decision.state, DrivingState.BRAKE_AEB)
        self.assertEqual(decision.target_speed_mps, 0.0)

        cmd = self.controller.compute(decision, current_speed_mps=15.0, dt=0.1)
        self.assertEqual(cmd.throttle, 0.0)
        self.assertEqual(cmd.brake, 1.0)

    def test_follow_state_reduces_target_speed(self) -> None:
        lanes = LaneDetectionResult(
            left_lane=None,
            right_lane=None,
            lane_center_px=320.0,
            lateral_offset_norm=0.0,
            confidence=1.0,
        )
        lead_car = DetectedObject(
            label="car",
            confidence=0.9,
            bbox=(270, 190, 370, 260),
            distance_m=15.0,
            in_ego_lane=True,
        )
        decision = self.planner.plan(ego_speed_mps=18.0, lanes=lanes, detections=[lead_car])
        self.assertEqual(decision.state, DrivingState.FOLLOW)
        self.assertLess(decision.target_speed_mps, 20.0)


if __name__ == "__main__":
    unittest.main()
