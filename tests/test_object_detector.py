import unittest

from autopilot.config import ObjectDetectionConfig
from autopilot.perception.lane_detector import LaneDetector
from autopilot.perception.object_detector import ObjectDetector
from autopilot.simulation.synthetic_road import SyntheticRoadGenerator


class TestObjectDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.generator = SyntheticRoadGenerator(width=640, height=360)
        self.lane_detector = LaneDetector()
        self.detector = ObjectDetector(ObjectDetectionConfig(backend="heuristic"))

    def test_detects_lead_car_in_ego_lane(self) -> None:
        frame = self.generator.render_frame(
            frame_index=5,
            lateral_shift_px=0.0,
            lead_car_distance_m=15.0,
        )
        lanes = self.lane_detector.detect(frame)
        detections = self.detector.detect(frame, lanes=lanes)

        self.assertGreaterEqual(len(detections), 1)
        ego_cars = [d for d in detections if d.in_ego_lane]
        self.assertGreaterEqual(len(ego_cars), 1)
        self.assertIsNotNone(ego_cars[0].distance_m)
        self.assertGreater(ego_cars[0].distance_m, 5.0)
        self.assertLess(ego_cars[0].distance_m, 30.0)

    def test_empty_road_returns_no_ego_obstacles(self) -> None:
        frame = self.generator.render_frame(
            frame_index=0,
            lateral_shift_px=0.0,
            lead_car_distance_m=None,
        )
        lanes = self.lane_detector.detect(frame)
        detections = self.detector.detect(frame, lanes=lanes)

        ego_cars = [d for d in detections if d.in_ego_lane]
        self.assertEqual(len(ego_cars), 0)


if __name__ == "__main__":
    unittest.main()
