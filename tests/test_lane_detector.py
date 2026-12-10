import unittest

import numpy as np

from autopilot.perception.lane_detector import LaneDetector
from autopilot.simulation.synthetic_road import SyntheticRoadGenerator


class TestLaneDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.generator = SyntheticRoadGenerator(width=640, height=360)
        self.detector = LaneDetector()

    def test_centered_synthetic_road_detects_both_lanes(self) -> None:
        frame = self.generator.render_frame(frame_index=0, lateral_shift_px=0.0)
        result = self.detector.detect(frame)

        self.assertIsNotNone(result.left_lane)
        self.assertIsNotNone(result.right_lane)
        self.assertEqual(result.confidence, 1.0)
        self.assertLess(abs(result.lateral_offset_norm), 0.12)

    def test_right_drift_produces_positive_lateral_offset(self) -> None:
        # Shifting lanes left simulates ego vehicle drifting right of lane center
        frame = self.generator.render_frame(frame_index=0, lateral_shift_px=45.0)
        result = self.detector.detect(frame)

        self.assertGreater(result.confidence, 0.5)
        self.assertGreater(result.lateral_offset_norm, 0.05)

    def test_blank_frame_returns_zero_confidence(self) -> None:
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        result = self.detector.detect(blank)

        self.assertIsNone(result.left_lane)
        self.assertIsNone(result.right_lane)
        self.assertEqual(result.confidence, 0.0)
        self.assertEqual(result.lateral_offset_norm, 0.0)


if __name__ == "__main__":
    unittest.main()
