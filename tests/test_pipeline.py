import unittest
from pathlib import Path

from autopilot.cli import main as cli_main
from autopilot.config import load_config
from autopilot.pipeline import AutopilotPipeline
from autopilot.simulation.synthetic_road import SyntheticRoadGenerator


class TestPipeline(unittest.TestCase):
    def test_load_yaml_and_process_synthetic_frames(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "autopilot.yaml"
        cfg = load_config(cfg_path)
        cfg.object_detection.backend = "heuristic"

        pipeline = AutopilotPipeline(cfg)
        gen = SyntheticRoadGenerator(cfg.camera.width, cfg.camera.height)

        for idx in range(5):
            shift, lead_dist = gen.sequence_parameters(idx)
            frame = gen.render_frame(idx, lateral_shift_px=shift, lead_car_distance_m=lead_dist)
            telemetry = pipeline.process_frame(frame, ego_speed_mps=14.0, dt=0.05)

            self.assertEqual(telemetry.frame_index, idx)
            self.assertIsNotNone(telemetry.decision)
            self.assertIsNotNone(telemetry.command)
            self.assertIsNotNone(telemetry.annotated_frame)
            self.assertEqual(telemetry.annotated_frame.shape, frame.shape)

    def test_cli_synthetic_smoke(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "autopilot.yaml"
        exit_code = cli_main(
            [
                "--config",
                str(cfg_path),
                "--source",
                "synthetic",
                "--backend",
                "heuristic",
                "--frames",
                "10",
            ]
        )
        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
