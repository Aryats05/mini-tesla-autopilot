"""Command-line entrypoint for Mini Tesla Autopilot."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2

from autopilot.config import AutopilotConfig, load_config
from autopilot.pipeline import AutopilotPipeline
from autopilot.simulation import SyntheticRoadGenerator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-autopilot",
        description="Run the Mini Tesla Autopilot pipeline on synthetic road, webcam, or video.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/autopilot.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help='Input source: "synthetic", webcam index (e.g. "0"), or video file path.',
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=120,
        help="Maximum frames to process (default: 120).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "yolo", "heuristic"],
        default=None,
        help="Override object detector backend.",
    )
    parser.add_argument(
        "--save-video",
        type=str,
        default="",
        help="Optional output video path (.mp4 or .avi) for annotated HUD frames.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live OpenCV HUD window (press 'q' to quit).",
    )
    return parser


def _resolve_config(args: argparse.Namespace) -> AutopilotConfig:
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path) if cfg_path.exists() else AutopilotConfig()
    if args.source is not None:
        cfg.camera.source = int(args.source) if args.source.isdigit() else args.source
    if args.backend is not None:
        cfg.object_detection.backend = args.backend
    if args.save_video:
        cfg.hud.save_output_path = args.save_video
    if args.show:
        cfg.hud.show_window = True
    return cfg


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = _resolve_config(args)
    pipeline = AutopilotPipeline(cfg)

    source = cfg.camera.source
    dt = 1.0 / max(cfg.camera.fps, 1)
    ego_speed = 14.0  # m/s initial speed for simulated kinematics

    writer: Optional[cv2.VideoWriter] = None
    cap: Optional[cv2.VideoCapture] = None
    synth: Optional[SyntheticRoadGenerator] = None

    if source == "synthetic":
        synth = SyntheticRoadGenerator(cfg.camera.width, cfg.camera.height)
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video/camera source: {source}")

    try:
        for idx in range(args.frames):
            if synth is not None:
                shift, lead_dist = synth.sequence_parameters(idx)
                frame = synth.render_frame(idx, lateral_shift_px=shift, lead_car_distance_m=lead_dist)
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.resize(frame, (cfg.camera.width, cfg.camera.height))

            telemetry = pipeline.process_frame(frame, ego_speed_mps=ego_speed, dt=dt, render_hud=True)
            assert telemetry.command is not None

            # Simple 1D longitudinal update for synthetic feedback
            accel = (telemetry.command.throttle * 3.5) - (telemetry.command.brake * 8.0)
            ego_speed = max(0.0, min(30.0, ego_speed + accel * dt))

            if cfg.hud.save_output_path and telemetry.annotated_frame is not None:
                if writer is None:
                    out_path = Path(cfg.hud.save_output_path)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(out_path),
                        fourcc,
                        cfg.camera.fps,
                        (cfg.camera.width, cfg.camera.height),
                    )
                writer.write(telemetry.annotated_frame)

            if cfg.hud.show_window and telemetry.annotated_frame is not None:
                cv2.imshow("Mini Tesla Autopilot", telemetry.annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if idx % 30 == 0 or idx == args.frames - 1:
                state = telemetry.decision.state.value if telemetry.decision else "N/A"
                print(
                    f"[frame {telemetry.frame_index:03d}] state={state:<9} "
                    f"speed={ego_speed:5.2f}m/s steer={telemetry.command.steering:+.2f} "
                    f"thr={telemetry.command.throttle:.2f} brk={telemetry.command.brake:.2f} "
                    f"objs={len(telemetry.detections)}"
                )
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if cfg.hud.show_window:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
