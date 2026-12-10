"""Configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 360
    fps: int = 30
    source: str | int = "synthetic"


@dataclass
class LaneDetectionConfig:
    canny_low: int = 60
    canny_high: int = 160
    gaussian_kernel: int = 5
    roi_top_ratio: float = 0.56
    roi_bottom_ratio: float = 0.96
    hough_threshold: int = 25
    hough_min_line_length: int = 25
    hough_max_line_gap: int = 40
    min_slope: float = 0.45
    smoothing_alpha: float = 0.25


@dataclass
class ObjectDetectionConfig:
    backend: str = "auto"  # "auto" | "yolo" | "heuristic"
    model_path: str = "models/yolov8n.pt"
    confidence_threshold: float = 0.45
    target_classes: list[str] = field(
        default_factory=lambda: [
            "car",
            "truck",
            "bus",
            "motorcycle",
            "person",
            "bicycle",
            "stop sign",
            "traffic light",
        ]
    )
    focal_length_px: float = 520.0
    known_vehicle_width_m: float = 1.85


@dataclass
class PlanningConfig:
    target_cruise_speed_mps: float = 18.0
    safe_time_gap_s: float = 1.8
    min_follow_distance_m: float = 8.0
    aeb_distance_m: float = 6.0
    lane_width_m: float = 3.7


@dataclass
class PIDConfig:
    kp: float = 0.65
    ki: float = 0.02
    kd: float = 0.14
    output_min: float = -1.0
    output_max: float = 1.0
    integral_limit: float = 0.3


@dataclass
class ControlConfig:
    steering_pid: PIDConfig = field(default_factory=PIDConfig)
    speed_pid: PIDConfig = field(
        default_factory=lambda: PIDConfig(
            kp=0.35, ki=0.05, kd=0.04, output_min=-1.0, output_max=1.0, integral_limit=0.5
        )
    )
    max_steer_rate_per_s: float = 2.5


@dataclass
class HudConfig:
    show_window: bool = False
    save_output_path: str = ""
    draw_roi: bool = False


@dataclass
class AutopilotConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    lane_detection: LaneDetectionConfig = field(default_factory=LaneDetectionConfig)
    object_detection: ObjectDetectionConfig = field(default_factory=ObjectDetectionConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    hud: HudConfig = field(default_factory=HudConfig)


def _merge_dataclass(cls: type[Any], data: dict[str, Any] | None) -> Any:
    """Instantiate a dataclass from a partial dict, ignoring unknown keys safely."""
    if not data:
        return cls()
    valid_fields = cls.__dataclass_fields__.keys()
    kwargs = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> AutopilotConfig:
    """Load AutopilotConfig from a YAML file, or return defaults if path is None."""
    if path is None:
        return AutopilotConfig()

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    ctrl_raw = raw.get("control") or {}
    control_cfg = ControlConfig(
        steering_pid=_merge_dataclass(PIDConfig, ctrl_raw.get("steering_pid")),
        speed_pid=_merge_dataclass(PIDConfig, ctrl_raw.get("speed_pid"))
        if "speed_pid" in ctrl_raw
        else ControlConfig().speed_pid,
        max_steer_rate_per_s=float(ctrl_raw.get("max_steer_rate_per_s", 2.5)),
    )

    return AutopilotConfig(
        camera=_merge_dataclass(CameraConfig, raw.get("camera")),
        lane_detection=_merge_dataclass(LaneDetectionConfig, raw.get("lane_detection")),
        object_detection=_merge_dataclass(ObjectDetectionConfig, raw.get("object_detection")),
        planning=_merge_dataclass(PlanningConfig, raw.get("planning")),
        control=control_cfg,
        hud=_merge_dataclass(HudConfig, raw.get("hud")),
    )
