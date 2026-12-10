# Mini Tesla Autopilot

A modular Python Autopilot prototype built with **OpenCV** lane detection, **YOLOv8 / heuristic** obstacle detection, an **ACC + AEB behavior planner**, **anti-windup PID controllers**, and a **Tesla-style HUD overlay**.

## Project Structure

```text
mini-tesla-autopilot/
├── configs/
│   └── autopilot.yaml               # Camera, CV, YOLO, planning, PID & HUD settings
├── models/                          # Drop YOLOv8 weights (e.g., yolov8n.pt) here
├── assets/                          # Sample driving videos
├── src/
│   └── autopilot/
│       ├── config.py                # Typed dataclasses + YAML loader
│       ├── types.py                 # Shared perception/planning/control structs
│       ├── pipeline.py              # End-to-end frame processing pipeline
│       ├── cli.py                   # CLI runner (`mini-autopilot`)
│       ├── perception/
│       │   ├── lane_detector.py     # HLS + Canny + ROI + Hough lane tracker
│       │   └── object_detector.py   # Ultralytics YOLO + offline heuristic fallback
│       ├── planning/
│       │   ├── path_planner.py      # Lateral lane-centering error computation
│       │   └── behavior_planner.py  # CRUISE / FOLLOW (ACC) / AEB_BRAKE state machine
│       ├── control/
│       │   ├── pid.py               # Anti-windup PID controller
│       │   └── vehicle_controller.py# Rate-limited steering + throttle/brake
│       ├── simulation/
│       │   └── synthetic_road.py    # Deterministic 2.5D highway generator
│       └── visualization/
│           └── hud.py               # HUD overlay (lane corridor, boxes, telemetry)
└── tests/
    ├── test_pid.py
    ├── test_lane_detector.py
    ├── test_object_detector.py
    ├── test_planner_and_control.py
    └── test_pipeline.py
```

## Quickstart

```bash
cd mini-tesla-autopilot
pip install -e .
```

Run the built-in synthetic highway simulation (no camera or external weights required):

```bash
python -m autopilot.cli --source synthetic --frames 90
```

Run on a dashcam video with YOLOv8 (place `yolov8n.pt` in `models/` and install `ultralytics` + `torch`):

```bash
python -m autopilot.cli --source assets/highway.mp4 --backend yolo --show
```

Save an annotated HUD video:

```bash
python -m autopilot.cli --source synthetic --frames 120 --save-video outputs/demo.mp4
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
