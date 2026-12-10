"""Combined lateral steering and longitudinal throttle/brake controller."""

from __future__ import annotations

from autopilot.config import ControlConfig
from autopilot.control.pid import PIDController
from autopilot.types import BehaviorDecision, ControlCommand, DrivingState


class VehicleController:
    """Translates high-level BehaviorDecision into steering, throttle, and brake."""

    def __init__(self, config: ControlConfig | None = None) -> None:
        self.config = config or ControlConfig()
        self.steering_pid = PIDController(self.config.steering_pid)
        self.speed_pid = PIDController(self.config.speed_pid)
        self._prev_steering: float = 0.0

    def reset(self) -> None:
        """Reset PID controllers and steering rate limiter state."""
        self.steering_pid.reset()
        self.speed_pid.reset()
        self._prev_steering = 0.0

    def compute(
        self,
        decision: BehaviorDecision,
        current_speed_mps: float,
        dt: float,
    ) -> ControlCommand:
        """Compute bounded ControlCommand with steering rate limiting and AEB override."""
        if dt <= 0.0:
            raise ValueError("dt must be strictly positive.")

        raw_steer = self.steering_pid.update(decision.target_steer_error, dt)
        max_delta = self.config.max_steer_rate_per_s * dt
        steering = max(
            self._prev_steering - max_delta,
            min(self._prev_steering + max_delta, raw_steer),
        )
        steering = max(-1.0, min(1.0, steering))
        self._prev_steering = steering

        if decision.state == DrivingState.BRAKE_AEB:
            self.speed_pid.reset()
            return ControlCommand(steering=round(steering, 4), throttle=0.0, brake=1.0)

        speed_error = decision.target_speed_mps - current_speed_mps
        accel_cmd = self.speed_pid.update(speed_error, dt)

        if accel_cmd >= 0.0:
            throttle = min(1.0, accel_cmd)
            brake = 0.0
        else:
            throttle = 0.0
            brake = min(1.0, abs(accel_cmd))

        return ControlCommand(
            steering=round(steering, 4),
            throttle=round(throttle, 4),
            brake=round(brake, 4),
        )
