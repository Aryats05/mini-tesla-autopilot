"""Discrete PID controller with anti-windup integral clamping."""

from __future__ import annotations

from autopilot.config import PIDConfig


class PIDController:
    """Reusable PID controller with clamped output and anti-windup."""

    def __init__(self, config: PIDConfig | None = None) -> None:
        self.config = config or PIDConfig()
        self._integral: float = 0.0
        self._prev_error: float | None = None

    def reset(self) -> None:
        """Reset integral and derivative state."""
        self._integral = 0.0
        self._prev_error = None

    def update(self, error: float, dt: float) -> float:
        """Compute control signal given current error and elapsed time `dt` (seconds)."""
        if dt <= 0.0:
            raise ValueError("dt must be strictly positive.")

        self._integral += error * dt
        limit = abs(self.config.integral_limit)
        if limit > 0.0:
            self._integral = max(-limit, min(limit, self._integral))

        if self._prev_error is None:
            derivative = 0.0
        else:
            derivative = (error - self._prev_error) / dt
        self._prev_error = error

        raw = (
            self.config.kp * error
            + self.config.ki * self._integral
            + self.config.kd * derivative
        )
        return max(self.config.output_min, min(self.config.output_max, raw))
