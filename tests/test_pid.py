import unittest

from autopilot.config import PIDConfig
from autopilot.control.pid import PIDController


class TestPIDController(unittest.TestCase):
    def test_proportional_and_clamping(self) -> None:
        pid = PIDController(
            PIDConfig(kp=2.0, ki=0.0, kd=0.0, output_min=-1.0, output_max=1.0)
        )
        self.assertAlmostEqual(pid.update(0.25, dt=0.1), 0.5)
        self.assertAlmostEqual(pid.update(2.0, dt=0.1), 1.0)
        self.assertAlmostEqual(pid.update(-3.0, dt=0.1), -1.0)

    def test_integral_anti_windup_and_reset(self) -> None:
        pid = PIDController(
            PIDConfig(
                kp=0.0,
                ki=1.0,
                kd=0.0,
                output_min=-10.0,
                output_max=10.0,
                integral_limit=0.5,
            )
        )
        for _ in range(20):
            out = pid.update(1.0, dt=0.1)
        self.assertAlmostEqual(out, 0.5)

        pid.reset()
        self.assertAlmostEqual(pid.update(1.0, dt=0.1), 0.1)

    def test_invalid_dt_raises(self) -> None:
        pid = PIDController()
        with self.assertRaises(ValueError):
            pid.update(0.5, dt=0.0)


if __name__ == "__main__":
    unittest.main()
