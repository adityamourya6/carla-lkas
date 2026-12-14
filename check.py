"""Check control limits and lane geometry without display or simulator."""
from pid_controller import PIDController
from lkas_perception.lane_detector import LaneDetector

det = LaneDetector.__new__(LaneDetector)
det.width, det.height = 1280, 720
for shift in (-70, 0, 70):
    pair = ([0, 0, 290 + shift], [0, 0, 990 + shift])
    assert det._sanity_check(*pair)
    cte, heading = det._cte_and_heading(*pair)
    assert abs(cte - shift * 3.7 / 700) < 1e-9 and heading == 0
assert not det._sanity_check(None, None)
assert not det._sanity_check([0, 0, 400], [0, 0, 450])

count = 0
for dt in (0.01, 0.033, 0.1):
    for speed in (0, 2, 10, 25):
        pid = PIDController()
        pid._dt = lambda: dt
        prev = 0
        for error in ([0, 2, -2, 0.01, 0.5, -0.5] * 40):
            value = pid.compute(error, speed)
            assert abs(value) <= pid.max_steer + 1e-9
            assert abs(value - prev) <= max(pid.max_rate * dt / .033, .005) + 1e-9
            count += 1
            prev = value
        pid.reset()
        assert pid.compute(0, speed) == 0
print(count, "PID updates passed")
