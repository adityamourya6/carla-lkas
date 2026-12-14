"""
perception/ldw.py
==================
Lane-Departure-Warning overlay, thin wrapper around
lane_assist.modules.alert.LaneDeviationAlert.

Each frame:
    severity = ldw.update(cte_m, lane_width_px, img_width)
    frame    = ldw.draw(frame, severity, cte_m)

Hysteresis + debounce live inside LaneDeviationAlert — we just feed it
and render. Toggle the whole overlay with the L key.
"""
import os
import sys

_LA_ROOT = os.environ.get('LANE_ASSIST_ROOT', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'carla-lane-assist'))
if _LA_ROOT not in sys.path:
    sys.path.insert(0, _LA_ROOT)

from modules.alert import LaneDeviationAlert


class LDW:
    def __init__(self):
        self._inner   = LaneDeviationAlert()
        self.enabled  = True
        self._last_severity = "NONE"
        self._last_cte_px   = 0.0
        self._last_lane_px  = 0.0

    def toggle(self):
        self.enabled = not self.enabled
        return self.enabled

    def update(self, cte_m, lane_width_px, img_width):
        """
        cte_m          : cross-track error in metres
        lane_width_px  : full lane width in pixels (0 → unknown, NONE reported)
        img_width      : frame width (used for meters↔pixel conversion)

        Returns severity string.
        """
        if not self.enabled or lane_width_px is None or lane_width_px <= 0:
            self._last_severity = "NONE"
            return "NONE"
        # cte_px is recovered from cte_m via the lane-width scale so the
        # alert's internal ratio matches lane_assist's geometry.
        cte_px = cte_m * (lane_width_px / 3.5) if lane_width_px > 0 else 0.0
        self._last_severity = self._inner.check(cte_px, lane_width_px)
        self._last_cte_px   = cte_px
        self._last_lane_px  = lane_width_px
        return self._last_severity

    def draw(self, frame, cte_m):
        if not self.enabled:
            return frame
        return self._inner.draw_alert(
            frame, self._last_severity, cte_m,
            lane_width_pixels=self._last_lane_px,
            cte_pixels=self._last_cte_px,
        )
