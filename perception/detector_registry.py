"""
perception/detector_registry.py
================================
Switchable detector catalogue — press V in run_carla_lkas_multi.py to cycle.

Order (cycles left→right, wraps):
    LKAS-CV           — perception.lane_detector (existing, unchanged)
    LaneAssist-CV     — modules.detector from carla-lane-assist
    CLRNet            — modules.clrnet_torch
    CLRNet-Noisy      — CLRNet + Gaussian noise + brightness jitter

The registry builds detectors lazily so failures (e.g. CLRNet weights
missing, CUDA unavailable) don't block the rest from working. Failed
entries are skipped on cycle, with a one-line reason logged.
"""
import os
import traceback
import numpy as np

from lkas_perception.lane_detector import LaneDetector as _LKASCV
from perception.clrnet_adapter import (
    CLRNetAdapter,
    NoisyCLRNetAdapter,
    LaneAssistCVAdapter,
)


class _LKASCVWrapper:
    """Thin label wrapper — LKAS-CV already matches the interface."""
    LABEL = "LKAS-CV"

    def __init__(self, img_width=1280, img_height=720):
        self._inner = _LKASCV(img_width=img_width, img_height=img_height)
        self.width  = img_width
        self.height = img_height
        # Proxy the important attributes so LKAS code that reads detector.X works.
        self.DEBUG_STAGES = self._inner.DEBUG_STAGES
        self._last_lane_width_px = 0.0

    @property
    def debug_stages(self):
        return self._inner.debug_stages

    def process_frame(self, frame):
        annotated, cte, heading = self._inner.process_frame(frame)
        # Cache lane width for LDW. Re-derive from the final ego lanes.
        try:
            lf = self._inner.kalman_left.x  if self._inner.kalman_left.initialized  else None
            rf = self._inner.kalman_right.x if self._inner.kalman_right.initialized else None
            if lf is not None and rf is not None:
                y = float(self._inner.height - 1)
                lx = float(lf[0]*y*y + lf[1]*y + lf[2])
                rx = float(rf[0]*y*y + rf[1]*y + rf[2])
                self._last_lane_width_px = abs(rx - lx)
            else:
                self._last_lane_width_px = 0.0
        except Exception:
            self._last_lane_width_px = 0.0
        return annotated, cte, heading

    def read_controller_params(self): return self._inner.read_controller_params()
    def save_config(self):            return self._inner.save_config()
    def reset_defaults(self):         return self._inner.reset_defaults()
    def get_debug_stage(self, name):  return self._inner.get_debug_stage(name)
    def lane_width_px(self):          return float(self._last_lane_width_px)


# ═════════════════════════════════════════════════════════════════
# Registry
# ═════════════════════════════════════════════════════════════════

# Factory list. Each entry is (label, builder). Builders are called with
# (img_width, img_height) — kept deferred so a missing dep in one builder
# doesn't crash the others.
_FACTORIES = [
    ("LKAS-CV",       lambda w, h: _LKASCVWrapper(w, h)),
    ("LaneAssist-CV", lambda w, h: LaneAssistCVAdapter(w, h, cam_mode='hood')),
    ("CLRNet",        lambda w, h: CLRNetAdapter(w, h)),
    ("CLRNet-Noisy",  lambda w, h: NoisyCLRNetAdapter(w, h)),
]


class DetectorRegistry:
    """
    Builds detectors on first request. Stores successfully-built instances
    for fast cycling. Failed builds are remembered so we don't retry every
    cycle press.
    """

    def __init__(self, img_width=1280, img_height=720, initial_label="LKAS-CV"):
        self.width  = img_width
        self.height = img_height
        self._built = {}         # label -> detector instance
        self._failed = {}        # label -> reason
        self._labels = [lbl for lbl, _ in _FACTORIES]
        self._builders = dict(_FACTORIES)

        # Build the initial detector eagerly (pre-flight check).
        self._idx = self._labels.index(initial_label) if initial_label in self._labels else 0
        self._ensure(self._labels[self._idx])
        if self._labels[self._idx] in self._failed:
            # fall back to LKAS-CV if the requested initial failed
            self._idx = 0
            self._ensure(self._labels[0])

    def _ensure(self, label):
        if label in self._built or label in self._failed:
            return
        try:
            self._built[label] = self._builders[label](self.width, self.height)
            print(f"[Registry] {label} ready.")
        except Exception as e:
            self._failed[label] = repr(e)
            print(f"[Registry] {label} unavailable: {e}")
            traceback.print_exc()

    def current(self):
        lbl = self._labels[self._idx]
        return self._built[lbl]

    def current_label(self):
        return self._labels[self._idx]

    def next(self):
        """Cycle to next available detector. Returns (old_label, new_label)."""
        return self._step(+1)

    def prev(self):
        return self._step(-1)

    def _step(self, direction):
        old = self.current_label()
        n = len(self._labels)
        for _ in range(n):
            self._idx = (self._idx + direction) % n
            lbl = self._labels[self._idx]
            self._ensure(lbl)
            if lbl in self._built:
                if lbl != old:
                    print(f"[Registry] detector: {old}  ->  {lbl}")
                return old, lbl
        # Nothing else is available — stay put.
        return old, old

    def all_labels(self):
        return list(self._labels)

    def is_available(self, label):
        self._ensure(label)
        return label in self._built
