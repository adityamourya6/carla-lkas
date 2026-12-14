"""
perception/clrnet_adapter.py
=============================
Adapters that bridge lane_assist's detectors into LKAS's detector interface.

LKAS's run_carla_lkas.py expects detectors to expose:
    detector.process_frame(bgr)  ->  (annotated_bgr, cte_m, heading_rad)
    detector.DEBUG_STAGES        ->  list[str]
    detector.debug_stages        ->  dict[str, bgr]
    detector.read_controller_params()  ->  dict | None
    detector.save_config()
    detector.reset_defaults()

lane_assist's CLRNetDetector / LaneDetector expose a different surface
(detect() -> (left_fit, right_fit, warped); draw_lanes(); get_debug_view()).
These adapters translate.

NOTE: does NOT modify LKAS's pid_controller or anything affecting it.
      CTE is produced in meters using the same sign convention LKAS expects
      (positive = vehicle left of lane centre).
"""
import os
import sys
import math
import numpy as np
import cv2

# ── lane_assist import path ──────────────────────────────────────
_LA_ROOT = os.environ.get('LANE_ASSIST_ROOT', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'carla-lane-assist'))
if _LA_ROOT not in sys.path:
    sys.path.insert(0, _LA_ROOT)

try:
    from modules.detector import LaneDetector as _LA_CVLaneDetector
    from modules.geometry import (
        compute_lateral_error,
        compute_heading_error,
        get_lane_width,
    )
    from modules.alert import LaneDeviationAlert
    _LA_AVAILABLE = True
except Exception as _e:
    print(f"[clrnet_adapter] lane_assist modules unavailable: {_e}")
    _LA_AVAILABLE = False

try:
    from modules.clrnet_torch import CLRNetDetector as _LA_CLRNet
    _CLRNET_AVAILABLE = True
except Exception as _e:
    print(f"[clrnet_adapter] CLRNet unavailable: {_e}")
    _CLRNET_AVAILABLE = False


# ═════════════════════════════════════════════════════════════════
# Shared helpers
# ═════════════════════════════════════════════════════════════════

def _mk_blank_stages(keys, h, w):
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    return {k: blank.copy() for k in keys}


def _annotate(frame, cte_m, heading_rad, detector_label, extra=None):
    out = frame.copy()
    direction = "R" if cte_m > 0 else "L"
    cv2.putText(out, f"[{detector_label}]",
                (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 160), 2)
    cv2.putText(out, f"CTE: {abs(cte_m):.3f}m {direction}",
                (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(out, f"Hdg: {math.degrees(heading_rad):+.1f}deg",
                (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if extra:
        cv2.putText(out, extra, (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    return out


# ═════════════════════════════════════════════════════════════════
# CLRNet adapter
# ═════════════════════════════════════════════════════════════════

class CLRNetAdapter:
    """
    Wraps lane_assist's CLRNetDetector so it matches LKAS's detector API.

    CLRNet outputs quadratic fits in UNWARPED image space. CTE is computed
    via lane_assist.modules.geometry.compute_lateral_error which uses a
    dynamic lane-width metric conversion at y=92% of the frame. This
    produces CTE in metres compatible with LKAS's PIDController without
    touching its gains.
    """

    DEBUG_STAGES = [
        "0_raw_frame",
        "1_all_lanes",
        "2_anchors",
        "3_model_input",
        "4_stats",
        "A_final_overlay",
    ]

    LABEL = "CLRNet"

    def __init__(self,
                 img_width=1280,
                 img_height=720,
                 config_path=os.path.join(_LA_ROOT, 'CLRNet/configs/clrnet/clr_resnet18_culane.py'),
                 ckpt_path=os.path.join(_LA_ROOT, 'weights/culane_r18.pth'),
                 device='cuda',
                 noise_sigma=0.0,
                 brightness_var=0.0):
        if not _CLRNET_AVAILABLE:
            raise RuntimeError("CLRNet backend unavailable — install torch + CLRNet source.")
        self.width  = img_width
        self.height = img_height
        self.noise_sigma    = float(noise_sigma)
        self.brightness_var = float(brightness_var)
        self._last_inference_ms = 0.0

        self._inner = _LA_CLRNet(
            config_path=config_path,
            ckpt_path=ckpt_path,
            device=device,
            img_width=img_width,
            img_height=img_height,
            cam_mode='hood',
        )

        self.debug_stages = _mk_blank_stages(self.DEBUG_STAGES, img_height, img_width)

    # ── optional noise injection (used by NoisyCLRNetAdapter subclass) ──
    def _maybe_noise(self, frame):
        if self.noise_sigma <= 0 and self.brightness_var <= 0:
            return frame
        out = frame
        if self.noise_sigma > 0:
            noise = np.random.normal(0.0, self.noise_sigma, out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if self.brightness_var > 0:
            alpha = 1.0 + (np.random.random() - 0.5) * 0.2
            beta  = (np.random.random() - 0.5) * self.brightness_var
            out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
        return out

    def process_frame(self, frame_bgr):
        inp = self._maybe_noise(frame_bgr)
        h, w = inp.shape[:2]
        left_fit, right_fit, _warped = self._inner.detect(inp)

        # ── CTE + heading (meters / radians) ──
        cte_px, cte_m, _lx = compute_lateral_error(left_fit, right_fit, h, w)
        heading = compute_heading_error(left_fit, right_fit, h)
        if cte_m is None:
            cte_m = 0.0
        if heading is None:
            heading = 0.0

        # ── annotated overlay ──
        overlay = self._inner.draw_lanes(inp, left_fit, right_fit)
        annotated = _annotate(overlay, cte_m, heading, self.LABEL,
                              extra=f"{self._inner._last_n_lanes}L  {self._inner._last_inference_ms:.0f}ms")

        # ── populate debug stages from detector-native views ──
        self.debug_stages["0_raw_frame"] = inp
        for key, mode in [
            ("1_all_lanes",   self._inner.DEBUG_ALL_LANES),
            ("2_anchors",     self._inner.DEBUG_ANCHORS),
            ("3_model_input", self._inner.DEBUG_MODEL_INPUT),
            ("4_stats",       self._inner.DEBUG_STATS),
        ]:
            view = self._inner.get_debug_view(mode)
            if view is not None:
                if view.shape[:2] != (h, w):
                    view = cv2.resize(view, (w, h))
                self.debug_stages[key] = view
        self.debug_stages["A_final_overlay"] = annotated

        # expose lane width for LDW
        self._last_lane_width_px = get_lane_width(left_fit, right_fit, h) or 0.0

        self._last_inference_ms = self._inner._last_inference_ms
        return annotated, float(cte_m), float(heading)

    # ── LKAS compat shims ─────────────────────────────────────────
    def read_controller_params(self):
        return None   # CLRNet has no live tuner sliders

    def save_config(self):
        pass

    def reset_defaults(self):
        pass

    def get_debug_stage(self, name):
        return self.debug_stages.get(name,
               np.zeros((self.height, self.width, 3), dtype=np.uint8))

    def lane_width_px(self):
        return float(getattr(self, '_last_lane_width_px', 0.0))


class NoisyCLRNetAdapter(CLRNetAdapter):
    """CLRNet + Gaussian noise + random brightness/contrast per frame."""
    LABEL = "CLRNet-Noisy"

    def __init__(self, img_width=1280, img_height=720, **kw):
        super().__init__(img_width=img_width, img_height=img_height,
                         noise_sigma=kw.pop('noise_sigma', 15.0),
                         brightness_var=kw.pop('brightness_var', 30.0),
                         **kw)


# ═════════════════════════════════════════════════════════════════
# lane_assist classical-CV adapter
# ═════════════════════════════════════════════════════════════════

class LaneAssistCVAdapter:
    """
    Wraps lane_assist's modules.detector.LaneDetector.

    Uses the hood-cam ROI config (roi_config_hood.py). Produces CTE in
    metres via lane_assist.modules.geometry (dynamic lane-width scaling)
    so it's PID-compatible with LKAS gains.
    """

    DEBUG_STAGES = [
        "0_raw_frame",
        "1_color_mask",
        "2_warped",
        "3_histogram",
        "4_windows",
        "A_final_overlay",
    ]

    LABEL = "LaneAssist-CV"

    def __init__(self, img_width=1280, img_height=720, cam_mode='hood'):
        if not _LA_AVAILABLE:
            raise RuntimeError("lane_assist modules unavailable.")
        self.width  = img_width
        self.height = img_height
        # lane_assist's LaneDetector was tuned at 800x600; run it at its native
        # resolution and upscale the output to LKAS's 1280x720.
        self._native_w, self._native_h = 800, 600
        self._inner = _LA_CVLaneDetector(
            img_width=self._native_w,
            img_height=self._native_h,
            cam_mode=cam_mode,
        )
        self.debug_stages = _mk_blank_stages(self.DEBUG_STAGES, img_height, img_width)
        self._last_lane_width_px = 0.0

    def _to_native(self, frame):
        if frame.shape[1] == self._native_w and frame.shape[0] == self._native_h:
            return frame
        return cv2.resize(frame, (self._native_w, self._native_h))

    def _from_native(self, img):
        if img is None:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)
        if img.shape[1] == self.width and img.shape[0] == self.height:
            return img
        return cv2.resize(img, (self.width, self.height))

    def process_frame(self, frame_bgr):
        native = self._to_native(frame_bgr)
        left_fit, right_fit, _warped = self._inner.detect(native)

        fh, fw = self._native_h, self._native_w
        cte_px, cte_m, _lx = compute_lateral_error(left_fit, right_fit, fh, fw)
        heading = compute_heading_error(left_fit, right_fit, fh)
        if cte_m is None:
            cte_m = 0.0
        if heading is None:
            heading = 0.0

        overlay_small = self._inner.draw_lanes(native, left_fit, right_fit)
        annotated = _annotate(self._from_native(overlay_small), cte_m, heading, self.LABEL)

        # Pull native debug views and upscale
        self.debug_stages["0_raw_frame"]  = self._from_native(native)
        for key, mode in [
            ("1_color_mask", self._inner.DEBUG_COLOR_MASK),
            ("2_warped",     self._inner.DEBUG_WARPED),
            ("3_histogram",  self._inner.DEBUG_HISTOGRAM),
            ("4_windows",    self._inner.DEBUG_WINDOWS),
        ]:
            v = self._inner.get_debug_view(mode)
            if v is not None:
                self.debug_stages[key] = self._from_native(v)
        self.debug_stages["A_final_overlay"] = annotated

        self._last_lane_width_px = get_lane_width(left_fit, right_fit, fh) or 0.0

        return annotated, float(cte_m), float(heading)

    # LKAS compat shims
    def read_controller_params(self):
        return None

    def save_config(self):
        pass

    def reset_defaults(self):
        pass

    def get_debug_stage(self, name):
        return self.debug_stages.get(name,
               np.zeros((self.height, self.width, 3), dtype=np.uint8))

    def lane_width_px(self):
        # lane_assist detector measures at native 800-wide; scale to LKAS width
        if self._last_lane_width_px <= 0:
            return 0.0
        return float(self._last_lane_width_px * (self.width / self._native_w))
