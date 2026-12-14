"""
perception/lane_detector.py
============================
Industrial-grade lane detector with:
  1. HLS + Sobel thresholding
  2. Perspective warp (bird's eye view)
  3. Sliding window / search-around-poly lane finding
  4. Multi-lane detection with ego-lane locking (prevents adjacent lane hijack on turns)
  5. Optical flow Kalman  -- tracks lane feature point motion between frames
  6. Coefficient Kalman   -- smooths polynomial [a,b,c] over time
  7. Stanley heading-error output (in addition to CTE)
  8. Debug stage buffer   -- every intermediate image captured for the cyclic debug window
"""

import cv2
import numpy as np
import warnings
import json
import os
import math


# ─────────────────────────────────────────────────────────────
#  1. COEFFICIENT KALMAN  (original, unchanged)
# ─────────────────────────────────────────────────────────────

class CoefficientKalman:
    """Tracks polynomial coefficients [a, b, c] across frames."""

    def __init__(self, process_noise=0.1, meas_noise=50.0):
        self.x = np.zeros(3)
        self.P = np.eye(3) * 1000.0
        self.Q = np.eye(3) * process_noise
        self.R = np.eye(3) * meas_noise
        self.initialized = False

    def update(self, measurement):
        if measurement is None:
            self.P = self.P + self.Q
            return self.x.copy() if self.initialized else None
        if not self.initialized:
            self.x = np.array(measurement, dtype=float)
            self.P = np.eye(3)
            self.initialized = True
            return self.x.copy()
        x_pred = self.x.copy()
        P_pred = self.P + self.Q
        K = P_pred @ np.linalg.inv(P_pred + self.R)
        self.x = x_pred + K @ (np.array(measurement, dtype=float) - x_pred)
        self.P = (np.eye(3) - K) @ P_pred
        return self.x.copy()

    def reset(self):
        self.x = np.zeros(3)
        self.P = np.eye(3) * 1000.0
        self.initialized = False


# ─────────────────────────────────────────────────────────────
#  2. OPTICAL FLOW KALMAN
#     Tracks a set of feature points on the lane markings
#     between consecutive frames using Lucas-Kanade sparse
#     optical flow, then feeds the mean flow vector into a
#     second Kalman that estimates the lane's pixel-level
#     velocity [dx, dy].  This velocity is used to:
#       a) Predict where the lane will be before polyfit runs
#       b) Vote on whether a new polyfit is plausible
# ─────────────────────────────────────────────────────────────

class OpticalFlowKalman:
    """
    2-state Kalman filter on the mean optical flow vector [dx, dy]
    of tracked lane feature points.

    State:  [dx, dy]  -- mean pixel displacement per frame
    The filter smooths the raw LK flow measurement, providing a
    stable estimate of lane pixel velocity that can gate or
    weight the polynomial fitting step.
    """

    def __init__(self):
        # State: [dx, dy]
        self.x = np.zeros(2)
        self.P = np.eye(2) * 100.0
        self.Q = np.eye(2) * 1.0    # process noise -- flow can change moderately
        self.R = np.eye(2) * 5.0    # measurement noise
        self.initialized = False

        # LK optical flow parameters
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01)
        )
        self.feature_params = dict(
            maxCorners=80,
            qualityLevel=0.2,
            minDistance=10,
            blockSize=7
        )

        self.prev_gray = None
        self.prev_pts  = None   # tracked points from last frame

    def _update_kalman(self, measurement):
        """Standard 2-state Kalman update."""
        if not self.initialized:
            self.x = np.array(measurement, dtype=float).ravel()
            self.P = np.eye(2)
            self.initialized = True
            return self.x.copy()
        x_pred = self.x.ravel().copy()
        P_pred = self.P + self.Q
        K = P_pred @ np.linalg.inv(P_pred + self.R)
        self.x = (x_pred + K @ (np.array(measurement, dtype=float).ravel() - x_pred))
        self.P = (np.eye(2) - K) @ P_pred
        return self.x.ravel().copy()

    def process(self, binary_mask, gray_frame):
        """
        Given the current binary lane mask and grayscale frame:
          - detect or re-seed feature points on lane pixels
          - track them with LK optical flow from the previous frame
          - run Kalman update on the mean flow vector
          - return (flow_vector, debug_img)

        flow_vector: np.array([dx, dy]) -- smoothed mean displacement
        debug_img:   BGR visualisation of tracked points and flow arrows
        """
        h, w = gray_frame.shape
        debug = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)
        flow_vec = np.zeros(2)

        # ── seed new feature points from the lane mask ──────────
        # Re-seed every frame if we have fewer than 20 tracked pts
        if self.prev_pts is None or len(self.prev_pts) < 20:
            lane_pts = cv2.goodFeaturesToTrack(
                gray_frame,
                mask=np.uint8(binary_mask > 0) * 255,
                **self.feature_params
            )
            if lane_pts is not None:
                self.prev_pts = lane_pts
            self.prev_gray = gray_frame.copy()
            return flow_vec, debug

        # ── Lucas-Kanade tracking ────────────────────────────────
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray_frame,
            self.prev_pts, None,
            **self.lk_params
        )

        if next_pts is None or status is None:
            self.prev_pts = None
            self.prev_gray = gray_frame.copy()
            return flow_vec, debug

        good_old = self.prev_pts[status.ravel() == 1]
        good_new = next_pts[status.ravel() == 1]

        # ── compute mean flow ────────────────────────────────────
        if len(good_new) > 5:
            displacements = good_new - good_old
            raw_flow = np.mean(displacements, axis=0)  # [dx, dy]
            flow_vec = self._update_kalman(raw_flow)

            # draw tracked points and flow arrows on debug image
            for old_pt, new_pt in zip(good_old, good_new):
                a = tuple(old_pt.ravel().astype(int))
                b = tuple(new_pt.ravel().astype(int))
                cv2.line(debug, a, b, (200, 200, 200), 1)
                cv2.circle(debug, b, 3, (255, 255, 255), -1)

            # draw mean flow arrow at centre
            cx, cy = w // 2, h // 2
            fx = float(np.ravel(flow_vec)[0])
            fy = float(np.ravel(flow_vec)[1])
            ex = int(cx + fx * 10)
            ey = int(cy + fy * 10)
            cv2.arrowedLine(debug, (cx, cy), (ex, ey), (255, 255, 255), 2, tipLength=0.3)
            cv2.putText(debug, f"OF dx={fx:.1f} dy={fy:.1f}",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # ── update for next frame ────────────────────────────────
        # Re-seed from lane mask + surviving tracked pts
        lane_pts = cv2.goodFeaturesToTrack(
            gray_frame,
            mask=np.uint8(binary_mask > 0) * 255,
            **self.feature_params
        )
        if lane_pts is not None and len(good_new) > 0:
            # merge: keep surviving pts + new seeds, cap at 80
            merged = np.vstack([good_new.reshape(-1, 1, 2), lane_pts])
            self.prev_pts = merged[:80]
        elif lane_pts is not None:
            self.prev_pts = lane_pts
        else:
            self.prev_pts = good_new.reshape(-1, 1, 2) if len(good_new) > 0 else None

        self.prev_gray = gray_frame.copy()
        return flow_vec, debug

    def reset(self):
        self.prev_gray = None
        self.prev_pts  = None
        self.initialized = False


# ─────────────────────────────────────────────────────────────
#  3. EGO-LANE SELECTOR
#     After finding ALL lane candidates in the bird's eye
#     image, this class selects the one left and one right
#     lane that bracket the vehicle, rejects all others, and
#     uses an identity Kalman to lock onto the ego lanes
#     through turns so adjacent lanes cannot be adopted.
# ─────────────────────────────────────────────────────────────

class EgoLaneSelector:
    """
    Selects the ego left and right lane from multiple candidates.

    Strategy:
      - Evaluate each polynomial at y = image_height (bottom)
      - Left ego  = candidate whose x is the closest LEFT  of centre
      - Right ego = candidate whose x is the closest RIGHT of centre
      - A 2-state position Kalman per side remembers the expected
        x-position of each ego lane boundary so the selector stays
        consistent through curves and occlusion.
    """

    def __init__(self, img_width, img_height, lock_margin=150):
        self.width   = img_width
        self.height  = img_height
        self.centre  = img_width / 2.0
        # How far from the Kalman-predicted x we still accept a new lane
        self.lock_margin = lock_margin

        # Per-side scalar Kalman on the bottom-x of the ego lane
        self.kf_left  = self._make_scalar_kf()
        self.kf_right = self._make_scalar_kf()

    @staticmethod
    def _make_scalar_kf():
        return {"x": None, "P": 1000.0, "Q": 20.0, "R": 80.0}

    def _kf_update(self, kf, meas):
        if kf["x"] is None:
            kf["x"] = float(meas)
            kf["P"] = 1.0
            return kf["x"]
        P_pred = kf["P"] + kf["Q"]
        K = P_pred / (P_pred + kf["R"])
        kf["x"] = kf["x"] + K * (float(meas) - kf["x"])
        kf["P"] = (1.0 - K) * P_pred
        return kf["x"]

    def _kf_predict(self, kf):
        kf["P"] = kf["P"] + kf["Q"]
        return kf["x"]  # may be None

    def _eval_poly(self, fit, y):
        return fit[0] * y ** 2 + fit[1] * y + fit[2]

    def select(self, candidates):
        """
        candidates: list of np.array([a, b, c]) polynomials (at least 1)
        Returns (left_fit, right_fit) -- either may be None
        """
        y_eval = float(self.height - 1)

        # Evaluate all candidates at the bottom of the image
        xs = [(self._eval_poly(f, y_eval), f) for f in candidates]

        # Split into left-of-centre and right-of-centre
        left_candidates  = [(x, f) for x, f in xs if x < self.centre]
        right_candidates = [(x, f) for x, f in xs if x >= self.centre]

        left_fit  = None
        right_fit = None

        # ── left side ──────────────────────────────────────────
        pred_left = self._kf_predict(self.kf_left)
        if left_candidates:
            # choose the one whose x is closest to Kalman prediction
            # (or simply rightmost if no prior)
            if pred_left is not None:
                best = min(left_candidates,
                           key=lambda t: abs(t[0] - pred_left))
                if abs(best[0] - pred_left) < self.lock_margin:
                    left_fit = best[1]
                    self._kf_update(self.kf_left, best[0])
            else:
                # no prior -- take rightmost (closest to centre)
                best = max(left_candidates, key=lambda t: t[0])
                left_fit = best[1]
                self._kf_update(self.kf_left, best[0])

        # ── right side ─────────────────────────────────────────
        pred_right = self._kf_predict(self.kf_right)
        if right_candidates:
            if pred_right is not None:
                best = min(right_candidates,
                           key=lambda t: abs(t[0] - pred_right))
                if abs(best[0] - pred_right) < self.lock_margin:
                    right_fit = best[1]
                    self._kf_update(self.kf_right, best[0])
            else:
                best = min(right_candidates, key=lambda t: t[0])
                right_fit = best[1]
                self._kf_update(self.kf_right, best[0])

        return left_fit, right_fit

    def reset(self):
        self.kf_left  = self._make_scalar_kf()
        self.kf_right = self._make_scalar_kf()


# ─────────────────────────────────────────────────────────────
#  4. MAIN LANE DETECTOR
# ─────────────────────────────────────────────────────────────

class LaneDetector:

    # Names of all debug stages in display order
    DEBUG_STAGES = [
        "0_raw_frame",
        "1_gray",
        "2_l_brightness",
        "3_sobel_binary",
        "4_combined_binary",
        "5_warped_binary",
        "6_histogram_peaks",
        "7_sliding_windows",
        "8_optical_flow",
        "9_ego_lanes",
        "A_final_overlay",
    ]

    def __init__(self, img_width=1280, img_height=720):
        self.width  = img_width
        self.height = img_height

        # ── perspective transform ──────────────────────────────
        self.src_points = np.float32([
            (570, 390), (150, 720), (1130, 720), (710, 390)
        ])
        self.padding = int(0.25 * self.width)
        self.dst_points = np.float32([
            [self.padding, 0],
            [self.padding, self.height],
            [self.width - self.padding, self.height],
            [self.width - self.padding, 0]
        ])
        self.M     = cv2.getPerspectiveTransform(self.src_points, self.dst_points)
        self.M_inv = cv2.getPerspectiveTransform(self.dst_points, self.src_points)

        # ── tuner config ───────────────────────────────────────
        self.config_path = "tuner_config.json"
        self.default_cfg = {"sx_min": 20, "sx_max": 100, "l_min": 200, "l_max": 255, "roi_top_y": 400, "roi_top_left": 550, "roi_top_right": 730}
        self.cfg = self._load_config()
        self._build_trackbars()

        # ── sliding window params ──────────────────────────────
        self.n_windows = 9
        self.margin    = 100
        self.minpix    = 50

        # ── Kalman filters ─────────────────────────────────────
        self.kalman_left  = CoefficientKalman()   # poly coefficients
        self.kalman_right = CoefficientKalman()
        self.of_kalman    = OpticalFlowKalman()   # optical flow

        # ── ego-lane selector ──────────────────────────────────
        self.ego_selector = EgoLaneSelector(img_width, img_height)

        # ── state ──────────────────────────────────────────────
        self.is_dead_reckoning    = False
        self.dead_reckoning_count = 0

        # ── debug stage buffer ─────────────────────────────────
        blank = np.zeros((img_height, img_width, 3), dtype=np.uint8)
        self.debug_stages = {k: blank.copy() for k in self.DEBUG_STAGES}
        self._last_histogram_img = blank.copy()

    # ──────────────────────────────────────────────────────────
    #  Config helpers
    # ──────────────────────────────────────────────────────────

    def _load_config(self):
        if os.path.exists(self.config_path):
            with open(self.config_path) as f:
                return json.load(f)
        return self.default_cfg.copy()

    def _build_trackbars(self):
        try:
            cv2.namedWindow("Live Tuner", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Live Tuner", 520, 620)
            # ── Perception ──────────────────────────────────────
            cv2.createTrackbar("Sobel Min",    "Live Tuner", self.cfg.get("sx_min", 20),  255, lambda x: None)
            cv2.createTrackbar("Sobel Max",    "Live Tuner", self.cfg.get("sx_max", 100), 255, lambda x: None)
            cv2.createTrackbar("L-Bright Min", "Live Tuner", self.cfg.get("l_min",  200), 255, lambda x: None)
            cv2.createTrackbar("L-Bright Max", "Live Tuner", self.cfg.get("l_max",  255), 255, lambda x: None)
            cv2.createTrackbar("ROI Top Y",    "Live Tuner", self.cfg.get("roi_top_y",    400), self.height, lambda x: None)
            cv2.createTrackbar("ROI Top Left", "Live Tuner", self.cfg.get("roi_top_left", 550), self.width,  lambda x: None)
            cv2.createTrackbar("ROI Top Right","Live Tuner", self.cfg.get("roi_top_right",730), self.width,  lambda x: None)
            # ── PID Controller (x1000 integers, divide when reading) ─
            # Kp: 0.000 - 0.500  stored as 0-500
            cv2.createTrackbar("PID Kp x1000",      "Live Tuner", self.cfg.get("pid_kp",    80),  500, lambda x: None)
            # Ki: 0.0000 - 0.0100  stored as 0-100
            cv2.createTrackbar("PID Ki x10000",     "Live Tuner", self.cfg.get("pid_ki",    10),  100, lambda x: None)
            # Kd: 0.000 - 1.000  stored as 0-1000
            cv2.createTrackbar("PID Kd x1000",      "Live Tuner", self.cfg.get("pid_kd",   350), 1000, lambda x: None)
            # max_rate 0.01-0.15  stored as 1-15
            cv2.createTrackbar("PID rate x100",     "Live Tuner", self.cfg.get("pid_rate",   5),   15,  lambda x: None)
            # max_steer 0.1-1.0  stored as 10-100
            cv2.createTrackbar("PID maxSteer x100", "Live Tuner", self.cfg.get("pid_ms",    60),  100, lambda x: None)
            # ── Speed limit 1-120 km/h ──────────────────────────
            cv2.createTrackbar("Speed Limit km/h",  "Live Tuner", self.cfg.get("spd_limit", 10),  120, lambda x: None)
        except Exception:
            pass

    def save_config(self):
        try:
            self.cfg.update({
                "sx_min":        cv2.getTrackbarPos("Sobel Min",    "Live Tuner"),
                "sx_max":        cv2.getTrackbarPos("Sobel Max",    "Live Tuner"),
                "l_min":         cv2.getTrackbarPos("L-Bright Min", "Live Tuner"),
                "l_max":         cv2.getTrackbarPos("L-Bright Max", "Live Tuner"),
                "roi_top_y":     cv2.getTrackbarPos("ROI Top Y",    "Live Tuner"),
                "roi_top_left":  cv2.getTrackbarPos("ROI Top Left", "Live Tuner"),
                "roi_top_right": cv2.getTrackbarPos("ROI Top Right","Live Tuner"),
                "pid_kp":   cv2.getTrackbarPos("PID Kp x1000",      "Live Tuner"),
                "pid_ki":   cv2.getTrackbarPos("PID Ki x10000",     "Live Tuner"),
                "pid_kd":   cv2.getTrackbarPos("PID Kd x1000",      "Live Tuner"),
                "pid_rate": cv2.getTrackbarPos("PID rate x100",     "Live Tuner"),
                "pid_ms":   cv2.getTrackbarPos("PID maxSteer x100", "Live Tuner"),
                "spd_limit": cv2.getTrackbarPos("Speed Limit km/h",  "Live Tuner"),
            })
            with open(self.config_path, "w") as f:
                json.dump(self.cfg, f)
            print(f"[TUNER] Config saved to {self.config_path}")
        except Exception:
            pass

    def read_controller_params(self):
        """Called each frame by run_carla_lkas to live-tune the PID."""
        try:
            return {
                "kp":        max(cv2.getTrackbarPos("PID Kp x1000",      "Live Tuner") / 1000.0, 0.0),
                "ki":        max(cv2.getTrackbarPos("PID Ki x10000",     "Live Tuner") / 10000.0, 0.0),
                "kd":        max(cv2.getTrackbarPos("PID Kd x1000",      "Live Tuner") / 1000.0, 0.0),
                "max_rate":  max(cv2.getTrackbarPos("PID rate x100",     "Live Tuner") / 100.0, 0.005),
                "max_steer": max(cv2.getTrackbarPos("PID maxSteer x100", "Live Tuner") / 100.0, 0.1),
            }
        except Exception:
            return None

    def reset_defaults(self):
        try:
            cv2.setTrackbarPos("Sobel Min",    "Live Tuner", self.default_cfg["sx_min"])
            cv2.setTrackbarPos("Sobel Max",    "Live Tuner", self.default_cfg["sx_max"])
            cv2.setTrackbarPos("L-Bright Min", "Live Tuner", self.default_cfg["l_min"])
            cv2.setTrackbarPos("L-Bright Max", "Live Tuner", self.default_cfg["l_max"])
            cv2.setTrackbarPos("ROI Top Y",    "Live Tuner", self.default_cfg["roi_top_y"])
            cv2.setTrackbarPos("ROI Top Left", "Live Tuner", self.default_cfg["roi_top_left"])
            cv2.setTrackbarPos("ROI Top Right","Live Tuner", self.default_cfg["roi_top_right"])
        except Exception:
            pass

    def _get_thresholds(self):
        try:
            return (
                cv2.getTrackbarPos("Sobel Min",    "Live Tuner"),
                cv2.getTrackbarPos("Sobel Max",    "Live Tuner"),
                cv2.getTrackbarPos("L-Bright Min", "Live Tuner"),
                cv2.getTrackbarPos("L-Bright Max", "Live Tuner"),
            )
        except Exception:
            return (self.default_cfg["sx_min"], self.default_cfg["sx_max"],
                    self.default_cfg["l_min"],  self.default_cfg["l_max"])

    # ──────────────────────────────────────────────────────────
    #  Pipeline stages
    # ──────────────────────────────────────────────────────────

    def _apply_roi(self, binary):
        """Zero out everything outside the ROI trapezoid."""
        mask = np.zeros_like(binary)
        try:
            roi_top_y     = cv2.getTrackbarPos("ROI Top Y",    "Live Tuner")
            roi_top_left  = cv2.getTrackbarPos("ROI Top Left", "Live Tuner")
            roi_top_right = cv2.getTrackbarPos("ROI Top Right","Live Tuner")
        except Exception:
            roi_top_y     = self.default_cfg["roi_top_y"]
            roi_top_left  = self.default_cfg["roi_top_left"]
            roi_top_right = self.default_cfg["roi_top_right"]
        pts = np.array([[
            (roi_top_left,      roi_top_y),
            (roi_top_right,     roi_top_y),
            (self.width - 20,   self.height),
            (20,                self.height),
        ]], dtype=np.int32)
        cv2.fillPoly(mask, pts, 255)
        return cv2.bitwise_and(binary, mask)

    def _thresholding(self, img):
        sx_min, sx_max, l_min, l_max = self._get_thresholds()

        hls       = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
        l_channel = hls[:, :, 1]   # lightness -- CARLA white lines = high L, low S

        # ── Sobel X on L channel (catches lane edges) ─────────
        sobelx       = cv2.Sobel(l_channel, cv2.CV_64F, 1, 0, ksize=3)
        abs_sobelx   = np.absolute(sobelx)
        scaled_sobel = np.uint8(255 * abs_sobelx / (np.max(abs_sobelx) + 1e-6))
        sxbinary = np.zeros_like(scaled_sobel)
        sxbinary[(scaled_sobel >= sx_min) & (scaled_sobel <= sx_max)] = 1

        # ── L-channel brightness threshold (catches lane fill) ─
        l_binary = np.zeros_like(l_channel)
        l_binary[(l_channel >= l_min) & (l_channel <= l_max)] = 1

        # ── Combine then mask to ROI ───────────────────────────
        combined = np.zeros_like(sxbinary, dtype=np.uint8)
        combined[(l_binary == 1) | (sxbinary == 1)] = 255
        combined = self._apply_roi(combined)

        # debug images
        l_vis  = np.dstack([l_binary  * 255] * 3).astype(np.uint8)
        sx_vis = np.dstack([sxbinary  * 255] * 3).astype(np.uint8)
        return combined, l_vis, sx_vis

    def _warp(self, img):
        return cv2.warpPerspective(img, self.M, (self.width, self.height),
                                   flags=cv2.INTER_LINEAR)

    def _draw_histogram(self, binary_warped, peaks):
        """
        Renders the bottom-half column sum histogram as a plot,
        with vertical red lines at detected peaks.
        Returns a BGR image same size as the warped image.
        """
        h, w  = binary_warped.shape
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        bottom_half = binary_warped[h // 2:, :]
        hist = np.sum(bottom_half, axis=0).astype(np.float32)
        if hist.max() > 0:
            hist_norm = hist / hist.max()
        else:
            hist_norm = hist

        # Draw histogram bars (white)
        plot_h = h // 2         # histogram occupies bottom half of canvas
        y_base = h - 1
        for x in range(w):
            bar_h = int(hist_norm[x] * plot_h)
            if bar_h > 0:
                cv2.line(canvas, (x, y_base), (x, y_base - bar_h), (180, 180, 180), 1)

        # Draw midline
        cv2.line(canvas, (w//2, 0), (w//2, h), (60, 60, 60), 1)

        # Draw detected peaks (bright vertical lines + label)
        COLORS = [(255, 80, 80), (80, 80, 255), (80, 255, 80),
                  (255, 255, 80), (255, 80, 255), (80, 255, 255)]
        for i, px in enumerate(peaks):
            col = COLORS[i % len(COLORS)]
            cv2.line(canvas, (px, 0), (px, h), col, 2)
            cv2.putText(canvas, f"P{i}:{px}", (max(px-30, 0), 24 + i*20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

        cv2.putText(canvas, "Histogram + Peaks", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        return canvas

    def _find_all_lanes_sliding(self, binary_warped):
        """
        Find ALL lane candidates (not just left/right pair).
        Returns list of (fit, pixel_xs, pixel_ys) tuples.
        """
        bottom_half = binary_warped[self.height // 2:, :]
        histogram   = np.sum(bottom_half, axis=0)

        # Find multiple peaks using a simple local-max scan
        # Split image into vertical slices and pick best peak per slice
        n_slices   = 6
        slice_w    = self.width // n_slices
        peaks      = []
        for i in range(n_slices):
            seg = histogram[i * slice_w:(i + 1) * slice_w]
            if seg.max() > 500:
                peaks.append(np.argmax(seg) + i * slice_w)

        # Deduplicate peaks that are too close
        peaks = sorted(set(peaks))
        filtered_peaks = []
        for p in peaks:
            if not filtered_peaks or abs(p - filtered_peaks[-1]) > 80:
                filtered_peaks.append(p)

        nonzero  = binary_warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        window_height = self.height // self.n_windows
        out_img = np.dstack([binary_warped, binary_warped, binary_warped])

        candidates = []
        COLORS = [(255, 80, 80), (80, 80, 255), (80, 255, 80),
                  (255, 255, 80), (255, 80, 255), (80, 255, 255)]

        for peak_idx, x_current in enumerate(filtered_peaks):
            col = COLORS[peak_idx % len(COLORS)]
            lane_inds = []

            for window in range(self.n_windows):
                win_y_low  = self.height - (window + 1) * window_height
                win_y_high = self.height - window * window_height

                y_mask   = (nonzeroy >= win_y_low) & (nonzeroy < win_y_high)
                active_y = nonzeroy[y_mask]
                active_x = nonzerox[y_mask]

                good_inds = ((active_x >= x_current - self.margin) &
                             (active_x <  x_current + self.margin)).nonzero()[0]
                y_indices = y_mask.nonzero()[0]
                lane_inds.append(y_indices[good_inds])

                if len(good_inds) > self.minpix:
                    x_current = int(np.mean(active_x[good_inds]))

                # Draw window rect
                cv2.rectangle(out_img,
                               (x_current - self.margin, win_y_low),
                               (x_current + self.margin, win_y_high),
                               col, 2)

            if lane_inds:
                lane_inds = np.concatenate(lane_inds)
                xs = nonzerox[lane_inds]
                ys = nonzeroy[lane_inds]
                if len(np.unique(ys)) > 2:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", getattr(np, 'exceptions', np).RankWarning)
                        fit = np.polyfit(ys, xs, 2)
                    candidates.append((fit, xs, ys))
                    out_img[ys, xs] = col

        self._last_histogram_img = self._draw_histogram(binary_warped, filtered_peaks)
        return candidates, out_img

    def _search_around_poly(self, binary_warped, prev_fit):
        """Fast search within margin of a known polynomial."""
        margin   = 60
        nonzero  = binary_warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        poly_x = prev_fit[0]*nonzeroy**2 + prev_fit[1]*nonzeroy + prev_fit[2]
        inds   = ((nonzerox > poly_x - margin) & (nonzerox < poly_x + margin))
        xs, ys = nonzerox[inds], nonzeroy[inds]

        if len(np.unique(ys)) > 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", getattr(np, 'exceptions', np).RankWarning)
                return np.polyfit(ys, xs, 2), xs, ys
        return None, xs, ys

    def _sanity_check(self, left_fit, right_fit):
        if left_fit is None or right_fit is None:
            return False
        y_top, y_bot = 0, self.height - 1
        lxt = left_fit[0]*y_top**2  + left_fit[1]*y_top  + left_fit[2]
        rxt = right_fit[0]*y_top**2 + right_fit[1]*y_top + right_fit[2]
        lxb = left_fit[0]*y_bot**2  + left_fit[1]*y_bot  + left_fit[2]
        rxb = right_fit[0]*y_bot**2 + right_fit[1]*y_bot + right_fit[2]
        wt, wb = rxt - lxt, rxb - lxb
        if wt < 150 or wt > 1200: return False
        if wb < 150 or wb > 1200: return False
        if abs(wt - wb) > 400:    return False
        return True

    def _cte_and_heading(self, left_fit, right_fit):
        """
        Returns:
          cte           -- signed offset in metres (positive = right of centre)
          heading_error -- signed angle in radians (positive = lane curves right)
        """
        if left_fit is None or right_fit is None:
            return 0.0, 0.0

        xm_per_pix = 3.7 / 700.0
        y_eval     = float(self.height - 1)

        lx = left_fit[0]*y_eval**2  + left_fit[1]*y_eval  + left_fit[2]
        rx = right_fit[0]*y_eval**2 + right_fit[1]*y_eval + right_fit[2]
        lane_centre = (lx + rx) / 2.0
        car_centre  = self.width / 2.0
        # Positive offset means the lane centre lies right of the image centre.
        cte         = (lane_centre - car_centre) * xm_per_pix

        # heading: use averaged polynomial derivative at y_eval
        dl_dy = 2*left_fit[0]*y_eval  + left_fit[1]
        dr_dy = 2*right_fit[0]*y_eval + right_fit[1]
        mean_slope    = (dl_dy + dr_dy) / 2.0
        heading_error = math.atan(mean_slope)

        return cte, heading_error

    def _draw_lanes(self, img, binary_warped, left_fit, right_fit, cte, heading):
        if left_fit is None or right_fit is None:
            return img

        warp_zero  = np.zeros_like(binary_warped).astype(np.uint8)
        color_warp = np.dstack([warp_zero, warp_zero, warp_zero])

        ploty      = np.linspace(0, self.height - 1, self.height)
        left_fitx  = left_fit[0]*ploty**2  + left_fit[1]*ploty  + left_fit[2]
        right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]

        pts_left  = np.array([np.transpose(np.vstack([left_fitx,  ploty]))], dtype=np.int32)
        pts_right = np.array([np.transpose(np.vstack([right_fitx, ploty]))], dtype=np.int32)

        # Green lines only -- no fill
        GREEN = (0, 255, 0)
        cv2.polylines(color_warp, pts_left,  False, GREEN, 12)
        cv2.polylines(color_warp, pts_right, False, GREEN, 12)

        newwarp = cv2.warpPerspective(color_warp, self.M_inv, (self.width, self.height))
        result  = cv2.addWeighted(img, 1, newwarp, 1, 0)

        direction = "R" if cte > 0 else "L"
        cv2.putText(result, f"CTE: {abs(cte):.3f}m {direction}",
                    (30, 50),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(result, f"Heading err: {math.degrees(heading):.1f}deg",
                    (30, 90),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        if self.is_dead_reckoning:
            cv2.putText(result, "[KALMAN PREDICTING]",
                        (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180,180,180), 2)
        return result

    def _label(self, img, text):
        """Stamp a stage label on a debug image copy."""
        out = img.copy()
        if len(out.shape) == 2:
            out = np.dstack([out, out, out])
        cv2.putText(out, text, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return out

    # ──────────────────────────────────────────────────────────
    #  Main entry point
    # ──────────────────────────────────────────────────────────

    def process_frame(self, img_bgr):
        """
        Full pipeline.

        Returns:
          final_img     -- annotated BGR frame for main display
          cte           -- cross-track error in metres
          heading_error -- heading angle error in radians (for Stanley)
        """
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # ── Stage 0: raw (with ROI overlay) ──────────────────
        raw_vis = img_bgr.copy()
        try:
            roi_top_y     = cv2.getTrackbarPos("ROI Top Y",    "Live Tuner")
            roi_top_left  = cv2.getTrackbarPos("ROI Top Left", "Live Tuner")
            roi_top_right = cv2.getTrackbarPos("ROI Top Right","Live Tuner")
        except Exception:
            roi_top_y, roi_top_left, roi_top_right = (
                self.default_cfg["roi_top_y"], self.default_cfg["roi_top_left"], self.default_cfg["roi_top_right"])
        roi_pts = np.array([[(roi_top_left, roi_top_y), (roi_top_right, roi_top_y),
                              (self.width - 20, self.height), (20, self.height)]], dtype=np.int32)
        cv2.polylines(raw_vis, roi_pts, True, (0, 255, 255), 2)
        self.debug_stages["0_raw_frame"] = self._label(raw_vis, "0: Raw Frame  [cyan=ROI]")

        # ── Stage 1: grayscale ────────────────────────────────
        gray_vis = np.dstack([gray, gray, gray])
        self.debug_stages["1_gray"] = self._label(gray_vis, "1: Grayscale")

        # ── Stages 2,3,4: thresholding ───────────────────────
        combined_binary, s_vis, sx_vis = self._thresholding(img_bgr)
        self.debug_stages["2_l_brightness"]   = self._label(s_vis,  "2: L-Brightness")
        self.debug_stages["3_sobel_binary"]   = self._label(sx_vis, "3: Sobel X")
        comb_vis = np.dstack([combined_binary, combined_binary, combined_binary])
        self.debug_stages["4_combined_binary"] = self._label(comb_vis, "4: Combined Mask")

        # ── Stage 5: perspective warp ─────────────────────────
        binary_warped = self._warp(combined_binary)
        warp_vis = np.dstack([binary_warped, binary_warped, binary_warped])
        self.debug_stages["5_warped_binary"] = self._label(warp_vis, "5: Bird's Eye Warp")

        # ── Stage 6: optical flow Kalman ──────────────────────
        flow_vec, of_debug = self.of_kalman.process(binary_warped, gray)
        self.debug_stages["8_optical_flow"] = self._label(of_debug, "6: Optical Flow Kalman")

        # ── Stage 7: lane finding ─────────────────────────────
        use_fast_search = (self.kalman_left.initialized and
                           self.kalman_right.initialized and
                           not self.is_dead_reckoning)

        if use_fast_search:
            lfit_raw, _, _ = self._search_around_poly(binary_warped, self.kalman_left.x)
            rfit_raw, _, _ = self._search_around_poly(binary_warped, self.kalman_right.x)
            candidates_raw = [f for f in [lfit_raw, rfit_raw] if f is not None]
            # fallback to full sliding window if search-around yields nothing
            if len(candidates_raw) < 2:
                candidates_raw_list, windows_img = self._find_all_lanes_sliding(binary_warped)
                candidates_raw = [f for f, _, _ in candidates_raw_list]
            else:
                windows_img = np.dstack([binary_warped]*3)
        else:
            candidates_raw_list, windows_img = self._find_all_lanes_sliding(binary_warped)
            candidates_raw = [f for f, _, _ in candidates_raw_list]

        self.debug_stages["6_histogram_peaks"]  = self._label(self._last_histogram_img, "6: Histogram Peaks")
        self.debug_stages["7_sliding_windows"] = self._label(windows_img, "7: Sliding Windows")

        # ── Stage 8: ego-lane selection ───────────────────────
        if len(candidates_raw) >= 1:
            left_raw, right_raw = self.ego_selector.select(candidates_raw)
        else:
            left_raw, right_raw = None, None

        # draw ego lanes on a copy of the warped image
        ego_vis = np.dstack([binary_warped, binary_warped, binary_warped])
        ploty   = np.linspace(0, self.height - 1, self.height)
        for fit, color in [(left_raw, (255,255,255)), (right_raw, (200,200,200))]:
            if fit is not None:
                fx = fit[0]*ploty**2 + fit[1]*ploty + fit[2]
                pts = np.array([np.transpose(np.vstack([fx, ploty]))], dtype=np.int32)
                cv2.polylines(ego_vis, pts, False, color, 4)
        self.debug_stages["9_ego_lanes"] = self._label(ego_vis, "8: Ego Lane Selection")

        # ── Sanity check + Coefficient Kalman update ──────────
        is_sane = self._sanity_check(left_raw, right_raw)
        self.is_dead_reckoning = not is_sane

        if is_sane:
            final_left  = self.kalman_left.update(left_raw)
            final_right = self.kalman_right.update(right_raw)
            self.dead_reckoning_count = 0
        else:
            final_left  = self.kalman_left.update(None)
            final_right = self.kalman_right.update(None)
            self.dead_reckoning_count += 1
            if self.dead_reckoning_count > 15:
                self.kalman_left.reset()
                self.kalman_right.reset()
                self.ego_selector.reset()
                self.of_kalman.reset()
                self.dead_reckoning_count = 0

        # ── CTE + heading error ───────────────────────────────
        cte, heading_error = self._cte_and_heading(final_left, final_right)

        # ── Stage 9: final overlay ────────────────────────────
        final_img = self._draw_lanes(img_bgr.copy(), binary_warped,
                                     final_left, final_right, cte, heading_error)
        self.debug_stages["A_final_overlay"] = self._label(final_img, "9: Final Output")

        return final_img, cte, heading_error

    def get_debug_stage(self, stage_name):
        """Return the latest debug image for a given stage key."""
        return self.debug_stages.get(stage_name,
               np.zeros((self.height, self.width, 3), dtype=np.uint8))
