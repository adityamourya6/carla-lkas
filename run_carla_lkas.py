"""
run_carla_lkas.py  --  LKAS v2
================================
lane keeping assist system for CARLA.

Upgrades over v1:
  - Advanced PID with relay auto-tuner (replaces Stanley)
  - Multi-lane detection with ego-lane locking
  - Optical Flow Kalman between frames
  - Coefficient Kalman on polynomial coefficients (retained)
  - Cyclic debug window: press N/P or 0-9 to step through
    all 10 pipeline stages live

Controls:
    W / S / A / D       -- throttle / brake / steer (keyboard)
    SPACE               -- toggle LKAS on/off
    A                   -- start auto-tuner (keep LKAS on, hold speed ~40 km/h)
    C                   -- cancel auto-tuner
    R / F               -- reverse / drive gear
    V                   -- toggle video source: CARLA cam <-> USB webcam
    B                   -- cycle webcam device index (0, 1, 2, 3)
    N or ]              -- debug window: next stage
    P or [              -- debug window: previous stage
    0 - 9               -- debug window: jump to stage
    S (main window)     -- save tuner config
    T (main window)     -- reset tuner to defaults
    Q (main window)     -- quit
"""

import sys
import os

# ═══════════════════════════════════════════════════════════
#  BOOT GUARD
#  CARLA's .egg file scans and re-executes scripts it finds
#  on sys.path. This singleton lock prevents the double-boot.
# ═══════════════════════════════════════════════════════════
import tempfile as _tf
_LOCK_FILE = os.path.join(_tf.gettempdir(), "lkas_v2_running.lock")
if os.path.exists(_LOCK_FILE):
    # Second execution triggered by CARLA egg scan -- exit silently
    sys.exit(0)
# Create lock for the duration of this process
open(_LOCK_FILE, "w").write(str(os.getpid()))
import atexit as _atexit
_atexit.register(lambda: os.remove(_LOCK_FILE) if os.path.exists(_LOCK_FILE) else None)

print("--- BOOTING LKAS v2 ---")
import time
import math
import shutil as _shutil

# ── Project directory always first on path ────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
while _THIS_DIR in sys.path:
    sys.path.remove(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)

# ── Remove any half-loaded module entries ─────────────────────────────────────
for _key in list(sys.modules.keys()):
    if _key.startswith("lkas_perception") or _key in (
            "pid_controller", "debug_window", "stanley_controller"):
        del sys.modules[_key]

try:
    import carla
    import cv2
    import numpy as np
    import queue
    import pygame
    from lkas_perception.lane_detector import LaneDetector
    from pid_controller import PIDController
    from debug_window import DebugWindow
    from keymap import print_keymap, LKAS_KEYS
except Exception as e:
    print(f"\n[!!!] CRITICAL IMPORT ERROR: {e}")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────
#  Dual input controller (keyboard + steering wheel)
# ─────────────────────────────────────────────────────────────

class DualController:
    """
    Handles keyboard input always.
    If a steering wheel / joystick is also present, its axes SUPPLEMENT
    the keyboard -- whichever source produces the larger magnitude wins.
    """

    def __init__(self):
        pygame.init()
        pygame.joystick.init()

        self.js        = None
        self.use_wheel = False
        n = pygame.joystick.get_count()
        if n > 0:
            self.js = pygame.joystick.Joystick(0)
            self.js.init()
            print(f"\n[CONTROLS] Joystick/Wheel detected: {self.js.get_name()}")
            print(f"  Axes: {self.js.get_numaxes()}  Buttons: {self.js.get_numbuttons()}")
            print("  Press J in the main window to print live axis values.")
            print("  Keyboard ALWAYS works -- wheel supplements if axes match.")
            self.use_wheel = True
            # The window MUST be visible for Windows X-Input to stream data reliably
            pygame.display.set_caption("CARLA Hardware Input")
            pygame.display.set_mode((300, 100))
        else:
            print("\n[CONTROLS] No joystick detected. Keyboard only.")
            print(">>> Keep focus on the 'CARLA Keyboard Input' or CV window for keys <<<")
            pygame.display.set_caption("CARLA Keyboard Input")
            pygame.display.set_mode((300, 100))

        self.steer    = 0.0
        self.throttle = 0.0
        self.brake    = 0.0
        self.reverse  = False
        self.lkas_enabled     = False
        self.last_toggle_time = 0.0

        # Wheel axis mapping
        self.AXIS_STEER    = 0   # left/right axis
        self.AXIS_THROTTLE = 5   # right trigger / gas pedal
        self.AXIS_BRAKE    = 4   # left trigger  / brake pedal
        
        # --- HARDWARE TUNING PARAMETERS ---
        self.expo = 2.5
        self.sensitivity = 0.7
        self.invert_pedals = False 

    def _apply_expo(self, v):
        import math
        return math.copysign(abs(v)**self.expo, v)

    def print_axes(self):
        if not self.use_wheel:
            print("[CONTROLS] No joystick connected.")
            return
        vals = [round(self.js.get_axis(i), 3) for i in range(self.js.get_numaxes())]
        print(f"[JOYSTICK AXES] {vals}")
        print(f"  STEER    axis {self.AXIS_STEER}    = {vals[self.AXIS_STEER] if self.AXIS_STEER < len(vals) else 'N/A'}")
        print(f"  THROTTLE axis {self.AXIS_THROTTLE} = {vals[self.AXIS_THROTTLE] if self.AXIS_THROTTLE < len(vals) else 'N/A'}")
        print(f"  BRAKE    axis {self.AXIS_BRAKE}    = {vals[self.AXIS_BRAKE] if self.AXIS_BRAKE < len(vals) else 'N/A'}")

    def parse_events(self):
        # --- FLUSH QUEUE: Prevents the steering wheel from freezing ---
        pygame.event.pump()
        for event in pygame.event.get(): 
            pass
            
        keys = pygame.key.get_pressed()

        # ── Keyboard inputs ───────────────────────────────────────────────────
        k_throttle = 1.0 if keys[pygame.K_w] or keys[pygame.K_UP]   else 0.0
        k_brake    = 1.0 if keys[pygame.K_s] or keys[pygame.K_DOWN] else 0.0
        k_steer    = 0.0
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:  k_steer = -1.0
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]: k_steer =  1.0
        if keys[pygame.K_r]: self.reverse = True
        if keys[pygame.K_f]: self.reverse = False

        # Accumulate keyboard steer (smooth ramp)
        if k_steer != 0:
            self.steer += k_steer * 0.1
        else:
            self.steer *= 0.6
        self.steer    = max(min(self.steer, 1.0), -1.0)
        self.throttle = k_throttle
        self.brake    = k_brake

        # ── Wheel / joystick inputs (override keyboard if larger magnitude) ───
        if self.use_wheel:
            try:
                import numpy as np
                n_axes = self.js.get_numaxes()
                
                # --- EXPONENTIAL STEERING ---
                if self.AXIS_STEER < n_axes:
                    raw_steer = float(np.clip(self.js.get_axis(self.AXIS_STEER), -1.0, 1.0))
                    w_steer = float(np.clip(self._apply_expo(raw_steer) * self.sensitivity, -1.0, 1.0))
                    if abs(w_steer) > 0.01:
                        self.steer = w_steer

                # --- X-INPUT TRIGGER MAPPING ---
                if self.AXIS_THROTTLE < n_axes and self.AXIS_BRAKE < n_axes:
                    raw_gas = self.js.get_axis(self.AXIS_THROTTLE)
                    raw_brake = self.js.get_axis(self.AXIS_BRAKE)
                    
                    if not self.invert_pedals:
                        w_throttle = float(np.clip((raw_gas + 1.0) / 2.0, 0.0, 1.0))
                        w_brake = float(np.clip((raw_brake + 1.0) / 2.0, 0.0, 1.0))
                    else:
                        w_throttle = float(np.clip((1.0 - raw_gas) / 2.0, 0.0, 1.0))
                        w_brake = float(np.clip((1.0 - raw_brake) / 2.0, 0.0, 1.0))
                        
                    if w_throttle > 0.05: self.throttle = max(self.throttle, w_throttle)
                    if w_brake > 0.05: self.brake = max(self.brake, w_brake)

                n_buttons = self.js.get_numbuttons()
                if 3 < n_buttons and self.js.get_button(3): self.reverse = True
                if 2 < n_buttons and self.js.get_button(2): self.reverse = False
            except Exception:
                pass  # axis read failure -- keyboard still works

        # ── LKAS toggle with debounce ─────────────────────────────────────────
        current_time   = time.time()
        wheel_space    = (self.use_wheel and self.js is not None and
                          self.js.get_numbuttons() > 7 and self.js.get_button(7))
        toggle_pressed = keys[pygame.K_SPACE] or wheel_space
        if toggle_pressed and (current_time - self.last_toggle_time > 0.5):
            self.lkas_enabled     = not self.lkas_enabled
            self.last_toggle_time = current_time
            print(f"LKAS: {'ENGAGED' if self.lkas_enabled else 'DISENGAGED'}")

        return (self.throttle, self.steer, self.brake,
                self.reverse, self.lkas_enabled)


# ─────────────────────────────────────────────────────────────
#  Camera callback
# ─────────────────────────────────────────────────────────────

def process_camera_data(image, image_queue):
    array    = np.frombuffer(image.raw_data, dtype=np.uint8)
    array    = np.reshape(array, (image.height, image.width, 4))
    bgr      = array[:, :, :3].copy()
    if not image_queue.full():
        image_queue.put(bgr)


# ─────────────────────────────────────────────────────────────
#  Webcam source (external USB capture card / friend's webcam)
# ─────────────────────────────────────────────────────────────

class WebcamSource:
    """
    Reads frames from a USB webcam / capture card device.
    Resizes to match CARLA camera resolution (1280x720).
    Thread-safe: grabs in background to avoid blocking the main loop.
    """
    TARGET_W = 1280
    TARGET_H = 720

    def __init__(self, device_index=0):
        self.device_index = device_index
        self._cap         = None
        self._frame       = None
        self._ok          = False
        self._open()

    def _open(self):
        self._cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)  # CAP_DSHOW = faster on Windows
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.TARGET_W)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.TARGET_H)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # always get freshest frame
            self._ok = True
            print(f"[WEBCAM] Device {self.device_index} opened -- "
                  f"{int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                  f"{int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        else:
            self._ok = False
            print(f"[WEBCAM] WARNING: Could not open device {self.device_index}. "
                  f"Falling back to CARLA camera.")

    def get_frame(self):
        """Returns latest BGR frame resized to 1280x720, or None on failure."""
        if not self._ok or self._cap is None:
            return None
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None
        if frame.shape[1] != self.TARGET_W or frame.shape[0] != self.TARGET_H:
            frame = cv2.resize(frame, (self.TARGET_W, self.TARGET_H))
        return frame

    def next_device(self):
        """Try the next device index (cycle through 0-3)."""
        self.release()
        self.device_index = (self.device_index + 1) % 4
        self._open()

    def release(self):
        if self._cap:
            self._cap.release()
            self._cap = None
        self._ok = False

    @property
    def ok(self):
        return self._ok


# ─────────────────────────────────────────────────────────────
#  HUD helpers
# ─────────────────────────────────────────────────────────────

def _hud_panel(frame, x, y, w, h, alpha=0.82):
    """Draw a semi-transparent rounded dark panel."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x+w, y+h), (15, 15, 20), -1)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
    cv2.rectangle(frame, (x, y), (x+w, y+h), (60, 60, 80), 1)


def _draw_steering_wheel(frame, cx, cy, radius, steer, lkas_on):
    """Animated steering wheel: outer ring + spoke rotated by steer angle."""
    import math as _m
    CYAN   = (255, 200,  40)
    GREEN  = ( 40, 220,  80)
    WHITE  = (220, 220, 220)
    GREY   = ( 80,  80,  90)
    col    = GREEN if lkas_on else CYAN

    # Outer ring
    cv2.circle(frame, (cx, cy), radius,     GREY,  2)
    cv2.circle(frame, (cx, cy), radius - 6, (30, 30, 35), -1)
    cv2.circle(frame, (cx, cy), radius,     col,   2)

    # Spokes rotated by steer angle (steer in -1..1 maps to ±90 deg visual)
    angle_rad = steer * _m.pi / 2.0
    for base_a in [0, _m.pi*2/3, _m.pi*4/3]:
        a  = base_a + angle_rad
        x1 = int(cx + (radius - 8) * _m.cos(a))
        y1 = int(cy + (radius - 8) * _m.sin(a))
        x2 = int(cx + 8            * _m.cos(a + _m.pi))
        y2 = int(cy + 8            * _m.sin(a + _m.pi))
        cv2.line(frame, (x1, y1), (x2, y2), col, 2)

    # Centre hub
    cv2.circle(frame, (cx, cy), 7, col, -1)

    # Steer value text below wheel
    cv2.putText(frame, f"{steer:+.2f}",
                (cx - 22, cy + radius + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)


def _draw_speed_arc(frame, cx, cy, radius, speed_kmh, limit_kmh):
    """Semi-circular speed gauge, red zone above limit."""
    import math as _m
    START_A =  _m.pi * 0.75   # 135 deg
    END_A   =  _m.pi * 2.25   # 405 deg  (270 deg sweep)
    MAX_SPD = max(limit_kmh * 1.5, 40.0)

    # Background arc
    for deg in range(135, 406):
        a  = _m.radians(deg)
        x  = int(cx + radius * _m.cos(a))
        y  = int(cy + radius * _m.sin(a))
        frac = (deg - 135) / 270.0
        spd  = frac * MAX_SPD
        col  = (0, 60, 140) if spd <= limit_kmh else (0, 30, 120)
        cv2.circle(frame, (x, y), 2, col, -1)

    # Filled arc up to current speed
    fill_deg = int(135 + 270 * min(speed_kmh / MAX_SPD, 1.0))
    for deg in range(135, fill_deg + 1):
        a   = _m.radians(deg)
        x   = int(cx + radius * _m.cos(a))
        y   = int(cy + radius * _m.sin(a))
        frac = (deg - 135) / 270.0
        spd  = frac * MAX_SPD
        if spd <= limit_kmh:
            col = (50, 220, 80)    # green
        else:
            col = (30, 60, 255)    # red -- over limit
        cv2.circle(frame, (x, y), 3, col, -1)

    # Speed limit tick mark
    lim_deg = int(135 + 270 * min(limit_kmh / MAX_SPD, 1.0))
    a_lim   = _m.radians(lim_deg)
    lx1 = int(cx + (radius - 8) * _m.cos(a_lim))
    ly1 = int(cy + (radius - 8) * _m.sin(a_lim))
    lx2 = int(cx + (radius + 8) * _m.cos(a_lim))
    ly2 = int(cy + (radius + 8) * _m.sin(a_lim))
    cv2.line(frame, (lx1, ly1), (lx2, ly2), (0, 100, 255), 2)

    # Centre readout
    cv2.putText(frame, f"{speed_kmh:.0f}",
                (cx - 20, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2)
    cv2.putText(frame, "km/h",
                (cx - 18, cy + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (160, 160, 160), 1)
    cv2.putText(frame, f"LIM {limit_kmh:.0f}",
                (cx - 20, cy + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (0, 140, 255), 1)


def _draw_cte_bar(frame, x, y, bar_h, cte, max_cte=1.0):
    """Vertical CTE bar: centre = zero, left = car right of lane, right = left."""
    bar_w  = 14
    mid_y  = y + bar_h // 2
    # Background
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (40, 40, 50), -1)
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (70, 70, 90), 1)
    # Centre line
    cv2.line(frame, (x, mid_y), (x + bar_w, mid_y), (100, 100, 120), 1)
    # Fill
    fill_frac = max(min(cte / max_cte, 1.0), -1.0)
    fill_px   = int(abs(fill_frac) * (bar_h // 2))
    col = (50, 220, 80) if abs(cte) < 0.15 else (30, 180, 255) if abs(cte) < 0.4 else (30, 60, 255)
    if fill_frac >= 0:
        cv2.rectangle(frame, (x, mid_y), (x + bar_w, mid_y + fill_px), col, -1)
    else:
        cv2.rectangle(frame, (x, mid_y - fill_px), (x + bar_w, mid_y), col, -1)
    cv2.putText(frame, f"{cte:+.2f}m",
                (x - 4, y + bar_h + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
    cv2.putText(frame, "CTE",
                (x, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)


def draw_hud(frame, speed_kmh, cte, heading_deg, steer_cmd,
             lkas_on, stage_name, diag, autotune_status="",
             limit_kmh=10.0, video_source="CARLA CAM"):
    import math as _m
    h, w   = frame.shape[:2]
    FONT   = cv2.FONT_HERSHEY_SIMPLEX
    FONTS  = cv2.FONT_HERSHEY_SIMPLEX
    WHITE  = (230, 230, 230)
    GREEN  = ( 40, 220,  80)
    CYAN   = (255, 200,  40)
    DIM    = (130, 130, 140)
    RED    = ( 40,  60, 230)

    # ── MODE BADGE  (top-left) ───────────────────────────────────────────────
    _hud_panel(frame, 8, 8, 170, 44)
    mode_text  = "LKAS  ON" if lkas_on else "MANUAL"
    mode_col   = GREEN if lkas_on else CYAN
    cv2.putText(frame, mode_text, (18, 42), FONT, 1.05, mode_col, 2)

    # ── VIDEO SOURCE BADGE  (top-right) ──────────────────────────────────────
    src_col = (0, 220, 255) if "WEBCAM" in video_source else (160, 160, 160)
    src_w   = 200
    _hud_panel(frame, w - src_w - 8, 8, src_w, 30)
    cv2.putText(frame, f"SRC: {video_source}",
                (w - src_w, 28), FONT, 0.45, src_col, 1)

    # ── STEERING WHEEL  (top-left panel) ────────────────────────────────────
    sw_panel_x, sw_panel_y = 8, 58
    _hud_panel(frame, sw_panel_x, sw_panel_y, 170, 140)
    _draw_steering_wheel(frame, sw_panel_x + 85, sw_panel_y + 65, 48, steer_cmd, lkas_on)

    # ── SPEED GAUGE  (below steering wheel) ─────────────────────────────────
    sg_panel_x, sg_panel_y = 8, 204
    _hud_panel(frame, sg_panel_x, sg_panel_y, 170, 140)
    _draw_speed_arc(frame, sg_panel_x + 85, sg_panel_y + 72, 52, speed_kmh, limit_kmh)

    # ── CTE BAR  (right of speed gauge) ─────────────────────────────────────
    cte_x, cte_y = 186, 58
    _hud_panel(frame, cte_x, cte_y, 36, 286)
    _draw_cte_bar(frame, cte_x + 11, cte_y + 20, 236, cte, max_cte=1.0)

    # ── TELEMETRY PANEL  (right of CTE bar) ─────────────────────────────────
    tel_x, tel_y, tel_w, tel_h = 230, 58, 310, 122
    _hud_panel(frame, tel_x, tel_y, tel_w, tel_h)

    def row(label, value, vy, vcol=WHITE):
        cv2.putText(frame, label, (tel_x + 10, vy),       FONT, 0.48, DIM,  1)
        cv2.putText(frame, value, (tel_x + 108, vy),      FONT, 0.48, vcol, 1)

    row("HEADING",  f"{heading_deg:+.1f} deg",  tel_y + 26)
    steer_pct = steer_cmd * 100.0
    steer_col = GREEN if abs(steer_cmd) < 0.15 else CYAN if abs(steer_cmd) < 0.45 else (30, 60, 255)
    row("STEER",    f"{steer_pct:+.1f} %",      tel_y + 50,  steer_col)
    row("SPEED",    f"{speed_kmh:.1f} km/h",    tel_y + 74,
        GREEN if speed_kmh < limit_kmh * 0.9 else CYAN if speed_kmh < limit_kmh else (30,60,255))
    row("LIM",      f"{limit_kmh:.0f} km/h",    tel_y + 98,  DIM)

    # ── PID DIAGNOSTICS PANEL ────────────────────────────────────────────────
    diag_x, diag_y, diag_w, diag_h = 230, 186, 310, 158
    _hud_panel(frame, diag_x, diag_y, diag_w, diag_h)
    cv2.putText(frame, "PID CONTROLLER", (diag_x + 10, diag_y + 20), FONT, 0.42, DIM, 1)

    parts = diag.split(" | ")
    gains_part = parts[0] if len(parts) > 0 else ""
    pid_part   = parts[1] if len(parts) > 1 else ""
    out_part   = parts[2] if len(parts) > 2 else ""

    # Parse gains into individual items for coloured display
    for gi, token in enumerate(gains_part.split()):
        if "=" in token:
            k, v = token.split("=", 1)
            gx = diag_x + 10 + (gi % 3) * 100
            gy = diag_y + 40 + (gi // 3) * 18
            cv2.putText(frame, k,  (gx,      gy), FONT, 0.38, DIM,   1)
            cv2.putText(frame, v,  (gx + 28, gy), FONT, 0.38, WHITE, 1)

    # P / I / D values with colour coding
    for pi, token in enumerate(pid_part.split()):
        if "=" in token:
            k, v = token.split("=", 1)
            px = diag_x + 10 + pi * 90
            py = diag_y + 90
            fval = float(v) if v.lstrip("+-").replace(".","").isdigit() else 0.0
            vc = GREEN if abs(fval) < 0.05 else CYAN if abs(fval) < 0.2 else (30, 60, 255)
            cv2.putText(frame, k,  (px,      py), FONT, 0.38, DIM, 1)
            cv2.putText(frame, v,  (px + 18, py), FONT, 0.38, vc,  1)

    if out_part:
        cv2.putText(frame, out_part.strip(), (diag_x + 10, diag_y + 114),
                    FONT, 0.40, WHITE, 1)

    # ── AUTOTUNE STATUS ──────────────────────────────────────────────────────
    if autotune_status:
        at_y   = diag_y + diag_h - 26
        at_col = (0, 220, 255) if "DONE" not in autotune_status else GREEN
        # Truncate if too long
        at_str = autotune_status[:60] + ("..." if len(autotune_status) > 60 else "")
        cv2.putText(frame, at_str, (diag_x + 10, at_y), FONT, 0.38, at_col, 1)

    # ── DEBUG STAGE  (bottom-left strip) ────────────────────────────────────
    _hud_panel(frame, 8, h - 50, w - 16, 42)
    cv2.putText(frame, f"STAGE: {stage_name}",
                (18, h - 28), FONT, 0.42, DIM, 1)
    cv2.putText(frame, "SPACE=LKAS  V=cam  A=tune  N/P=debug  S=save  H=keys  Q=quit",
                (w // 2 - 240, h - 28), FONT, 0.38, DIM, 1)

    return frame


# ─────────────────────────────────────────────────────────────
#  Keybinding overlay
# ─────────────────────────────────────────────────────────────

def _draw_key_overlay(frame, keys):
    """
    Draws a semi-transparent keybinding reference panel on the right
    side of the frame. Groups keys by category with colour coding.
    """
    import math as _m
    h, w   = frame.shape[:2]
    FONT   = cv2.FONT_HERSHEY_SIMPLEX
    panel_w = 310
    line_h  = 18
    padding = 10

    # Group by category
    from collections import OrderedDict
    groups = OrderedDict()
    for key, desc, cat in keys:
        groups.setdefault(cat, []).append((key, desc))

    # Calculate panel height
    total_lines = sum(1 + len(v) for v in groups.values()) + 2
    panel_h = total_lines * line_h + padding * 2

    # Draw panel background
    px = w - panel_w - 8
    py = 44
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (10, 10, 15), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (px, py), (px + panel_w, py + panel_h), (60, 60, 80), 1)

    # Title
    cv2.putText(frame, "KEYBINDINGS  (H to hide)",
                (px + padding, py + padding + line_h),
                FONT, 0.42, (180, 180, 180), 1)

    CAT_COLS = {
        "LKAS":   (40,  220,  80),
        "DRIVE":  (100, 160, 255),
        "VIDEO":  (0,   220, 255),
        "TUNE":   (40,  200, 255),
        "DEBUG":  (200, 120, 255),
        "SYS":    (60,   80, 230),
    }

    y = py + padding + line_h * 2 + 4
    for cat, entries in groups.items():
        col = CAT_COLS.get(cat, (160, 160, 160))
        # Category header
        cv2.putText(frame, cat,
                    (px + padding, y),
                    FONT, 0.38, col, 1)
        y += line_h
        for key, desc in entries:
            cv2.putText(frame, f"{key:<12}",
                        (px + padding + 8, y),
                        FONT, 0.36, (220, 220, 220), 1)
            cv2.putText(frame, desc,
                        (px + padding + 100, y),
                        FONT, 0.34, (130, 130, 140), 1)
            y += line_h

    return frame


# ─────────────────────────────────────────────────────────────
#  Autotune trackbar sync helper
# ─────────────────────────────────────────────────────────────

def _sync_trackbars(detector, kp, ki, kd):
    """Push auto-tuned gains back into the Live Tuner sliders."""
    try:
        cv2.setTrackbarPos("PID Kp x1000",  "Live Tuner", int(kp  * 1000))
        cv2.setTrackbarPos("PID Ki x10000", "Live Tuner", int(ki  * 10000))
        cv2.setTrackbarPos("PID Kd x1000",  "Live Tuner", int(kd  * 1000))
        print(f"[AUTOTUNE] Trackbars updated: Kp={kp:.4f} Ki={ki:.4f} Kd={kd:.4f}")
        print("[AUTOTUNE] Press S in main window to save to tuner_config.json")
    except Exception as e:
        print(f"[AUTOTUNE] Could not sync trackbars: {e}")


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

def main():
    detector       = LaneDetector()
    input_handler  = DualController()
    pid            = PIDController(kp=0.08, ki=0.001, kd=0.35, max_steer=0.6, max_rate=0.05)
    debug_win      = DebugWindow(LaneDetector.DEBUG_STAGES)

    # ── Video source state ────────────────────────────────────────────────────
    webcam         = WebcamSource(device_index=0)
    use_webcam     = False   # start with CARLA camera; press V to switch
    show_keys      = False   # H toggles keybinding overlay on the video window

    actor_list  = []
    image_queue = queue.Queue(maxsize=2)

    try:
        client = carla.Client('localhost', 2000)
        client.set_timeout(15.0)

        world_map_name = client.get_world().get_map().name
        if 'Town04' not in world_map_name:
            world = client.load_world('Town04')
        else:
            world = client.get_world()

        bp_lib     = world.get_blueprint_library()
        vehicle_bp = bp_lib.filter('vehicle.tesla.model3')[0]
        spawn_pts  = world.get_map().get_spawn_points()
        spawn_pt   = spawn_pts[10] if len(spawn_pts) > 10 else spawn_pts[0]
        vehicle    = world.spawn_actor(vehicle_bp, spawn_pt)
        actor_list.append(vehicle)
        vehicle.set_autopilot(False)

        cam_bp = bp_lib.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', '1280')
        cam_bp.set_attribute('image_size_y', '720')
        cam_bp.set_attribute('fov',          '90')
        cam_tf  = carla.Transform(
            carla.Location(x=1.5, z=2.4),
            carla.Rotation(pitch=-5.0)
        )
        camera = world.spawn_actor(cam_bp, cam_tf, attach_to=vehicle)
        actor_list.append(camera)
        camera.listen(lambda img: process_camera_data(img, image_queue))

        print_keymap(LKAS_KEYS, "LKAS v2  --  KEYBINDINGS  (press H in window to toggle overlay)")

        # ── Main Window Setup ──────────────────────────────────────────────────
        WIN_NAME = "CARLA LKAS v2"
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
        is_fullscreen = False

        while True:
            # ── Frame acquisition: webcam or CARLA camera ─────────
            if use_webcam:
                frame = webcam.get_frame()
                if frame is None:
                    # Webcam failed mid-session -- fall back to CARLA
                    print("[WEBCAM] Frame grab failed -- switching back to CARLA camera.")
                    use_webcam = False
                    continue
                # Drain CARLA queue so it doesn't grow stale
                while not image_queue.empty():
                    image_queue.get_nowait()
            else:
                if image_queue.empty():
                    time.sleep(0.001)
                    continue
                frame = image_queue.get()

            # ── inputs ──────────────────────────────────────────
            prev_lkas = input_handler.lkas_enabled
            (man_throttle, man_steer, man_brake,
             reverse_gear, lkas_on) = input_handler.parse_events()
            # Reset controller state when LKAS is turned on
            if lkas_on and not prev_lkas:
                pid.reset()

            vel       = vehicle.get_velocity()
            speed_ms  = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
            speed_kmh = speed_ms * 3.6

            # ── perception ──────────────────────────────────────
            processed_frame, cte, heading_error = detector.process_frame(frame)

            # ── Live controller tuning from trackbar window ──────
            ctrl_params = detector.read_controller_params()
            if ctrl_params:
                pid.tune(**ctrl_params)

            # ── PID steering ─────────────────────────────────────
            # Always compute so the tuner observes CTE in both manual and LKAS mode
            pid_steer   = pid.compute(cte, speed_ms)
            final_steer = pid_steer if lkas_on else man_steer

            # ── apply control ────────────────────────────────────
            ctrl          = carla.VehicleControl()
            # ── Speed limiter: read from Live Tuner trackbar ─────
            try:
                SPEED_LIMIT_KMH = max(cv2.getTrackbarPos("Speed Limit km/h", "Live Tuner"), 1)
            except Exception:
                SPEED_LIMIT_KMH = 10
            if speed_kmh >= SPEED_LIMIT_KMH:
                limited_throttle = 0.0
                limited_brake    = max(float(man_brake), 0.3 if speed_kmh > SPEED_LIMIT_KMH + 1.0 else 0.0)
            else:
                limited_throttle = float(man_throttle)
                limited_brake    = float(man_brake)

            ctrl.throttle = limited_throttle
            ctrl.brake    = limited_brake
            ctrl.steer    = float(final_steer)
            ctrl.reverse  = reverse_gear
            vehicle.apply_control(ctrl)

            # ── main display ─────────────────────────────────────
            processed_frame = draw_hud(
                processed_frame,
                speed_kmh,
                cte,
                math.degrees(heading_error),
                final_steer,
                lkas_on,
                debug_win.current_stage_name(),
                pid.diagnostics(),
                autotune_status = pid.autotune_status(),
                limit_kmh       = SPEED_LIMIT_KMH,
                video_source    = f"WEBCAM [{webcam.device_index}]" if use_webcam else "CARLA CAM",
            )
            if show_keys:
                processed_frame = _draw_key_overlay(processed_frame, LKAS_KEYS)
            # cv2.imshow("CARLA LKAS v2", processed_frame)
            cv2.imshow(WIN_NAME, processed_frame)

            # ── debug window ─────────────────────────────────────
            debug_win.show(detector.debug_stages)

            # ── key handling ─────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('f'):
                is_fullscreen = not is_fullscreen
                prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, prop)
            elif key == ord('s'):
                detector.save_config()
            elif key == ord('t'):
                detector.reset_defaults()
            elif key == ord('a'):
                if pid.is_tuning:
                    print("[AUTOTUNE] Already running. Press C to cancel.")
                else:
                    pid.start_autotune(
                        callback=lambda kp,ki,kd: _sync_trackbars(detector, kp, ki, kd))
                    print("[AUTOTUNE] Works in both MANUAL and LKAS mode.")
            elif key == ord('c'):
                pid.cancel_autotune()
            elif key == ord('h'):
                show_keys = not show_keys
            elif key == ord('j'):
                input_handler.print_axes()
            elif key == ord('v'):
                # Toggle video source
                if not use_webcam:
                    if webcam.ok:
                        use_webcam = True
                        print(f"[VIDEO] Switched to WEBCAM (device {webcam.device_index})")
                    else:
                        print("[VIDEO] Webcam not available. Check USB connection and device index.")
                else:
                    use_webcam = False
                    print("[VIDEO] Switched back to CARLA camera")
            elif key == ord('b'):
                # Cycle webcam device index
                webcam.next_device()
                print(f"[VIDEO] Trying webcam device {webcam.device_index} -- ok={webcam.ok}")
                if use_webcam and not webcam.ok:
                    use_webcam = False
                    print("[VIDEO] New device failed -- falling back to CARLA camera")
            else:
                debug_win.handle_key(key)

    finally:
        print("\nCleaning up CARLA actors...")
        client.apply_batch([carla.command.DestroyActor(x) for x in actor_list])
        webcam.release()
        cv2.destroyAllWindows()
        pygame.quit()


if __name__ == '__main__':
    main()
