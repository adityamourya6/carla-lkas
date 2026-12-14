"""
run_carla_lkas_multi.py  --  LKAS v2 Multi-View
================================================
Extends run_carla_lkas.py with:
    - 4 CARLA cameras (hood / driver_seat / third_person / dashboard)
    - Switchable detector: LKAS-CV / LaneAssist-CV / CLRNet / CLRNet-Noisy
    - Lane-departure-warning overlay (from lane_assist alert.py)
    - Multi-window mode (separate OS window per camera + debug)

Guardrail: the PID pipeline (pid_controller.py and its inputs/outputs)
is byte-identical to run_carla_lkas.py. Only perception + display changed.

Existing controls (unchanged from run_carla_lkas.py):
    W S A D / arrows   throttle, brake, steer
    SPACE              LKAS on/off
    R / F              reverse / drive
    N P [ ] 0-9        debug stage cycle/jump
    S                  save tuner config
    T                  reset tuner
    A                  start passive autotune (requires LKAS on)
    C                  cancel autotune
    Q                  quit

New controls (this script only):
    V                  cycle detector
    M                  cycle main camera view
    L                  toggle lane-departure warning
    B                  toggle multi-window mode
    H                  toggle HUD
"""

print("--- BOOTING LKAS v2 MULTI ---")
import sys
import time
import math

try:
    import carla
    import cv2
    import numpy as np
    import pygame
    from pid_controller import PIDController
    from debug_window import DebugWindow
    from perception.detector_registry import DetectorRegistry
    from perception.ldw import LDW
    from simulation.multi_camera_env import MultiCameraEnv
except Exception as e:
    print(f"\n[!!!] CRITICAL IMPORT ERROR: {e}")
    import traceback; traceback.print_exc()
    sys.exit(1)


# ─────────────────────────────────────────────────────────────
#  Controller (wheel + keyboard) — mirrors run_carla_lkas.py
# ─────────────────────────────────────────────────────────────

class DualController:
    def __init__(self):
        pygame.init()
        pygame.joystick.init()

        self.use_wheel = pygame.joystick.get_count() > 0
        if self.use_wheel:
            self.js = pygame.joystick.Joystick(0)
            self.js.init()
            print(f"\n[CONTROLS] Hardware Wheel: {self.js.get_name()}")
            pygame.display.set_mode((100, 100), pygame.HIDDEN)
        else:
            print("\n[CONTROLS] No wheel — KEYBOARD (focus the CARLA Keyboard Input window).")
            pygame.display.set_caption("CARLA Keyboard Input")
            pygame.display.set_mode((300, 100))

        self.steer    = 0.0
        self.throttle = 0.0
        self.brake    = 0.0
        self.reverse  = False
        self.lkas_enabled     = False
        self.last_toggle_time = 0.0

    def parse_events(self):
        pygame.event.pump()
        keys = pygame.key.get_pressed()

        k_throttle = 1.0 if keys[pygame.K_w] or keys[pygame.K_UP]    else 0.0
        k_brake    = 1.0 if keys[pygame.K_s] or keys[pygame.K_DOWN]  else 0.0
        k_steer    = 0.0
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:  k_steer = -1.0
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]: k_steer =  1.0
        if keys[pygame.K_r]: self.reverse = True
        if keys[pygame.K_f]: self.reverse = False

        now = time.time()
        toggle_pressed = (keys[pygame.K_SPACE] or
                          (self.use_wheel and self.js.get_button(7)))
        if toggle_pressed and (now - self.last_toggle_time > 0.5):
            self.lkas_enabled     = not self.lkas_enabled
            self.last_toggle_time = now
            print(f"LKAS: {'ENGAGED' if self.lkas_enabled else 'DISENGAGED'}")

        if self.use_wheel:
            w_steer    = self.js.get_axis(0)
            w_throttle = (self.js.get_axis(5) + 1.0) / 2.0
            w_brake    = (self.js.get_axis(4) + 1.0) / 2.0
            self.steer    = w_steer    if abs(w_steer) > 0.05 else 0.0
            self.throttle = w_throttle if w_throttle   > 0.05 else 0.0
            self.brake    = w_brake    if w_brake      > 0.05 else 0.0
            if self.js.get_button(3): self.reverse = True
            if self.js.get_button(2): self.reverse = False
        else:
            if k_steer != 0: self.steer += k_steer * 0.1
            else:            self.steer *= 0.6
            self.steer    = max(min(self.steer, 1.0), -1.0)
            self.throttle = k_throttle
            self.brake    = k_brake

        return (self.throttle, self.steer, self.brake,
                self.reverse, self.lkas_enabled)


# ─────────────────────────────────────────────────────────────
#  HUD
# ─────────────────────────────────────────────────────────────

def draw_hud(frame, speed_kmh, cte, heading_deg, steer_cmd, lkas_on,
             stage_name, diag, det_label, view_label, ldw_on, multi_win_on,
             severity):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (600, 340), (0, 0, 0), -1)
    frame = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)

    WHITE = (255, 255, 255); GREEN = (0, 220, 0)
    YEL = (0, 200, 240);     RED   = (0, 0, 220)
    FONT = cv2.FONT_HERSHEY_SIMPLEX

    mode_text  = "LKAS ON" if lkas_on else "MANUAL"
    mode_color = GREEN if lkas_on else WHITE
    sev_color  = GREEN if severity == "NONE" else (YEL if severity == "WARNING" else RED)

    cv2.putText(frame, mode_text,                          (12, 35),  FONT, 1.0,  mode_color, 2)
    cv2.putText(frame, f"Speed : {speed_kmh:5.1f} km/h",  (12, 72),  FONT, 0.60, WHITE, 1)
    cv2.putText(frame, f"CTE   : {cte:+.3f} m",           (12, 96),  FONT, 0.60, WHITE, 1)
    cv2.putText(frame, f"Hdg   : {heading_deg:+.1f} deg", (12, 120), FONT, 0.60, WHITE, 1)
    cv2.putText(frame, f"Steer : {steer_cmd:+.3f}",       (12, 144), FONT, 0.60, WHITE, 1)

    parts = diag.split(" | ")
    cv2.putText(frame, parts[0] if parts else diag, (12, 168), FONT, 0.45, WHITE, 1)
    cv2.putText(frame, parts[1] if len(parts) > 1 else "", (12, 188), FONT, 0.45, WHITE, 1)
    cv2.putText(frame, parts[2] if len(parts) > 2 else "", (12, 208), FONT, 0.45, WHITE, 1)

    cv2.putText(frame, f"Detector : {det_label}", (12, 234), FONT, 0.50, YEL,   1)
    cv2.putText(frame, f"View     : {view_label}", (12, 254), FONT, 0.50, YEL,   1)
    cv2.putText(frame, f"LDW      : {'ON' if ldw_on else 'OFF'}  ({severity})",
                (12, 274), FONT, 0.50, sev_color, 1)
    cv2.putText(frame, f"MultiWin : {'ON' if multi_win_on else 'OFF'}  Debug:{stage_name}",
                (12, 294), FONT, 0.45, WHITE, 1)
    cv2.putText(frame, "SPACE=LKAS  V=det  M=view  L=LDW  B=multi  H=HUD  Q=quit",
                (12, 318), FONT, 0.40, WHITE, 1)
    return frame


def _pip(main, side, pip_w=360, pip_h=200, label=None):
    """Overlay `side` as a picture-in-picture on `main` (top right corner)."""
    if side is None:
        return main
    pip = cv2.resize(side, (pip_w, pip_h))
    H, W = main.shape[:2]
    x0 = W - pip_w - 16
    y0 = 16
    # border
    cv2.rectangle(main, (x0 - 2, y0 - 2), (x0 + pip_w + 2, y0 + pip_h + 2),
                  (0, 200, 200), 1)
    main[y0:y0+pip_h, x0:x0+pip_w] = pip
    if label:
        cv2.rectangle(main, (x0, y0 - 20), (x0 + pip_w, y0), (0, 0, 0), -1)
        cv2.putText(main, label, (x0 + 6, y0 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 220), 1)
    return main


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

VIEW_CYCLE = ['hood', 'driver_seat', 'third_person', 'dashboard']


def main():
    CAM_W, CAM_H = 1280, 720

    registry  = DetectorRegistry(CAM_W, CAM_H, initial_label="LKAS-CV")
    detector  = registry.current()
    input_hnd = DualController()
    pid       = PIDController(kp=0.08, ki=0.001, kd=0.35, max_steer=0.6, max_rate=0.05)
    debug_win = DebugWindow(detector.DEBUG_STAGES)
    ldw       = LDW()

    hud_on       = True
    multi_win_on = False
    view_idx     = 2          # start on 3rd person
    severity     = "NONE"

    actor_list = []

    try:
        client = carla.Client('localhost', 2000)
        client.set_timeout(15.0)

        if 'Town04' not in client.get_world().get_map().name:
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

        cams = MultiCameraEnv(client, vehicle, width=CAM_W, height=CAM_H, fov=90)
        cams.spawn(VIEW_CYCLE)
        actor_list.extend([c for c in cams._cameras.values()])

        print("\n[LKAS MULTI] Running.")
        print("  V = detector  M = view  L = LDW  B = multi-window  H = HUD")
        print("  SPACE = LKAS    A = autotune  C = cancel   Q = quit\n")

        while True:
            frames = cams.frames()
            hood = frames.get('hood')
            if hood is None:
                time.sleep(0.002)
                continue

            # ── inputs ──
            prev_lkas = input_hnd.lkas_enabled
            (man_throttle, man_steer, man_brake,
             reverse_gear, lkas_on) = input_hnd.parse_events()
            if lkas_on and not prev_lkas:
                pid.reset()

            vel      = vehicle.get_velocity()
            speed_ms = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
            speed_kmh = speed_ms * 3.6

            # ── perception (hood cam is the detector input) ──
            processed_hood, cte, heading_error = detector.process_frame(hood)

            # ── live tuner (only LKAS-CV has sliders) ──
            ctrl_params = detector.read_controller_params() if hasattr(detector, 'read_controller_params') else None
            if ctrl_params:
                pid.tune(**ctrl_params)

            # ── PID steering — IDENTICAL to run_carla_lkas.py ──
            pid_steer   = pid.compute(cte, speed_ms)
            final_steer = pid_steer if lkas_on else man_steer

            ctrl          = carla.VehicleControl()
            ctrl.throttle = float(man_throttle)
            ctrl.brake    = float(man_brake)
            ctrl.steer    = float(final_steer)
            ctrl.reverse  = reverse_gear
            vehicle.apply_control(ctrl)

            # ── LDW ──
            lane_w_px = detector.lane_width_px() if hasattr(detector, 'lane_width_px') else 0.0
            severity  = ldw.update(cte, lane_w_px, CAM_W)
            if ldw.enabled:
                processed_hood = ldw.draw(processed_hood, cte)

            # ── main display: selected view with PiP of detection ──
            view_name = VIEW_CYCLE[view_idx]
            main_frame = frames.get(view_name)
            if main_frame is None:
                main_frame = hood.copy()

            if view_name == 'hood':
                # Main is the detection view already — no PiP needed.
                display = processed_hood.copy()
            else:
                display = main_frame.copy()
                display = _pip(display, processed_hood, pip_w=420, pip_h=236,
                               label=f"Detection: {registry.current_label()}")

            at_status = pid.autotune_status()
            if at_status:
                cv2.putText(display, at_status,
                            (30, display.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)

            if hud_on:
                display = draw_hud(
                    display, speed_kmh, cte, math.degrees(heading_error),
                    final_steer, lkas_on,
                    debug_win.current_stage_name(),
                    pid.diagnostics(),
                    registry.current_label(),
                    view_name.upper(),
                    ldw.enabled, multi_win_on, severity,
                )

            cv2.imshow("CARLA LKAS v2 MULTI", display)
            debug_win.show(detector.debug_stages)

            # ── extra windows (B toggle) ──
            if multi_win_on:
                for nm in VIEW_CYCLE:
                    if nm == view_name:
                        continue
                    f = frames.get(nm)
                    if f is None: continue
                    label_img = f.copy()
                    cv2.rectangle(label_img, (10, 10), (260, 40), (0, 0, 0), -1)
                    cv2.putText(label_img, nm.upper(), (18, 32),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 220), 2)
                    cv2.imshow(f"View: {nm}", label_img)
            else:
                # Tear down any leftover side-windows from the last toggle-on session.
                for nm in VIEW_CYCLE:
                    try: cv2.destroyWindow(f"View: {nm}")
                    except Exception: pass

            # ── key handling ──
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('v'):
                _, new_label = registry.next()
                detector = registry.current()
                # Debug window's stage list is owned by detector — rebuild it.
                try: cv2.destroyWindow(DebugWindow.WINDOW_NAME)
                except Exception: pass
                debug_win = DebugWindow(detector.DEBUG_STAGES)
            elif key == ord('m'):
                view_idx = (view_idx + 1) % len(VIEW_CYCLE)
                print(f"[VIEW] {VIEW_CYCLE[view_idx]}")
            elif key == ord('l'):
                print(f"[LDW] {'ON' if ldw.toggle() else 'OFF'}")
            elif key == ord('b'):
                multi_win_on = not multi_win_on
                print(f"[MULTI-WINDOW] {'ON' if multi_win_on else 'OFF'}")
            elif key == ord('h'):
                hud_on = not hud_on
                print(f"[HUD] {'ON' if hud_on else 'OFF'}")
            elif key == ord('s'):
                if hasattr(detector, 'save_config'): detector.save_config()
            elif key == ord('t'):
                if hasattr(detector, 'reset_defaults'): detector.reset_defaults()
            elif key == ord('a'):
                if lkas_on and not pid.is_tuning:
                    pid.start_autotune()
                else:
                    print("[AUTOTUNE] Enable LKAS (SPACE) first, then press A.")
            elif key == ord('c'):
                pid.cancel_autotune()
            else:
                debug_win.handle_key(key)

    finally:
        print("\nCleaning up actors...")
        try:
            client.apply_batch([carla.command.DestroyActor(x) for x in actor_list])
        except Exception:
            pass
        cv2.destroyAllWindows()
        pygame.quit()


if __name__ == '__main__':
    main()
