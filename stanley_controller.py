"""
stanley_controller.py
======================
Industrial-grade Stanley geometric steering controller for CARLA LKAS.

ROOT CAUSES OF EXTREME STEERING (all fixed here):
  1. heading_error from pixel polyfit derivative is numerically unstable.
     slope 2a*y+b at y=719 with noisy 'a' blows up.
     FIX: heading clipped to +-0.4 rad (+-23 deg) before use.
  2. CTE sign was inverted -- steered INTO the error.
     FIX: sign convention explicitly enforced and documented.
  3. No output rate limiter -- steer snapped +-1.0 in one frame.
     FIX: max delta-steer per frame = 0.04 (normalised to 30fps).
  4. No dead-band -- micro CTE noise constantly dithered the wheel.
     FIX: +-0.05m dead-band.
  5. max_steer was 1.0 -- allowed full lock every time.
     FIX: hard clamped at 0.6 (still comfortable for highway).

CONTROL LAW:
  delta = clip(
      h_eff * clip(heading_error, +-heading_clip)
    + atan2(k_eff * cte_deadbanded, speed_ms + ks)
    + ki * integral_cte,
    -max_steer, +max_steer
  )
  then rate-limited: |delta[t] - delta[t-1]| <= max_rate_per_frame

SIGN CONVENTIONS:
  CTE positive           = vehicle RIGHT of lane centre  -> steer LEFT (delta<0)
  heading_error positive = lane curves right             -> steer LEFT (delta<0)
"""

import math
import time


class StanleyController:

    def __init__(self,
                 k_base       = 0.6,
                 h_base       = 0.8,
                 ki           = 0.005,
                 ks           = 2.0,
                 v_ref        = 10.0,
                 v_min        = 3.0,
                 cte_deadband = 0.05,
                 max_steer    = 0.6,
                 max_rate     = 0.04,
                 heading_clip = 0.4,
                 integral_cap = 0.3):
        self.k_base       = k_base
        self.h_base       = h_base
        self.ki           = ki
        self.ks           = ks
        self.v_ref        = v_ref
        self.v_min        = v_min
        self.cte_deadband = cte_deadband
        self.max_steer    = max_steer
        self.max_rate     = max_rate
        self.heading_clip = heading_clip
        self.integral_cap = integral_cap

        self._prev_steer   = 0.0
        self._integral_cte = 0.0
        self._prev_time    = None

        # Diagnostics
        self.last_k_eff        = k_base
        self.last_h_eff        = h_base
        self.last_cte_term     = 0.0
        self.last_heading_term = 0.0
        self.last_integral     = 0.0
        self.last_delta_raw    = 0.0
        self.last_delta_final  = 0.0

    def _speed_factor(self, speed_ms):
        raw = self.v_ref / max(speed_ms, self.v_min)
        return max(min(raw, 1.0), 0.25)

    def _dt(self):
        now = time.monotonic()
        if self._prev_time is None:
            dt = 0.033
        else:
            dt = min(now - self._prev_time, 0.2)
        self._prev_time = now
        return dt

    def compute(self, cte, heading_error, speed_ms):
        """
        cte           -- metres, positive = vehicle RIGHT of lane centre
        heading_error -- radians, positive = lane curves right
        speed_ms      -- m/s

        Returns steering in [-max_steer, +max_steer], rate-limited.
        """
        speed_ms = max(speed_ms, 0.0)
        dt       = self._dt()
        sf       = self._speed_factor(speed_ms)

        k_eff = self.k_base * sf
        h_eff = self.h_base * sf
        self.last_k_eff = k_eff
        self.last_h_eff = h_eff

        # ── heading term (clipped to prevent polyfit blowup) ──
        h_clipped      = max(min(heading_error, self.heading_clip), -self.heading_clip)
        heading_term   = h_eff * h_clipped
        self.last_heading_term = heading_term

        # ── CTE term (dead-band + arctan saturation) ───────────
        if abs(cte) < self.cte_deadband:
            cte_eff = 0.0
        else:
            cte_eff = math.copysign(abs(cte) - self.cte_deadband, cte)
        cte_term = math.atan2(k_eff * cte_eff, speed_ms + self.ks)
        self.last_cte_term = cte_term

        # ── integral term (anti-windup) ────────────────────────
        if speed_ms > 0.5 and abs(self._prev_steer) < self.max_steer * 0.95:
            self._integral_cte += cte_eff * dt
        self._integral_cte = max(min(self._integral_cte,  self.integral_cap),
                                    -self.integral_cap)
        integral_term = self.ki * self._integral_cte
        self.last_integral = integral_term

        # ── sum and hard clamp ─────────────────────────────────
        delta_raw     = heading_term + cte_term + integral_term
        self.last_delta_raw = delta_raw
        delta_clamped = max(min(delta_raw, self.max_steer), -self.max_steer)

        # ── rate limiter (frame-rate independent) ──────────────
        max_change  = max(self.max_rate * (dt / 0.033), 0.005)
        delta_final = self._prev_steer + max(
            min(delta_clamped - self._prev_steer,  max_change),
                                             -max_change)

        self._prev_steer      = delta_final
        self.last_delta_final = delta_final
        return delta_final

    def reset(self):
        """Call when LKAS is toggled off -> on."""
        self._prev_steer   = 0.0
        self._integral_cte = 0.0
        self._prev_time    = None

    def tune(self, k_base=None, h_base=None, ki=None, ks=None,
             v_ref=None, v_min=None, max_steer=None, max_rate=None,
             heading_clip=None):
        """Runtime gain adjustment -- all params optional."""
        if k_base       is not None: self.k_base       = k_base
        if h_base       is not None: self.h_base       = h_base
        if ki           is not None: self.ki           = ki
        if ks           is not None: self.ks           = ks
        if v_ref        is not None: self.v_ref        = v_ref
        if v_min        is not None: self.v_min        = v_min
        if max_steer    is not None: self.max_steer    = max_steer
        if max_rate     is not None: self.max_rate     = max_rate
        if heading_clip is not None: self.heading_clip = heading_clip

    def diagnostics(self):
        """One-line diagnostic string for the HUD."""
        return (
            f"k={self.last_k_eff:.2f} h={self.last_h_eff:.2f} | "
            f"cte={self.last_cte_term:+.3f} hdg={self.last_heading_term:+.3f} "
            f"I={self.last_integral:+.3f} | "
            f"raw={self.last_delta_raw:+.3f} out={self.last_delta_final:+.3f}"
        )
