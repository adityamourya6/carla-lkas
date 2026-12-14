"""
debug_window.py
================
Cyclic debug window that lets the driver step through every
intermediate pipeline stage image using keyboard shortcuts.

Keys (active when the debug window is focused):
    N  or  ]    -- next stage
    P  or  [    -- previous stage
    0 - 9       -- jump directly to that stage index
"""

import cv2
import numpy as np


class DebugWindow:

    WINDOW_NAME = "LKAS Debug Stages"

    def __init__(self, stage_names, width=1280, height=720):
        """
        stage_names -- ordered list of stage keys matching LaneDetector.DEBUG_STAGES
        """
        self.stage_names  = stage_names
        self.n_stages     = len(stage_names)
        self.current_idx  = 0
        self.width        = width
        self.height       = height

        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME, width, height)

    def _build_hud(self, img, idx):
        """
        Stamp a thin status bar at the bottom of the debug image
        showing the current stage index and name, plus key hints.
        """
        out = img.copy()
        if len(out.shape) == 2:
            out = np.dstack([out, out, out])
        if out.shape[2] == 1:
            out = np.dstack([out[:,:,0]]*3)

        h, w = out.shape[:2]
        bar_h = 36

        # semi-transparent bar
        overlay = out.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 20, 20), -1)
        out = cv2.addWeighted(out, 0.75, overlay, 0.25, 0)

        stage_label = self.stage_names[idx]
        text = f"[{idx+1}/{self.n_stages}]  {stage_label}    |  N=next  P=prev  0-9=jump"
        cv2.putText(out, text,
                    (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (220, 220, 220), 1, cv2.LINE_AA)
        return out

    def show(self, stage_images_dict):
        """
        stage_images_dict -- {stage_name: bgr_img} from LaneDetector.debug_stages
        Renders the currently selected stage.
        """
        key_name = self.stage_names[self.current_idx]
        img      = stage_images_dict.get(
            key_name,
            np.zeros((self.height, self.width, 3), dtype=np.uint8)
        )

        # Resize to consistent window size
        display = cv2.resize(img, (self.width, self.height))
        display = self._build_hud(display, self.current_idx)

        cv2.imshow(self.WINDOW_NAME, display)

    def handle_key(self, key):
        """
        Call with cv2.waitKey() output.
        Returns True if the key was consumed by the debug window.
        """
        if key == ord('n') or key == ord(']'):
            self.current_idx = (self.current_idx + 1) % self.n_stages
            return True
        if key == ord('p') or key == ord('['):
            self.current_idx = (self.current_idx - 1) % self.n_stages
            return True
        # digit keys 0-9 jump to that stage index
        if ord('0') <= key <= ord('9'):
            idx = key - ord('0')
            if idx < self.n_stages:
                self.current_idx = idx
                return True
        return False

    def current_stage_name(self):
        return self.stage_names[self.current_idx]
