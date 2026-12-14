"""
simulation/multi_camera_env.py
===============================
Four-camera CARLA environment for run_carla_lkas_multi.py.

Cameras (all attached to ego vehicle):
    hood        — detection input (matches run_carla_lkas.py mount)
    driver_seat — driver's-eye view (matches simulation/carla_env.py driver)
    third_person — chase behind + above
    dashboard    — lane_assist-style dashboard mount

Identical blueprint, differing transforms. One queue per camera; frames
are pulled fresh each tick.

This file does NOT replace simulation/carla_env.py — it's additive, so
existing main.py and its CarlaEnvironment keep working unchanged.
"""
import carla
import numpy as np
import queue


CAM_PRESETS = {
    'hood':         (carla.Location(x=1.5, z=2.4), carla.Rotation(pitch=-5.0)),
    'driver_seat':  (carla.Location(x=0.3, y=-0.3, z=1.3), carla.Rotation()),
    'third_person': (carla.Location(x=-6.0, z=3.0), carla.Rotation(pitch=-10.0)),
    'dashboard':    (carla.Location(x=1.2, z=1.5), carla.Rotation(pitch=-5.0)),
}


class MultiCameraEnv:
    def __init__(self, client, vehicle, width=1280, height=720, fov=90):
        self.client  = client
        self.world   = client.get_world()
        self.vehicle = vehicle
        self.width   = width
        self.height  = height
        self.fov     = fov

        self.bp_lib  = self.world.get_blueprint_library()
        self._cameras = {}           # name -> actor
        self._queues  = {}           # name -> queue
        self._actor_list = []

    def _camera_bp(self):
        bp = self.bp_lib.find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', str(self.width))
        bp.set_attribute('image_size_y', str(self.height))
        bp.set_attribute('fov',          str(self.fov))
        bp.set_attribute('sensor_tick',  '0.05')
        return bp

    def spawn(self, names=('hood', 'driver_seat', 'third_person', 'dashboard')):
        bp = self._camera_bp()
        for name in names:
            if name not in CAM_PRESETS:
                print(f"[MultiCam] unknown preset {name!r}, skipping")
                continue
            loc, rot = CAM_PRESETS[name]
            tf = carla.Transform(loc, rot)
            cam = self.world.spawn_actor(bp, tf, attach_to=self.vehicle)
            self._actor_list.append(cam)
            self._cameras[name] = cam
            q = queue.Queue(maxsize=1)
            self._queues[name]  = q
            cam.listen(self._make_callback(q))
            print(f"[MultiCam] spawned {name} @ {loc}")

    @staticmethod
    def _make_callback(q):
        def cb(image):
            if q.full():
                try: q.get_nowait()
                except queue.Empty: pass
            q.put(image)
        return cb

    def frame(self, name, timeout=0.25):
        """Return latest BGR frame for the named camera, or None on starvation."""
        q = self._queues.get(name)
        if q is None:
            return None
        try:
            img = q.get(timeout=timeout)
        except queue.Empty:
            return None
        arr = np.frombuffer(img.raw_data, dtype=np.uint8)
        arr = np.reshape(arr, (img.height, img.width, 4))
        return arr[:, :, :3].copy()

    def frames(self, timeout=0.25):
        """Return dict {name: bgr or None} for all spawned cams."""
        return {name: self.frame(name, timeout=timeout) for name in self._cameras}

    def cleanup(self):
        for a in self._actor_list:
            try:
                if a.is_alive: a.destroy()
            except Exception:
                pass
        self._actor_list.clear()
        self._cameras.clear()
        self._queues.clear()
