import carla
import numpy as np
import queue
import time

class CarlaEnvironment:
    def __init__(self, host='localhost', port=2000):
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.blueprint_library = self.world.get_blueprint_library()
        
        self.actor_list = []
        self.vehicle = None
        self.driver_queue = queue.Queue(maxsize=1)
        self.hood_queue = queue.Queue(maxsize=1)

    def spawn_ego_vehicle(self, filter_name='vehicle.tesla.model3'):
        vehicle_bp = self.blueprint_library.filter(filter_name)[0]
        spawn_points = self.world.get_map().get_spawn_points()
        
        for spawn_point in spawn_points:
            self.vehicle = self.world.try_spawn_actor(vehicle_bp, spawn_point)
            if self.vehicle is not None:
                self.actor_list.append(self.vehicle)
                print(f"Ego vehicle spawned: {self.vehicle.type_id}")
                return
        raise RuntimeError("Could not find a free spawn point.")

    def setup_cameras(self, width=1280, height=720, fov=90):
        if not self.vehicle: raise ValueError("Ego vehicle not spawned yet!")

        cam_bp = self.blueprint_library.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', str(width))
        cam_bp.set_attribute('image_size_y', str(height))
        cam_bp.set_attribute('fov', str(fov))
        cam_bp.set_attribute('sensor_tick', '0.05') 

        # 1. Driver Cam - Moved to natural head position to stop clipping
        driver_transform = carla.Transform(carla.Location(x=0.3, y=-0.3, z=1.3))
        self.driver_camera = self.world.spawn_actor(cam_bp, driver_transform, attach_to=self.vehicle)
        self.actor_list.append(self.driver_camera)

        # 2. Hood Cam - Pushed to the roof/windshield area with a gentle -5.0 pitch
        hood_transform = carla.Transform(
            carla.Location(x=1.2, y=0.0, z=1.5), 
            carla.Rotation(pitch=-5.0) 
        )
        self.hood_camera = self.world.spawn_actor(cam_bp, hood_transform, attach_to=self.vehicle)
        self.actor_list.append(self.hood_camera)

        def driver_callback(image):
            if self.driver_queue.full():
                try: self.driver_queue.get_nowait()
                except queue.Empty: pass
            self.driver_queue.put(image)

        def hood_callback(image):
            if self.hood_queue.full():
                try: self.hood_queue.get_nowait()
                except queue.Empty: pass
            self.hood_queue.put(image)

        self.driver_camera.listen(driver_callback)
        self.hood_camera.listen(hood_callback)
        import time
        time.sleep(1)

    def get_camera_data(self):
        driver_img = self.driver_queue.get(timeout=2.0)
        hood_img = self.hood_queue.get(timeout=2.0)

        driver_array = np.frombuffer(driver_img.raw_data, dtype=np.dtype("uint8"))
        driver_bgr = np.reshape(driver_array, (driver_img.height, driver_img.width, 4))[:, :, :3].copy()

        hood_array = np.frombuffer(hood_img.raw_data, dtype=np.dtype("uint8"))
        hood_bgr = np.reshape(hood_array, (hood_img.height, hood_img.width, 4))[:, :, :3].copy()

        return driver_bgr, hood_bgr

    def cleanup(self):
        print("\nCleaning up actors...")
        for actor in self.actor_list:
            if actor.is_alive: actor.destroy()