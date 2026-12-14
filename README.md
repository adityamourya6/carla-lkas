# Lane keeping in CARLA

Camera-based lane tracking and speed-dependent PID steering with an offline video replay tool.

[Technical report and validation](RESULTS.md) · [Engineering portfolio](https://github.com/adityamourya6)

## First check

Run from the repository root in a fresh Python 3.11 environment.

```sh
python -m pip install -r requirements.txt
python check.py
```

## Replay a drive

Run `python replay.py path/to/drive.mp4`. The replay resizes each BGR frame to 1280 × 720 and locks the OpenCV controls to the values loaded from [tuner_config.json](tuner_config.json). Use a forward-facing camera and inspect the region of interest before comparing different mounts.

## Drive in simulation

1. Start CARLA 0.9.15 on localhost, port 2000. Install the matching CARLA Python client in a compatible environment with the packages above. The simulator and client must agree on the release.
2. Run `python run_carla_lkas.py`. Use manual throttle and braking. Press **Space** to toggle lane keeping. See [keymap.py](keymap.py) for controls.
3. For the multi-camera runner, clone [carla-lane-assist](https://github.com/adityamourya6/carla-lane-assist) alongside this repository or set `LANE_ASSIST_ROOT` to its root. Run `python run_carla_lkas_multi.py`. Use **M** for cameras, **V** for detectors and **L** for warnings. Neural options require separate CLRNet assets.

## Code map

[Lane extraction and filtering](lkas_perception/lane_detector.py) → [steering limits](pid_controller.py) → [multi-camera environment](simulation/multi_camera_env.py). For simulator experiments only.
