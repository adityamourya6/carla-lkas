"""Replay a local video without CARLA or an OpenCV desktop."""
import argparse
from time import perf_counter
from unittest.mock import patch
import cv2
import numpy as np
from lkas_perception.lane_detector import LaneDetector


def replay(path):
    sliders = {}

    def register(name, window, value, maximum, callback):
        sliders[name] = value

    stream = cv2.VideoCapture(path)
    times, offsets = [], []
    with patch.multiple(cv2, namedWindow=lambda *a: None,
                        resizeWindow=lambda *a: None, createTrackbar=register,
                        getTrackbarPos=lambda name, window: sliders[name]):
        detector = LaneDetector()
        while True:
            ok, frame = stream.read()
            if not ok:
                break
            frame = cv2.resize(frame, (1280, 720))
            start = perf_counter()
            _, offset, _ = detector.process_frame(frame)
            times.append(1000 * (perf_counter() - start))
            if not detector.is_dead_reckoning:
                offsets.append(abs(offset))
    stream.release()
    if not times:
        raise ValueError("No decodable frames")
    print("Frames / accepted pairs:", len(times), len(offsets))
    print("Detector p50 / p95 (ms):", np.percentile(times, [50, 95]))
    if offsets:
        print("Mean absolute estimated offset (m):", np.mean(offsets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    replay(parser.parse_args().video)

