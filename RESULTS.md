# Lane keeping in CARLA | Technical report

## What the replay measures

One locally held clip yielded **208 accepted lane pairs in 251 frames (82.9%)**. The other 43 frames entered the fallback branch. Acceptance requires both quadratic fits, widths from 150 to 1,200 pixels at the top and bottom, and a width change of at most 400 pixels. The detector predicts from past fits during short gaps and resets after more than 15 consecutive rejections.

| Quantity | Observed value |
|---|---:|
| Median processing time | 62.48 ms |
| 95th percentile processing time | 67.61 ms |
| Mean absolute estimated offset on accepted frames | 0.229 m |

[Replay procedure](replay.py) times `process_frame` including debug overlays, excluding decode and resize. The run used Windows, Python 3.14, NumPy 2.4 and OpenCV 4.13. Timing depends on the host. The offset uses 3.7 m per 700 pixels at the bottom row. Positive values place the lane centre to the right of the image centre. A clip without ground truth cannot establish tracking accuracy. Footage is excluded.

## Control checks

[check.py](check.py) exercises 2,880 updates across four speeds and three time steps. All stayed within both steering magnitude and step limits. The test also checks reset, missing or narrow lanes and three shifted straight lanes. Closed-loop stability and live CARLA performance remain untested in this release.
