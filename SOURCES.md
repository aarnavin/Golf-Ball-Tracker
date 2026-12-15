# Dataset provenance and related work

## The local archive

The ZIP's `data.yaml`, `README.dataset.txt` and `README.roboflow.txt` identify **Anna Gaming, golfBall v1**, distributed through [Roboflow Universe](https://universe.roboflow.com/anna-gaming/golfball/dataset/1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The version was generated on December 30, 2021. The README records a January 25, 2023 export in YOLOv8 annotation format. This identifies the source and format. It does not establish the authorship of each original video, a download date for this copy, or the color of every ball.

The [project page](https://universe.roboflow.com/anna-gaming/golfball) lists one class, `golfball`. The detector here starts from a separate Ultralytics YOLO11n checkpoint. The model hosted on the dataset page is a different model.

The version page describes auto-orientation, stretching to 416 × 416 and adaptive contrast equalization. The archive README lists brightness and exposure variations. The live version page also lists hue variation. The specific random adjustments made to each retained frame are unknown. Selecting one variant per source does not recover an unmodified video frame.

The [audit](results/audit.json) counts every exported JPEG, including 66 exports of 30 source names without the required five-digit ending. The sample omits those sources. The demo with photos uses the original exported validation JPEGs with predicted and reference boxes drawn separately in the browser. Credit for the images belongs to Anna Gaming under CC BY 4.0. No training images, validation photos or test photos are included in Git.

## Methods to investigate

These are ideas from other work. Their datasets, splits, training budgets and metrics differ. They do not provide a directly comparable score for this study.

| Source | Approach | How it relates to this experiment |
|---|---|---|
| [Ultralytics issue 7109](https://github.com/ultralytics/ultralytics/issues/7109) | A practitioner cites this Anna Gaming version as a major source, describes two camera views and shares a YOLOv8 P2 configuration at higher input resolution. | A concrete example of someone using the dataset. The issue describes a problem and attempts to solve it, without establishing a controlled improvement. |
| [Golf ball tracking from phone video](https://github.com/nishsm/golf-ball-tracking) | This project write-up describes running a detector trained at 416 pixels at 640 pixels, adjusting filtering, and combining detection with video mask tracking. | Motivates a validation-only size check. The author reports several simultaneous changes. This is a practitioner account and the repository describes its code as incomplete. |
| [Zhang and colleagues, Efficient Golf Ball Detection and Tracking](https://arxiv.org/abs/2012.09393) | A Kalman filter predicts a location in the next frame. A detector then searches a cropped area near that location. | A future tracker could use native-resolution crops, with a full-frame fallback when the track is lost. That requires ordered footage and a way to measure drift and reacquisition. |
| [Akyon and colleagues, SAHI](https://arxiv.org/abs/2202.06934) | Processes overlapping image tiles and merges detections. Their experiments concern small objects in aerial imagery. | A future check would compare full frames against tiles of original high-resolution footage, including latency and duplicate detections along tile edges. |
| [Huang and colleagues, TrackNet](https://arxiv.org/abs/1907.03698) | Uses heatmaps and consecutive frames to estimate a tennis ball's location. | A possible video baseline when estimating the center of a fast ball. Requires temporally ordered labels. |
| [Bodla and colleagues, Soft-NMS](https://arxiv.org/abs/1704.04503) | Reduces scores of overlapping candidates instead of immediately discarding every competing box above the suppression threshold. | A future comparison should start from the same pre-suppression candidates. The current cache already passed through NMS and cannot recreate those discarded candidates. |

## Scope of the checks here

Only the validation images are used for inference experiments. In [the fixed-cutoff table](results/fixed.csv), the 416 and 640 rows for the locked model both use NMS 0.70. The comparison changes the inference scale of existing 416-pixel exports. It cannot supply extra detail from a higher-resolution camera. A separate row holds size at 416 while changing NMS to 0.40. The four-run [NMS diagnostic](diagnostics/README.md) uses the validator and has its own tables.

For a future phone study, keep entire videos together when splitting data. Include footage with no visible ball and track labels for visibility, motion blur, occlusion and color. Measure false alarms on negative frames, center distance in pixels, time to reacquire the ball, and latency on the target phone. A yellow-ball detector, a video tracker and a pose model would need separate evidence.
