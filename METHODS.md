# Experiment notebook guide

This is a guide to the code and measurements. The course [mini-project brief](https://stat243.berkeley.edu/fall-2026/ps/ps8.html) describes the scope of AI help, the video limit, grading and repository access. [Unit 12](https://stat243.berkeley.edu/fall-2026/units/unit12-dl-optim.html) covers optimization for deep learning.

## 1. Trace a training example

The input is a JPEG. The label is a separate text file. Each label line contains a class ID, center x, center y, width and height. The last four numbers are fractions of the image dimensions. For example, a width of 0.025 in a 416-pixel image corresponds to 10.4 pixels. The model receives the photograph and the training loss uses the box as a target. A colored rectangle in a viewer is an overlay.

[Data sources](SOURCES.md) records the publisher and preprocessing. [prepare.py](prepare.py) verifies the ZIP against a SHA-256 digest, a fingerprint of the file contents. It removes the Roboflow export suffix, identifies frame names and treats the prefix before the five-digit frame number as a group. It chooses the first export in sorted order for each frame. A fixed shuffle assigns whole groups to pools. Sampling cycles among groups within each pool. The dataset split seed stays fixed independently of training.

[audit_data.py](audit_data.py) counts the publisher's files, rebuilds the split and compares every prepared JPEG and label byte for byte to its archive member. It checks for extra or missing files and counts both shared groups and shared JPEG hashes. The publisher overlap count is **6,937 / 6,984** validation and test source frames with an apparent group also seen in the publisher's training set. The denominator includes 12 such source frames without a five-digit suffix, counted as ungrouped. In the prepared split the group names are disjoint. Filename rules cannot establish that the source videos are independent. Identical-file checks cannot detect every near duplicate.

## 2. Identify the comparison

| Initial learning rate | AdamW | SGD with Nesterov momentum |
|---|---|---|
| 0.0001 | `adamw_0001` | `sgd_0001` |
| 0.001 | `adamw_001` | `sgd_001` |
| 0.01 | `adamw_01` | `sgd_01` |

[settings.json](settings.json) defines all six runs. Compare across a row to change the optimizer while holding the learning rate fixed. Compare adjacent rows in a column for a tenfold change in learning rate. There is a single training seed and a single data split. The 15 rows within a run come from the same evolving model. They are not independent repetitions.

[train.py](train.py) loads the same pretrained file for each run and builds a one-class detector. Transfer learning reuses compatible parameters. The single-class head has some newly initialized parameters. All runs request seed 243, deterministic execution and the same training options. This controls random choices and does not guarantee identical behavior across hardware or software versions.

- **Epoch** means one pass through the training set. With 1,500 frames and batches of 8 there are 188 batches per epoch, including a final short batch.
- **Learning rate** is a multiplier for a proposed parameter update. Here the initial value is a schedule setting. During the first epoch the learning rate rises from zero. After warmup the common schedule scales the initial setting linearly. The log records the end-of-epoch rate. For the last recorded epoch the multiplier is 0.076 because the scheduler uses a zero-based epoch index. The configured final factor of 0.01 is the endpoint of the schedule.
- **Momentum SGD** keeps a running direction based on recent gradients. The installed Ultralytics 8.3.200 trainer constructs PyTorch SGD with Nesterov enabled. Its momentum warms from 0.8 toward 0.9.
- **AdamW** uses moving averages of gradients and squared gradients with beta values 0.9 and 0.999. It normalizes updates coordinate by coordinate and applies decoupled weight decay. Using the same numerical learning rate does not force the optimizers to move the same distance.
- **Other settings** include a nominal batch size of 8, weight decay 0.0005 on eligible weights, and no mosaic, mixup or automatic mixed precision. Other trainer defaults, including ordinary training augmentations, still apply. The two optimizer implementations handle regularization differently. These are comparisons of the configured optimizer packages.

The [Ultralytics 8.3.200 trainer](https://github.com/ultralytics/ultralytics/blob/v8.3.200/ultralytics/engine/trainer.py) implements these settings in functions `build_optimizer`, `_setup_scheduler`, `_do_train` and `optimizer_step`. See [PyTorch SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) and [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) for the update definitions.

## 3. Check convergence and elapsed time

Open [the histories](results/history) or use the learning curves in the viewer. Each folder includes `results.csv` and a portable `experiment.json`. The CSV time is cumulative within training. The metadata field `wall_seconds` includes the full training call, including its final bookkeeping. Slurm elapsed time includes process startup. Queue time is separate. GPU allocation in GiB and a Slurm system memory request are different measurements.

[compare.py](compare.py) checks settings, seed, hardware, software versions, fingerprints, proportional learning-rate schedules, the 15 expected epoch numbers, finite values and increasing timestamps. It creates two tables.

- [grid.csv](results/grid.csv) with one row per setting. The extra columns summarize epochs 1–5, all 15 epochs and epochs 11–15 with simple arithmetic means. These are exploratory time windows. No peak epoch or window replaces epoch 15.
- [paired_epochs.csv](results/paired_epochs.csv) with AdamW minus SGD at each common rate and epoch. For example, scores of 0.30 and 0.28 differ by 2 percentage points. This is a difference on a 0–100 scale. Time differences use seconds.

The box loss scores bounding-box alignment, classification loss scores class predictions and distribution focal loss trains box boundary distances. A loss is a training penalty, with its own scale. Very large finite values are retained. Inspect individual rows as well as the full curves. The selection metric comes from the validation detections.

## 4. Isolate a single parameter update

[step_probe.py](step_probe.py) uses five disjoint batches of eight training frames in manifest order. The export files are read as-is with no extra random augmentation. For each batch it restores the initial one-class model, computes one gradient, and clips its Euclidean length at 10 using the trainer's rule. It gives each optimizer/rate pair the same copied gradient and weights, including the initial batch-normalization buffers. The optimizer state starts empty for every step. The optimizer comes from the same installed trainer as the main runs.

[The resulting table](results/step_probe.csv) has six rows per batch. `update_l2` measures the Euclidean length of the change in trainable parameters. `relative_step` divides that length by the initial weight norm. `cosine_negative_gradient` measures direction alignment with the negative gradient. The before and after losses use the same eight frames in training mode. This probe deliberately uses the nominal rate immediately. Actual training starts with warmup and accumulates state over many batches. The probe measures a single controlled step and has no validation or test observations.

## 5. Match a predicted box to a label

A model can return zero, one or several boxes. Three thresholds have different roles.

1. **Confidence** removes low scoring candidates. A score is a ranking signal and is not necessarily a calibrated probability.
2. **NMS overlap** compares two predictions. Standard non-maximum suppression keeps higher-scoring boxes and suppresses competitors above the NMS overlap threshold.
3. **Matching IoU** compares a prediction with the human label. Intersection over union divides the area shared by the two boxes by the area covered by either. For two 10 × 10 squares shifted horizontally by 4 pixels, the intersection is 60 and the union is 140. The IoU is about 0.429.

For the fixed-cutoff checks, there is one labeled ball per validation frame. At most one retained prediction receives credit. Precision divides credited detections by all retained boxes. Recall divides credited detections by labeled balls. With no predictions, precision is undefined. Tiny recall restricts the denominator to boxes with short side at most 10 pixels in the 416-pixel exports, including exactly 10. It uses confidence 0.25 and label IoU 0.50.

[Average precision (AP)](https://docs.ultralytics.com/guides/yolo-performance-metrics/) summarizes an interpolated precision–recall curve across confidence cutoffs for one class at one matching IoU. With one class the class mean is that AP. mAP50 uses a match threshold of 0.50. mAP50–95 averages AP for ten thresholds spaced by 0.05 from 0.50 through 0.95. This is not a percentage of frames with a match.

The trainer's precision and recall use a cutoff picked from the smoothed F1 curve, which can differ by model. F1 is the harmonic mean of precision and recall. [validation_cache.py](validation_cache.py) runs a separate fixed-confidence comparison via `predict`. The validator in this environment uses stride padding to 448 × 448 on the 416-pixel inputs. Individual square predictions at size 416 use a 416 × 416 tensor. The two paths also differ in batching and can produce different outputs. Compare values within each procedure. The demo replays saved validation detections and never runs an optimizer.

## 6. Verify selection and held-out scoring

[summarize.py](summarize.py) reads the last epoch of all six validation histories. It writes the highest-scoring condition to [selection.json](results/selection.json). The training log can also contain a recheck of `best.pt`. The planned selection uses `last.pt`.

The checkpoint choice was recorded when four runs had finished. AdamW at 0.0001 also ranked first in the complete six-run comparison. The choice stayed fixed. The [saved inputs](results/at_selection) preserve the exact settings and validation table available at that time. The [test record](results/test_lock.json) pins the candidate list, chosen condition, seed, epoch, final checkpoint hash, settings, validation CSV and split manifest. The test command verifies these files and refuses to overwrite an existing report. The selected model goes through the original fixed tiny-ball check and the standard validator in one held-out job. All 300 test frames enter the validator, including one with an empty label file. Tiny recall only counts qualifying labeled balls. No threshold sweep or alternative model is run on the test images.

## Personal study checks

- Can you recover a point in a curve from a run CSV and trace the before/after difference to its two input rows?
- Which comparisons change exactly one factor? How does the gap between optimizers change across rates?
- Can you calculate IoU, precision and recall by hand for an example frame?
- What would independent estimates of training variability require? What does a filename group establish?
- Can you identify which predictions and data were available when the checkpoint choice was recorded?


## 7. Reconcile the paired frame counts

[paired_checks.py](paired_checks.py) joins the two optimizers' detections by validation frame name at each shared rate, with the same confidence, NMS and matching cutoffs. The file [paired_frames.csv](results/paired_frames.csv) counts frames where both matched, only AdamW matched, only SGD matched, or neither matched. The four counts sum to 300. The two size subgroups sum to that same total. The match flag asks only whether a frame had a matching prediction. Check precision separately for extra predictions. These counts pair images within one training seed.

Run [verify.py](verify.py) to check the archived measurements without the original images. It recomputes totals and the mean AP across the ten IoUs from the saved output. The viewer itself is generated by [demo/build.py](demo/build.py) from these measurements.
