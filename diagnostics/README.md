# Validation diagnostics for seed 243

These scripts read final checkpoints and the validation split. They do not update weights or evaluate the test set. The CSVs come from separate validation runs, so the values can differ slightly from the original epoch logs.

- `check_boxes.py` writes `boxes.csv` and `ap.csv` for all four configurations. The NMS cutoff compares predicted boxes with each other. Matching uses IoU with the labeled box. The count table uses a match threshold of 0.50, with rows for confidence 0.25 and the cutoff from the smoothed F1 curve. A value of 1 in `top_one` keeps only the highest-confidence box per frame. The AP table uses all retained detections across confidence levels.
- `inspect_val.py` writes `thresholds.csv` for AdamW at 0.0001. It uses the validator's one-to-one matches. Each of the 300 validation images has one labeled ball.

To reproduce on Gandalf, copy this directory to `~/data/stat243-golfball/code/diagnostics` alongside the existing training code. Both scripts locate the workspace two directories above their own location. After training, run from the SCF login shell.

```bash
work="$HOME/data/stat243-golfball"
cd "$work/code/diagnostics"
for script in check_boxes.py inspect_val.py; do
  sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=4G --time=00:06:00 \
    --output="$work/logs/%j.out" --wrap="\"$work/.venv/bin/python\" \"$PWD/$script\""
done
```

The scripts rewrite their CSVs in this directory. Per-frame outputs stay local.
