# How does a golf-ball detector learn?

Compare AdamW and momentum SGD while fine-tuning YOLO11n. Each run starts from the same pretrained checkpoint. At the shared initial learning rate of 0.001, compare the optimizers directly. Within AdamW compare 0.001 with 0.0001. Within SGD compare 0.001 with 0.01. Use the final epoch for all comparisons.

## Seed 243 validation files

- [Learning curves](results/curves.png), [final validation metrics](results/validation.csv), [tiny-ball counts](results/val_tiny.csv) and [selection record](results/selection.json)
- [All four epoch histories and run records](results/history). The dataset and output paths in the archived records are relative to the training workspace. The seconds column measures the call to `model.train`.
- [Validation diagnostics](diagnostics). These are separate evaluations of the final checkpoints. No held-out test scores are included.

To regenerate the summary without a GPU, run the following from the repository root with Python, pandas, NumPy and Matplotlib installed. A temporary directory lets the summary script read the archived histories without overwriting results.

```bash
archive=$(mktemp -d)
ln -s "$PWD/results/history" "$archive/runs"
python3 summarize.py summary --work "$archive" --out "$archive/summary" --seeds 243
diff -u results/validation.csv "$archive/summary/validation.csv"
```

## Data

Download the YOLOv8 export of [Anna Gaming / golfBall v1](https://universe.roboflow.com/anna-gaming/golfball/dataset/1) (CC BY 4.0). The 38,412 exported images represent 17,460 source frames, including three variants per original training frame. An earlier audit found 99.3% of the publisher’s validation and test frames share an apparent sequence with training. The detector receives plain 416 × 416 frames. The separate text labels give normalized box centers and sizes.

Run `python3 prepare.py /path/to/golfBall.v1i.yolov8.zip data` in a fresh checkout. The script verifies the archive hash, picks one export per source frame, assigns entire filename groups to split pools and samples across groups before taking additional frames. It excludes files without a five-digit frame suffix. Compare the regenerated manifest using `cmp data/split.csv results/split.csv`. Paths in the generated YAMLs are machine-specific. Generate them on the machine where training runs.

The fixed sample spans 1,500/300/300 distinct filename groups across training/validation/test. These groups approximate shot sequences. Source video identity and coverage of naturally yellow balls remain unknown. The 500/100 pilot uses prefixes of the training and validation sets.

## Run the GPU pilot

Use the SCF login shell for setup and Slurm for training. From the Mac project folder copy the ZIP and the small code files (enter your SSH credentials in your own terminal):

```bash
ssh aarnavi@gandalf.berkeley.edu 'mkdir -p ~/data/stat243-golfball/code/results'
scp ~/Downloads/golfBall.v1i.yolov8.zip aarnavi@gandalf.berkeley.edu:~/data/stat243-golfball/
scp *.py *.sh *.sbatch settings.json requirements.txt aarnavi@gandalf.berkeley.edu:~/data/stat243-golfball/code/
scp results/split.csv aarnavi@gandalf.berkeley.edu:~/data/stat243-golfball/code/results/
```

In the SCF terminal, activate a Python environment containing a CUDA build of PyTorch. The setup creates an isolated environment inheriting those packages, installs the pinned trainer, verifies the manifest and caches the initial weights.

```bash
cd ~/data/stat243-golfball/code
bash setup_scf.sh
work="$HOME/data/stat243-golfball"
sbatch --mem=4G -t 00:10:00 -o "$work/logs/%j.out" gpu.sbatch train adamw_001 --pilot
```

On roo, the 4 GB system memory request overrides the larger default in the batch script.

Inspect the job log and `runs/pilot_adamw_001_s243/` under the work directory. Require 3 complete epochs, finite losses, validation metrics, GPU identification and measured time/memory in experiment.json. Estimate a 15-epoch main run using the last pilot epoch duration × 3 (larger sample) × 15 plus setup time. Account for queue delays separately. If eight runs fit six GPU-hours, use seeds 243 and 244; otherwise use seed 243 for all four if four fit. If four cannot fit, revisit scope before submitting. Adjust each Slurm walltime to measured need. If memory runs out, reduce batch from 8 to 4 in settings.json for every run and repeat the pilot before fixing the protocol.

## Compare the four settings

Run from the SCF code directory. Add 244 to the loop only if the pilot supports it. Each experiment writes to a distinct directory and refuses to overwrite a prior one. For a failed job, keep its log and move the incomplete run directory aside before retrying.

```bash
for seed in 243; do
  for run in adamw_001 adamw_0001 sgd_001 sgd_01; do
    sbatch --mem=4G --time=00:25:00 -o "$work/logs/%j.out" gpu.sbatch train "$run" --seed "$seed"
  done
done
```

Every run saves the resolved trainer settings, version snapshot, initial weights hash, split hash and epoch metrics. The same seed gives paired starting conditions. Use the same GPU type. Fixed parameters are in settings.json, including batch, gradient accumulation setting, precision, momentum/beta1, warmup and scheduler. The four-run comparison is exploratory, particularly with a single seed.

## Produce the figures and final evaluation

After all runs finish, run the following from the SCF code directory. Use `--seeds 243 244` if both sets completed.

```bash
"$work/.venv/bin/python" summarize.py summary --work "$work" --seeds 243
sbatch --mem=4G --time=00:10:00 -o "$work/logs/%j.out" gpu.sbatch validation
```

Read results/validation.csv and curves.png. The selection file records the configuration with highest mean final validation mAP50–95. The validation GPU job counts labeled balls with short side ≤10 pixels detected at confidence ≥0.25 and IoU ≥0.50. Compare found/labeled alongside overall mAP and examine the first tiny-ball miss per run (green outline is the reference label). Once the choice is final, run `sbatch --mem=4G --time=00:10:00 -o "$work/logs/%j.out" gpu.sbatch test`. This evaluates the selected configuration’s final checkpoint for each chosen seed on the untouched test set. From your Mac, copy results back with `scp -r aarnavi@gandalf.berkeley.edu:~/data/stat243-golfball/code/results/. results/`.

## Optional iPhone check and course submission

Choose one short consecutive yellow-ball clip before looking at predictions. After selection, use the environment’s `yolo predict model=/path/to/selected/weights/last.pt source=/path/to/clip.mov imgsz=416 conf=0.25 save=True project=/path/to/private/output`. Inspect the ball at rest, after impact and when it disappears from view. Observe visible misses and competing detections. Keep the original full-frame clip and frame rate for any later stance work. Ball labels alone give no reference for body joints or coaching recommendations.

Commit code, manifest, aggregate results and plots to the private repo. Keep personal videos, raw data and checkpoints out of Git. Explain findings in your own words. For the December 16 solo submission, give Chris and Reece access and follow Ed for video delivery. [Assignment](https://stat243.berkeley.edu/fall-2026/ps/ps8.html)
