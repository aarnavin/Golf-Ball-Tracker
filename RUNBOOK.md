# Using the experiment viewer

Download [Golf-Ball-Lab.html](Golf-Ball-Lab.html) or pull the repository and open it in a browser. GitHub's code preview shows HTML source. The app runs offline.

- **Learning curves** has a pair selector, a measurement selector, epoch and time axes, and an epoch slider. Click an epoch on the epoch plot or use the arrow keys on the slider. A log scale is available for positive losses and rates.
- **Run table** switches between final metrics, epoch averages, differences, fixed-cutoff predictions, same-frame matches and the single-update probe. The probe's batch selector shows one shared batch at a time.
- **Frame inspector** has four validation examples represented by box coordinates on a grid. The private build shows all 300 validation photos. Use the same frame while switching models. Move the confidence cutoff or toggle the top-box rule. Only the selected checkpoint has additional size and NMS options. Zooming affects the view only. Boxes are cached predictions.
- **Test set** reads the saved evaluation. No control runs inference on held-out data.

On a Mac with the existing checkout, pull only if the working tree is ready for a fast-forward. Keep the photo version outside the checkout.

```bash
cd ~/projects/Golf-Ball-Tracker
git status --short
git pull --ff-only
open Golf-Ball-Lab.html
# Optional private copy with validation images
scp aarnavi@gandalf.berkeley.edu:~/data/stat243-golfball/private/Golf-Ball-Lab.html ~/Downloads/Golf-Ball-Lab-private.html
open ~/Downloads/Golf-Ball-Lab-private.html
```

Resize the browser to the recording dimensions and check the axis labels. Keep the Anna Gaming image credit visible when using the photos. See [sources](SOURCES.md) for links and modifications.

## Verify the archived measurements without a GPU

Use Python 3.10 or newer from the repository root. The first three scripts use the standard library. The original summary also requires pandas, NumPy and Matplotlib.

```bash
python3 compare.py
python3 demo/build.py
python3 verify.py
git diff --stat -- results Golf-Ball-Lab.html
scratch=$(mktemp -d)
ln -s "$PWD/results/history" "$scratch/runs"
python3 summarize.py summary --work "$scratch" --out "$scratch/summary" --seeds 243
diff -u results/validation.csv "$scratch/summary/validation.csv"
```

The summary reads all six conditions in `settings.json`. [compare.py](compare.py) checks all six histories. See [methods](METHODS.md) for definitions and [input provenance](SOURCES.md) for dataset details.

## Reproduction on Gandalf

Use a fresh workspace for a new experiment. Completed job directories are protected. Put the project files under `$HOME/data/stat243-golfball/code` and the ZIP one level above. On the original Gandalf workspace the Git checkout is a separate directory named `Golf-Ball-Tracker`. The batch script uses the submission directory for Python code.

1. Use a CUDA-enabled environment. The runs used Python 3.13.2, PyTorch 2.6.0+cu126, Ultralytics 8.3.200 and a TITAN Xp. From the code directory run `bash setup_scf.sh` to prepare the data and download the initial checkpoint. Compare hashes with the archived records.
2. Run `audit_data.py` and compare with [audit.json](results/audit.json). Follow the pilot and six-run instructions in the [README](README.md). Check Slurm completion, finite CSVs and final metadata. Generate the summary and wait for validation to finish.
3. In the fresh workspace run `"$work/.venv/bin/python" lock_selection.py --work "$work"` before test access. This records the checkpoint and the inputs used to select it. A retrained checkpoint will generally have a different hash. See [methods](METHODS.md) for the historical selection timing.
4. Run the validation cache and single-update checks from the directory containing the scripts. Each command waits for its job to finish.

```bash
work="$HOME/data/stat243-golfball"
py="$work/.venv/bin/python"
"$py" audit_data.py --work "$work"
slurm=(--partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=4G --output="$work/logs/%j.out")
sbatch --wait "${slurm[@]}" --time=00:10:00 --wrap="\"$py\" validation_cache.py --work \"$work\""
sbatch --wait "${slurm[@]}" --time=00:05:00 --wrap="\"$py\" step_probe.py --work \"$work\""
```

5. Archive all six histories with `archive_runs.py --work "$work"`. Store relative paths for `data` and `project` in the metadata copies and copy each `results.csv` verbatim.
6. Run `compare.py` for the grid and paired changes, `paired_checks.py --work "$work"` for fixed-cutoff counts and probe checks. The [earlier filtering study](diagnostics/README.md) uses a separate validator-based procedure.
7. The held-out job uses `sbatch --mem=4G --time=00:10:00 --output="$work/logs/%j.out" gpu.sbatch test` from the SCF code directory. The script checks the selection, manifest, settings, validation CSV and checkpoint. It refuses to replace a recorded report. Inspect [test.json](results/test.json) and [test_tiny.csv](results/test_tiny.csv) for the completed job.
8. Run `demo/build.py --work "$work"` with Python to generate both viewers. The private HTML embeds validation JPEGs and stays outside Git.

Raw media, per-frame caches, weights, package snapshots and Slurm logs remain on Gandalf. The workflow does not modify GitHub collaborators or submit the assignment. Follow Ed for delivery and prepare the interpretation and presentation independently under the [course brief](https://stat243.berkeley.edu/fall-2026/ps/ps8.html).
