#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
set -euo pipefail
work="$HOME/data/stat243-golfball"
cd "$SLURM_SUBMIT_DIR"
case "$1" in
  train) shift; exec "$work/.venv/bin/python" train.py --work "$work" "$@" ;;
  validation|test) exec "$work/.venv/bin/python" summarize.py "$1" --work "$work" ;;
  *) exit 2 ;;
esac
