#!/bin/bash
# Run from the code directory on an SCF login node, once before submitting jobs.
set -euo pipefail
work="$HOME/data/stat243-golfball"
archive="$work/golfBall.v1i.yolov8.zip"
mkdir -p "$work/logs"
test -s "$archive"
python -m venv --system-site-packages "$work/.venv"
py="$work/.venv/bin/python"
"$py" -c 'import torch; print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda); assert torch.version.cuda, "Activate an SCF CUDA-enabled PyTorch environment first"'
"$py" -m pip install -r requirements.txt
if [[ ! -d "$work/data" ]]; then
    "$py" prepare.py "$archive" "$work/data"
fi
cmp "$work/data/split.csv" results/split.csv
(cd "$work" && "$py" -c 'from ultralytics import YOLO; YOLO("yolo11n.pt")')
