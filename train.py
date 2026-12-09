"""Fine-tune a fresh YOLO11n checkpoint for one experimental condition."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

from prepare import sha256

ROOT = Path(__file__).resolve().parent
SETTINGS = json.loads((ROOT / "settings.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=SETTINGS["runs"])
    parser.add_argument("--seed", type=int, default=243)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    checkpoint = work / "yolo11n.pt"
    dataset = work / "data" / ("pilot.yaml" if args.pilot else "full.yaml")
    name = ("pilot_" if args.pilot else "") + f"{args.condition}_s{args.seed}"
    run = work / "runs" / name
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check GPU allocation and PyTorch installation.")
    options = SETTINGS["common"].copy()
    if args.pilot:
        options["epochs"] = 3
    optimizer, lr = SETTINGS["runs"][args.condition]
    options.update(data=str(dataset), optimizer=optimizer, lr0=lr, seed=args.seed,
                   project=str(run.parent), name=name, device=0, exist_ok=True)
    model = YOLO(str(checkpoint))
    run.mkdir(parents=True, exist_ok=False)
    metadata = dict(options=options, checkpoint_sha256=sha256(checkpoint),
                    split_sha256=sha256(work / "data/split.csv"), gpu=torch.cuda.get_device_name(0),
                    torch=torch.__version__, ultralytics=ultralytics.__version__,
                    python=platform.python_version(), job=os.getenv("SLURM_JOB_ID"))
    record = run / "experiment.json"
    record.write_text(json.dumps(metadata, indent=2))
    (run / "environment.txt").write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model.train(**options)
    metadata.update(wall_seconds=time.monotonic()-start,
                    peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30)
    record.write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
