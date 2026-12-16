"""Summarize equal-budget runs, then evaluate a locked choice on test images."""
import argparse
import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "settings.json").read_text())
MAP = "metrics/mAP50-95(B)"
METRICS = [MAP, "metrics/mAP50(B)", "metrics/recall(B)", "metrics/precision(B)"]


def summarize(work, out, seeds):
    split_hashes, model_hashes, rows = set(), set(), []
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    panels = [("epoch", "train/box_loss"), ("epoch", "val/box_loss"), ("epoch", MAP),
              ("epoch", METRICS[1]), ("epoch", METRICS[2]), ("time", MAP)]
    for color, condition in enumerate(CONFIG["runs"]):
        for i, seed in enumerate(seeds):
            run = work / "runs" / f"{condition}_s{seed}"
            info = json.loads((run / "experiment.json").read_text())
            df = pd.read_csv(run / "results.csv", skipinitialspace=True)
            df.columns = df.columns.str.strip()
            if list(df.epoch) != list(range(1, CONFIG["common"]["epochs"] + 1)):
                raise ValueError(f"Incomplete epoch history: {run}")
            losses = [key for key in df if key.startswith(("train/", "val/"))]
            if not np.isfinite(df[losses + METRICS + ["time"]]).all().all():
                raise ValueError(f"Nonfinite training values: {run}")
            split_hashes.add(info["split_sha256"])
            model_hashes.add(info["checkpoint_sha256"])
            for ax, (x,y) in zip(axes.flat, panels):
                ax.plot(df[x], df[y], color=f"C{color}", linestyle="--" if i else "-",
                        label=f"{condition} seed {seed}")
                ax.set(xlabel="elapsed seconds" if x == "time" else x, ylabel=y)
            rows.append(dict(condition=condition, seed=seed, seconds=info["wall_seconds"],
                             **df.iloc[-1][METRICS].to_dict()))
    if len(split_hashes) != 1 or len(model_hashes) != 1:
        raise ValueError("Runs used different splits or starting checkpoints")
    axes[0,0].legend(fontsize=7)
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(out / "validation.csv", index=False)
    ranking = table.groupby("condition")[MAP].mean().sort_values(ascending=False, kind="stable")
    choice = dict(condition=ranking.index[0], seeds=seeds, epoch=CONFIG["common"]["epochs"],
                  criterion="mean final validation mAP50-95, alphabetical tie break",
                  split_sha256=split_hashes.pop())
    (out / "selection.json").write_text(json.dumps(choice, indent=2))
    print(ranking)


def tiny_recall(model, data, split, out, name):
    # Every nonempty image in this export has exactly one labeled ball.
    # Match at confidence >= .25 and intersection over union >= .50.
    from PIL import Image
    counts = dict(found=0, labeled=0)
    for pred in model.predict(source=str(data / "images" / split), stream=True,
                              imgsz=416, conf=.25, device=0, verbose=False):
        stem = Path(pred.path).stem
        fields = (data / "labels" / split / (stem + ".txt")).read_text().split()
        if not fields:
            continue
        _, x, y, w, h = map(float, fields)
        if min(w,h)*416 > 10:
            continue
        counts["labeled"] += 1
        boxes = pred.boxes.xyxyn.cpu().numpy()
        lo = np.maximum(boxes[:,:2], [x-w/2, y-h/2])
        hi = np.minimum(boxes[:,2:], [x+w/2, y+h/2])
        inter = np.maximum(hi-lo,0).prod(axis=1)
        union = (boxes[:,2:]-boxes[:,:2]).prod(axis=1) + w*h-inter
        hit = bool(np.any(inter/union >= .5))
        counts["found"] += int(hit)
        if split == "val" and not hit and not (out / f"{name}_miss.jpg").exists():
            from PIL import ImageDraw
            with Image.open(pred.path) as im:
                draw = ImageDraw.Draw(im)
                draw.rectangle(((x-w/2)*im.width,(y-h/2)*im.height,(x+w/2)*im.width,(y+h/2)*im.height),outline="lime",width=2)
                im.save(out / f"{name}_miss.jpg")
    return counts


def check_test_lock(work, out, choice):
    """Fail before inference if the agreed inputs or checkpoint have changed."""
    from prepare import sha256
    lock = json.loads((out / "test_lock.json").read_text())
    if choice != lock["choice"] or choice["seeds"] != [243] or choice["epoch"] != 15:
        raise ValueError("Selection changed after the test plan was recorded")
    if (out / "test_tiny.csv").exists() or (out / "test.json").exists():
        raise FileExistsError("A test evaluation is already recorded")
    if lock.get("candidates") != list(CONFIG["runs"]):
        raise ValueError("Run list differs from the recorded test plan")
    if lock["validation_sha256"] != sha256(out / "validation.csv"):
        raise ValueError("Validation scores changed")
    if lock["settings_sha256"] != sha256(ROOT / "settings.json"):
        raise ValueError("Training configuration changed")
    relative = f'{choice["condition"]}_s243/weights/last.pt'
    if relative != lock["checkpoint"] or sha256(work / "runs" / relative) != lock["last_sha256"]:
        raise ValueError("Final checkpoint differs from the locked model")
    return lock


def evaluate(work, out, seeds, test):
    from ultralytics import YOLO
    from prepare import sha256
    choice = json.loads((out / "selection.json").read_text())
    if choice["split_sha256"] != sha256(work / "data/split.csv"):
        raise ValueError("Selection and evaluation manifests differ")
    if test:
        lock = check_test_lock(work, out, choice)
    split = "test" if test else "val"
    rows = []
    for condition in ([choice["condition"]] if test else CONFIG["runs"]):
        for seed in choice["seeds"]:
            name = f"{condition}_s{seed}"
            model = YOLO(str(work / "runs" / name / "weights/last.pt"))
            row = dict(condition=condition, seed=seed, **tiny_recall(model, work/"data", split, out, split+"_"+name))
            if test:
                result = model.val(data=str(work/"data/full.yaml"), split="test", imgsz=416,
                                   device=0, project=str(work/"eval"), name=name, plots=False,
                                   batch=16, workers=2, conf=.001, iou=.70, rect=True, half=False)
                row.update(map50=float(result.box.map50), map50_95=float(result.box.map),
                           precision=float(result.box.mp), recall=float(result.box.mr))
                report = dict(**row, job=os.environ.get("SLURM_JOB_ID"),
                              split_sha256=choice["split_sha256"], last_sha256=lock["last_sha256"],
                              epoch=choice["epoch"], images=len(list((work/"data/images/test").glob("*.jpg"))),
                              instances=int(result.nt_per_class.sum()), nms=.70, imgsz=416,
                              ap_by_iou={f"{.50+.05*i:.2f}": float(ap)
                                         for i,ap in enumerate(result.box.all_ap[0])},
                              tiny_rule=dict(short_side_px_max=10, confidence=.25, iou=.50))
                with (out/"test.json").open("x") as handle:
                    json.dump(report, handle, indent=2, allow_nan=False)
                    handle.write("\n")
                print(json.dumps(report, indent=2))
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / (split+"_tiny.csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["summary","validation","test"])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT/"results")
    p.add_argument("--seeds", nargs="+", type=int, choices=[243,244], default=[243])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "summary":
        summarize(a.work, a.out, a.seeds)
    else:
        evaluate(a.work, a.out, a.seeds, a.mode == "test")
