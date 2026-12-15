"""Create a private validation prediction cache and a small aggregate table.

Run through Slurm on a GPU. The cache has no test frames. Image size here
controls inference only. All boxes use the original 416 by 416 frame.
"""

import argparse
import csv
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
PRIMARY = list(json.loads((ROOT / "settings.json").read_text())["runs"])
EXTRA = ["sgd_0001", "adamw_01"]


def label(work, stem):
    fields = (work / "data/labels/val" / f"{stem}.txt").read_text().split()
    assert len(fields) == 5 and fields[0] == "0"
    x, y, w, h = np.array(fields[1:], dtype=float) * 416
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2], bool(min(w, h) <= 10)


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    area = max(0, right - left) * max(0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return float(area / union)


def collect(work, condition, size, nms):
    run = work / "runs" / (condition + "_s243")
    meta = json.loads((run / "experiment.json").read_text())
    assert meta["options"]["seed"] == 243 and meta["wall_seconds"] > 0
    assert meta["split_sha256"] == sha256((work / "data/split.csv").read_bytes()).hexdigest()
    model = YOLO(str(run / "weights/last.pt"))
    rows = {}
    predictions = model.predict(
        source=str(work / "data/images/val"),
        stream=True,
        imgsz=size,
        conf=0.05,
        iou=nms,
        device=0,
        batch=1,
        save=False,
        verbose=False,
    )
    for p in predictions:
        assert p.orig_shape == (416, 416)
        stem = Path(p.path).stem
        gt, tiny = label(work, stem)
        boxes = []
        for x1, y1, x2, y2, score, cls in p.boxes.data.cpu().tolist():
            assert cls == 0
            box = [x1, y1, x2, y2]
            boxes.append([*box, score, overlap(box, gt)])
        rows[stem] = dict(gt=gt, tiny=tiny, boxes=sorted(boxes, key=lambda b: -b[4]))
    expected = {
        r["source"] for r in csv.DictReader((work / "data/split.csv").open()) if r["split"] == "val"
    }
    assert len(rows) == 300 and expected == set(rows)
    assert sum(x["tiny"] for x in rows.values()) == 87
    return rows


def counts(rows):
    # The data has one label per frame. At most one prediction can match it.
    kept = [[b for b in r["boxes"] if b[4] >= 0.25] for r in rows.values()]
    hit = [any(b[5] >= 0.5 for b in boxes) for boxes in kept]
    found = sum(hit)
    n = sum(map(len, kept))
    tiny = sum(ok and r["tiny"] for ok, r in zip(hit, rows.values()))
    return dict(
        frames=len(rows),
        predictions=n,
        matched=found,
        false_positive=n - found,
        missed=len(rows) - found,
        multiple=sum(len(b) > 1 for b in kept),
        precision=found / n if n else None,
        recall=found / len(rows),
        tiny_found=tiny,
        tiny_labeled=87,
    )


def main(work):
    folder = work / "eval/val_cache"
    folder.mkdir(parents=True, exist_ok=True)
    summary = []
    selected = json.loads((ROOT / "results/test_lock.json").read_text())["choice"]["condition"]
    for name in PRIMARY + EXTRA:
        for size, nms in [(416, 0.7), (640, 0.7), (416, 0.4)] if name == selected else [(416, 0.7)]:
            rows = collect(work, name, size, nms)
            key = f"{name}_{size}_{round(nms * 10)}"
            (folder / (key + ".json")).write_text(json.dumps(rows, allow_nan=False))
            summary.append(
                dict(
                    condition=name,
                    seed=243,
                    size=size,
                    nms=nms,
                    confidence=0.25,
                    match_iou=0.50,
                    **counts(rows),
                )
            )
            print(summary[-1], flush=True)
    with (folder / "fixed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    main(parser.parse_args().work.resolve())
