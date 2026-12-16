"""Check archived histories and tabulate matched comparisons. No fitting or selection."""

import csv
from hashlib import sha256
from itertools import pairwise
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CONFIG = json.loads((ROOT / "settings.json").read_text())
LOCK = json.loads((OUT / "test_lock.json").read_text())
MAP = "metrics/mAP50-95(B)"


def read_one(name):
    folder = OUT / "history" / (name + "_s243")
    meta = json.loads((folder / "experiment.json").read_text())
    opt = meta["options"]
    expected = dict(CONFIG["common"], seed=243, name=name + "_s243", data="data/full.yaml")
    assert all(opt[k] == v for k, v in expected.items()), name
    assert meta["split_sha256"] == LOCK["choice"]["split_sha256"]
    assert [opt["optimizer"], opt["lr0"]] == CONFIG["runs"][name]
    with (folder / "results.csv").open() as f:
        history = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert [r["epoch"] for r in history] == list(range(1, 16))
    assert all(isfinite(x) for r in history for x in r.values())
    assert all(0 <= v <= 1 for r in history for k, v in r.items() if k.startswith("metrics/"))
    assert all(b["time"] > a["time"] for a, b in pairwise(history))
    assert meta["wall_seconds"] >= history[-1]["time"] and meta["peak_gpu_GiB"] > 0
    return meta, history


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect():
    assert sha256((OUT / "split.csv").read_bytes()).hexdigest() == LOCK["choice"]["split_sha256"]
    # The original choice predates completion of the grid. Verify its exact inputs.
    if "candidates" in LOCK:
        settings, scores = ROOT / "settings.json", OUT / "validation.csv"
        assert LOCK["candidates"] == list(CONFIG["runs"])
    else:
        snapshot = OUT / "at_selection"
        settings, scores = snapshot / "settings.json", snapshot / "validation.csv"
        assert (OUT / "validation.csv").read_bytes().startswith(scores.read_bytes())
    assert sha256(settings.read_bytes()).hexdigest() == LOCK["settings_sha256"]
    assert sha256(scores.read_bytes()).hexdigest() == LOCK["validation_sha256"]
    assert json.loads((OUT / "selection.json").read_text()) == LOCK["choice"]
    names = list(CONFIG["runs"])
    assert len(set(names)) == 6
    table, histories = [], {}
    for name in names:
        meta, h = read_one(name)
        opt = meta["options"]
        lr = opt["lr0"]
        signature = [
            meta[k]
            for k in ("gpu", "checkpoint_sha256", "split_sha256", "python", "torch", "ultralytics")
        ]
        schedule = [r[f"lr/pg{i}"] / lr for r in h for i in range(3)]
        if not table:
            baseline, reference = signature, schedule
        assert signature == baseline
        assert all(isclose(x, y, rel_tol=1e-5) for x, y in zip(schedule, reference))
        final = h[-1]
        table.append(
            dict(
                condition=name,
                optimizer=opt["optimizer"],
                lr0=lr,
                seed=opt["seed"],
                job=meta["job"],
                wall_seconds=meta["wall_seconds"],
                early_map=mean(r[MAP] for r in h[:5]),
                mean_map=mean(r[MAP] for r in h),
                late_map=mean(r[MAP] for r in h[-5:]),
                final_map=final[MAP],
                map50=final["metrics/mAP50(B)"],
                precision=final["metrics/precision(B)"],
                recall=final["metrics/recall(B)"],
            )
        )
        histories[name] = h
    table.sort(key=lambda x: (x["lr0"], x["optimizer"]))
    assert [(r["lr0"], r["optimizer"]) for r in table] == [
        (lr, o) for lr in (0.0001, 0.001, 0.01) for o in ("AdamW", "SGD")
    ]
    return table, histories


if __name__ == "__main__":
    table, histories = collect()
    write_csv(OUT / "grid.csv", table)
    deltas = []
    for a, b in zip(table[::2], table[1::2]):
        assert a["lr0"] == b["lr0"]
        # Sign convention throughout is AdamW minus SGD. AP deltas use percentage points.
        for x, y in zip(histories[a["condition"]], histories[b["condition"]]):
            deltas.append(
                dict(
                    lr0=a["lr0"],
                    epoch=int(x["epoch"]),
                    delta_map_pp=round(100 * (x[MAP] - y[MAP]), 5),
                    delta_cumulative_seconds=round(x["time"] - y["time"], 4),
                )
            )
    write_csv(OUT / "paired_epochs.csv", deltas)
    print("Verified six training runs, 90 epochs and 45 matched comparisons.")
