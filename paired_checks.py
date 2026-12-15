"""Validate aggregate rows against the validation-only cache, then pair outcomes by frame."""

import argparse
import csv
from pathlib import Path
import json
from math import isclose
from compare import OUT, collect, write_csv


def validate(work):
    grid, _ = collect()
    folder = work / "eval/val_cache"
    with (folder / "fixed.csv").open() as f:
        fixed = list(csv.DictReader(f))
    old = {r["condition"]: int(r["found"]) for r in csv.DictReader((OUT / "val_tiny.csv").open())}
    frames = {}
    assert len(fixed) == 8
    for r in fixed:
        name = r["condition"]
        key = f"{name}_{r['size']}_{round(10 * float(r['nms']))}"
        samples = json.loads((folder / f"{key}.json").read_text())
        matches = {}
        total = tiny_hits = 0
        for frame, row in samples.items():
            boxes = [b for b in row["boxes"] if b[4] >= 0.25]
            total += len(boxes)
            hit = any(b[5] >= 0.5 for b in boxes)
            matches[frame] = (hit, row["tiny"])
            tiny_hits += int(hit and row["tiny"])
        assert len(matches) == 300 and sum(t for _, t in matches.values()) == 87
        assert total == int(r["predictions"]) and tiny_hits == int(r["tiny_found"])
        assert sum(h for h, _ in matches.values()) == int(r["matched"])
        if r["size"] == "416" and r["nms"] == "0.7":
            frames[name] = matches
            if name in old:
                print(name, "original tiny count", old[name], "cache", tiny_hits)
    assert len(frames) == 6
    pairs = []
    for a, b in zip(grid[::2], grid[1::2]):
        x, y = frames[a["condition"]], frames[b["condition"]]
        assert x.keys() == y.keys() and all(x[f][1] == y[f][1] for f in x)
        for size in ("all", "tiny", "larger"):
            group = [f for f in x if size == "all" or x[f][1] == (size == "tiny")]
            both = sum(x[f][0] and y[f][0] for f in group)
            only_a = sum(x[f][0] and not y[f][0] for f in group)
            only_b = sum(y[f][0] and not x[f][0] for f in group)
            neither = sum(not x[f][0] and not y[f][0] for f in group)
            assert both + only_a + only_b + neither == len(group)
            pairs.append(
                dict(
                    lr0=a["lr0"],
                    size=size,
                    n=len(group),
                    both=both,
                    adamw_only=only_a,
                    sgd_only=only_b,
                    neither=neither,
                )
            )
    write_csv(OUT / "paired_frames.csv", pairs)
    write_csv(OUT / "fixed.csv", fixed)


def check_probe(work):
    with (work / "eval/step_probe.csv").open() as f:
        steps = list(csv.DictReader(f))
    assert len(steps) == 30
    for batch in range(1, 6):
        group = [s for s in steps if int(s["batch"]) == batch]
        assert {(s["optimizer"], float(s["lr"])) for s in group} == {
            (m, r) for m in ["AdamW", "SGD"] for r in [0.0001, 0.001, 0.01]
        }
        for col in ("loss_before", "raw_grad_l2", "clipped_grad_l2", "weight_l2"):
            assert len({s[col] for s in group}) == 1
        for s in group:
            assert float(s["clipped_grad_l2"]) <= 10.001
            assert isclose(
                float(s["relative_step"]),
                float(s["update_l2"]) / float(s["weight_l2"]),
                rel_tol=1e-5,
            )
    write_csv(OUT / "step_probe.csv", steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    work = p.parse_args().work.resolve()
    validate(work)
    check_probe(work)
