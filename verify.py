"""Offline consistency checks on published tables. No GPU, checkpoint or dataset required."""

import csv
import json
import math
import re
from statistics import mean

from compare import LOCK, OUT, ROOT, collect


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def main():
    grid, histories = collect()
    assert len(histories) == 6
    assert [{k: str(v) for k, v in r.items()} for r in grid] == read("grid.csv")
    scores = read("validation.csv")
    assert [r["condition"] for r in scores] == list(histories)
    for r in scores:
        row = histories[r["condition"]][-1]
        assert all(float(v) == row[k] for k, v in r.items() if k.startswith("metrics/"))
    audit = json.loads((OUT / "audit.json").read_text())
    assert audit["split_sha256"] == LOCK["choice"]["split_sha256"]
    assert sum(audit["exports"].values()) == 38412 and audit["source_frames"] == 17460
    assert audit["prepared"] == {"train": 1500, "val": 300, "test": 300}
    assert audit["groups_in_multiple_splits"] == audit["jpg_hashes_in_multiple_splits"] == 0
    fixed = read("fixed.csv")
    assert len(fixed) == 8
    tiny = read("val_tiny.csv")
    assert [r["condition"] for r in tiny] == list(histories)
    for r in tiny:
        entry = next(f for f in fixed if f["condition"] == r["condition"]
                     and f["size"] == "416" and f["nms"] == "0.7")
        assert r["found"] == entry["tiny_found"] and r["labeled"] == entry["tiny_labeled"]
    for f in fixed:
        total, matched = int(f["predictions"]), int(f["matched"])
        assert matched + int(f["false_positive"]) == total
        assert matched + int(f["missed"]) == 300
        assert int(f["tiny_found"]) <= int(f["tiny_labeled"]) == 87
    pairs = read("paired_frames.csv")
    assert len(pairs) == 9 and len(read("paired_epochs.csv")) == 45
    for row in pairs:
        assert sum(int(row[k]) for k in ["both", "neither", "adamw_only", "sgd_only"]) == int(
            row["n"]
        )
        for run in grid:
            if run["lr0"] != float(row["lr0"]):
                continue
            entry = next(
                f
                for f in fixed
                if f["condition"] == run["condition"] and f["nms"] == "0.7" and f["size"] == "416"
            )
            all_hits, tiny = int(entry["matched"]), int(entry["tiny_found"])
            expected = {"all": all_hits, "tiny": tiny, "larger": all_hits - tiny}[row["size"]]
            assert int(row["both"]) + int(row[run["optimizer"].lower() + "_only"]) == expected
    assert len(read("step_probe.csv")) == 30
    test = json.loads((OUT / "test.json").read_text())
    assert (
        test["condition"] == LOCK["choice"]["condition"]
        and test["last_sha256"] == LOCK["last_sha256"]
    )
    assert test["split_sha256"] == audit["split_sha256"]
    assert test["epoch"] == 15 and test["seed"] == 243 and test["images"] == 300
    assert test["instances"] == 300 - audit["empty_labels"]["test"]
    assert 0 <= test["found"] <= test["labeled"] <= test["instances"]
    by_iou = test["ap_by_iou"]
    assert list(by_iou) == [f"{i / 100:.2f}" for i in range(50, 96, 5)]
    assert all(0 <= v <= 1 for v in by_iou.values())
    assert math.isclose(mean(by_iou.values()), test["map50_95"])
    assert math.isclose(by_iou["0.50"], test["map50"])
    rows = read("test_tiny.csv")
    assert len(rows) == 1
    for field, value in rows[0].items():
        if field == "condition":
            assert test[field] == value
        else:
            assert math.isclose(test[field], float(value))
    for path in [*ROOT.glob("*.md"), ROOT / "diagnostics/README.md"]:
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if not target.startswith(("http:", "https:", "#")):
                assert (path.parent / target).exists(), (path, target)
    viewer = (ROOT / "Golf-Ball-Lab.html").read_text()
    assert "data:image/jpeg" not in viewer and "/*DATA*/" not in viewer
    print(
        "Verified training records, paired tables, locked test results, local links and photo-free viewer."
    )


if __name__ == "__main__":
    main()
