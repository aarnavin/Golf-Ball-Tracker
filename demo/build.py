"""Assemble a standalone, offline experiment viewer from the archived measurements.

The ordinary build uses no images. --work also creates a second HTML file
outside the repo containing validation photos and the cached predictions.
"""

import argparse
import base64
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from compare import collect, OUT, LOCK, MAP  # noqa: E402


def read_csv(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def curves():
    grid, histories = collect()
    fields = [
        "time",
        MAP,
        "metrics/mAP50(B)",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "train/box_loss",
        "val/box_loss",
        "lr/pg0",
        "train/cls_loss",
        "val/cls_loss",
        "train/dfl_loss",
        "val/dfl_loss",
    ]
    for run in grid:
        run["h"] = [[r[k] for k in fields] for r in histories[run["condition"]]]
    return grid


def cache(work, keys):
    by_run = {k: json.loads((work / f"eval/val_cache/{k}.json").read_text()) for k in keys}
    rows = {}
    reference = by_run[keys[0]]
    for stem, frame in sorted(reference.items()):
        assert Path(stem).name == stem
        assert all(run[stem]["gt"] == frame["gt"] for run in by_run.values())
        rows[stem] = dict(
            gt=frame["gt"],
            tiny=frame["tiny"],
            preds={key: run[stem]["boxes"] for key, run in by_run.items()},
        )
    assert len(rows) == 300
    assert sum(row["tiny"] for row in rows.values()) == 87
    return rows


def render(payload, target):
    template = (HERE / "viewer.html").read_text()
    text = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    assert template.count("/*DATA*/") == 1
    target.write_text(template.replace("/*DATA*/", text))
    print(target, target.stat().st_size, "bytes")


def main(work):
    runs = curves()
    selected = LOCK["choice"]["condition"]
    keys = [r["condition"] + "_416_7" for r in runs] + [selected + "_640_7", selected + "_416_4"]
    payload = dict(
        runs=runs,
        selected=selected,
        fixed=read_csv("fixed.csv"),
        pairs=read_csv("paired_frames.csv"),
        steps=read_csv("step_probe.csv"),
        audit=json.loads((OUT / "audit.json").read_text()),
        test=json.loads((OUT / "test.json").read_text()) if (OUT / "test.json").exists() else None,
    )
    if work is not None:
        rows = cache(work, keys)
        # Fixed examples of box geometry only. The git version includes no photos or frame names.
        examples = {
            f"Example {i}": rows[k]
            for i, k in enumerate(
                ["Image0204_772_00009", "Golf13_008_00001", "00545_00002", "00042_00003"], 1
            )
        }
        (HERE / "geometry.json").write_text(json.dumps(examples, indent=1) + "\n")
        for stem, row in rows.items():
            raw = (work / "data/images/val" / (stem + ".jpg")).read_bytes()
            row["photo"] = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
        dest = work / "private"
        dest.mkdir(exist_ok=True)
        if ROOT in dest.resolve().parents or dest.resolve() == ROOT:
            raise ValueError("Private demo must stay outside the repository")
        render(dict(payload, frames=rows, photos=True), dest / "Golf-Ball-Lab.html")
    examples = json.loads((HERE / "geometry.json").read_text())
    assert all(set(row) == {"gt", "tiny", "preds"} for row in examples.values())
    render(dict(payload, frames=examples, photos=False), ROOT / "Golf-Ball-Lab.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--work", type=Path, help="Gandalf workspace containing the private validation cache"
    )
    main(p.parse_args().work)
