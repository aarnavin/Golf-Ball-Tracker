"""Record the original four-way choice in a fresh experiment before new comparisons.

Never overwrites an existing lock. The archived lock belongs to the historical run.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from prepare import sha256

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def lock_selection(work):
    path = OUT / "test_lock.json"
    if any((OUT / f).exists() for f in ["test_lock.json", "test.json", "test_tiny.csv"]):
        raise FileExistsError("This experiment already has a lock or test results.")
    settings = json.loads((ROOT / "settings.json").read_text())
    choice = json.loads((OUT / "selection.json").read_text())
    with (OUT / "validation.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [r["condition"] for r in rows] != list(settings["runs"]) or any(
        r["seed"] != "243" for r in rows
    ):
        raise ValueError("Expected one seed-243 row per primary configuration")
    winner = min(rows, key=lambda r: (-float(r["metrics/mAP50-95(B)"]), r["condition"]))[
        "condition"
    ]
    if choice["condition"] != winner or choice["seeds"] != [243] or choice["epoch"] != 15:
        raise ValueError("Selection differs from the primary criterion")
    if choice["split_sha256"] != sha256(work / "data/split.csv"):
        raise ValueError("Split changed")
    relative = winner + "_s243/weights/last.pt"
    lock = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        primary_candidates=list(settings["runs"]),
        choice=choice,
        checkpoint=relative,
        last_sha256=sha256(work / "runs" / relative),
        validation_sha256=sha256(OUT / "validation.csv"),
        settings_sha256=sha256(ROOT / "settings.json"),
        supplemental_only=["sgd_0001", "adamw_01"],
        plan="One held-out evaluation of the original four-way winner using final weights, default validation NMS 0.70 and the existing tiny-ball rule. Extra cells are for validation comparisons only. No selection changes based on any diagnostics or test scores.",
    )
    with path.open("x") as f:
        json.dump(lock, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    lock_selection(parser.parse_args().work.resolve())
