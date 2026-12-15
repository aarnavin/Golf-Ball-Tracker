"""Copy primary and supplemental epoch logs and portable metadata only, without any weights."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--work", type=Path, required=True)
args = p.parse_args()
work = args.work.resolve()
lock = json.loads((ROOT / "results/test_lock.json").read_text())
for condition in lock["primary_candidates"] + lock["supplemental_only"]:
    name = condition + "_s243"
    src = work / "runs" / name
    meta = json.loads((src / "experiment.json").read_text())
    assert meta["checkpoint_sha256"] == sha256((work / "yolo11n.pt").read_bytes()).hexdigest()
    assert meta["wall_seconds"] > 0 and meta["options"]["name"] == name
    assert (src / "weights/last.pt").stat().st_size > 0
    with (src / "results.csv").open() as f:
        assert [int(row["epoch"]) for row in csv.DictReader(f)] == list(range(1, 16))
    dest = ROOT / "results/history" / name
    dest.mkdir(exist_ok=True)
    for key in ("project", "data"):
        meta["options"][key] = str(Path(meta["options"][key]).relative_to(work))
    (dest / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.copyfile(src / "results.csv", dest / "results.csv")
