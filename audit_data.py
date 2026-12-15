"""Reconstruct the manifest and audit the publisher's split without model inference."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from prepare import FRAME, EXPECTED, TARGETS, sample_frames, sha256

ROOT = Path(__file__).resolve().parent


def audit(work):
    source = work / "golfBall.v1i.yolov8.zip"
    if sha256(source) != EXPECTED:
        raise ValueError("ZIP differs from the original archive")
    if sha256(work / "data/split.csv") != sha256(ROOT / "results/split.csv"):
        raise ValueError("Local and archived manifests differ")
    with (work / "data/split.csv").open() as f:
        rows = list(csv.DictReader(f))
    exports, variants = Counter(), Counter()
    sources, groups = defaultdict(set), defaultdict(set)
    origin = {}
    excluded = Counter()
    fingerprints = defaultdict(set)
    checked, empty = Counter(), Counter()
    with ZipFile(source) as z:
        for path in z.namelist():
            m = FRAME.fullmatch(path)
            if m:
                split, frame, group = m.groups()
            elif "/images/" in path and path.endswith(".jpg"):
                split = path.split("/")[0]
                frame = Path(path).name.split(".rf.")[0].removesuffix("_jpg")
                group = None
                excluded[split] += 1
            else:
                continue
            exports[split] += 1
            variants[frame] += 1
            sources[split].add(frame)
            if group is not None:
                groups[split].add(group)
            origin[frame] = group
        rebuilt = sample_frames(z)
        assert rebuilt == [tuple(r.values()) for r in rows]
        for r in rows:
            split, frame, file = r["split"], r["source"], r["archive_member"]
            image = z.read(file)
            label = z.read(file.replace("/images/", "/labels/")[:-4] + ".txt")
            assert image == (work / f"data/images/{split}/{frame}.jpg").read_bytes()
            assert label == (work / f"data/labels/{split}/{frame}.txt").read_bytes()
            assert len(label.split()) in (0, 5)
            if not label.split():
                empty[split] += 1
            fingerprints[hashlib.sha256(image).hexdigest()].add(split)
            checked[split] += 1
    assert checked == TARGETS
    for split in TARGETS:
        expected = {r["source"] for r in rows if r["split"] == split}
        for folder, pattern in [("images", "*.jpg"), ("labels", "*.txt")]:
            assert {p.stem for p in (work / "data" / folder / split).glob(pattern)} == expected
    assigned = defaultdict(set)
    for r in rows:
        assigned[r["group"]].add(r["split"])
    overlap = {}
    for split in ("valid", "test"):
        within = sum(origin[f] in groups["train"] for f in sources[split])
        overlap[split] = dict(shared_group_frames=within, source_frames=len(sources[split]))
    return dict(
        zip_sha256=EXPECTED,
        exports=dict(exports),
        source_frames=len(variants),
        excluded_exports=dict(excluded),
        eligible_sources=sum(g is not None for g in origin.values()),
        variants_per_frame=dict(Counter(variants.values())),
        publisher_overlap=overlap,
        empty_labels={s: empty[s] for s in TARGETS},
        prepared=dict(checked),
        unique_prepared_frames=len({r["source"] for r in rows}),
        groups_in_multiple_splits=sum(len(s) > 1 for s in assigned.values()),
        jpg_hashes_in_multiple_splits=sum(len(s) > 1 for s in fingerprints.values()),
        split_sha256=sha256(work / "data/split.csv"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    print(json.dumps(audit(p.parse_args().work), indent=2, sort_keys=True))
