"""Verify the Roboflow archive and create repeatable, sequence-disjoint samples."""
import argparse
import csv
import hashlib
import json
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

EXPECTED = "9ded4086bc744e752a3bde9474bcb7a9646b6b2b8e457c716be12ba1c3312cf6"
FRAME = re.compile(r"(train|valid|test)/images/(([^/]+)_\d{5})_jpg\.rf\.[a-zA-Z0-9]+\.jpg")
TARGETS = {"train": 1500, "val": 300, "test": 300}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_frames(archive):
    # Sorting before randomization keeps the manifest stable across machines.
    groups = defaultdict(dict)
    for name in sorted(archive.namelist()):
        match = FRAME.fullmatch(name)
        if match:
            _, source, group = match.groups()
            groups[group].setdefault(source, name)
    rng = random.Random(243)
    keys = sorted(groups)
    rng.shuffle(keys)
    # Assign entire groups to pools, then cycle across groups within each pool.
    a, b = int(len(keys) * .7), int(len(keys) * .85)
    pools = [keys[:a], keys[a:b], keys[b:]]
    rows = []
    for (split, target), pool in zip(TARGETS.items(), pools):
        queues = []
        for group in pool:
            frames = sorted(groups[group].items())
            rng.shuffle(frames)
            queues.append((group, frames))
        count = 0
        while count < target:
            before = count
            for group, frames in queues:
                if frames:
                    source, member = frames.pop()
                    rows.append((split, group, source, member))
                    count += 1
                    if count == target:
                        break
            if count == before:
                raise ValueError(f"Insufficient frames for {split}")
    return rows


def check_label(label):
    for line in label.decode().splitlines():
        fields = line.split()
        if len(fields) != 5 or fields[0] != "0":
            raise ValueError(line)
        x, y, w, h = map(float, fields[1:])
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(line)


def prepare(args):
    dest = args.output.resolve()
    if dest.exists():
        raise SystemExit(f"Choose a new output directory: {dest}")
    if sha256(args.zip) != EXPECTED:
        raise SystemExit("Archive checksum differs from the audited export.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging, ZipFile(args.zip) as archive:
        tmp = Path(staging) / "prepared"
        tmp.mkdir()
        rows = sample_frames(archive)
        with (tmp / "split.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["split", "group", "source", "archive_member"])
            writer.writerows(rows)
        for split, group, source, member in rows:
            label = archive.read(member.replace("/images/", "/labels/")[:-4] + ".txt")
            check_label(label)
            for kind, suffix, content in [("images", ".jpg", archive.read(member)), ("labels", ".txt", label)]:
                folder = tmp / kind / split
                folder.mkdir(parents=True, exist_ok=True)
                (folder / (source + suffix)).write_bytes(content)
        for split, size in [("train", 500), ("val", 100)]:
            selected = [row[2] for row in rows if row[0] == split][:size]
            (tmp / f"pilot_{split}.txt").write_text("".join(f"./images/{split}/{s}.jpg\n" for s in selected))
        for name, train, val in [("pilot", "pilot_train.txt", "pilot_val.txt"), ("full", "images/train", "images/val")]:
            (tmp / f"{name}.yaml").write_text(f"path: {json.dumps(str(dest))}\ntrain: {train}\nval: {val}\ntest: images/test\nnames: ['golfball']\n")
        tmp.rename(dest)
    for split in TARGETS:
        selected = [r for r in rows if r[0] == split]
        print(split, len(selected), "frames,", len({r[1] for r in selected}), "groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args())
