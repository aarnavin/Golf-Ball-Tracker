"""Compare single updates from the same weights and gradient on training images.

This is a controlled probe, not a replay of the first training iteration.
Each step uses the nominal LR with no warmup, empty optimizer state and
unaugmented exported frames. It never writes a model or reads test images.
"""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from ultralytics.models.yolo.detect.train import DetectionTrainer

HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE / "settings.json").read_text())["common"]


def batch_from(work, stems, device):
    images, boxes = [], []
    for name in stems:
        with Image.open(work / f"data/images/train/{name}.jpg") as im:
            images.append(np.asarray(im.convert("RGB")))
        label = (work / f"data/labels/train/{name}.txt").read_text().split()
        assert len(label) == 5 and label[0] == "0"
        boxes.append(list(map(float, label[1:])))
    n = len(images)
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().to(device).float() / 255
    assert x.shape == (8, 3, 416, 416)
    return {
        "img": x,
        "cls": torch.zeros(n, 1, device=device),
        "batch_idx": torch.arange(n, device=device),
        "bboxes": torch.tensor(boxes, device=device),
    }


def flat(tensors):
    return torch.cat([v.detach().flatten() for v in tensors])


def loss(model, batch):
    predictions = model(batch["img"])
    values, _ = model.loss(batch, predictions)
    return values.sum()


def probe(work):
    checkpoint = work / "yolo11n.pt"
    meta = json.loads((work / "runs/adamw_001_s243/experiment.json").read_text())
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == meta["checkpoint_sha256"]
    assert (
        hashlib.sha256((work / "data/split.csv").read_bytes()).hexdigest() == meta["split_sha256"]
    )
    assert torch.cuda.is_available()
    trainer = DetectionTrainer(
        overrides=dict(
            SETTINGS,
            data=str(work / "data/full.yaml"),
            model=str(checkpoint),
            device=0,
            seed=243,
            project=str(work / "eval"),
            name="probe_setup",
            exist_ok=True,
            save=False,
            val=False,
        )
    )
    trainer.setup_model()
    model = trainer.model.to(trainer.device).float().train()
    trainer.set_model_attributes()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(".dfl." not in name)
    start = copy.deepcopy(model.state_dict())
    parameters = [p for p in model.parameters() if p.requires_grad]
    initial = flat(parameters)
    with (work / "data/split.csv").open() as f:
        stems = [r["source"] for r in csv.DictReader(f) if r["split"] == "train"]
    assert len(set(stems[:40])) == 40
    for block in range(5):
        batch = batch_from(work, stems[block * 8 : (block + 1) * 8], trainer.device)
        model.load_state_dict(start)
        model.zero_grad(set_to_none=True)
        before = loss(model, batch)
        before.backward()
        raw = torch.nn.utils.clip_grad_norm_(parameters, max_norm=10.0, error_if_nonfinite=True)
        grads = [p.grad.detach().clone() if p.grad is not None else None for p in parameters]
        gradient = flat(
            [g if g is not None else torch.zeros_like(p) for g, p in zip(grads, parameters)]
        )
        for rate in [0.0001, 0.001, 0.01]:
            for method in ["AdamW", "SGD"]:
                # Restore both parameters and batch-normalization buffers before every step.
                model.load_state_dict(start)
                assert torch.equal(initial, flat(parameters))
                optimizer = trainer.build_optimizer(
                    model,
                    name=method,
                    lr=rate,
                    momentum=SETTINGS["momentum"],
                    decay=SETTINGS["weight_decay"],
                )
                assert not optimizer.state
                for p, g in zip(parameters, grads):
                    p.grad = g.clone() if g is not None else None
                optimizer.step()
                delta = flat(parameters) - initial
                with torch.no_grad():
                    after = loss(model, batch)
                    cosine = torch.nn.functional.cosine_similarity(delta, -gradient, dim=0)
                yield dict(
                    batch=block + 1,
                    optimizer=method,
                    lr=rate,
                    raw_grad_l2=float(raw),
                    clipped_grad_l2=gradient.norm().item(),
                    weight_l2=initial.norm().item(),
                    update_l2=delta.norm().item(),
                    relative_step=(delta.norm() / initial.norm()).item(),
                    cosine_negative_gradient=cosine.item(),
                    loss_before=before.item(),
                    loss_after=after.item(),
                )
                del optimizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work.resolve()
    rows = list(probe(work))
    assert len(rows) == 30
    assert all(np.isfinite(v) for r in rows for k, v in r.items() if k != "optimizer")
    with (work / "eval/step_probe.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified five training batches and six independent updates per batch.")
