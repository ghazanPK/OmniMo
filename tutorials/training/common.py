"""Shared window preparation and CPU training loop for the three examples."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import omnimo as om

# Use joints whose rotations are known in every example take. Order defines the target.
JOINTS = ("LeftUpperArm", "RightUpperArm")


class Pairs(Dataset):
    def __init__(self, dataset, frames, condition=None):
        self.windows = dataset.to_torch(window=frames, stride=frames, include=("rotations",))
        if not len(self.windows):
            raise ValueError("No complete windows. Check the split, cuts and frame count.")
        self.condition = condition

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        take, start, stop = self.windows.index[i]  # take-local, stop excluded
        columns = [take.group.joints.index(name) for name in JOINTS]
        rotations = self.windows[i]["rotations"][:, columns]
        motion = rotations.flatten(1)  # [frames, 6 * joints]
        x = motion if self.condition is None else self.condition(take, start, stop)
        return x, motion


def mse(model, x, target):
    return F.mse_loss(model(x), target)


def epoch(model, loader, objective, optimizer=None):
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(model.training):
        for x, target in loader:
            loss = objective(model, x, target)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss. Inspect the input batch and model.")
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(target)
    return total / len(loader.dataset)


def run(model_class, make_condition=None, objective=mse):
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Processed OmniMo tree with train and val splits")
    parser.add_argument("--raw-root", type=Path, help="Base for relative WAV paths")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Choose at least one epoch.")
    torch.manual_seed(7)
    raw = args.raw_root or args.root / "raw"
    train = om.load_dataset(args.root, split="train", raw_root=raw)
    val = om.load_dataset(args.root, split="val", raw_root=raw)
    if len({t.fps for ds in (train, val) for t in ds.takes}) != 1:
        raise ValueError("Use one motion rate. Resample before pooling takes.")

    # Fit any vocabulary or learned preprocessing on the training split only.
    condition = make_condition(train) if make_condition else None
    training = Pairs(train, args.frames, condition)
    validation = Pairs(val, args.frames, condition)
    batches = DataLoader(training, batch_size=8, shuffle=True)
    held_out = DataLoader(validation, batch_size=8)
    x, y = training[0]
    print(f"Windows: {len(training)} train, {len(validation)} val")
    print(f"One example: {tuple(x.shape)} -> {tuple(y.shape)}")

    model = model_class(x.shape[-1], y.shape[-1], args.frames)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for step in range(args.epochs):
        loss = epoch(model, batches, objective, optimizer)
        score = epoch(model, held_out, objective)
        print(f"Epoch {step + 1}  train={loss:.5f}  val={score:.5f}")
