"""Shared window preparation and CPU training loop for the three examples."""
import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import omnimo as om
from omnimo.core._kinematics import forward_kinematics, static_offsets_to_translations
from omnimo.core._rotation_utils import sixd_to_rotmat
from omnimo.mira import export_mira
from omnimo.parsers.datasets import PARSERS
from omnimo.sjs import SJS_YAML

if __package__:
    from .sources import load_splits
else:
    from sources import load_splits


class Pairs(Dataset):
    def __init__(self, dataset, frames, condition=None):
        rig = om.Skeleton.from_yaml(SJS_YAML)
        names = [j.name for j in rig.joint_list]
        for group in dataset.groups:
            if group.joints != names or not np.array_equal(group.parents, rig.parent_indices()):
                raise ValueError(f"{group.id} does not use the shared 52-joint skeleton.")
        # Keep every SJS slot, but exclude rest defaults from the loss.
        parser = PARSERS.get(dataset.name)
        mapped = parser.SJS_MAPPING.values() if parser else names
        self.valid = torch.tensor([j in mapped for j in names for _ in range(6)] + [True] * 3)
        self.windows = dataset.to_torch(window=frames, stride=frames)
        if not len(self.windows):
            raise ValueError("No complete windows. Check the split, cuts and frame count.")
        self.condition = condition

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        take, start, stop = self.windows.index[i]  # take-local, stop excluded
        sample = self.windows[i]
        # Remove the arbitrary starting location while preserving the root path.
        root = sample["root"] - sample["root"][0]
        motion = torch.cat((sample["rotations"].flatten(1), root), dim=1)
        motion[:, ~self.valid] = 0
        x = motion if self.condition is None else self.condition(take, start, stop)
        return x, motion


def mse(model, x, target, valid):
    return F.mse_loss(model(x)[..., valid], target[..., valid])


def epoch(model, loader, objective, limit, optimizer=None):
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(model.training):
        count = 0
        for x, target in islice(loader, limit):
            loss = objective(model, x, target, loader.dataset.valid)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss. Inspect the input batch and model.")
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(target)
            count += len(target)
    return total / count


@torch.no_grad()
def predict_clip(model, validation):
    """Decode the first held-out prediction without borrowing the target motion."""
    model.eval()
    x, _ = validation[0]
    result = model(x[None])
    prediction = (result[0] if isinstance(result, tuple) else result)[0].cpu().numpy()
    take, start, stop = validation.windows.index[0]
    clip = take.clip(start, stop)
    rotations = prediction[:, :-3].reshape(len(clip), 52, 6)
    valid = validation.valid[:-3:6].numpy()
    clip.poses[:] = np.eye(3)
    clip.poses[:, valid] = sixd_to_rotmat(rotations[:, valid])
    offsets = static_offsets_to_translations(take.group.offsets, len(clip))
    offsets[:, 0] = prediction[:, -3:] - prediction[0, -3:]
    clip.positions, _ = forward_kinematics(clip.poses, offsets, take.group.parents)
    return clip


def run(model_class, corpus, make_condition=None, objective=mse):
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help=f"Processed {corpus} tree or generated demo")
    if corpus == "amass":
        parser.add_argument("--humanml3d", type=Path, help="HumanML3D overlay for this AMASS tree")
    else:
        parser.add_argument("--train-groups", nargs="+", help="Training styles or speakers")
        parser.add_argument("--val-groups", nargs="+", help="Held-out styles or speakers")
    if corpus == "beat":
        parser.add_argument("--raw-root", type=Path, help="Parent of the BEAT English folder")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-batches", type=int, help="Limit each pass for a quick check")
    parser.add_argument("--mira", type=Path, help="Original local Mira GLB")
    parser.add_argument("--out", type=Path, help="New animated .glb for the first validation prediction")
    args = parser.parse_args()
    if (args.mira is None) != (args.out is None):
        parser.error("Use --mira MODEL.glb and --out PREDICTION.glb together.")
    if min(args.frames, args.epochs, 1 if args.max_batches is None else args.max_batches) < 1:
        parser.error("Frames, epochs and batch limits must be positive.")
    torch.manual_seed(7)
    train, val = load_splits(args, corpus)
    if not train.takes or not val.takes:
        raise ValueError("Both splits need usable takes. Check your groups and caption lengths.")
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
    print(f"Scored features: {int(training.valid.sum())} of {y.shape[-1]}")

    model = model_class(x.shape[-1], y.shape[-1], args.frames)
    # Begin the example decoders near a plausible pose instead of random joint axes.
    if hasattr(model, "sjs_head"):
        with torch.no_grad():
            model.sjs_head.weight.zero_()
            model.sjs_head.bias.view(-1, y.shape[-1])[:] = y.mean(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for step in range(args.epochs):
        loss = epoch(model, batches, objective, args.max_batches, optimizer)
        score = epoch(model, held_out, objective, args.max_batches)
        print(f"Epoch {step + 1}  train={loss:.5f}  val={score:.5f}")
    if args.mira:
        print(export_mira(predict_clip(model, validation), args.mira, args.out))
