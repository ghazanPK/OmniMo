"""A take-level caption predicts one motion window."""
import torch
from torch import nn


def words(take):
    caption = take.entry.get("caption")
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError(f"{take.id} needs a caption describing the whole take.")
    return caption.lower().split()


class Caption:
    def __init__(self, train):
        vocab = sorted({word for take in train.takes for word in words(take)})
        self.ids = {word: i + 1 for i, word in enumerate(vocab)}

    def __call__(self, take, start, stop):
        counts = torch.zeros(len(self.ids) + 1)
        for word in words(take):
            counts[self.ids.get(word, 0)] += 1  # 0 is reserved for unseen words
        return counts / counts.sum()


class Model(nn.Module):
    def __init__(self, inputs, outputs, frames):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(inputs, 32), nn.ReLU(), nn.Linear(32, frames * outputs),
            nn.Unflatten(1, (frames, outputs)),
        )

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    from common import run

    run(Model, make_condition=Caption)
