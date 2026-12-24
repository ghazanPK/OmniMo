"""Predict one motion frame per pair of aligned audio features."""
import wave

import numpy as np
import torch
from torch import nn


def audio(take, start, stop):
    path = take.audio
    if path is None or not path.is_file():
        raise ValueError(f"Missing WAV for {take.id}. Check --raw-root and modalities.audio.path.")
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or rate < 2000:
            raise ValueError("Use mono PCM16 WAV at 2 kHz or higher.")
        # Round absolute take-local boundaries once, including the exclusive end.
        edges = np.rint(np.arange(start, stop + 1) * rate / take.fps).astype(int)
        if edges[-1] > wav.getnframes() or np.any(np.diff(edges) <= 0):
            raise ValueError(f"Check audio coverage and motion rate for {take.id}.")
        wav.setpos(int(edges[0]))
        data = wav.readframes(int(edges[-1] - edges[0]))
    samples = np.frombuffer(data, dtype="<i2") / 32768.0
    if len(samples) != edges[-1] - edges[0]:
        raise ValueError(f"Truncated WAV for {take.id}.")

    features = []
    for frame in np.split(samples, edges[1:-1] - edges[0]):
        spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame)))) / len(frame)
        hz = np.fft.rfftfreq(len(frame), 1 / rate)
        features.append([np.linalg.norm(spectrum[hz < 500]), np.linalg.norm(spectrum[hz >= 500])])
    # A fixed gain keeps the small tone magnitudes near unit scale.
    return torch.tensor(features, dtype=torch.float32) * 10


class Model(nn.Module):
    def __init__(self, inputs, outputs, frames):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, 32), nn.ReLU())
        self.sjs_head = nn.Linear(32, outputs)

    def forward(self, x):
        return self.sjs_head(self.net(x))  # Apply the same two layers at each frame.


if __name__ == "__main__":
    from common import run

    run(Model, "beat", make_condition=lambda train: audio)
