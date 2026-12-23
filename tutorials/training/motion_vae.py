"""Motion to motion. Encode a window, sample a latent and reconstruct the window."""
import torch
from torch import nn
from torch.nn import functional as F


class Model(nn.Module):
    def __init__(self, inputs, outputs, frames, latent=8):
        super().__init__()
        self.encoder = nn.Linear(frames * inputs, 2 * latent)
        self.decoder = nn.Linear(latent, frames * outputs)

    def forward(self, x):
        mean, log_var = self.encoder(x.flatten(1)).chunk(2, dim=-1)
        z = mean
        if self.training:
            z = mean + torch.randn_like(mean) * (0.5 * log_var).exp()
        return self.decoder(z).reshape_as(x), mean, log_var


def vae_loss(model, x, target):
    prediction, mean, log_var = model(x)
    kl = 0.5 * (mean.square() + log_var.exp() - 1 - log_var).mean()
    return F.mse_loss(prediction, target) + 0.01 * kl


if __name__ == "__main__":
    from common import run

    run(Model, objective=vae_loss)
