"""Motion to motion. Encode a window, sample a latent and reconstruct the window."""
import torch
from torch import nn
from torch.nn import functional as F


class Model(nn.Module):
    def __init__(self, inputs, outputs, frames, latent=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(inputs, 32), nn.ReLU(), nn.Flatten(), nn.Linear(frames * 32, 2 * latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, frames * 32), nn.Unflatten(1, (frames, 32)),
            nn.ReLU(),
        )
        self.sjs_head = nn.Linear(32, outputs)

    def forward(self, x):
        mean, log_var = self.encoder(x).chunk(2, dim=-1)
        log_var = log_var.clamp(-10, 6)
        z = mean
        if self.training:
            z = mean + torch.randn_like(mean) * (0.5 * log_var).exp()
        return self.sjs_head(self.decoder(z)), mean, log_var


def vae_loss(model, x, target, valid):
    prediction, mean, log_var = model(x)
    kl = 0.5 * (mean.square() + log_var.exp() - 1 - log_var).mean()
    return F.mse_loss(prediction[..., valid], target[..., valid]) + 0.01 * kl


if __name__ == "__main__":
    from common import run

    run(Model, "100style", objective=vae_loss)
