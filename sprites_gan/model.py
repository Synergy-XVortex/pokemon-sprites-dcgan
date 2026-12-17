"""DCGAN generator and discriminator for 32x32 RGB images (Radford et al., 2016)."""

from __future__ import annotations

import torch
from torch import nn


class Generator(nn.Module):
    """Maps a latent vector z ~ N(0, I) to a 3x32x32 image in [-1, 1].

    Spatial size doubles at each transposed convolution: 1 -> 4 -> 8 -> 16 -> 32.
    """

    def __init__(self, latent_dim: int, base_features: int = 64) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        f = base_features
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, f * 4, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(f * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(f * 4, f * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(f * 2, f, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(f, 3, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.view(z.size(0), self.latent_dim, 1, 1))

    def sample_latent(self, num_samples: int, generator: torch.Generator | None = None) -> torch.Tensor:
        device = next(self.parameters()).device
        if generator is None:
            return torch.randn(num_samples, self.latent_dim, device=device)
        # Drawing on the CPU from a seeded generator gives the same latents on any device.
        return torch.randn(num_samples, self.latent_dim, generator=generator).to(device)


class Discriminator(nn.Module):
    """Maps a 3x32x32 image to one real/fake logit (no sigmoid: BCEWithLogitsLoss is used)."""

    def __init__(self, base_features: int = 64) -> None:
        super().__init__()
        f = base_features
        self.net = nn.Sequential(
            # No batch norm on the first layer, as recommended in the DCGAN paper.
            nn.Conv2d(3, f, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(f, f * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(f * 2, f * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(f * 4, 1, kernel_size=4, stride=1, padding=0, bias=False),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images).view(-1)


def init_dcgan_weights(module: nn.Module) -> None:
    """Initialisation from the DCGAN paper: N(0, 0.02) for convolutions, N(1, 0.02) for BN scales."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, mean=1.0, std=0.02)
        nn.init.zeros_(module.bias)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
