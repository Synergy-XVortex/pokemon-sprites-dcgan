"""Loading a trained generator and sampling from it."""

from __future__ import annotations

from pathlib import Path

import torch

from sprites_gan.config import ExperimentConfig
from sprites_gan.model import Generator


def load_generator(checkpoint_path: str | Path, device: torch.device) -> tuple[Generator, ExperimentConfig]:
    # weights_only=True refuses arbitrary pickled objects; checkpoints hold tensors and plain dicts.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = ExperimentConfig.from_dict(checkpoint["config"])
    generator = Generator(config.model.latent_dim, config.model.generator_features).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    return generator, config


@torch.no_grad()
def generate_images(generator: Generator, num_samples: int, seed: int, batch_size: int = 256) -> torch.Tensor:
    """Generate ``num_samples`` images in [-1, 1]; the same seed always gives the same images."""
    rng = torch.Generator().manual_seed(seed)
    batches = []
    remaining = num_samples
    while remaining > 0:
        size = min(batch_size, remaining)
        batches.append(generator(generator.sample_latent(size, rng)).cpu())
        remaining -= size
    return torch.cat(batches)


@torch.no_grad()
def interpolate_latents(
    generator: Generator, num_pairs: int, steps: int, seed: int
) -> torch.Tensor:
    """Linear interpolation between pairs of random latent vectors, one row per pair."""
    rng = torch.Generator().manual_seed(seed)
    start = generator.sample_latent(num_pairs, rng)
    end = generator.sample_latent(num_pairs, rng)
    weights = torch.linspace(0, 1, steps, device=start.device).view(1, steps, 1)
    latents = (1 - weights) * start.unsqueeze(1) + weights * end.unsqueeze(1)
    return generator(latents.reshape(num_pairs * steps, -1)).cpu()
