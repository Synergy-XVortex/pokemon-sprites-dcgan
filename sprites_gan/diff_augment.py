"""Differentiable augmentation (DiffAugment) for training GANs on small datasets.

Zhao et al., "Differentiable Augmentation for Data-Efficient GAN Training", NeurIPS 2020.

The same random transformations are applied to real *and* generated images every time
they are shown to the discriminator, in both the discriminator and the generator steps.
Because every operation is differentiable, gradients still flow back to the generator.
The discriminator can no longer memorise the few training images pixel by pixel, while
the generator is not pushed to produce augmented-looking images (unlike augmenting only
the real data).

Images are expected in [-1, 1] with shape (N, C, H, W).
"""

from __future__ import annotations

import torch

# The sprites sit on a white background, so pixels shifted in by translation are white.
BACKGROUND_VALUE = 1.0
TRANSLATION_RATIO = 0.125
CUTOUT_RATIO = 0.5


def _uniform(batch: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return torch.empty(batch.size(0), 1, 1, 1, device=batch.device).uniform_(low, high)


def random_color(images: torch.Tensor) -> torch.Tensor:
    """Random brightness, saturation and contrast, one draw per image."""
    images = images + _uniform(images, -0.5, 0.5)
    channel_mean = images.mean(dim=1, keepdim=True)
    images = (images - channel_mean) * _uniform(images, 0.0, 2.0) + channel_mean
    pixel_mean = images.mean(dim=[1, 2, 3], keepdim=True)
    return (images - pixel_mean) * _uniform(images, 0.5, 1.5) + pixel_mean


def random_translation(images: torch.Tensor, ratio: float = TRANSLATION_RATIO) -> torch.Tensor:
    """Shift each image by up to ``ratio`` of its size in x and y, filling with background."""
    batch, _, height, width = images.shape
    max_shift_y, max_shift_x = int(height * ratio + 0.5), int(width * ratio + 0.5)
    shift_y = torch.randint(-max_shift_y, max_shift_y + 1, (batch, 1, 1), device=images.device)
    shift_x = torch.randint(-max_shift_x, max_shift_x + 1, (batch, 1, 1), device=images.device)

    rows = torch.arange(height, device=images.device).view(1, height, 1)
    cols = torch.arange(width, device=images.device).view(1, 1, width)
    # Source coordinates in the padded image; padding by the max shift keeps them in range.
    source_rows = (rows - shift_y + max_shift_y).expand(batch, height, width)
    source_cols = (cols - shift_x + max_shift_x).expand(batch, height, width)

    padded = torch.nn.functional.pad(
        images, [max_shift_x, max_shift_x, max_shift_y, max_shift_y], value=BACKGROUND_VALUE
    )
    batch_index = torch.arange(batch, device=images.device).view(batch, 1, 1).expand(batch, height, width)
    # Advanced indexing on (batch, row, col) returns (N, H, W, C); move channels back.
    return padded.permute(0, 2, 3, 1)[batch_index, source_rows, source_cols].permute(0, 3, 1, 2)


def random_cutout(images: torch.Tensor, ratio: float = CUTOUT_RATIO) -> torch.Tensor:
    """Zero out one random square of side ``ratio`` x image size per image."""
    batch, _, height, width = images.shape
    cut_h, cut_w = int(height * ratio + 0.5), int(width * ratio + 0.5)
    # The square's centre may lie near the border, so part of it can fall outside the image.
    centre_y = torch.randint(0, height + (1 - cut_h % 2), (batch, 1, 1), device=images.device)
    centre_x = torch.randint(0, width + (1 - cut_w % 2), (batch, 1, 1), device=images.device)
    rows = torch.arange(height, device=images.device).view(1, height, 1)
    cols = torch.arange(width, device=images.device).view(1, 1, width)
    inside_y = (rows >= centre_y - cut_h // 2) & (rows < centre_y - cut_h // 2 + cut_h)
    inside_x = (cols >= centre_x - cut_w // 2) & (cols < centre_x - cut_w // 2 + cut_w)
    keep_mask = ~(inside_y & inside_x)
    return images * keep_mask.unsqueeze(1).to(images.dtype)


AUGMENTATIONS = {
    "color": random_color,
    "translation": random_translation,
    "cutout": random_cutout,
}


def parse_policy(policy: str) -> list[str]:
    names = [name.strip() for name in policy.split(",") if name.strip()]
    unknown = [name for name in names if name not in AUGMENTATIONS]
    if unknown:
        raise ValueError(f"Unknown DiffAugment operation(s) {unknown}; choose from {sorted(AUGMENTATIONS)}.")
    return names


def diff_augment(images: torch.Tensor, policy: str) -> torch.Tensor:
    """Apply the comma-separated operations of ``policy`` in order (empty policy: no-op)."""
    for name in parse_policy(policy):
        images = AUGMENTATIONS[name](images)
    return images
