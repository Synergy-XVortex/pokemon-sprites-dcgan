"""Shared helpers: seeding, device selection and image conversion/saving."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Required by some CUDA kernels when deterministic algorithms are requested.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return "CPU"


def uint8_images_to_tensor(images: np.ndarray) -> torch.Tensor:
    """Convert (N, H, W, 3) uint8 images to (N, 3, H, W) float tensors in [-1, 1]."""
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float()
    return tensor / 127.5 - 1.0


def tensor_to_uint8_images(tensor: torch.Tensor) -> np.ndarray:
    """Inverse of :func:`uint8_images_to_tensor`."""
    images = ((tensor.detach().cpu().clamp(-1, 1) + 1.0) * 127.5).round()
    return images.permute(0, 2, 3, 1).to(torch.uint8).numpy()


def save_image_grid(
    images: torch.Tensor,
    path: str | Path,
    nrow: int = 8,
    upscale: int = 4,
    padding: int = 2,
) -> None:
    """Save a grid of [-1, 1] images, upscaled with nearest neighbour to keep pixels crisp."""
    grid = make_grid(images.detach().cpu(), nrow=nrow, padding=padding, pad_value=1.0)
    grid_image = Image.fromarray(tensor_to_uint8_images(grid.unsqueeze(0))[0])
    if upscale > 1:
        size = (grid_image.width * upscale, grid_image.height * upscale)
        grid_image = grid_image.resize(size, Image.Resampling.NEAREST)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    grid_image.save(path)
