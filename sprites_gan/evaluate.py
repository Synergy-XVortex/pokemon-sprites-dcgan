"""Evaluate a trained run: novelty (nearest neighbours) and diversity, plus result figures.

All distances are per-pixel RMSE on RGB values scaled to [0, 1]:
0 means identical images, 1 means opposite colours on every pixel.

Usage:
    python -m sprites_gan.evaluate --run runs/baseline
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from sprites_gan.inference import generate_images, load_generator
from sprites_gan.utils import get_device, save_image_grid, uint8_images_to_tensor

# Fixed so that every run is evaluated on the same latent vectors (and never on the training noise).
EVALUATION_SEED = 2027
NUM_NEIGHBOURS_SHOWN = 3
NUM_ROWS_IN_NEIGHBOUR_FIGURE = 10
# A generated sprite counts as a suspected copy when it is closer to the training set
# than this percentile of the (unseen) test sprites are.
COPY_PERCENTILE = 5.0


def flatten_unit_range(images: torch.Tensor) -> torch.Tensor:
    """(N, 3, H, W) images in [-1, 1] -> (N, 3*H*W) vectors in [0, 1]."""
    return ((images + 1.0) / 2.0).flatten(start_dim=1)


def pairwise_rmse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.cdist(a, b) / np.sqrt(a.size(1))


def nearest_neighbours(queries: torch.Tensor, references: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    distances = pairwise_rmse(flatten_unit_range(queries), flatten_unit_range(references))
    return distances.topk(k, dim=1, largest=False)


def mean_pairwise_distance(images: torch.Tensor) -> float:
    distances = pairwise_rmse(flatten_unit_range(images), flatten_unit_range(images))
    num = images.size(0)
    # Exclude the zero diagonal (distance of each image to itself).
    return float(distances.sum() / (num * (num - 1)))


def summarise(values: torch.Tensor) -> dict[str, float]:
    array = values.numpy()
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p05": float(np.percentile(array, 5)),
        "p95": float(np.percentile(array, 95)),
        "min": float(array.min()),
    }


def save_neighbour_figure(
    generated: torch.Tensor, references: torch.Tensor, indices: torch.Tensor, path: Path
) -> None:
    """Each row: one generated sprite followed by its closest training sprites."""
    rows = []
    for row in range(min(NUM_ROWS_IN_NEIGHBOUR_FIGURE, generated.size(0))):
        rows.append(generated[row : row + 1])
        rows.append(references[indices[row]])
    save_image_grid(torch.cat(rows), path, nrow=1 + NUM_NEIGHBOURS_SHOWN, upscale=4)


def save_distance_histogram(generated: torch.Tensor, test: torch.Tensor, threshold: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, max(generated.max().item(), test.max().item()) * 1.05, 40)
    ax.hist(test.numpy(), bins=bins, alpha=0.6, density=True, label="Real test sprites")
    ax.hist(generated.numpy(), bins=bins, alpha=0.6, density=True, label="Generated sprites")
    ax.axvline(threshold, color="black", linestyle="--", label=f"Copy threshold (test p{COPY_PERCENTILE:g})")
    ax.set_xlabel("RMSE to nearest training sprite (incl. mirrored)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate_run(run_dir: Path, results_root: Path, num_samples: int) -> dict:
    device = get_device()
    generator, config = load_generator(run_dir / "generator.pt", device)
    out_dir = results_root / config.name
    out_dir.mkdir(parents=True, exist_ok=True)

    processed_dir = Path(config.data.processed_dir)
    train = uint8_images_to_tensor(np.load(processed_dir / "train.npy"))
    test = uint8_images_to_tensor(np.load(processed_dir / "test.npy"))
    # The generator may have learned mirrored copies when trained with flips, so they count as training data.
    train_references = torch.cat([train, train.flip(dims=[3])])

    generated = generate_images(generator, num_samples, EVALUATION_SEED)

    generated_distances, generated_indices = nearest_neighbours(generated, train_references, NUM_NEIGHBOURS_SHOWN)
    test_distances, _ = nearest_neighbours(test, train_references, 1)
    generated_nn = generated_distances[:, 0]
    test_nn = test_distances[:, 0]
    copy_threshold = float(np.percentile(test_nn.numpy(), COPY_PERCENTILE))

    # Generated and test diversity are computed on sets of the same size so that they are directly comparable.
    diversity_size = min(test.size(0), generated.size(0))
    metrics = {
        "run": config.name,
        "num_generated": num_samples,
        "evaluation_seed": EVALUATION_SEED,
        "nearest_train_distance": {
            "generated": summarise(generated_nn),
            "test_reference": summarise(test_nn),
        },
        "copy_threshold": copy_threshold,
        "suspected_copy_rate": float((generated_nn < copy_threshold).float().mean()),
        "diversity_mean_pairwise_distance": {
            "generated": mean_pairwise_distance(generated[:diversity_size]),
            "test": mean_pairwise_distance(test[:diversity_size]),
            "train": mean_pairwise_distance(train),
            "set_size": diversity_size,
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # The first 64 samples of the fixed evaluation seed: shown as they are, not hand-picked.
    save_image_grid(generated[:64], out_dir / "samples_unselected.png", nrow=8, upscale=4)
    save_image_grid(test[:64], out_dir / "real_test_sprites.png", nrow=8, upscale=4)
    save_neighbour_figure(generated, train_references, generated_indices, out_dir / "nearest_neighbours.png")
    save_distance_histogram(generated_nn, test_nn, copy_threshold, out_dir / "nearest_distance_histogram.png")
    copy_run_artifacts(run_dir, out_dir)
    print(json.dumps(metrics, indent=2))
    return metrics


def copy_run_artifacts(run_dir: Path, out_dir: Path) -> None:
    """Copy the small files worth committing; full checkpoints stay in runs/."""
    for name in ["generator.pt", "config.yaml", "run_info.json", "loss_curves.png", "training_log.csv"]:
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, out_dir / name)
    samples_dir = run_dir / "samples"
    if samples_dir.exists():
        shutil.copytree(samples_dir, out_dir / "training_progress", dirs_exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="Run directory produced by training.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--num", type=int, default=1000, help="Number of generated sprites to evaluate.")
    args = parser.parse_args()
    evaluate_run(args.run, args.results_dir, args.num)


if __name__ == "__main__":
    main()
