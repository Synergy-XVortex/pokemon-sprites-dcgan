"""Download the Kaggle dataset, split it into train/test and build 32x32 RGB arrays.

Usage:
    python -m sprites_gan.prepare_data --download
    python -m sprites_gan.prepare_data --raw-dir path/to/manually/unzipped/dataset
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sprites_gan.utils import save_image_grid, uint8_images_to_tensor

# Pinned to the version used for the reported results, so that reruns see the same files.
KAGGLE_DATASET_HANDLE = "kvpratama/pokemon-images-dataset/versions/2"
KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/kvpratama/pokemon-images-dataset"

RESAMPLING_FILTERS = {
    "lanczos": Image.Resampling.LANCZOS,
    "box": Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR,
    "nearest": Image.Resampling.NEAREST,
}


def download_dataset(raw_dir: Path) -> Path:
    # Imported lazily so that the rest of the pipeline works without Kaggle installed.
    import kagglehub

    raw_dir.mkdir(parents=True, exist_ok=True)
    return Path(kagglehub.dataset_download(KAGGLE_DATASET_HANDLE, output_dir=str(raw_dir)))


def find_source_images(raw_dir: Path) -> list[Path]:
    """Return the transparent PNG sprites; the dataset's JPG copies are ignored."""
    paths = sorted(p for p in raw_dir.rglob("*.png") if p.is_file())
    if not paths:
        raise FileNotFoundError(
            f"No PNG image found under '{raw_dir}'. Download the dataset from "
            f"{KAGGLE_DATASET_URL} or run with --download."
        )
    return paths


def drop_exact_duplicates(paths: list[Path]) -> tuple[list[Path], list[str]]:
    """Keep the first file of each group of byte-identical files.

    Identical files on both sides of the split would make the test set look
    artificially close to the training set in the nearest-neighbour analysis.
    """
    seen_hashes: set[str] = set()
    unique_paths: list[Path] = []
    duplicate_names: list[str] = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            duplicate_names.append(path.name)
            continue
        seen_hashes.add(digest)
        unique_paths.append(path)
    return unique_paths, duplicate_names


def split_paths(
    paths: list[Path], test_fraction: float, seed: int
) -> tuple[list[Path], list[Path]]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(paths))
    num_test = max(1, round(len(paths) * test_fraction))
    test_indices = set(order[:num_test].tolist())
    train = [p for i, p in enumerate(paths) if i not in test_indices]
    test = [p for i, p in enumerate(paths) if i in test_indices]
    return train, test


def load_sprite(path: Path, size: int, resample: Image.Resampling) -> np.ndarray:
    """Composite the sprite on a white background and resize it to ``size`` x ``size``."""
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(background, rgba).convert("RGB")
    return np.asarray(rgb.resize((size, size), resample), dtype=np.uint8)


def build_array(paths: list[Path], size: int, resample: Image.Resampling) -> np.ndarray:
    return np.stack([load_sprite(p, size, resample) for p in paths])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="Download the dataset with kagglehub.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resample", choices=sorted(RESAMPLING_FILTERS), default="lanczos")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = download_dataset(args.raw_dir) if args.download else args.raw_dir

    all_paths = find_source_images(raw_dir)
    unique_paths, duplicate_names = drop_exact_duplicates(all_paths)
    # The split is made on file names, before any pixel transformation.
    train_paths, test_paths = split_paths(unique_paths, args.test_fraction, args.seed)

    resample = RESAMPLING_FILTERS[args.resample]
    train_images = build_array(train_paths, args.size, resample)
    test_images = build_array(test_paths, args.size, resample)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "train.npy", train_images)
    np.save(out_dir / "test.npy", test_images)

    split = {
        "train": [p.name for p in train_paths],
        "test": [p.name for p in test_paths],
    }
    (out_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    summary = {
        "source": KAGGLE_DATASET_URL,
        "kaggle_handle": KAGGLE_DATASET_HANDLE,
        "num_source_png": len(all_paths),
        "num_exact_duplicates_removed": len(duplicate_names),
        "duplicates_removed": duplicate_names,
        "num_train": len(train_paths),
        "num_test": len(test_paths),
        "image_size": args.size,
        "resample": args.resample,
        "test_fraction": args.test_fraction,
        "seed": args.seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    preview = uint8_images_to_tensor(train_images[:64])
    save_image_grid(preview, out_dir / "train_preview.png")

    print(json.dumps({k: v for k, v in summary.items() if k != "duplicates_removed"}, indent=2))


if __name__ == "__main__":
    main()
