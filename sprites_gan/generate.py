"""Generate new sprites from a trained generator.

Usage:
    python -m sprites_gan.generate --checkpoint results/baseline/generator.pt --num 64 --seed 0
    python -m sprites_gan.generate --checkpoint results/baseline/generator.pt --interpolate 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from sprites_gan.inference import generate_images, interpolate_latents, load_generator
from sprites_gan.utils import get_device, save_image_grid, tensor_to_uint8_images


def save_individual_sprites(images, out_dir: Path, upscale: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, array in enumerate(tensor_to_uint8_images(images)):
        sprite = Image.fromarray(array)
        sprite = sprite.resize((sprite.width * upscale, sprite.height * upscale), Image.Resampling.NEAREST)
        sprite.save(out_dir / f"sprite_{index:04d}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num", type=int, default=64, help="Number of sprites to generate.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--nrow", type=int, default=8)
    parser.add_argument("--upscale", type=int, default=4, help="Nearest-neighbour upscaling factor for saved files.")
    parser.add_argument("--save-individual", action="store_true", help="Also save each sprite as its own PNG.")
    parser.add_argument(
        "--interpolate", type=int, metavar="PAIRS", default=0,
        help="Instead of random samples, interpolate between PAIRS pairs of latent vectors.",
    )
    parser.add_argument("--steps", type=int, default=10, help="Interpolation steps per pair.")
    args = parser.parse_args()

    generator, _ = load_generator(args.checkpoint, get_device())

    if args.interpolate > 0:
        images = interpolate_latents(generator, args.interpolate, args.steps, args.seed)
        path = args.out_dir / f"interpolation_seed{args.seed}.png"
        save_image_grid(images, path, nrow=args.steps, upscale=args.upscale)
    else:
        images = generate_images(generator, args.num, args.seed)
        path = args.out_dir / f"samples_seed{args.seed}.png"
        save_image_grid(images, path, nrow=args.nrow, upscale=args.upscale)
        if args.save_individual:
            save_individual_sprites(images, args.out_dir / f"sprites_seed{args.seed}", args.upscale)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
