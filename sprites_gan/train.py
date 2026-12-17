"""Train the DCGAN on the preprocessed sprites.

Usage:
    python -m sprites_gan.train --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sprites_gan.config import ExperimentConfig
from sprites_gan.diff_augment import diff_augment, parse_policy
from sprites_gan.model import Discriminator, Generator, count_parameters, init_dcgan_weights
from sprites_gan.plots import plot_loss_curves
from sprites_gan.utils import (
    describe_device,
    get_device,
    save_image_grid,
    set_seed,
    uint8_images_to_tensor,
)

LOG_COLUMNS = ["epoch", "step", "loss_d", "loss_g", "d_real", "d_fake"]


def load_training_images(processed_dir: str | Path, device: torch.device) -> torch.Tensor:
    """The dataset is tiny (< 1 MB at 32x32), so it is kept on the device as one tensor."""
    path = Path(processed_dir) / "train.npy"
    if not path.exists():
        raise FileNotFoundError(f"'{path}' not found: run `python -m sprites_gan.prepare_data` first.")
    return uint8_images_to_tensor(np.load(path)).to(device)


def iterate_batches(
    images: torch.Tensor, batch_size: int, horizontal_flip: bool, rng: torch.Generator
) -> list[torch.Tensor]:
    """Shuffle and batch the images, dropping the last incomplete batch to keep BatchNorm stable."""
    order = torch.randperm(images.size(0), generator=rng).to(images.device)
    batches = []
    for start in range(0, images.size(0) - batch_size + 1, batch_size):
        batch = images[order[start : start + batch_size]]
        if horizontal_flip:
            flip_mask = (torch.rand(batch.size(0), generator=rng) < 0.5).to(images.device)
            batch = torch.where(flip_mask.view(-1, 1, 1, 1), batch.flip(dims=[3]), batch)
        batches.append(batch)
    return batches


def train(config: ExperimentConfig) -> Path:
    set_seed(config.seed, config.deterministic)
    device = get_device()
    run_dir = config.run_dir
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    config.save_yaml(run_dir / "config.yaml")

    images = load_training_images(config.data.processed_dir, device)
    tcfg = config.training
    if images.size(0) < tcfg.batch_size:
        raise ValueError(f"Batch size {tcfg.batch_size} is larger than the training set ({images.size(0)}).")

    generator = Generator(config.model.latent_dim, config.model.generator_features).to(device)
    discriminator = Discriminator(config.model.discriminator_features).to(device)
    generator.apply(init_dcgan_weights)
    discriminator.apply(init_dcgan_weights)

    optimizer_g = torch.optim.Adam(
        generator.parameters(), lr=tcfg.learning_rate_generator, betas=(tcfg.adam_beta1, tcfg.adam_beta2)
    )
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(), lr=tcfg.learning_rate_discriminator, betas=(tcfg.adam_beta1, tcfg.adam_beta2)
    )
    criterion = nn.BCEWithLogitsLoss()
    policy = config.data.diff_augment_policy
    parse_policy(policy)  # Fail before training starts if the policy has a typo.

    def discriminate(batch: torch.Tensor) -> torch.Tensor:
        # Real and fake images go through the same augmentation, in both the D and the G steps.
        return discriminator(diff_augment(batch, policy))

    batch_rng = torch.Generator().manual_seed(config.seed)
    # The same latent vectors are rendered at every checkpoint to visualise progress.
    fixed_noise = generator.sample_latent(tcfg.num_fixed_samples, torch.Generator().manual_seed(config.seed + 1))

    print(
        f"[{config.name}] device={describe_device(device)} train_images={images.size(0)} "
        f"G_params={count_parameters(generator):,} D_params={count_parameters(discriminator):,}"
    )

    log_path = run_dir / "training_log.csv"
    start_time = time.perf_counter()
    step = 0
    with open(log_path, "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(LOG_COLUMNS)

        for epoch in range(1, tcfg.epochs + 1):
            generator.train()
            discriminator.train()
            for real in iterate_batches(images, tcfg.batch_size, config.data.horizontal_flip, batch_rng):
                batch_size = real.size(0)
                real_targets = torch.full((batch_size,), tcfg.real_label, device=device)
                fake_targets = torch.zeros(batch_size, device=device)

                # Discriminator step: maximise log D(x) + log(1 - D(G(z))).
                fake = generator(generator.sample_latent(batch_size))
                logits_real = discriminate(real)
                logits_fake = discriminate(fake.detach())
                loss_d = criterion(logits_real, real_targets) + criterion(logits_fake, fake_targets)
                optimizer_d.zero_grad(set_to_none=True)
                loss_d.backward()
                optimizer_d.step()

                # Generator step, non-saturating loss: maximise log D(G(z)).
                logits_fake_for_g = discriminate(fake)
                loss_g = criterion(logits_fake_for_g, torch.ones(batch_size, device=device))
                optimizer_g.zero_grad(set_to_none=True)
                loss_g.backward()
                optimizer_g.step()

                step += 1
                writer.writerow(
                    [
                        epoch,
                        step,
                        f"{loss_d.item():.5f}",
                        f"{loss_g.item():.5f}",
                        f"{torch.sigmoid(logits_real).mean().item():.5f}",
                        f"{torch.sigmoid(logits_fake).mean().item():.5f}",
                    ]
                )

            is_last_epoch = epoch == tcfg.epochs
            if epoch % tcfg.sample_every_epochs == 0 or epoch == 1 or is_last_epoch:
                generator.eval()
                with torch.no_grad():
                    save_image_grid(generator(fixed_noise), run_dir / "samples" / f"epoch_{epoch:04d}.png")
                print(f"[{config.name}] epoch {epoch}/{tcfg.epochs} loss_D={loss_d.item():.3f} loss_G={loss_g.item():.3f}")
            if epoch % tcfg.checkpoint_every_epochs == 0 or is_last_epoch:
                save_checkpoint(generator, discriminator, config, epoch, run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt")

    elapsed_seconds = time.perf_counter() - start_time
    final_checkpoint = run_dir / "generator.pt"
    save_generator(generator, config, tcfg.epochs, final_checkpoint)
    plot_loss_curves(log_path, run_dir / "loss_curves.png", title=config.name)
    write_run_info(run_dir, config, device, images.size(0), step, elapsed_seconds)
    print(f"[{config.name}] done in {elapsed_seconds / 60:.1f} min -> {final_checkpoint}")
    return final_checkpoint


def save_checkpoint(
    generator: Generator, discriminator: Discriminator, config: ExperimentConfig, epoch: int, path: Path
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "config": config.to_dict(),
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
        },
        path,
    )


def save_generator(generator: Generator, config: ExperimentConfig, epoch: int, path: Path) -> None:
    """Save only what inference needs (about 4 MB), small enough to commit with the results."""
    torch.save({"epoch": epoch, "config": config.to_dict(), "generator": generator.state_dict()}, path)


def write_run_info(
    run_dir: Path, config: ExperimentConfig, device: torch.device, num_images: int, steps: int, seconds: float
) -> None:
    info = {
        "name": config.name,
        "seed": config.seed,
        "device": describe_device(device),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "num_train_images": num_images,
        "optimizer_steps": steps,
        "training_minutes": round(seconds / 60, 2),
    }
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="Override the number of epochs (e.g. for a quick smoke test).")
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config)
    if args.epochs is not None:
        config.training.epochs = args.epochs
    train(config)


if __name__ == "__main__":
    main()
