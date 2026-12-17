"""Figures for training curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Render to files only; no display is needed.
import matplotlib.pyplot as plt
import numpy as np


def _read_log(log_path: str | Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(log_path, delimiter=",", names=True)
    return {name: np.atleast_1d(data[name]) for name in data.dtype.names}


def _per_epoch_mean(epochs: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_epochs = np.unique(epochs)
    means = np.array([values[epochs == e].mean() for e in unique_epochs])
    return unique_epochs, means


def plot_loss_curves(log_path: str | Path, out_path: str | Path, title: str = "") -> None:
    """Plot per-epoch mean losses and discriminator outputs from a training log."""
    log = _read_log(log_path)
    fig, (ax_loss, ax_prob) = plt.subplots(1, 2, figsize=(11, 4))

    for column, label in [("loss_d", "Discriminator"), ("loss_g", "Generator")]:
        ax_loss.plot(*_per_epoch_mean(log["epoch"], log[column]), label=label)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("BCE loss (epoch mean)")
    ax_loss.set_title("Losses")
    ax_loss.legend()

    for column, label in [("d_real", "D(x) on real"), ("d_fake", "D(G(z)) on fake")]:
        ax_prob.plot(*_per_epoch_mean(log["epoch"], log[column]), label=label)
    ax_prob.set_xlabel("Epoch")
    ax_prob.set_ylabel("Mean discriminator output")
    ax_prob.set_ylim(0, 1)
    ax_prob.set_title("Discriminator outputs")
    ax_prob.legend()

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_loss_comparison(log_paths: dict[str, Path], out_path: str | Path) -> None:
    """Overlay the generator and discriminator losses of several runs."""
    fig, (ax_d, ax_g) = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for name, log_path in log_paths.items():
        log = _read_log(log_path)
        ax_d.plot(*_per_epoch_mean(log["epoch"], log["loss_d"]), label=name)
        ax_g.plot(*_per_epoch_mean(log["epoch"], log["loss_g"]), label=name)
    ax_d.set_title("Discriminator loss")
    ax_g.set_title("Generator loss")
    for ax in (ax_d, ax_g):
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
