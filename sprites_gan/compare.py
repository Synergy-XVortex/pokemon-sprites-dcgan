"""Compare evaluated runs side by side (metrics table and loss curves).

Usage:
    python -m sprites_gan.compare results/baseline results/latent_16 results/no_flip
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sprites_gan.config import ExperimentConfig
from sprites_gan.plots import plot_loss_comparison

TABLE_HEADER = (
    "| Run | Latent dim | Flip | DiffAugment | Epochs | Train time (min) | NN dist. generated (median) "
    "| NN dist. test (median) | Suspected copies | Diversity generated / test |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
)


def table_row(result_dir: Path) -> str:
    metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
    config = ExperimentConfig.from_yaml(result_dir / "config.yaml")
    run_info_path = result_dir / "run_info.json"
    minutes = json.loads(run_info_path.read_text(encoding="utf-8"))["training_minutes"] if run_info_path.exists() else "?"
    nn = metrics["nearest_train_distance"]
    diversity = metrics["diversity_mean_pairwise_distance"]
    return (
        f"| {metrics['run']} | {config.model.latent_dim} | {config.data.horizontal_flip} "
        f"| {config.data.diff_augment_policy or '-'} "
        f"| {config.training.epochs} | {minutes} "
        f"| {nn['generated']['median']:.3f} | {nn['test_reference']['median']:.3f} "
        f"| {metrics['suspected_copy_rate']:.1%} "
        f"| {diversity['generated']:.3f} / {diversity['test']:.3f} |\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dirs", type=Path, nargs="+", help="Directories written by sprites_gan.evaluate.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    table = TABLE_HEADER + "".join(table_row(d) for d in args.result_dirs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "comparison.md").write_text(table, encoding="utf-8")
    plot_loss_comparison(
        {d.name: d / "training_log.csv" for d in args.result_dirs if (d / "training_log.csv").exists()},
        args.out_dir / "loss_comparison.png",
    )
    print(table)


if __name__ == "__main__":
    main()
