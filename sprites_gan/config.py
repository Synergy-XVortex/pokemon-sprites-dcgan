"""Experiment configuration loaded from YAML files in ``configs/``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    processed_dir: str = "data/processed"
    horizontal_flip: bool = True
    # DiffAugment operations applied to every discriminator input, e.g. "color,translation,cutout".
    # Empty string disables it.
    diff_augment_policy: str = ""


@dataclass
class ModelConfig:
    latent_dim: int = 100
    generator_features: int = 64
    discriminator_features: int = 64


@dataclass
class TrainingConfig:
    epochs: int = 500
    batch_size: int = 64
    learning_rate_generator: float = 2e-4
    learning_rate_discriminator: float = 2e-4
    adam_beta1: float = 0.5
    adam_beta2: float = 0.999
    # One-sided label smoothing: the discriminator's target for real images.
    real_label: float = 0.9
    sample_every_epochs: int = 25
    checkpoint_every_epochs: int = 100
    num_fixed_samples: int = 64


@dataclass
class ExperimentConfig:
    name: str
    seed: int = 42
    # Deterministic cuDNN kernels make runs repeatable on the same GPU at some speed cost.
    deterministic: bool = True
    output_root: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_root) / self.name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        raw = dict(raw)
        sections = {
            "data": DataConfig,
            "model": ModelConfig,
            "training": TrainingConfig,
        }
        for key, section_cls in sections.items():
            raw[key] = _build_section(section_cls, raw.get(key, {}), key)
        _reject_unknown_keys(cls, raw, "experiment")
        return cls(**raw)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, encoding="utf-8") as file:
            return cls.from_dict(yaml.safe_load(file) or {})

    def save_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as file:
            yaml.safe_dump(self.to_dict(), file, sort_keys=False)


def _build_section(section_cls: type, values: dict[str, Any], section_name: str) -> Any:
    _reject_unknown_keys(section_cls, values, section_name)
    return section_cls(**values)


def _reject_unknown_keys(dataclass_type: type, values: dict[str, Any], section_name: str) -> None:
    # Fail loudly on typos such as "latent_dims", which would otherwise be silently ignored.
    allowed = {f.name for f in fields(dataclass_type)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section_name}' section: {sorted(unknown)}")
