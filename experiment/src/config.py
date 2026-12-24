
from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


# Define configuration structures for metrics, models, and experiments.
@dataclass(frozen=True)
class MetricSpec:
    name: str
    fn: Callable


@dataclass(frozen=True)
class ModelConfig:
    name: str
    task: str
    version: str | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    scale: int
    degradation: str
    baseline: str
    model: ModelConfig
    seed: int = 42
    degradation_params: dict | None = None


def load_config(project_root: Path, config_path: Path | None = None) -> dict:
    """Load experiment configuration from JSON."""
    path = config_path or (project_root / "experiment/configs/experiment_config.json")
    return json.loads(path.read_text(encoding="utf-8"))


def get_experiment(cfg: dict, name: str) -> ExperimentConfig:
    """Build an experiment configuration from the loaded settings."""
    raw = cfg["experiments"][name]
    m = raw["model"]
    return ExperimentConfig(
        name=name,
        scale=int(raw["scale"]),
        degradation=raw["degradation"],
        baseline=raw.get("baseline", "bicubic"),
        seed=int(raw.get("seed", 42)),
        degradation_params=raw.get("degradation_params"),
        model=ModelConfig(
            name=m["name"],
            task=m["task"],
            version=m.get("version"),
        ),
    )


def load_metrics(cfg: dict) -> list[MetricSpec]:
    """Load metric functions dynamically from configuration."""
    specs: list[MetricSpec] = []
    for item in cfg["metrics"]:
        module_name, attr_name = item["fn"].split(":", 1)
        fn = getattr(importlib.import_module(module_name), attr_name)
        specs.append(MetricSpec(name=item["name"], fn=fn))
    return specs


def discover_datasets(datasets_root: Path, requested: list[str] | None = None) -> list[str]:
    """Discover datasets containing HR PNG images."""
    if requested:
        return requested
    if not datasets_root.exists():
        return []
    return sorted(
        p.parent.name for p in datasets_root.glob("*/HR") if p.is_dir() and any(p.glob("*.png"))
    )
