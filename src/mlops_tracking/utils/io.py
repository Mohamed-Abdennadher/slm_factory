"""
utils/io.py
-----------
File-system helpers: load YAML/JSON configs, resolve project paths.

Used by:
  - tracking/setup.py  → loads mlflow_config.yaml
  - tracking/tags.py   → loads tags.yaml
  - Every pipeline     → loads models.yaml + use case YAMLs
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


# Project root is two levels above this file: src/mlops_tracking/utils/ → project/
PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR  = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file and return it as a dict.

    Parameters
    ----------
    path : str | Path
        Absolute path, or a path relative to the project root.
    """
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_json(path: str | Path) -> Any:
    """Read a JSON file and return parsed content."""
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_models_config() -> dict[str, Any]:
    """Load configs/models.yaml.

    Returns the full dict with keys:
      generation_models, extraction_models, classification_models
    """
    return load_yaml(CONFIGS_DIR / "models.yaml")


def load_use_case_config(use_case: str) -> dict[str, Any]:
    """Load a use-case config by name.

    Parameters
    ----------
    use_case : str
        One of 'generation', 'extraction', 'classification'.

    Used by: every pipeline to get task-level settings.
    """
    allowed = {"generation", "extraction", "classification"}
    if use_case not in allowed:
        raise ValueError(f"Unknown use_case '{use_case}'. Choose from {allowed}")
    return load_yaml(CONFIGS_DIR / "use_cases" / f"{use_case}.yaml")


def get_model_config(model_key: str, category: str = "generation_models") -> dict[str, Any]:
    """Look up a single model's config from models.yaml.

    Parameters
    ----------
    model_key : str
        e.g. 'qwen2_5_3b_instruct'
    category : str
        Top-level key: 'generation_models', 'extraction_models', 'classification_models'

    Used by: pipeline loaders before instantiating a model.
    """
    registry = load_models_config()
    section = registry.get(category, {})
    if model_key not in section:
        available = list(section.keys())
        raise KeyError(
            f"Model '{model_key}' not found in '{category}'. "
            f"Available: {available}"
        )
    return section[model_key]
