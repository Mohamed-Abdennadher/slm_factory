"""
src/mlops_tracking/__init__.py
------------------------------
Top-level package. Exposes everything a pipeline needs in one import.

Usage in a pipeline:
    from mlops_tracking import setup_mlflow, start_run, get_model_config, get_logger
"""

from mlops_tracking.tracking import (
    get_dataset_tags,
    get_run_tags,
    log_params_flat,
    setup_mlflow,
    start_run,
)
from mlops_tracking.utils import (
    get_logger,
    get_model_config,
    load_models_config,
    load_use_case_config,
    load_yaml,
)

__all__ = [
    # tracking
    "setup_mlflow",
    "start_run",
    "log_params_flat",
    "get_run_tags",
    "get_dataset_tags",
    # utils
    "get_logger",
    "get_model_config",
    "load_models_config",
    "load_use_case_config",
    "load_yaml",
]
