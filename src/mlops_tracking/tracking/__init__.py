"""
tracking/__init__.py
--------------------
Re-exports the tracking public API so pipelines can write:

    from mlops_tracking.tracking import setup_mlflow, start_run, log_params_flat
"""

from mlops_tracking.tracking.setup import log_params_flat, setup_mlflow, start_run
from mlops_tracking.tracking.tags import get_dataset_tags, get_run_tags

__all__ = [
    "setup_mlflow",
    "start_run",
    "log_params_flat",
    "get_run_tags",
    "get_dataset_tags",
]
