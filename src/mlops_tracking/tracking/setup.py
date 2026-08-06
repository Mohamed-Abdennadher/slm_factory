"""
tracking/setup.py
-----------------
MLflow initialisation and run lifecycle helpers.

Used by:
  - Every pipeline as the first call: `setup_mlflow("ocr_benchmark")`
  - Wraps mlflow.start_run() so pipelines don't repeat boilerplate.
"""

from __future__ import annotations

import mlflow

from mlops_tracking.tracking.tags import get_run_tags
from mlops_tracking.utils.io import CONFIGS_DIR, load_yaml
from mlops_tracking.utils.logging_config import get_logger

log = get_logger(__name__)


def _load_mlflow_config() -> dict:
    """Read configs/mlflow_config.yaml."""
    return load_yaml(CONFIGS_DIR / "mlflow_config.yaml")


def setup_mlflow(experiment_name: str) -> None:
    """Point MLflow at the tracking server and set the active experiment.

    Reads tracking_uri from mlflow_config.yaml.
    Call this once at the top of a pipeline script before starting any run.

    Parameters
    ----------
    experiment_name : str
        Must match a key under 'experiments' in mlflow_config.yaml,
        e.g. 'ocr_benchmark', 'lora_finetuning'.
    """
    cfg = _load_mlflow_config()
    tracking_uri = cfg["tracking"]["tracking_uri"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    log.info("MLflow → %s  |  experiment: %s", tracking_uri, experiment_name)


def start_run(
    task: str,
    run_name: str | None = None,
    extra_tags: dict | None = None,
    log_config_snapshot: bool = True,
) -> mlflow.ActiveRun:
    """Start an MLflow run with tags pre-filled from tags.yaml.

    Parameters
    ----------
    task : str
        Tag group key from tags.yaml run_tags, e.g. 'ocr', 'lora_finetuning'.
    run_name : str | None
        Human-readable run name shown in the MLflow UI.
    extra_tags : dict | None
        Additional key/value tags to attach (e.g. {'model_key': 'surya_ocr'}).
    log_config_snapshot : bool
        If True, logs the entire configs/ directory as an artifact so every
        run is fully reproducible.

    Returns
    -------
    mlflow.ActiveRun
        Use as a context manager:
            with start_run("ocr", run_name="surya_v2") as run:
                mlflow.log_metric(...)

    Used by: every pipeline that wants to log to MLflow.
    """
    tags = get_run_tags(task, extra=extra_tags)
    run = mlflow.start_run(run_name=run_name, tags=tags)

    if log_config_snapshot:
        mlflow.log_artifacts(str(CONFIGS_DIR), artifact_path="configs_snapshot")
        log.debug("Logged configs/ snapshot as artifact.")

    log.info("Run started: %s  (id=%s)", run_name or "unnamed", run.info.run_id)
    return run


def log_params_flat(params: dict) -> None:
    """Flatten a nested dict and log it as MLflow params.

    MLflow params must be scalars; this flattens nested keys with '.'.

    Parameters
    ----------
    params : dict
        Can be nested, e.g. {'inference_params': {'temperature': 0.1}}.

    Used by: pipelines after loading model config to record hyperparams.
    """
    flat = _flatten(params)
    mlflow.log_params(flat)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _flatten(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    """Recursively flatten a nested dict."""
    items: list[tuple] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten(v, new_key, sep).items())
        else:
            items.append((new_key, v))
    return dict(items)
