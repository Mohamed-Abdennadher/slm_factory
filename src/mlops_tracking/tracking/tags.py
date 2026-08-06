"""
tracking/tags.py
----------------
Loads tags from configs/tags.yaml and merges them for a specific task.

Used by:
  - tracking/setup.py → called inside `start_run()` to set tags on the run
  - Pipelines directly → when you need tags without a full setup call
"""

from __future__ import annotations

from mlops_tracking.utils.io import CONFIGS_DIR, load_yaml


def _load_tags_config() -> dict:
    """Read configs/tags.yaml once and return the full dict."""
    return load_yaml(CONFIGS_DIR / "tags.yaml")


def get_run_tags(task: str, extra: dict | None = None) -> dict[str, str]:
    """Build the final tag dict for an MLflow run.

    Merges common tags + task-specific tags + any caller-provided extras.
    All values are cast to str (MLflow requirement).

    Parameters
    ----------
    task : str
        Key under run_tags in tags.yaml, e.g. 'ocr', 'lora_finetuning'.
    extra : dict | None
        Any additional tags to attach (e.g. model_key, run-specific info).

    Returns
    -------
    dict[str, str]
        Flat dict ready to pass to mlflow.set_tags().

    Example
    -------
    Used in tracking/setup.py::start_run() and in pipelines:
        tags = get_run_tags("ocr", extra={"backend": "surya_ocr"})
        mlflow.set_tags(tags)
    """
    cfg = _load_tags_config()
    run_tags: dict = cfg.get("run_tags", {})

    merged: dict = {}
    merged.update(run_tags.get("common", {}))
    merged.update(run_tags.get(task, {}))
    if extra:
        merged.update(extra)

    # MLflow tags must be strings
    return {k: str(v) for k, v in merged.items()}


def get_dataset_tags(dataset_key: str) -> dict[str, str]:
    """Return dataset-level tags for mlflow.log_input().

    Parameters
    ----------
    dataset_key : str
        Key under dataset_tags in tags.yaml, e.g. 'ocr_benchmark'.

    Used by: extraction_pipeline when logging the input dataset to MLflow.
    """
    cfg = _load_tags_config()
    dataset_tags: dict = cfg.get("dataset_tags", {})
    tags = dataset_tags.get(dataset_key, {})
    return {k: str(v) for k, v in tags.items()}
