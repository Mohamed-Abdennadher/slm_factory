"""
utils/logging_config.py
-----------------------
Configures Python's stdlib `logging` for the whole project.

Used by:
  - Every pipeline / model script → call `get_logger(__name__)` at the top
    instead of writing `logging.basicConfig(...)` repeatedly.
"""

from __future__ import annotations

import logging
import sys


_FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FMT = "%H:%M:%S"

_configured = False


def configure_logging(level: int = logging.INFO) -> None:
    """Set up root logger once. Safe to call multiple times (idempotent).

    Parameters
    ----------
    level : int
        Logging level, e.g. logging.DEBUG / logging.INFO.
    """
    global _configured
    if _configured:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FMT, datefmt=_DATE_FMT))

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(handler)

    # Silence overly verbose third-party loggers
    for noisy in ("transformers", "datasets", "peft", "mlflow", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a named logger, configuring logging on first call.

    Usage (top of any module):
        from mlops_tracking.utils.logging_config import get_logger
        log = get_logger(__name__)
        log.info("Starting run …")
    """
    configure_logging()
    return logging.getLogger(name)
