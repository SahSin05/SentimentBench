"""
logger.py

Central logging configuration. All modules should do:

    from logger import get_logger
    log = get_logger(__name__)

Never pass API keys or other secrets to these loggers.
"""

import logging
import sys
from pathlib import Path

import config

_CONFIGURED = False


def _configure_root():
    global _CONFIGURED
    if _CONFIGURED:
        return

    log_dir = Path(config.LOG_PATH)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "sentimentbench.log"

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(file_handler)
    root.addHandler(console_handler)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure_root()
    return logging.getLogger(name)
