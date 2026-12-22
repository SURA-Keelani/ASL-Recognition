
"""Shared utility functions for the ASL project."""

import json
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import (
    MODELS_DIR,
    RESULTS_DIR,
    RANDOM_STATE,
)


# ==================== Directory Management ====================

def create_directories():
    """Create required project directories."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==================== Reproducibility ====================

def set_random_seed(seed=RANDOM_STATE):
    """Set random seeds for reproducibility."""

    tf.keras.utils.set_random_seed(seed)


# ==================== JSON Management ====================

def save_json(data, file_path):
    """Save a dictionary as a JSON file."""

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with file_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def load_json(file_path):
    """Load data from a JSON file."""

    with Path(file_path).open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ==================== Logging ====================

def get_logger(name):
    """Configure and return a project logger."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        )
    )

    return logging.getLogger(name)


# ==================== Prediction Utilities ====================

def get_top_predictions(probabilities, top_k=3):
    """Return indices and scores of top predictions."""

    probabilities = np.asarray(probabilities)

    if probabilities.ndim != 1:
        raise ValueError(
            "Expected a one-dimensional array."
        )

    if not 1 <= top_k <= len(probabilities):
        raise ValueError("Invalid top_k value.")

    indices = np.argsort(
        probabilities
    )[::-1][:top_k]

    return [
        (int(index), float(probabilities[index]))
        for index in indices
    ]
