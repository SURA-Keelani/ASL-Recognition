
"""Central configuration for the ASL Recognition project."""

import string
from pathlib import Path


# ==================== Project Paths ====================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

TRAIN_DIR = DATA_DIR / "asl_alphabet_train"
TEST_DIR = DATA_DIR / "asl_alphabet_test"

DATASET_NAME = "grassknoted/asl-alphabet"


# ==================== Image Configuration ====================

IMAGE_SIZE = 64
CHANNELS = 3

INPUT_SHAPE = (
    IMAGE_SIZE,
    IMAGE_SIZE,
    CHANNELS
)

NUM_CLASSES = 29

SUPPORTED_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png"
)


# ==================== Class Labels ====================

CLASS_NAMES = list(string.ascii_uppercase) + [
    "del",
    "nothing",
    "space"
]

LABEL_MAPPING = {
    label: index
    for index, label in enumerate(CLASS_NAMES)
}


# ==================== Training Configuration ====================

BATCH_SIZE = 32

EPOCHS = 15
MOBILENET_EPOCHS = 20

RANDOM_STATE = 42
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 2


# ==================== Data Pipeline Configuration ====================

SHUFFLE_BUFFER_SIZE = 4096
PREFETCH_BUFFER_SIZE = 1
NUM_PARALLEL_CALLS = 2


# ==================== Dataset Splitting ====================

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# ==================== Supported Models ====================

MODEL_NAMES = [
    "CNN",
    "VGG16",
    "VGG19",
    "ResNet50",
    "MobileNet"
]
